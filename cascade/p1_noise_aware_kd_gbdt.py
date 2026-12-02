import os
import sys
import time
import json
import urllib.request
import warnings
import numpy as np
import pandas as pd
import soundfile as sf
import librosa
import torch
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

warnings.filterwarnings("ignore")

from cascade.step0_export_master_ledger import compute_method_outputs
from cascade.build_spark_master_ledger import assert_spark_ledger_hash, SPARK_LEDGER_PATH
from cascade.p1_duty_cycling_and_pareto import compute_method_power_new_model
from cascade.p1_improve_deployable_gate import (
    get_ordered_all_samples, load_waveform_16k_sf, extract_896d_from_wave,
    extract_or_load_features, compute_leak_free_teacher_logits, calibrate_th_from_oof
)
from cascade.p1_acoustic_noise_stress_test import NOISE_CATEGORIES, mix_at_snr, ESC50_DIR

RESULTS_DIR = os.path.join(current_dir, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(ESC50_DIR, exist_ok=True)


def load_disjoint_esc50_banks(n_train_per_group=8, n_test_per_group=8):
    """
    Strictly disjoint ESC-50 noise splits (zero noise-clip leakage):
      - Train augmentation bank: ESC-50 folds 1-3
      - Test evaluation bank   : ESC-50 folds 4-5
    """
    meta_path = os.path.join(ESC50_DIR, "esc50.csv")
    base_url = "https://raw.githubusercontent.com/karolpiczak/ESC-50/master"
    if not os.path.exists(meta_path):
        urllib.request.urlretrieve(f"{base_url}/meta/esc50.csv", meta_path)
    meta = pd.read_csv(meta_path)

    def fetch_waves(df_sub):
        waves = []
        for fname in df_sub["filename"].tolist():
            fpath = os.path.join(ESC50_DIR, fname)
            if not os.path.exists(fpath):
                urllib.request.urlretrieve(f"{base_url}/audio/{fname}", fpath)
            w, sr = sf.read(fpath, dtype="float32")
            if w.ndim > 1:
                w = np.mean(w, axis=1)
            if sr != 16000:
                w = librosa.resample(w, orig_sr=sr, target_sr=16000)
            if len(w) < 160000:
                w = np.tile(w, int(np.ceil(160000 / len(w))))[:160000]
            else:
                w = w[:160000]
            waves.append(w.astype(np.float32))
        return waves

    train_bank, test_bank = {}, {}
    for gname, cats in NOISE_CATEGORIES.items():
        sub = meta[meta["category"].isin(cats)].sort_values("filename")
        sub_tr = sub[sub["fold"].isin([1, 2, 3])].head(n_train_per_group)
        sub_te = sub[sub["fold"].isin([4, 5])].head(n_test_per_group)
        assert set(sub_tr["filename"]).isdisjoint(set(sub_te["filename"])), "Noise clip leakage!"
        train_bank[gname] = fetch_waves(sub_tr)
        test_bank[gname] = fetch_waves(sub_te)
        print(f"  [{gname}] Train noise clips (folds 1-3): {len(train_bank[gname])} | Test noise clips (folds 4-5): {len(test_bank[gname])}", flush=True)
    return train_bank, test_bank


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_dir = os.environ.get("TRIDENT_DATASET_DIR", os.path.join(parent_dir, "Dataset"))
    all_samples = get_ordered_all_samples(base_dir)
    y_all = np.array([int(s["label"]) for s in all_samples], dtype=int)
    groups_all = np.array([str(s["group"]) for s in all_samples])

    print("📥 Loading strictly disjoint ESC-50 Train (folds 1-3) and Test (folds 4-5) noise banks...", flush=True)
    train_bank, test_bank = load_disjoint_esc50_banks(n_train_per_group=8, n_test_per_group=8)

    X_ast_10s, X_896_10s, _, _, _ = extract_or_load_features(all_samples, device)
    clean_waves = [load_waveform_16k_sf(s["audio_path"], target_len=160000).numpy() for s in all_samples]

    ledger_sha = assert_spark_ledger_hash()
    print(f"🔒 Verified Spark Master Ledger SHA-256: {ledger_sha}", flush=True)
    df_ast = pd.read_csv(SPARK_LEDGER_PATH)
    backend_cols = [
        "seed", "fold", "sample_idx", "session", "label",
        "p_rf_norm", "p_vis_roi", "p_ac", "p_ar_norm",
        "p_full_norm", "p_full_silent", "p_gmu_norm", "p_gmu_silent"
    ]
    base_preds = df_ast[df_ast["method"] == "T4"][backend_cols].copy()

    with open(os.path.join(RESULTS_DIR, "spark_cpu_gate_benchmark.json"), "r") as f:
        cpu_bench = json.load(f)
    p_gate_gbdt_mw = cpu_bench["KD-896D-GBDT_1s"]["p_gate_1s_mw"]

    p_cpu_idle_mw, p_mic_mw, p_rf_total_mw, p_cam_total_mw = 500.0, 50.0, 1536.0, 3536.0
    p_aotri_mw = p_cpu_idle_mw + p_mic_mw + p_rf_total_mw + p_cam_total_mw

    seeds = [42, 1024, 2026]
    noise_groups = ["Wind", "Rain", "Traffic_Vehicle", "Human_Voice"]
    all_train_noises = [w for g in noise_groups for w in train_bank[g]]

    sgkf = StratifiedGroupKFold(n_splits=5)
    splits = list(sgkf.split(np.arange(len(all_samples)), y_all, groups_all))

    # Pre-compute:
    # (1) 3 noise-augmented training feature copies per clip using ONLY train_bank (folds 1-3)
    # (2) Test noisy features per (seed, noise_group, snr) using ONLY test_bank (folds 4-5)
    print("\n🔊 Pre-computing train-only augmented 896-D features (folds 1-3) and test-only noisy features (folds 4-5)...", flush=True)
    aug_train_feats = {}
    test_noisy_feats = {}
    for sd in seeds:
        rng = np.random.RandomState(sd)
        # 2 augmented copies per sample with random train-only noise & random SNR in [0, 5, 10, 15, 20] dB
        copies = []
        for c_idx in range(2):
            c_feats = []
            for idx in range(len(all_samples)):
                nw = all_train_noises[rng.randint(0, len(all_train_noises))]
                nw = np.roll(nw, rng.randint(0, len(nw)))
                snr = float(rng.choice([0.0, 5.0, 10.0, 15.0, 20.0]))
                mw = mix_at_snr(clean_waves[idx], nw, snr)
                c_feats.append(extract_896d_from_wave(mw))
            copies.append(np.vstack(c_feats).astype(np.float32))
        aug_train_feats[sd] = copies  # list of 3 arrays, each (277, 896)

        for ng in noise_groups:
            bank = test_bank[ng]
            for snr in [20, 10, 0]:
                t_feats = []
                for idx in range(len(all_samples)):
                    nw = bank[rng.randint(0, len(bank))]
                    nw = np.roll(nw, rng.randint(0, len(nw)))
                    mw = mix_at_snr(clean_waves[idx], nw, snr)
                    t_feats.append(extract_896d_from_wave(mw))
                test_noisy_feats[(sd, ng, snr)] = np.vstack(t_feats).astype(np.float32)

    print("🚀 Running 3-Seed x 5-Fold Comparison: Clean KD-896D-GBDT vs Noise-Aware KD-896D-GBDT...", flush=True)
    rows = []

    for sd in seeds:
        print(f"  ▶ Running Seed {sd}...", flush=True)
        fold_models = {}
        aug_copies = aug_train_feats[sd]

        for fold_idx, (tr_idx, va_idx) in enumerate(splits):
            fold_num = fold_idx + 1
            y_tr, g_tr = y_all[tr_idx], groups_all[tr_idx]
            inner = StratifiedGroupKFold(n_splits=4)
            inner_splits = list(inner.split(tr_idx, y_tr, g_tr))

            # Leak-free clean AST teacher soft targets on tr_idx
            teacher_tr = compute_leak_free_teacher_logits(X_ast_10s[tr_idx], y_tr, g_tr)
            soft_y_tr = 0.35 * y_tr + 0.65 * (1.0 / (1.0 + np.exp(-teacher_tr / 2.0)))

            # --- Model A: Clean KD-896D-GBDT ---
            oof_clean = np.zeros(len(tr_idx))
            for itr, iva in inner_splits:
                reg = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=100, l2_regularization=1.0, random_state=sd)
                reg.fit(X_896_10s[tr_idx][itr], soft_y_tr[itr])
                oof_clean[iva] = np.clip(reg.predict(X_896_10s[tr_idx][iva]), 0.0, 1.0)
            reg_clean = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=100, l2_regularization=1.0, random_state=sd)
            reg_clean.fit(X_896_10s[tr_idx], soft_y_tr)
            th_clean = calibrate_th_from_oof(y_tr, oof_clean, 0.35)

            # --- Model B: Noise-Aware KD-896D-GBDT (Clean + 3x Train-Only Noise-Augmented Copies -> Clean AST Teacher Soft Targets) ---
            oof_na = np.zeros(len(tr_idx))
            for itr, iva in inner_splits:
                g_itr = tr_idx[itr]
                X_aug_itr = np.vstack([X_896_10s[g_itr]] + [cp[g_itr] for cp in aug_copies])
                y_aug_itr = np.tile(soft_y_tr[itr], 1 + len(aug_copies))
                # Give clean samples slightly higher weight (2.0) and each noisy copy weight 1.0
                sw_itr = np.concatenate([np.full(len(g_itr), 2.0), np.full(len(g_itr) * len(aug_copies), 1.0)])
                reg = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.06, max_iter=100, max_bins=64, l2_regularization=1.5, early_stopping=False, random_state=sd)
                reg.fit(X_aug_itr, y_aug_itr, sample_weight=sw_itr)
                oof_na[iva] = np.clip(reg.predict(X_896_10s[tr_idx][iva]), 0.0, 1.0)

            X_aug_full = np.vstack([X_896_10s[tr_idx]] + [cp[tr_idx] for cp in aug_copies])
            y_aug_full = np.tile(soft_y_tr, 1 + len(aug_copies))
            sw_full = np.concatenate([np.full(len(tr_idx), 2.0), np.full(len(tr_idx) * len(aug_copies), 1.0)])
            reg_na = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.06, max_iter=100, max_bins=64, l2_regularization=1.5, early_stopping=False, random_state=sd)
            reg_na.fit(X_aug_full, y_aug_full, sample_weight=sw_full)
            th_na = calibrate_th_from_oof(y_tr, oof_na, 0.35)

            fold_models[fold_num] = {
                "va_idx": va_idx,
                "clean_kd": (reg_clean, th_clean),
                "noise_aware_kd": (reg_na, th_na),
            }

        eval_conditions = [("Clean", "Clean")] + [(ng, snr) for ng in noise_groups for snr in [20, 10, 0]]
        for ng, snr in eval_conditions:
            X_eval = X_896_10s if snr == "Clean" else test_noisy_feats[(sd, ng, snr)]
            for mkey, mlabel in [("clean_kd", "KD-896D-GBDT (Clean)"), ("noise_aware_kd", "KD-896D-GBDT (Noise-Aware)")]:
                t4_rows = []
                g_tprs, g_fprs, g_aucs = [], [], []
                for fold_num in range(1, 6):
                    fm = fold_models[fold_num]
                    va_idx = fm["va_idx"]
                    reg, th_a = fm[mkey]
                    pa_va_all = np.clip(reg.predict(X_eval[va_idx]), 0.0, 1.0)
                    pa_map = {int(i): float(p) for i, p in zip(va_idx, pa_va_all)}

                    sub_b = base_preds[(base_preds["seed"] == sd) & (base_preds["fold"] == fold_num)].sort_values("sample_idx").reset_index(drop=True)
                    pa_va = np.array([pa_map[int(i)] for i in sub_b["sample_idx"]])
                    y_va = sub_b["label"].values.astype(int)
                    pos_va, neg_va = (y_va == 1), (y_va == 0)

                    pass_a = (pa_va >= th_a)
                    g_tprs.append(pass_a[pos_va].mean() * 100.0)
                    g_fprs.append(pass_a[neg_va].mean() * 100.0)
                    g_aucs.append(roc_auc_score(y_va, pa_va))

                    pr_n = sub_b["p_rf_norm"].values
                    pc_n = sub_b["p_vis_roi"].values
                    pac_n = sub_b["p_ac"].values
                    par_n = sub_b["p_ar_norm"].values
                    pfull_n = sub_b["p_full_norm"].values
                    pfull_s = sub_b["p_full_silent"].values
                    pgmu_n = sub_b["p_gmu_norm"].values
                    pgmu_s = sub_b["p_gmu_silent"].values
                    pr_s = np.zeros_like(pr_n)
                    pc_s = pc_n.copy()
                    pac_s = pac_n.copy()
                    par_s = np.minimum(par_n, 0.05)

                    sc_n, sc_s, path_n, path_s, _, _, _, _ = compute_method_outputs(
                        "T4", pa_va, pr_n, pc_n, pac_n, par_n, pfull_n, pgmu_n,
                        pr_s, pc_s, pac_s, par_s, pfull_s, pgmu_s, th_a
                    )
                    tau_t4 = max(float(np.quantile(sc_n[neg_va], 0.99)), 1e-5)

                    for i in range(len(sub_b)):
                        t4_rows.append({
                            "label": int(y_va[i]),
                            "pred_n": int(sc_n[i] >= tau_t4),
                            "pred_s": int(sc_s[i] >= tau_t4),
                            "path_norm": str(path_n[i]),
                            "path_silent": str(path_s[i]),
                        })

                df_t4 = pd.DataFrame(t4_rows)
                pos_t4 = df_t4[df_t4["label"] == 1]
                eff_rec = (0.8 * pos_t4["pred_n"].mean() + 0.2 * pos_t4["pred_s"].mean()) * 100.0
                pw_mw = compute_method_power_new_model(
                    df_t4, p_cpu_idle_mw, p_mic_mw, p_gate_gbdt_mw, p_rf_total_mw, p_cam_total_mw
                )
                rows.append({
                    "seed": sd, "model": mlabel, "noise_type": ng, "snr_db": str(snr),
                    "gate_auroc": float(np.mean(g_aucs)),
                    "gate_tpr_pct": float(np.mean(g_tprs)),
                    "gate_fpr_pct": float(np.mean(g_fprs)),
                    "sys_eff_rec_pct": float(eff_rec),
                    "power_mw": float(pw_mw),
                    "saving_pct": float((1.0 - pw_mw / p_aotri_mw) * 100.0),
                })

    df_raw = pd.DataFrame(rows)
    agg = df_raw.groupby(["model", "noise_type", "snr_db"], sort=False).agg(
        gate_auroc_mean=("gate_auroc", "mean"), gate_auroc_std=("gate_auroc", "std"),
        gate_tpr_mean=("gate_tpr_pct", "mean"), gate_tpr_std=("gate_tpr_pct", "std"),
        gate_fpr_mean=("gate_fpr_pct", "mean"), gate_fpr_std=("gate_fpr_pct", "std"),
        eff_rec_mean=("sys_eff_rec_pct", "mean"), eff_rec_std=("sys_eff_rec_pct", "std"),
        power_mean=("power_mw", "mean"), power_std=("power_mw", "std"),
        saving_mean=("saving_pct", "mean"), saving_std=("saving_pct", "std"),
    ).reset_index()
    agg["ledger_sha256"] = ledger_sha
    agg.to_csv(os.path.join(RESULTS_DIR, "p1_noise_aware_kd_gbdt.csv"), index=False)

    print("\n" + "=" * 145)
    print("🛡️ NOISE-AWARE KD-896D-GBDT RESULTS (Strictly Disjoint ESC-50: Train Folds 1-3 vs Test Folds 4-5, 3 Seeds Mean ± Std)")
    print("=" * 145)
    for _, r in agg.iterrows():
        print(f"{r['model']:<27} | {r['noise_type']:<15} | SNR={r['snr_db']:<5} | "
              f"AUROC={r['gate_auroc_mean']:.4f}±{r['gate_auroc_std']:.4f} | "
              f"TPR={r['gate_tpr_mean']:5.1f}±{r['gate_tpr_std']:3.1f}% FPR={r['gate_fpr_mean']:5.1f}±{r['gate_fpr_std']:3.1f}% | "
              f"EffRec={r['eff_rec_mean']:5.1f}±{r['eff_rec_std']:3.1f}% | "
              f"P={r['power_mean']:6.1f}±{r['power_std']:4.1f}mW (Sav {r['saving_mean']:4.1f}%)")

    # Summary average across all 4 unseen noise types at each SNR
    print("\n--- Macro-Average Across All 4 Unseen ESC-50 Noise Types ---")
    for mlabel in ["KD-896D-GBDT (Clean)", "KD-896D-GBDT (Noise-Aware)"]:
        sub = agg[(agg["model"] == mlabel) & (agg["noise_type"] != "Clean")]
        for snr in ["20", "10", "0"]:
            s = sub[sub["snr_db"] == snr]
            print(f"  {mlabel:<27} | SNR={snr:>2} dB | Avg Gate FPR={s['gate_fpr_mean'].mean():5.1f}% | "
                  f"Avg EffRec={s['eff_rec_mean'].mean():5.1f}% | Avg Power={s['power_mean'].mean():6.1f} mW (Avg Sav {s['saving_mean'].mean():4.1f}%)")

    # Plot Clean vs Noise-Aware KD-896D-GBDT (Recall & Power vs SNR averaged over 4 unseen noise types + per-noise bars at 10 dB)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=220)
    snrs = ["Clean", "20", "10", "0"]
    x = np.arange(len(snrs))

    for mlabel, col, mk, ls in [
        ("KD-896D-GBDT (Clean)", "#d62728", "s", "--"),
        ("KD-896D-GBDT (Noise-Aware)", "#0052cc", "D", "-"),
    ]:
        sub_m = agg[agg["model"] == mlabel]
        c_row = sub_m[sub_m["noise_type"] == "Clean"].iloc[0]
        recs = [c_row["eff_rec_mean"]]
        pws = [c_row["power_mean"] / 1000.0]
        for s in ["20", "10", "0"]:
            ss = sub_m[(sub_m["noise_type"] != "Clean") & (sub_m["snr_db"] == s)]
            recs.append(ss["eff_rec_mean"].mean())
            pws.append(ss["power_mean"].mean() / 1000.0)
        axes[0].plot(x, recs, linestyle=ls, marker=mk, color=col, lw=2.3, ms=6.5, label=mlabel)
        axes[1].plot(x, pws, linestyle=ls, marker=mk, color=col, lw=2.3, ms=6.5, label=mlabel)

    axes[0].axhline(94.84, color="#ff7f0e", linestyle=":", lw=1.5, label="AO-Tri Clean (94.8%)")
    axes[0].set_xticks(x); axes[0].set_xticklabels(["Clean", "20 dB", "10 dB", "0 dB"])
    axes[0].set_xlabel("Unseen ESC-50 Noise SNR (Macro-Avg of Wind/Rain/Traffic/Human)", fontsize=10)
    axes[0].set_ylabel("System Effective Recall @ 1% FPR (%)", fontsize=10.5)
    axes[0].set_title("(a) System Recall: Clean vs. Noise-Aware KD-GBDT", fontsize=11, fontweight="bold")
    axes[0].set_ylim(70, 100); axes[0].grid(True, linestyle="--", alpha=0.35); axes[0].legend(loc="lower left", fontsize=8.8)

    axes[1].axhline(5.622, color="gray", linestyle=":", lw=1.5, label="AO-Tri Always-On (5.62 W)")
    axes[1].set_xticks(x); axes[1].set_xticklabels(["Clean", "20 dB", "10 dB", "0 dB"])
    axes[1].set_xlabel("Unseen ESC-50 Noise SNR (Macro-Avg of Wind/Rain/Traffic/Human)", fontsize=10)
    axes[1].set_ylabel("Expected Total System Power (W)", fontsize=10.5)
    axes[1].set_title("(b) System Power: Noise-Aware Training Cuts False Wake-ups", fontsize=11, fontweight="bold")
    axes[1].set_ylim(1.0, 6.0); axes[1].grid(True, linestyle="--", alpha=0.35); axes[1].legend(loc="upper left", fontsize=8.8)

    plt.tight_layout()
    fig_path = os.path.join(RESULTS_DIR, "p1_noise_aware_kd_gbdt_comparison.png")
    plt.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)
    print(f"\n✅ Saved Noise-Aware KD-GBDT comparison figure: {fig_path} ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
