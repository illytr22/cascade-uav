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
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

warnings.filterwarnings("ignore")

from cascade.step0_export_master_ledger import compute_method_outputs
from cascade.p1_duty_cycling_and_pareto import compute_method_power_new_model
from cascade.p1_improve_deployable_gate import (
    get_ordered_all_samples, load_waveform_16k_sf, extract_896d_from_wave,
    extract_or_load_features, compute_leak_free_teacher_logits,
    train_mlp_model, predict_mlp, calibrate_th_from_oof
)

RESULTS_DIR = os.path.join(current_dir, "results")
ESC50_DIR = os.path.join(current_dir, "esc50_noise")
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(ESC50_DIR, exist_ok=True)

NOISE_CATEGORIES = {
    "Wind": ["wind"],
    "Rain": ["rain"],
    "Traffic_Vehicle": ["engine", "car_horn", "siren"],
    "Human_Voice": ["laughing", "coughing", "clapping", "footsteps"],
}


def download_esc50_subset(n_per_group=8):
    """Download a real ESC-50 environmental noise subset (Wind, Rain, Traffic, Human) from official GitHub."""
    meta_path = os.path.join(ESC50_DIR, "esc50.csv")
    base_url = "https://raw.githubusercontent.com/karolpiczak/ESC-50/master"
    if not os.path.exists(meta_path):
        print("📥 Downloading ESC-50 metadata...", flush=True)
        urllib.request.urlretrieve(f"{base_url}/meta/esc50.csv", meta_path)

    meta = pd.read_csv(meta_path)
    noise_bank = {}
    for group_name, cats in NOISE_CATEGORIES.items():
        sub = meta[meta["category"].isin(cats)].sort_values("filename").head(n_per_group)
        waves = []
        for fname in sub["filename"].tolist():
            fpath = os.path.join(ESC50_DIR, fname)
            if not os.path.exists(fpath):
                urllib.request.urlretrieve(f"{base_url}/audio/{fname}", fpath)
            w, sr = sf.read(fpath, dtype="float32")
            if w.ndim > 1:
                w = np.mean(w, axis=1)
            if sr != 16000:
                w = librosa.resample(w, orig_sr=sr, target_sr=16000)
            # Tile 5s ESC-50 clip to 10s (160,000 samples)
            if len(w) < 160000:
                reps = int(np.ceil(160000 / len(w)))
                w = np.tile(w, reps)[:160000]
            else:
                w = w[:160000]
            waves.append(w.astype(np.float32))
        noise_bank[group_name] = waves
        print(f"  Loaded {len(waves)} ESC-50 clips for {group_name}", flush=True)
    return noise_bank


def mix_at_snr(clean_w, noise_w, snr_db):
    """Mix clean waveform with noise waveform at exact target SNR (dB), then zero-mean unit-std normalize."""
    sig_pow = float(np.mean(clean_w ** 2)) + 1e-12
    noi_pow = float(np.mean(noise_w ** 2)) + 1e-12
    target_noi_pow = sig_pow / (10.0 ** (snr_db / 10.0))
    scale = np.sqrt(target_noi_pow / noi_pow)
    mixed = clean_w + scale * noise_w
    std = np.std(mixed)
    if std > 1e-6:
        mixed = (mixed - np.mean(mixed)) / std
    return torch.from_numpy(mixed.astype(np.float32))


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_dir = os.environ.get("TRIDENT_DATASET_DIR", os.path.join(parent_dir, "Dataset"))
    all_samples = get_ordered_all_samples(base_dir)
    y_all = np.array([int(s["label"]) for s in all_samples], dtype=int)
    groups_all = np.array([str(s["group"]) for s in all_samples])

    noise_bank = download_esc50_subset(n_per_group=8)
    X_ast_10s, X_896_10s, _, _, _ = extract_or_load_features(all_samples, device)

    # Pre-load all 277 clean 16kHz waveforms (10s)
    clean_waves = [load_waveform_16k_sf(s["audio_path"], target_len=160000).numpy() for s in all_samples]

    df_ast = pd.read_csv(os.path.join(RESULTS_DIR, "master_predictions_ledger.csv"))
    backend_cols = [
        "seed", "fold", "sample_idx", "session", "label",
        "p_rf_norm", "p_vis_roi", "p_ac", "p_ar_norm",
        "p_full_norm", "p_full_silent", "p_gmu_norm", "p_gmu_silent"
    ]
    base_preds = df_ast[df_ast["method"] == "T4"][backend_cols].copy()

    with open(os.path.join(RESULTS_DIR, "p1_improved_gates_cpu_benchmark.json"), "r") as f:
        cpu_bench = json.load(f)

    p_cpu_idle_mw, p_mic_mw, p_rf_total_mw, p_cam_total_mw = 500.0, 50.0, 1536.0, 3536.0
    p_aotri_mw = p_cpu_idle_mw + p_mic_mw + p_rf_total_mw + p_cam_total_mw

    seeds = [42, 1024, 2026]
    snr_levels = [None, 20, 10, 0]  # None = Clean
    noise_groups = ["Wind", "Rain", "Traffic_Vehicle", "Human_Voice"]
    sgkf = StratifiedGroupKFold(n_splits=5)
    splits = list(sgkf.split(np.arange(len(all_samples)), y_all, groups_all))

    # Pre-extract noisy 896-D features per (noise_group, snr_db, seed) for fast evaluation
    # Using deterministic per-seed random pairing of ESC-50 clips + random circular time shift
    print("\n🔊 Pre-computing noisy 896-D features for Wind, Rain, Traffic, Human at 20 / 10 / 0 dB...", flush=True)
    noisy_feats = {}
    for sd in seeds:
        rng = np.random.RandomState(sd)
        for ng in noise_groups:
            bank = noise_bank[ng]
            for snr in [20, 10, 0]:
                feats_list = []
                for idx in range(len(all_samples)):
                    nw = bank[rng.randint(0, len(bank))]
                    shift = rng.randint(0, len(nw))
                    nw = np.roll(nw, shift)
                    mw = mix_at_snr(clean_waves[idx], nw, snr)
                    feats_list.append(extract_896d_from_wave(mw))
                noisy_feats[(sd, ng, snr)] = np.vstack(feats_list).astype(np.float32)

    print("🚀 Running 3-seed x 5-fold Acoustic Noise Stress Test (896D-LogReg vs KD-896D-MLP)...", flush=True)
    all_seed_rows = []

    for sd in seeds:
        # Train clean fold models once per seed
        fold_models = {}
        for fold_idx, (tr_idx, va_idx) in enumerate(splits):
            fold_num = fold_idx + 1
            y_tr, g_tr = y_all[tr_idx], groups_all[tr_idx]
            inner = StratifiedGroupKFold(n_splits=4)
            inner_splits = list(inner.split(tr_idx, y_tr, g_tr))
            teacher_tr = compute_leak_free_teacher_logits(X_ast_10s[tr_idx], y_tr, g_tr)

            # 1) 896D-LogReg
            oof_lr = np.zeros(len(tr_idx))
            for itr, iva in inner_splits:
                c = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=sd))
                c.fit(X_896_10s[tr_idx][itr], y_tr[itr])
                oof_lr[iva] = c.predict_proba(X_896_10s[tr_idx][iva])[:, 1]
            clf_lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=sd))
            clf_lr.fit(X_896_10s[tr_idx], y_tr)
            th_lr = calibrate_th_from_oof(y_tr, oof_lr, 0.35)

            # 2) 896D-GBDT (Breakout Deployable Gate)
            oof_gb = np.zeros(len(tr_idx))
            for itr, iva in inner_splits:
                cg = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=100, l2_regularization=1.0, random_state=sd)
                cg.fit(X_896_10s[tr_idx][itr], y_tr[itr])
                oof_gb[iva] = cg.predict_proba(X_896_10s[tr_idx][iva])[:, 1]
            clf_gb = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=100, l2_regularization=1.0, random_state=sd)
            clf_gb.fit(X_896_10s[tr_idx], y_tr)
            th_gb = calibrate_th_from_oof(y_tr, oof_gb, 0.35)

            # 3) KD-896D-MLP
            oof_kd = np.zeros(len(tr_idx))
            for itr, iva in inner_splits:
                mi, sci = train_mlp_model(X_896_10s[tr_idx][itr], y_tr[itr], teacher_tr[itr], seed=sd, device=device)
                oof_kd[iva] = predict_mlp(mi, sci, X_896_10s[tr_idx][iva], device=device)
            m_kd, sc_kd = train_mlp_model(X_896_10s[tr_idx], y_tr, teacher_tr, seed=sd, device=device)
            th_kd = calibrate_th_from_oof(y_tr, oof_kd, 0.35)

            fold_models[fold_num] = {
                "va_idx": va_idx,
                "lr": (clf_lr, th_lr, cpu_bench["896D-LogReg"]["p_gate_mw"]),
                "gbdt": (clf_gb, th_gb, cpu_bench["896D-GBDT"]["p_gate_mw"]),
                "kd": ((m_kd, sc_kd), th_kd, cpu_bench["896D-MLP"]["p_gate_mw"]),
            }

        # Evaluate Clean + every (noise_group, snr)
        eval_conditions = [("Clean", "Clean")] + [(ng, snr) for ng in noise_groups for snr in [20, 10, 0]]
        for ng, snr in eval_conditions:
            X_eval = X_896_10s if snr == "Clean" else noisy_feats[(sd, ng, snr)]
            for gate_key, gate_label in [("lr", "896D-LogReg"), ("gbdt", "896D-GBDT"), ("kd", "KD-896D-MLP")]:
                t4_rows = []
                g_tprs, g_fprs = [], []
                p_gate_mw = None
                for fold_num in range(1, 6):
                    fm = fold_models[fold_num]
                    va_idx = fm["va_idx"]
                    model_obj, th_a, p_gate_mw = fm[gate_key]
                    if gate_key in ("lr", "gbdt"):
                        pa_va_all = model_obj.predict_proba(X_eval[va_idx])[:, 1]
                    else:
                        pa_va_all = predict_mlp(model_obj[0], model_obj[1], X_eval[va_idx], device=device)
                    pa_map = {int(i): float(p) for i, p in zip(va_idx, pa_va_all)}

                    sub_b = base_preds[(base_preds["seed"] == sd) & (base_preds["fold"] == fold_num)].sort_values("sample_idx").reset_index(drop=True)
                    pa_va = np.array([pa_map[int(i)] for i in sub_b["sample_idx"]])
                    y_va = sub_b["label"].values.astype(int)
                    pos_va, neg_va = (y_va == 1), (y_va == 0)

                    pass_a = (pa_va >= th_a)
                    g_tprs.append(pass_a[pos_va].mean() * 100.0)
                    g_fprs.append(pass_a[neg_va].mean() * 100.0)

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
                    df_t4, p_cpu_idle_mw, p_mic_mw, p_gate_mw, p_rf_total_mw, p_cam_total_mw
                )
                all_seed_rows.append({
                    "seed": sd, "gate": gate_label, "noise_type": ng,
                    "snr_db": str(snr),
                    "gate_tpr_pct": float(np.mean(g_tprs)),
                    "gate_fpr_pct": float(np.mean(g_fprs)),
                    "sys_eff_rec_pct": float(eff_rec),
                    "power_mw": float(pw_mw),
                    "saving_pct": float((1.0 - pw_mw / p_aotri_mw) * 100.0),
                })

    df_raw = pd.DataFrame(all_seed_rows)
    df_raw.to_csv(os.path.join(RESULTS_DIR, "p1_acoustic_noise_stress_test_per_seed.csv"), index=False)

    # Aggregate mean ± std across 3 seeds
    agg = df_raw.groupby(["gate", "noise_type", "snr_db"], sort=False).agg(
        gate_tpr_mean=("gate_tpr_pct", "mean"), gate_tpr_std=("gate_tpr_pct", "std"),
        gate_fpr_mean=("gate_fpr_pct", "mean"), gate_fpr_std=("gate_fpr_pct", "std"),
        eff_rec_mean=("sys_eff_rec_pct", "mean"), eff_rec_std=("sys_eff_rec_pct", "std"),
        power_mean=("power_mw", "mean"), power_std=("power_mw", "std"),
        saving_mean=("saving_pct", "mean"), saving_std=("saving_pct", "std"),
    ).reset_index()
    agg.to_csv(os.path.join(RESULTS_DIR, "p1_acoustic_noise_stress_test.csv"), index=False)

    print("\n" + "=" * 135)
    print("🔊 P1-4 RESULTS: Acoustic Environmental Noise Stress Test (ESC-50, 3 Seeds Mean ± Std)")
    print("=" * 135)
    for _, r in agg.iterrows():
        print(f"{r['gate']:<12} | {r['noise_type']:<16} | SNR={r['snr_db']:<5} | "
              f"Gate TPR={r['gate_tpr_mean']:5.1f}±{r['gate_tpr_std']:4.1f}% | "
              f"Gate FPR={r['gate_fpr_mean']:5.1f}±{r['gate_fpr_std']:4.1f}% | "
              f"Sys EffRec={r['eff_rec_mean']:5.1f}±{r['eff_rec_std']:4.1f}% | "
              f"Power={r['power_mean']:6.1f}±{r['power_std']:4.1f} mW (Sav {r['saving_mean']:4.1f}%)")

    # Plot dual-panel figure: (a) Effective Recall vs SNR, (b) System Power vs SNR for KD-896D-MLP across 4 noise types
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=220)
    snrs_plot = ["Clean", "20", "10", "0"]
    x_pos = np.arange(len(snrs_plot))
    colors = {"Wind": "#1f77b4", "Rain": "#2ca02c", "Traffic_Vehicle": "#ff7f0e", "Human_Voice": "#d62728"}
    markers = {"Wind": "o", "Rain": "s", "Traffic_Vehicle": "^", "Human_Voice": "D"}

    sub_kd = agg[agg["gate"] == "896D-GBDT"]
    clean_row = sub_kd[sub_kd["noise_type"] == "Clean"].iloc[0]

    for ng in noise_groups:
        recs, rec_stds, pws, pw_stds = [clean_row["eff_rec_mean"]], [clean_row["eff_rec_std"]], [clean_row["power_mean"] / 1000.0], [clean_row["power_std"] / 1000.0]
        for s in ["20", "10", "0"]:
            r = sub_kd[(sub_kd["noise_type"] == ng) & (sub_kd["snr_db"] == s)].iloc[0]
            recs.append(r["eff_rec_mean"])
            rec_stds.append(r["eff_rec_std"])
            pws.append(r["power_mean"] / 1000.0)
            pw_stds.append(r["power_std"] / 1000.0)

        lbl = ng.replace("_", " / ")
        axes[0].errorbar(x_pos, recs, yerr=rec_stds, fmt=f"-{markers[ng]}", color=colors[ng], lw=2.0, capsize=3, label=lbl)
        axes[1].errorbar(x_pos, pws, yerr=pw_stds, fmt=f"-{markers[ng]}", color=colors[ng], lw=2.0, capsize=3, label=lbl)

    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(["Clean", "20 dB", "10 dB", "0 dB"])
    axes[0].set_xlabel("Acoustic Noise SNR", fontsize=11)
    axes[0].set_ylabel("System Effective Recall @ 1% FPR (%)", fontsize=11)
    axes[0].set_title("(a) System Recall Under Environmental Noise (T4 + 896D-GBDT)", fontsize=11, fontweight="bold")
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].set_ylim(0, 102)
    axes[0].legend(loc="lower left", fontsize=9)

    axes[1].axhline(p_aotri_mw / 1000.0, color="gray", linestyle=":", lw=1.8, label="AO-Tri Always-On (5.62 W)")
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(["Clean", "20 dB", "10 dB", "0 dB"])
    axes[1].set_xlabel("Acoustic Noise SNR", fontsize=11)
    axes[1].set_ylabel("Expected System Power (W)", fontsize=11)
    axes[1].set_title("(b) System Power Shift Under Environmental Noise (Wake-up Drift)", fontsize=11, fontweight="bold")
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].set_ylim(0.5, 6.0)
    axes[1].legend(loc="upper left", fontsize=9)

    plt.tight_layout()
    fig_path = os.path.join(RESULTS_DIR, "p1_acoustic_noise_stress_test.png")
    plt.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)
    print(f"\n✅ Saved noise stress test figure: {fig_path} (Total time: {time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
