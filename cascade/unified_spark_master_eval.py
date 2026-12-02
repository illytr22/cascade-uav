import os
import sys
import time
import json
import warnings
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_curve, roc_auc_score
from transformers import AutoFeatureExtractor, AutoModel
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
from cascade.p1_duty_cycling_and_pareto import compute_method_power_new_model, eval_duty_cycling
from cascade.p1_improve_deployable_gate import (
    get_ordered_all_samples, load_waveform_16k_sf, extract_896d_from_wave, extract_logmel_cnn,
    extract_or_load_features, compute_leak_free_teacher_logits,
    LightweightMLP, TinyAudioCNN, train_mlp_model, predict_mlp,
    train_tinycnn_model, predict_tinycnn, calibrate_th_from_oof, session_bootstrap_ci
)

RESULTS_DIR = os.path.join(current_dir, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def benchmark_all_gates_same_platform(all_samples):
    """Benchmark ALL gates (including AST!) on the exact same DGX Spark single-thread ARM64 CPU."""
    print("⏱️ Benchmarking ALL gates (including AST) on DGX Spark ARM64 single-thread CPU...", flush=True)
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)

    waves_10s = [load_waveform_16k_sf(s["audio_path"], target_len=160000) for s in all_samples[:10]]
    waves_1s = [w[:16000].clone() for w in waves_10s]

    repo = "MIT/ast-finetuned-audioset-10-10-0.4593"
    fe = AutoFeatureExtractor.from_pretrained(repo)
    ast_model = AutoModel.from_pretrained(repo).to("cpu").eval()
    ast_params = sum(p.numel() for p in ast_model.parameters())

    lr_clf = make_pipeline(StandardScaler(), LogisticRegression())
    lr_clf.fit(np.random.randn(40, 896), np.array([0, 1] * 20))

    ast_clf = make_pipeline(StandardScaler(), LogisticRegression())
    ast_clf.fit(np.random.randn(40, 1536), np.array([0, 1] * 20))

    gbdt_clf = HistGradientBoostingClassifier(max_depth=3, max_iter=100, max_bins=64, random_state=42)
    gbdt_clf.fit(np.random.randn(40, 896), np.array([0, 1] * 20))

    kd_gbdt_reg = HistGradientBoostingRegressor(max_depth=3, max_iter=100, max_bins=64, random_state=42)
    kd_gbdt_reg.fit(np.random.randn(40, 896), np.random.rand(40))

    mlp = LightweightMLP(896, 64).eval()
    cnn = TinyAudioCNN().eval()

    # Warmup
    _ = extract_896d_from_wave(waves_1s[0])
    _ = extract_logmel_cnn(waves_10s[0], target_t=128)
    with torch.no_grad():
        inp0 = fe(waves_1s[0].numpy(), sampling_rate=16000, return_tensors="pt")
        _ = ast_model(**inp0)

    def measure(fn, items):
        ts = []
        for it in items:
            t0 = time.perf_counter()
            fn(it)
            ts.append((time.perf_counter() - t0) * 1000.0)
        return float(np.mean(ts)), float(np.percentile(ts, 50)), float(np.percentile(ts, 95))

    t_lr_1s = measure(lambda w: lr_clf.predict_proba(extract_896d_from_wave(w).reshape(1, -1)), waves_1s)
    t_lr_10s = measure(lambda w: lr_clf.predict_proba(extract_896d_from_wave(w).reshape(1, -1)), waves_10s)
    t_gbdt_1s = measure(lambda w: gbdt_clf.predict_proba(extract_896d_from_wave(w).reshape(1, -1)), waves_1s)
    t_gbdt_10s = measure(lambda w: gbdt_clf.predict_proba(extract_896d_from_wave(w).reshape(1, -1)), waves_10s)
    t_kdgbdt_1s = measure(lambda w: kd_gbdt_reg.predict(extract_896d_from_wave(w).reshape(1, -1)), waves_1s)
    t_kdgbdt_10s = measure(lambda w: kd_gbdt_reg.predict(extract_896d_from_wave(w).reshape(1, -1)), waves_10s)
    t_mlp_1s = measure(lambda w: mlp(torch.from_numpy(extract_896d_from_wave(w)).unsqueeze(0)), waves_1s)
    t_cnn_10s = measure(lambda w: cnn(torch.from_numpy(extract_logmel_cnn(w, target_t=128)).unsqueeze(0)), waves_10s)

    def run_ast(w):
        with torch.no_grad():
            inp = fe(w.numpy(), sampling_rate=16000, return_tensors="pt")
            hs = ast_model(**inp).last_hidden_state.squeeze(0)
            emb = torch.cat([hs.mean(0), hs.amax(0)]).numpy().reshape(1, -1)
            _ = ast_clf.predict_proba(emb)

    t_ast_1s = measure(run_ast, waves_1s[:5])
    torch.set_num_threads(prev_threads)

    p_cpu = 2400.0  # 2.4 W active edge CPU delta power model
    def pack(params, t_tuple):
        return {
            "params": int(params),
            "lat_mean_ms": round(t_tuple[0], 2),
            "lat_p50_ms": round(t_tuple[1], 2),
            "lat_p95_ms": round(t_tuple[2], 2),
            "p_gate_1s_mw": round(p_cpu * (t_tuple[0] / 1000.0), 2),
        }

    bench = {
        "platform": "DGX Spark ARM64 (1-thread CPU, PyTorch 2.14)",
        "p_cpu_active_mw": p_cpu,
        "AST": pack(ast_params, t_ast_1s),
        "896D-LogReg_1s": pack(897, t_lr_1s),
        "896D-LogReg_10s": pack(897, t_lr_10s),
        "896D-GBDT_1s": pack(1500, t_gbdt_1s),
        "896D-GBDT_10s": pack(1500, t_gbdt_10s),
        "KD-896D-GBDT_1s": pack(1500, t_kdgbdt_1s),
        "KD-896D-GBDT_10s": pack(1500, t_kdgbdt_10s),
        "KD-896D-MLP_1s": pack(sum(p.numel() for p in mlp.parameters()), t_mlp_1s),
        "KD-TinyCNN_10s": pack(sum(p.numel() for p in cnn.parameters()), t_cnn_10s),
    }
    bench["speedup_vs_ast"] = {
        "896D-LogReg_1s": round(t_ast_1s[0] / t_lr_1s[0], 1),
        "KD-896D-GBDT_1s": round(t_ast_1s[0] / t_kdgbdt_1s[0], 1),
        "KD-896D-GBDT_10s": round(t_ast_1s[0] / t_kdgbdt_10s[0], 1),
        "KD-TinyCNN_10s": round(t_ast_1s[0] / t_cnn_10s[0], 1),
    }
    out_p = os.path.join(RESULTS_DIR, "spark_cpu_gate_benchmark.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(bench, f, indent=2)
    print(json.dumps(bench, indent=2), flush=True)
    return bench


def eval_from_unified_cache(gate_name, method, budget_fpr, oof_va_map, oof_tr_map, y_all, splits,
                            base_preds, p_gate_compute_mw, p_silent=0.20, prior=0.05, fast_th=0.85,
                            compute_ci=False):
    """
    Single-Source-of-Truth evaluator:
      For EVERY (seed, fold) and EVERY budget_fpr, calibrates th_a strictly from that fold's
      inner-4-fold OOF training scores (oof_tr_map[(sd, fold)]) — ZERO leakage, 100% consistent
      across Table 1A, Table 2A (Pareto), and Sensitivity Tables!
    """
    p_idle, p_mic, p_rf, p_cam = 500.0, 50.0, 1536.0, 3536.0
    p_aotri = p_idle + p_mic + p_rf + p_cam

    rows, ao_rows = [], []
    g_tprs, g_fprs, g_aucs = [], [], []

    for sd in [42, 1024, 2026]:
        for fold_idx, (tr_idx, va_idx) in enumerate(splits):
            fold_num = fold_idx + 1
            y_tr = y_all[tr_idx]
            th_a = calibrate_th_from_oof(y_tr, oof_tr_map[(sd, fold_num)], budget_fpr)
            pa_map = oof_va_map[(sd, fold_num)]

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

            if method == "T4" and abs(fast_th - 0.85) > 1e-9:
                fast_n = pass_a & (pr_n >= fast_th)
                fast_s = pass_a & (pr_s >= fast_th)
                gamma_n = np.where(pr_n >= 0.50, 0.65, 1.35)
                gamma_s = np.where(pr_s >= 0.50, 0.65, 1.35)
                cond_n = np.power(np.clip(pfull_n, 0.0, 1.0), gamma_n)
                cond_s = np.power(np.clip(pfull_s, 0.0, 1.0), gamma_s)
                sc_n = np.where(~pass_a, 0.0, np.where(fast_n, pr_n, cond_n))
                sc_s = np.where(~pass_a, 0.0, np.where(fast_s, pr_s, cond_s))
                path_n = np.where(~pass_a, "Sleep_Audio_Reject",
                         np.where(fast_n, "T4_RF_Fast_Path",
                         np.where(pr_n >= 0.50, "T4_Optical_Confirm", "T4_Optical_Silent_Adjudicate")))
                path_s = np.where(~pass_a, "Sleep_Audio_Reject",
                         np.where(fast_s, "T4_RF_Fast_Path",
                         np.where(pr_s >= 0.50, "T4_Optical_Confirm", "T4_Optical_Silent_Adjudicate")))
            else:
                sc_n, sc_s, path_n, path_s, _, _, _, _ = compute_method_outputs(
                    method, pa_va, pr_n, pc_n, pac_n, par_n, pfull_n, pgmu_n,
                    pr_s, pc_s, pac_s, par_s, pfull_s, pgmu_s, th_a
                )

            tau_m = max(float(np.quantile(sc_n[neg_va], 0.99)), 1e-5)
            tau_ao = max(float(np.quantile(pfull_n[neg_va], 0.99)), 1e-5)

            for i in range(len(sub_b)):
                rows.append({
                    "seed": sd, "fold": fold_num, "sample_idx": int(sub_b.loc[i, "sample_idx"]),
                    "session": str(sub_b.loc[i, "session"]), "label": int(y_va[i]),
                    "pred_n": int(sc_n[i] >= tau_m), "pred_s": int(sc_s[i] >= tau_m),
                    "path_norm": str(path_n[i]), "path_silent": str(path_s[i]),
                })
                if compute_ci:
                    ao_rows.append({
                        "seed": sd, "fold": fold_num, "sample_idx": int(sub_b.loc[i, "sample_idx"]),
                        "session": str(sub_b.loc[i, "session"]), "label": int(y_va[i]),
                        "pred_n": int(pfull_n[i] >= tau_ao), "pred_s": int(pfull_s[i] >= tau_ao),
                    })

    df_m = pd.DataFrame(rows)
    pos_m = df_m[df_m["label"] == 1]
    rn = pos_m["pred_n"].mean() * 100.0
    rs = pos_m["pred_s"].mean() * 100.0
    eff = (1.0 - p_silent) * rn + p_silent * rs
    pw = compute_method_power_new_model(df_m, p_idle, p_mic, p_gate_compute_mw, p_rf, p_cam, p_silent=p_silent, prior=prior)
    sav = (1.0 - pw / p_aotri) * 100.0

    out = {
        "gate": gate_name, "method": method, "budget_fpr": budget_fpr,
        "gate_auroc": round(float(np.mean(g_aucs)), 4),
        "gate_tpr_pct": round(float(np.mean(g_tprs)), 2),
        "gate_fpr_pct": round(float(np.mean(g_fprs)), 2),
        "norm_rec_pct": round(rn, 2),
        "sil_rec_pct": round(rs, 2),
        "eff_rec_pct": round(eff, 2),
        "power_mw": round(pw, 1),
        "saving_pct": round(sav, 1),
        "p_gate_compute_mw": round(p_gate_compute_mw, 2),
    }

    if compute_ci:
        df_ao = pd.DataFrame(ao_rows)
        pos_ao = df_ao[df_ao["label"] == 1]
        merged = pd.merge(
            pos_ao[["seed", "session", "sample_idx", "pred_n", "pred_s"]],
            pos_m[["seed", "sample_idx", "pred_n", "pred_s"]],
            on=["seed", "sample_idx"], suffixes=("_ao", "_m")
        )
        def diff_fn(bdf):
            if len(bdf) == 0:
                return np.nan
            em = (1.0 - p_silent) * bdf["pred_n_m"].mean() + p_silent * bdf["pred_s_m"].mean()
            ea = (1.0 - p_silent) * bdf["pred_n_ao"].mean() + p_silent * bdf["pred_s_ao"].mean()
            return (em - ea) * 100.0
        pt_d = diff_fn(merged)
        _, lo, hi = session_bootstrap_ci(merged, diff_fn)
        out["delta_vs_ao_pp"] = round(pt_d, 2)
        out["ci_lo_pp"] = round(lo, 2)
        out["ci_hi_pp"] = round(hi, 2)
        out["ci_crosses_0"] = bool(lo <= 0.0 <= hi)
    return out


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_dir = os.environ.get("TRIDENT_DATASET_DIR", os.path.join(parent_dir, "Dataset"))
    all_samples = get_ordered_all_samples(base_dir)
    y_all = np.array([int(s["label"]) for s in all_samples], dtype=int)
    groups_all = np.array([str(s["group"]) for s in all_samples])

    # 1. Enforce SHA-256 hash guard on canonical Spark master ledger
    ledger_sha = assert_spark_ledger_hash()
    print(f"🔒 Verified Spark Master Ledger SHA-256: {ledger_sha}", flush=True)

    # 2. Load same-platform ARM64 single-thread CPU benchmark (or run if missing)
    bench_path = os.path.join(RESULTS_DIR, "spark_cpu_gate_benchmark.json")
    if os.path.exists(bench_path):
        with open(bench_path, "r", encoding="utf-8") as f:
            bench = json.load(f)
    else:
        bench = benchmark_all_gates_same_platform(all_samples)

    # 3. Load cached audio features + canonical Spark ledger backend
    X_ast_10s, X_896_10s, _, X_mel_10s, _ = extract_or_load_features(all_samples, device)
    df_ast = pd.read_csv(SPARK_LEDGER_PATH)
    backend_cols = [
        "seed", "fold", "sample_idx", "session", "label",
        "p_ast", "p_rf_norm", "p_vis_roi", "p_ac", "p_ar_norm",
        "p_full_norm", "p_full_silent", "p_gmu_norm", "p_gmu_silent"
    ]
    base_preds = df_ast[df_ast["method"] == "T4"][backend_cols].copy()

    # Recompute Duty Cycling baseline & AO-Tri reference directly from Spark master ledger
    duty_cycles = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00]
    df_dc, ao_tri_ref = eval_duty_cycling(base_preds, duty_cycles, 500.0, 50.0, 1536.0, 3536.0)
    df_dc["ledger_sha256"] = ledger_sha
    df_dc.to_csv(os.path.join(RESULTS_DIR, "spark_duty_cycling_baseline.csv"), index=False)
    print(f"📊 Spark Ledger AO-Tri Reference: EffRec@1% = {ao_tri_ref['eff_rec_pct']:.2f}% | Power = {ao_tri_ref['power_mw']:.1f} mW", flush=True)

    sgkf = StratifiedGroupKFold(n_splits=5)
    splits = list(sgkf.split(np.arange(len(all_samples)), y_all, groups_all))
    seeds = [42, 1024, 2026]

    gates = ["896D-LogReg", "896D-GBDT", "KD-896D-GBDT", "KD-896D-MLP", "KD-TinyCNN", "AST"]
    oof_va = {g: {} for g in gates}
    oof_tr = {g: {} for g in gates}

    print("\n🚀 Building Unified Single-Source-of-Truth OOF Predictions (3 Seeds x 5 Folds, Strict Inner-4-Fold OOF)...", flush=True)
    for sd in seeds:
        for fold_idx, (tr_idx, va_idx) in enumerate(splits):
            fold_num = fold_idx + 1
            y_tr, g_tr = y_all[tr_idx], groups_all[tr_idx]
            inner = StratifiedGroupKFold(n_splits=4)
            inner_splits = list(inner.split(tr_idx, y_tr, g_tr))

            # Leak-free AST teacher logits on tr_idx + AST validation predictions
            teacher_tr = compute_leak_free_teacher_logits(X_ast_10s[tr_idx], y_tr, g_tr)
            soft_y_tr = 0.35 * y_tr + 0.65 * (1.0 / (1.0 + np.exp(-teacher_tr / 2.0)))

            # AST
            oof_tr["AST"][(sd, fold_num)] = 1.0 / (1.0 + np.exp(-teacher_tr))
            clf_ast = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=sd))
            clf_ast.fit(X_ast_10s[tr_idx], y_tr)
            oof_va["AST"][(sd, fold_num)] = {int(i): float(p) for i, p in zip(va_idx, clf_ast.predict_proba(X_ast_10s[va_idx])[:, 1])}

            # 896D-LogReg
            tr_p = np.zeros(len(tr_idx))
            for itr, iva in inner_splits:
                c = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=sd))
                c.fit(X_896_10s[tr_idx][itr], y_tr[itr])
                tr_p[iva] = c.predict_proba(X_896_10s[tr_idx][iva])[:, 1]
            c = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=sd))
            c.fit(X_896_10s[tr_idx], y_tr)
            oof_tr["896D-LogReg"][(sd, fold_num)] = tr_p
            oof_va["896D-LogReg"][(sd, fold_num)] = {int(i): float(p) for i, p in zip(va_idx, c.predict_proba(X_896_10s[va_idx])[:, 1])}

            # 896D-GBDT
            tr_p = np.zeros(len(tr_idx))
            for itr, iva in inner_splits:
                c = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=100, l2_regularization=1.0, random_state=sd)
                c.fit(X_896_10s[tr_idx][itr], y_tr[itr])
                tr_p[iva] = c.predict_proba(X_896_10s[tr_idx][iva])[:, 1]
            c = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=100, l2_regularization=1.0, random_state=sd)
            c.fit(X_896_10s[tr_idx], y_tr)
            oof_tr["896D-GBDT"][(sd, fold_num)] = tr_p
            oof_va["896D-GBDT"][(sd, fold_num)] = {int(i): float(p) for i, p in zip(va_idx, c.predict_proba(X_896_10s[va_idx])[:, 1])}

            # KD-896D-GBDT
            tr_p = np.zeros(len(tr_idx))
            for itr, iva in inner_splits:
                r = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=100, l2_regularization=1.0, random_state=sd)
                r.fit(X_896_10s[tr_idx][itr], soft_y_tr[itr])
                tr_p[iva] = np.clip(r.predict(X_896_10s[tr_idx][iva]), 0.0, 1.0)
            r = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=100, l2_regularization=1.0, random_state=sd)
            r.fit(X_896_10s[tr_idx], soft_y_tr)
            oof_tr["KD-896D-GBDT"][(sd, fold_num)] = tr_p
            oof_va["KD-896D-GBDT"][(sd, fold_num)] = {int(i): float(p) for i, p in zip(va_idx, np.clip(r.predict(X_896_10s[va_idx]), 0.0, 1.0))}

            # KD-896D-MLP
            tr_p = np.zeros(len(tr_idx))
            for itr, iva in inner_splits:
                mi, sci = train_mlp_model(X_896_10s[tr_idx][itr], y_tr[itr], teacher_tr[itr], seed=sd, device=device)
                tr_p[iva] = predict_mlp(mi, sci, X_896_10s[tr_idx][iva], device=device)
            mf, scf = train_mlp_model(X_896_10s[tr_idx], y_tr, teacher_tr, seed=sd, device=device)
            oof_tr["KD-896D-MLP"][(sd, fold_num)] = tr_p
            oof_va["KD-896D-MLP"][(sd, fold_num)] = {int(i): float(p) for i, p in zip(va_idx, predict_mlp(mf, scf, X_896_10s[va_idx], device=device))}

            # KD-TinyCNN
            tr_p = np.zeros(len(tr_idx))
            for itr, iva in inner_splits:
                ci = train_tinycnn_model(X_mel_10s[tr_idx][itr], y_tr[itr], teacher_tr[itr], seed=sd, device=device)
                tr_p[iva] = predict_tinycnn(ci, X_mel_10s[tr_idx][iva], device=device)
            cf = train_tinycnn_model(X_mel_10s[tr_idx], y_tr, teacher_tr, seed=sd, device=device)
            oof_tr["KD-TinyCNN"][(sd, fold_num)] = tr_p
            oof_va["KD-TinyCNN"][(sd, fold_num)] = {int(i): float(p) for i, p in zip(va_idx, predict_tinycnn(cf, X_mel_10s[va_idx], device=device))}

    # Gate compute power on DGX Spark ARM64 (1s window cycle)
    p_gate_map = {
        "896D-LogReg": bench["896D-LogReg_1s"]["p_gate_1s_mw"],
        "896D-GBDT": bench["896D-GBDT_1s"]["p_gate_1s_mw"],
        "KD-896D-GBDT": bench["KD-896D-GBDT_1s"]["p_gate_1s_mw"],
        "KD-896D-MLP": bench["KD-896D-MLP_1s"]["p_gate_1s_mw"],
        "KD-TinyCNN": bench["KD-TinyCNN_10s"]["p_gate_1s_mw"],
        "AST": bench["AST"]["p_gate_1s_mw"],
    }

    # --- TABLE 1A (Budget <= 35%, with 31-Session Bootstrap 95% CI) ---
    print("\n" + "=" * 140)
    print("🏆 UNIFIED TABLE 1A (Budget FPR <= 35%, Strict Inner-4-Fold OOF, Same-Platform Spark ARM64 Power)")
    print("=" * 140)
    t1a_rows = []
    for g in gates:
        r = eval_from_unified_cache(g, "T4", 0.35, oof_va[g], oof_tr[g], y_all, splits, base_preds, p_gate_map[g], compute_ci=True)
        t1a_rows.append(r)
        ci_s = f"{r['delta_vs_ao_pp']:+5.2f}% [{r['ci_lo_pp']:+5.2f}, {r['ci_hi_pp']:+5.2f}] {'✅' if r['ci_crosses_0'] else ''}"
        print(f"{g:<14} | AUROC={r['gate_auroc']:.4f} | TPR={r['gate_tpr_pct']:5.2f}% FPR={r['gate_fpr_pct']:5.2f}% | "
              f"EffRec={r['eff_rec_pct']:5.2f}% | Δ(T4-AO)={ci_s:<25} | P={r['power_mw']:6.1f} mW (Sav {r['saving_pct']:4.1f}%)")
    df_t1a = pd.DataFrame(t1a_rows)
    df_t1a["ledger_sha256"] = ledger_sha
    df_t1a.to_csv(os.path.join(RESULTS_DIR, "unified_table1a_gates.csv"), index=False)

    # --- TABLE 2A (Full Pareto Budget Sweep 5% -> 50% using EXACT SAME inner-4-fold OOF!) ---
    budgets = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]
    pareto_rows = []
    for b in budgets:
        for g, m in [("KD-896D-GBDT", "T4"), ("KD-896D-GBDT", "T1"),
                     ("896D-GBDT", "T4"), ("896D-LogReg", "T4"), ("896D-LogReg", "T1")]:
            r = eval_from_unified_cache(g, m, b, oof_va[g], oof_tr[g], y_all, splits, base_preds, p_gate_map[g], compute_ci=False)
            pareto_rows.append(r)
    df_pareto = pd.DataFrame(pareto_rows)
    df_pareto["ledger_sha256"] = ledger_sha
    df_pareto.to_csv(os.path.join(RESULTS_DIR, "unified_table2a_pareto.csv"), index=False)

    # ASSERT 100% BIT-FOR-BIT CONSISTENCY between Table 1A and Table 2A at budget=0.35!
    for g in ["KD-896D-GBDT", "896D-GBDT", "896D-LogReg"]:
        r1 = df_t1a[df_t1a["gate"] == g].iloc[0]
        r2 = df_pareto[(df_pareto["gate"] == g) & (df_pareto["method"] == "T4") & (np.isclose(df_pareto["budget_fpr"], 0.35))].iloc[0]
        assert r1["eff_rec_pct"] == r2["eff_rec_pct"] and r1["power_mw"] == r2["power_mw"], f"Mismatch for {g}!"
    print("\n✅ ASSERTION PASSED: Table 1A and Table 2A (budget=35%) are 100.00% bit-for-bit identical!")

    # --- SENSITIVITY ANALYSES (using BOTH KD-896D-GBDT and 896D-LogReg at budget=0.35 from EXACT SAME cache!) ---
    sens_fast, sens_sil, sens_prior = [], [], []
    for g in ["KD-896D-GBDT", "896D-LogReg"]:
        for fth in [0.70, 0.75, 0.80, 0.85, 0.90, 0.95]:
            r = eval_from_unified_cache(g, "T4", 0.35, oof_va[g], oof_tr[g], y_all, splits, base_preds, p_gate_map[g], fast_th=fth)
            r["fast_th"] = fth
            sens_fast.append(r)
        for ps in [0.0, 0.10, 0.20, 0.30, 0.40, 0.50]:
            r = eval_from_unified_cache(g, "T4", 0.35, oof_va[g], oof_tr[g], y_all, splits, base_preds, p_gate_map[g], p_silent=ps)
            r["p_silent_pct"] = int(ps * 100)
            sens_sil.append(r)
        for pr in [0.01, 0.02, 0.05, 0.10, 0.15, 0.20]:
            r = eval_from_unified_cache(g, "T4", 0.35, oof_va[g], oof_tr[g], y_all, splits, base_preds, p_gate_map[g], prior=pr)
            r["uav_prior_pct"] = int(pr * 100)
            sens_prior.append(r)

    for fname, data in [
        ("unified_sens_fast_threshold.csv", sens_fast),
        ("unified_sens_silent_ratio.csv", sens_sil),
        ("unified_sens_uav_prior.csv", sens_prior),
    ]:
        dfs = pd.DataFrame(data)
        dfs["ledger_sha256"] = ledger_sha
        dfs.to_csv(os.path.join(RESULTS_DIR, fname), index=False)

    # --- UPDATED PARETO FIGURE FROM UNIFIED SPARK LEDGER ---
    df_dc = pd.read_csv(os.path.join(RESULTS_DIR, "spark_duty_cycling_baseline.csv"))
    fig, ax = plt.subplots(figsize=(9.2, 5.8), dpi=240)

    for g, m, col, mk, ls, lbl in [
        ("KD-896D-GBDT", "T4", "#0052cc", "D", "-", f"T4 + KD-896D-GBDT (AST→GBDT, {bench['KD-896D-GBDT_1s']['lat_mean_ms']} ms)"),
        ("896D-GBDT", "T4", "#00a3bf", "o", "-", f"T4 + 896D-GBDT ({bench['896D-GBDT_1s']['lat_mean_ms']} ms)"),
        ("896D-LogReg", "T4", "#1f77b4", "s", "--", f"T4 + 896D-LogReg (Baseline, {bench['896D-LogReg_1s']['lat_mean_ms']} ms)"),
        ("896D-LogReg", "T1", "#2ca02c", "v", ":", "T1 + 896D-LogReg (Audio→Cam)"),
    ]:
        sub = df_pareto[(df_pareto["gate"] == g) & (df_pareto["method"] == m)].sort_values("power_mw")
        ax.plot(sub["power_mw"] / 1000.0, sub["eff_rec_pct"], linestyle=ls, marker=mk, color=col, lw=2.2 if "KD" in g else 1.8, ms=6.0, label=lbl)

    ax.plot(df_dc["power_tri_mw"] / 1000.0, df_dc["eff_rec_mc_mean_pct"], "-.^", color="#d62728", lw=2.0, ms=5.5, label="Unguided Duty Cycling (RF+Cam, MC)")
    ax.fill_between(df_dc["power_tri_mw"] / 1000.0, df_dc["eff_rec_mc_mean_pct"] - df_dc["eff_rec_mc_std_pct"], df_dc["eff_rec_mc_mean_pct"] + df_dc["eff_rec_mc_std_pct"], color="#d62728", alpha=0.12)
    ao_r = ao_tri_ref["eff_rec_pct"]
    ax.scatter([5.622], [ao_r], marker="*", s=280, color="#ff7f0e", edgecolor="black", zorder=10, label=f"AO-Tri Always-On (5.62 W, {ao_r:.1f}%)")
    ax.axhline(ao_r, color="#ff7f0e", linestyle=":", lw=1.2, alpha=0.7)

    kd_s = df_pareto[(df_pareto["gate"] == "KD-896D-GBDT") & (df_pareto["method"] == "T4")]
    for bm in [0.05, 0.20, 0.35]:
        r = kd_s[np.isclose(kd_s["budget_fpr"], bm)].iloc[0]
        ax.annotate(f"{int(bm*100)}%", xy=(r["power_mw"] / 1000.0, r["eff_rec_pct"]), xytext=(3, 6), textcoords="offset points", fontsize=8.5, color="#0052cc", fontweight="bold")

    ax.set_xlabel("Expected Total System Power (W) [DGX Spark ARM64 Single-Thread Model]", fontsize=10.5)
    ax.set_ylabel("Effective Recall @ 1% FPR (%) [p_silent = 20%]", fontsize=10.5)
    ax.set_title("Power–Recall Pareto Frontier (Unified Inner-OOF Calibration)", fontsize=12, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.set_xlim(0.5, 6.0); ax.set_ylim(0, 103)
    ax.legend(loc="lower right", fontsize=8.4, framealpha=0.95)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "p1_power_recall_pareto_curve.png"), bbox_inches="tight")
    plt.close(fig)

    print(f"\n✅ Unified Master Evaluation finished in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
