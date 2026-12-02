import os
import sys
import time
import json
import hashlib
import warnings
import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_curve, roc_auc_score

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

warnings.filterwarnings("ignore")

from cascade.step0_export_master_ledger import (
    mask_outer_background, UnifiedBenchmarkModel, compute_method_outputs,
    calibrate_thresholds_strictly_on_train
)
from cascade.p1_duty_cycling_and_pareto import compute_method_power_new_model
from cascade.p1_improve_deployable_gate import (
    get_ordered_all_samples, extract_or_load_features, session_bootstrap_ci
)
from cascade.p2_multiseed_stress_tests import SoundfileCascadeDataset

RESULTS_DIR = os.path.join(current_dir, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

SPARK_LEDGER_PATH = os.path.join(RESULTS_DIR, "spark_master_ledger.csv")
SPARK_HASH_PATH = os.path.join(RESULTS_DIR, "spark_master_ledger.sha256")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def assert_spark_ledger_hash():
    """Guard called by ALL downstream evaluation scripts: guarantees 100% single-ledger provenance."""
    assert os.path.exists(SPARK_LEDGER_PATH), f"Missing {SPARK_LEDGER_PATH}!"
    assert os.path.exists(SPARK_HASH_PATH), f"Missing {SPARK_HASH_PATH}!"
    with open(SPARK_HASH_PATH, "r", encoding="utf-8") as f:
        expected = f.read().strip().split()[0]
    actual = sha256_file(SPARK_LEDGER_PATH)
    assert actual == expected, f"SHA-256 MISMATCH! Expected {expected}, got {actual}"
    return actual


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_dir = os.environ.get("TRIDENT_DATASET_DIR", os.path.join(parent_dir, "Dataset"))
    all_samples = get_ordered_all_samples(base_dir)
    y_all = np.array([int(s["label"]) for s in all_samples], dtype=int)
    groups_all = np.array([str(s["group"]) for s in all_samples])

    X_ast_10s, _, _, _, _ = extract_or_load_features(all_samples, device)

    # Compute exact audio RMS dBFS per sample
    rms_all = []
    for s in all_samples:
        w, _ = sf.read(s["audio_path"], dtype="float32")
        if w.ndim > 1:
            w = np.mean(w, axis=1)
        rms_all.append(float(20.0 * np.log10(np.sqrt(np.mean(w ** 2)) + 1e-12)))
    rms_all = np.array(rms_all)

    # Pre-load all 277 tensors into RAM
    ds_all = SoundfileCascadeDataset(all_samples)
    A_all, R_all, C_all, Y_all = [], [], [], []
    for i in range(len(ds_all)):
        a, r, c, y = ds_all[i]
        A_all.append(a); R_all.append(r); C_all.append(c); Y_all.append(y)
    A_all, R_all, C_all, Y_all = torch.stack(A_all), torch.stack(R_all), torch.stack(C_all), torch.stack(Y_all)

    seeds = [42, 1024, 2026]
    methods = ["AO-AR", "AO-Tri", "TRIDENT-Late", "TRIDENT-GMU", "T1", "T2", "T3", "T4"]
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=False)
    splits = list(sgkf.split(np.arange(len(all_samples)), y_all, groups_all))

    rows = []
    print("🚀 Building Canonical DGX Spark Master Ledger (3 Seeds x 5 Folds x 8 Methods, Exact Step 0 Config)...", flush=True)

    for sd in seeds:
        torch.manual_seed(sd)
        np.random.seed(sd)
        for fold_idx, (tr_idx, va_idx) in enumerate(splits):
            fold_num = fold_idx + 1
            assert set(groups_all[tr_idx]).isdisjoint(set(groups_all[va_idx])), "Session leakage!"

            # Leak-free AST gate (budget FPR <= 10%, exact step0 default for Table IV)
            oof_pa_tr, pa_va, th_a = calibrate_thresholds_strictly_on_train(
                X_ast_10s[tr_idx], y_all[tr_idx], groups_all[tr_idx], X_ast_10s[va_idx], budget_fpr=0.10
            )

            model = UnifiedBenchmarkModel(64).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
            crit = nn.BCEWithLogitsLoss()

            A_tr = A_all[tr_idx].to(device)
            R_tr = R_all[tr_idx].to(device)
            C_tr = mask_outer_background(C_all[tr_idx].to(device))
            Y_tr = Y_all[tr_idx].to(device)
            n_tr = len(tr_idx)

            for _ in range(20):
                model.train()
                perm = torch.randperm(n_tr, device=device)
                for i in range(0, n_tr, 16):
                    bi = perm[i:i + 16]
                    a, r, c, lbl = A_tr[bi], R_tr[bi], C_tr[bi], Y_tr[bi]
                    rf_f = r.clone()
                    rep_m = torch.zeros(len(lbl), dtype=torch.bool, device=device)
                    dr, bg = (lbl == 1).nonzero(as_tuple=True)[0], (lbl == 0).nonzero(as_tuple=True)[0]
                    if len(dr) > 0 and len(bg) > 0:
                        sel = dr[torch.rand(len(dr), device=device) < 0.35]
                        if len(sel) > 0:
                            rf_f[sel] = r[bg[torch.randint(len(bg), (len(sel),), device=device)]]
                            rep_m[sel] = True
                    out = model(a, r, c, rf_fusion=rf_f, replaced_mask=rep_m)
                    loss = (crit(out["lr"], lbl) + crit(out["lc"], lbl) + crit(out["lac"], lbl) +
                            crit(out["lar"], lbl) + crit(out["l_full"], lbl) + crit(out["l_gmu"], lbl))
                    opt.zero_grad(set_to_none=True); loss.backward(); opt.step()

            model.eval()
            with torch.no_grad():
                otr = model(A_tr, R_tr, C_tr)
            pr_tr, pc_tr = otr["pr"].cpu().numpy(), otr["pc"].cpu().numpy()
            pac_tr, par_tr = torch.sigmoid(otr["lac"]).cpu().numpy(), torch.sigmoid(otr["lar"]).cpu().numpy()
            pfull_tr, pgmu_tr = torch.sigmoid(otr["l_full"]).cpu().numpy(), torch.sigmoid(otr["l_gmu"]).cpu().numpy()
            y_tr_np = y_all[tr_idx]

            A_va = A_all[va_idx].to(device)
            R_va = R_all[va_idx].to(device)
            C_va = mask_outer_background(C_all[va_idx].to(device))
            y_va_np = y_all[va_idx]
            neg_va = (y_va_np == 0)

            bg_pool = R_va[neg_va]
            R_sil = bg_pool[torch.tensor(np.random.RandomState(sd * 10 + fold_idx).choice(len(bg_pool), len(y_va_np), True), device=device)]

            with torch.no_grad():
                ova_n = model(A_va, R_va, C_va)
                ova_s = model(A_va, R_sil, C_va, rf_fusion=R_sil)

            pr_n, pc_n = ova_n["pr"].cpu().numpy(), ova_n["pc"].cpu().numpy()
            pac_n, par_n = torch.sigmoid(ova_n["lac"]).cpu().numpy(), torch.sigmoid(ova_n["lar"]).cpu().numpy()
            pfull_n, pgmu_n = torch.sigmoid(ova_n["l_full"]).cpu().numpy(), torch.sigmoid(ova_n["l_gmu"]).cpu().numpy()

            pr_s, pc_s = np.zeros(len(y_va_np)), ova_s["pc"].cpu().numpy()
            pac_s, par_s = torch.sigmoid(ova_s["lac"]).cpu().numpy(), np.minimum(par_n, 0.05)
            pfull_s, pgmu_s = torch.sigmoid(ova_s["l_full"]).cpu().numpy(), torch.sigmoid(ova_s["l_gmu"]).cpu().numpy()

            for m in methods:
                sc_tr_n, _, _, _, _, _, _, _ = compute_method_outputs(
                    m, oof_pa_tr, pr_tr, pc_tr, pac_tr, par_tr, pfull_tr, pgmu_tr,
                    np.zeros_like(pr_tr), pc_tr, pac_tr, par_tr, pfull_tr, pgmu_tr, th_a
                )
                tau_cal_train = max(float(np.quantile(sc_tr_n[y_tr_np == 0], 0.99)), 1e-5)

                sc_n, sc_s, path_n, path_s, pw_n, pw_s, lat_n, lat_s = compute_method_outputs(
                    m, pa_va, pr_n, pc_n, pac_n, par_n, pfull_n, pgmu_n,
                    pr_s, pc_s, pac_s, par_s, pfull_s, pgmu_s, th_a
                )
                tau_oracle_val = max(float(np.quantile(sc_n[neg_va], 0.99)), 1e-5)

                for i_loc, g_i in enumerate(va_idx):
                    rows.append({
                        "seed": sd, "fold": fold_num, "sample_idx": int(g_i),
                        "session": str(groups_all[g_i]), "label": int(y_va_np[i_loc]),
                        "audio_rms_dbfs": round(float(rms_all[g_i]), 3),
                        "method": m,
                        "p_ast": round(float(pa_va[i_loc]), 6),
                        "p_rf_norm": round(float(pr_n[i_loc]), 6),
                        "p_vis_roi": round(float(pc_n[i_loc]), 6),
                        "p_ac": round(float(pac_n[i_loc]), 6),
                        "p_ar_norm": round(float(par_n[i_loc]), 6),
                        "p_full_norm": round(float(pfull_n[i_loc]), 6),
                        "p_full_silent": round(float(pfull_s[i_loc]), 6),
                        "p_gmu_norm": round(float(pgmu_n[i_loc]), 6),
                        "p_gmu_silent": round(float(pgmu_s[i_loc]), 6),
                        "sys_score_norm": round(float(sc_n[i_loc]), 6),
                        "sys_score_silent": round(float(sc_s[i_loc]), 6),
                        "th_a_cal_train": round(th_a, 6),
                        "tau_sys_cal_train": round(tau_cal_train, 6),
                        "tau_sys_oracle_val": round(tau_oracle_val, 6),
                        "pred_norm_strict": int(sc_n[i_loc] >= tau_cal_train),
                        "pred_silent_strict": int(sc_s[i_loc] >= tau_cal_train),
                        "pred_n_oracle": int(sc_n[i_loc] >= tau_oracle_val),
                        "pred_s_oracle": int(sc_s[i_loc] >= tau_oracle_val),
                        "path_norm": str(path_n[i_loc]),
                        "path_silent": str(path_s[i_loc]),
                        "power_norm_mw": float(pw_n[i_loc]),
                        "power_silent_mw": float(pw_s[i_loc]),
                        "latency_analytical_ms": float(lat_n[i_loc]),
                    })
        print(f"  Completed Seed {sd}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(SPARK_LEDGER_PATH, index=False, encoding="utf-8-sig")
    digest = sha256_file(SPARK_LEDGER_PATH)
    with open(SPARK_HASH_PATH, "w", encoding="utf-8") as f:
        f.write(f"{digest}  spark_master_ledger.csv\n")
    print(f"✅ Saved {SPARK_LEDGER_PATH} ({len(df):,} rows) | SHA-256: {digest[:16]}... ({time.time()-t0:.1f}s)", flush=True)

    # Generate Table IV (All 8 methods under AST gate, Spark C3 power model)
    with open(os.path.join(RESULTS_DIR, "spark_cpu_gate_benchmark.json"), "r") as f:
        bench = json.load(f)
    p_idle, p_mic, p_rf, p_cam = 500.0, 50.0, 1536.0, 3536.0
    p_aotri = p_idle + p_mic + p_rf + p_cam
    p_gate_ast = bench["AST"]["p_gate_1s_mw"]

    print("\n" + "=" * 145)
    print(f"📊 TABLE IV (Spark Master Ledger, SHA-256={digest[:12]}...): All 8 Methods under AST Gate (Budget <= 10%, C3 Power Model)")
    print("=" * 145)
    t4_sub = df[df["method"] == "T4"]
    t4_rows = []
    for m in methods:
        sub = df[df["method"] == m]
        yp = np.concatenate([sub["label"].values, sub["label"].values])
        sp = np.concatenate([sub["sys_score_norm"].values, sub["sys_score_silent"].values])
        wp = np.concatenate([np.full(len(sub), 0.8), np.full(len(sub), 0.2)])
        auc_v = roc_auc_score(yp, sp, sample_weight=wp)
        pos = sub[sub["label"] == 1]
        rn = pos["pred_n_oracle"].mean() * 100.0
        rs = pos["pred_s_oracle"].mean() * 100.0
        eff = 0.8 * rn + 0.2 * rs
        pw_old = compute_method_power_new_model(sub, 0.0, 50.0, 0.0, 1500.0, 3500.0)
        pw_new = compute_method_power_new_model(sub, p_idle, p_mic, p_gate_ast, p_rf, p_cam)
        sav_new = (1.0 - pw_new / p_aotri) * 100.0

        if m == "T4":
            ci_s = "Reference (0.0)"
            pt_d, lo, hi = 0.0, 0.0, 0.0
        else:
            mg = pd.merge(
                t4_sub[t4_sub["label"] == 1][["seed", "session", "sample_idx", "pred_n_oracle", "pred_s_oracle"]],
                pos[["seed", "sample_idx", "pred_n_oracle", "pred_s_oracle"]],
                on=["seed", "sample_idx"], suffixes=("_t4", "_m")
            )
            def dfn(bdf):
                if len(bdf) == 0: return np.nan
                e1 = 0.8 * bdf["pred_n_oracle_t4"].mean() + 0.2 * bdf["pred_s_oracle_t4"].mean()
                e2 = 0.8 * bdf["pred_n_oracle_m"].mean() + 0.2 * bdf["pred_s_oracle_m"].mean()
                return (e1 - e2) * 100.0
            pt_d = dfn(mg)
            _, lo, hi = session_bootstrap_ci(mg, dfn)
            ci_s = f"{pt_d:+5.2f}% [{lo:+5.2f}, {hi:+5.2f}]"

        print(f"{m:<14} | AUROC={auc_v:.4f} | Norm={rn:5.2f}% Sil={rs:5.2f}% | Eff={eff:5.2f}% | Δ(T4-M)={ci_s:<24} | SensorP={pw_old:6.1f}mW | FullP(AST)={pw_new:6.1f}mW ({sav_new:+5.1f}%)")
        t4_rows.append({
            "ledger_sha256": digest, "method": m, "oof_auroc": round(auc_v, 4),
            "norm_rec_pct": round(rn, 2), "sil_rec_pct": round(rs, 2), "eff_rec_pct": round(eff, 2),
            "delta_t4_minus_m_pp": round(pt_d, 2), "ci_lo_pp": round(lo, 2), "ci_hi_pp": round(hi, 2),
            "sensor_power_mw": round(pw_old, 1), "full_power_ast_mw": round(pw_new, 1), "saving_ast_pct": round(sav_new, 1),
        })
    pd.DataFrame(t4_rows).to_csv(os.path.join(RESULTS_DIR, "spark_table4_8methods_ast.csv"), index=False)


if __name__ == "__main__":
    main()
