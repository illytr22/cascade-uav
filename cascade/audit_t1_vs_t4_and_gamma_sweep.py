"""
Two Targeted Audits on Canonical DGX Spark Master Ledger (SHA-256 Verified):
  1. T1 vs T4 Sample-by-Sample Rescue Audit:
       - Are T4's recall gains over T1 concentrated on camera-weak clips (low p_vis_roi)?
       - Stratified recall of T1 vs T4 by camera confidence (p_vis_roi < 0.5, 0.5-0.85, >= 0.85)
         under both AST (Table IV, bud<=10%) and KD-896D-GBDT (Table 1A, bud<=35%).
       - Hardware-aware topology implication for Profile B (PlutoSDR 1.5W >> OV2640 125mW).
  2. Gamma Exponent Sensitivity Sweep (gamma in [0.50, 1.50]):
       - Evaluates T4 (both AST bud<=10% and KD-896D-GBDT bud<=35%) under Oracle@1% and Strict OOF
         across symmetric (gamma_hi, gamma_lo) pairs from (0.50, 1.50) through (1.00, 1.00) [no gamma]
         to (1.50, 0.50), checking stability of Norm/Sil/Eff Recall and Actual FPR.
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import StratifiedGroupKFold

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

warnings.filterwarnings("ignore")

from cascade.build_spark_master_ledger import assert_spark_ledger_hash, SPARK_LEDGER_PATH
from cascade.p1_improve_deployable_gate import get_ordered_all_samples, extract_or_load_features, calibrate_th_from_oof

RESULTS_DIR = os.path.join(current_dir, "results")


def eval_t4_gamma(base_df, pass_a_mask, gamma_hi, gamma_lo, fast_th=0.85):
    """Evaluate T4 on base_df (3 seeds x 5 folds) for arbitrary (gamma_hi, gamma_lo)."""
    pr_n = base_df["p_rf_norm"].values
    pfull_n = base_df["p_full_norm"].values
    pfull_s = base_df["p_full_silent"].values
    pr_s = np.zeros_like(pr_n)
    y = base_df["label"].values.astype(int)

    fast_n = pass_a_mask & (pr_n >= fast_th)
    fast_s = pass_a_mask & (pr_s >= fast_th)

    gn = np.where(pr_n >= 0.50, gamma_hi, gamma_lo)
    gs = np.where(pr_s >= 0.50, gamma_hi, gamma_lo)
    sc_n = np.where(~pass_a_mask, 0.0, np.where(fast_n, pr_n, np.power(np.clip(pfull_n, 0, 1), gn)))
    sc_s = np.where(~pass_a_mask, 0.0, np.where(fast_s, pr_s, np.power(np.clip(pfull_s, 0, 1), gs)))

    # 1. Oracle @ 1% FPR per (seed, fold)
    pred_n_or = np.zeros(len(base_df), dtype=int)
    pred_s_or = np.zeros(len(base_df), dtype=int)
    # 2. Strict outer-4-fold OOF @ 1% FPR per (seed, fold)
    pred_n_st = np.zeros(len(base_df), dtype=int)
    pred_s_st = np.zeros(len(base_df), dtype=int)

    for sd in [42, 1024, 2026]:
        m_sd = (base_df["seed"].values == sd)
        for f in [1, 2, 3, 4, 5]:
            m_va = m_sd & (base_df["fold"].values == f)
            m_tr = m_sd & (base_df["fold"].values != f)
            tau_or = max(float(np.quantile(sc_n[m_va & (y == 0)], 0.99)), 1e-5)
            tau_st = max(float(np.quantile(sc_n[m_tr & (y == 0)], 0.99)), 1e-5)
            pred_n_or[m_va] = (sc_n[m_va] >= tau_or).astype(int)
            pred_s_or[m_va] = (sc_s[m_va] >= tau_or).astype(int)
            pred_n_st[m_va] = (sc_n[m_va] >= tau_st).astype(int)
            pred_s_st[m_va] = (sc_s[m_va] >= tau_st).astype(int)

    pos = (y == 1); neg = (y == 0)
    rn_or, rs_or = pred_n_or[pos].mean() * 100.0, pred_s_or[pos].mean() * 100.0
    eff_or = 0.8 * rn_or + 0.2 * rs_or
    rn_st, rs_st = pred_n_st[pos].mean() * 100.0, pred_s_st[pos].mean() * 100.0
    eff_st = 0.8 * rn_st + 0.2 * rs_st
    fpr_st = pred_n_st[neg].mean() * 100.0
    return {
        "oracle_norm_rec": round(rn_or, 2), "oracle_sil_rec": round(rs_or, 2), "oracle_eff_rec": round(eff_or, 2),
        "strict_norm_rec": round(rn_st, 2), "strict_sil_rec": round(rs_st, 2), "strict_eff_rec": round(eff_st, 2),
        "strict_fpr_pct": round(fpr_st, 2),
    }


def main():
    ledger_sha = assert_spark_ledger_hash()
    print(f"🔒 Verified Spark Master Ledger SHA-256: {ledger_sha}", flush=True)
    df = pd.read_csv(SPARK_LEDGER_PATH)

    # =========================================================================
    # PART 1: T1 vs T4 SAMPLE-BY-SAMPLE AUDIT (Camera Confidence Stratification)
    # =========================================================================
    print("\n" + "=" * 125)
    print("🔍 AUDIT 1: Is T4's Recall Gain Over T1 Concentrated on Camera-Weak Clips (Low p_vis_roi)?")
    print("=" * 125)

    # 1A. AST Gate (Table IV, budget <= 10%) directly from spark_master_ledger.csv
    t1_ast = df[df["method"] == "T1"].sort_values(["seed", "fold", "sample_idx"]).reset_index(drop=True)
    t4_ast = df[df["method"] == "T4"].sort_values(["seed", "fold", "sample_idx"]).reset_index(drop=True)
    assert np.array_equal(t1_ast["sample_idx"].values, t4_ast["sample_idx"].values)

    pos_m = (t4_ast["label"].values == 1)
    pvis = t4_ast["p_vis_roi"].values[pos_m]
    prf = t4_ast["p_rf_norm"].values[pos_m]
    t1_n = t1_ast["pred_n_oracle"].values[pos_m]
    t4_n = t4_ast["pred_n_oracle"].values[pos_m]
    t1_s = t1_ast["pred_s_oracle"].values[pos_m]
    t4_s = t4_ast["pred_s_oracle"].values[pos_m]

    rescued_n = (t4_n == 1) & (t1_n == 0)
    lost_n = (t4_n == 0) & (t1_n == 1)
    print(f"[AST Gate, Oracle@1%, Normal Drone (N={pos_m.sum()} clip-seeds)]:")
    print(f"  T1 Norm Rec = {t1_n.mean()*100:.2f}% | T4 Norm Rec = {t4_n.mean()*100:.2f}% (Δ = {(t4_n.mean()-t1_n.mean())*100:+.2f} pp)")
    print(f"  T4 rescues T1 on {rescued_n.sum()} clip-seeds | T4 loses to T1 on {lost_n.sum()} clip-seeds")
    if rescued_n.sum() > 0:
        print(f"  -> Rescued clips: mean p_vis_roi = {pvis[rescued_n].mean():.3f} (median {np.median(pvis[rescued_n]):.3f}, "
              f"{(pvis[rescued_n] < 0.5).mean()*100:.1f}% have p_vis_roi < 0.50!) vs mean p_rf_norm = {prf[rescued_n].mean():.3f}!")
    print(f"  -> All other detected clips: mean p_vis_roi = {pvis[~rescued_n].mean():.3f}")

    # Stratified by p_vis_roi
    strat_rows = []
    for lbl, lo, hi in [("Camera-Weak (p_vis < 0.50)", 0.0, 0.50),
                        ("Camera-Mid (0.50 <= p_vis < 0.85)", 0.50, 0.85),
                        ("Camera-Strong (p_vis >= 0.85)", 0.85, 1.01)]:
        m = (pvis >= lo) & (pvis < hi)
        r_t1 = t1_n[m].mean() * 100.0
        r_t4 = t4_n[m].mean() * 100.0
        r_t1s = t1_s[m].mean() * 100.0
        r_t4s = t4_s[m].mean() * 100.0
        strat_rows.append({
            "ledger_sha256": ledger_sha, "gate": "AST_bud10", "camera_stratum": lbl,
            "n_clip_seeds": int(m.sum()), "pct_of_drones": round(m.mean() * 100.0, 1),
            "t1_norm_rec": round(r_t1, 2), "t4_norm_rec": round(r_t4, 2), "delta_norm_pp": round(r_t4 - r_t1, 2),
            "t1_sil_rec": round(r_t1s, 2), "t4_sil_rec": round(r_t4s, 2), "delta_sil_pp": round(r_t4s - r_t1s, 2),
        })
        print(f"  • {lbl:<34} (n={int(m.sum()):3d}, {m.mean()*100:4.1f}%): "
              f"T1={r_t1:5.1f}% -> T4={r_t4:5.1f}% (Δ={r_t4-r_t1:+5.1f} pp) | Silent: T1={r_t1s:5.1f}% vs T4={r_t4s:5.1f}%")

    # 1B. KD-896D-GBDT Gate (Budget <= 35%) — exact fold predictions from checkpoint
    ckpt = joblib.load(os.path.join(current_dir, "checkpoints", "kd_896d_gbdt_5fold.joblib"))
    all_samples = get_ordered_all_samples(os.path.join(parent_dir, "Dataset"))
    import torch
    _, X_896_10s, _, _, _ = extract_or_load_features(all_samples, torch.device("cpu"))
    y_all = np.array([int(s["label"]) for s in all_samples], dtype=int)
    g_all = np.array([str(s["group"]) for s in all_samples])
    sgkf = StratifiedGroupKFold(n_splits=5)
    splits = list(sgkf.split(np.arange(len(all_samples)), y_all, g_all))

    # Build pass_a_kd mask aligned to t4_ast
    pa_kd_by_idx = {}
    pass_kd_by_idx = {}
    for fold_idx, (tr_idx, va_idx) in enumerate(splits):
        fk = ckpt["folds"][f"fold_{fold_idx+1}"]
        th35 = float(fk["thresholds"]["budget_35"])
        sc_va = np.clip(fk["model"].predict(X_896_10s[va_idx]), 0.0, 1.0)
        for idx_s, sc_v in zip(va_idx, sc_va):
            pa_kd_by_idx[int(idx_s)] = float(sc_v)
            pass_kd_by_idx[int(idx_s)] = bool(sc_v >= th35)

    pass_a_kd = np.array([pass_kd_by_idx[int(i)] for i in t4_ast["sample_idx"].values], dtype=bool)
    pass_a_ast = (t4_ast["path_norm"].values != "Sleep_Audio_Reject")

    # Compute T1 vs T4 Oracle@1% under KD-896D-GBDT (bud<=35%)
    pac = t4_ast["p_ac"].values
    pr_n = t4_ast["p_rf_norm"].values
    pfull_n = t4_ast["p_full_norm"].values
    pfull_s = t4_ast["p_full_silent"].values
    sc_t1_kd = np.where(pass_a_kd, pac, 0.0)
    gn_def = np.where(pr_n >= 0.50, 0.65, 1.35)
    sc_t4_kd_n = np.where(~pass_a_kd, 0.0, np.where(pr_n >= 0.85, pr_n, np.power(np.clip(pfull_n, 0, 1), gn_def)))
    sc_t4_kd_s = np.where(~pass_a_kd, 0.0, np.power(np.clip(pfull_s, 0, 1), 1.35))

    p_t1_kd = np.zeros(len(t4_ast), dtype=int)
    p_t4_kd_n = np.zeros(len(t4_ast), dtype=int)
    p_t4_kd_s = np.zeros(len(t4_ast), dtype=int)
    y_vec = t4_ast["label"].values.astype(int)
    for sd in [42, 1024, 2026]:
        for f in [1, 2, 3, 4, 5]:
            m_va = (t4_ast["seed"].values == sd) & (t4_ast["fold"].values == f)
            t1_tau = max(float(np.quantile(sc_t1_kd[m_va & (y_vec == 0)], 0.99)), 1e-5)
            t4_tau = max(float(np.quantile(sc_t4_kd_n[m_va & (y_vec == 0)], 0.99)), 1e-5)
            p_t1_kd[m_va] = (sc_t1_kd[m_va] >= t1_tau).astype(int)
            p_t4_kd_n[m_va] = (sc_t4_kd_n[m_va] >= t4_tau).astype(int)
            p_t4_kd_s[m_va] = (sc_t4_kd_s[m_va] >= t4_tau).astype(int)

    t1k_n = p_t1_kd[pos_m]; t4k_n = p_t4_kd_n[pos_m]; t4k_s = p_t4_kd_s[pos_m]
    res_k = (t4k_n == 1) & (t1k_n == 0)
    print(f"\n[KD-896D-GBDT Gate (bud<=35%), Oracle@1%, Normal Drone (N={pos_m.sum()} clip-seeds)]:")
    print(f"  T1 Norm Rec = {t1k_n.mean()*100:.2f}% | T4 Norm Rec = {t4k_n.mean()*100:.2f}% (Δ = {(t4k_n.mean()-t1k_n.mean())*100:+.2f} pp)")
    print(f"  T4 rescues T1 on {res_k.sum()} clip-seeds -> mean p_vis_roi = {pvis[res_k].mean():.3f} "
          f"({(pvis[res_k] < 0.5).mean()*100:.1f}% have p_vis_roi < 0.50!) vs mean p_rf_norm = {prf[res_k].mean():.3f}")
    for lbl, lo, hi in [("Camera-Weak (p_vis < 0.50)", 0.0, 0.50),
                        ("Camera-Mid (0.50 <= p_vis < 0.85)", 0.50, 0.85),
                        ("Camera-Strong (p_vis >= 0.85)", 0.85, 1.01)]:
        m = (pvis >= lo) & (pvis < hi)
        r_t1, r_t4 = t1k_n[m].mean() * 100.0, t4k_n[m].mean() * 100.0
        r_t4s = t4k_s[m].mean() * 100.0
        strat_rows.append({
            "ledger_sha256": ledger_sha, "gate": "KD-896D-GBDT_bud35", "camera_stratum": lbl,
            "n_clip_seeds": int(m.sum()), "pct_of_drones": round(m.mean() * 100.0, 1),
            "t1_norm_rec": round(r_t1, 2), "t4_norm_rec": round(r_t4, 2), "delta_norm_pp": round(r_t4 - r_t1, 2),
            "t1_sil_rec": round(r_t1, 2), "t4_sil_rec": round(r_t4s, 2), "delta_sil_pp": round(r_t4s - r_t1, 2),
        })
        print(f"  • {lbl:<34} (n={int(m.sum()):3d}, {m.mean()*100:4.1f}%): "
              f"T1={r_t1:5.1f}% -> T4={r_t4:5.1f}% (Δ={r_t4-r_t1:+5.1f} pp) | Silent: T1={r_t1:5.1f}% vs T4={r_t4s:5.1f}%")
    pd.DataFrame(strat_rows).to_csv(os.path.join(RESULTS_DIR, "audit_t1_vs_t4_camera_strata.csv"), index=False)

    # =========================================================================
    # PART 2: GAMMA SENSITIVITY SWEEP (gamma in [0.50, 1.50])
    # =========================================================================
    print("\n" + "=" * 125)
    print("🎛️  AUDIT 2: GAMMA EXPONENT SENSITIVITY SWEEP (gamma_hi / gamma_lo across [0.50, 1.50])")
    print("=" * 125)
    gamma_pairs = [
        (0.50, 1.50, "Strongest boost/suppress (0.50 / 1.50)"),
        (0.65, 1.35, "Default T4 (0.65 / 1.35)"),
        (0.80, 1.20, "Mild boost/suppress (0.80 / 1.20)"),
        (1.00, 1.00, "No gamma / Identity (1.00 / 1.00)"),
        (1.20, 0.80, "Reversed mild (1.20 / 0.80)"),
        (1.50, 0.50, "Reversed strong (1.50 / 0.50)"),
    ]
    g_rows = []
    for gname, mask in [("KD-896D-GBDT (Bud<=35%)", pass_a_kd), ("AST (Bud<=10%)", pass_a_ast)]:
        print(f"\n--- Gate: {gname} ---")
        for ghi, glo, desc in gamma_pairs:
            res = eval_t4_gamma(t4_ast, mask, ghi, glo)
            row = {"ledger_sha256": ledger_sha, "gate": gname, "gamma_hi": ghi, "gamma_lo": glo, "desc": desc, **res}
            g_rows.append(row)
            print(f"  γ=({ghi:.2f}/{glo:.2f}) [{desc:<38}] | "
                  f"Oracle@1%: Eff={res['oracle_eff_rec']:5.2f}% (N={res['oracle_norm_rec']:5.2f} / S={res['oracle_sil_rec']:5.2f}) | "
                  f"Strict OOF: Eff={res['strict_eff_rec']:5.2f}% (N={res['strict_norm_rec']:5.2f} / S={res['strict_sil_rec']:5.2f}, FPR={res['strict_fpr_pct']:4.2f}%)")

    pd.DataFrame(g_rows).to_csv(os.path.join(RESULTS_DIR, "audit_gamma_sensitivity_sweep.csv"), index=False)
    print("\n✅ Saved audit_t1_vs_t4_camera_strata.csv & audit_gamma_sensitivity_sweep.csv!")


if __name__ == "__main__":
    main()
