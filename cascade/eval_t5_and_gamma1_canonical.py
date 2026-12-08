"""
Canonical Evaluation of:
  1. T5 (Reversed Cascade: Audio -> Camera -> RF) with rescue-only / no-veto fusion
     s_T5 = p_ac if RF not woken else max(p_ac, p_full)  [no gamma, gamma = 1.0].
     Evaluates BOTH:
       - T5-Naive:    RF wakes iff pass_a & (p_vis_roi < 0.50)
       - T5-Conflict: RF wakes iff pass_a & (p_vis_roi < 0.50) & (g_audio >= tau_conflict)
                      (cross-modal conflict: strong audio but camera sees nothing;
                       tau_conflict calibrated strictly OOF on training folds for BG RF wake <= 7% / <= 5%).
  2. Canonical T4 (gamma = 1.0, removing heuristic gamma exponent) alongside T1 and AO-Tri,
     under identical FPR budgets (Oracle@1% and Strict OOF @ 1% target), reporting Normal
     and Silent drone recall separately, plus Profile A and Profile B (+50 mW MCU) power.
  3. Exact verification of why Strict OOF FPR is invariant across all gamma values
     (3.11% for KD-896D-GBDT, 2.26% for AST).

All numbers are anchored to SHA-256 verified spark_master_ledger.csv.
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
from cascade.p1_improve_deployable_gate import (
    get_ordered_all_samples, extract_or_load_features, calibrate_th_from_oof
)

RESULTS_DIR = os.path.join(current_dir, "results")

# Hardware profiles (mW), matching recompute_datasheet_power.py + 50 mW STM32F4 MCU
MCU_MW = 50.0
HW_PROFILES = {
    "A_TRIDENT": {"p_mic": 350.0, "p_rf": 2508.0, "p_cam": 6000.0},
    "B_Pluto":   {"p_mic": 0.9,   "p_rf": 1500.0, "p_cam": 125.0},
    "B_HackRF":  {"p_mic": 0.9,   "p_rf": 2500.0, "p_cam": 125.0},
}


def compute_expected_power(r_rf, r_cam, profile_key, include_mcu=False):
    hp = HW_PROFILES[profile_key]
    ao_sensor = hp["p_mic"] + hp["p_rf"] + hp["p_cam"]
    p_sensor = hp["p_mic"] + r_rf * hp["p_rf"] + r_cam * hp["p_cam"]
    if include_mcu:
        p_tot = p_sensor + MCU_MW
        sav = (1.0 - p_tot / ao_sensor) * 100.0
        return round(p_tot, 1), round(sav, 1)
    sav = (1.0 - p_sensor / ao_sensor) * 100.0
    return round(p_sensor, 1), round(sav, 1)


def expected_activation_rates(rf_n, rf_s, cam_n, cam_s, y, prior=0.05, p_silent=0.20):
    neg = (y == 0)
    pos = (y == 1)
    r_rf_bg = rf_n[neg].mean()
    r_cam_bg = cam_n[neg].mean()
    r_rf_dr = (1.0 - p_silent) * rf_n[pos].mean() + p_silent * rf_s[pos].mean()
    r_cam_dr = (1.0 - p_silent) * cam_n[pos].mean() + p_silent * cam_s[pos].mean()
    r_rf = (1.0 - prior) * r_rf_bg + prior * r_rf_dr
    r_cam = (1.0 - prior) * r_cam_bg + prior * r_cam_dr
    return float(r_rf), float(r_cam), float(r_rf_bg), float(r_cam_bg)


def evaluate_scores_and_power(base_df, sc_n, sc_s, rf_n, rf_s, cam_n, cam_s, gate_name, method_name):
    y = base_df["label"].values.astype(int)
    pvis = base_df["p_vis_roi"].values
    pred_n_or = np.zeros(len(base_df), dtype=int)
    pred_s_or = np.zeros(len(base_df), dtype=int)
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

    pos = (y == 1)
    neg = (y == 0)
    weak_pos = pos & (pvis < 0.50)

    rn_or = pred_n_or[pos].mean() * 100.0
    rs_or = pred_s_or[pos].mean() * 100.0
    eff_or = 0.8 * rn_or + 0.2 * rs_or
    fpr_or = pred_n_or[neg].mean() * 100.0

    rn_st = pred_n_st[pos].mean() * 100.0
    rs_st = pred_s_st[pos].mean() * 100.0
    eff_st = 0.8 * rn_st + 0.2 * rs_st
    fpr_st = pred_n_st[neg].mean() * 100.0

    wk_n_or = pred_n_or[weak_pos].mean() * 100.0
    wk_s_or = pred_s_or[weak_pos].mean() * 100.0

    r_rf, r_cam, r_rf_bg, r_cam_bg = expected_activation_rates(rf_n, rf_s, cam_n, cam_s, y)

    pA_s, sA_s = compute_expected_power(r_rf, r_cam, "A_TRIDENT", include_mcu=False)
    pA_m, sA_m = compute_expected_power(r_rf, r_cam, "A_TRIDENT", include_mcu=True)
    pBp_s, sBp_s = compute_expected_power(r_rf, r_cam, "B_Pluto", include_mcu=False)
    pBp_m, sBp_m = compute_expected_power(r_rf, r_cam, "B_Pluto", include_mcu=True)
    pBh_s, sBh_s = compute_expected_power(r_rf, r_cam, "B_HackRF", include_mcu=False)
    pBh_m, sBh_m = compute_expected_power(r_rf, r_cam, "B_HackRF", include_mcu=True)

    return {
        "gate": gate_name,
        "method": method_name,
        "bg_cam_wake_pct": round(r_cam_bg * 100.0, 2),
        "bg_rf_wake_pct": round(r_rf_bg * 100.0, 2),
        "r_cam_pct": round(r_cam * 100.0, 2),
        "r_rf_pct": round(r_rf * 100.0, 2),
        "or_norm_rec": round(rn_or, 2),
        "or_sil_rec": round(rs_or, 2),
        "or_eff_rec": round(eff_or, 2),
        "or_fpr_pct": round(fpr_or, 2),
        "or_weak_norm": round(wk_n_or, 1),
        "or_weak_sil": round(wk_s_or, 1),
        "st_norm_rec": round(rn_st, 2),
        "st_sil_rec": round(rs_st, 2),
        "st_eff_rec": round(eff_st, 2),
        "st_fpr_pct": round(fpr_st, 2),
        "profA_sens_mw": pA_s, "profA_sens_sav": sA_s,
        "profA_mcu_mw": pA_m,  "profA_mcu_sav": sA_m,
        "profB_pluto_sens_mw": pBp_s, "profB_pluto_sens_sav": sBp_s,
        "profB_pluto_mcu_mw": pBp_m,  "profB_pluto_mcu_sav": sBp_m,
        "profB_hackrf_sens_mw": pBh_s, "profB_hackrf_sens_sav": sBh_s,
        "profB_hackrf_mcu_mw": pBh_m,  "profB_hackrf_mcu_sav": sBh_m,
    }


def get_kd_gbdt_oof_scores(base_df):
    """Exact OOF KD-896D-GBDT scores & pass_a mask from canonical 5-fold checkpoint."""
    import torch
    ckpt = joblib.load(os.path.join(current_dir, "checkpoints", "kd_896d_gbdt_5fold.joblib"))
    samples = get_ordered_all_samples(os.path.join(parent_dir, "Dataset"))
    _, X_896_10s, _, _, _ = extract_or_load_features(samples, torch.device("cpu"))
    y_all = np.array([int(s["label"]) for s in samples], dtype=int)
    g_all = np.array([str(s["group"]) for s in samples])
    sgkf = StratifiedGroupKFold(n_splits=5)
    splits = list(sgkf.split(np.arange(len(samples)), y_all, g_all))

    pa_kd_by_idx = {}
    pass_kd_by_idx = {}
    for fold_idx, (tr_idx, va_idx) in enumerate(splits):
        fk = ckpt["folds"][f"fold_{fold_idx+1}"]
        th35 = float(fk["thresholds"]["budget_35"])
        sc_va = np.clip(fk["model"].predict(X_896_10s[va_idx]), 0.0, 1.0)
        for idx_s, sc_v in zip(va_idx, sc_va):
            pa_kd_by_idx[int(idx_s)] = float(sc_v)
            pass_kd_by_idx[int(idx_s)] = bool(sc_v >= th35)

    g_scores = np.array([pa_kd_by_idx[int(i)] for i in base_df["sample_idx"].values], dtype=float)
    pass_a = np.array([pass_kd_by_idx[int(i)] for i in base_df["sample_idx"].values], dtype=bool)
    return g_scores, pass_a


def run_suite_for_gate(base_df, g_scores, pass_a, gate_name, conflict_targets):
    y = base_df["label"].values.astype(int)
    pvis = base_df["p_vis_roi"].values
    pac = base_df["p_ac"].values
    prf_n = base_df["p_rf_norm"].values
    prf_s = np.zeros_like(prf_n)
    pfull_n = base_df["p_full_norm"].values
    pfull_s = base_df["p_full_silent"].values
    fast_th = 0.85

    rows = []

    # 0. AO-Tri (Always-On Tri-Modal, no gamma)
    ones = np.ones(len(base_df), dtype=float)
    rows.append(evaluate_scores_and_power(
        base_df, pfull_n, pfull_s, ones, ones, ones, ones, gate_name, "AO-Tri"
    ))

    # 1. T1 (Audio -> Camera)
    sc_t1 = np.where(pass_a, pac, 0.0)
    zeros = np.zeros(len(base_df), dtype=float)
    rows.append(evaluate_scores_and_power(
        base_df, sc_t1, sc_t1, zeros, zeros, pass_a.astype(float), pass_a.astype(float), gate_name, "T1 (Audio->Cam)"
    ))

    # 2. T4 Legacy (gamma = 0.65 / 1.35)
    fast_n = pass_a & (prf_n >= fast_th)
    fast_s = pass_a & (prf_s >= fast_th)
    gn = np.where(prf_n >= 0.50, 0.65, 1.35)
    gs = np.where(prf_s >= 0.50, 0.65, 1.35)
    sc_t4_leg_n = np.where(~pass_a, 0.0, np.where(fast_n, prf_n, np.power(np.clip(pfull_n, 0, 1), gn)))
    sc_t4_leg_s = np.where(~pass_a, 0.0, np.where(fast_s, prf_s, np.power(np.clip(pfull_s, 0, 1), gs)))
    cam_t4_n = (pass_a & (~fast_n)).astype(float)
    cam_t4_s = (pass_a & (~fast_s)).astype(float)
    rows.append(evaluate_scores_and_power(
        base_df, sc_t4_leg_n, sc_t4_leg_s, pass_a.astype(float), pass_a.astype(float),
        cam_t4_n, cam_t4_s, gate_name, "T4-Legacy (gamma=0.65/1.35)"
    ))

    # 3. T4 Canonical (gamma = 1.0, NO gamma mapping)
    sc_t4_g1_n = np.where(~pass_a, 0.0, np.where(fast_n, prf_n, pfull_n))
    sc_t4_g1_s = np.where(~pass_a, 0.0, np.where(fast_s, prf_s, pfull_s))
    rows.append(evaluate_scores_and_power(
        base_df, sc_t4_g1_n, sc_t4_g1_s, pass_a.astype(float), pass_a.astype(float),
        cam_t4_n, cam_t4_s, gate_name, "T4 (gamma=1.0, Canonical)"
    ))

    # 4. T5-Naive (Audio -> Camera -> RF iff pass_a & p_vis < 0.50; rescue-only max(p_ac, p_full))
    rf_t5_naive = pass_a & (pvis < 0.50)
    sc_t5_naive_n = np.where(~pass_a, 0.0, np.where(rf_t5_naive, np.maximum(pac, pfull_n), pac))
    sc_t5_naive_s = np.where(~pass_a, 0.0, np.where(rf_t5_naive, np.maximum(pac, pfull_s), pac))
    rows.append(evaluate_scores_and_power(
        base_df, sc_t5_naive_n, sc_t5_naive_s,
        rf_t5_naive.astype(float), rf_t5_naive.astype(float),
        pass_a.astype(float), pass_a.astype(float),
        gate_name, "T5-Naive (p_vis<0.50)"
    ))

    # 5. T5-Conflict (Audio -> Camera -> RF iff pass_a & p_vis < 0.50 & g_audio >= tau_conflict_oof)
    #    tau_conflict calibrated strictly OOF on training folds to target BG RF wake <= target_bg_rf
    for tgt in conflict_targets:
        rf_t5_conf = np.zeros(len(base_df), dtype=bool)
        for sd in [42, 1024, 2026]:
            m_sd = (base_df["seed"].values == sd)
            for f in [1, 2, 3, 4, 5]:
                m_va = m_sd & (base_df["fold"].values == f)
                m_tr = m_sd & (base_df["fold"].values != f)
                # Calibrate tau_conflict so that on training BG, P(pass_a & p_vis<0.5 & g >= tau) <= tgt
                bg_tr = m_tr & (y == 0)
                # Score is g_scores if (pass_a & p_vis<0.5) else -inf
                eff_g_bg_tr = np.where(pass_a[bg_tr] & (pvis[bg_tr] < 0.50), g_scores[bg_tr], -1.0)
                tau_c = float(np.quantile(eff_g_bg_tr, 1.0 - tgt))
                rf_t5_conf[m_va] = pass_a[m_va] & (pvis[m_va] < 0.50) & (g_scores[m_va] >= tau_c)

        sc_t5_c_n = np.where(~pass_a, 0.0, np.where(rf_t5_conf, np.maximum(pac, pfull_n), pac))
        sc_t5_c_s = np.where(~pass_a, 0.0, np.where(rf_t5_conf, np.maximum(pac, pfull_s), pac))
        rows.append(evaluate_scores_and_power(
            base_df, sc_t5_c_n, sc_t5_c_s,
            rf_t5_conf.astype(float), rf_t5_conf.astype(float),
            pass_a.astype(float), pass_a.astype(float),
            gate_name, f"T5-Conflict (BG_RF<={int(tgt*100)}%)"
        ))

    return rows


def main():
    sha = assert_spark_ledger_hash()
    print(f"🔒 Verified Spark Master Ledger SHA-256: {sha}\n", flush=True)
    df = pd.read_csv(SPARK_LEDGER_PATH)
    base_df = df[df["method"] == "T4"].sort_values(["seed", "fold", "sample_idx"]).reset_index(drop=True)

    # Gate A: AST (bud <= 10%)
    g_ast = base_df["p_ast"].values
    pass_ast = (base_df["path_norm"].values != "Sleep_Audio_Reject")

    # Gate B: KD-896D-GBDT (bud <= 35%)
    g_kd, pass_kd = get_kd_gbdt_oof_scores(base_df)

    # =========================================================================
    # PART 1: Verify exact reason why Strict OOF FPR is invariant across gamma
    # =========================================================================
    print("=" * 115)
    print("🔍 VERIFICATION 1: Why Strict OOF FPR is Identical Across All gamma (KD-GBDT=3.11%, AST=2.26%)")
    print("=" * 115)
    y = base_df["label"].values.astype(int)
    prf = base_df["p_rf_norm"].values
    neg = (y == 0)
    for gname, pmask in [("KD-896D-GBDT (Bud<=35%)", pass_kd), ("AST (Bud<=10%)", pass_ast)]:
        bg_pass = neg & pmask
        n_bg = int(neg.sum())
        n_pass = int(bg_pass.sum())
        n_ge05 = int((bg_pass & (prf >= 0.50)).sum())
        n_ge085 = int((bg_pass & (prf >= 0.85)).sum())
        print(f"  {gname:24s}: BG total={n_bg}, rejected at Gate={n_bg-n_pass} ({(1-n_pass/n_bg)*100:.1f}%), "
              f"reached fusion={n_pass} ({n_pass/n_bg*100:.1f}%) -> "
              f"p_rf>=0.50: {n_ge05}/{n_pass}, p_rf>=0.85 (fast-path): {n_ge085}/{n_pass}")
        if n_ge05 > 0:
            sub = base_df[bg_pass & (prf >= 0.50)][["seed", "fold", "p_rf_norm", "p_full_norm"]]
            print("    BG clips with p_rf>=0.50:", sub.to_dict(orient="records"))

    # Check KD-GBDT audio score distribution on the 13 rescued clips vs passed BG
    t1_ast = df[df["method"] == "T1"].sort_values(["seed", "fold", "sample_idx"]).reset_index(drop=True)
    rescued = (base_df["pred_n_oracle"].values == 1) & (t1_ast["pred_n_oracle"].values == 0) & (y == 1)
    print(f"\n  [Rescued 13 clips KD-GBDT audio score]: min={g_kd[rescued].min():.4f}, median={np.median(g_kd[rescued]):.4f}, max={g_kd[rescued].max():.4f}")
    print(f"  [Passed BG KD-GBDT audio score quantiles 50/75/90/95%]: {np.quantile(g_kd[neg & pass_kd], [0.5, 0.75, 0.9, 0.95]).round(4)}")

    # =========================================================================
    # PART 2: Run Full T5 vs T4 (gamma=1.0) vs T1 Comparison
    # =========================================================================
    all_rows = []
    all_rows.extend(run_suite_for_gate(base_df, g_kd, pass_kd, "KD-896D-GBDT (35%)", conflict_targets=[0.07, 0.05, 0.03]))
    all_rows.extend(run_suite_for_gate(base_df, g_ast, pass_ast, "AST (10%)", conflict_targets=[0.02, 0.01]))

    res_df = pd.DataFrame(all_rows)
    out_csv = os.path.join(RESULTS_DIR, "t5_vs_t4_gamma1_comparison.csv")
    res_df.to_csv(out_csv, index=False)

    print("\n" + "=" * 140)
    print("📊 PART 2: T5 (Audio->Cam->RF, Rescue-Only, gamma=1.0) vs T4 (gamma=1.0) vs T1 vs AO-Tri")
    print("=" * 140)
    for gname, grp in res_df.groupby("gate", sort=False):
        print(f"\n--- Gate: {gname} ---")
        hdr = (f"{'Method':28s} | {'BG_Cam':>6s} {'BG_RF':>6s} | "
               f"{'Or_Norm':>7s} {'Or_Sil':>6s} {'Or_Eff':>6s} {'Wk_N/S':>11s} | "
               f"{'OOF_Eff':>7s} {'FPR':>5s} | "
               f"{'ProfA+MCU':>14s} | {'ProfB_Pluto+MCU':>16s} | {'ProfB_HackRF+MCU':>16s}")
        print(hdr)
        print("-" * len(hdr))
        for _, r in grp.iterrows():
            print(f"{r['method']:28s} | {r['bg_cam_wake_pct']:5.1f}% {r['bg_rf_wake_pct']:5.1f}% | "
                  f"{r['or_norm_rec']:6.2f}% {r['or_sil_rec']:5.2f}% {r['or_eff_rec']:5.2f}% "
                  f"{r['or_weak_norm']:5.1f}/{r['or_weak_sil']:5.1f} | "
                  f"{r['st_eff_rec']:6.2f}% {r['st_fpr_pct']:4.2f}% | "
                  f"{r['profA_mcu_mw']:6.1f}mW({r['profA_mcu_sav']:4.1f}%) | "
                  f"{r['profB_pluto_mcu_mw']:6.1f}mW ({r['profB_pluto_mcu_sav']:4.1f}%) | "
                  f"{r['profB_hackrf_mcu_mw']:6.1f}mW ({r['profB_hackrf_mcu_sav']:4.1f}%)")

    print(f"\n✅ Saved {out_csv}")


if __name__ == "__main__":
    main()
