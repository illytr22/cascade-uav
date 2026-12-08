"""
Canonical Re-Run (gamma = 1.0 everywhere) + T5 (Audio -> Camera -> RF) Audit:
  1. Removes heuristic gamma exponent (gamma = 1.0) from T4 and evaluates:
       - AO-Tri, T1, T4 (gamma=1.0), T5-Naive, T5-Conflict (Tgt<=7%, Tgt<=3% for KD-GBDT;
         Tgt<=2%, Tgt<=1% for AST).
  2. Reports BOTH clip-seed counts (N=477 = 159 clips x 3 seeds) AND unique clip counts (N=159).
  3. Performs Session-Clustered Paired Bootstrap (B=10,000 resamples over unique sessions)
     for T5-T1, T5-T4, and T4-T1 recall differences (Normal, Silent, Eff 80/20, Camera-Weak).
  4. Diagnoses why T5-Naive, T5-Conflict (<=7%), and T5-Conflict (<=3%) produce identical
     Strict OOF recall (90.99%) and FPR (3.11%).
  5. Reports BOTH target and actual BG RF wake rates, plus analytical latency expressions
     (highlighting T5 worst-case camera + RF cold-boot latency pending E2 bench data).
  6. Generates 2-panel Power-Recall Pareto figure (Profile A & Profile B + 50 mW MCU)
     with session-bootstrap 95% CIs.

All numbers anchored to SHA-256 verified spark_master_ledger.csv.
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import StratifiedGroupKFold
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

warnings.filterwarnings("ignore")

from cascade.build_spark_master_ledger import assert_spark_ledger_hash, SPARK_LEDGER_PATH
from cascade.p1_improve_deployable_gate import get_ordered_all_samples, extract_or_load_features

RESULTS_DIR = os.path.join(current_dir, "results")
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
    p_tot = p_sensor + (MCU_MW if include_mcu else 0.0)
    sav = (1.0 - p_tot / ao_sensor) * 100.0
    return round(p_tot, 1), round(sav, 1)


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


def get_kd_gbdt_oof_scores(base_df):
    import torch
    ckpt = joblib.load(os.path.join(current_dir, "checkpoints", "kd_896d_gbdt_5fold.joblib"))
    samples = get_ordered_all_samples(os.path.join(parent_dir, "Dataset"))
    _, X_896_10s, _, _, _ = extract_or_load_features(samples, torch.device("cpu"))
    y_all = np.array([int(s["label"]) for s in samples], dtype=int)
    g_all = np.array([str(s["group"]) for s in samples])
    sgkf = StratifiedGroupKFold(n_splits=5)
    splits = list(sgkf.split(np.arange(len(samples)), y_all, g_all))

    pa_kd_by_idx, pass_kd_by_idx = {}, {}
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


def compute_preds(base_df, sc_n, sc_s):
    y = base_df["label"].values.astype(int)
    pred_n_or = np.zeros(len(base_df), dtype=int)
    pred_s_or = np.zeros(len(base_df), dtype=int)
    pred_n_st = np.zeros(len(base_df), dtype=int)
    pred_s_st = np.zeros(len(base_df), dtype=int)
    tau_st_arr = np.zeros(len(base_df), dtype=float)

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
            tau_st_arr[m_va] = tau_st
    return pred_n_or, pred_s_or, pred_n_st, pred_s_st, tau_st_arr


def clip_level_stats(base_df, pred_arr, mask=None):
    """Return clip-seed count (X/N_cs) and unique clip count (averaged & majority across 3 seeds)."""
    sub = base_df.copy()
    sub["pred"] = pred_arr
    if mask is not None:
        sub = sub[mask]
    n_cs = len(sub)
    hits_cs = int(sub["pred"].sum())
    per_clip = sub.groupby("sample_idx")["pred"].mean()
    n_clips = len(per_clip)
    hits_clips_avg = float(per_clip.sum())  # exact clip-equivalent count (hits_cs / 3)
    hits_clips_maj = int((per_clip >= 0.5).sum())
    return hits_cs, n_cs, hits_clips_avg, hits_clips_maj, n_clips


def session_paired_bootstrap(base_df, predA_n, predA_s, predB_n, predB_s, B=10000, seed=42):
    """
    Clustered paired bootstrap over unique positive sessions (B=10,000).
    Returns dict of point diff (A - B) and 95% CI [lo, hi] (in percentage points)
    for Normal, Silent, Eff (80/20), and Camera-Weak Normal recall.
    """
    pos = (base_df["label"].values == 1)
    sessions = base_df["session"].values[pos]
    pvis = base_df["p_vis_roi"].values[pos]
    a_n, a_s = predA_n[pos].astype(float), predA_s[pos].astype(float)
    b_n, b_s = predB_n[pos].astype(float), predB_s[pos].astype(float)

    uniq_sess = np.unique(sessions)
    S = len(uniq_sess)
    # Pre-aggregate per-session sums and counts for fast vectorized bootstrap
    s_n = np.array([np.sum(sessions == s) for s in uniq_sess], dtype=float)
    s_an = np.array([np.sum(a_n[sessions == s]) for s in uniq_sess], dtype=float)
    s_as = np.array([np.sum(a_s[sessions == s]) for s in uniq_sess], dtype=float)
    s_bn = np.array([np.sum(b_n[sessions == s]) for s in uniq_sess], dtype=float)
    s_bs = np.array([np.sum(b_s[sessions == s]) for s in uniq_sess], dtype=float)

    wk = (pvis < 0.50)
    s_wk_n = np.array([np.sum((sessions == s) & wk) for s in uniq_sess], dtype=float)
    s_wk_an = np.array([np.sum(a_n[(sessions == s) & wk]) for s in uniq_sess], dtype=float)
    s_wk_bn = np.array([np.sum(b_n[(sessions == s) & wk]) for s in uniq_sess], dtype=float)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, S, size=(B, S))

    tot_n = s_n[idx].sum(axis=1)
    dn = (s_an[idx].sum(axis=1) - s_bn[idx].sum(axis=1)) / tot_n * 100.0
    ds = (s_as[idx].sum(axis=1) - s_bs[idx].sum(axis=1)) / tot_n * 100.0
    deff = 0.8 * dn + 0.2 * ds

    tot_wk = s_wk_n[idx].sum(axis=1)
    valid_wk = tot_wk > 0
    dwk = (s_wk_an[idx[valid_wk]].sum(axis=1) - s_wk_bn[idx[valid_wk]].sum(axis=1)) / tot_wk[valid_wk] * 100.0

    # Also absolute 95% CIs for method A alone
    abs_n = s_an[idx].sum(axis=1) / tot_n * 100.0
    abs_eff = (0.8 * s_an[idx].sum(axis=1) + 0.2 * s_as[idx].sum(axis=1)) / tot_n * 100.0

    def ci(arr):
        return float(np.quantile(arr, 0.025)), float(np.quantile(arr, 0.975))

    pt_n = (a_n.mean() - b_n.mean()) * 100.0
    pt_s = (a_s.mean() - b_s.mean()) * 100.0
    pt_eff = 0.8 * pt_n + 0.2 * pt_s
    pt_wk = (a_n[wk].mean() - b_n[wk].mean()) * 100.0

    # Two-sided bootstrap p-value (proportion of bootstrap diffs crossing 0)
    p_n = 2.0 * min(np.mean(dn <= 0), np.mean(dn >= 0))
    p_eff = 2.0 * min(np.mean(deff <= 0), np.mean(deff >= 0))
    p_wk = 2.0 * min(np.mean(dwk <= 0), np.mean(dwk >= 0))

    return {
        "n_pos_sessions": S,
        "diff_norm": round(pt_n, 2), "ci_norm": tuple(round(x, 2) for x in ci(dn)), "p_norm": round(float(p_n), 4),
        "diff_sil": round(pt_s, 2),  "ci_sil": tuple(round(x, 2) for x in ci(ds)),
        "diff_eff": round(pt_eff, 2), "ci_eff": tuple(round(x, 2) for x in ci(deff)), "p_eff": round(float(p_eff), 4),
        "diff_wk_norm": round(pt_wk, 2), "ci_wk_norm": tuple(round(x, 2) for x in ci(dwk)), "p_wk": round(float(p_wk), 4),
        "absA_norm_ci": tuple(round(x, 2) for x in ci(abs_n)),
        "absA_eff_ci": tuple(round(x, 2) for x in ci(abs_eff)),
    }


def build_gate_methods(base_df, g_scores, pass_a, conflict_targets):
    y = base_df["label"].values.astype(int)
    pvis = base_df["p_vis_roi"].values
    pac = base_df["p_ac"].values
    prf_n = base_df["p_rf_norm"].values
    prf_s = np.zeros_like(prf_n)
    pfull_n = base_df["p_full_norm"].values
    pfull_s = base_df["p_full_silent"].values
    fast_th = 0.85

    methods = {}

    # AO-Tri
    ones = np.ones(len(base_df), dtype=float)
    methods["AO-Tri"] = dict(
        sc_n=pfull_n, sc_s=pfull_s, rf_n=ones, rf_s=ones, cam_n=ones, cam_s=ones,
        tgt_rf_bg=100.0, include_mcu=False,
    )

    # T1
    zeros = np.zeros(len(base_df), dtype=float)
    sc_t1 = np.where(pass_a, pac, 0.0)
    methods["T1"] = dict(
        sc_n=sc_t1, sc_s=sc_t1, rf_n=zeros, rf_s=zeros,
        cam_n=pass_a.astype(float), cam_s=pass_a.astype(float),
        tgt_rf_bg=0.0, include_mcu=True,
    )

    # T4 (gamma = 1.0, Canonical)
    fast_n = pass_a & (prf_n >= fast_th)
    fast_s = pass_a & (prf_s >= fast_th)
    sc_t4_n = np.where(~pass_a, 0.0, np.where(fast_n, prf_n, pfull_n))
    sc_t4_s = np.where(~pass_a, 0.0, np.where(fast_s, prf_s, pfull_s))
    methods["T4 (gamma=1.0)"] = dict(
        sc_n=sc_t4_n, sc_s=sc_t4_s,
        rf_n=pass_a.astype(float), rf_s=pass_a.astype(float),
        cam_n=(pass_a & (~fast_n)).astype(float), cam_s=(pass_a & (~fast_s)).astype(float),
        tgt_rf_bg=np.nan, include_mcu=True,
    )

    # T5-Naive
    rf_naive = pass_a & (pvis < 0.50)
    sc_naive_n = np.where(~pass_a, 0.0, np.where(rf_naive, np.maximum(pac, pfull_n), pac))
    sc_naive_s = np.where(~pass_a, 0.0, np.where(rf_naive, np.maximum(pac, pfull_s), pac))
    methods["T5-Naive"] = dict(
        sc_n=sc_naive_n, sc_s=sc_naive_s,
        rf_n=rf_naive.astype(float), rf_s=rf_naive.astype(float),
        cam_n=pass_a.astype(float), cam_s=pass_a.astype(float),
        tgt_rf_bg=np.nan, include_mcu=True,
    )

    # T5-Conflict
    for tgt in conflict_targets:
        rf_c = np.zeros(len(base_df), dtype=bool)
        for sd in [42, 1024, 2026]:
            m_sd = (base_df["seed"].values == sd)
            for f in [1, 2, 3, 4, 5]:
                m_va = m_sd & (base_df["fold"].values == f)
                m_tr = m_sd & (base_df["fold"].values != f)
                bg_tr = m_tr & (y == 0)
                eff_g = np.where(pass_a[bg_tr] & (pvis[bg_tr] < 0.50), g_scores[bg_tr], -1.0)
                tau_c = float(np.quantile(eff_g, 1.0 - tgt))
                rf_c[m_va] = pass_a[m_va] & (pvis[m_va] < 0.50) & (g_scores[m_va] >= tau_c)
        sc_cn = np.where(~pass_a, 0.0, np.where(rf_c, np.maximum(pac, pfull_n), pac))
        sc_cs = np.where(~pass_a, 0.0, np.where(rf_c, np.maximum(pac, pfull_s), pac))
        methods[f"T5-Conflict (Tgt<={int(tgt*100)}%)"] = dict(
            sc_n=sc_cn, sc_s=sc_cs,
            rf_n=rf_c.astype(float), rf_s=rf_c.astype(float),
            cam_n=pass_a.astype(float), cam_s=pass_a.astype(float),
            tgt_rf_bg=round(tgt * 100.0, 1), include_mcu=True,
        )

    return methods


def main():
    sha = assert_spark_ledger_hash()
    print(f"🔒 Verified Spark Master Ledger SHA-256: {sha}\n", flush=True)
    df = pd.read_csv(SPARK_LEDGER_PATH)
    base_df = df[df["method"] == "T4"].sort_values(["seed", "fold", "sample_idx"]).reset_index(drop=True)
    y = base_df["label"].values.astype(int)
    pos = (y == 1)
    neg = (y == 0)
    pvis = base_df["p_vis_roi"].values
    wk_pos = pos & (pvis < 0.50)

    g_ast = base_df["p_ast"].values
    pass_ast = (base_df["path_norm"].values != "Sleep_Audio_Reject")
    g_kd, pass_kd = get_kd_gbdt_oof_scores(base_df)

    # Build all methods for both gates
    gate_configs = [
        ("KD-896D-GBDT (35%)", g_kd, pass_kd, [0.07, 0.03]),
        ("AST (10%)", g_ast, pass_ast, [0.02, 0.01]),
    ]

    summary_rows = []
    boot_rows = []
    ledger_parts = []
    plot_data = {}

    for gname, g_sc, p_a, tgts in gate_configs:
        methods = build_gate_methods(base_df, g_sc, p_a, tgts)
        preds = {}
        for mname, md in methods.items():
            pn_or, ps_or, pn_st, ps_st, tau_st = compute_preds(base_df, md["sc_n"], md["sc_s"])
            preds[mname] = (pn_or, ps_or, pn_st, ps_st, tau_st)

            r_rf, r_cam, r_rf_bg, r_cam_bg = expected_activation_rates(
                md["rf_n"], md["rf_s"], md["cam_n"], md["cam_s"], y
            )
            inc_mcu = md["include_mcu"]
            pA, sA = compute_expected_power(r_rf, r_cam, "A_TRIDENT", include_mcu=inc_mcu)
            pBp, sBp = compute_expected_power(r_rf, r_cam, "B_Pluto", include_mcu=inc_mcu)
            pBh, sBh = compute_expected_power(r_rf, r_cam, "B_HackRF", include_mcu=inc_mcu)

            # Clip-seed & unique-clip counts
            n_or_cs, n_tot_cs, n_or_cl_avg, n_or_cl_maj, n_tot_cl = clip_level_stats(base_df, pn_or, pos)
            s_or_cs, _, s_or_cl_avg, s_or_cl_maj, _ = clip_level_stats(base_df, ps_or, pos)
            n_st_cs, _, n_st_cl_avg, n_st_cl_maj, _ = clip_level_stats(base_df, pn_st, pos)
            s_st_cs, _, s_st_cl_avg, s_st_cl_maj, _ = clip_level_stats(base_df, ps_st, pos)
            wk_or_cs, wk_tot_cs, wk_or_cl_avg, wk_or_cl_maj, wk_tot_cl = clip_level_stats(base_df, pn_or, wk_pos)

            # Session bootstrap absolute CIs for this method
            abs_or = session_paired_bootstrap(base_df, pn_or, ps_or, pn_or, ps_or, B=10000, seed=42)
            abs_st = session_paired_bootstrap(base_df, pn_st, ps_st, pn_st, ps_st, B=10000, seed=42)

            rn_or = pn_or[pos].mean() * 100.0
            rs_or = ps_or[pos].mean() * 100.0
            eff_or = 0.8 * rn_or + 0.2 * rs_or
            rn_st = pn_st[pos].mean() * 100.0
            rs_st = ps_st[pos].mean() * 100.0
            eff_st = 0.8 * rn_st + 0.2 * rs_st
            fpr_st = pn_st[neg].mean() * 100.0

            row = {
                "gate": gname,
                "method": mname,
                "bg_cam_wake_pct": round(r_cam_bg * 100.0, 2),
                "tgt_bg_rf_pct": md["tgt_rf_bg"],
                "act_bg_rf_pct": round(r_rf_bg * 100.0, 2),
                "or_norm_pct": round(rn_or, 2),
                "or_norm_cs": f"{n_or_cs}/{n_tot_cs}",
                "or_norm_clips": f"{n_or_cl_avg:.1f}/{n_tot_cl} (maj {n_or_cl_maj})",
                "or_norm_ci95": f"[{abs_or['absA_norm_ci'][0]:.1f}, {abs_or['absA_norm_ci'][1]:.1f}]",
                "or_sil_pct": round(rs_or, 2),
                "or_sil_cs": f"{s_or_cs}/{n_tot_cs}",
                "or_eff_pct": round(eff_or, 2),
                "or_eff_ci95": f"[{abs_or['absA_eff_ci'][0]:.1f}, {abs_or['absA_eff_ci'][1]:.1f}]",
                "or_wk_norm_pct": round(pn_or[wk_pos].mean() * 100.0, 1),
                "or_wk_norm_cs": f"{wk_or_cs}/{wk_tot_cs} ({wk_or_cl_avg:.1f}/{wk_tot_cl} clips)",
                "or_wk_sil_pct": round(ps_or[wk_pos].mean() * 100.0, 1),
                "st_norm_pct": round(rn_st, 2),
                "st_sil_pct": round(rs_st, 2),
                "st_eff_pct": round(eff_st, 2),
                "st_eff_ci95": f"[{abs_st['absA_eff_ci'][0]:.1f}, {abs_st['absA_eff_ci'][1]:.1f}]",
                "st_fpr_pct": round(fpr_st, 2),
                "profA_mw": pA, "profA_sav": sA,
                "profB_pluto_mw": pBp, "profB_pluto_sav": sBp,
                "profB_hackrf_mw": pBh, "profB_hackrf_sav": sBh,
            }
            summary_rows.append(row)
            plot_data[(gname, mname)] = {
                "pA": pA, "pBp": pBp, "pBh": pBh,
                "or_norm": rn_or, "or_norm_ci": abs_or["absA_norm_ci"],
                "or_eff": eff_or, "or_eff_ci": abs_or["absA_eff_ci"],
                "or_sil": rs_or,
            }

            # Append per-sample rows for unified canonical ledger (KD-GBDT & AST)
            part = base_df[["seed", "fold", "sample_idx", "session", "label", "p_vis_roi", "p_rf_norm", "p_ac", "p_full_norm", "p_full_silent"]].copy()
            part["gate"] = gname
            part["method"] = mname
            part["sc_norm"] = md["sc_n"]
            part["sc_silent"] = md["sc_s"]
            part["rf_woken"] = md["rf_n"].astype(int)
            part["cam_woken_norm"] = md["cam_n"].astype(int)
            part["pred_n_oracle"] = pn_or
            part["pred_s_oracle"] = ps_or
            part["pred_n_strict"] = pn_st
            part["pred_s_strict"] = ps_st
            ledger_parts.append(part)

        # Paired Session-Clustered Bootstrap Comparisons
        pairs = [
            (f"T5-Conflict (Tgt<={int(tgts[-1]*100)}%)", "T1"),
            (f"T5-Conflict (Tgt<={int(tgts[0]*100)}%)", "T1"),
            (f"T5-Conflict (Tgt<={int(tgts[-1]*100)}%)", "T4 (gamma=1.0)"),
            ("T4 (gamma=1.0)", "T1"),
        ]
        for mA, mB in pairs:
            for regime, idx_n, idx_s in [("Oracle@1%", 0, 1), ("Strict_OOF", 2, 3)]:
                res = session_paired_bootstrap(
                    base_df, preds[mA][idx_n], preds[mA][idx_s],
                    preds[mB][idx_n], preds[mB][idx_s], B=10000, seed=42
                )
                boot_rows.append({
                    "gate": gname, "regime": regime, "comparison": f"{mA} - {mB}",
                    "n_pos_sessions": res["n_pos_sessions"],
                    "diff_norm_pp": res["diff_norm"], "ci95_norm": str(res["ci_norm"]), "p_norm": res["p_norm"],
                    "diff_sil_pp": res["diff_sil"], "ci95_sil": str(res["ci_sil"]),
                    "diff_eff_pp": res["diff_eff"], "ci95_eff": str(res["ci_eff"]), "p_eff": res["p_eff"],
                    "diff_wk_norm_pp": res["diff_wk_norm"], "ci95_wk_norm": str(res["ci_wk_norm"]), "p_wk": res["p_wk"],
                })

        # =====================================================================
        # DIAGNOSTIC: Why do T5-Naive, T5-Conflict(<=7%), T5-Conflict(<=3%)
        # produce identical Strict OOF recall & FPR on KD-GBDT?
        # =====================================================================
        if "KD-896D" in gname:
            print("=" * 110)
            print("🔍 DIAGNOSTIC: Why T5-Naive, T5-Conflict(<=7%), T5-Conflict(<=3%) Have Identical Strict OOF (90.99%, FPR 3.11%)")
            print("=" * 110)
            m_list = ["T5-Naive", "T5-Conflict (Tgt<=7%)", "T5-Conflict (Tgt<=3%)"]
            for m in m_list:
                pn_or, ps_or, pn_st, ps_st, tau_st = preds[m]
                rf_w = methods[m]["rf_n"].astype(bool)
                print(f"  {m:24s}: RF_woken_DR={rf_w[pos].sum()}/{pos.sum()}, RF_woken_BG={rf_w[neg].sum()}/{neg.sum()} "
                      f"| OOF tau mean={tau_st.mean():.4f} (unique fold taus: {len(np.unique(np.round(tau_st, 5)))})")
            # Compare per-sample Strict OOF predictions between T5-Naive and T5-Conflict(<=3%)
            pn_naive = preds["T5-Naive"][2]
            pn_c3 = preds["T5-Conflict (Tgt<=3%)"][2]
            ps_naive = preds["T5-Naive"][3]
            ps_c3 = preds["T5-Conflict (Tgt<=3%)"][3]
            tau_naive = preds["T5-Naive"][4]
            tau_c3 = preds["T5-Conflict (Tgt<=3%)"][4]
            print(f"  Exact OOF tau identical between Naive & Conflict<=3%: {np.allclose(tau_naive, tau_c3)} "
                  f"(max diff = {np.max(np.abs(tau_naive - tau_c3)):.6f})")
            print(f"  Exact OOF pred_n identical on DR: {np.array_equal(pn_naive[pos], pn_c3[pos])} "
                  f"(diff count = {np.sum(pn_naive[pos] != pn_c3[pos])})")
            print(f"  Exact OOF pred_s identical on DR: {np.array_equal(ps_naive[pos], ps_c3[pos])} "
                  f"(diff count = {np.sum(ps_naive[pos] != ps_c3[pos])})")
            print(f"  Exact OOF pred_n identical on BG: {np.array_equal(pn_naive[neg], pn_c3[neg])} "
                  f"(diff count = {np.sum(pn_naive[neg] != pn_c3[neg])})")
            # Check which DR clips were rescued by RF under Strict OOF vs Oracle@1%
            pn_t1_st = preds["T1"][2]
            resc_oof_naive = (pn_naive == 1) & (pn_t1_st == 0) & pos
            resc_oof_c3 = (pn_c3 == 1) & (pn_t1_st == 0) & pos
            print(f"  Clips rescued over T1 under Strict OOF: Naive={resc_oof_naive.sum()} ({len(np.unique(base_df['sample_idx'][resc_oof_naive]))} unique clips), "
                  f"Conflict<=3%={resc_oof_c3.sum()} ({len(np.unique(base_df['sample_idx'][resc_oof_c3]))} unique clips)")
            print(f"  KD-GBDT audio scores of those rescued clips: {np.sort(g_sc[resc_oof_naive]).round(4)}")
            # Check Oracle@1% rescued clips difference
            pn_t1_or = preds["T1"][0]
            resc_or_naive = (preds["T5-Naive"][0] == 1) & (pn_t1_or == 0) & pos
            resc_or_c3 = (preds["T5-Conflict (Tgt<=3%)"][0] == 1) & (pn_t1_or == 0) & pos
            print(f"  Clips rescued over T1 under Oracle@1%: Naive={resc_or_naive.sum()} ({len(np.unique(base_df['sample_idx'][resc_or_naive]))} unique clips), "
                  f"Conflict<=3%={resc_or_c3.sum()} ({len(np.unique(base_df['sample_idx'][resc_or_c3]))} unique clips)")

    # Save CSVs
    sum_df = pd.DataFrame(summary_rows)
    boot_df = pd.DataFrame(boot_rows)
    ledger_df = pd.concat(ledger_parts, ignore_index=True)

    sum_csv = os.path.join(RESULTS_DIR, "canonical_gamma1_t5_summary.csv")
    boot_csv = os.path.join(RESULTS_DIR, "canonical_t5_session_bootstrap_ci.csv")
    led_csv = os.path.join(RESULTS_DIR, "canonical_gamma1_t5_ledger.csv")
    sum_df.to_csv(sum_csv, index=False)
    boot_df.to_csv(boot_csv, index=False)
    ledger_df.to_csv(led_csv, index=False)

    print("\n" + "=" * 130)
    print("📊 CANONICAL SUMMARY TABLE (gamma = 1.0, Clip-Seed & Unique-Clip Counts, Target vs Actual BG RF Wake)")
    print("=" * 130)
    cols_show = ["gate", "method", "tgt_bg_rf_pct", "act_bg_rf_pct", "or_norm_pct", "or_norm_cs",
                 "or_norm_clips", "or_sil_pct", "or_eff_pct", "st_eff_pct", "st_fpr_pct", "profA_mw", "profB_pluto_mw"]
    print(sum_df[cols_show].to_string(index=False))

    print("\n" + "=" * 130)
    print("📈 SESSION-CLUSTERED PAIRED BOOTSTRAP (B=10,000 over unique positive sessions)")
    print("=" * 130)
    print(boot_df.to_string(index=False))

    # =========================================================================
    # GENERATE 2-PANEL POWER-RECALL PARETO FIGURE WITH 95% BOOTSTRAP CIs
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.4), dpi=300)
    panel_specs = [
        (axes[0], "pA", "Profile A: TRIDENT Benchtop + 50 mW MCU\n(Cam 6.0 W >> USRP 2.51 W; AO-Tri = 8,858 mW)", "Sensor + MCU Power (mW)"),
        (axes[1], "pBp", "Profile B: Low-Power Edge + 50 mW MCU\n(PlutoSDR 1.5 W [est.] >> OV2640 125 mW; AO-Tri = 1,626 mW)", "Sensor + MCU Power (mW)"),
    ]
    style_map = {
        "T1":                      {"color": "#1f77b4", "marker": "o", "label": "T1 (Audio→Cam)"},
        "T5-Conflict (Tgt<=3%)":   {"color": "#2ca02c", "marker": "s", "label": "T5-Conflict (RF≤3%)"},
        "T5-Conflict (Tgt<=7%)":   {"color": "#17becf", "marker": "D", "label": "T5-Conflict (RF≤7%)"},
        "T5-Conflict (Tgt<=1%)":   {"color": "#2ca02c", "marker": "s", "label": "T5-Conflict (RF≤1%)"},
        "T4 (gamma=1.0)":          {"color": "#ff7f0e", "marker": "^", "label": "T4 (Audio→RF→Cam, γ=1)"},
        "AO-Tri":                  {"color": "#d62728", "marker": "X", "label": "AO-Tri (Always-On)"},
    }

    for ax, pkey, title, xlabel in panel_specs:
        # Plot KD-896D-GBDT (filled markers) and AST (hollow markers)
        kd_methods = ["T1", "T5-Conflict (Tgt<=3%)", "T5-Conflict (Tgt<=7%)", "T4 (gamma=1.0)", "AO-Tri"]
        ast_methods = ["T1", "T5-Conflict (Tgt<=1%)", "T4 (gamma=1.0)"]

        # Connect KD-GBDT Pareto frontier (T1 -> T5(3%) -> T4 -> AO-Tri)
        xs_kd, ys_kd = [], []
        for m in ["T1", "T5-Conflict (Tgt<=3%)", "T4 (gamma=1.0)", "AO-Tri"]:
            d = plot_data[("KD-896D-GBDT (35%)", m)]
            xs_kd.append(d[pkey])
            ys_kd.append(d["or_eff"])
        ax.plot(xs_kd, ys_kd, "--", color="#555555", alpha=0.55, lw=1.2, zorder=1)

        for m in kd_methods:
            d = plot_data[("KD-896D-GBDT (35%)", m)]
            st = style_map[m]
            y_val = d["or_eff"]
            yerr_lo = max(0.0, y_val - d["or_eff_ci"][0])
            yerr_hi = max(0.0, d["or_eff_ci"][1] - y_val)
            ax.errorbar(
                d[pkey], y_val, yerr=[[yerr_lo], [yerr_hi]],
                fmt=st["marker"], color=st["color"], markersize=8.5, capsize=3.5, lw=1.3,
                label=f"KD-GBDT: {st['label']}", zorder=3
            )

        for m in ast_methods:
            d = plot_data[("AST (10%)", m)]
            st = style_map[m]
            y_val = d["or_eff"]
            yerr_lo = max(0.0, y_val - d["or_eff_ci"][0])
            yerr_hi = max(0.0, d["or_eff_ci"][1] - y_val)
            ax.errorbar(
                d[pkey], y_val, yerr=[[yerr_lo], [yerr_hi]],
                fmt=st["marker"], color=st["color"], mfc="white", mew=1.8, markersize=8.0,
                capsize=3.0, lw=1.1, alpha=0.85,
                label=f"AST: {st['label']}", zorder=2
            )

        ax.set_title(title, fontsize=10.5, fontweight="bold", pad=8)
        ax.set_xlabel(xlabel, fontsize=10)
        ax.set_ylabel("80/20 Effective Recall @ 1% FPR (%)\n(with Session-Bootstrap 95% CI)", fontsize=9.5)
        ax.set_ylim(87.0, 99.5)
        ax.grid(True, linestyle=":", alpha=0.5)

    # Shared clean legend below
    handles, labels = axes[0].get_legend_handles_labels()
    # Deduplicate while keeping order
    seen, uh, ul = set(), [], []
    for h, l in zip(handles, labels):
        if l not in seen:
            seen.add(l); uh.append(h); ul.append(l)
    fig.legend(uh, ul, loc="lower center", ncol=4, fontsize=8.3, frameon=True, bbox_to_anchor=(0.5, -0.02))
    plt.tight_layout(rect=[0, 0.10, 1, 1])

    fig_path = os.path.join(RESULTS_DIR, "p1_topology_pareto_gamma1_t5.png")
    plt.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"\n✅ Saved {sum_csv}, {boot_csv}, {led_csv}, and {fig_path}")


if __name__ == "__main__":
    main()
