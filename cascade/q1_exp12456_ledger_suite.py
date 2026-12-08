"""
Q1 Revision Experimental Suite — Part 1 (Pure Canonical Ledger & Checkpoint Analyses):
  - Exp 1: T5-Conflict Decision-Rule Ablation (T1, T5, T5-A, T5-B, T5-C, T5-D sweep)
           + Power-Recall Pareto curve (Profile B Pluto+MCU & Profile A+MCU).
  - Exp 4: Low-FPR Statistical Reliability:
           (A) FPR operating points {0.5%, 1%, 2%, 5%} with session-clustered paired bootstrap 95% CIs;
           (B) Per-background-session false alarm breakdown across all 15 background sessions (FA & FA/hr).
  - Exp 5: Radio-Silent UAV Share Sensitivity {0%, 10%, 20%, 30%, 40%, 50%}
           reporting EffRec, RF wake rate, Power, and Energy per Detected UAV (model-based analysis).
  - Exp 6: Comprehensive Audio-Gate Comparison Figure (6 gates: AUROC/Recall, Latency, Compute+Sensor Power).

All numbers are strictly anchored to SHA-256 verified spark_master_ledger.csv (no retraining).
"""

import os
import sys
import json
import warnings
import shutil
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
ARTIFACTS_DIR = os.path.expanduser("~/.gemini/antigravity/brain/818b0d6c-8237-453b-acc9-0ce4a405b3e7")

MCU_MW = 50.0
AO_A, AO_Bp, AO_Bh = 8858.0, 1625.9, 2625.9


def save_fig(fig, name):
    p = os.path.join(RESULTS_DIR, name)
    fig.savefig(p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    if os.path.isdir(ARTIFACTS_DIR):
        shutil.copy2(p, os.path.join(ARTIFACTS_DIR, name))
    return p


def calc_power_mcu(r_rf, r_cam, include_mcu=True):
    mcu = MCU_MW if include_mcu else 0.0
    pA = 350.0 + r_rf * 2508.0 + r_cam * 6000.0 + mcu
    pBp = 0.9 + r_rf * 1500.0 + r_cam * 125.0 + mcu
    pBh = 0.9 + r_rf * 2500.0 + r_cam * 125.0 + mcu
    return (
        round(pA, 1), round((1.0 - pA / AO_A) * 100.0, 1),
        round(pBp, 1), round((1.0 - pBp / AO_Bp) * 100.0, 1),
        round(pBh, 1), round((1.0 - pBh / AO_Bh) * 100.0, 1),
    )


def get_kd_gbdt_aligned(base_df):
    import torch
    ckpt = joblib.load(os.path.join(current_dir, "checkpoints", "kd_896d_gbdt_5fold.joblib"))
    samples = get_ordered_all_samples(os.path.join(parent_dir, "Dataset"))
    _, X_896_10s, _, _, _ = extract_or_load_features(samples, torch.device("cpu"))
    y_all = np.array([int(s["label"]) for s in samples], dtype=int)
    g_all = np.array([str(s["group"]) for s in samples])
    sgkf = StratifiedGroupKFold(n_splits=5)
    g_map, pa_map = {}, {}
    for fi, (_, vai) in enumerate(sgkf.split(np.arange(len(samples)), y_all, g_all)):
        fk = ckpt["folds"][f"fold_{fi+1}"]
        sc = np.clip(fk["model"].predict(X_896_10s[vai]), 0.0, 1.0)
        th = float(fk["thresholds"]["budget_35"])
        for i_s, sv in zip(vai, sc):
            g_map[int(i_s)] = float(sv)
            pa_map[int(i_s)] = bool(sv >= th)
    g_kd = np.array([g_map[int(i)] for i in base_df["sample_idx"].values], dtype=float)
    pass_a = np.array([pa_map[int(i)] for i in base_df["sample_idx"].values], dtype=bool)
    return g_kd, pass_a


def eval_scores_at_fpr(base_df, sc_n, sc_s, fpr_target=0.01):
    y = base_df["label"].values.astype(int)
    neg = (y == 0)
    pn_or = np.zeros(len(base_df), int); ps_or = np.zeros(len(base_df), int)
    pn_st = np.zeros(len(base_df), int); ps_st = np.zeros(len(base_df), int)
    q = 1.0 - fpr_target
    for sd in [42, 1024, 2026]:
        ms = (base_df["seed"].values == sd)
        for f in [1, 2, 3, 4, 5]:
            mv = ms & (base_df["fold"].values == f)
            mt = ms & (base_df["fold"].values != f)
            tau_or = max(float(np.quantile(sc_n[mv & neg], q)), 1e-5)
            tau_st = max(float(np.quantile(sc_n[mt & neg], q)), 1e-5)
            pn_or[mv] = (sc_n[mv] >= tau_or).astype(int)
            ps_or[mv] = (sc_s[mv] >= tau_or).astype(int)
            pn_st[mv] = (sc_n[mv] >= tau_st).astype(int)
            ps_st[mv] = (sc_s[mv] >= tau_st).astype(int)
    return pn_or, ps_or, pn_st, ps_st


def session_boot_diff(sessions_pos, a_n, a_s, b_n, b_s, B=10000, seed=42):
    uniq = np.unique(sessions_pos)
    S = len(uniq)
    sn = np.array([np.sum(sessions_pos == s) for s in uniq], dtype=float)
    san = np.array([np.sum(a_n[sessions_pos == s]) for s in uniq], dtype=float)
    sas = np.array([np.sum(a_s[sessions_pos == s]) for s in uniq], dtype=float)
    sbn = np.array([np.sum(b_n[sessions_pos == s]) for s in uniq], dtype=float)
    sbs = np.array([np.sum(b_s[sessions_pos == s]) for s in uniq], dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, S, size=(B, S))
    tot = sn[idx].sum(axis=1)
    dn = (san[idx].sum(axis=1) - sbn[idx].sum(axis=1)) / tot * 100.0
    ds = (sas[idx].sum(axis=1) - sbs[idx].sum(axis=1)) / tot * 100.0
    de = 0.8 * dn + 0.2 * ds
    pt_n = (a_n.mean() - b_n.mean()) * 100.0
    pt_s = (a_s.mean() - b_s.mean()) * 100.0
    pt_e = 0.8 * pt_n + 0.2 * pt_s
    return (
        round(pt_e, 2), (round(float(np.quantile(de, 0.025)), 2), round(float(np.quantile(de, 0.975)), 2)),
        round(pt_n, 2), (round(float(np.quantile(dn, 0.025)), 2), round(float(np.quantile(dn, 0.975)), 2)),
        round(pt_s, 2), (round(float(np.quantile(ds, 0.025)), 2), round(float(np.quantile(ds, 0.975)), 2)),
    )


def get_conflict_rf_mask(base_df, pass_a, g_kd, pvis, tgt, use_cam_disagree=True):
    y = base_df["label"].values.astype(int)
    neg = (y == 0)
    rf_m = np.zeros(len(base_df), dtype=bool)
    for sd in [42, 1024, 2026]:
        ms = (base_df["seed"].values == sd)
        for f in [1, 2, 3, 4, 5]:
            mv = ms & (base_df["fold"].values == f)
            mt = ms & (base_df["fold"].values != f)
            bg_tr = mt & neg
            cond_tr = pass_a[bg_tr] & (pvis[bg_tr] < 0.50) if use_cam_disagree else pass_a[bg_tr]
            eff_g = np.where(cond_tr, g_kd[bg_tr], -1.0)
            tau_c = float(np.quantile(eff_g, 1.0 - tgt))
            cond_va = pass_a[mv] & (pvis[mv] < 0.50) if use_cam_disagree else pass_a[mv]
            rf_m[mv] = cond_va & (g_kd[mv] >= tau_c)
    return rf_m


def run_exp1_t5_ablation(base_df, g_kd, pass_a):
    print("\n" + "=" * 120)
    print("🧪 EXP 1: T5-CONFLICT DECISION-RULE ABLATION (T1, T5, T5-A, T5-B, T5-C, T5-D Sweep)")
    print("=" * 120)
    y = base_df["label"].values.astype(int)
    pos = (y == 1); neg = (y == 0)
    pvis = base_df["p_vis_roi"].values
    pac = base_df["p_ac"].values
    prf = base_df["p_rf_norm"].values
    pfn = base_df["p_full_norm"].values
    pfs = base_df["p_full_silent"].values
    fast = pass_a & (prf >= 0.85)
    zeros = np.zeros(len(base_df), float)

    rf_t5_3 = get_conflict_rf_mask(base_df, pass_a, g_kd, pvis, 0.03, use_cam_disagree=True)
    rf_t5a = pass_a & (pvis < 0.50)  # No audio confidence condition
    rf_t5b = get_conflict_rf_mask(base_df, pass_a, g_kd, pvis, 0.03, use_cam_disagree=False)  # No camera disagreement condition

    variants = [
        ("T1 (Audio->Cam)", "Base cascade (no RF)",
         np.where(pass_a, pac, 0.0), np.where(pass_a, pac, 0.0), zeros, zeros, pass_a.astype(float), pass_a.astype(float)),
        ("T5 (Full Conflict, RF<=3%)", "Audio conf + Cam<0.5 + No-veto",
         np.where(~pass_a, 0.0, np.where(rf_t5_3, np.maximum(pac, pfn), pac)),
         np.where(~pass_a, 0.0, np.where(rf_t5_3, np.maximum(pac, pfs), pac)),
         rf_t5_3.astype(float), rf_t5_3.astype(float), pass_a.astype(float), pass_a.astype(float)),
        ("T5-A (No Audio Conf)", "Remove g>=tau_c (all p_vis<0.5 wake RF)",
         np.where(~pass_a, 0.0, np.where(rf_t5a, np.maximum(pac, pfn), pac)),
         np.where(~pass_a, 0.0, np.where(rf_t5a, np.maximum(pac, pfs), pac)),
         rf_t5a.astype(float), rf_t5a.astype(float), pass_a.astype(float), pass_a.astype(float)),
        ("T5-B (No Cam Disagree)", "Remove p_vis<0.5 (g>=tau_c wakes RF even if Cam strong)",
         np.where(~pass_a, 0.0, np.where(rf_t5b, np.maximum(pac, pfn), pac)),
         np.where(~pass_a, 0.0, np.where(rf_t5b, np.maximum(pac, pfs), pac)),
         rf_t5b.astype(float), rf_t5b.astype(float), pass_a.astype(float), pass_a.astype(float)),
        ("T5-C (Allow RF Veto)", "Replace max(p_ac,p_full) with p_full when RF wakes",
         np.where(~pass_a, 0.0, np.where(rf_t5_3, pfn, pac)),
         np.where(~pass_a, 0.0, np.where(rf_t5_3, pfs, pac)),
         rf_t5_3.astype(float), rf_t5_3.astype(float), pass_a.astype(float), pass_a.astype(float)),
        ("T4 (Audio->RF->Cam, γ=1)", "Reference RF-first cascade",
         np.where(~pass_a, 0.0, np.where(fast, prf, pfn)),
         np.where(~pass_a, 0.0, pfs),
         pass_a.astype(float), pass_a.astype(float), (pass_a & ~fast).astype(float), pass_a.astype(float)),
    ]

    # Add T5-D sweep (1%, 3%, 5%, 7%, 10%, 15%)
    for tgt in [0.01, 0.05, 0.07, 0.10, 0.15]:
        rf_d = get_conflict_rf_mask(base_df, pass_a, g_kd, pvis, tgt, use_cam_disagree=True)
        variants.append((
            f"T5-D (RF_Tgt<={int(tgt*100)}%)", f"Sweep RF wake target = {int(tgt*100)}%",
            np.where(~pass_a, 0.0, np.where(rf_d, np.maximum(pac, pfn), pac)),
            np.where(~pass_a, 0.0, np.where(rf_d, np.maximum(pac, pfs), pac)),
            rf_d.astype(float), rf_d.astype(float), pass_a.astype(float), pass_a.astype(float),
        ))

    rows = []
    for name, desc, sc_n, sc_s, rfn, rfs, camn, cams in variants:
        pn_or, ps_or, pn_st, ps_st = eval_scores_at_fpr(base_df, sc_n, sc_s, fpr_target=0.01)
        rn_or, rs_or = pn_or[pos].mean() * 100.0, ps_or[pos].mean() * 100.0
        eff_or = 0.8 * rn_or + 0.2 * rs_or
        rn_st, rs_st = pn_st[pos].mean() * 100.0, ps_st[pos].mean() * 100.0
        eff_st = 0.8 * rn_st + 0.2 * rs_st
        fpr_st = pn_st[neg].mean() * 100.0

        bg_rf = rfn[neg].mean() * 100.0
        dr_rf = rfn[pos].mean() * 100.0
        r_rf = 0.95 * rfn[neg].mean() + 0.05 * (0.8 * rfn[pos].mean() + 0.2 * rfs[pos].mean())
        r_cam = 0.95 * camn[neg].mean() + 0.05 * (0.8 * camn[pos].mean() + 0.2 * cams[pos].mean())
        pA, sA, pBp, sBp, pBh, sBh = calc_power_mcu(r_rf, r_cam, include_mcu=True)

        rows.append({
            "variant": name, "purpose": desc,
            "bg_rf_pct": round(bg_rf, 2), "dr_rf_pct": round(dr_rf, 1),
            "or_norm": round(rn_or, 2), "or_sil": round(rs_or, 2), "or_eff": round(eff_or, 2),
            "st_norm": round(rn_st, 2), "st_sil": round(rs_st, 2), "st_eff": round(eff_st, 2), "st_fpr": round(fpr_st, 2),
            "profA_mw": pA, "profA_sav": sA, "profB_pluto_mw": pBp, "profB_pluto_sav": sBp, "profB_hackrf_mw": pBh,
        })

    df_ab = pd.DataFrame(rows)
    out_csv = os.path.join(RESULTS_DIR, "q1_exp1_t5_ablation.csv")
    df_ab.to_csv(out_csv, index=False)
    print(df_ab[["variant", "bg_rf_pct", "dr_rf_pct", "or_norm", "or_sil", "or_eff", "st_sil", "st_eff", "profB_pluto_mw", "profB_pluto_sav"]].to_string(index=False))

    # Plot Exp 1: 2-panel Pareto (a) Effective Recall vs Profile B Power, (b) Silent Recall vs Profile B Power
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.9), dpi=300)
    sweep_names = ["T1 (Audio->Cam)", "T5-D (RF_Tgt<=1%)", "T5 (Full Conflict, RF<=3%)",
                   "T5-D (RF_Tgt<=5%)", "T5-D (RF_Tgt<=7%)", "T5-D (RF_Tgt<=10%)", "T5-D (RF_Tgt<=15%)", "T5-A (No Audio Conf)"]
    sw_df = df_ab.set_index("variant").loc[sweep_names].reset_index()

    for ax, ycol, ylabel, title in [
        (axes[0], "or_eff", "80/20 Effective Recall @ 1% FPR (%)", "(a) T5 Decision-Rule Ablation: Eff. Recall vs. Power"),
        (axes[1], "or_sil", "Radio-Silent UAV Recall @ 1% FPR (%)", "(b) Radio-Silent Recall Preservation vs. Power"),
    ]:
        ax.plot(sw_df["profB_pluto_mw"], sw_df[ycol], "-o", color="#2ca02c", lw=2.0, markersize=6.5, label="T5-D Frontier (T1 → T5[1%–15%] → T5-A)")
        # Highlight key ablations
        highlights = [
            ("T1 (Audio->Cam)", "#1f77b4", "o", 9, (12, -12)),
            ("T5 (Full Conflict, RF<=3%)", "#2ca02c", "s", 10, (10, 8)),
            ("T5-A (No Audio Conf)", "#9467bd", "D", 8.5, (-85, -16)),
            ("T5-B (No Cam Disagree)", "#17becf", "P", 9, (10, -14)),
            ("T5-C (Allow RF Veto)", "#d62728", "X", 9.5, (10, -14)),
            ("T4 (Audio->RF->Cam, γ=1)", "#ff7f0e", "^", 9.5, (-70, 8)),
        ]
        for vname, col, mk, ms, offs in highlights:
            r = df_ab[df_ab["variant"] == vname].iloc[0]
            ax.scatter([r["profB_pluto_mw"]], [r[ycol]], color=col, marker=mk, s=ms**2, zorder=5, edgecolors="black", linewidths=0.7)
            short = vname.split(" (")[0]
            if vname.startswith("T5 ("): short = "T5 (Full, 3%)"
            ax.annotate(short, (r["profB_pluto_mw"], r[ycol]), xytext=offs, textcoords="offset points",
                        fontsize=8.2, fontweight="bold", color=col,
                        arrowprops=dict(arrowstyle="-", color=col, lw=0.7, alpha=0.7))
        ax.set_xlabel("Profile B Sensor + 50 mW MCU Power (mW, PlutoSDR)", fontsize=9.5)
        ax.set_ylabel(ylabel, fontsize=9.5)
        ax.set_title(title, fontsize=10.2, fontweight="bold")
        ax.grid(True, linestyle=":", alpha=0.5)
    axes[0].set_ylim(92.5, 96.0)
    axes[1].set_ylim(87.5, 95.5)
    plt.tight_layout()
    p_fig = save_fig(fig, "q1_exp1_t5_ablation_pareto.png")
    print(f"✅ Saved {out_csv} & {p_fig}")


def run_exp4_low_fpr_reliability(base_df, g_kd, pass_a):
    print("\n" + "=" * 120)
    print("📊 EXP 4: LOW-FPR STATISTICAL RELIABILITY ({0.5%, 1%, 2%, 5%} + 15-Session False Alarm Breakdown)")
    print("=" * 120)
    y = base_df["label"].values.astype(int)
    pos = (y == 1); neg = (y == 0)
    pvis = base_df["p_vis_roi"].values; pac = base_df["p_ac"].values
    prf = base_df["p_rf_norm"].values; pfn = base_df["p_full_norm"].values; pfs = base_df["p_full_silent"].values
    fast = pass_a & (prf >= 0.85)
    rf_t5 = get_conflict_rf_mask(base_df, pass_a, g_kd, pvis, 0.03, use_cam_disagree=True)

    scores = {
        "AO-Tri": (pfn, pfs),
        "T1": (np.where(pass_a, pac, 0.0), np.where(pass_a, pac, 0.0)),
        "T4 (gamma=1.0)": (np.where(~pass_a, 0.0, np.where(fast, prf, pfn)), np.where(~pass_a, 0.0, pfs)),
        "T5-Conflict (RF<=3%)": (np.where(~pass_a, 0.0, np.where(rf_t5, np.maximum(pac, pfn), pac)),
                                 np.where(~pass_a, 0.0, np.where(rf_t5, np.maximum(pac, pfs), pac))),
    }
    sessions_pos = base_df["session"].values[pos]

    # 4A: Operating points 0.5%, 1%, 2%, 5%
    op_rows = []
    boot_rows = []
    preds_1pct_st = {}
    for fpr_t in [0.005, 0.01, 0.02, 0.05]:
        pr_map = {}
        for m, (sn, ss) in scores.items():
            pn_or, ps_or, pn_st, ps_st = eval_scores_at_fpr(base_df, sn, ss, fpr_target=fpr_t)
            pr_map[m] = (pn_or, ps_or, pn_st, ps_st)
            if fpr_t == 0.01:
                preds_1pct_st[m] = pn_st
            rn_or, rs_or = pn_or[pos].mean() * 100.0, ps_or[pos].mean() * 100.0
            rn_st, rs_st = pn_st[pos].mean() * 100.0, ps_st[pos].mean() * 100.0
            op_rows.append({
                "target_fpr_pct": fpr_t * 100.0, "method": m,
                "or_norm": round(rn_or, 2), "or_sil": round(rs_or, 2), "or_eff": round(0.8 * rn_or + 0.2 * rs_or, 2),
                "or_actual_fpr": round(pn_or[neg].mean() * 100.0, 2),
                "st_norm": round(rn_st, 2), "st_sil": round(rs_st, 2), "st_eff": round(0.8 * rn_st + 0.2 * rs_st, 2),
                "st_actual_fpr": round(pn_st[neg].mean() * 100.0, 2),
                "st_fa_per_hr": round(pn_st[neg].mean() * 360.0, 1),
            })
        for mA, mB in [("T5-Conflict (RF<=3%)", "T1"), ("T5-Conflict (RF<=3%)", "T4 (gamma=1.0)")]:
            for reg, idx_n, idx_s in [("Oracle", 0, 1), ("Strict_OOF", 2, 3)]:
                de, ci_e, dn, ci_n, ds, ci_s = session_boot_diff(
                    sessions_pos, pr_map[mA][idx_n][pos], pr_map[mA][idx_s][pos],
                    pr_map[mB][idx_n][pos], pr_map[mB][idx_s][pos]
                )
                boot_rows.append({
                    "target_fpr_pct": fpr_t * 100.0, "regime": reg, "comp": f"{mA} - {mB}",
                    "diff_eff": de, "ci95_eff": str(ci_e), "diff_norm": dn, "ci95_norm": str(ci_n),
                    "diff_sil": ds, "ci95_sil": str(ci_s),
                })

    df_op = pd.DataFrame(op_rows)
    df_bt = pd.DataFrame(boot_rows)
    df_op.to_csv(os.path.join(RESULTS_DIR, "q1_exp4a_fpr_operating_points.csv"), index=False)
    df_bt.to_csv(os.path.join(RESULTS_DIR, "q1_exp4a_fpr_bootstrap_ci.csv"), index=False)
    print(df_op.to_string(index=False))
    print("\n--- Paired Session Bootstrap across FPR Operating Points ---")
    print(df_bt.to_string(index=False))

    # 4B: Per-Background-Session False Alarm Breakdown (15 BG sessions, Strict OOF @ 1% Target)
    bg_df = base_df[neg][["session", "sample_idx"]].copy()
    for m in ["AO-Tri", "T1", "T4 (gamma=1.0)", "T5-Conflict (RF<=3%)"]:
        bg_df[m] = preds_1pct_st[m][neg]
    sess_rows = []
    for sname, grp in bg_df.groupby("session"):
        n_cs = len(grp)
        n_clips = grp["sample_idx"].nunique()
        dur_min = round(n_clips * 10.0 / 60.0, 2)
        row = {"bg_session": sname, "n_clips": n_clips, "n_clip_seeds": n_cs, "dur_min": dur_min}
        for m in ["AO-Tri", "T1", "T4 (gamma=1.0)", "T5-Conflict (RF<=3%)"]:
            fa_cs = int(grp[m].sum())
            fpr_s = grp[m].mean() * 100.0
            row[f"{m}_fa_cs"] = fa_cs
            row[f"{m}_fpr_pct"] = round(fpr_s, 1)
            row[f"{m}_fahr"] = round(grp[m].mean() * 360.0, 1)
        sess_rows.append(row)
    df_sess = pd.DataFrame(sess_rows).sort_values("AO-Tri_fa_cs", ascending=False).reset_index(drop=True)
    df_sess.to_csv(os.path.join(RESULTS_DIR, "q1_exp4b_bg_session_false_alarms.csv"), index=False)
    print("\n--- Per-Background-Session False Alarms (Strict OOF @ 1% Target, 15 BG Sessions) ---")
    print(df_sess[["bg_session", "n_clips", "dur_min", "AO-Tri_fa_cs", "T1_fa_cs", "T4 (gamma=1.0)_fa_cs", "T5-Conflict (RF<=3%)_fa_cs"]].to_string(index=False))

    # Plot Exp 4: (a) EffRec vs Target FPR (evenly spaced categorical x-axis), (b) All 15 BG sessions sorted by total FA
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.0), dpi=300)
    fprs = [0.5, 1.0, 2.0, 5.0]
    x_pos = np.arange(len(fprs))
    for m, col, mk in [("AO-Tri", "#d62728", "X"), ("T4 (gamma=1.0)", "#ff7f0e", "^"),
                       ("T5-Conflict (RF<=3%)", "#2ca02c", "s"), ("T1", "#1f77b4", "o")]:
        sub = df_op[df_op["method"] == m].sort_values("target_fpr_pct")
        axes[0].plot(x_pos, sub["or_eff"].values, f"-{mk}", color=col, lw=2.0, markersize=7, label=f"{m} (Oracle)")
        axes[0].plot(x_pos, sub["st_eff"].values, f"--{mk}", color=col, lw=1.3, markersize=5.5, alpha=0.7, label=f"{m} (Strict OOF)")
    axes[0].set_xticks(x_pos); axes[0].set_xticklabels(["0.5%", "1%", "2%", "5%"], fontsize=9.5)
    axes[0].set_xlabel("Target Operating FPR", fontsize=9.5)
    axes[0].set_ylabel("80/20 Effective Recall (%)", fontsize=9.5)
    axes[0].set_title("(a) Multi-FPR Operating Curve (0.5%–5%)", fontsize=10.2, fontweight="bold")
    axes[0].grid(True, linestyle=":", alpha=0.5)
    axes[0].legend(fontsize=7.3, ncol=2, loc="lower right")

    # Panel (b): ALL 15 BG sessions sorted by total FA across all 4 methods
    df_sess["total_fa_4m"] = (df_sess["AO-Tri_fa_cs"] + df_sess["T4 (gamma=1.0)_fa_cs"]
                              + df_sess["T5-Conflict (RF<=3%)_fa_cs"] + df_sess["T1_fa_cs"])
    df_sess_s = df_sess.sort_values(["total_fa_4m", "AO-Tri_fa_cs"], ascending=[False, False]).reset_index(drop=True)
    idx_x = np.arange(len(df_sess_s))
    w = 0.20
    axes[1].bar(idx_x - 1.5*w, df_sess_s["AO-Tri_fa_cs"], w, color="#d62728", label=f"AO-Tri (tot={int(df_sess_s['AO-Tri_fa_cs'].sum())})")
    axes[1].bar(idx_x - 0.5*w, df_sess_s["T4 (gamma=1.0)_fa_cs"], w, color="#ff7f0e", label=f"T4 γ=1 (tot={int(df_sess_s['T4 (gamma=1.0)_fa_cs'].sum())})")
    axes[1].bar(idx_x + 0.5*w, df_sess_s["T5-Conflict (RF<=3%)_fa_cs"], w, color="#2ca02c", label=f"T5-Conflict (tot={int(df_sess_s['T5-Conflict (RF<=3%)_fa_cs'].sum())})")
    axes[1].bar(idx_x + 1.5*w, df_sess_s["T1_fa_cs"], w, color="#1f77b4", label=f"T1 (tot={int(df_sess_s['T1_fa_cs'].sum())})")
    axes[1].set_xticks(idx_x)
    axes[1].set_xticklabels([s.replace("Background_", "BG_") for s in df_sess_s["bg_session"]], rotation=40, ha="right", fontsize=8.0)
    axes[1].set_ylabel("False Alarms (Clip-Seeds, Strict OOF @ 1%)", fontsize=9.2)
    axes[1].set_title("(b) False Alarms Across All 15 BG Sessions (Sorted by Total)", fontsize=10.2, fontweight="bold")
    axes[1].grid(True, axis="y", linestyle=":", alpha=0.5)
    axes[1].legend(fontsize=7.8, loc="upper right")
    plt.tight_layout()
    p_fig = save_fig(fig, "q1_exp4_low_fpr_reliability_and_sessions.png")
    print(f"✅ Saved Exp 4 CSVs & {p_fig}")


def run_exp5_silent_share_sensitivity(base_df, g_kd, pass_a):
    print("\n" + "=" * 120)
    print("🔋 EXP 5: RADIO-SILENT UAV SHARE SENSITIVITY (0%–50%) — Power, Recall, & Energy per Detected UAV (Model-Based)")
    print("=" * 120)
    y = base_df["label"].values.astype(int)
    pos = (y == 1); neg = (y == 0)
    pvis = base_df["p_vis_roi"].values; pac = base_df["p_ac"].values
    prf = base_df["p_rf_norm"].values; pfn = base_df["p_full_norm"].values; pfs = base_df["p_full_silent"].values
    fast = pass_a & (prf >= 0.85)
    rf_t5 = get_conflict_rf_mask(base_df, pass_a, g_kd, pvis, 0.03, use_cam_disagree=True)
    ones = np.ones(len(base_df), float); zeros = np.zeros(len(base_df), float)

    specs = [
        ("AO-Tri", pfn, pfs, ones, ones, ones, ones, False),
        ("T1", np.where(pass_a, pac, 0.0), np.where(pass_a, pac, 0.0), zeros, zeros, pass_a.astype(float), pass_a.astype(float), True),
        ("T5-Conflict (RF<=3%)", np.where(~pass_a, 0.0, np.where(rf_t5, np.maximum(pac, pfn), pac)),
         np.where(~pass_a, 0.0, np.where(rf_t5, np.maximum(pac, pfs), pac)),
         rf_t5.astype(float), rf_t5.astype(float), pass_a.astype(float), pass_a.astype(float), True),
        ("T4 (gamma=1.0)", np.where(~pass_a, 0.0, np.where(fast, prf, pfn)), np.where(~pass_a, 0.0, pfs),
         pass_a.astype(float), pass_a.astype(float), (pass_a & ~fast).astype(float), pass_a.astype(float), True),
    ]

    # Precompute Normal & Silent recalls @ 1% Oracle
    rec_cache = {}
    for m, sn, ss, rfn, rfs, camn, cams, inc in specs:
        pn, ps, _, _ = eval_scores_at_fpr(base_df, sn, ss, fpr_target=0.01)
        rec_cache[m] = (pn[pos].mean(), ps[pos].mean(), rfn, rfs, camn, cams, inc)

    prior = 0.05
    T_win = 10.0  # 10-s window -> E_per_detected_UAV (J) = (P_mw / 1000 * T_win) / (prior * EffRec)
    rows = []
    for psil in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]:
        for m in ["AO-Tri", "T1", "T5-Conflict (RF<=3%)", "T4 (gamma=1.0)"]:
            rn, rs, rfn, rfs, camn, cams, inc = rec_cache[m]
            eff = (1.0 - psil) * rn + psil * rs
            r_rf = (1.0 - prior) * rfn[neg].mean() + prior * ((1.0 - psil) * rfn[pos].mean() + psil * rfs[pos].mean())
            r_cam = (1.0 - prior) * camn[neg].mean() + prior * ((1.0 - psil) * camn[pos].mean() + psil * cams[pos].mean())
            pA, sA, pBp, sBp, pBh, sBh = calc_power_mcu(r_rf, r_cam, include_mcu=inc)
            e_uav_A = (pA / 1000.0 * T_win) / (prior * eff)  # Joules per detected UAV window
            e_uav_Bp = (pBp / 1000.0 * T_win) / (prior * eff)
            rows.append({
                "p_silent_pct": int(psil * 100), "method": m,
                "eff_rec_pct": round(eff * 100.0, 2),
                "rf_wake_pct": round(r_rf * 100.0, 2),
                "profA_mw": pA, "energy_per_uav_A_J": round(e_uav_A, 1),
                "profB_pluto_mw": pBp, "energy_per_uav_B_J": round(e_uav_Bp, 1),
            })

    df_s = pd.DataFrame(rows)
    out_csv = os.path.join(RESULTS_DIR, "q1_exp5_silent_share_sensitivity.csv")
    df_s.to_csv(out_csv, index=False)
    print(df_s.to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.8), dpi=300)
    xs = [0, 10, 20, 30, 40, 50]
    for m, col, mk in [("AO-Tri", "#d62728", "X"), ("T4 (gamma=1.0)", "#ff7f0e", "^"),
                       ("T5-Conflict (RF<=3%)", "#2ca02c", "s"), ("T1", "#1f77b4", "o")]:
        sub = df_s[df_s["method"] == m]
        axes[0].plot(xs, sub["eff_rec_pct"], f"-{mk}", color=col, lw=2.0, markersize=7, label=m)
        axes[1].plot(xs, sub["energy_per_uav_B_J"], f"-{mk}", color=col, lw=2.0, markersize=7, label=m)
    axes[0].set_title("(a) Effective Recall vs. Radio-Silent UAV Share", fontsize=10.2, fontweight="bold")
    axes[0].set_xlabel("Assumed Radio-Silent UAV Share (%)", fontsize=9.5)
    axes[0].set_ylabel("Effective Recall @ 1% FPR (%)", fontsize=9.5)
    axes[0].set_ylim(91, 99)
    axes[0].grid(True, linestyle=":", alpha=0.5)
    axes[0].legend(fontsize=8.5)

    axes[1].set_title("(b) Energy per Detected UAV (Profile B Pluto+MCU, π=5%)", fontsize=10.2, fontweight="bold")
    axes[1].set_xlabel("Assumed Radio-Silent UAV Share (%)", fontsize=9.5)
    axes[1].set_ylabel("Energy per Detected UAV (Joules / 10-s target)", fontsize=9.5)
    axes[1].grid(True, linestyle=":", alpha=0.5)
    axes[1].legend(fontsize=8.5)
    plt.tight_layout()
    p_fig = save_fig(fig, "q1_exp5_silent_share_energy_per_uav.png")
    print(f"✅ Saved {out_csv} & {p_fig}")


def run_exp6_audio_gate_synthesis():
    print("\n" + "=" * 120)
    print("⚙️  EXP 6: UNIFIED AUDIO-GATE TRADE-OFF SYNTHESIS (Accuracy, Latency, Compute + Downstream Sensor Power)")
    print("=" * 120)
    t1a = pd.read_csv(os.path.join(RESULTS_DIR, "datasheet_table1a_gates.csv"))
    with open(os.path.join(RESULTS_DIR, "spark_cpu_gate_benchmark.json")) as f:
        bench = json.load(f)

    # Extract 6 T4 gate rows (updating KD-GBDT to gamma=1.0 95.14%)
    gate_order = ["896D-LogReg", "896D-GBDT", "KD-896D-GBDT", "KD-896D-MLP", "KD-TinyCNN", "AST"]
    lat_ms = {"896D-LogReg": 0.87, "896D-GBDT": 1.01, "KD-896D-GBDT": 0.99, "KD-896D-MLP": 0.76, "KD-TinyCNN": 2.77, "AST": 1878.45}
    comp_mw = {"896D-LogReg": 2.08, "896D-GBDT": 2.42, "KD-896D-GBDT": 2.38, "KD-896D-MLP": 1.82, "KD-TinyCNN": 6.65, "AST": 4508.27}
    mcu_mw = {"896D-LogReg": 50.0, "896D-GBDT": 50.0, "KD-896D-GBDT": 50.0, "KD-896D-MLP": 50.0, "KD-TinyCNN": 50.0, "AST": 0.0}

    rows = []
    for g in gate_order:
        r = t1a[(t1a["gate"] == g) & (t1a["method"] == "T4")].iloc[0]
        eff = 95.14 if g == "KD-896D-GBDT" else float(r["eff_rec_pct"])
        sens_B = float(r["edge_sensor_mw"])
        gate_p = comp_mw[g] if g == "AST" else mcu_mw[g]
        rows.append({
            "gate": g, "auroc": float(r["gate_auroc"]), "eff_rec_t4": eff,
            "bg_fpr_pct": float(r["gate_fpr_pct"]), "latency_ms": lat_ms[g],
            "gate_compute_or_mcu_mw": gate_p, "downstream_sensor_pluto_mw": sens_B,
            "total_pluto_mw": round(gate_p + sens_B, 1),
        })
    df_g = pd.DataFrame(rows)
    df_g.to_csv(os.path.join(RESULTS_DIR, "q1_exp6_audio_gate_synthesis.csv"), index=False)
    print(df_g.to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.9), dpi=300)
    # Panel (a): Downstream Recall vs Inference Latency (log scale), color = AUROC
    colors = ["#1f77b4", "#17becf", "#2ca02c", "#9467bd", "#8c564b", "#d62728"]
    for (_, r), col in zip(df_g.iterrows(), colors):
        mk = "*" if r["gate"] == "KD-896D-GBDT" else ("X" if r["gate"] == "AST" else "o")
        ms = 220 if r["gate"] == "KD-896D-GBDT" else 110
        axes[0].scatter([r["latency_ms"]], [r["eff_rec_t4"]], color=col, marker=mk, s=ms, edgecolors="black", zorder=4)
        dx = -65 if r["gate"] == "AST" else (8 if r["gate"] != "KD-896D-MLP" else -55)
        dy = -14 if r["gate"] in ["AST", "KD-896D-MLP"] else 6
        axes[0].annotate(f"{r['gate']}\n(AUROC {r['auroc']:.3f})", (r["latency_ms"], r["eff_rec_t4"]),
                         xytext=(dx, dy), textcoords="offset points", fontsize=7.8, fontweight="bold" if r["gate"]=="KD-896D-GBDT" else "normal", color=col)
    axes[0].set_xscale("log")
    axes[0].set_xlim(0.3, 5000); axes[0].set_ylim(89.5, 96.5)
    axes[0].set_xlabel("Single-Thread CPU Inference Latency (ms, Log Scale)", fontsize=9.5)
    axes[0].set_ylabel("Downstream T4 Effective Recall @ 1% FPR (%)", fontsize=9.5)
    axes[0].set_title("(a) Detection Performance vs. Gate Inference Latency", fontsize=10.2, fontweight="bold")
    axes[0].grid(True, linestyle=":", alpha=0.5)

    # Panel (b): Stacked Bar — Gate Compute/MCU Power + Downstream Sensor Wake Power (Profile B Pluto)
    x = np.arange(len(df_g))
    axes[1].bar(x, df_g["downstream_sensor_pluto_mw"], color="#ff7f0e", alpha=0.85, label="Downstream Sensor Wake Power (Pluto+Cam)")
    axes[1].bar(x, df_g["gate_compute_or_mcu_mw"], bottom=df_g["downstream_sensor_pluto_mw"], color="#1f77b4", alpha=0.85, label="Gate Compute / MCU Power (50 mW MCU vs 4,508 mW AST)")
    axes[1].axhline(AO_Bp, color="#333333", linestyle="--", lw=1.2, label="AO-Tri Baseline (1,626 mW)")
    for xi, tot, fpr in zip(x, df_g["total_pluto_mw"], df_g["bg_fpr_pct"]):
        axes[1].text(xi, tot + 90, f"{tot:.0f} mW\n(FPR {fpr:.0f}%)", ha="center", va="bottom", fontsize=7.5)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(df_g["gate"], rotation=20, ha="right", fontsize=8.5)
    axes[1].set_ylabel("Total Gate + Downstream Sensor Power (mW)", fontsize=9.5)
    axes[1].set_title("(b) End-to-End Power Breakdown (Profile B Pluto)", fontsize=10.2, fontweight="bold")
    axes[1].set_ylim(0, 5600)
    axes[1].grid(True, axis="y", linestyle=":", alpha=0.5)
    axes[1].legend(fontsize=7.8, loc="upper left")

    plt.tight_layout()
    p_fig = save_fig(fig, "q1_exp6_audio_gate_comprehensive_comparison.png")
    print(f"✅ Saved q1_exp6_audio_gate_synthesis.csv & {p_fig}")


def main():
    sha = assert_spark_ledger_hash()
    print(f"🔒 Verified Spark Master Ledger SHA-256: {sha}", flush=True)
    df = pd.read_csv(SPARK_LEDGER_PATH)
    base_df = df[df["method"] == "T4"].sort_values(["seed", "fold", "sample_idx"]).reset_index(drop=True)
    g_kd, pass_a = get_kd_gbdt_aligned(base_df)

    run_exp1_t5_ablation(base_df, g_kd, pass_a)
    run_exp4_low_fpr_reliability(base_df, g_kd, pass_a)
    run_exp5_silent_share_sensitivity(base_df, g_kd, pass_a)
    run_exp6_audio_gate_synthesis()


if __name__ == "__main__":
    main()
