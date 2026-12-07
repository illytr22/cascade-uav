"""
Final Cross-Dataset Analysis & Core Publication Figure:
  1. 3-Panel Energy-Saving vs UAV-Recall Curve (threshold sweep across 16-Channel,
     Western Sydney, and ITU-ARIS): Zero-Shot/BG-Recal vs UDA AST Re-Distill vs
     Same-Pool Supervised vs AST Teacher, with uncalibrated TRIDENT th_35 marked.
  2. Direct Same-Pool Comparison: UDA AST Re-Distill vs Supervised Few-Shot (k=5, 10, 20, Full)
     on the exact same unlabeled/labeled target pools.
  3. 16-Channel Within-Scene AUROC Audit (urban_outdoor vs urban BG; quiet_outdoor vs quiet BG)
     to separate scene-composition confounding from genuine cross-array domain shift.
"""

import os
import sys
import json
import warnings
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

warnings.filterwarnings("ignore")

from cascade.p1_improve_deployable_gate import get_ordered_all_samples, extract_or_load_features
from cascade.ext_16ch_e2_e3_e5 import (
    RESULTS_DIR, CACHE_16CH_PATH, SPLITS_16CH_PATH, LEDGER_16CH_PATH
)
from cascade.ext_ws_e7 import CACHE_WS_PATH, LEDGER_WS_PATH
from cascade.ext_itu_e8_e9_e10 import CACHE_ITU_PATH, CACHE_TRID_AST1S_PATH, LEDGER_ITU_PATH


def saving_recall_curve(y_true, scores, n_pts=200):
    """
    Sweep threshold continuously to produce (sensor_saving_pct, uav_tpr_pct) curve
    under Equation (1) (TRIDENT Original Profile A: 350 / 2508 / 6000 mW, prior=0.05, p_silent=0.20).
    """
    ths = np.unique(np.concatenate([[-0.01], np.quantile(scores, np.linspace(0.0, 1.0, n_pts)), [1.01]]))
    pos = scores[y_true == 1]
    neg = scores[y_true == 0]
    savs, tprs = [], []
    for th in ths:
        tpr = float((pos >= th).mean())
        fpr = float((neg >= th).mean())
        r_rf = 0.95 * fpr + 0.05 * tpr
        r_cam = 0.95 * fpr + 0.05 * tpr * 0.292
        p_sens = 350.0 + r_rf * 2508.0 + r_cam * 6000.0
        sav = (1.0 - p_sens / 8858.0) * 100.0
        savs.append(sav)
        tprs.append(tpr * 100.0)
    return np.array(savs), np.array(tprs)


def point_saving_recall(y_true, scores, th):
    tpr = float((scores[y_true == 1] >= th).mean())
    fpr = float((scores[y_true == 0] >= th).mean())
    r_rf = 0.95 * fpr + 0.05 * tpr
    r_cam = 0.95 * fpr + 0.05 * tpr * 0.292
    p_sens = 350.0 + r_rf * 2508.0 + r_cam * 6000.0
    return (1.0 - p_sens / 8858.0) * 100.0, tpr * 100.0


def main():
    device = torch.device("cpu")
    splits16 = json.load(open(SPLITS_16CH_PATH))
    l16 = pd.read_csv(LEDGER_16CH_PATH)
    lws = pd.read_csv(LEDGER_WS_PATH)
    litu = pd.read_csv(LEDGER_ITU_PATH)

    # =========================================================================
    # 1. WITHIN-SCENE AUROC AUDIT ON 16-CHANNEL (Point 3)
    # =========================================================================
    print("=" * 120)
    print("🔍 WITHIN-SCENE AUROC AUDIT (16-Channel Zero-Shot: Separating Scene Confounding from Domain Shift)")
    print("=" * 120)
    l16_real = l16[l16["data_origin"] == "self_collected"].copy()
    urban_bg = {"urban_crossroad", "campus_gate_traffic", "campus_roundabout"}
    quiet_bg = {"real_background", "quiet_indoor", "wind_in_trees"}

    ws_rows = []
    subsets = [
        ("ALL_200UAV_vs_28BG (E2 full)",       l16_real),
        ("A3_Holdout_68UAV_vs_16TestBG (E4)",  l16_real[(l16_real["recording_id"].isin(set(splits16["uav_holdout_az_A3_test"]))) | (l16_real["recording_id"].isin(set(splits16["real_bg_test_recordings"])))]),
        ("Within-Scene: urban_outdoor vs Urban BG", l16_real[(l16_real["scene_type"] == "urban_outdoor") | (l16_real["scene_type"].isin(urban_bg))]),
        ("Within-Scene: quiet_outdoor vs Quiet BG", l16_real[(l16_real["scene_type"] == "quiet_outdoor") | (l16_real["scene_type"].isin(quiet_bg))]),
        ("Cross-Scene: quiet_outdoor vs Urban BG",  l16_real[(l16_real["scene_type"] == "quiet_outdoor") | (l16_real["scene_type"].isin(urban_bg))]),
        ("Cross-Scene: urban_outdoor vs Quiet BG",  l16_real[(l16_real["scene_type"] == "urban_outdoor") | (l16_real["scene_type"].isin(quiet_bg))]),
    ]
    for name, sub in subsets:
        auc_kd = float(roc_auc_score(sub["has_uav"], sub["score_kd_896d_gbdt"]))
        auc_lr = float(roc_auc_score(sub["has_uav"], sub["score_896d_logreg"]))
        auc_ast = float(roc_auc_score(sub["has_uav"], sub["score_ast"]))
        ws_rows.append({
            "subset": name, "n_uav_win": int((sub["has_uav"] == 1).sum()), "n_bg_win": int((sub["has_uav"] == 0).sum()),
            "kd_gbdt_auroc": round(auc_kd, 4), "logreg_auroc": round(auc_lr, 4), "ast_auroc": round(auc_ast, 4),
        })
        print(f"  {name:<42} | UAV={int((sub['has_uav']==1).sum()):4d} BG={int((sub['has_uav']==0).sum()):3d} | "
              f"KD-GBDT={auc_kd:.4f} | LogReg={auc_lr:.4f} | AST={auc_ast:.4f}")
    pd.DataFrame(ws_rows).to_csv(os.path.join(RESULTS_DIR, "ext_16ch_within_scene_auroc.csv"), index=False)

    # =========================================================================
    # 2. SAME-POOL UDA vs SUPERVISED FEW-SHOT COMPARISON (Point 2)
    # =========================================================================
    print("\n" + "=" * 120)
    print("⚖️  SAME-POOL COMPARISON: Unsupervised AST Re-Distill (UDA) vs Supervised Fine-Tuning (Same Target Pool)")
    print("=" * 120)
    trident_dir = os.environ.get("TRIDENT_DATASET_DIR", os.path.join(parent_dir, "Dataset"))
    all_trid = get_ordered_all_samples(trident_dir)
    Xast_tr10, X896_tr10, X896_tr1s, _, _ = extract_or_load_features(all_trid, device)
    y_tr10 = np.array([int(s["label"]) for s in all_trid], dtype=int)

    clf_ast10 = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=42))
    clf_ast10.fit(Xast_tr10, y_tr10)
    soft_tr10 = 0.35 * y_tr10 + 0.65 * clf_ast10.predict_proba(Xast_tr10)[:, 1]

    # 16-Channel A3 Holdout
    d16 = np.load(CACHE_16CH_PATH, allow_pickle=True)
    X896_16, Xast_16 = d16["X_896_ch-00"], d16["X_ast_ch00"]
    m_16_tr_uav = np.isin(d16["recording_id"], splits16["uav_holdout_az_A3_train"])
    m_16_te_uav = np.isin(d16["recording_id"], splits16["uav_holdout_az_A3_test"])
    m_16_cal_bg = np.isin(d16["recording_id"], splits16["real_bg_cal_recordings"])
    m_16_te_bg = np.isin(d16["recording_id"], splits16["real_bg_test_recordings"])

    idx_16_te = np.where(m_16_te_uav | m_16_te_bg)[0]
    y_16_te = d16["has_uav"][idx_16_te].astype(int)
    sc_16_zs = l16.iloc[idx_16_te]["score_kd_896d_gbdt"].values
    sc_16_ast = l16.iloc[idx_16_te]["score_ast"].values

    comp_rows = []
    # Compare on k=5, 10, 20, Full (132 recs) using EXACT same target recordings for UDA vs Supervised!
    rng = np.random.RandomState(42)
    uav_pool_ids = splits16["uav_holdout_az_A3_train"]
    idx_16_bg_cal = np.where(m_16_cal_bg)[0]

    sc_16_uda_full, sc_16_sup_k10 = None, None
    for k in [5, 10, 20, len(uav_pool_ids)]:
        sel_ids = uav_pool_ids if k == len(uav_pool_ids) else rng.choice(uav_pool_ids, size=k, replace=False)
        idx_u = np.where(np.isin(d16["recording_id"], sel_ids))[0]
        idx_pool = np.concatenate([idx_u, idx_16_bg_cal])
        y_pool = np.concatenate([np.ones(len(idx_u), dtype=int), np.zeros(len(idx_16_bg_cal), dtype=int)])

        # A. UDA (uses ZERO target labels; only AST pseudo-labels on idx_pool)
        ps_pool = clf_ast10.predict_proba(Xast_16[idx_pool])[:, 1]
        reg_uda = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=100, l2_regularization=1.0, random_state=42)
        reg_uda.fit(np.vstack([X896_tr10, X896_16[idx_pool]]), np.concatenate([soft_tr10, ps_pool]))
        sc_uda = np.clip(reg_uda.predict(X896_16[idx_16_te]), 0, 1)

        # B. Supervised (uses TRUE labels on exact same idx_pool + adapted AST teacher)
        clf_ast_sup = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=42))
        clf_ast_sup.fit(np.vstack([Xast_tr10, Xast_16[idx_pool]]), np.concatenate([y_tr10, y_pool]))
        y_comb = np.concatenate([y_tr10, y_pool])
        soft_sup = 0.35 * y_comb + 0.65 * clf_ast_sup.predict_proba(np.vstack([Xast_tr10, Xast_16[idx_pool]]))[:, 1]
        reg_sup = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=100, l2_regularization=1.0, random_state=42)
        reg_sup.fit(np.vstack([X896_tr10, X896_16[idx_pool]]), soft_sup)
        sc_sup = np.clip(reg_sup.predict(X896_16[idx_16_te]), 0, 1)

        if k == len(uav_pool_ids):
            sc_16_uda_full = sc_uda
        if k == 10:
            sc_16_sup_k10 = sc_sup

        auc_uda = float(roc_auc_score(y_16_te, sc_uda))
        auc_sup = float(roc_auc_score(y_16_te, sc_sup))
        comp_rows.append({
            "dataset": "16-Channel (A3 Holdout)", "k_uav_recs": k, "n_target_uav_win": len(idx_u),
            "uda_auroc": round(auc_uda, 4), "supervised_auroc": round(auc_sup, 4),
            "gap_sup_minus_uda": round(auc_sup - auc_uda, 4),
        })
        print(f"  16-Channel | k={k:3d} UAV recs ({len(idx_u):4d} win) | UDA={auc_uda:.4f} vs Supervised={auc_sup:.4f} (Gap Sup-UDA={auc_sup-auc_uda:+.4f})")

    # Western Sydney Held-Out Test (train flights vs test flights)
    dws = np.load(CACHE_WS_PATH, allow_pickle=True)
    X896_ws, Xast_ws = dws["X_896_dev1_ch0"], dws["X_ast_dev1_ch0"]
    idx_ws_tr = np.where(dws["split_role"] == "train")[0]
    idx_ws_te = np.where(dws["split_role"] == "test")[0]
    y_ws_tr = dws["has_uav"][idx_ws_tr].astype(int)
    y_ws_te = dws["has_uav"][idx_ws_te].astype(int)

    sc_ws_zs = lws.iloc[idx_ws_te]["score_kd_896d_gbdt"].values
    sc_ws_uda = lws.iloc[idx_ws_te]["score_kd_gbdt_0label_redistill"].values
    sc_ws_ast = lws.iloc[idx_ws_te]["score_ast"].values

    clf_ast_ws_sup = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=42))
    clf_ast_ws_sup.fit(np.vstack([Xast_tr10, Xast_ws[idx_ws_tr]]), np.concatenate([y_tr10, y_ws_tr]))
    y_ws_comb = np.concatenate([y_tr10, y_ws_tr])
    soft_ws_sup = 0.35 * y_ws_comb + 0.65 * clf_ast_ws_sup.predict_proba(np.vstack([Xast_tr10, Xast_ws[idx_ws_tr]]))[:, 1]
    reg_ws_sup = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=100, l2_regularization=1.0, random_state=42)
    reg_ws_sup.fit(np.vstack([X896_tr10, X896_ws[idx_ws_tr]]), soft_ws_sup)
    sc_ws_sup = np.clip(reg_ws_sup.predict(X896_ws[idx_ws_te]), 0, 1)
    auc_ws_uda = float(roc_auc_score(y_ws_te, sc_ws_uda))
    auc_ws_sup = float(roc_auc_score(y_ws_te, sc_ws_sup))
    comp_rows.append({
        "dataset": "Western Sydney (Test 1+2)", "k_uav_recs": 2, "n_target_uav_win": int((y_ws_tr == 1).sum()),
        "uda_auroc": round(auc_ws_uda, 4), "supervised_auroc": round(auc_ws_sup, 4),
        "gap_sup_minus_uda": round(auc_ws_sup - auc_ws_uda, 4),
    })
    print(f"  Western Sydney | 2 train flights ({int((y_ws_tr==1).sum()):3d} win) | UDA={auc_ws_uda:.4f} vs Supervised={auc_ws_sup:.4f} (Gap Sup-UDA={auc_ws_sup-auc_ws_uda:+.4f})")

    # ITU-ARIS IntervalDisjoint_Test (already has in-domain supervised in ledger!)
    dfitu_te = litu[litu["split"] == "test"]
    y_itu_te = dfitu_te["has_uav"].values.astype(int)
    sc_itu_zs = dfitu_te["score_kd_896d_gbdt"].values
    sc_itu_uda = dfitu_te["score_kd_gbdt_0label_redistill"].values
    sc_itu_sup = dfitu_te["score_kd_gbdt_indomain"].values
    sc_itu_ast = dfitu_te["score_ast"].values
    auc_itu_uda = float(roc_auc_score(y_itu_te, sc_itu_uda))
    auc_itu_sup = float(roc_auc_score(y_itu_te, sc_itu_sup))
    comp_rows.append({
        "dataset": "ITU-ARIS (Test, 1-s)", "k_uav_recs": 28, "n_target_uav_win": 3817,
        "uda_auroc": round(auc_itu_uda, 4), "supervised_auroc": round(auc_itu_sup, 4),
        "gap_sup_minus_uda": round(auc_itu_sup - auc_itu_uda, 4),
    })
    print(f"  ITU-ARIS (1-s) | train+val pool (3817 win) | UDA={auc_itu_uda:.4f} vs Supervised={auc_itu_sup:.4f} (Gap Sup-UDA={auc_itu_sup-auc_itu_uda:+.4f})")
    pd.DataFrame(comp_rows).to_csv(os.path.join(RESULTS_DIR, "ext_uda_vs_supervised_same_pool.csv"), index=False)

    # =========================================================================
    # 3. CORE 3-PANEL FIGURE: Sensor Energy Saving (%) vs UAV Recall (%)
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.8), dpi=300)

    panels = [
        (axes[0], "(a) 16-Channel UAV (A3 Holdout, 10 s)",
         y_16_te, sc_16_zs, sc_16_uda_full, sc_16_sup_k10, sc_16_ast, 0.2300, "Supervised Few-Shot (k=10)"),
        (axes[1], "(b) Western Sydney (Test 1+2, 10 s*)",
         y_ws_te, sc_ws_zs, sc_ws_uda, sc_ws_sup, sc_ws_ast, 0.2300, "Supervised (2 Train Flights)"),
        (axes[2], "(c) ITU-ARIS (Interval-Disjoint Test, 1 s*)",
         y_itu_te, sc_itu_zs, sc_itu_uda, sc_itu_sup, sc_itu_ast, 0.1450, "Supervised (Train+Val)"),
    ]

    for ax, title, y, s_zs, s_uda, s_sup, s_ast, th_trid, sup_lbl in panels:
        for sc, col, ls, lw, lbl in [
            (s_zs,  "#7f7f7f", "--", 1.8, "KD-GBDT Zero-Shot / BG-Recal"),
            (s_uda, "#0052cc", "-",  2.4, "KD-GBDT UDA (AST Re-Distill)"),
            (s_sup, "#2ca02c", "-.", 2.0, f"KD-GBDT {sup_lbl}"),
            (s_ast, "#ff7f0e", ":",  2.0, "AST Teacher (Zero-Shot)"),
        ]:
            sav, tpr = saving_recall_curve(y, sc)
            ax.plot(sav, tpr, color=col, linestyle=ls, lw=lw, label=lbl)

        # Mark uncalibrated TRIDENT th_35 operating point on Zero-Shot curve
        sav_pt, tpr_pt = point_saving_recall(y, s_zs, th_trid)
        ax.scatter([sav_pt], [tpr_pt], marker="X", s=110, color="#d62728", zorder=6,
                   label=f"Uncalibrated TRIDENT θa ({sav_pt:.0f}% sav)")

        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Sensor-Subsystem Energy Saving (%)", fontsize=10.0, fontweight="bold")
        if ax is axes[0]:
            ax.set_ylabel("UAV Gate Recall / TPR (%)", fontsize=10.0, fontweight="bold")
        ax.set_xlim(-2, 100)
        ax.set_ylim(-2, 104)
        ax.grid(True, linestyle="--", alpha=0.38)
        ax.legend(loc="lower left", fontsize=7.6, framealpha=0.92)

    plt.tight_layout()
    out_fig = os.path.join(RESULTS_DIR, "ext_cross_dataset_saving_recall_curves.png")
    plt.savefig(out_fig, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"\n🖼️  Saved 300-DPI Core External Pareto Figure -> {out_fig}")


if __name__ == "__main__":
    main()
