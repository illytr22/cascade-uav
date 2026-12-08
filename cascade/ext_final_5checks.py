"""
Final 5-Point Verification:
  1. Verify HackRF 2.5 W (65.6% T4 saving) & T1 (98.3% saving, 93.92% EffRec) exact arithmetic.
  2. Distance x Height 2D AUROC Heatmap (6 distances x 4 heights) with per-cell (n_recs) counts:
       - Panel (a): Zero-Shot AST (all 200 UAVs vs 16 held-out Test BG)
       - Panel (b): k=20 No-70m Adapted KD-896D-GBDT (A3 holdout 68 UAVs vs 16 Test BG)
  3. Fairness check: Apply inverse-frequency class-balanced weights to UDA Re-Distill too
     (based on soft AST pseudo-labels >= 0.5) and re-verify 10-draw paired bootstrap 95% CIs
     against balanced Supervised few-shot!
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
from cascade.ext_16ch_e2_e3_e5 import RESULTS_DIR, CACHE_16CH_PATH, SPLITS_16CH_PATH
from cascade.ext_audit_and_fixes import paired_group_bootstrap_diff_auc
from cascade.ext_journal_polish import balanced_weights


def main():
    device = torch.device("cpu")
    splits16 = json.load(open(SPLITS_16CH_PATH))
    d16 = np.load(CACHE_16CH_PATH, allow_pickle=True)
    X896_16, Xast_16 = d16["X_896_ch-00"], d16["X_ast_ch00"]
    rec_ids = d16["recording_id"]
    has_uav = d16["has_uav"].astype(int)
    dists = d16["horizontal_distance_m"].astype(float)
    heights = d16["height_m"].astype(float)
    origins = d16["data_origin"]

    trident_dir = os.environ.get("TRIDENT_DATASET_DIR", os.path.join(parent_dir, "Dataset"))
    all_trid = get_ordered_all_samples(trident_dir)
    Xast_trid, X896_trid, _, _, _ = extract_or_load_features(all_trid, device)
    y_trid = np.array([int(s["label"]) for s in all_trid], dtype=int)

    clf_ast_zs = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=42))
    clf_ast_zs.fit(Xast_trid, y_trid)
    soft_trid = 0.35 * y_trid + 0.65 * clf_ast_zs.predict_proba(Xast_trid)[:, 1]
    sc_ast_zs_16 = clf_ast_zs.predict_proba(Xast_16)[:, 1]

    m_a3_te_uav = np.isin(rec_ids, splits16["uav_holdout_az_A3_test"])
    m_16_cal_bg = np.isin(rec_ids, splits16["real_bg_cal_recordings"])
    m_16_te_bg = np.isin(rec_ids, splits16["real_bg_test_recordings"])
    idx_16_te = np.where(m_a3_te_uav | m_16_te_bg)[0]
    idx_16_bg_cal = np.where(m_16_cal_bg)[0]
    idx_bg_te = np.where(m_16_te_bg)[0]
    y_te = has_uav[idx_16_te]
    rec_te = rec_ids[idx_16_te]

    # =========================================================================
    # 1. POINT 5: BALANCED-WEIGHT UDA vs BALANCED SUPERVISED (10 draws, k=5..132)
    # =========================================================================
    print("=" * 125)
    print("⚖️  POINT 5: Balanced-Weight UDA vs Balanced Supervised (10 draws, 16-Channel A3 Holdout)")
    print("=" * 125)
    uav_pool = splits16["uav_holdout_az_A3_train"]
    bal_rows = []
    for k in [5, 10, 20, 50, len(uav_pool)]:
        n_draws = 1 if k == len(uav_pool) else 10
        aucs_u_bal, aucs_sup = [], []
        sc_u_list, sc_s_list = [], []
        for sd in range(n_draws):
            rng = np.random.RandomState(100 + sd)
            sel_ids = uav_pool if k == len(uav_pool) else rng.choice(uav_pool, size=k, replace=False)
            idx_u = np.where(np.isin(rec_ids, sel_ids))[0]
            idx_pool = np.concatenate([idx_u, idx_16_bg_cal])
            y_pool = np.concatenate([np.ones(len(idx_u), dtype=int), np.zeros(len(idx_16_bg_cal), dtype=int)])

            X8_c = np.vstack([X896_trid, X896_16[idx_pool]])
            Xa_c = np.vstack([Xast_trid, Xast_16[idx_pool]])
            y_c = np.concatenate([y_trid, y_pool])
            sw_sup = balanced_weights(y_c)

            # Balanced UDA: class-balance using AST pseudo-labels (>= 0.5) on unlabeled target pool!
            ps_pool = clf_ast_zs.predict_proba(Xast_16[idx_pool])[:, 1]
            y_pseudo_bin = np.concatenate([y_trid, (ps_pool >= 0.5).astype(int)])
            sw_uda = balanced_weights(y_pseudo_bin)

            reg_u = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=100, l2_regularization=1.0, random_state=42 + sd)
            reg_u.fit(X8_c, np.concatenate([soft_trid, ps_pool]), sample_weight=sw_uda)
            su = np.clip(reg_u.predict(X896_16[idx_16_te]), 0, 1)

            c_ast_s = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=42 + sd))
            c_ast_s.fit(Xa_c, y_c)
            soft_s = 0.35 * y_c + 0.65 * c_ast_s.predict_proba(Xa_c)[:, 1]
            reg_s = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=100, l2_regularization=1.0, random_state=42 + sd)
            reg_s.fit(X8_c, soft_s, sample_weight=sw_sup)
            ss = np.clip(reg_s.predict(X896_16[idx_16_te]), 0, 1)

            aucs_u_bal.append(float(roc_auc_score(y_te, su)))
            aucs_sup.append(float(roc_auc_score(y_te, ss)))
            sc_u_list.append(su); sc_s_list.append(ss)

        df_b = pd.DataFrame({
            "recording_id": rec_te, "has_uav": y_te,
            "sc_uda": np.mean(sc_u_list, axis=0), "sc_sup": np.mean(sc_s_list, axis=0),
        })
        d_pt, d_lo, d_hi = paired_group_bootstrap_diff_auc(df_b, "recording_id", "sc_sup", "sc_uda")
        bal_rows.append({
            "k_uav_recs": k, "n_draws": n_draws,
            "uda_bal_mean": round(float(np.mean(aucs_u_bal)), 4), "uda_bal_std": round(float(np.std(aucs_u_bal)), 4),
            "sup_bal_mean": round(float(np.mean(aucs_sup)), 4), "sup_bal_std": round(float(np.std(aucs_sup)), 4),
            "delta_sup_minus_uda": d_pt, "ci_lo": d_lo, "ci_hi": d_hi, "sig": bool(d_lo > 0.0),
        })
        print(f"  k={k:3d} | UDA(bal)={np.mean(aucs_u_bal):.4f}±{np.std(aucs_u_bal):.4f} | "
              f"Sup(bal)={np.mean(aucs_sup):.4f}±{np.std(aucs_sup):.4f} | Δ={d_pt:+.4f} [{d_lo:+.4f}, {d_hi:+.4f}] {'✅ SIG' if d_lo>0 else 'ns'}")
    pd.DataFrame(bal_rows).to_csv(os.path.join(RESULTS_DIR, "ext_16ch_fewshot_10draws_ci.csv"), index=False)

    # =========================================================================
    # 2. POINT 4: DISTANCE x HEIGHT 2D AUROC HEATMAP (6 dists x 4 heights)
    # =========================================================================
    # Build 10-draw k=20 no-70m adapted KD-896D-GBDT mean score for Panel (b)
    uav_pool_no70 = sorted(list(set(splits16["uav_holdout_az_A3_train"]) & set(splits16["uav_holdout_dist_70m_train"])))
    sc_kd_no70_list = []
    for sd in range(10):
        rng = np.random.RandomState(200 + sd)
        sel = rng.choice(uav_pool_no70, size=20, replace=False)
        idx_u = np.where(np.isin(rec_ids, sel))[0]
        idx_pool = np.concatenate([idx_u, idx_16_bg_cal])
        y_pool = np.concatenate([np.ones(len(idx_u), dtype=int), np.zeros(len(idx_16_bg_cal), dtype=int)])
        X8_c = np.vstack([X896_trid, X896_16[idx_pool]])
        Xa_c = np.vstack([Xast_trid, Xast_16[idx_pool]])
        y_c = np.concatenate([y_trid, y_pool])
        sw_c = balanced_weights(y_c)
        c_a = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=42 + sd))
        c_a.fit(Xa_c, y_c)
        soft_c = 0.35 * y_c + 0.65 * c_a.predict_proba(Xa_c)[:, 1]
        r_k = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=100, l2_regularization=1.0, random_state=42 + sd)
        r_k.fit(X8_c, soft_c, sample_weight=sw_c)
        sc_kd_no70_list.append(np.clip(r_k.predict(X896_16), 0, 1))
    sc_kd_no70_mean = np.mean(sc_kd_no70_list, axis=0)

    dist_vals = [5.0, 10.0, 20.0, 30.0, 50.0, 70.0]
    height_vals = [5.0, 10.0, 20.0, 30.0]

    grid_rows = []
    mat_ast = np.zeros((len(dist_vals), len(height_vals)))
    cnt_ast = np.zeros((len(dist_vals), len(height_vals)), dtype=int)
    mat_kd = np.zeros((len(dist_vals), len(height_vals)))
    cnt_kd = np.zeros((len(dist_vals), len(height_vals)), dtype=int)

    for i, dm in enumerate(dist_vals):
        for j, hm in enumerate(height_vals):
            # Panel (a): All 200 UAVs vs 16 held-out Test BG
            idx_cell_all = np.where((origins == "self_collected") & (has_uav == 1) & (dists == dm) & (heights == hm))[0]
            y_ca = np.concatenate([np.ones(len(idx_cell_all)), np.zeros(len(idx_bg_te))])
            auc_a = float(roc_auc_score(y_ca, np.concatenate([sc_ast_zs_16[idx_cell_all], sc_ast_zs_16[idx_bg_te]])))
            n_ra = len(np.unique(rec_ids[idx_cell_all]))
            mat_ast[i, j] = auc_a; cnt_ast[i, j] = n_ra

            # Panel (b): A3 Holdout UAVs vs 16 held-out Test BG
            idx_cell_a3 = np.where(m_a3_te_uav & (dists == dm) & (heights == hm))[0]
            y_cb = np.concatenate([np.ones(len(idx_cell_a3)), np.zeros(len(idx_bg_te))])
            auc_b = float(roc_auc_score(y_cb, np.concatenate([sc_kd_no70_mean[idx_cell_a3], sc_kd_no70_mean[idx_bg_te]])))
            n_rb = len(np.unique(rec_ids[idx_cell_a3]))
            mat_kd[i, j] = auc_b; cnt_kd[i, j] = n_rb

            grid_rows.append({
                "distance_m": dm, "height_m": hm,
                "ast_zs_all_auroc": round(auc_a, 4), "ast_zs_n_recs": n_ra,
                "kd_k20_no70m_a3_auroc": round(auc_b, 4), "kd_a3_n_recs": n_rb,
            })

    pd.DataFrame(grid_rows).to_csv(os.path.join(RESULTS_DIR, "ext_16ch_e5_distance_height_grid.csv"), index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.2), dpi=300)
    for ax, mat, cnt, title in [
        (axes[0], mat_ast, cnt_ast, "(a) Zero-Shot AST Teacher (All 200 UAVs vs 16 Test BG)"),
        (axes[1], mat_kd, cnt_kd, "(b) k=20 Adapted KD-896D-GBDT (No 70 m in Train, A3 Holdout)"),
    ]:
        im = ax.imshow(mat, vmin=0.40, vmax=1.00, cmap="YlGnBu", aspect="auto")
        ax.set_xticks(range(len(height_vals)))
        ax.set_xticklabels([f"{int(h)} m" for h in height_vals], fontsize=10)
        ax.set_yticks(range(len(dist_vals)))
        ax.set_yticklabels([f"{int(d)} m" + ("*" if d == 70 else "") for d in dist_vals], fontsize=10)
        ax.set_xlabel("Hover Height (m)", fontsize=10.5, fontweight="bold")
        if ax is axes[0]:
            ax.set_ylabel("Horizontal Distance (m)", fontsize=10.5, fontweight="bold")
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        for i in range(len(dist_vals)):
            for j in range(len(height_vals)):
                val = mat[i, j]
                txt_col = "white" if val >= 0.78 else "black"
                ax.text(j, i, f"{val:.3f}\n(n={cnt[i,j]})", ha="center", va="center",
                        color=txt_col, fontsize=8.8, fontweight="bold")
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("AUROC", fontsize=9.5)

    fig.text(0.5, 0.01, "* 70 m row in Panel (b) is strictly unseen during training (0 recordings at 70 m in k=20 pool). n = number of physical recordings.",
             ha="center", fontsize=8.5, style="italic", color="#333333")
    plt.tight_layout(rect=[0, 0.04, 1, 1])
    out_fig = os.path.join(RESULTS_DIR, "ext_16ch_distance_height_heatmap.png")
    plt.savefig(out_fig, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"\n🖼️  Saved 300-DPI Distance x Height AUROC Heatmap -> {out_fig}")


if __name__ == "__main__":
    main()
