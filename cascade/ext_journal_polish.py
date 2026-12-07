"""
Journal-Polish Audit & Statistical Hardening (6 Reviewer Items):
  1. 10-draw balanced few-shot sweep (k=5, 10, 20, 50, Full 132) for UDA vs Supervised
     with recording-grouped paired bootstrap 95% CIs on Δ(Supervised - UDA).
  2. Strict E5 distance curve: Zero-Shot vs k=20 adapted WITHOUT any 70 m recordings
     (true unseen-distance extrapolation at 70 m, 10 draws) vs k=20 all-distance.
  3. 45 Controlled FSD50K Replay Hard Negatives with exact counts (k/N windows & r/R recs).
  4. Single canonical zero-shot model (full-TRIDENT single fit) for all main tables.
  5. Exact HackRF One 2.5 W official upper-bound numbers alongside estimated PlutoSDR 1.5 W.
  6. E10 UAV-prior sensitivity appendix (prior = 1%, 5%, 20%).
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

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

warnings.filterwarnings("ignore")

from cascade.p1_improve_deployable_gate import get_ordered_all_samples, extract_or_load_features
from cascade.ext_16ch_e2_e3_e5 import RESULTS_DIR, CACHE_16CH_PATH, SPLITS_16CH_PATH, LEDGER_16CH_PATH
from cascade.ext_audit_and_fixes import paired_group_bootstrap_diff_auc


def balanced_weights(y):
    """Inverse-frequency class weights so varying k never skews pos/neg balance."""
    w = np.ones(len(y), dtype=np.float64)
    n1 = max(1, int((y == 1).sum()))
    n0 = max(1, int((y == 0).sum()))
    w[y == 1] = 0.5 * len(y) / n1
    w[y == 0] = 0.5 * len(y) / n0
    return w


def main():
    device = torch.device("cpu")
    splits16 = json.load(open(SPLITS_16CH_PATH))
    d16 = np.load(CACHE_16CH_PATH, allow_pickle=True)
    X896_16, Xast_16 = d16["X_896_ch-00"], d16["X_ast_ch00"]
    rec_ids = d16["recording_id"]
    has_uav = d16["has_uav"].astype(int)
    dists = d16["horizontal_distance_m"].astype(float)
    origins = d16["data_origin"]
    scenes = d16["scene_type"]

    trident_dir = os.environ.get("TRIDENT_DATASET_DIR", os.path.join(parent_dir, "Dataset"))
    all_trid = get_ordered_all_samples(trident_dir)
    Xast_trid, X896_trid, _, _, _ = extract_or_load_features(all_trid, device)
    y_trid = np.array([int(s["label"]) for s in all_trid], dtype=int)

    # Canonical single full-TRIDENT fit (deployed model, Point 4)
    clf_ast_zs = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=42))
    clf_ast_zs.fit(Xast_trid, y_trid)
    soft_trid = 0.35 * y_trid + 0.65 * clf_ast_zs.predict_proba(Xast_trid)[:, 1]
    reg_kd_zs = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=100, l2_regularization=1.0, random_state=42)
    reg_kd_zs.fit(X896_trid, soft_trid)

    m_a3_te_uav = np.isin(rec_ids, splits16["uav_holdout_az_A3_test"])
    m_16_cal_bg = np.isin(rec_ids, splits16["real_bg_cal_recordings"])
    m_16_te_bg = np.isin(rec_ids, splits16["real_bg_test_recordings"])
    idx_16_te = np.where(m_a3_te_uav | m_16_te_bg)[0]
    idx_16_bg_cal = np.where(m_16_cal_bg)[0]
    y_te = has_uav[idx_16_te]
    rec_te = rec_ids[idx_16_te]

    sc_zs_full_all = np.clip(reg_kd_zs.predict(X896_16), 0, 1)
    sc_ast_zs_all = clf_ast_zs.predict_proba(Xast_16)[:, 1]
    m_real_all = (origins == "self_collected")
    print(f"📌 Canonical Single Full-TRIDENT Zero-Shot KD-GBDT AUROC: "
          f"Full 16Ch (200+28) = {roc_auc_score(has_uav[m_real_all], sc_zs_full_all[m_real_all]):.4f} | "
          f"A3 Holdout (68+16) = {roc_auc_score(y_te, sc_zs_full_all[idx_16_te]):.4f}")

    # =========================================================================
    # 1. 10-DRAW BALANCED FEW-SHOT SWEEP + PAIRED BOOTSTRAP CIs (Point 1)
    # =========================================================================
    print("\n" + "=" * 125)
    print("🎯 POINT 1: 10-Draw Class-Balanced Few-Shot Sweep (16-Channel A3 Holdout: UDA vs Supervised + Paired 95% CI)")
    print("=" * 125)
    uav_pool = splits16["uav_holdout_az_A3_train"]
    fs_rows = []
    for k in [5, 10, 20, 50, len(uav_pool)]:
        n_draws = 1 if k == len(uav_pool) else 10
        aucs_uda, aucs_sup = [], []
        sc_uda_draws, sc_sup_draws = [], []
        for sd in range(n_draws):
            rng = np.random.RandomState(100 + sd)
            sel_ids = uav_pool if k == len(uav_pool) else rng.choice(uav_pool, size=k, replace=False)
            idx_u = np.where(np.isin(rec_ids, sel_ids))[0]
            idx_pool = np.concatenate([idx_u, idx_16_bg_cal])
            y_pool = np.concatenate([np.ones(len(idx_u), dtype=int), np.zeros(len(idx_16_bg_cal), dtype=int)])

            X8_comb = np.vstack([X896_trid, X896_16[idx_pool]])
            Xa_comb = np.vstack([Xast_trid, Xast_16[idx_pool]])
            y_comb = np.concatenate([y_trid, y_pool])
            sw_comb = balanced_weights(y_comb)

            # UDA (no target labels; AST pseudo-labels on idx_pool)
            ps_pool = clf_ast_zs.predict_proba(Xast_16[idx_pool])[:, 1]
            reg_u = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=100, l2_regularization=1.0, random_state=42 + sd)
            reg_u.fit(X8_comb, np.concatenate([soft_trid, ps_pool]))
            su = np.clip(reg_u.predict(X896_16[idx_16_te]), 0, 1)

            # Supervised (true target labels, class-balanced weights!)
            c_ast_s = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=42 + sd))
            c_ast_s.fit(Xa_comb, y_comb)
            soft_s = 0.35 * y_comb + 0.65 * c_ast_s.predict_proba(Xa_comb)[:, 1]
            reg_s = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=100, l2_regularization=1.0, random_state=42 + sd)
            reg_s.fit(X8_comb, soft_s, sample_weight=sw_comb)
            ss = np.clip(reg_s.predict(X896_16[idx_16_te]), 0, 1)

            aucs_uda.append(float(roc_auc_score(y_te, su)))
            aucs_sup.append(float(roc_auc_score(y_te, ss)))
            sc_uda_draws.append(su); sc_sup_draws.append(ss)

        # Paired recording-grouped bootstrap CI on mean-draw scores
        df_b = pd.DataFrame({
            "recording_id": rec_te, "has_uav": y_te,
            "sc_uda": np.mean(sc_uda_draws, axis=0),
            "sc_sup": np.mean(sc_sup_draws, axis=0),
        })
        d_pt, d_lo, d_hi = paired_group_bootstrap_diff_auc(df_b, "recording_id", "sc_sup", "sc_uda")
        row = {
            "k_uav_recs": k, "n_draws": n_draws,
            "uda_mean": round(float(np.mean(aucs_uda)), 4), "uda_std": round(float(np.std(aucs_uda)), 4),
            "sup_mean": round(float(np.mean(aucs_sup)), 4), "sup_std": round(float(np.std(aucs_sup)), 4),
            "delta_sup_minus_uda": d_pt, "ci_lo": d_lo, "ci_hi": d_hi, "sig": bool(d_lo > 0.0),
        }
        fs_rows.append(row)
        print(f"  k={k:3d} ({n_draws:2d} draws) | UDA={row['uda_mean']:.4f}±{row['uda_std']:.4f} | "
              f"Sup(bal)={row['sup_mean']:.4f}±{row['sup_std']:.4f} | Δ(Sup-UDA)={d_pt:+.4f} [{d_lo:+.4f}, {d_hi:+.4f}] {'✅ SIG' if row['sig'] else 'ns'}")
    pd.DataFrame(fs_rows).to_csv(os.path.join(RESULTS_DIR, "ext_16ch_fewshot_10draws_ci.csv"), index=False)

    # =========================================================================
    # 2. E5 DISTANCE CURVE: ZERO-SHOT vs NO-70m ADAPTED (k=20, 10 draws) (Point 2)
    # =========================================================================
    print("\n" + "=" * 125)
    print("📏 POINT 2: E5 Distance Curve on A3 Holdout — Zero-Shot vs k=20 Adapted WITHOUT 70 m (True Unseen-Distance Extrapolation)")
    print("=" * 125)
    # Pool strictly excludes ALL 70 m recordings AND all A3 recordings!
    uav_pool_no70 = sorted(list(set(splits16["uav_holdout_az_A3_train"]) & set(splits16["uav_holdout_dist_70m_train"])))
    idx_uav_a3 = np.where(m_a3_te_uav)[0]
    idx_bg_te = np.where(m_16_te_bg)[0]

    sc_kd_no70_draws, sc_ast_no70_draws = [], []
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

        sc_kd_no70_draws.append(np.clip(r_k.predict(X896_16), 0, 1))
        sc_ast_no70_draws.append(c_a.predict_proba(Xast_16)[:, 1])

    e5_rows = []
    for dm in [5.0, 10.0, 20.0, 30.0, 50.0, 70.0]:
        idx_d = idx_uav_a3[dists[idx_uav_a3] == dm]
        y_d = np.concatenate([np.ones(len(idx_d)), np.zeros(len(idx_bg_te))])
        auc_kd_zs = float(roc_auc_score(y_d, np.concatenate([sc_zs_full_all[idx_d], sc_zs_full_all[idx_bg_te]])))
        auc_ast_zs = float(roc_auc_score(y_d, np.concatenate([sc_ast_zs_all[idx_d], sc_ast_zs_all[idx_bg_te]])))
        kd_ad = [float(roc_auc_score(y_d, np.concatenate([s[idx_d], s[idx_bg_te]]))) for s in sc_kd_no70_draws]
        ast_ad = [float(roc_auc_score(y_d, np.concatenate([s[idx_d], s[idx_bg_te]]))) for s in sc_ast_no70_draws]
        note = "UNSEEN DISTANCE (0 recs in train)" if dm == 70.0 else "seen distance (unseen A3 az)"
        e5_rows.append({
            "distance_m": dm, "n_recs": int(len(np.unique(rec_ids[idx_d]))), "n_win": len(idx_d), "eval_note": note,
            "kd_zs_auroc": round(auc_kd_zs, 4),
            "kd_k20_no70m_mean": round(float(np.mean(kd_ad)), 4), "kd_k20_no70m_std": round(float(np.std(kd_ad)), 4),
            "ast_zs_auroc": round(auc_ast_zs, 4),
            "ast_k20_no70m_mean": round(float(np.mean(ast_ad)), 4), "ast_k20_no70m_std": round(float(np.std(ast_ad)), 4),
        })
        print(f"  d={dm:4.0f}m ({note:<33}) | KD-GBDT: ZS={auc_kd_zs:.4f} -> k20(no70m)={np.mean(kd_ad):.4f}±{np.std(kd_ad):.4f} | "
              f"AST: ZS={auc_ast_zs:.4f} -> k20(no70m)={np.mean(ast_ad):.4f}±{np.std(ast_ad):.4f}")
    pd.DataFrame(e5_rows).to_csv(os.path.join(RESULTS_DIR, "ext_16ch_e5_distance_no70m_leakfree.csv"), index=False)

    # =========================================================================
    # 3. HARD NEGATIVES WITH EXACT COUNTS (k/N windows & r/R recs) (Point 3)
    # =========================================================================
    print("\n" + "=" * 125)
    print("🚨 POINT 3: 45 Controlled FSD50K Replay Hard Negatives — Exact Counts (k/N windows & r/R recordings)")
    print("=" * 125)
    idx_rep = np.where(origins == "controlled_replay")[0]
    # Use mean of 10-draw k=20 adapted models (and calibrate 1% & 10% on cal_bg)
    sc_kd_ad_mean = np.mean(sc_kd_no70_draws, axis=0)
    sc_ast_ad_mean = np.mean(sc_ast_no70_draws, axis=0)
    th_kd_10, th_kd_01 = float(np.quantile(sc_kd_ad_mean[idx_16_bg_cal], 0.90)), float(np.quantile(sc_kd_ad_mean[idx_16_bg_cal], 0.99))
    th_ast_10, th_ast_01 = float(np.quantile(sc_ast_ad_mean[idx_16_bg_cal], 0.90)), float(np.quantile(sc_ast_ad_mean[idx_16_bg_cal], 0.99))

    df_rep = pd.DataFrame({
        "recording_id": rec_ids[idx_rep], "category": scenes[idx_rep],
        "kd_10": (sc_kd_ad_mean[idx_rep] >= th_kd_10).astype(int),
        "kd_01": (sc_kd_ad_mean[idx_rep] >= th_kd_01).astype(int),
        "ast_10": (sc_ast_ad_mean[idx_rep] >= th_ast_10).astype(int),
        "ast_01": (sc_ast_ad_mean[idx_rep] >= th_ast_01).astype(int),
    })
    hn_rows = []
    for cat, g in df_rep.groupby("category"):
        nw = len(g); nr = g["recording_id"].nunique()
        by_r = g.groupby("recording_id")[["kd_01", "ast_01"]].max()
        row = {
            "category": cat, "n_recs": nr, "n_win": nw,
            "ast_win_at_1pct": f"{int(g['ast_01'].sum())}/{nw} ({g['ast_01'].mean()*100:.1f}%)",
            "kd_win_at_1pct":  f"{int(g['kd_01'].sum())}/{nw} ({g['kd_01'].mean()*100:.1f}%)",
            "ast_rec_at_1pct": f"{int(by_r['ast_01'].sum())}/{nr}",
            "kd_rec_at_1pct":  f"{int(by_r['kd_01'].sum())}/{nr}",
        }
        hn_rows.append(row)
        print(f"  {cat:<30} | recs={nr} win={nw:2d} | AST@1%: win={row['ast_win_at_1pct']:<14} rec={row['ast_rec_at_1pct']} | "
              f"KD-GBDT@1%: win={row['kd_win_at_1pct']:<14} rec={row['kd_rec_at_1pct']}")
    pd.DataFrame(hn_rows).to_csv(os.path.join(RESULTS_DIR, "ext_16ch_e6_hard_negatives_counts.csv"), index=False)

    # =========================================================================
    # 4. POINT 5: HACKRF ONE 2.5 W OFFICIAL UPPER BOUND SUMMARY
    # =========================================================================
    ds1a = pd.read_csv(os.path.join(RESULTS_DIR, "datasheet_table1a_gates.csv"))
    print("\n" + "=" * 125)
    print("🔌 POINT 5: Low-Power Edge Profile B — Estimated PlutoSDR (1.5 W) vs Official HackRF One Upper Bound (2.5 W)")
    print("=" * 125)
    print(ds1a[ds1a["gate"].isin(["KD-896D-GBDT", "896D-GBDT", "896D-LogReg"])][
        ["gate", "method", "eff_rec_pct", "edge_sensor_mw", "edge_sensor_sav_pct", "edge_hackrf_sensor_mw", "edge_hackrf_sensor_sav_pct"]
    ].to_string(index=False))

    # =========================================================================
    # 5. POINT 6: E10 UAV PRIOR SENSITIVITY APPENDIX (prior = 1%, 5%, 20%)
    # =========================================================================
    print("\n" + "=" * 125)
    print("📊 POINT 6: E10 UAV Prior Sensitivity Appendix (prior = 1%, 5%, 20%)")
    print("=" * 125)
    e10 = pd.read_csv(os.path.join(RESULTS_DIR, "ext_e10_energy_projection.csv"))
    pri_rows = []
    for _, r in e10[e10["target_fpr"] == "35%"].iterrows():
        fpr = float(r["actual_bg_fpr_pct"]) / 100.0
        tpr = float(r["uav_tpr_pct"]) / 100.0
        row = {"dataset": r["dataset"], "method": r["method"], "uav_tpr_pct": r["uav_tpr_pct"], "bg_fpr_pct": r["actual_bg_fpr_pct"]}
        for pi in [0.01, 0.05, 0.20]:
            r_rf = (1 - pi) * fpr + pi * tpr
            r_cam = (1 - pi) * fpr + pi * tpr * 0.292
            pa = 350.0 + r_rf * 2508.0 + r_cam * 6000.0
            row[f"trid_sav_p{int(pi*100)}pct"] = round((1 - pa / 8858.0) * 100.0, 1)
            row[f"trid_mw_p{int(pi*100)}pct"] = round(pa, 1)
        pri_rows.append(row)
    df_pri = pd.DataFrame(pri_rows)
    df_pri.to_csv(os.path.join(RESULTS_DIR, "ext_e10_prior_sensitivity.csv"), index=False)
    print(df_pri[["dataset", "method", "uav_tpr_pct", "bg_fpr_pct", "trid_sav_p1pct", "trid_sav_p5pct", "trid_sav_p20pct"]].to_string(index=False))
    print("\n✅ All 6 journal-polish items computed and exported!")


if __name__ == "__main__":
    main()
