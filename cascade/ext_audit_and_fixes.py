"""
Rigorous Audit & Revision Suite for Cross-Dataset Experiments (E2-E10):
  1. Diagnose 16-Channel zero-shot KD-896D-GBDT AUROC = 0.467 (verify labels & per-scene score distribution).
  2. Paired group-bootstrap 95% CIs for ΔAUROC(UDA_ReDistill - ZeroShot) and ΔAUROC(UDA_ReDistill - AST)
     on 16-Channel (A3 holdout), Western Sydney (held-out Test), and ITU-ARIS (IntervalDisjoint_Test).
  3. Unlabeled UAV-ratio sensitivity sweep (5%, 10%, 20%, 50%, Natural ~82%) for Unsupervised AST
     Re-Distillation on both ITU-ARIS (1-s) and 16-Channel (10-s), 3 seeds each.
  4. Rebuild E8 (adding Zero-Shot on IntervalDisjoint_Test for apples-to-apples comparison),
     E9 (separating 3-dataset 10-s LODO from 1-s cross-dataset transfer), and
     E10 (adding UAV TPR to EVERY row + matched Target 35% AND Target 10% for both BG-Recal and UDA).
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
from cascade.ext_16ch_e2_e3_e5 import (
    RESULTS_DIR, CACHE_16CH_PATH, SPLITS_16CH_PATH, LEDGER_16CH_PATH, LEDGER_16CH_SHA_PATH
)
from cascade.ext_ws_e7 import CACHE_WS_PATH, LEDGER_WS_PATH, LEDGER_WS_SHA_PATH
from cascade.ext_itu_e8_e9_e10 import (
    CACHE_ITU_PATH, CACHE_TRID_AST1S_PATH, LEDGER_ITU_PATH, LEDGER_ITU_SHA_PATH
)


def paired_group_bootstrap_diff_auc(df, group_col, sc_a_col, sc_b_col, n_boot=1000, seed=42):
    """Paired cluster bootstrap for AUROC(A) - AUROC(B) resampling by `group_col`."""
    rng = np.random.RandomState(seed)
    pos_g = df[df["has_uav"] == 1][group_col].unique()
    neg_g = df[df["has_uav"] == 0][group_col].unique()
    grps = {g: sub for g, sub in df.groupby(group_col)}
    pt = float(roc_auc_score(df["has_uav"], df[sc_a_col]) - roc_auc_score(df["has_uav"], df[sc_b_col]))
    diffs = []
    for _ in range(n_boot):
        sp = rng.choice(pos_g, size=len(pos_g), replace=True)
        sn = rng.choice(neg_g, size=len(neg_g), replace=True)
        bdf = pd.concat([grps[g] for g in list(sp) + list(sn)], ignore_index=True)
        diffs.append(float(roc_auc_score(bdf["has_uav"], bdf[sc_a_col]) - roc_auc_score(bdf["has_uav"], bdf[sc_b_col])))
    return round(pt, 4), round(float(np.percentile(diffs, 2.5)), 4), round(float(np.percentile(diffs, 97.5)), 4)


def main():
    device = torch.device("cpu")
    ext16_sha = open(LEDGER_16CH_SHA_PATH).read().strip().split()[0]
    ws_sha = open(LEDGER_WS_SHA_PATH).read().strip().split()[0]
    itu_sha = open(LEDGER_ITU_SHA_PATH).read().strip().split()[0]
    splits16 = json.load(open(SPLITS_16CH_PATH))

    l16 = pd.read_csv(LEDGER_16CH_PATH)
    lws = pd.read_csv(LEDGER_WS_PATH)
    litu = pd.read_csv(LEDGER_ITU_PATH)

    # =========================================================================
    # 1. AUDIT 16-CHANNEL AUROC = 0.467 (Verify labels & per-scene mean scores)
    # =========================================================================
    print("=" * 130)
    print("🔍 AUDIT 1: Why is 16-Channel Zero-Shot KD-896D-GBDT AUROC < 0.50 on A3 Holdout?")
    print("=" * 130)
    l16_real = l16[l16["data_origin"] == "self_collected"].copy()
    # Sanity check: has_uav == 1 must ONLY be quiet_outdoor / urban_outdoor
    assert set(l16_real[l16_real["has_uav"] == 1]["scene_type"].unique()) == {"quiet_outdoor", "urban_outdoor"}
    assert set(l16_real[l16_real["has_uav"] == 0]["scene_type"].unique()).isdisjoint({"quiet_outdoor", "urban_outdoor"})
    print("✅ Label integrity verified: has_uav=1 is strictly {quiet_outdoor, urban_outdoor}; has_uav=0 is strictly real BG scenes.")

    # Verify 16-channel BG cal vs test disjointness & exact durations
    cal_bg_set = set(splits16["real_bg_cal_recordings"])
    test_bg_set = set(splits16["real_bg_test_recordings"])
    assert cal_bg_set.isdisjoint(test_bg_set)
    n_cal_w = int((l16_real["recording_id"].isin(cal_bg_set)).sum())
    n_test_w = int((l16_real["recording_id"].isin(test_bg_set)).sum())
    print(f"✅ 16-Channel Real BG split verified strictly disjoint: "
          f"cal={len(cal_bg_set)} recs ({n_cal_w} win = {n_cal_w*10/60:.1f} min) vs "
          f"test={len(test_bg_set)} recs ({n_test_w} win = {n_test_w*10/60:.1f} min)")

    # Print mean zero-shot scores by scene_type!
    scene_stats = l16_real.groupby(["has_uav", "scene_type"]).agg(
        n_recs=("recording_id", "nunique"),
        n_win=("window_idx", "count"),
        kd_gbdt_mean=("score_kd_896d_gbdt", "mean"),
        kd_gbdt_med=("score_kd_896d_gbdt", "median"),
        ast_mean=("score_ast", "mean"),
        ast_med=("score_ast", "median"),
    ).reset_index().sort_values(["has_uav", "kd_gbdt_mean"], ascending=[False, False])
    print("\nPer-scene zero-shot score breakdown (TRIDENT-trained models on 16-Channel):")
    print(scene_stats.to_string(index=False))
    scene_stats.to_csv(os.path.join(RESULTS_DIR, "ext_16ch_audit_scene_scores.csv"), index=False)

    # =========================================================================
    # 2. PAIRED GROUP-BOOTSTRAP 95% CIs (UDA Re-Distill vs Zero-Shot & vs AST)
    # =========================================================================
    print("\n" + "=" * 130)
    print("📊 AUDIT 2: Paired Group-Bootstrap 95% CIs for Unsupervised AST Re-Distillation")
    print("=" * 130)
    # Recompute 16-Ch UDA score on A3 holdout to get exact paired scores on l16_a3_eval
    trident_dir = os.environ.get("TRIDENT_DATASET_DIR", os.path.join(parent_dir, "Dataset"))
    all_trid = get_ordered_all_samples(trident_dir)
    Xast_tr10, X896_tr10, X896_tr1s, _, _ = extract_or_load_features(all_trid, device)
    y_tr10 = np.array([int(s["label"]) for s in all_trid], dtype=int)

    d16 = np.load(CACHE_16CH_PATH, allow_pickle=True)
    X896_16, Xast_16 = d16["X_896_ch-00"], d16["X_ast_ch00"]
    m_a3_tr_uav = np.isin(d16["recording_id"], splits16["uav_holdout_az_A3_train"])
    m_a3_te_uav = np.isin(d16["recording_id"], splits16["uav_holdout_az_A3_test"])
    m_16_cal_bg = np.isin(d16["recording_id"], list(cal_bg_set))
    m_16_te_bg = np.isin(d16["recording_id"], list(test_bg_set))

    clf_ast10 = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=42))
    clf_ast10.fit(Xast_tr10, y_tr10)
    soft_tr10 = 0.35 * y_tr10 + 0.65 * clf_ast10.predict_proba(Xast_tr10)[:, 1]

    idx_unlab_16 = np.where(m_a3_tr_uav | m_16_cal_bg)[0]
    pseudo_16 = clf_ast10.predict_proba(Xast_16[idx_unlab_16])[:, 1]
    reg_16_uda = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=100, l2_regularization=1.0, random_state=42)
    reg_16_uda.fit(np.vstack([X896_tr10, X896_16[idx_unlab_16]]), np.concatenate([soft_tr10, pseudo_16]))

    l16["score_kd_gbdt_uda"] = np.clip(reg_16_uda.predict(X896_16), 0, 1)
    df16_a3_te = l16[m_a3_te_uav | m_16_te_bg].copy()

    # Western Sydney held-out test (block_id grouping)
    dfws_te = lws[lws["split_role"] == "test"].copy()
    dfws_te["block_id"] = dfws_te["segment_id"].astype(str) + "_b" + (dfws_te["window_idx"] // 3).astype(str)

    # ITU-ARIS IntervalDisjoint_Test (group grouping)
    dfitu_te = litu[litu["split"] == "test"].copy()

    ci_rows = []
    for ds_name, df_t, gcol, col_zs, col_uda, col_ast in [
        ("16-Channel (A3 Holdout)", df16_a3_te, "recording_id", "score_kd_896d_gbdt", "score_kd_gbdt_uda", "score_ast"),
        ("Western Sydney (Test1+2)", dfws_te,   "block_id",     "score_kd_896d_gbdt", "score_kd_gbdt_0label_redistill", "score_ast"),
        ("ITU-ARIS (Test, 1-s)",     dfitu_te,  "group",        "score_kd_896d_gbdt", "score_kd_gbdt_0label_redistill", "score_ast"),
    ]:
        auc_zs = round(float(roc_auc_score(df_t["has_uav"], df_t[col_zs])), 4)
        auc_uda = round(float(roc_auc_score(df_t["has_uav"], df_t[col_uda])), 4)
        auc_ast = round(float(roc_auc_score(df_t["has_uav"], df_t[col_ast])), 4)
        d_zs, lo_zs, hi_zs = paired_group_bootstrap_diff_auc(df_t, gcol, col_uda, col_zs)
        d_ast, lo_ast, hi_ast = paired_group_bootstrap_diff_auc(df_t, gcol, col_uda, col_ast)
        ci_rows.append({
            "dataset": ds_name, "zs_auroc": auc_zs, "uda_auroc": auc_uda, "ast_auroc": auc_ast,
            "delta_uda_minus_zs": d_zs, "ci_zs_lo": lo_zs, "ci_zs_hi": hi_zs, "sig_vs_zs": bool(lo_zs > 0.0),
            "delta_uda_minus_ast": d_ast, "ci_ast_lo": lo_ast, "ci_ast_hi": hi_ast, "sig_vs_ast": bool(lo_ast > 0.0 or hi_ast < 0.0),
        })
        print(f"  {ds_name:<25} | ZS={auc_zs:.4f} -> UDA={auc_uda:.4f} (AST={auc_ast:.4f}) | "
              f"Δ(UDA-ZS)={d_zs:+.4f} [{lo_zs:+.4f}, {hi_zs:+.4f}] {'SIG' if lo_zs>0 else 'ns'} | "
              f"Δ(UDA-AST)={d_ast:+.4f} [{lo_ast:+.4f}, {hi_ast:+.4f}] {'SIG' if (lo_ast>0 or hi_ast<0) else 'parity'}")
    pd.DataFrame(ci_rows).to_csv(os.path.join(RESULTS_DIR, "ext_uda_paired_bootstrap_ci.csv"), index=False)

    # =========================================================================
    # 3. UNLABELED UAV-RATIO SENSITIVITY SWEEP (5%, 10%, 20%, 50%, Natural ~82%)
    # =========================================================================
    print("\n" + "=" * 130)
    print("🧪 AUDIT 3: Unlabeled Pool UAV-Ratio Sensitivity for UDA AST Re-Distillation (5% / 10% / 20% / 50% / Natural)")
    print("=" * 130)
    ratio_rows = []

    # 3A. 16-Channel (10-s, A3 holdout)
    idx_16_uav_pool = np.where(m_a3_tr_uav)[0]
    idx_16_bg_pool = np.where(m_16_cal_bg)[0]  # 260 windows
    idx_16_te_all = np.where(m_a3_te_uav | m_16_te_bg)[0]
    y_16_te = d16["has_uav"][idx_16_te_all].astype(int)

    for ratio_lbl, p_uav in [("0% (BG-only)", 0.0), ("5% UAV", 0.05), ("10% UAV", 0.10), ("20% UAV", 0.20), ("50% UAV", 0.50), ("Natural (82% UAV)", None)]:
        aucs = []
        for sd in ([42] if p_uav in (0.0, None) else [42, 1024, 2026]):
            rng = np.random.RandomState(sd)
            if p_uav is None:
                sel_u = idx_16_uav_pool
            elif p_uav == 0.0:
                sel_u = np.array([], dtype=int)
            else:
                n_bg = len(idx_16_bg_pool)
                n_u = min(len(idx_16_uav_pool), max(1, int(round(n_bg * p_uav / (1.0 - p_uav)))))
                sel_u = rng.choice(idx_16_uav_pool, size=n_u, replace=False)
            pool_idx = np.concatenate([idx_16_bg_pool, sel_u])
            ps = clf_ast10.predict_proba(Xast_16[pool_idx])[:, 1]
            reg = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=100, l2_regularization=1.0, random_state=sd)
            reg.fit(np.vstack([X896_tr10, X896_16[pool_idx]]), np.concatenate([soft_tr10, ps]))
            sc_te = np.clip(reg.predict(X896_16[idx_16_te_all]), 0, 1)
            aucs.append(float(roc_auc_score(y_16_te, sc_te)))
        ratio_rows.append({
            "dataset": "16-Channel (A3 Holdout, 10-s)", "uav_ratio": ratio_lbl,
            "n_unlab_bg": len(idx_16_bg_pool), "n_unlab_uav": len(sel_u),
            "auroc_mean": round(float(np.mean(aucs)), 4), "auroc_std": round(float(np.std(aucs)), 4),
        })
        print(f"  16-Channel (10-s) | {ratio_lbl:<18} (BG={len(idx_16_bg_pool):3d}, UAV={len(sel_u):4d}) | AUROC={np.mean(aucs):.4f} ± {np.std(aucs):.4f}")

    # 3B. ITU-ARIS (1-s, IntervalDisjoint_Test)
    ditu = np.load(CACHE_ITU_PATH, allow_pickle=True)
    X896_itu, Xast_itu = ditu["X_896_1s"], ditu["X_ast_1s"]
    Xast_tr1s = np.load(CACHE_TRID_AST1S_PATH)["X_ast_win1s"]
    X8_tr1_flat = X896_tr1s.reshape(-1, 896)
    Xa_tr1_flat = Xast_tr1s.reshape(-1, 1536)
    y_tr1_flat = np.repeat(y_tr10, 10)
    clf_ast1 = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=42))
    clf_ast1.fit(Xa_tr1_flat, y_tr1_flat)
    soft_tr1 = 0.35 * y_tr1_flat + 0.65 * clf_ast1.predict_proba(Xa_tr1_flat)[:, 1]

    m_itu_tv = np.isin(ditu["split"], ["train", "val"])
    m_itu_te = (ditu["split"] == "test")
    idx_itu_uav_pool = np.where(m_itu_tv & (ditu["has_uav"] == 1))[0]
    idx_itu_bg_pool = np.where(m_itu_tv & (ditu["has_uav"] == 0))[0]
    idx_itu_te_all = np.where(m_itu_te)[0]
    y_itu_te = ditu["has_uav"][idx_itu_te_all].astype(int)

    for ratio_lbl, p_uav in [("0% (BG-only)", 0.0), ("5% UAV", 0.05), ("10% UAV", 0.10), ("20% UAV", 0.20), ("50% UAV", 0.50), ("Natural (82% UAV)", None)]:
        aucs = []
        for sd in ([42] if p_uav in (0.0, None) else [42, 1024, 2026]):
            rng = np.random.RandomState(sd)
            if p_uav is None:
                sel_u = idx_itu_uav_pool
            elif p_uav == 0.0:
                sel_u = np.array([], dtype=int)
            else:
                n_bg = len(idx_itu_bg_pool)
                n_u = min(len(idx_itu_uav_pool), max(1, int(round(n_bg * p_uav / (1.0 - p_uav)))))
                sel_u = rng.choice(idx_itu_uav_pool, size=n_u, replace=False)
            pool_idx = np.concatenate([idx_itu_bg_pool, sel_u])
            ps = clf_ast1.predict_proba(Xast_itu[pool_idx])[:, 1]
            reg = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=100, l2_regularization=1.0, random_state=sd)
            reg.fit(np.vstack([X8_tr1_flat, X896_itu[pool_idx]]), np.concatenate([soft_tr1, ps]))
            sc_te = np.clip(reg.predict(X896_itu[idx_itu_te_all]), 0, 1)
            aucs.append(float(roc_auc_score(y_itu_te, sc_te)))
        ratio_rows.append({
            "dataset": "ITU-ARIS (Test, 1-s)", "uav_ratio": ratio_lbl,
            "n_unlab_bg": len(idx_itu_bg_pool), "n_unlab_uav": len(sel_u),
            "auroc_mean": round(float(np.mean(aucs)), 4), "auroc_std": round(float(np.std(aucs)), 4),
        })
        print(f"  ITU-ARIS (1-s)    | {ratio_lbl:<18} (BG={len(idx_itu_bg_pool):3d}, UAV={len(sel_u):4d}) | AUROC={np.mean(aucs):.4f} ± {np.std(aucs):.4f}")

    pd.DataFrame(ratio_rows).to_csv(os.path.join(RESULTS_DIR, "ext_uda_uav_ratio_sensitivity.csv"), index=False)

    # =========================================================================
    # 4. REBUILD E8 (Add Zero-Shot on SAME IntervalDisjoint_Test!)
    # =========================================================================
    e8 = pd.read_csv(os.path.join(RESULTS_DIR, "ext_itu_e8_summary.csv"))
    e8_zs_all = e8[e8["setting"] == "E8_ZeroShot_1s"].copy()
    # Add matched Zero-Shot rows evaluated strictly on IntervalDisjoint_Test!
    new_zs_te = []
    for _, r in e8_zs_all.iterrows():
        mname = r["model"]
        col = f"score_{mname.lower().replace('-', '_')}"
        th = float(r["theta"])
        auc = float(roc_auc_score(dfitu_te["has_uav"], dfitu_te[col]))
        t1_or = float(np.quantile(dfitu_te[dfitu_te["has_uav"] == 0][col].values, 0.99))
        rec1 = float((dfitu_te[dfitu_te["has_uav"] == 1][col].values >= t1_or).mean() * 100.0)
        tpr = float((dfitu_te[dfitu_te["has_uav"] == 1][col].values >= th).mean() * 100.0)
        fpr = float((dfitu_te[dfitu_te["has_uav"] == 0][col].values >= th).mean() * 100.0)
        nr = dict(r)
        nr["eval_set"] = "IntervalDisjoint_Test"
        nr["auroc"] = round(auc, 4)
        nr["rec_at_1pct_oracle"] = round(rec1, 2)
        nr["actual_tpr_pct"] = round(tpr, 2)
        nr["actual_fpr_pct"] = round(fpr, 2)
        new_zs_te.append(nr)
    e8_fixed = pd.concat([e8[e8["eval_set"] == "ALL_5491"], pd.DataFrame(new_zs_te),
                          e8[(e8["eval_set"] == "IntervalDisjoint_Test") & (e8["setting"] != "E8_ZeroShot_1s")]], ignore_index=True)
    e8_fixed.to_csv(os.path.join(RESULTS_DIR, "ext_itu_e8_summary.csv"), index=False)
    print("\n✅ Updated ext_itu_e8_summary.csv with matched Zero-Shot on IntervalDisjoint_Test:")
    print(e8_fixed[(e8_fixed["eval_set"] == "IntervalDisjoint_Test") & (e8_fixed["threshold_source"].str.contains("35"))][
        ["setting", "model", "auroc", "rec_at_1pct_oracle", "actual_tpr_pct", "actual_fpr_pct"]
    ].to_string(index=False))

    # =========================================================================
    # 5. REBUILD E9 (Strictly tag 3-Dataset 10-s LODO vs 1-s Single-Source Transfer)
    # =========================================================================
    e9 = pd.read_csv(os.path.join(RESULTS_DIR, "ext_e9_lodo_summary.csv"))
    e9["eval_type"] = np.where(e9["window"] == "10s", "True_3Dataset_LODO", "SingleSource_1s_CrossTransfer")
    e9.to_csv(os.path.join(RESULTS_DIR, "ext_e9_lodo_summary.csv"), index=False)

    # =========================================================================
    # 6. REBUILD E10 (Add UAV TPR to EVERY row + Matched Target 35% & 10% for BOTH methods!)
    # =========================================================================
    print("\n" + "=" * 135)
    print("⚡ REBUILT E10: CROSS-DATASET REAL-BACKGROUND ENERGY PROJECTION (WITH UAV TPR & MATCHED TARGET 35% / 10%)")
    print("=" * 135)
    def proj(bg_fpr_pct, uav_tpr_pct, p_gate_mw=2.38):
        fpr, tpr = bg_fpr_pct / 100.0, uav_tpr_pct / 100.0
        r_rf = 0.95 * fpr + 0.05 * tpr
        r_cam = 0.95 * fpr + 0.05 * tpr * 0.292
        pa = 350.0 + r_rf * 2508.0 + r_cam * 6000.0
        pb = 0.9 + r_rf * 1500.0 + r_cam * 125.0
        pi5 = 1800.0 + 0.9 + p_gate_mw + r_rf * 1536.0 + r_cam * 161.0
        return (round(pa, 1), round((1 - pa / 8858.0) * 100, 1),
                round(pb, 1), round((1 - pb / 1625.9) * 100, 1),
                round(pi5, 1), round((1 - pi5 / 3497.9) * 100, 1))

    # Helper to compute exact (bg_fpr, uav_tpr) on held-out test using cal_bg quantile
    def eval_pair(df_cal_bg, df_te, col, tgt_fpr):
        th = float(np.quantile(df_cal_bg[col].values, 1.0 - tgt_fpr))
        bg_fpr = float((df_te[df_te["has_uav"] == 0][col].values >= th).mean() * 100.0)
        uav_tpr = float((df_te[df_te["has_uav"] == 1][col].values >= th).mean() * 100.0)
        return bg_fpr, uav_tpr

    df16_cal_bg = l16[m_16_cal_bg]
    dfws_cal_bg = lws[(lws["has_uav"] == 0) & (lws["split_role"] == "train")]
    dfitu_cal_bg = litu[(litu["has_uav"] == 0) & (litu["split"].isin(["train", "val"]))]

    e10_specs = [
        ("TRIDENT (In-Domain, 19.7 min BG)", "In-Domain Bud<=35%", "35%", 31.32, 96.82),
        # 16-Channel (strictly disjoint: cal=12 recs / 43.3 min, test=16 recs / 54.3 min, UAV=A3 holdout 68 recs)
        ("16-Channel (Out-of-Sample 54.3 min Test BG)", "E2 Zero-Shot (TRIDENT th35)", "35%",
         float((df16_a3_te[df16_a3_te["has_uav"] == 0]["score_kd_896d_gbdt"] >= 0.2300).mean() * 100),
         float((df16_a3_te[df16_a3_te["has_uav"] == 1]["score_kd_896d_gbdt"] >= 0.2300).mean() * 100)),
        ("16-Channel (Out-of-Sample 54.3 min Test BG)", "BG-Recal (No UAV samples)", "35%", *eval_pair(df16_cal_bg, df16_a3_te, "score_kd_896d_gbdt", 0.35)),
        ("16-Channel (Out-of-Sample 54.3 min Test BG)", "UDA AST Re-Distill",        "35%", *eval_pair(df16_cal_bg, df16_a3_te, "score_kd_gbdt_uda", 0.35)),
        ("16-Channel (Out-of-Sample 54.3 min Test BG)", "BG-Recal (No UAV samples)", "10%", *eval_pair(df16_cal_bg, df16_a3_te, "score_kd_896d_gbdt", 0.10)),
        ("16-Channel (Out-of-Sample 54.3 min Test BG)", "UDA AST Re-Distill",        "10%", *eval_pair(df16_cal_bg, df16_a3_te, "score_kd_gbdt_uda", 0.10)),
        # Western Sydney (cal=61 win / 10.2 min, test=40 win / 6.7 min across Site 1+2)
        ("Western Sydney (Out-of-Sample 6.7 min Test BG)", "E7 Zero-Shot (TRIDENT th35)", "35%",
         float((dfws_te[dfws_te["has_uav"] == 0]["score_kd_896d_gbdt"] >= 0.2300).mean() * 100),
         float((dfws_te[dfws_te["has_uav"] == 1]["score_kd_896d_gbdt"] >= 0.2300).mean() * 100)),
        ("Western Sydney (Out-of-Sample 6.7 min Test BG)", "BG-Recal (No UAV samples)", "35%", *eval_pair(dfws_cal_bg, dfws_te, "score_kd_896d_gbdt", 0.35)),
        ("Western Sydney (Out-of-Sample 6.7 min Test BG)", "UDA AST Re-Distill",        "35%", *eval_pair(dfws_cal_bg, dfws_te, "score_kd_gbdt_0label_redistill", 0.35)),
        ("Western Sydney (Out-of-Sample 6.7 min Test BG)", "BG-Recal (No UAV samples)", "10%", *eval_pair(dfws_cal_bg, dfws_te, "score_kd_896d_gbdt", 0.10)),
        ("Western Sydney (Out-of-Sample 6.7 min Test BG)", "UDA AST Re-Distill",        "10%", *eval_pair(dfws_cal_bg, dfws_te, "score_kd_gbdt_0label_redistill", 0.10)),
        # ITU-ARIS (1-s, IntervalDisjoint_Test)
        ("ITU-ARIS* (1-s, Single-Session Test BG)", "E8 Zero-Shot 1s (TRIDENT th35)", "35%",
         float(e8_fixed[(e8_fixed["setting"]=="E8_ZeroShot_1s")&(e8_fixed["eval_set"]=="IntervalDisjoint_Test")&(e8_fixed["model"]=="KD-896D-GBDT")]["actual_fpr_pct"].iloc[0]),
         float(e8_fixed[(e8_fixed["setting"]=="E8_ZeroShot_1s")&(e8_fixed["eval_set"]=="IntervalDisjoint_Test")&(e8_fixed["model"]=="KD-896D-GBDT")]["actual_tpr_pct"].iloc[0])),
        ("ITU-ARIS* (1-s, Single-Session Test BG)", "BG-Recal 1s (No UAV samples)", "35%", *eval_pair(dfitu_cal_bg, dfitu_te, "score_kd_896d_gbdt", 0.35)),
        ("ITU-ARIS* (1-s, Single-Session Test BG)", "UDA AST Re-Distill 1s",        "35%", *eval_pair(dfitu_cal_bg, dfitu_te, "score_kd_gbdt_0label_redistill", 0.35)),
        ("ITU-ARIS* (1-s, Single-Session Test BG)", "BG-Recal 1s (No UAV samples)", "10%", *eval_pair(dfitu_cal_bg, dfitu_te, "score_kd_896d_gbdt", 0.10)),
        ("ITU-ARIS* (1-s, Single-Session Test BG)", "UDA AST Re-Distill 1s",        "10%", *eval_pair(dfitu_cal_bg, dfitu_te, "score_kd_gbdt_0label_redistill", 0.10)),
    ]

    e10_rows = []
    for ds_lbl, method_lbl, tgt_lbl, bg_fpr, uav_tpr in e10_specs:
        pa, pa_s, pb, pb_s, pi5, pi5_s = proj(bg_fpr, uav_tpr)
        e10_rows.append({
            "dataset": ds_lbl, "method": method_lbl, "target_fpr": tgt_lbl,
            "uav_tpr_pct": round(uav_tpr, 2), "actual_bg_fpr_pct": round(bg_fpr, 2),
            "trident_orig_sensor_mw": pa, "trident_orig_saving_pct": pa_s,
            "edge_pluto_sensor_mw": pb, "edge_pluto_saving_pct": pb_s,
            "edge_pluto_pi5_mw": pi5, "edge_pluto_pi5_saving_pct": pi5_s,
        })
        print(f"  {ds_lbl:<46} | {method_lbl:<29} | Tgt={tgt_lbl:<3} | UAV_TPR={uav_tpr:5.1f}% | BG_FPR={bg_fpr:5.1f}% | "
              f"TRID={pa:6.1f}mW ({pa_s:4.1f}%) | Pluto={pb:6.1f}mW ({pb_s:4.1f}%)")
    pd.DataFrame(e10_rows).to_csv(os.path.join(RESULTS_DIR, "ext_e10_energy_projection.csv"), index=False)
    print("\n✅ All 9 audit items executed & saved!")


if __name__ == "__main__":
    main()
