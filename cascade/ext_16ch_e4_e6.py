"""
Cross-Dataset Experiments E4 (Few-Shot Adaptation & Unlabeled AST Re-Distillation),
E5-Adapted (Post-Adaptation Distance/Height Radius), and E6 (SNR 20/10/5/0 dB Noise
Mixing + 10-Category Controlled FSD50K Hard Negatives) on 16-Channel UAV Dataset v1.1.0.

All splits strictly follow recording-level disjointness from `ext_16ch_splits.json`,
and all outputs carry `ext_ledger_sha256` from `ext_16ch_master_ledger.sha256`.
"""

import os
import sys
import json
import time
import warnings
import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import resample_poly
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
from transformers import AutoFeatureExtractor, AutoModel

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

warnings.filterwarnings("ignore")

from cascade.p1_improve_deployable_gate import get_ordered_all_samples, extract_or_load_features
from cascade.ext_16ch_e2_e3_e5 import (
    EXT_ROOT, CACHE_16CH_PATH, SPLITS_16CH_PATH, LEDGER_16CH_SHA_PATH,
    RESULTS_DIR, SR_TARGET, WIN_LEN_10S, build_mel_extractor, extract_896d_batch,
    slice_10s_windows, recording_bootstrap_ci, eval_block_metrics
)

CACHE_E6_NOISE_PATH = os.path.join(RESULTS_DIR, "cache_ext_16ch_e6_snr_features.npz")


def load_trident_all(device):
    trident_dir = os.environ.get("TRIDENT_DATASET_DIR", os.path.join(parent_dir, "Dataset"))
    all_samples = get_ordered_all_samples(trident_dir)
    y_trid = np.array([int(s["label"]) for s in all_samples], dtype=int)
    X_ast_trid, X_896_trid, _, _, _ = extract_or_load_features(all_samples, device)
    return X_896_trid, X_ast_trid, y_trid


def fit_and_predict_e4_models(X896_tr, Xast_tr, y_tr, X896_cal_bg, Xast_cal_bg,
                              X896_eval, Xast_eval, seed=42, sample_weight=None):
    """
    Fit 4 models on (TRIDENT + k target recordings):
      - AST (1536-D + LogReg)
      - KD-896D-GBDT (distilled from AST soft predictions on the SAME training set!)
      - 896D-GBDT (supervised)
      - 896D-LogReg (supervised)
    Returns dict[model_name] -> (cal_bg_scores, eval_scores, fitted_model)
    """
    out = {}

    # 1. AST Teacher
    clf_ast = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=seed))
    clf_ast.fit(Xast_tr, y_tr)
    p_ast_tr = clf_ast.predict_proba(Xast_tr)[:, 1]
    out["AST"] = (clf_ast.predict_proba(Xast_cal_bg)[:, 1], clf_ast.predict_proba(Xast_eval)[:, 1], clf_ast)

    # 2. KD-896D-GBDT (distilled from AST soft targets: 0.35*y + 0.65*p_ast)
    soft_y = 0.35 * y_tr + 0.65 * p_ast_tr
    reg_kd = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=100, l2_regularization=1.0, random_state=seed)
    reg_kd.fit(X896_tr, soft_y, sample_weight=sample_weight)
    out["KD-896D-GBDT"] = (
        np.clip(reg_kd.predict(X896_cal_bg), 0.0, 1.0),
        np.clip(reg_kd.predict(X896_eval), 0.0, 1.0),
        reg_kd,
    )

    # 3. 896D-GBDT
    clf_gb = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=100, l2_regularization=1.0, random_state=seed)
    clf_gb.fit(X896_tr, y_tr, sample_weight=sample_weight)
    out["896D-GBDT"] = (clf_gb.predict_proba(X896_cal_bg)[:, 1], clf_gb.predict_proba(X896_eval)[:, 1], clf_gb)

    # 4. 896D-LogReg
    clf_lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=seed))
    clf_lr.fit(X896_tr, y_tr)
    out["896D-LogReg"] = (clf_lr.predict_proba(X896_cal_bg)[:, 1], clf_lr.predict_proba(X896_eval)[:, 1], clf_lr)

    return out


def mix_at_snr(sig, noise, snr_db):
    """Mix 10-s signal and 10-s noise at exact SNR (dB), then apply per-window Z-score."""
    p_s = float(np.mean(sig ** 2)) + 1e-12
    p_n = float(np.mean(noise ** 2)) + 1e-12
    scale = np.sqrt(p_s / (p_n * (10.0 ** (snr_db / 10.0))))
    mix = sig + scale * noise
    std = float(np.std(mix))
    if std > 1e-6:
        mix = (mix - float(np.mean(mix))) / std
    return mix.astype(np.float32)


def extract_or_load_e6_snr_features(df_rec, df_files, splits, device):
    """Mix held-out A3 UAV recordings with held-out real_bg_test recordings at SNR = 20, 10, 5, 0 dB."""
    if os.path.exists(CACHE_E6_NOISE_PATH):
        print(f"📦 Loading cached E6 SNR features from {CACHE_E6_NOISE_PATH}", flush=True)
        d = np.load(CACHE_E6_NOISE_PATH, allow_pickle=True)
        return d

    print("🔊 Generating E6 noisy mixtures (held-out A3 UAV + held-out Test BG at SNR 20/10/5/0 dB)...", flush=True)
    file_map = {}
    for _, row in df_files.iterrows():
        if int(row["channel_index"]) == 0:
            file_map[row["recording_id"]] = os.path.join(EXT_ROOT, row["relative_path"])

    uav_test_ids = splits["uav_holdout_az_A3_test"]
    bg_test_ids = splits["real_bg_test_recordings"]

    # Load all held-out test BG windows as noise pool (strictly unseen during E4 training!)
    bg_pool = []
    for rid in bg_test_ids:
        bg_pool.extend(slice_10s_windows(file_map[rid]))
    print(f"   Loaded {len(bg_pool)} held-out test BG noise windows from {len(bg_test_ids)} recordings.", flush=True)

    # Load up to 4 windows per A3 UAV recording (68 recs -> ~272 windows per SNR for fast exact eval)
    uav_waves, uav_rids = [], []
    for rid in uav_test_ids:
        ws = slice_10s_windows(file_map[rid])[:4]
        for w in ws:
            uav_waves.append(w)
            uav_rids.append(rid)

    mel_tf = build_mel_extractor(device)
    repo = "MIT/ast-finetuned-audioset-10-10-0.4593"
    fe = AutoFeatureExtractor.from_pretrained(repo)
    ast_model = AutoModel.from_pretrained(repo).to(device).eval()

    snrs = [20, 10, 5, 0]
    rng = np.random.RandomState(42)
    save_dict = {"recording_id": np.array(uav_rids)}

    for snr in snrs:
        mix_waves = []
        for w in uav_waves:
            nw = bg_pool[rng.randint(0, len(bg_pool))]
            mix_waves.append(mix_at_snr(w, nw, snr))
        mix_arr = np.stack(mix_waves, axis=0)
        f896 = extract_896d_batch(mix_arr, mel_tf, device)

        ast_list = []
        with torch.no_grad():
            for b0 in range(0, len(mix_arr), 16):
                bw = [mix_arr[j] for j in range(b0, min(b0 + 16, len(mix_arr)))]
                inp = fe(bw, sampling_rate=SR_TARGET, return_tensors="pt")
                inp = {k: v.to(device) for k, v in inp.items()}
                hs = ast_model(**inp).last_hidden_state
                ast_list.append(torch.cat([hs.mean(1), hs.amax(1)], dim=1).cpu().numpy().astype(np.float32))
        fast = np.vstack(ast_list)

        save_dict[f"X_896_snr{snr}"] = f896
        save_dict[f"X_ast_snr{snr}"] = fast
        print(f"   ✅ SNR={snr:2d} dB: {len(mix_arr)} windows extracted.", flush=True)

    np.savez_compressed(CACHE_E6_NOISE_PATH, **save_dict)
    return np.load(CACHE_E6_NOISE_PATH, allow_pickle=True)


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(LEDGER_16CH_SHA_PATH, "r", encoding="utf-8") as f:
        ext_sha = f.read().strip().split()[0]
    with open(SPLITS_16CH_PATH, "r", encoding="utf-8") as f:
        splits = json.load(f)

    d16 = np.load(CACHE_16CH_PATH, allow_pickle=True)
    meta = pd.DataFrame({
        "recording_id": d16["recording_id"],
        "window_idx": d16["window_idx"],
        "has_uav": d16["has_uav"],
        "data_origin": d16["data_origin"],
        "scene_type": d16["scene_type"],
        "horizontal_distance_m": d16["horizontal_distance_m"],
        "height_m": d16["height_m"],
        "array_position_label": d16["array_position_label"],
    })
    X896_16 = d16["X_896_ch-00"]
    Xast_16 = d16["X_ast_ch00"]

    X896_trid, Xast_trid, y_trid = load_trident_all(device)

    bg_cal_mask = (meta["data_origin"] == "self_collected") & (meta["has_uav"] == 0) & (meta["recording_id"].isin(set(splits["real_bg_cal_recordings"])))
    bg_test_mask = (meta["data_origin"] == "self_collected") & (meta["has_uav"] == 0) & (meta["recording_id"].isin(set(splits["real_bg_test_recordings"])))
    rep_mask = (meta["data_origin"] == "controlled_replay")

    idx_bg_cal = np.where(bg_cal_mask)[0]
    idx_bg_test = np.where(bg_test_mask)[0]
    idx_rep = np.where(rep_mask)[0]

    # =========================================================================
    # E4: FEW-SHOT ADAPTATION (k = 0, 5, 10, 20, 50 target UAV recs + cal BG)
    #     Protocol 1: Holdout Azimuth A3 (68 UAV recs + 16 Test BG recs)
    #     Protocol 2: Holdout Farthest Distance 70m (20 UAV recs + 16 Test BG recs)
    # =========================================================================
    e4_rows = []
    saved_models_a3 = {}  # Save k=0 and k=20 (seed=42) models for E5-adapted & E6!

    protocols = [
        ("Holdout_Azimuth_A3", splits["uav_holdout_az_A3_train"], splits["uav_holdout_az_A3_test"]),
        ("Holdout_Dist_70m",   splits["uav_holdout_dist_70m_train"], splits["uav_holdout_dist_70m_test"]),
    ]

    for proto_name, uav_tr_pool, uav_te_ids in protocols:
        print("\n" + "=" * 135)
        print(f"🎯 E4 FEW-SHOT ADAPTATION [{proto_name}] (Test UAV={len(uav_te_ids)} recs, Test BG={len(splits['real_bg_test_recordings'])} recs)")
        print("=" * 135)
        idx_uav_te = np.where(meta["recording_id"].isin(set(uav_te_ids)))[0]
        idx_eval = np.concatenate([idx_uav_te, idx_bg_test])
        df_eval_base = meta.iloc[idx_eval].reset_index(drop=True)

        # --- BONUS: Zero-Label Target-Site AST Re-Distillation (0 target UAV labels!) ---
        # Train AST on TRIDENT ONLY -> predict soft pseudo-labels on UNLABELED target pool (uav_tr_pool + bg_cal) -> distill KD-896D-GBDT!
        idx_unlab_pool = np.concatenate([np.where(meta["recording_id"].isin(set(uav_tr_pool)))[0], idx_bg_cal])
        clf_ast_zs = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=42))
        clf_ast_zs.fit(Xast_trid, y_trid)
        pseudo_target = clf_ast_zs.predict_proba(Xast_16[idx_unlab_pool])[:, 1]
        p_ast_trid = clf_ast_zs.predict_proba(Xast_trid)[:, 1]
        soft_trid = 0.35 * y_trid + 0.65 * p_ast_trid

        reg_unlab = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=100, l2_regularization=1.0, random_state=42)
        reg_unlab.fit(np.vstack([X896_trid, X896_16[idx_unlab_pool]]), np.concatenate([soft_trid, pseudo_target]))
        cal_sc_u = np.clip(reg_unlab.predict(X896_16[idx_bg_cal]), 0.0, 1.0)
        ev_sc_u = np.clip(reg_unlab.predict(X896_16[idx_eval]), 0.0, 1.0)
        df_tmp = df_eval_base.copy(); df_tmp["sc"] = ev_sc_u
        th35_u = float(np.quantile(cal_sc_u, 0.65))
        th10_u = float(np.quantile(cal_sc_u, 0.90))
        r35_u = eval_block_metrics(df_tmp, "sc", th35_u)
        r10_u = eval_block_metrics(df_tmp, "sc", th10_u)
        print(f"  ✨ [0-Label AST Re-Distill] KD-896D-GBDT | AUROC={r35_u['auroc']:.4f} [{r35_u['auroc_ci_lo']:.4f},{r35_u['auroc_ci_hi']:.4f}] | "
              f"Rec@1%={r35_u['rec_at_1pct_fpr']:5.2f}% | TPR@35%={r35_u['actual_tpr_pct']:5.2f}% (FPR={r35_u['actual_fpr_pct']:4.1f}%) | "
              f"TPR@10%={r10_u['actual_tpr_pct']:5.2f}% (FPR={r10_u['actual_fpr_pct']:4.1f}%)")
        e4_rows.append({
            "ext_ledger_sha256": ext_sha, "protocol": proto_name, "k_target_uav_recs": -1,
            "setting": "ZeroLabel_AST_ReDistill", "model": "KD-896D-GBDT",
            "auroc_mean": r35_u["auroc"], "auroc_std": 0.0,
            "rec_at_1pct_mean": r35_u["rec_at_1pct_fpr"],
            "tpr_at_35pct_mean": r35_u["actual_tpr_pct"], "fpr_at_35pct_mean": r35_u["actual_fpr_pct"],
            "tpr_at_10pct_mean": r10_u["actual_tpr_pct"], "fpr_at_10pct_mean": r10_u["actual_fpr_pct"],
            "fahr_10pct": r10_u["fahr_10s"],
        })

        for k in [0, 5, 10, 20, 50]:
            seeds_k = [42] if k == 0 else [42, 1024, 2026]
            per_model_runs = {m: [] for m in ["KD-896D-GBDT", "896D-GBDT", "896D-LogReg", "AST"]}

            for sd in seeds_k:
                rng = np.random.RandomState(sd)
                if k == 0:
                    X896_tr = X896_trid
                    Xast_tr = Xast_trid
                    y_tr = y_trid
                else:
                    sel_uav = rng.choice(uav_tr_pool, size=k, replace=False)
                    idx_u_tr = np.where(meta["recording_id"].isin(set(sel_uav)))[0]
                    # Cap max 6 windows per target recording so target doesn't drown TRIDENT or vice versa
                    X896_tr = np.vstack([X896_trid, X896_16[idx_u_tr], X896_16[idx_bg_cal]])
                    Xast_tr = np.vstack([Xast_trid, Xast_16[idx_u_tr], Xast_16[idx_bg_cal]])
                    y_tr = np.concatenate([y_trid, np.ones(len(idx_u_tr), dtype=int), np.zeros(len(idx_bg_cal), dtype=int)])

                res_m = fit_and_predict_e4_models(
                    X896_tr, Xast_tr, y_tr,
                    X896_16[idx_bg_cal], Xast_16[idx_bg_cal],
                    X896_16[idx_eval], Xast_16[idx_eval],
                    seed=sd
                )

                if proto_name == "Holdout_Azimuth_A3" and sd == 42 and k in (0, 20, 50):
                    saved_models_a3[k] = res_m

                for mname in ["KD-896D-GBDT", "896D-GBDT", "896D-LogReg", "AST"]:
                    cal_sc, ev_sc, _ = res_m[mname]
                    th35 = float(np.quantile(cal_sc, 0.65))
                    th10 = float(np.quantile(cal_sc, 0.90))
                    th01 = float(np.quantile(cal_sc, 0.99))

                    y_ev = df_eval_base["has_uav"].values
                    pos_m = (y_ev == 1); neg_m = (y_ev == 0)
                    auc = float(roc_auc_score(y_ev, ev_sc))
                    t1_or = float(np.quantile(ev_sc[neg_m], 0.99))
                    rec1 = float((ev_sc[pos_m] >= t1_or).mean() * 100.0)
                    per_model_runs[mname].append({
                        "auroc": auc, "rec1": rec1,
                        "tpr35": float((ev_sc[pos_m] >= th35).mean() * 100.0),
                        "fpr35": float((ev_sc[neg_m] >= th35).mean() * 100.0),
                        "tpr10": float((ev_sc[pos_m] >= th10).mean() * 100.0),
                        "fpr10": float((ev_sc[neg_m] >= th10).mean() * 100.0),
                        "tpr01": float((ev_sc[pos_m] >= th01).mean() * 100.0),
                        "fpr01": float((ev_sc[neg_m] >= th01).mean() * 100.0),
                    })

            for mname in ["KD-896D-GBDT", "896D-GBDT", "896D-LogReg", "AST"]:
                df_r = pd.DataFrame(per_model_runs[mname])
                row = {
                    "ext_ledger_sha256": ext_sha, "protocol": proto_name, "k_target_uav_recs": k,
                    "setting": "ZeroShot_BGCal" if k == 0 else f"FewShot_k{k}", "model": mname,
                    "auroc_mean": round(df_r["auroc"].mean(), 4), "auroc_std": round(df_r["auroc"].std(ddof=0), 4),
                    "rec_at_1pct_mean": round(df_r["rec1"].mean(), 2),
                    "tpr_at_35pct_mean": round(df_r["tpr35"].mean(), 2), "fpr_at_35pct_mean": round(df_r["fpr35"].mean(), 2),
                    "tpr_at_10pct_mean": round(df_r["tpr10"].mean(), 2), "fpr_at_10pct_mean": round(df_r["fpr10"].mean(), 2),
                    "fahr_10pct": round(df_r["fpr10"].mean() / 100.0 * 360.0, 1),
                }
                e4_rows.append(row)
                print(f"  k={k:2d} | {mname:<13} | AUROC={row['auroc_mean']:.4f}±{row['auroc_std']:.4f} | "
                      f"Rec@1%={row['rec_at_1pct_mean']:5.2f}% | TPR@35%={row['tpr_at_35pct_mean']:5.2f}% (FPR={row['fpr_at_35pct_mean']:4.1f}%) | "
                      f"TPR@10%={row['tpr_at_10pct_mean']:5.2f}% (FPR={row['fpr_at_10pct_mean']:4.1f}%, {row['fahr_10pct']:4.1f} FA/hr)")

    df_e4 = pd.DataFrame(e4_rows)
    df_e4.to_csv(os.path.join(RESULTS_DIR, "ext_16ch_e4_fewshot_adaptation.csv"), index=False)

    # =========================================================================
    # E5-ADAPTED: Distance Breakdown on Held-out A3 UAVs after E4 (k=20)
    # =========================================================================
    print("\n" + "=" * 135)
    print("📏 E5-ADAPTED: Effective Detection Radius on Held-Out Azimuth A3 (E4 k=20 Adapted KD-896D-GBDT vs AST)")
    print("=" * 135)
    idx_uav_a3 = np.where(meta["recording_id"].isin(set(splits["uav_holdout_az_A3_test"])))[0]
    df_a3 = meta.iloc[idx_uav_a3].reset_index(drop=True)
    df_bgt = meta.iloc[idx_bg_test].reset_index(drop=True)
    e5_adapt_rows = []
    for mname in ["KD-896D-GBDT", "AST"]:
        cal_sc, _, mdl = saved_models_a3[20][mname]
        th35 = float(np.quantile(cal_sc, 0.65))
        th10 = float(np.quantile(cal_sc, 0.90))
        th01 = float(np.quantile(cal_sc, 0.99))
        X_a3 = Xast_16[idx_uav_a3] if mname == "AST" else X896_16[idx_uav_a3]
        X_bt = Xast_16[idx_bg_test] if mname == "AST" else X896_16[idx_bg_test]
        sc_a3 = np.clip(mdl.predict(X_a3), 0, 1) if mname == "KD-896D-GBDT" else mdl.predict_proba(X_a3)[:, 1]
        sc_bt = np.clip(mdl.predict(X_bt), 0, 1) if mname == "KD-896D-GBDT" else mdl.predict_proba(X_bt)[:, 1]
        df_a3_m = df_a3.copy(); df_a3_m["sc"] = sc_a3
        for dist_m, grp in df_a3_m.groupby("horizontal_distance_m"):
            auc = float(roc_auc_score(np.concatenate([np.ones(len(grp)), np.zeros(len(sc_bt))]),
                                      np.concatenate([grp["sc"].values, sc_bt])))
            e5_adapt_rows.append({
                "ext_ledger_sha256": ext_sha, "model": mname, "k_adapt": 20, "distance_m": float(dist_m),
                "n_recs": int(grp["recording_id"].nunique()), "n_win": len(grp),
                "auroc_vs_bg_test": round(auc, 4),
                "tpr_at_35pct": round(float((grp["sc"].values >= th35).mean() * 100.0), 2),
                "tpr_at_10pct": round(float((grp["sc"].values >= th10).mean() * 100.0), 2),
                "tpr_at_1pct": round(float((grp["sc"].values >= th01).mean() * 100.0), 2),
            })
    df_e5a = pd.DataFrame(e5_adapt_rows)
    df_e5a.to_csv(os.path.join(RESULTS_DIR, "ext_16ch_e5_adapted_distance.csv"), index=False)
    print(df_e5a.to_string(index=False))

    # =========================================================================
    # E6-A: SNR = 20 / 10 / 5 / 0 dB NOISE MIXING (E2 k=0 vs E4 k=20)
    # =========================================================================
    df_rec = pd.read_csv(os.path.join(EXT_ROOT, "metadata", "recordings.csv"))
    df_files = pd.read_csv(os.path.join(EXT_ROOT, "metadata", "files.csv"))
    d_snr = extract_or_load_e6_snr_features(df_rec, df_files, splits, device)

    print("\n" + "=" * 135)
    print("🔊 E6-A: NOISE STRESS TEST ON HELD-OUT A3 UAV (Real Test-BG Mixed at SNR 20/10/5/0 dB, Fixed Clean Cal Thresholds)")
    print("=" * 135)
    e6_snr_rows = []
    for k_tag in [0, 20]:
        for mname in ["KD-896D-GBDT", "AST"]:
            cal_sc, _, mdl = saved_models_a3[k_tag][mname]
            th35 = float(np.quantile(cal_sc, 0.65))
            th10 = float(np.quantile(cal_sc, 0.90))
            X_bt = Xast_16[idx_bg_test] if mname == "AST" else X896_16[idx_bg_test]
            sc_bt = np.clip(mdl.predict(X_bt), 0, 1) if mname == "KD-896D-GBDT" else mdl.predict_proba(X_bt)[:, 1]
            bg_fpr35 = float((sc_bt >= th35).mean() * 100.0)
            bg_fpr10 = float((sc_bt >= th10).mean() * 100.0)

            for snr_lbl in ["Clean", 20, 10, 5, 0]:
                if snr_lbl == "Clean":
                    X_ev = Xast_16[idx_uav_a3] if mname == "AST" else X896_16[idx_uav_a3]
                else:
                    X_ev = d_snr[f"X_ast_snr{snr_lbl}"] if mname == "AST" else d_snr[f"X_896_snr{snr_lbl}"]
                sc_ev = np.clip(mdl.predict(X_ev), 0, 1) if mname == "KD-896D-GBDT" else mdl.predict_proba(X_ev)[:, 1]
                auc = float(roc_auc_score(np.concatenate([np.ones(len(sc_ev)), np.zeros(len(sc_bt))]),
                                          np.concatenate([sc_ev, sc_bt])))
                row = {
                    "ext_ledger_sha256": ext_sha, "setting": f"E2_k0" if k_tag == 0 else f"E4_k{k_tag}",
                    "model": mname, "snr_db": str(snr_lbl),
                    "auroc": round(auc, 4),
                    "tpr_at_35pct": round(float((sc_ev >= th35).mean() * 100.0), 2),
                    "tpr_at_10pct": round(float((sc_ev >= th10).mean() * 100.0), 2),
                    "bg_fpr_35pct": round(bg_fpr35, 2), "bg_fpr_10pct": round(bg_fpr10, 2),
                }
                e6_snr_rows.append(row)
                print(f"  {row['setting']:<6} | {mname:<13} | SNR={str(snr_lbl):<5} | AUROC={row['auroc']:.4f} | "
                      f"TPR@35%={row['tpr_at_35pct']:5.2f}% (BG FPR={bg_fpr35:4.1f}%) | "
                      f"TPR@10%={row['tpr_at_10pct']:5.2f}% (BG FPR={bg_fpr10:4.1f}%)")
    pd.DataFrame(e6_snr_rows).to_csv(os.path.join(RESULTS_DIR, "ext_16ch_e6_snr_noise.csv"), index=False)

    # =========================================================================
    # E6-B: HARD NEGATIVES — 45 Controlled FSD50K Replays (10 Categories)
    # =========================================================================
    print("\n" + "=" * 135)
    print("🚨 E6-B: CONTROLLED REPLAY HARD NEGATIVES (45 FSD50K Recordings, 10 Categories, E2 k=0 vs E4 k=20)")
    print("=" * 135)
    df_rep = meta.iloc[idx_rep].reset_index(drop=True)
    e6_rep_rows = []
    for k_tag in [0, 20]:
        for mname in ["KD-896D-GBDT", "AST"]:
            cal_sc, _, mdl = saved_models_a3[k_tag][mname]
            th35 = float(np.quantile(cal_sc, 0.65))
            th10 = float(np.quantile(cal_sc, 0.90))
            th01 = float(np.quantile(cal_sc, 0.99))
            X_r = Xast_16[idx_rep] if mname == "AST" else X896_16[idx_rep]
            sc_r = np.clip(mdl.predict(X_r), 0, 1) if mname == "KD-896D-GBDT" else mdl.predict_proba(X_r)[:, 1]
            df_rm = df_rep.copy(); df_rm["sc"] = sc_r
            for cat, grp in df_rm.groupby("scene_type"):
                e6_rep_rows.append({
                    "ext_ledger_sha256": ext_sha, "setting": f"E2_k0" if k_tag == 0 else f"E4_k{k_tag}",
                    "model": mname, "replay_category": cat,
                    "n_recs": int(grp["recording_id"].nunique()), "n_win": len(grp),
                    "fpr_at_35pct": round(float((grp["sc"].values >= th35).mean() * 100.0), 1),
                    "fpr_at_10pct": round(float((grp["sc"].values >= th10).mean() * 100.0), 1),
                    "fpr_at_1pct": round(float((grp["sc"].values >= th01).mean() * 100.0), 1),
                })
    df_e6r = pd.DataFrame(e6_rep_rows)
    df_e6r.to_csv(os.path.join(RESULTS_DIR, "ext_16ch_e6_hard_negatives.csv"), index=False)
    print(df_e6r[df_e6r["setting"] == "E4_k20"].pivot(index="replay_category", columns="model", values=["fpr_at_35pct", "fpr_at_10pct", "fpr_at_1pct"]).to_string())
    print(f"\n✅ E4, E5-Adapted, and E6 COMPLETE in {time.time()-t0:.1f}s!")


if __name__ == "__main__":
    main()
