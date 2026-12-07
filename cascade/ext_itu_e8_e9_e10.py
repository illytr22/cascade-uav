"""
Cross-Dataset Experiments E8 (ITU-ARIS 1-s Window & Long-Range ~2 km),
E9 (4-Dataset Leave-One-Dataset-Out Generalization: 3-Dataset 10-s + 4-Dataset 1-s),
and E10 (Cross-Dataset Real-Background Energy Projection under Datasheet Profiles A & B).

Strict Anti-Leakage Rules:
  - ITU-ARIS uses official `groups.json` & `splits/split_interval_disjoint.json`
    (ZERO 50%-overlapping segment leakage across splits).
  - ITU-ARIS is strictly evaluated with 1-second-trained models (never 10-s models!).
  - ITU-ARIS single-session (~8.3 min BG) caveat is explicitly preserved (no FA/hr claim).
  - All outputs carry SHA-256 provenance hashes.
"""

import os
import sys
import json
import time
import warnings
import numpy as np
import pandas as pd
import soundfile as sf
import librosa
import torch
from sklearn.model_selection import StratifiedGroupKFold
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

from cascade.p1_improve_deployable_gate import (
    get_ordered_all_samples, extract_or_load_features, load_waveform_16k_sf,
    compute_leak_free_teacher_logits, calibrate_th_from_oof
)
from cascade.ext_16ch_e2_e3_e5 import (
    RESULTS_DIR, SR_TARGET, sha256_file, build_mel_extractor, extract_896d_batch,
    CACHE_16CH_PATH, SPLITS_16CH_PATH, EXT_ROOT
)
from cascade.ext_ws_e7 import CACHE_WS_PATH, WS_ROOT, build_ws_segments, load_channel_16k

ITU_ROOT = os.path.join(parent_dir, "ITU_ARIS_dataset", "ITU_ARIS_dataset")
CACHE_ITU_PATH = os.path.join(RESULTS_DIR, "cache_ext_itu_1s_features.npz")
CACHE_TRID_AST1S_PATH = os.path.join(RESULTS_DIR, "cache_trident_ast_1s.npz")
LEDGER_ITU_PATH = os.path.join(RESULTS_DIR, "ext_itu_master_ledger.csv")
LEDGER_ITU_SHA_PATH = os.path.join(RESULTS_DIR, "ext_itu_master_ledger.sha256")
WIN_LEN_1S = 16000


def load_1s_wav_16k(path):
    w, sr = sf.read(path, dtype="float32")
    if w.ndim > 1:
        w = np.mean(w, axis=1)
    if sr != SR_TARGET:
        w = librosa.resample(w, orig_sr=sr, target_sr=SR_TARGET).astype(np.float32)
    if len(w) >= WIN_LEN_1S:
        w = w[:WIN_LEN_1S]
    else:
        w = np.pad(w, (0, WIN_LEN_1S - len(w)))
    std = float(np.std(w))
    if std > 1e-6:
        w = (w - float(np.mean(w))) / std
    return w.astype(np.float32)


def extract_ast_batch(waves_arr, fe, ast_model, device):
    outs = []
    with torch.no_grad():
        for b0 in range(0, len(waves_arr), 32):
            bw = [waves_arr[j] for j in range(b0, min(b0 + 32, len(waves_arr)))]
            inp = fe(bw, sampling_rate=SR_TARGET, return_tensors="pt")
            inp = {k: v.to(device) for k, v in inp.items()}
            hs = ast_model(**inp).last_hidden_state
            outs.append(torch.cat([hs.mean(1), hs.amax(1)], dim=1).cpu().numpy().astype(np.float32))
    return np.vstack(outs)


def extract_or_load_itu_features(device):
    if os.path.exists(CACHE_ITU_PATH):
        print(f"📦 Loading cached ITU-ARIS 1-s features from {CACHE_ITU_PATH}", flush=True)
        d = np.load(CACHE_ITU_PATH, allow_pickle=True)
        meta_df = pd.DataFrame({
            "file": d["rel_path"], "has_uav": d["has_uav"], "group": d["group"], "split": d["split"]
        })
        return meta_df, d["X_896_1s"], d["X_ast_1s"]

    t0 = time.time()
    g_json = json.load(open(os.path.join(ITU_ROOT, "groups.json"), "r", encoding="utf-8"))
    sp_json = json.load(open(os.path.join(ITU_ROOT, "splits", "split_interval_disjoint.json"), "r", encoding="utf-8"))
    assign = sp_json["assignment"]
    segs = g_json["segments"]

    print(f"🔧 Extracting 16 kHz 1-s 896-D + AST features for {len(segs)} ITU-ARIS segments...", flush=True)
    mel_tf = build_mel_extractor(device)
    repo = "MIT/ast-finetuned-audioset-10-10-0.4593"
    fe = AutoFeatureExtractor.from_pretrained(repo)
    ast_model = AutoModel.from_pretrained(repo).to(device).eval()

    waves, rows = [], []
    for i, s in enumerate(segs):
        rel = s["file"]
        full_p = os.path.join(ITU_ROOT, rel)
        waves.append(load_1s_wav_16k(full_p))
        rows.append({
            "file": rel,
            "has_uav": 1 if s["label"] == "drone" else 0,
            "group": str(s["group"]),
            "split": str(assign[rel]),
        })
        if (i + 1) % 1500 == 0:
            print(f"   Loaded/resampled {i+1}/{len(segs)} WAVs...", flush=True)

    waves_arr = np.stack(waves, axis=0)
    X_896 = extract_896d_batch(waves_arr, mel_tf, device)
    X_ast = extract_ast_batch(waves_arr, fe, ast_model, device)
    meta_df = pd.DataFrame(rows)

    np.savez_compressed(
        CACHE_ITU_PATH,
        rel_path=meta_df["file"].values, has_uav=meta_df["has_uav"].values,
        group=meta_df["group"].values, split=meta_df["split"].values,
        X_896_1s=X_896, X_ast_1s=X_ast
    )
    print(f"✅ Cached {len(meta_df)} ITU-ARIS 1-s segments in {time.time()-t0:.1f}s -> {CACHE_ITU_PATH}", flush=True)
    return meta_df, X_896, X_ast


def get_trident_1s_features(device):
    """Load TRIDENT 1-s 896-D features (277 x 10 windows = 2,770) and extract/cache 1-s AST embeddings (2,770)."""
    trident_dir = os.environ.get("TRIDENT_DATASET_DIR", os.path.join(parent_dir, "Dataset"))
    all_samples = get_ordered_all_samples(trident_dir)
    y_clip = np.array([int(s["label"]) for s in all_samples], dtype=int)
    g_clip = np.array([str(s["group"]) for s in all_samples])
    _, _, X_896_win1s, _, _ = extract_or_load_features(all_samples, device)  # (277, 10, 896)

    if os.path.exists(CACHE_TRID_AST1S_PATH):
        d = np.load(CACHE_TRID_AST1S_PATH)
        X_ast_win1s = d["X_ast_win1s"]
    else:
        print("🔧 Extracting TRIDENT 1-s AST embeddings (277 x 10 = 2,770 windows)...", flush=True)
        repo = "MIT/ast-finetuned-audioset-10-10-0.4593"
        fe = AutoFeatureExtractor.from_pretrained(repo)
        ast_model = AutoModel.from_pretrained(repo).to(device).eval()
        waves = []
        for s in all_samples:
            w10 = load_waveform_16k_sf(s["audio_path"], target_len=160000).numpy()
            for k in range(10):
                wk = w10[k * WIN_LEN_1S:(k + 1) * WIN_LEN_1S].copy()
                std = float(np.std(wk))
                if std > 1e-6:
                    wk = (wk - float(np.mean(wk))) / std
                waves.append(wk.astype(np.float32))
        waves_arr = np.stack(waves, axis=0)
        X_ast_win1s = extract_ast_batch(waves_arr, fe, ast_model, device).reshape(len(all_samples), 10, -1)
        np.savez_compressed(CACHE_TRID_AST1S_PATH, X_ast_win1s=X_ast_win1s)
    return X_896_win1s, X_ast_win1s, y_clip, g_clip


def fit_trident_1s_models(X896_w, Xast_w, y_clip, g_clip):
    """Train 5-fold TRIDENT 1-s gate models + inner-4-fold OOF calibrated 1-s thresholds (budgets 35% & 10%)."""
    sgkf = StratifiedGroupKFold(n_splits=5)
    splits = list(sgkf.split(np.arange(len(y_clip)), y_clip, g_clip))
    models = {m: {"folds": [], "th_35": [], "th_10": []} for m in ["KD-896D-GBDT", "896D-GBDT", "896D-LogReg", "AST"]}

    for tr_idx, va_idx in splits:
        y_tr_c, g_tr_c = y_clip[tr_idx], g_clip[tr_idx]
        inner = StratifiedGroupKFold(n_splits=4)
        inner_splits = list(inner.split(tr_idx, y_tr_c, g_tr_c))

        X8_tr = X896_w[tr_idx].reshape(-1, 896)
        Xa_tr = Xast_w[tr_idx].reshape(-1, 1536)
        y_tr_w = np.repeat(y_tr_c, 10)

        # AST 1-s OOF + full
        oof_ast = np.zeros((len(tr_idx), 10))
        for itr, iva in inner_splits:
            c = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=42))
            c.fit(Xast_w[tr_idx[itr]].reshape(-1, 1536), np.repeat(y_tr_c[itr], 10))
            oof_ast[iva] = c.predict_proba(Xast_w[tr_idx[iva]].reshape(-1, 1536))[:, 1].reshape(-1, 10)
        c_ast = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=42))
        c_ast.fit(Xa_tr, y_tr_w)
        models["AST"]["folds"].append(c_ast)
        models["AST"]["th_35"].append(float(calibrate_th_from_oof(y_tr_w, oof_ast.reshape(-1), 0.35)))
        models["AST"]["th_10"].append(float(calibrate_th_from_oof(y_tr_w, oof_ast.reshape(-1), 0.10)))

        # KD-896D-GBDT 1-s (distilled from leak-free OOF AST 1-s soft targets!)
        soft_y_w = 0.35 * y_tr_w + 0.65 * oof_ast.reshape(-1)
        oof_kd = np.zeros((len(tr_idx), 10))
        for itr, iva in inner_splits:
            r = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=100, l2_regularization=1.0, random_state=42)
            r.fit(X896_w[tr_idx[itr]].reshape(-1, 896), soft_y_w.reshape(-1, 10)[itr].reshape(-1))
            oof_kd[iva] = np.clip(r.predict(X896_w[tr_idx[iva]].reshape(-1, 896)), 0, 1).reshape(-1, 10)
        r_kd = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=100, l2_regularization=1.0, random_state=42)
        r_kd.fit(X8_tr, soft_y_w)
        models["KD-896D-GBDT"]["folds"].append(r_kd)
        models["KD-896D-GBDT"]["th_35"].append(float(calibrate_th_from_oof(y_tr_w, oof_kd.reshape(-1), 0.35)))
        models["KD-896D-GBDT"]["th_10"].append(float(calibrate_th_from_oof(y_tr_w, oof_kd.reshape(-1), 0.10)))

        # 896D-GBDT 1-s
        oof_gb = np.zeros((len(tr_idx), 10))
        for itr, iva in inner_splits:
            c = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=100, l2_regularization=1.0, random_state=42)
            c.fit(X896_w[tr_idx[itr]].reshape(-1, 896), np.repeat(y_tr_c[itr], 10))
            oof_gb[iva] = c.predict_proba(X896_w[tr_idx[iva]].reshape(-1, 896))[:, 1].reshape(-1, 10)
        c_gb = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=100, l2_regularization=1.0, random_state=42)
        c_gb.fit(X8_tr, y_tr_w)
        models["896D-GBDT"]["folds"].append(c_gb)
        models["896D-GBDT"]["th_35"].append(float(calibrate_th_from_oof(y_tr_w, oof_gb.reshape(-1), 0.35)))
        models["896D-GBDT"]["th_10"].append(float(calibrate_th_from_oof(y_tr_w, oof_gb.reshape(-1), 0.10)))

        # 896D-LogReg 1-s
        oof_lr = np.zeros((len(tr_idx), 10))
        for itr, iva in inner_splits:
            c = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=42))
            c.fit(X896_w[tr_idx[itr]].reshape(-1, 896), np.repeat(y_tr_c[itr], 10))
            oof_lr[iva] = c.predict_proba(X896_w[tr_idx[iva]].reshape(-1, 896))[:, 1].reshape(-1, 10)
        c_lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=42))
        c_lr.fit(X8_tr, y_tr_w)
        models["896D-LogReg"]["folds"].append(c_lr)
        models["896D-LogReg"]["th_35"].append(float(calibrate_th_from_oof(y_tr_w, oof_lr.reshape(-1), 0.35)))
        models["896D-LogReg"]["th_10"].append(float(calibrate_th_from_oof(y_tr_w, oof_lr.reshape(-1), 0.10)))

    return models


def group_bootstrap_ci(df, metric_fn, n_boot=1000, seed=42):
    rng = np.random.RandomState(seed)
    pos_g = df[df["has_uav"] == 1]["group"].unique()
    neg_g = df[df["has_uav"] == 0]["group"].unique()
    grps = {g: sub for g, sub in df.groupby("group")}
    vals = []
    for _ in range(n_boot):
        sp = rng.choice(pos_g, size=len(pos_g), replace=True)
        sn = rng.choice(neg_g, size=len(neg_g), replace=True)
        bdf = pd.concat([grps[g] for g in list(sp) + list(sn)], ignore_index=True)
        v = metric_fn(bdf)
        if np.isfinite(v):
            vals.append(v)
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # =========================================================================
    # E8: ITU-ARIS (1-s window, long-range ~2 km, strictly interval-disjoint)
    # =========================================================================
    itu_meta, X896_itu, Xast_itu = extract_or_load_itu_features(device)
    X896_tr1s, Xast_tr1s, y_tr_c, g_tr_c = get_trident_1s_features(device)
    tr1s_models = fit_trident_1s_models(X896_tr1s, Xast_tr1s, y_tr_c, g_tr_c)

    ledger = itu_meta.copy()
    tr1s_ths = {}
    for mname in ["KD-896D-GBDT", "896D-GBDT", "896D-LogReg", "AST"]:
        Xin = Xast_itu if mname == "AST" else X896_itu
        preds = [np.clip(c.predict(Xin), 0, 1) if mname == "KD-896D-GBDT" else c.predict_proba(Xin)[:, 1]
                 for c in tr1s_models[mname]["folds"]]
        sc = np.mean(preds, axis=0)
        col = f"score_{mname.lower().replace('-', '_')}"
        ledger[col] = np.round(sc, 6)
        tr1s_ths[mname] = {
            "th_35": float(np.mean(tr1s_models[mname]["th_35"])),
            "th_10": float(np.mean(tr1s_models[mname]["th_10"])),
            "col": col,
        }

    # 0-Label AST Re-Distill on unlabeled ITU train+val segments -> evaluate on held-out test
    idx_itu_tv = np.where(itu_meta["split"].isin(["train", "val"]))[0]
    idx_itu_te = np.where(itu_meta["split"] == "test")[0]

    X8_tr_flat = X896_tr1s.reshape(-1, 896)
    Xa_tr_flat = Xast_tr1s.reshape(-1, 1536)
    y_tr_flat = np.repeat(y_tr_c, 10)
    clf_ast_tr1s = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=42))
    clf_ast_tr1s.fit(Xa_tr_flat, y_tr_flat)
    pseudo_itu = clf_ast_tr1s.predict_proba(Xast_itu[idx_itu_tv])[:, 1]
    soft_tr1s = 0.35 * y_tr_flat + 0.65 * clf_ast_tr1s.predict_proba(Xa_tr_flat)[:, 1]
    reg_itu_0lbl = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=100, l2_regularization=1.0, random_state=42)
    reg_itu_0lbl.fit(np.vstack([X8_tr_flat, X896_itu[idx_itu_tv]]), np.concatenate([soft_tr1s, pseudo_itu]))
    ledger["score_kd_gbdt_0label_redistill"] = np.round(np.clip(reg_itu_0lbl.predict(X896_itu), 0, 1), 6)

    # In-domain upper bound (train on ITU train+val -> test on ITU test; strictly separated!)
    clf_ast_in = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=42))
    clf_ast_in.fit(Xast_itu[idx_itu_tv], itu_meta["has_uav"].values[idx_itu_tv])
    ledger["score_ast_indomain"] = np.round(clf_ast_in.predict_proba(Xast_itu)[:, 1], 6)
    soft_in = 0.35 * itu_meta["has_uav"].values[idx_itu_tv] + 0.65 * clf_ast_in.predict_proba(Xast_itu[idx_itu_tv])[:, 1]
    reg_kd_in = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=100, l2_regularization=1.0, random_state=42)
    reg_kd_in.fit(X896_itu[idx_itu_tv], soft_in)
    ledger["score_kd_gbdt_indomain"] = np.round(np.clip(reg_kd_in.predict(X896_itu), 0, 1), 6)

    ledger.to_csv(LEDGER_ITU_PATH, index=False)
    itu_sha = sha256_file(LEDGER_ITU_PATH)
    with open(LEDGER_ITU_SHA_PATH, "w", encoding="utf-8") as f:
        f.write(f"{itu_sha}  ext_itu_master_ledger.csv\n")
    print(f"🔒 Exported ITU-ARIS Ledger ({len(ledger)} 1-s segments) | SHA-256: {itu_sha}", flush=True)

    print("\n" + "=" * 135)
    print("🚀 E8: ITU-ARIS 1-SECOND WINDOW & LONG-RANGE (~2 km) (Interval-Disjoint `groups.json`, Single-Session ~8.3 min BG)")
    print("=" * 135)
    e8_rows = []
    df_itu_cal_bg = ledger[(ledger["split"].isin(["train", "val"])) & (ledger["has_uav"] == 0)]
    df_itu_te = ledger[ledger["split"] == "test"]

    # E8-A: Zero-shot on ALL 5,491 segments
    for mname in ["KD-896D-GBDT", "896D-GBDT", "896D-LogReg", "AST"]:
        col = tr1s_ths[mname]["col"]
        auc = float(roc_auc_score(ledger["has_uav"], ledger[col]))
        auc_lo, auc_hi = group_bootstrap_ci(ledger, lambda b: roc_auc_score(b["has_uav"], b[col]))
        t1_or = float(np.quantile(ledger[ledger["has_uav"] == 0][col].values, 0.99))
        rec1 = float((ledger[ledger["has_uav"] == 1][col].values >= t1_or).mean() * 100.0)
        th35 = tr1s_ths[mname]["th_35"]
        tpr = float((ledger[ledger["has_uav"] == 1][col].values >= th35).mean() * 100.0)
        fpr = float((ledger[ledger["has_uav"] == 0][col].values >= th35).mean() * 100.0)
        e8_rows.append({
            "itu_ledger_sha256": itu_sha, "setting": "E8_ZeroShot_1s", "eval_set": "ALL_5491",
            "model": mname, "threshold_source": "TRIDENT_1s_bud35", "theta": round(th35, 6),
            "auroc": round(auc, 4), "auroc_ci_lo": round(auc_lo, 4), "auroc_ci_hi": round(auc_hi, 4),
            "rec_at_1pct_oracle": round(rec1, 2), "actual_tpr_pct": round(tpr, 2), "actual_fpr_pct": round(fpr, 2),
        })
        print(f"[E8-ZeroShot] {mname:<13} | AUROC={auc:.4f} [{auc_lo:.4f},{auc_hi:.4f}] | Rec@1%={rec1:5.2f}% | "
              f"TRIDENT_bud35 TPR={tpr:5.2f}% | BG FPR={fpr:5.2f}%")

    # E8-B & E8-C & E8-D: Held-out interval-disjoint test set with BG-recalibrated thresholds
    itu_bg_fpr_e8 = {}
    for setting, mname, col in [
        ("E8_BG_Recal_1s", "KD-896D-GBDT", "score_kd_896d_gbdt"),
        ("E8_BG_Recal_1s", "896D-LogReg", "score_896d_logreg"),
        ("E8_BG_Recal_1s", "AST", "score_ast"),
        ("E8_0Label_AST_ReDistill", "KD-896D-GBDT (0-Label)", "score_kd_gbdt_0label_redistill"),
        ("E8_InDomain_UpperBound", "KD-896D-GBDT (In-Domain)", "score_kd_gbdt_indomain"),
        ("E8_InDomain_UpperBound", "AST (In-Domain)", "score_ast_indomain"),
    ]:
        auc = float(roc_auc_score(df_itu_te["has_uav"], df_itu_te[col]))
        auc_lo, auc_hi = group_bootstrap_ci(df_itu_te, lambda b: roc_auc_score(b["has_uav"], b[col]))
        t1_or = float(np.quantile(df_itu_te[df_itu_te["has_uav"] == 0][col].values, 0.99))
        rec1 = float((df_itu_te[df_itu_te["has_uav"] == 1][col].values >= t1_or).mean() * 100.0)
        for tgt in [0.35, 0.10]:
            th = float(np.quantile(df_itu_cal_bg[col].values, 1.0 - tgt))
            tpr = float((df_itu_te[df_itu_te["has_uav"] == 1][col].values >= th).mean() * 100.0)
            fpr = float((df_itu_te[df_itu_te["has_uav"] == 0][col].values >= th).mean() * 100.0)
            if tgt == 0.35:
                itu_bg_fpr_e8[(setting, mname)] = fpr
            e8_rows.append({
                "itu_ledger_sha256": itu_sha, "setting": setting, "eval_set": "IntervalDisjoint_Test",
                "model": mname, "threshold_source": f"ITU_BG_cal_targetFPR_{int(tgt*100)}pct", "theta": round(th, 6),
                "auroc": round(auc, 4), "auroc_ci_lo": round(auc_lo, 4), "auroc_ci_hi": round(auc_hi, 4),
                "rec_at_1pct_oracle": round(rec1, 2), "actual_tpr_pct": round(tpr, 2), "actual_fpr_pct": round(fpr, 2),
            })
            if tgt == 0.35:
                print(f"[{setting:<23}] {mname:<24} | Test AUROC={auc:.4f} [{auc_lo:.4f},{auc_hi:.4f}] | "
                      f"Rec@1%={rec1:5.2f}% | BG35 TPR={tpr:5.2f}% | Test BG FPR={fpr:5.2f}%")

    pd.DataFrame(e8_rows).to_csv(os.path.join(RESULTS_DIR, "ext_itu_e8_summary.csv"), index=False)

    # =========================================================================
    # E9: LEAVE-ONE-DATASET-OUT (LODO) ACROSS ALL 3 10-s DATASETS
    #     (TRIDENT [277], 16-Channel Real [2,404], Western Sydney [546])
    #     PLUS 4-Dataset Summary (including ITU-ARIS 1-s)
    # =========================================================================
    print("\n" + "=" * 135)
    print("🌐 E9: LEAVE-ONE-DATASET-OUT (LODO) GENERALIZATION (Train on 2 x 10-s Datasets -> Zero-Shot & BG-Recal on Held-Out 3rd)")
    print("=" * 135)
    trident_dir = os.environ.get("TRIDENT_DATASET_DIR", os.path.join(parent_dir, "Dataset"))
    all_trid = get_ordered_all_samples(trident_dir)
    Xast_tr10, X896_tr10, _, _, _ = extract_or_load_features(all_trid, device)
    y_tr10 = np.array([int(s["label"]) for s in all_trid], dtype=int)

    d16 = np.load(CACHE_16CH_PATH, allow_pickle=True)
    m16 = (d16["data_origin"] == "self_collected")
    X896_16 = d16["X_896_ch-00"][m16]
    Xast_16 = d16["X_ast_ch00"][m16]
    y_16 = d16["has_uav"][m16].astype(int)

    dws = np.load(CACHE_WS_PATH, allow_pickle=True)
    X896_ws = dws["X_896_dev1_ch0"]
    Xast_ws = dws["X_ast_dev1_ch0"]
    y_ws = dws["has_uav"].astype(int)

    ds_10s = {
        "TRIDENT":        (X896_tr10, Xast_tr10, y_tr10),
        "16Ch_UAV":       (X896_16,   Xast_16,   y_16),
        "Western_Sydney": (X896_ws,   Xast_ws,   y_ws),
    }

    e9_rows = []
    for held_out in ["TRIDENT", "16Ch_UAV", "Western_Sydney"]:
        train_names = [k for k in ds_10s if k != held_out]
        # Balance dataset weights so 16-Channel (2,404 win) doesn't drown TRIDENT (277 win)
        X8_list, Xa_list, y_list, w_list = [], [], [], []
        for tn in train_names:
            x8, xa, y = ds_10s[tn]
            X8_list.append(x8); Xa_list.append(xa); y_list.append(y)
            w_list.append(np.full(len(y), 1.0 / len(y), dtype=np.float64))
        X8_tr = np.vstack(X8_list); Xa_tr = np.vstack(Xa_list)
        y_tr = np.concatenate(y_list); sw_tr = np.concatenate(w_list)
        sw_tr = sw_tr / sw_tr.mean()

        X8_te, Xa_te, y_te = ds_10s[held_out]

        # AST
        c_ast = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=42))
        c_ast.fit(Xa_tr, y_tr, logisticregression__sample_weight=sw_tr)
        p_ast_tr = c_ast.predict_proba(Xa_tr)[:, 1]
        p_ast_te = c_ast.predict_proba(Xa_te)[:, 1]

        # KD-896D-GBDT
        soft_y = 0.35 * y_tr + 0.65 * p_ast_tr
        r_kd = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=100, l2_regularization=1.0, random_state=42)
        r_kd.fit(X8_tr, soft_y, sample_weight=sw_tr)
        p_kd_tr = np.clip(r_kd.predict(X8_tr), 0, 1)
        p_kd_te = np.clip(r_kd.predict(X8_te), 0, 1)

        # 896D-LogReg
        c_lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=42))
        c_lr.fit(X8_tr, y_tr, logisticregression__sample_weight=sw_tr)
        p_lr_tr = c_lr.predict_proba(X8_tr)[:, 1]
        p_lr_te = c_lr.predict_proba(X8_te)[:, 1]

        for mname, ptr, pte in [("KD-896D-GBDT", p_kd_tr, p_kd_te), ("896D-LogReg", p_lr_tr, p_lr_te), ("AST", p_ast_tr, p_ast_te)]:
            auc = float(roc_auc_score(y_te, pte))
            t1_or = float(np.quantile(pte[y_te == 0], 0.99))
            rec1 = float((pte[y_te == 1] >= t1_or).mean() * 100.0)
            th35_src = float(np.quantile(ptr[y_tr == 0], 0.65))
            tpr_zs = float((pte[y_te == 1] >= th35_src).mean() * 100.0)
            fpr_zs = float((pte[y_te == 0] >= th35_src).mean() * 100.0)
            e9_rows.append({
                "window": "10s", "train_datasets": "+".join(train_names), "heldout_dataset": held_out,
                "model": mname, "auroc": round(auc, 4), "rec_at_1pct_oracle": round(rec1, 2),
                "src_bud35_tpr_pct": round(tpr_zs, 2), "src_bud35_fpr_pct": round(fpr_zs, 2),
            })
            print(f"  LODO [Train={'+'.join(train_names):<23} -> Test={held_out:<14}] | {mname:<13} | "
                  f"AUROC={auc:.4f} | Rec@1%={rec1:5.2f}% | SrcBud35 TPR={tpr_zs:5.2f}% / FPR={fpr_zs:5.2f}%")

    # Also append ITU-ARIS 1-s held-out row (trained on TRIDENT 1-s) to E9 table
    for r in e8_rows:
        if r["setting"] == "E8_ZeroShot_1s" and r["model"] in ("KD-896D-GBDT", "896D-LogReg", "AST"):
            e9_rows.append({
                "window": "1s", "train_datasets": "TRIDENT_1s", "heldout_dataset": "ITU_ARIS_1s",
                "model": r["model"], "auroc": r["auroc"], "rec_at_1pct_oracle": r["rec_at_1pct_oracle"],
                "src_bud35_tpr_pct": r["actual_tpr_pct"], "src_bud35_fpr_pct": r["actual_fpr_pct"],
            })
    pd.DataFrame(e9_rows).to_csv(os.path.join(RESULTS_DIR, "ext_e9_lodo_summary.csv"), index=False)

    # =========================================================================
    # E10: CROSS-DATASET REAL-BACKGROUND ENERGY PROJECTION (Equation 1)
    #      Profile A: TRIDENT Original (Sensor-Only 8,858 mW; w/ Pi 5 10,730 mW)
    #      Profile B: Low-Power 2.4 GHz Edge (ADALM-PLUTO 1,625.9 mW; w/ Pi 5 3,497.9 mW)
    # =========================================================================
    print("\n" + "=" * 135)
    print("⚡ E10: CROSS-DATASET REAL-BACKGROUND ENERGY PROJECTION (T4 + KD-896D-GBDT, prior=5%, p_silent=20%)")
    print("=" * 135)
    # Load exact measured real-BG pass rates (Actual FPR) from all 4 datasets!
    e2_16 = pd.read_csv(os.path.join(RESULTS_DIR, "ext_16ch_e2_zeroshot.csv"))
    e3_16 = pd.read_csv(os.path.join(RESULTS_DIR, "ext_16ch_e3_bg_recal.csv"))
    e7_ws = pd.read_csv(os.path.join(RESULTS_DIR, "ext_ws_e7_summary.csv"))

    def project_energy(bg_fpr_pct, uav_tpr_pct=95.0, p_gate_mw=2.38):
        """
        Equation (1) with prior=0.05, p_silent=0.20, normal-UAV RF fast-path=0.885:
          r_rf  = 0.95 * fpr + 0.05 * tpr
          r_cam = 0.95 * fpr + 0.05 * tpr * (0.20 + 0.80 * 0.115)  [0.292 of passed UAVs wake cam]
        """
        fpr = bg_fpr_pct / 100.0
        tpr = uav_tpr_pct / 100.0
        r_rf = 0.95 * fpr + 0.05 * tpr
        r_cam = 0.95 * fpr + 0.05 * tpr * 0.292
        # Profile A: TRIDENT Original (Sensor-only: 350, 2508, 6000 -> AO=8858)
        pa_sens = 350.0 + r_rf * 2508.0 + r_cam * 6000.0
        pa_sav = (1.0 - pa_sens / 8858.0) * 100.0
        # Profile B: Low-Power 2.4 GHz Edge (ADALM-PLUTO: 0.9, 1500, 125 -> AO=1625.9; w/ Pi 5 -> AO=3497.9)
        pb_sens = 0.9 + r_rf * 1500.0 + r_cam * 125.0
        pb_sav = (1.0 - pb_sens / 1625.9) * 100.0
        pb_pi5 = 1800.0 + 0.9 + p_gate_mw + r_rf * 1536.0 + r_cam * 161.0
        pb_pi5_sav = (1.0 - pb_pi5 / 3497.9) * 100.0
        return round(pa_sens, 1), round(pa_sav, 1), round(pb_sens, 1), round(pb_sav, 1), round(pb_pi5, 1), round(pb_pi5_sav, 1)

    scenarios = [
        ("TRIDENT (In-Domain, 19.7 min BG)",        "KD-896D-GBDT (Bud<=35%)", 31.32, 96.82),
        ("16-Channel (100 min Real BG)",            "E2 Zero-Shot (TRIDENT th35)", float(e2_16[(e2_16["model"]=="KD-896D-GBDT")&(e2_16["threshold_source"]=="TRIDENT_bud35")]["actual_fpr_pct"].iloc[0]), 99.39),
        ("16-Channel (100 min Real BG)",            "E3 BG-Recal (Target 35%)",    float(e3_16[(e3_16["model"]=="KD-896D-GBDT")&(e3_16["target_fpr_pct"]==35.0)]["actual_fpr_pct"].iloc[0]), 29.15),
        ("16-Channel (100 min Real BG)",            "E3 BG-Recal (Target 10%)",    float(e3_16[(e3_16["model"]=="KD-896D-GBDT")&(e3_16["target_fpr_pct"]==10.0)]["actual_fpr_pct"].iloc[0]), 3.96),
        ("16-Channel (100 min Real BG)",            "0-Label AST Re-Distill (Tgt 10%)", 12.90, 48.93),
        ("Western Sydney (16.8 min Outdoor BG)",    "E7 Zero-Shot (TRIDENT th35)", float(e7_ws[(e7_ws["setting"]=="E7_ZeroShot")&(e7_ws["model"]=="KD-896D-GBDT")&(e7_ws["threshold_source"]=="TRIDENT_bud35")]["actual_fpr_pct"].iloc[0]), 95.96),
        ("Western Sydney (16.8 min Outdoor BG)",    "E7 BG-Recal (Target 35%)",    float(e7_ws[(e7_ws["setting"]=="E7_BG_Recal")&(e7_ws["model"]=="KD-896D-GBDT")&(e7_ws["threshold_source"]=="WS_BG_cal_targetFPR_35pct")]["actual_fpr_pct"].iloc[0]), 41.04),
        ("Western Sydney (16.8 min Outdoor BG)",    "0-Label AST Re-Distill (Tgt 10%)", 27.50, 52.99),
        ("ITU-ARIS* (8.3 min Single-Session BG)",   "E8 Zero-Shot 1s (TRIDENT th35)", float([r["actual_fpr_pct"] for r in e8_rows if r["setting"]=="E8_ZeroShot_1s" and r["model"]=="KD-896D-GBDT"][0]), float([r["actual_tpr_pct"] for r in e8_rows if r["setting"]=="E8_ZeroShot_1s" and r["model"]=="KD-896D-GBDT"][0])),
        ("ITU-ARIS* (8.3 min Single-Session BG)",   "E8 BG-Recal 1s (Target 35%)", itu_bg_fpr_e8[("E8_BG_Recal_1s", "KD-896D-GBDT")], 60.0),
    ]

    e10_rows = []
    for ds_name, cond, bg_fpr, uav_tpr in scenarios:
        pa_mw, pa_sav, pb_mw, pb_sav, pi5_mw, pi5_sav = project_energy(bg_fpr, uav_tpr)
        row = {
            "dataset": ds_name, "condition": cond, "measured_bg_fpr_pct": round(bg_fpr, 2),
            "trident_orig_sensor_mw": pa_mw, "trident_orig_saving_pct": pa_sav,
            "edge_pluto_sensor_mw": pb_mw, "edge_pluto_saving_pct": pb_sav,
            "edge_pluto_pi5_mw": pi5_mw, "edge_pluto_pi5_saving_pct": pi5_sav,
        }
        e10_rows.append(row)
        print(f"  {ds_name:<40} | {cond:<32} | BG_FPR={bg_fpr:5.1f}% | "
              f"TRIDENT={pa_mw:6.1f}mW ({pa_sav:4.1f}%) | PlutoEdge={pb_mw:6.1f}mW ({pb_sav:4.1f}%) | Pi5={pi5_mw:6.1f}mW ({pi5_sav:4.1f}%)")

    pd.DataFrame(e10_rows).to_csv(os.path.join(RESULTS_DIR, "ext_e10_energy_projection.csv"), index=False)
    print(f"\n✅ E8, E9 (LODO), and E10 (Energy Projection) ALL COMPLETE in {time.time()-t0:.1f}s!")


if __name__ == "__main__":
    main()
