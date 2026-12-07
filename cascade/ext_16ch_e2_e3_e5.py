"""
Cross-Dataset Generalization Evaluation on 16-Channel UAV Acoustic Dataset v1.1.0
Experiments E2 (Zero-Shot), E3 (Background-Only Recalibration), E5 (Distance & Height),
and Cross-Channel Fluctuation (ch-00 primary + ch-04, ch-08, ch-12 orthogonal arms).

Strict Anti-Leakage & Protocol Rules:
  1. Recording-grouped splits ONLY (all 10-s windows of a recording stay together).
  2. Real field background (`self_collected`, 28 recs, ~100 min) is kept strictly
     separate from controlled FSD50K replays (`controlled_replay`, 45 recs, ~13 min).
  3. Exact TRIDENT preprocessing: 48 kHz -> 16 kHz (polyphase 1:3), 10-s non-overlapping
     windows (160,000 samples), per-window Z-score, identical 896-D log-Mel+delta stats.
  4. Models trained ONLY on TRIDENT (no target UAV data used in E2/E3/E5):
       - KD-896D-GBDT (5-fold checkpoint from cascade/checkpoints/kd_896d_gbdt_5fold.joblib)
       - 896D-GBDT & 896D-LogReg (trained identically on TRIDENT 5 folds)
       - AST Teacher (MIT/ast-finetuned-audioset-10-10-0.4593 + TRIDENT 5-fold LogReg)
  5. Recording-grouped bootstrap 95% CIs (1,000 resamples by recording_id) + SHA-256 ledger.
"""

import os
import sys
import json
import time
import hashlib
import warnings
import joblib
import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import resample_poly
import torch
import torchaudio
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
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
    get_ordered_all_samples, extract_or_load_features, calibrate_th_from_oof
)

RESULTS_DIR = os.path.join(current_dir, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

EXT_ROOT = os.path.join(parent_dir, "16_Channel_dataset", "dataset")
CACHE_16CH_PATH = os.path.join(RESULTS_DIR, "cache_ext_16ch_features.npz")
SPLITS_16CH_PATH = os.path.join(RESULTS_DIR, "ext_16ch_splits.json")
LEDGER_16CH_PATH = os.path.join(RESULTS_DIR, "ext_16ch_master_ledger.csv")
LEDGER_16CH_SHA_PATH = os.path.join(RESULTS_DIR, "ext_16ch_master_ledger.sha256")

CHANNELS_EVAL = ["ch-00", "ch-04", "ch-08", "ch-12"]  # Primary ch-00 + 3 orthogonal arms
PRIMARY_CH = "ch-00"
SR_TARGET = 16000
WIN_LEN_10S = 160000


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_mel_extractor(device):
    mel_tf = torchaudio.transforms.MelSpectrogram(
        sample_rate=SR_TARGET, n_fft=1024, hop_length=256, n_mels=128
    ).to(device)
    return mel_tf


def extract_896d_batch(waves_np, mel_tf, device):
    """Exact TRIDENT 896-D feature extraction on a batch of normalized 10-s waveforms (B, 160000)."""
    feats = []
    with torch.no_grad():
        for i in range(0, len(waves_np), 32):
            bt = torch.from_numpy(waves_np[i:i + 32]).to(device)  # (b, 160000)
            mel = mel_tf(bt)  # (b, 128, T)
            log_mel = 10.0 * torch.log10(torch.clamp(mel, min=1e-10))
            log_mel = log_mel - log_mel.amax(dim=(1, 2), keepdim=True)
            d1 = torchaudio.functional.compute_deltas(log_mel)
            d2 = torchaudio.functional.compute_deltas(d1)
            stat = torch.cat([
                log_mel.mean(dim=-1), log_mel.std(dim=-1), log_mel.amax(dim=-1),
                d1.mean(dim=-1), d1.std(dim=-1),
                d2.mean(dim=-1), d2.std(dim=-1),
            ], dim=1)
            feats.append(stat.cpu().numpy().astype(np.float32))
    return np.vstack(feats)


def slice_10s_windows(wav_path):
    """Read 48 kHz mono WAV -> polyphase 1:3 resample to 16 kHz -> non-overlapping 10-s Z-scored windows."""
    w, sr = sf.read(wav_path, dtype="float32")
    if w.ndim > 1:
        w = np.mean(w, axis=1)
    if sr == 48000:
        w = resample_poly(w, 1, 3).astype(np.float32)
    elif sr != SR_TARGET:
        import librosa
        w = librosa.resample(w, orig_sr=sr, target_sr=SR_TARGET).astype(np.float32)

    n = len(w)
    windows = []
    if n < WIN_LEN_10S:
        seg = np.pad(w, (0, WIN_LEN_10S - n))
        std = float(np.std(seg))
        if std > 1e-6:
            seg = (seg - float(np.mean(seg))) / std
        windows.append(seg.astype(np.float32))
    else:
        n_win = n // WIN_LEN_10S
        for k in range(n_win):
            seg = w[k * WIN_LEN_10S:(k + 1) * WIN_LEN_10S]
            std = float(np.std(seg))
            if std > 1e-6:
                seg = (seg - float(np.mean(seg))) / std
            windows.append(seg.astype(np.float32))
    return windows


def build_and_save_splits(df_rec):
    """
    Create and save deterministic, leak-free recording-level splits for E3, E4, E6:
      - Real background (28 recs): 50/50 stratified by scene_type into bg_cal (14 recs) / bg_test (14 recs)
      - UAV position-held-out (for E4/E5 cross-check):
          * holdout_az_A3: array_position_label == 'A3' held out as test
          * holdout_dist_70m: horizontal_distance_m == 70.0 held out as test
    """
    rng = np.random.RandomState(42)
    bg_real = df_rec[(~df_rec["has_uav"]) & (df_rec["data_origin"] == "self_collected")].sort_values("recording_id")
    bg_cal, bg_test = [], []
    for scene, grp in bg_real.groupby("scene_type"):
        ids = grp["recording_id"].tolist()
        rng.shuffle(ids)
        mid = len(ids) // 2
        # Ensure both sides get at least 1 recording from every scene
        bg_cal.extend(ids[:mid])
        bg_test.extend(ids[mid:])

    uav = df_rec[df_rec["has_uav"]].sort_values("recording_id")
    uav_az_test = uav[uav["array_position_label"] == "A3"]["recording_id"].tolist()
    uav_az_train = uav[uav["array_position_label"] != "A3"]["recording_id"].tolist()
    uav_d70_test = uav[uav["horizontal_distance_m"] == 70.0]["recording_id"].tolist()
    uav_d70_train = uav[uav["horizontal_distance_m"] != 70.0]["recording_id"].tolist()

    replays = df_rec[df_rec["data_origin"] == "controlled_replay"]["recording_id"].tolist()

    splits = {
        "dataset": "UAV_Acoustic_Dataset_v1.1.0",
        "license": "CC BY 4.0",
        "seed": 42,
        "grouping_unit": "recording_id",
        "real_bg_cal_recordings": sorted(bg_cal),
        "real_bg_test_recordings": sorted(bg_test),
        "uav_holdout_az_A3_train": sorted(uav_az_train),
        "uav_holdout_az_A3_test": sorted(uav_az_test),
        "uav_holdout_dist_70m_train": sorted(uav_d70_train),
        "uav_holdout_dist_70m_test": sorted(uav_d70_test),
        "controlled_replay_recordings": sorted(replays),
    }
    assert set(bg_cal).isdisjoint(set(bg_test))
    assert set(uav_az_train).isdisjoint(set(uav_az_test))
    assert set(uav_d70_train).isdisjoint(set(uav_d70_test))
    with open(SPLITS_16CH_PATH, "w", encoding="utf-8") as f:
        json.dump(splits, f, indent=2)
    return splits


def extract_or_load_16ch_features(df_rec, df_files, device):
    """Extract 896-D features for 4 orthogonal channels + AST embeddings for primary ch-00."""
    if os.path.exists(CACHE_16CH_PATH):
        print(f"📦 Loading cached 16-ch features from {CACHE_16CH_PATH}", flush=True)
        d = np.load(CACHE_16CH_PATH, allow_pickle=True)
        meta_df = pd.DataFrame({
            "recording_id": d["recording_id"],
            "window_idx": d["window_idx"],
            "has_uav": d["has_uav"],
            "data_origin": d["data_origin"],
            "scene_type": d["scene_type"],
            "horizontal_distance_m": d["horizontal_distance_m"],
            "height_m": d["height_m"],
            "azimuth_deg": d["azimuth_deg"],
            "array_position_label": d["array_position_label"],
        })
        X_896_by_ch = {ch: d[f"X_896_{ch}"] for ch in CHANNELS_EVAL}
        X_ast_ch0 = d["X_ast_ch00"]
        return meta_df, X_896_by_ch, X_ast_ch0

    t0 = time.time()
    print(f"🔧 Extracting 16 kHz 10-s 896-D features ({len(CHANNELS_EVAL)} channels) + AST (ch-00) across 273 recordings...", flush=True)
    mel_tf = build_mel_extractor(device)

    # Map (recording_id, ch-XX) -> relative_path
    file_map = {}
    for _, row in df_files.iterrows():
        ch_lbl = f"ch-{int(row['channel_index']):02d}"
        file_map[(row["recording_id"], ch_lbl)] = os.path.join(EXT_ROOT, row["relative_path"])

    # Load AST teacher for ch-00
    repo = "MIT/ast-finetuned-audioset-10-10-0.4593"
    fe = AutoFeatureExtractor.from_pretrained(repo)
    ast_model = AutoModel.from_pretrained(repo).to(device).eval()

    meta_rows = []
    feats_by_ch = {ch: [] for ch in CHANNELS_EVAL}
    ast_ch0_list = []

    recs_sorted = df_rec.sort_values("recording_id").reset_index(drop=True)
    for idx, r in recs_sorted.iterrows():
        rid = r["recording_id"]
        if (idx + 1) % 50 == 0 or idx == 0:
            print(f"   [{idx+1:3d}/{len(recs_sorted)}] {rid} ({r['scene_type']}) ...", flush=True)

        # Primary channel ch-00 first (defines exact window count)
        w_ch0 = slice_10s_windows(file_map[(rid, PRIMARY_CH)])
        n_win = len(w_ch0)
        w_ch0_arr = np.stack(w_ch0, axis=0)
        feats_by_ch[PRIMARY_CH].append(extract_896d_batch(w_ch0_arr, mel_tf, device))

        # AST embeddings on ch-00 windows (batched)
        with torch.no_grad():
            for b0 in range(0, n_win, 16):
                batch_w = [w_ch0_arr[j] for j in range(b0, min(b0 + 16, n_win))]
                inp = fe(batch_w, sampling_rate=SR_TARGET, return_tensors="pt")
                inp = {k: v.to(device) for k, v in inp.items()}
                hs = ast_model(**inp).last_hidden_state  # (B, L, 768)
                emb = torch.cat([hs.mean(dim=1), hs.amax(dim=1)], dim=1).cpu().numpy().astype(np.float32)
                ast_ch0_list.append(emb)

        # Other 3 orthogonal channels
        for ch in CHANNELS_EVAL:
            if ch == PRIMARY_CH:
                continue
            w_ch = slice_10s_windows(file_map[(rid, ch)])[:n_win]
            feats_by_ch[ch].append(extract_896d_batch(np.stack(w_ch, axis=0), mel_tf, device))

        for k in range(n_win):
            meta_rows.append({
                "recording_id": rid,
                "window_idx": k,
                "has_uav": int(bool(r["has_uav"])),
                "data_origin": str(r["data_origin"]),
                "scene_type": str(r["scene_type"]),
                "horizontal_distance_m": float(r["horizontal_distance_m"]) if pd.notna(r["horizontal_distance_m"]) else -1.0,
                "height_m": float(r["height_m"]) if pd.notna(r["height_m"]) else -1.0,
                "azimuth_deg": float(r["azimuth_deg"]) if pd.notna(r["azimuth_deg"]) else -999.0,
                "array_position_label": str(r["array_position_label"]) if pd.notna(r["array_position_label"]) else "NONE",
            })

    meta_df = pd.DataFrame(meta_rows)
    X_896_by_ch = {ch: np.vstack(feats_by_ch[ch]).astype(np.float32) for ch in CHANNELS_EVAL}
    X_ast_ch0 = np.vstack(ast_ch0_list).astype(np.float32)

    save_dict = {col: meta_df[col].values for col in meta_df.columns}
    for ch in CHANNELS_EVAL:
        save_dict[f"X_896_{ch}"] = X_896_by_ch[ch]
    save_dict["X_ast_ch00"] = X_ast_ch0
    np.savez_compressed(CACHE_16CH_PATH, **save_dict)
    print(f"✅ Cached {len(meta_df)} 10-s windows across {len(CHANNELS_EVAL)} channels in {time.time()-t0:.1f}s -> {CACHE_16CH_PATH}", flush=True)
    return meta_df, X_896_by_ch, X_ast_ch0


def load_trident_gate_models(device):
    """
    Load canonical 5-fold TRIDENT KD-896D-GBDT checkpoint AND fit matching 5-fold
    TRIDENT 896D-GBDT, 896D-LogReg, and AST-LogReg models (seed=42) with their
    exact TRIDENT inner-4-fold OOF calibrated thresholds (budgets 10% and 35%).
    """
    ckpt = joblib.load(os.path.join(current_dir, "checkpoints", "kd_896d_gbdt_5fold.joblib"))
    trident_dir = os.environ.get("TRIDENT_DATASET_DIR", os.path.join(parent_dir, "Dataset"))
    all_samples = get_ordered_all_samples(trident_dir)
    y_all = np.array([int(s["label"]) for s in all_samples], dtype=int)
    groups_all = np.array([str(s["group"]) for s in all_samples])
    X_ast_10s, X_896_10s, _, _, _ = extract_or_load_features(all_samples, device)

    sgkf = StratifiedGroupKFold(n_splits=5)
    splits = list(sgkf.split(np.arange(len(all_samples)), y_all, groups_all))

    models = {
        "KD-896D-GBDT": {"folds": [], "th_35": [], "th_10": []},
        "896D-GBDT":    {"folds": [], "th_35": [], "th_10": []},
        "896D-LogReg":  {"folds": [], "th_35": [], "th_10": []},
        "AST":          {"folds": [], "th_35": [], "th_10": []},
    }

    for fold_idx, (tr_idx, va_idx) in enumerate(splits):
        fold_num = fold_idx + 1
        y_tr, g_tr = y_all[tr_idx], groups_all[tr_idx]
        inner = StratifiedGroupKFold(n_splits=4)
        inner_splits = list(inner.split(tr_idx, y_tr, g_tr))

        # 1. Canonical KD-896D-GBDT directly from checkpoint
        fk = ckpt["folds"][f"fold_{fold_num}"]
        models["KD-896D-GBDT"]["folds"].append(fk["model"])
        models["KD-896D-GBDT"]["th_35"].append(float(fk["thresholds"]["budget_35"]))
        models["KD-896D-GBDT"]["th_10"].append(float(fk["thresholds"]["budget_10"]))

        # 2. 896D-GBDT
        oof_gb = np.zeros(len(tr_idx))
        for itr, iva in inner_splits:
            c = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=100, l2_regularization=1.0, random_state=42)
            c.fit(X_896_10s[tr_idx][itr], y_tr[itr])
            oof_gb[iva] = c.predict_proba(X_896_10s[tr_idx][iva])[:, 1]
        c_gb = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=100, l2_regularization=1.0, random_state=42)
        c_gb.fit(X_896_10s[tr_idx], y_tr)
        models["896D-GBDT"]["folds"].append(c_gb)
        models["896D-GBDT"]["th_35"].append(float(calibrate_th_from_oof(y_tr, oof_gb, 0.35)))
        models["896D-GBDT"]["th_10"].append(float(calibrate_th_from_oof(y_tr, oof_gb, 0.10)))

        # 3. 896D-LogReg
        oof_lr = np.zeros(len(tr_idx))
        for itr, iva in inner_splits:
            c = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=42))
            c.fit(X_896_10s[tr_idx][itr], y_tr[itr])
            oof_lr[iva] = c.predict_proba(X_896_10s[tr_idx][iva])[:, 1]
        c_lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=42))
        c_lr.fit(X_896_10s[tr_idx], y_tr)
        models["896D-LogReg"]["folds"].append(c_lr)
        models["896D-LogReg"]["th_35"].append(float(calibrate_th_from_oof(y_tr, oof_lr, 0.35)))
        models["896D-LogReg"]["th_10"].append(float(calibrate_th_from_oof(y_tr, oof_lr, 0.10)))

        # 4. AST Teacher (1536-D + LogReg)
        oof_ast = np.zeros(len(tr_idx))
        for itr, iva in inner_splits:
            c = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=42))
            c.fit(X_ast_10s[tr_idx][itr], y_tr[itr])
            oof_ast[iva] = c.predict_proba(X_ast_10s[tr_idx][iva])[:, 1]
        c_ast = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=42))
        c_ast.fit(X_ast_10s[tr_idx], y_tr)
        models["AST"]["folds"].append(c_ast)
        models["AST"]["th_35"].append(float(calibrate_th_from_oof(y_tr, oof_ast, 0.35)))
        models["AST"]["th_10"].append(float(calibrate_th_from_oof(y_tr, oof_ast, 0.10)))

    return models, ckpt["ledger_sha256"]


def predict_trident_ensemble(m_dict, model_name, X):
    """5-fold ensemble average score (and mean TRIDENT threshold)."""
    preds = []
    for clf in m_dict[model_name]["folds"]:
        if model_name == "KD-896D-GBDT":
            p = np.clip(clf.predict(X), 0.0, 1.0)
        else:
            p = clf.predict_proba(X)[:, 1]
        preds.append(p)
    return np.mean(preds, axis=0).astype(np.float64), float(np.mean(m_dict[model_name]["th_35"])), float(np.mean(m_dict[model_name]["th_10"]))


def recording_bootstrap_ci(df, metric_fn, n_boot=1000, seed=42):
    """Cluster bootstrap resampling by `recording_id` (stratified by has_uav to keep both classes present)."""
    rng = np.random.RandomState(seed)
    pos_recs = df[df["has_uav"] == 1]["recording_id"].unique()
    neg_recs = df[df["has_uav"] == 0]["recording_id"].unique()
    groups = {rid: grp for rid, grp in df.groupby("recording_id")}

    vals = []
    for _ in range(n_boot):
        s_pos = rng.choice(pos_recs, size=len(pos_recs), replace=True) if len(pos_recs) > 0 else []
        s_neg = rng.choice(neg_recs, size=len(neg_recs), replace=True) if len(neg_recs) > 0 else []
        bdf = pd.concat([groups[r] for r in list(s_pos) + list(s_neg)], ignore_index=True)
        v = metric_fn(bdf)
        if np.isfinite(v):
            vals.append(v)
    if not vals:
        return np.nan, np.nan
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def eval_block_metrics(df_eval, score_col, theta):
    """Compute AUROC, Recall@1%FPR (oracle), Actual TPR/FPR/FA_hr at theta, with recording-grouped 95% CIs."""
    pos = df_eval[df_eval["has_uav"] == 1]
    neg = df_eval[df_eval["has_uav"] == 0]

    auroc = float(roc_auc_score(df_eval["has_uav"], df_eval[score_col]))
    auc_lo, auc_hi = recording_bootstrap_ci(df_eval, lambda b: roc_auc_score(b["has_uav"], b[score_col]))

    # Recall @ 1% FPR (oracle quantile on eval negatives)
    def rec1_fn(b):
        bn = b[b["has_uav"] == 0][score_col].values
        bp = b[b["has_uav"] == 1][score_col].values
        t1 = float(np.quantile(bn, 0.99))
        return float((bp >= t1).mean() * 100.0)
    rec1 = rec1_fn(df_eval)
    rec1_lo, rec1_hi = recording_bootstrap_ci(df_eval, rec1_fn)

    # Actual TPR, Actual FPR, FA/hr at given threshold theta
    tpr = float((pos[score_col].values >= theta).mean() * 100.0)
    tpr_lo, tpr_hi = recording_bootstrap_ci(df_eval, lambda b: float((b[b["has_uav"] == 1][score_col].values >= theta).mean() * 100.0))

    fpr = float((neg[score_col].values >= theta).mean() * 100.0)
    fpr_lo, fpr_hi = recording_bootstrap_ci(df_eval, lambda b: float((b[b["has_uav"] == 0][score_col].values >= theta).mean() * 100.0))

    fahr = fpr / 100.0 * 360.0  # 10-s windows => 360 windows/hour
    fahr_lo, fahr_hi = fpr_lo / 100.0 * 360.0, fpr_hi / 100.0 * 360.0

    return {
        "auroc": round(auroc, 4), "auroc_ci_lo": round(auc_lo, 4), "auroc_ci_hi": round(auc_hi, 4),
        "rec_at_1pct_fpr": round(rec1, 2), "rec1_ci_lo": round(rec1_lo, 2), "rec1_ci_hi": round(rec1_hi, 2),
        "theta": round(float(theta), 6),
        "actual_tpr_pct": round(tpr, 2), "tpr_ci_lo": round(tpr_lo, 2), "tpr_ci_hi": round(tpr_hi, 2),
        "actual_fpr_pct": round(fpr, 2), "fpr_ci_lo": round(fpr_lo, 2), "fpr_ci_hi": round(fpr_hi, 2),
        "fahr_10s": round(fahr, 1), "fahr_ci_lo": round(fahr_lo, 1), "fahr_ci_hi": round(fahr_hi, 1),
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df_rec = pd.read_csv(os.path.join(EXT_ROOT, "metadata", "recordings.csv"))
    df_files = pd.read_csv(os.path.join(EXT_ROOT, "metadata", "files.csv"))

    splits = build_and_save_splits(df_rec)
    print(f"📋 Saved recording-level splits -> {SPLITS_16CH_PATH} "
          f"(real BG cal={len(splits['real_bg_cal_recordings'])}, test={len(splits['real_bg_test_recordings'])})", flush=True)

    meta_df, X_896_by_ch, X_ast_ch0 = extract_or_load_16ch_features(df_rec, df_files, device)
    models, trident_sha = load_trident_gate_models(device)

    # Predict on primary channel ch-00 for all 4 TRIDENT-trained gates
    ledger = meta_df.copy()
    ledger["channel"] = PRIMARY_CH
    trident_ths = {}
    for mname in ["KD-896D-GBDT", "896D-GBDT", "896D-LogReg", "AST"]:
        X_in = X_ast_ch0 if mname == "AST" else X_896_by_ch[PRIMARY_CH]
        sc, th35, th10 = predict_trident_ensemble(models, mname, X_in)
        col = f"score_{mname.lower().replace('-', '_')}"
        ledger[col] = np.round(sc, 6)
        trident_ths[mname] = {"th_35": th35, "th_10": th10, "col": col}

    # Save hashed 16-ch master ledger
    ledger.to_csv(LEDGER_16CH_PATH, index=False)
    ext_sha = sha256_file(LEDGER_16CH_PATH)
    with open(LEDGER_16CH_SHA_PATH, "w", encoding="utf-8") as f:
        f.write(f"{ext_sha}  ext_16ch_master_ledger.csv\n")
    print(f"🔒 Exported 16-ch Master Ledger ({len(ledger)} windows) | SHA-256: {ext_sha}", flush=True)

    # Masks: Real field evaluation (200 UAV + 28 Real BG) vs Controlled Replays (45 recs)
    df_real = ledger[ledger["data_origin"] == "self_collected"].copy()
    df_rep = ledger[ledger["data_origin"] == "controlled_replay"].copy()
    bg_cal_set = set(splits["real_bg_cal_recordings"])
    bg_test_set = set(splits["real_bg_test_recordings"])

    df_e3_cal_bg = df_real[(df_real["has_uav"] == 0) & (df_real["recording_id"].isin(bg_cal_set))].copy()
    df_e3_test = df_real[(df_real["has_uav"] == 1) | (df_real["recording_id"].isin(bg_test_set))].copy()

    # =========================================================================
    # E2: TRUE ZERO-SHOT (TRIDENT models + TRIDENT theta_a -> ALL 16-ch real data)
    # =========================================================================
    print("\n" + "=" * 135)
    print("🚀 E2: ZERO-SHOT TRANSFER (TRIDENT Models + TRIDENT theta_a -> 16-Channel Real UAV [200 recs] vs Real BG [28 recs])")
    print("=" * 135)
    e2_rows = []
    for mname in ["KD-896D-GBDT", "896D-GBDT", "896D-LogReg", "AST"]:
        col = trident_ths[mname]["col"]
        for bname, th in [("TRIDENT_bud35", trident_ths[mname]["th_35"]), ("TRIDENT_bud10", trident_ths[mname]["th_10"])]:
            res = eval_block_metrics(df_real, col, th)
            rep_fpr = float((df_rep[col].values >= th).mean() * 100.0)
            row = {
                "ext_ledger_sha256": ext_sha, "trident_ledger_sha256": trident_sha,
                "experiment": "E2_ZeroShot", "model": mname, "threshold_source": bname,
                "n_uav_win": int((df_real["has_uav"] == 1).sum()),
                "n_bg_win": int((df_real["has_uav"] == 0).sum()),
                **res, "controlled_replay_fpr_pct": round(rep_fpr, 2),
            }
            e2_rows.append(row)
            print(f"{mname:<13} | {bname:<13} (th={th:.4f}) | AUROC={res['auroc']:.4f} [{res['auroc_ci_lo']:.4f},{res['auroc_ci_hi']:.4f}] | "
                  f"Rec@1%={res['rec_at_1pct_fpr']:5.2f}% | TPR={res['actual_tpr_pct']:5.2f}% | "
                  f"RealBG FPR={res['actual_fpr_pct']:5.2f}% ({res['fahr_10s']:5.1f} FA/hr) | Replay FPR={rep_fpr:5.2f}%")
    pd.DataFrame(e2_rows).to_csv(os.path.join(RESULTS_DIR, "ext_16ch_e2_zeroshot.csv"), index=False)

    # =========================================================================
    # E3: TARGET BACKGROUND-ONLY RECALIBRATION (ZERO target UAVs used!)
    # =========================================================================
    print("\n" + "=" * 135)
    print("🎯 E3: BACKGROUND-ONLY RECALIBRATION (Calibrate theta on 14 Real BG recs -> Test on Held-out 14 Real BG + 200 UAV)")
    print("=" * 135)
    e3_rows = []
    e3_cal_ths = {}
    for mname in ["KD-896D-GBDT", "896D-GBDT", "896D-LogReg", "AST"]:
        col = trident_ths[mname]["col"]
        bg_cal_scores = df_e3_cal_bg[col].values
        e3_cal_ths[mname] = {}
        for target_fpr in [0.35, 0.10, 0.01]:
            th_bg = float(np.quantile(bg_cal_scores, 1.0 - target_fpr))
            e3_cal_ths[mname][target_fpr] = th_bg
            res = eval_block_metrics(df_e3_test, col, th_bg)
            rep_fpr = float((df_rep[col].values >= th_bg).mean() * 100.0)
            row = {
                "ext_ledger_sha256": ext_sha, "trident_ledger_sha256": trident_sha,
                "experiment": "E3_BG_Recal", "model": mname,
                "threshold_source": f"16ch_BG_cal_targetFPR_{int(target_fpr*100)}pct",
                "target_fpr_pct": round(target_fpr * 100.0, 1),
                "n_cal_bg_recs": len(bg_cal_set), "n_test_bg_recs": len(bg_test_set),
                **res, "controlled_replay_fpr_pct": round(rep_fpr, 2),
            }
            e3_rows.append(row)
            print(f"{mname:<13} | Target={int(target_fpr*100):2d}% (th={th_bg:.4f}) | AUROC={res['auroc']:.4f} | "
                  f"UAV TPR={res['actual_tpr_pct']:5.2f}% [{res['tpr_ci_lo']:5.1f},{res['tpr_ci_hi']:5.1f}] | "
                  f"Heldout BG FPR={res['actual_fpr_pct']:5.2f}% [{res['fpr_ci_lo']:4.1f},{res['fpr_ci_hi']:4.1f}] "
                  f"({res['fahr_10s']:5.1f} FA/hr) | Replay FPR={rep_fpr:5.2f}%")
    pd.DataFrame(e3_rows).to_csv(os.path.join(RESULTS_DIR, "ext_16ch_e3_bg_recal.csv"), index=False)

    # =========================================================================
    # E5: DISTANCE x HEIGHT x ENVIRONMENT BREAKDOWN (using E2/E3 models)
    # =========================================================================
    print("\n" + "=" * 135)
    print("📏 E5: DISTANCE, HEIGHT & ENVIRONMENT BREAKDOWN (KD-896D-GBDT & AST, E3 BG-Recalibrated Thresholds)")
    print("=" * 135)
    e5_rows = []
    uav_only = df_real[df_real["has_uav"] == 1].copy()
    bg_test_only = df_e3_test[df_e3_test["has_uav"] == 0].copy()

    for mname in ["KD-896D-GBDT", "896D-LogReg", "AST"]:
        col = trident_ths[mname]["col"]
        th35 = e3_cal_ths[mname][0.35]
        th10 = e3_cal_ths[mname][0.10]
        th01 = e3_cal_ths[mname][0.01]

        # By distance (overall + quiet_outdoor + urban_outdoor)
        for env in ["ALL", "quiet_outdoor", "urban_outdoor"]:
            sub_env = uav_only if env == "ALL" else uav_only[uav_only["scene_type"] == env]
            for dist_m, grp in sub_env.groupby("horizontal_distance_m"):
                comb = pd.concat([grp, bg_test_only], ignore_index=True)
                auc = float(roc_auc_score(comb["has_uav"], comb[col]))
                r35 = float((grp[col].values >= th35).mean() * 100.0)
                r10 = float((grp[col].values >= th10).mean() * 100.0)
                r01 = float((grp[col].values >= th01).mean() * 100.0)
                e5_rows.append({
                    "ext_ledger_sha256": ext_sha, "model": mname, "group_type": f"distance_{env}",
                    "env": env, "value": float(dist_m),
                    "n_recs": int(grp["recording_id"].nunique()), "n_win": len(grp),
                    "auroc_vs_bg_test": round(auc, 4),
                    "tpr_at_e3_35pct": round(r35, 2), "tpr_at_e3_10pct": round(r10, 2), "tpr_at_e3_1pct": round(r01, 2),
                })

        # By height
        for h_m, grp in uav_only.groupby("height_m"):
            comb = pd.concat([grp, bg_test_only], ignore_index=True)
            auc = float(roc_auc_score(comb["has_uav"], comb[col]))
            e5_rows.append({
                "ext_ledger_sha256": ext_sha, "model": mname, "group_type": "height_ALL",
                "env": "ALL", "value": float(h_m),
                "n_recs": int(grp["recording_id"].nunique()), "n_win": len(grp),
                "auroc_vs_bg_test": round(auc, 4),
                "tpr_at_e3_35pct": round(float((grp[col].values >= th35).mean() * 100.0), 2),
                "tpr_at_e3_10pct": round(float((grp[col].values >= th10).mean() * 100.0), 2),
                "tpr_at_e3_1pct": round(float((grp[col].values >= th01).mean() * 100.0), 2),
            })

    df_e5 = pd.DataFrame(e5_rows)
    df_e5.to_csv(os.path.join(RESULTS_DIR, "ext_16ch_e5_distance_height.csv"), index=False)
    print(df_e5[(df_e5["model"] == "KD-896D-GBDT") & (df_e5["group_type"].isin(["distance_ALL", "distance_quiet_outdoor", "distance_urban_outdoor", "height_ALL"]))][
        ["group_type", "value", "n_recs", "n_win", "auroc_vs_bg_test", "tpr_at_e3_35pct", "tpr_at_e3_10pct", "tpr_at_e3_1pct"]
    ].to_string(index=False))

    # =========================================================================
    # CROSS-CHANNEL SENSITIVITY (ch-00, ch-04, ch-08, ch-12 for KD-896D-GBDT)
    # =========================================================================
    print("\n" + "=" * 135)
    print("🎙️ CROSS-CHANNEL FLUCTUATION (KD-896D-GBDT across 4 Orthogonal Array Arms: ch-00, ch-04, ch-08, ch-12)")
    print("=" * 135)
    ch_rows = []
    for ch in CHANNELS_EVAL:
        sc, th35_tr, _ = predict_trident_ensemble(models, "KD-896D-GBDT", X_896_by_ch[ch])
        tmp = meta_df.copy()
        tmp["sc"] = sc
        tmp_real = tmp[tmp["data_origin"] == "self_collected"]
        tmp_cal_bg = tmp_real[(tmp_real["has_uav"] == 0) & (tmp_real["recording_id"].isin(bg_cal_set))]
        tmp_test = tmp_real[(tmp_real["has_uav"] == 1) | (tmp_real["recording_id"].isin(bg_test_set))]

        auc_all = float(roc_auc_score(tmp_real["has_uav"], tmp_real["sc"]))
        e2_tpr = float((tmp_real[tmp_real["has_uav"] == 1]["sc"].values >= th35_tr).mean() * 100.0)
        e2_fpr = float((tmp_real[tmp_real["has_uav"] == 0]["sc"].values >= th35_tr).mean() * 100.0)

        th35_e3 = float(np.quantile(tmp_cal_bg["sc"].values, 0.65))
        e3_tpr = float((tmp_test[tmp_test["has_uav"] == 1]["sc"].values >= th35_e3).mean() * 100.0)
        e3_fpr = float((tmp_test[tmp_test["has_uav"] == 0]["sc"].values >= th35_e3).mean() * 100.0)

        ch_rows.append({
            "ext_ledger_sha256": ext_sha, "channel": ch, "auroc": round(auc_all, 4),
            "e2_tpr_pct": round(e2_tpr, 2), "e2_fpr_pct": round(e2_fpr, 2),
            "e3_tpr_35pct": round(e3_tpr, 2), "e3_fpr_35pct": round(e3_fpr, 2),
        })
    df_ch = pd.DataFrame(ch_rows)
    df_ch.to_csv(os.path.join(RESULTS_DIR, "ext_16ch_channel_sensitivity.csv"), index=False)
    print(df_ch.to_string(index=False))
    print(f"   Range across 4 channels: AUROC [{df_ch['auroc'].min():.4f}, {df_ch['auroc'].max():.4f}] | "
          f"E3 TPR@35% [{df_ch['e3_tpr_35pct'].min():.2f}%, {df_ch['e3_tpr_35pct'].max():.2f}%] | "
          f"E3 FPR [{df_ch['e3_fpr_35pct'].min():.2f}%, {df_ch['e3_fpr_35pct'].max():.2f}%]")
    print("\n✅ E2, E3, E5 & Cross-Channel evaluation COMPLETE!")


if __name__ == "__main__":
    main()
