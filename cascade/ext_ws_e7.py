"""
Experiment E7: Real Outdoor Moving UAV Flight & GPS Distance Analysis
Dataset: Western Sydney University Multi-Array Acoustic UAV Dataset (4 flights, 2 sites, 48 kHz 6-ch)

Evaluations:
  1. E7-ZeroShot (like E2): TRIDENT-trained KD-896D-GBDT, 896D-GBDT, 896D-LogReg, AST
     with TRIDENT's calibrated theta_a (budgets 35% & 10%) on ALL Western Sydney windows.
  2. E7-BG-Recal (like E3): Calibrate theta_a strictly on training/no_drone_1 ambient
     segments (61 windows, ZERO UAV data) -> test on held-out test_1 (Site 2) + test_2 (Site 1).
  3. E7-ZeroLabel-AST-ReDistill: Zero target UAV labels; distill KD-896D-GBDT from zero-shot
     AST teacher on unlabeled training flights -> test on held-out test_1 + test_2.
  4. E7-GPS-Distance: Breakdown by 3D GPS distance bins (<20, 20-40, 40-60, 60-80, 80-100, 100-130, >130 m).
  5. Cross-Channel Fluctuation across 4 channels (dev1_ch0, dev1_ch2, dev1_ch4, dev2_ch0).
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
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
from transformers import AutoFeatureExtractor, AutoModel

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

warnings.filterwarnings("ignore")

from cascade.ext_16ch_e2_e3_e5 import (
    RESULTS_DIR, SR_TARGET, WIN_LEN_10S, sha256_file, build_mel_extractor,
    extract_896d_batch, load_trident_gate_models, predict_trident_ensemble
)
from cascade.ext_16ch_e4_e6 import load_trident_all

WS_ROOT = os.path.join(parent_dir, "Western_Sydney_dataset", "Western_Sydney_dataset")
CACHE_WS_PATH = os.path.join(RESULTS_DIR, "cache_ext_ws_features.npz")
SPLITS_WS_PATH = os.path.join(RESULTS_DIR, "ext_ws_splits.json")
LEDGER_WS_PATH = os.path.join(RESULTS_DIR, "ext_ws_master_ledger.csv")
LEDGER_WS_SHA_PATH = os.path.join(RESULTS_DIR, "ext_ws_master_ledger.sha256")

WS_CHANNELS = [
    ("dev1_ch0", 0, 0),
    ("dev1_ch2", 0, 2),
    ("dev1_ch4", 0, 4),
    ("dev2_ch0", 1, 0),
]


def load_channel_16k(wav_path, ch_idx):
    """Read a single channel from 48 kHz 6-ch WAV and polyphase decimate 1:3 to 16 kHz float32."""
    data, sr = sf.read(wav_path, dtype="float32")
    w = data[:, ch_idx] if data.ndim > 1 else data
    if sr == 48000:
        w = resample_poly(w, 1, 3).astype(np.float32)
    return w


def slice_interval_10s(w_16k, t_start_s, t_end_s):
    """Extract non-overlapping 10-s Z-scored windows within [t_start_s, t_end_s]."""
    i0 = int(round(t_start_s * SR_TARGET))
    i1 = min(len(w_16k), int(round(t_end_s * SR_TARGET)))
    n_win = max(0, (i1 - i0) // WIN_LEN_10S)
    wins, t_mids = [], []
    for k in range(n_win):
        seg = w_16k[i0 + k * WIN_LEN_10S: i0 + (k + 1) * WIN_LEN_10S]
        std = float(np.std(seg))
        if std > 1e-6:
            seg = (seg - float(np.mean(seg))) / std
        wins.append(seg.astype(np.float32))
        t_mids.append(t_start_s + k * 10.0 + 5.0)
    return wins, t_mids


def build_ws_segments():
    """Return exact, guard-banded segment definitions for all 4 Western Sydney flights."""
    flights = [
        ("training/Mar_18_2025/flight_1",  "train_flight1",  "Site_1", "train"),
        ("training/Nov_25_2024/flight_11", "train_flight11", "Site_1", "train"),
        ("test_1/Oct_11_2024/flight_5",    "test1_flight5",  "Site_2", "test"),
        ("test_2/Mar_18_2025/flight_2",    "test2_flight2",  "Site_1", "test"),
    ]
    specs = []
    for rel_dir, fid, site, role in flights:
        d = os.path.join(WS_ROOT, rel_dir)
        ap = json.load(open(os.path.join(d, "alignment_params.json"), "r", encoding="utf-8"))
        wav_paths = [os.path.join(d, w) for w in ap["wavs_nosync"]]
        dur = sf.info(wav_paths[0]).duration
        rcsv = os.path.normpath(os.path.join(d, ap["ref_csv"]))
        df_r = pd.read_csv(rcsv, low_memory=False)
        lat_r, lon_r = float(df_r["latitude"].median()), float(df_r["longitude"].median())

        if "segments" in ap:
            seg_d = [s for s in ap["segments"] if s["name"] == "drone"][0]
            fcsv = os.path.join(d, seg_d["flight_csv"])
            skip, sidx = float(seg_d["skip_seconds"]), int(seg_d["start_index_csv"])
        else:
            fcsv = os.path.join(d, ap["flight_csv"])
            skip, sidx = float(ap["skip_seconds"]), int(ap["start_index_csv"])

        df_f = pd.read_csv(fcsv, low_memory=False)
        t_col = [c for c in df_f.columns if "time(milli" in c.lower()][0]
        h_col = [c for c in df_f.columns if "height_above_takeoff" in c.lower()][0]
        sp_col = [c for c in df_f.columns if "speed(mph)" in c.lower()][0]

        t_raw = (df_f[t_col].values.astype(float) - float(df_f[t_col].values[sidx])) / 1000.0
        t_wav_gps = skip + t_raw[sidx:]
        dlat = (df_f["latitude"].values[sidx:].astype(float) - lat_r) * 111320.0
        dlon = (df_f["longitude"].values[sidx:].astype(float) - lon_r) * 111320.0 * np.cos(np.radians(lat_r))
        dist_h = np.sqrt(dlat ** 2 + dlon ** 2)
        h_m = df_f[h_col].values[sidx:].astype(float) * 0.3048
        dist_3d = np.sqrt(dist_h ** 2 + h_m ** 2)
        spd_mps = df_f[sp_col].values[sidx:].astype(float) * 0.44704

        f_end = min(dur, float(t_wav_gps[-1]))

        # Segments: pre-flight ambient (10s guard), active flight, post-flight ambient
        segs = []
        if skip >= 20.0:
            segs.append((f"{fid}_pre_bg", 0, role, 0.0, skip - 10.0))
        segs.append((f"{fid}_uav", 1, role, skip, f_end))

        if "segments" in ap:
            # Official no_drone_1 (train) and no_drone_2 (test) from alignment_params.json
            for s in ap["segments"]:
                if s["name"] == "no_drone_1":
                    segs.append((f"{fid}_no_drone_1", 0, "train", float(s["skip_seconds"]), float(s["skip_seconds_end"])))
                elif s["name"] == "no_drone_2":
                    segs.append((f"{fid}_no_drone_2", 0, "test", float(s["skip_seconds"]), float(s["skip_seconds_end"])))
        elif dur - f_end >= 25.0:
            segs.append((f"{fid}_post_bg", 0, role, f_end + 13.0, dur))

        specs.append({
            "flight_id": fid, "site": site, "role": role, "wav_paths": wav_paths,
            "segments": segs, "t_wav_gps": t_wav_gps, "dist_h": dist_h, "h_m": h_m,
            "dist_3d": dist_3d, "spd_mps": spd_mps,
        })
    return specs


def extract_or_load_ws_features(specs, device):
    if os.path.exists(CACHE_WS_PATH):
        print(f"📦 Loading cached Western Sydney features from {CACHE_WS_PATH}", flush=True)
        d = np.load(CACHE_WS_PATH, allow_pickle=True)
        meta_df = pd.DataFrame({
            "flight_id": d["flight_id"], "segment_id": d["segment_id"],
            "site": d["site"], "split_role": d["split_role"],
            "has_uav": d["has_uav"], "window_idx": d["window_idx"],
            "t_mid_s": d["t_mid_s"], "dist_3d_m": d["dist_3d_m"],
            "dist_h_m": d["dist_h_m"], "height_m": d["height_m"], "speed_mps": d["speed_mps"],
        })
        X896_by_ch = {name: d[f"X_896_{name}"] for name, _, _ in WS_CHANNELS}
        Xast_ch0 = d["X_ast_dev1_ch0"]
        return meta_df, X896_by_ch, Xast_ch0

    t0 = time.time()
    print("🔧 Extracting 16 kHz 10-s 896-D (4 channels) + AST (dev1_ch0) on Western Sydney (4 outdoor flights)...", flush=True)
    mel_tf = build_mel_extractor(device)
    repo = "MIT/ast-finetuned-audioset-10-10-0.4593"
    fe = AutoFeatureExtractor.from_pretrained(repo)
    ast_model = AutoModel.from_pretrained(repo).to(device).eval()

    meta_rows = []
    feats_by_ch = {name: [] for name, _, _ in WS_CHANNELS}
    ast_list = []

    for sp in specs:
        fid, site = sp["flight_id"], sp["site"]
        print(f"   Processing {fid} ({site}) ...", flush=True)
        # Load the 4 channels once per flight
        ch_waves = {}
        for cname, dev_i, ch_i in WS_CHANNELS:
            ch_waves[cname] = load_channel_16k(sp["wav_paths"][dev_i], ch_i)

        for seg_id, has_uav, s_role, t0_s, t1_s in sp["segments"]:
            w0_list, t_mids = slice_interval_10s(ch_waves["dev1_ch0"], t0_s, t1_s)
            if len(w0_list) == 0:
                continue
            w0_arr = np.stack(w0_list, axis=0)
            feats_by_ch["dev1_ch0"].append(extract_896d_batch(w0_arr, mel_tf, device))

            with torch.no_grad():
                for b0 in range(0, len(w0_arr), 16):
                    bw = [w0_arr[j] for j in range(b0, min(b0 + 16, len(w0_arr)))]
                    inp = fe(bw, sampling_rate=SR_TARGET, return_tensors="pt")
                    inp = {k: v.to(device) for k, v in inp.items()}
                    hs = ast_model(**inp).last_hidden_state
                    ast_list.append(torch.cat([hs.mean(1), hs.amax(1)], dim=1).cpu().numpy().astype(np.float32))

            for cname, _, _ in WS_CHANNELS[1:]:
                wc_list, _ = slice_interval_10s(ch_waves[cname], t0_s, t1_s)
                wc_arr = np.stack(wc_list[:len(w0_list)], axis=0)
                feats_by_ch[cname].append(extract_896d_batch(wc_arr, mel_tf, device))

            for k, tm in enumerate(t_mids):
                if has_uav == 1:
                    # Average GPS metrics over the 10-s window [tm-5, tm+5]
                    m_gps = (sp["t_wav_gps"] >= tm - 5.0) & (sp["t_wav_gps"] <= tm + 5.0)
                    if m_gps.any():
                        d3 = float(np.mean(sp["dist_3d"][m_gps]))
                        dh = float(np.mean(sp["dist_h"][m_gps]))
                        hm = float(np.mean(sp["h_m"][m_gps]))
                        vm = float(np.mean(sp["spd_mps"][m_gps]))
                    else:
                        idx_near = int(np.argmin(np.abs(sp["t_wav_gps"] - tm)))
                        d3, dh, hm, vm = float(sp["dist_3d"][idx_near]), float(sp["dist_h"][idx_near]), float(sp["h_m"][idx_near]), float(sp["spd_mps"][idx_near])
                else:
                    d3, dh, hm, vm = -1.0, -1.0, -1.0, -1.0

                meta_rows.append({
                    "flight_id": fid, "segment_id": seg_id, "site": site,
                    "split_role": s_role, "has_uav": int(has_uav), "window_idx": k,
                    "t_mid_s": round(tm, 1), "dist_3d_m": round(d3, 2),
                    "dist_h_m": round(dh, 2), "height_m": round(hm, 2), "speed_mps": round(vm, 2),
                })

    meta_df = pd.DataFrame(meta_rows)
    X896_by_ch = {cname: np.vstack(feats_by_ch[cname]).astype(np.float32) for cname, _, _ in WS_CHANNELS}
    Xast_ch0 = np.vstack(ast_list).astype(np.float32)

    save_d = {c: meta_df[c].values for c in meta_df.columns}
    for cname, _, _ in WS_CHANNELS:
        save_d[f"X_896_{cname}"] = X896_by_ch[cname]
    save_d["X_ast_dev1_ch0"] = Xast_ch0
    np.savez_compressed(CACHE_WS_PATH, **save_d)
    print(f"✅ Cached {len(meta_df)} Western Sydney 10-s windows in {time.time()-t0:.1f}s -> {CACHE_WS_PATH}", flush=True)
    return meta_df, X896_by_ch, Xast_ch0


def block_bootstrap_ci(df, metric_fn, n_boot=1000, seed=42):
    """Bootstrap by 30-s contiguous blocks (3 windows/block) within each segment to preserve temporal autocorrelation."""
    rng = np.random.RandomState(seed)
    df = df.copy()
    df["block_id"] = df["segment_id"].astype(str) + "_b" + (df["window_idx"] // 3).astype(str)
    pos_b = df[df["has_uav"] == 1]["block_id"].unique()
    neg_b = df[df["has_uav"] == 0]["block_id"].unique()
    grps = {b: g for b, g in df.groupby("block_id")}
    vals = []
    for _ in range(n_boot):
        sp = rng.choice(pos_b, size=len(pos_b), replace=True)
        sn = rng.choice(neg_b, size=len(neg_b), replace=True)
        bdf = pd.concat([grps[b] for b in list(sp) + list(sn)], ignore_index=True)
        v = metric_fn(bdf)
        if np.isfinite(v):
            vals.append(v)
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    specs = build_ws_segments()
    meta_df, X896_by_ch, Xast_ch0 = extract_or_load_ws_features(specs, device)

    # Save exact split metadata
    splits_meta = {
        "dataset": "Western_Sydney_Acoustic_UAV",
        "primary_channel": "dev1_ch0",
        "eval_channels": [c[0] for c in WS_CHANNELS],
        "n_uav_windows_total": int((meta_df["has_uav"] == 1).sum()),
        "n_bg_windows_total": int((meta_df["has_uav"] == 0).sum()),
        "n_bg_cal_train": int(((meta_df["has_uav"] == 0) & (meta_df["split_role"] == "train")).sum()),
        "n_bg_test": int(((meta_df["has_uav"] == 0) & (meta_df["split_role"] == "test")).sum()),
        "segments": meta_df.groupby(["flight_id", "segment_id", "site", "split_role", "has_uav"]).size().reset_index(name="n_win").to_dict("records"),
    }
    with open(SPLITS_WS_PATH, "w", encoding="utf-8") as f:
        json.dump(splits_meta, f, indent=2)
    print(f"📋 Western Sydney: {splits_meta['n_uav_windows_total']} UAV windows + {splits_meta['n_bg_windows_total']} Ambient BG windows "
          f"(cal={splits_meta['n_bg_cal_train']}, test={splits_meta['n_bg_test']})", flush=True)

    models, trident_sha = load_trident_gate_models(device)
    ledger = meta_df.copy()
    trident_ths = {}
    for mname in ["KD-896D-GBDT", "896D-GBDT", "896D-LogReg", "AST"]:
        Xin = Xast_ch0 if mname == "AST" else X896_by_ch["dev1_ch0"]
        sc, th35, th10 = predict_trident_ensemble(models, mname, Xin)
        col = f"score_{mname.lower().replace('-', '_')}"
        ledger[col] = np.round(sc, 6)
        trident_ths[mname] = {"th_35": th35, "th_10": th10, "col": col}

    # Bonus: 0-Label AST Re-Distillation on unlabeled WS training flights (flight_1, flight_11, no_drone_1)
    X896_trid, Xast_trid, y_trid = load_trident_all(device)
    clf_ast_zs = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=42))
    clf_ast_zs.fit(Xast_trid, y_trid)
    idx_ws_train = np.where(meta_df["split_role"] == "train")[0]
    pseudo_ws = clf_ast_zs.predict_proba(Xast_ch0[idx_ws_train])[:, 1]
    soft_trid = 0.35 * y_trid + 0.65 * clf_ast_zs.predict_proba(Xast_trid)[:, 1]
    reg_unlab = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=100, l2_regularization=1.0, random_state=42)
    reg_unlab.fit(np.vstack([X896_trid, X896_by_ch["dev1_ch0"][idx_ws_train]]), np.concatenate([soft_trid, pseudo_ws]))
    ledger["score_kd_gbdt_0label_redistill"] = np.round(np.clip(reg_unlab.predict(X896_by_ch["dev1_ch0"]), 0.0, 1.0), 6)

    ledger.to_csv(LEDGER_WS_PATH, index=False)
    ws_sha = sha256_file(LEDGER_WS_PATH)
    with open(LEDGER_WS_SHA_PATH, "w", encoding="utf-8") as f:
        f.write(f"{ws_sha}  ext_ws_master_ledger.csv\n")
    print(f"🔒 Exported Western Sydney Ledger ({len(ledger)} windows) | SHA-256: {ws_sha}", flush=True)

    # =========================================================================
    # E7-A: ZERO-SHOT (TRIDENT models + TRIDENT theta_a -> ALL Western Sydney)
    # =========================================================================
    print("\n" + "=" * 135)
    print("🚀 E7-A: ZERO-SHOT TRANSFER (TRIDENT Models + TRIDENT theta_a -> ALL Western Sydney Moving Flights [445 UAV vs 101 BG])")
    print("=" * 135)
    e7_rows = []
    for mname in ["KD-896D-GBDT", "896D-GBDT", "896D-LogReg", "AST"]:
        col = trident_ths[mname]["col"]
        auc = float(roc_auc_score(ledger["has_uav"], ledger[col]))
        auc_lo, auc_hi = block_bootstrap_ci(ledger, lambda b: roc_auc_score(b["has_uav"], b[col]))
        t1_or = float(np.quantile(ledger[ledger["has_uav"] == 0][col].values, 0.99))
        rec1 = float((ledger[ledger["has_uav"] == 1][col].values >= t1_or).mean() * 100.0)
        for bname, th in [("TRIDENT_bud35", trident_ths[mname]["th_35"]), ("TRIDENT_bud10", trident_ths[mname]["th_10"])]:
            tpr = float((ledger[ledger["has_uav"] == 1][col].values >= th).mean() * 100.0)
            fpr = float((ledger[ledger["has_uav"] == 0][col].values >= th).mean() * 100.0)
            e7_rows.append({
                "ws_ledger_sha256": ws_sha, "setting": "E7_ZeroShot", "eval_set": "ALL_4_Flights",
                "model": mname, "threshold_source": bname, "theta": round(th, 6),
                "auroc": round(auc, 4), "auroc_ci_lo": round(auc_lo, 4), "auroc_ci_hi": round(auc_hi, 4),
                "rec_at_1pct_oracle": round(rec1, 2), "actual_tpr_pct": round(tpr, 2),
                "actual_fpr_pct": round(fpr, 2), "fahr_10s": round(fpr / 100.0 * 360.0, 1),
            })
            print(f"{mname:<13} | {bname:<13} (th={th:.4f}) | AUROC={auc:.4f} [{auc_lo:.4f},{auc_hi:.4f}] | "
                  f"Rec@1%={rec1:5.2f}% | TPR={tpr:5.2f}% | BG FPR={fpr:5.2f}% ({fpr/100*360:5.1f} FA/hr)")

    # =========================================================================
    # E7-B: BG-ONLY RECALIBRATION (Cal on 61 train BG -> Test on held-out test_1 + test_2)
    # =========================================================================
    print("\n" + "=" * 135)
    print("🎯 E7-B: BG-ONLY RECALIBRATION (Calibrate on 61 Train BG -> Evaluate on Held-Out test_1 [Site 2] + test_2 [Site 1])")
    print("=" * 135)
    df_cal_bg = ledger[(ledger["has_uav"] == 0) & (ledger["split_role"] == "train")]
    df_test_all = ledger[ledger["split_role"] == "test"]
    df_test_site2 = ledger[(ledger["flight_id"] == "test1_flight5") | ((ledger["has_uav"] == 0) & (ledger["split_role"] == "test"))]

    e7_cal_ths = {}
    eval_models = [
        ("KD-896D-GBDT", "score_kd_896d_gbdt"),
        ("896D-GBDT", "score_896d_gbdt"),
        ("896D-LogReg", "score_896d_logreg"),
        ("AST", "score_ast"),
        ("KD-GBDT (0-Label AST Re-Distill)", "score_kd_gbdt_0label_redistill"),
    ]
    for mname, col in eval_models:
        e7_cal_ths[mname] = {}
        auc_te = float(roc_auc_score(df_test_all["has_uav"], df_test_all[col]))
        auc_lo, auc_hi = block_bootstrap_ci(df_test_all, lambda b: roc_auc_score(b["has_uav"], b[col]))
        auc_s2 = float(roc_auc_score(df_test_site2["has_uav"], df_test_site2[col]))
        t1_or = float(np.quantile(df_test_all[df_test_all["has_uav"] == 0][col].values, 0.99))
        rec1_te = float((df_test_all[df_test_all["has_uav"] == 1][col].values >= t1_or).mean() * 100.0)

        for target_fpr in [0.35, 0.10, 0.01]:
            th = float(np.quantile(df_cal_bg[col].values, 1.0 - target_fpr))
            e7_cal_ths[mname][target_fpr] = th
            tpr = float((df_test_all[df_test_all["has_uav"] == 1][col].values >= th).mean() * 100.0)
            fpr = float((df_test_all[df_test_all["has_uav"] == 0][col].values >= th).mean() * 100.0)
            e7_rows.append({
                "ws_ledger_sha256": ws_sha, "setting": "E7_BG_Recal", "eval_set": "Heldout_Test1_Test2",
                "model": mname, "threshold_source": f"WS_BG_cal_targetFPR_{int(target_fpr*100)}pct", "theta": round(th, 6),
                "auroc": round(auc_te, 4), "auroc_ci_lo": round(auc_lo, 4), "auroc_ci_hi": round(auc_hi, 4),
                "rec_at_1pct_oracle": round(rec1_te, 2), "actual_tpr_pct": round(tpr, 2),
                "actual_fpr_pct": round(fpr, 2), "fahr_10s": round(fpr / 100.0 * 360.0, 1),
                "site2_unseen_auroc": round(auc_s2, 4),
            })
            if target_fpr in (0.35, 0.10):
                print(f"{mname:<32} | Tgt={int(target_fpr*100):2d}% (th={th:.4f}) | Test AUROC={auc_te:.4f} [{auc_lo:.4f},{auc_hi:.4f}] (Site2={auc_s2:.4f}) | "
                      f"TPR={tpr:5.2f}% | BG FPR={fpr:5.2f}% ({fpr/100*360:5.1f} FA/hr)")

    pd.DataFrame(e7_rows).to_csv(os.path.join(RESULTS_DIR, "ext_ws_e7_summary.csv"), index=False)

    # =========================================================================
    # E7-C: 3D GPS DISTANCE BREAKDOWN (All 445 Moving UAV Windows vs 101 BG)
    # =========================================================================
    print("\n" + "=" * 135)
    print("📡 E7-C: 3D GPS DISTANCE BREAKDOWN (Real Moving Flights, 4 m -> 183 m)")
    print("=" * 135)
    bins = [(0, 20, "<20m"), (20, 40, "20-40m"), (40, 60, "40-60m"), (60, 80, "60-80m"),
            (80, 100, "80-100m"), (100, 130, "100-130m"), (130, 300, ">130m")]
    uav_all = ledger[ledger["has_uav"] == 1]
    bg_all = ledger[ledger["has_uav"] == 0]
    gps_rows = []
    for mname, col in [("AST", "score_ast"), ("KD-896D-GBDT", "score_kd_896d_gbdt"),
                       ("KD-GBDT (0-Label AST Re-Distill)", "score_kd_gbdt_0label_redistill")]:
        th35 = e7_cal_ths[mname][0.35]
        th10 = e7_cal_ths[mname][0.10]
        for lo, hi, lbl in bins:
            sub = uav_all[(uav_all["dist_3d_m"] >= lo) & (uav_all["dist_3d_m"] < hi)]
            if len(sub) == 0:
                continue
            auc = float(roc_auc_score(np.concatenate([np.ones(len(sub)), np.zeros(len(bg_all))]),
                                      np.concatenate([sub[col].values, bg_all[col].values])))
            gps_rows.append({
                "ws_ledger_sha256": ws_sha, "model": mname, "dist_bin": lbl, "n_win": len(sub),
                "mean_speed_mps": round(float(sub["speed_mps"].mean()), 2),
                "auroc_vs_all_bg": round(auc, 4),
                "tpr_at_bg35": round(float((sub[col].values >= th35).mean() * 100.0), 2),
                "tpr_at_bg10": round(float((sub[col].values >= th10).mean() * 100.0), 2),
            })
    df_gps = pd.DataFrame(gps_rows)
    df_gps.to_csv(os.path.join(RESULTS_DIR, "ext_ws_e7_gps_distance.csv"), index=False)
    print(df_gps.to_string(index=False))

    # =========================================================================
    # CROSS-CHANNEL SENSITIVITY (dev1_ch0, dev1_ch2, dev1_ch4, dev2_ch0)
    # =========================================================================
    print("\n" + "=" * 135)
    print("🎙️ WESTERN SYDNEY CROSS-CHANNEL FLUCTUATION (KD-896D-GBDT across 4 Channels)")
    print("=" * 135)
    ch_rows = []
    for cname, _, _ in WS_CHANNELS:
        sc, th35_tr, _ = predict_trident_ensemble(models, "KD-896D-GBDT", X896_by_ch[cname])
        auc = float(roc_auc_score(meta_df["has_uav"], sc))
        tpr_zs = float((sc[meta_df["has_uav"] == 1] >= th35_tr).mean() * 100.0)
        fpr_zs = float((sc[meta_df["has_uav"] == 0] >= th35_tr).mean() * 100.0)
        ch_rows.append({"ws_ledger_sha256": ws_sha, "channel": cname, "auroc": round(auc, 4),
                        "e2_tpr_pct": round(tpr_zs, 2), "e2_fpr_pct": round(fpr_zs, 2)})
    df_ch = pd.DataFrame(ch_rows)
    df_ch.to_csv(os.path.join(RESULTS_DIR, "ext_ws_channel_sensitivity.csv"), index=False)
    print(df_ch.to_string(index=False))
    print("\n✅ E7 Western Sydney Evaluation COMPLETE!")


if __name__ == "__main__":
    main()
