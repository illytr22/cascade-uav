"""
Export STM32 Acoustic Gate Package (E0 & E1) — BOTH Matched Window Variants:

  A. Main Paper 10-Second Model (canonical Table 1A / Table 2A: 95.05% EffRec):
       - Model       : kd_gbdt_fold1_seed42.joblib (from cascade/checkpoints/kd_896d_gbdt_5fold.joblib)
       - C99 code    : kd_gbdt_model.h / kd_gbdt_model.c (100 trees, 1,008 nodes)
       - Threshold   : theta_a = 0.219239 (inner-4-fold OOF calibrated on 10-s clips, budget FPR <= 35%)
       - Test vectors: test_vectors_100_10s.npz (100 x 10-s clips = 160,000 samples each, 50 Drone + 50 BG)

  B. Low-Latency 1-Second Variant (Table 2B 1-s window: 90.23% EffRec, 0.99 ms ARM64):
       - Model       : kd_gbdt_1s_fold1_seed42.joblib (trained & OOF-calibrated strictly on 1-s windows!)
       - C99 code    : kd_gbdt_1s_model.h / kd_gbdt_1s_model.c
       - Threshold   : theta_a_1s (inner-4-fold OOF calibrated on 1-s windows, budget FPR <= 35%)
       - Test vectors: test_vectors_100_1s.npz (100 x 1-s clips = 16,000 samples each, 50 Drone + 50 BG)

  Both variants are compiled and verified against Python via `gcc -O2 -std=c99`
  (asserting max_abs_diff < 1e-5 and 100/100 identical decisions).
"""

import os
import sys
import json
import subprocess
import joblib
import numpy as np
import pandas as pd
import soundfile as sf
import librosa
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.ensemble import HistGradientBoostingRegressor

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from cascade.p1_improve_deployable_gate import (
    get_ordered_all_samples, extract_or_load_features,
    compute_leak_free_teacher_logits, calibrate_th_from_oof
)
from hardware_handoff.e0_e1_acoustic_gate.extract_896d_spec import (
    extract_896d_from_int16, extract_896d_streaming_ref, get_mel_filterbank_matrix,
    SAMPLE_RATE, WINDOW_SAMPLES_10S, WINDOW_SAMPLES_1S
)


def emit_tree_c(nodes, idx, indent="    "):
    n = nodes[idx]
    if n["is_leaf"]:
        return f"{indent}acc += {float(n['value']):.9g}f;\n"
    fidx = int(n["feature_idx"])
    thr = float(n["num_threshold"])
    left = int(n["left"])
    right = int(n["right"])
    s = f"{indent}if (x[{fidx}] <= {thr:.9g}f) {{\n"
    s += emit_tree_c(nodes, left, indent + "    ")
    s += f"{indent}}} else {{\n"
    s += emit_tree_c(nodes, right, indent + "    ")
    s += f"{indent}}}\n"
    return s


def export_histgbdt_to_c99(model, theta_a, out_h, out_c, guard_name, fn_prefix, comment):
    baseline = float(np.asarray(model._baseline_prediction).ravel()[0])
    n_trees = len(model._predictors)
    total_nodes = sum(len(p[0].nodes) for p in model._predictors)

    h_code = f"""#ifndef {guard_name}
#define {guard_name}

#include <stdint.h>

#define {fn_prefix.upper()}_NUM_FEATURES 896
#define {fn_prefix.upper()}_NUM_TREES    {n_trees}
#define {fn_prefix.upper()}_TOTAL_NODES  {total_nodes}
#define {fn_prefix.upper()}_THETA_A      {theta_a:.9g}f   /* {comment} */

/* Returns clipped gate score in [0.0f, 1.0f] */
float {fn_prefix}_predict(const float x[896]);

/* Returns 1 (WAKE) if score >= THETA_A, else 0 (SLEEP) */
int {fn_prefix}_decide(const float x[896]);

#endif /* {guard_name} */
"""
    with open(out_h, "w", encoding="utf-8") as f:
        f.write(h_code)

    hdr_basename = os.path.basename(out_h)
    lines = [
        f'#include "{hdr_basename}"',
        "",
        f"float {fn_prefix}_predict(const float x[896]) {{",
        f"    float acc = {baseline:.9g}f;",
        "",
    ]
    for ti, pred_arr in enumerate(model._predictors):
        nodes = pred_arr[0].nodes
        lines.append(f"    /* Tree {ti} */")
        lines.append(emit_tree_c(nodes, 0, "    ").rstrip("\n"))
    lines.extend([
        "",
        "    if (acc < 0.0f) acc = 0.0f;",
        "    if (acc > 1.0f) acc = 1.0f;",
        "    return acc;",
        "}",
        "",
        f"int {fn_prefix}_decide(const float x[896]) {{",
        f"    return ({fn_prefix}_predict(x) >= {fn_prefix.upper()}_THETA_A) ? 1 : 0;",
        "}",
        "",
    ])
    with open(out_c, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    return n_trees, total_nodes


def export_mel_filterbank_header(fb, out_h):
    rows, cols = fb.shape
    with open(out_h, "w", encoding="utf-8") as f:
        f.write("#ifndef MEL_FILTERBANK_128X513_H\n#define MEL_FILTERBANK_128X513_H\n\n")
        f.write(f"#define MEL_N_MELS {rows}\n#define MEL_N_BINS {cols}\n\n")
        f.write("/* Exact torchaudio HTK Mel filterbank (sr=16000, n_fft=1024, norm=None) */\n")
        f.write(f"static const float MEL_FB[{rows}][{cols}] = {{\n")
        for r in range(rows):
            vals = ", ".join(f"{v:.7g}f" if v != 0.0 else "0.0f" for v in fb[r])
            f.write(f"    {{{vals}}},\n")
        f.write("};\n\n#endif /* MEL_FILTERBANK_128X513_H */\n")


def load_pcm_int16(audio_path, target_samples, offset_samples=0):
    w, sr = sf.read(audio_path, dtype="float32")
    if w.ndim > 1:
        w = np.mean(w, axis=1)
    if sr != SAMPLE_RATE:
        w = librosa.resample(w, orig_sr=sr, target_sr=SAMPLE_RATE)
    start = offset_samples if len(w) >= offset_samples + target_samples else 0
    seg = w[start:start + target_samples]
    if len(seg) < target_samples:
        seg = np.pad(seg, (0, target_samples - len(seg)))
    return np.clip(np.round(seg * 32767.0), -32768, 32767).astype(np.int16)


def verify_c99(out_c, out_h, fn_prefix, feat_arr, scores_py):
    feat_bin = os.path.join(SCRIPT_DIR, f"_tmp_feats_{fn_prefix}.bin")
    scores_bin = os.path.join(SCRIPT_DIR, f"_tmp_scores_{fn_prefix}.bin")
    verify_c = os.path.join(SCRIPT_DIR, f"verify_{fn_prefix}.c")
    exe_path = os.path.join(SCRIPT_DIR, f"_tmp_verify_{fn_prefix}")

    feat_arr.astype(np.float32).tofile(feat_bin)
    scores_py.astype(np.float32).tofile(scores_bin)

    hdr_name = os.path.basename(out_h)
    with open(verify_c, "w", encoding="utf-8") as f:
        f.write(f'''#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "{hdr_name}"

int main(int argc, char **argv) {{
    const char *feat_path = (argc > 1) ? argv[1] : "_tmp_feats.bin";
    const char *score_path = (argc > 2) ? argv[2] : "_tmp_scores.bin";
    FILE *ff = fopen(feat_path, "rb");
    FILE *fs = fopen(score_path, "rb");
    if (!ff || !fs) return 1;

    float feats[100][896];
    float py_scores[100];
    if (fread(feats, sizeof(float), 100 * 896, ff) != 100 * 896) return 2;
    if (fread(py_scores, sizeof(float), 100, fs) != 100) return 3;
    fclose(ff); fclose(fs);

    float max_diff = 0.0f;
    int dec_match = 0;
    for (int i = 0; i < 100; ++i) {{
        float c_sc = {fn_prefix}_predict(feats[i]);
        int c_dec = {fn_prefix}_decide(feats[i]);
        int py_dec = (py_scores[i] >= {fn_prefix.upper()}_THETA_A) ? 1 : 0;
        float diff = fabsf(c_sc - py_scores[i]);
        if (diff > max_diff) max_diff = diff;
        if (c_dec == py_dec) dec_match++;
    }}
    printf("{fn_prefix} C99 verification (100 vectors): max_abs_diff=%.3e, decision_match=%d/100\\n",
           max_diff, dec_match);
    return (max_diff < 1e-5f && dec_match == 100) ? 0 : 4;
}}
''')
    subprocess.run(["gcc", "-O2", "-std=c99", out_c, verify_c, "-lm", "-o", exe_path], check=True)
    res = subprocess.run([exe_path, feat_bin, scores_bin], check=True, capture_output=True, text=True)
    for tmp in [exe_path, feat_bin, scores_bin]:
        if os.path.exists(tmp):
            os.remove(tmp)
    return res.stdout.strip()


def train_1s_fold1_model(all_samples):
    """Train dedicated 1-second window KD-896D-GBDT on exact fold=1, seed=42 using X_896_win1s."""
    import torch
    device = torch.device("cpu")
    X_ast_10s, _, X_896_win1s, _, _ = extract_or_load_features(all_samples, device)
    y_all = np.array([int(s["label"]) for s in all_samples], dtype=int)
    groups_all = np.array([str(s["group"]) for s in all_samples])

    sgkf = StratifiedGroupKFold(n_splits=5)
    tr_idx, va_idx = list(sgkf.split(np.arange(len(all_samples)), y_all, groups_all))[0]

    y_tr, g_tr = y_all[tr_idx], groups_all[tr_idx]
    teacher_tr = compute_leak_free_teacher_logits(X_ast_10s[tr_idx], y_tr, g_tr)
    soft_y_tr = 0.35 * y_tr + 0.65 * (1.0 / (1.0 + np.exp(-teacher_tr / 2.0)))

    # Expand each 10-s clip into 10 x 1-s windows for training & inner-4-fold OOF calibration
    # X_896_win1s shape: (277, 10, 896)
    inner = StratifiedGroupKFold(n_splits=4)
    oof_1s_scores = np.zeros((len(tr_idx), 10), dtype=np.float64)
    for itr, iva in inner.split(tr_idx, y_tr, g_tr):
        X_itr = X_896_win1s[tr_idx[itr]].reshape(-1, 896)
        y_itr_soft = np.repeat(soft_y_tr[itr], 10)
        r = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=100, l2_regularization=1.0, random_state=42)
        r.fit(X_itr, y_itr_soft)
        X_iva = X_896_win1s[tr_idx[iva]].reshape(-1, 896)
        oof_1s_scores[iva] = np.clip(r.predict(X_iva), 0.0, 1.0).reshape(-1, 10)

    # Calibrate 1-s threshold at budget FPR <= 35% on individual 1-s negative windows
    y_tr_win = np.repeat(y_tr, 10)
    oof_tr_win = oof_1s_scores.reshape(-1)
    theta_a_1s = float(calibrate_th_from_oof(y_tr_win, oof_tr_win, budget_fpr=0.35))

    # Fit full fold-1 1-s model
    X_tr_full = X_896_win1s[tr_idx].reshape(-1, 896)
    y_tr_full_soft = np.repeat(soft_y_tr, 10)
    model_1s = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=100, l2_regularization=1.0, random_state=42)
    model_1s.fit(X_tr_full, y_tr_full_soft)
    return model_1s, theta_a_1s


def main():
    ckpt_path = os.path.join(REPO_ROOT, "cascade", "checkpoints", "kd_896d_gbdt_5fold.joblib")
    ckpt = joblib.load(ckpt_path)
    f1 = ckpt["folds"]["fold_1"]
    model_10s = f1["model"]
    theta_a_10s = float(f1["thresholds"]["budget_35"])

    # Export Mel filterbank (.npy + .h)
    fb = get_mel_filterbank_matrix()
    np.save(os.path.join(SCRIPT_DIR, "mel_filterbank_128x513.npy"), fb)
    export_mel_filterbank_header(fb, os.path.join(SCRIPT_DIR, "mel_filterbank_128x513.h"))

    # Select 100 deterministic clips (50 Drone + 50 Background, prioritizing fold_1 val sessions)
    base_dir = os.environ.get("TRIDENT_DATASET_DIR", os.path.join(REPO_ROOT, "Dataset"))
    all_samples = get_ordered_all_samples(base_dir)
    val_sess_set = set(f1["val_sessions"])
    drones = sorted([s for s in all_samples if s["label"] == 1],
                    key=lambda s: (0 if s["group"] in val_sess_set else 1, s["group"], s["clip_id"]))
    bgs = sorted([s for s in all_samples if s["label"] == 0],
                 key=lambda s: (0 if s["group"] in val_sess_set else 1, s["group"], s["clip_id"]))
    selected = drones[:50] + bgs[:50]
    labels = np.array([int(s["label"]) for s in selected], dtype=np.int32)
    clip_ids = np.array([s["clip_id"] for s in selected])
    sessions = np.array([s["group"] for s in selected])
    in_val = np.array([1 if s["group"] in val_sess_set else 0 for s in selected], dtype=np.int32)

    # =========================================================================
    # A. MAIN PAPER 10-SECOND MODEL (matches Table 1A / Table 2A: 95.05% EffRec)
    # =========================================================================
    joblib.dump({
        "model": model_10s, "window_sec": 10.0, "seed": 42, "fold": 1,
        "theta_a_budget35": theta_a_10s, "all_thresholds": f1["thresholds"],
        "val_sessions": f1["val_sessions"], "ledger_sha256": ckpt["ledger_sha256"],
    }, os.path.join(SCRIPT_DIR, "kd_gbdt_fold1_seed42.joblib"), compress=3)

    h10 = os.path.join(SCRIPT_DIR, "kd_gbdt_model.h")
    c10 = os.path.join(SCRIPT_DIR, "kd_gbdt_model.c")
    n_t10, n_n10 = export_histgbdt_to_c99(
        model_10s, theta_a_10s, h10, c10, "KD_GBDT_MODEL_H", "kd_gbdt",
        "10-s main paper model, Budget FPR <= 35% (fold 1, seed 42)"
    )

    audio_10s = np.zeros((100, WINDOW_SAMPLES_10S), dtype=np.int16)
    feat_10s = np.zeros((100, 896), dtype=np.float32)
    sc_10s = np.zeros(100, dtype=np.float32)
    dec_10s = np.zeros(100, dtype=np.int32)
    stream_dec_match = 0

    for i, s in enumerate(selected):
        a16 = load_pcm_int16(s["audio_path"], WINDOW_SAMPLES_10S, offset_samples=0)
        f896 = extract_896d_from_int16(a16)
        sc = float(np.clip(model_10s.predict(f896.reshape(1, -1))[0], 0.0, 1.0))
        dec = 1 if sc >= theta_a_10s else 0

        # Check streaming-vs-batch decision agreement
        f_st = extract_896d_streaming_ref(a16)
        sc_st = float(np.clip(model_10s.predict(f_st.reshape(1, -1))[0], 0.0, 1.0))
        if (1 if sc_st >= theta_a_10s else 0) == dec:
            stream_dec_match += 1

        audio_10s[i], feat_10s[i], sc_10s[i], dec_10s[i] = a16, f896, sc, dec

    # Remove old mismatched 1-s file if present
    old_npz = os.path.join(SCRIPT_DIR, "test_vectors_100.npz")
    if os.path.exists(old_npz):
        os.remove(old_npz)
    old_vc = os.path.join(SCRIPT_DIR, "verify_c_model.c")
    if os.path.exists(old_vc):
        os.remove(old_vc)

    np.savez_compressed(
        os.path.join(SCRIPT_DIR, "test_vectors_100_10s.npz"),
        audio_int16=audio_10s, feat_896=feat_10s, score_python=sc_10s, decision_python=dec_10s,
        label=labels, clip_id=clip_ids, session=sessions, in_fold1_val=in_val,
        theta_a=np.float32(theta_a_10s), sample_rate=np.int32(SAMPLE_RATE), window_sec=np.float32(10.0),
    )
    pd.DataFrame({
        "idx": np.arange(100), "clip_id": clip_ids, "session": sessions, "in_fold1_val": in_val,
        "label": labels, "score_python": np.round(sc_10s, 6), "decision_python": dec_10s,
    }).to_csv(os.path.join(SCRIPT_DIR, "test_vectors_100_10s_summary.csv"), index=False)

    ver_10s = verify_c99(c10, h10, "kd_gbdt", feat_10s, sc_10s)
    print(f"🔬 [10-s Main] {ver_10s}")
    print(f"   10-s Drone wake={dec_10s[labels==1].mean()*100:.1f}% | BG wake={dec_10s[labels==0].mean()*100:.1f}% | "
          f"BG wake (val-only)={dec_10s[(labels==0)&(in_val==1)].mean()*100:.1f}% | Streaming match={stream_dec_match}/100")

    # =========================================================================
    # B. DEDICATED 1-SECOND VARIANT (matches Table 2B 1-s window: 90.23% EffRec)
    # =========================================================================
    model_1s, theta_a_1s = train_1s_fold1_model(all_samples)
    joblib.dump({
        "model": model_1s, "window_sec": 1.0, "seed": 42, "fold": 1,
        "theta_a_budget35": theta_a_1s, "val_sessions": f1["val_sessions"],
        "ledger_sha256": ckpt["ledger_sha256"],
    }, os.path.join(SCRIPT_DIR, "kd_gbdt_1s_fold1_seed42.joblib"), compress=3)

    h1 = os.path.join(SCRIPT_DIR, "kd_gbdt_1s_model.h")
    c1 = os.path.join(SCRIPT_DIR, "kd_gbdt_1s_model.c")
    n_t1, n_n1 = export_histgbdt_to_c99(
        model_1s, theta_a_1s, h1, c1, "KD_GBDT_1S_MODEL_H", "kd_gbdt_1s",
        "1-s low-latency variant, Budget FPR <= 35% (fold 1, seed 42)"
    )

    audio_1s = np.zeros((100, WINDOW_SAMPLES_1S), dtype=np.int16)
    feat_1s = np.zeros((100, 896), dtype=np.float32)
    sc_1s = np.zeros(100, dtype=np.float32)
    dec_1s = np.zeros(100, dtype=np.int32)

    for i, s in enumerate(selected):
        a16 = load_pcm_int16(s["audio_path"], WINDOW_SAMPLES_1S, offset_samples=SAMPLE_RATE * 2)
        f896 = extract_896d_from_int16(a16)
        sc = float(np.clip(model_1s.predict(f896.reshape(1, -1))[0], 0.0, 1.0))
        dec = 1 if sc >= theta_a_1s else 0
        audio_1s[i], feat_1s[i], sc_1s[i], dec_1s[i] = a16, f896, sc, dec

    np.savez_compressed(
        os.path.join(SCRIPT_DIR, "test_vectors_100_1s.npz"),
        audio_int16=audio_1s, feat_896=feat_1s, score_python=sc_1s, decision_python=dec_1s,
        label=labels, clip_id=clip_ids, session=sessions, in_fold1_val=in_val,
        theta_a=np.float32(theta_a_1s), sample_rate=np.int32(SAMPLE_RATE), window_sec=np.float32(1.0),
    )
    pd.DataFrame({
        "idx": np.arange(100), "clip_id": clip_ids, "session": sessions, "in_fold1_val": in_val,
        "label": labels, "score_python": np.round(sc_1s, 6), "decision_python": dec_1s,
    }).to_csv(os.path.join(SCRIPT_DIR, "test_vectors_100_1s_summary.csv"), index=False)

    ver_1s = verify_c99(c1, h1, "kd_gbdt_1s", feat_1s, sc_1s)
    print(f"🔬 [1-s Variant] {ver_1s}")
    print(f"   1-s Drone wake={dec_1s[labels==1].mean()*100:.1f}% | BG wake={dec_1s[labels==0].mean()*100:.1f}% | "
          f"BG wake (val-only)={dec_1s[(labels==0)&(in_val==1)].mean()*100:.1f}%")

    # Remove stale summary csv
    old_sum = os.path.join(SCRIPT_DIR, "test_vectors_100_summary.csv")
    if os.path.exists(old_sum):
        os.remove(old_sum)

    meta = {
        "ledger_sha256": ckpt["ledger_sha256"],
        "seed": 42, "fold": 1, "budget_fpr": 0.35, "sample_rate": SAMPLE_RATE,
        "main_10s_model": {
            "paper_table_ref": "Table 1A / Table 2A (95.05% EffRec)",
            "window_sec": 10.0, "window_samples": WINDOW_SAMPLES_10S,
            "theta_a_budget35": theta_a_10s, "all_budget_thresholds": f1["thresholds"],
            "n_trees": n_t10, "total_nodes": n_n10,
            "c_files": ["kd_gbdt_model.h", "kd_gbdt_model.c"],
            "test_vectors": "test_vectors_100_10s.npz",
            "drone_wake_rate_pct": round(float(dec_10s[labels == 1].mean() * 100.0), 1),
            "bg_wake_rate_pct": round(float(dec_10s[labels == 0].mean() * 100.0), 1),
            "bg_wake_rate_val_only_pct": round(float(dec_10s[(labels == 0) & (in_val == 1)].mean() * 100.0), 1),
            "streaming_vs_batch_decision_match": f"{stream_dec_match}/100",
            "c99_verification": ver_10s,
        },
        "variant_1s_model": {
            "paper_table_ref": "Table 2B 1-s Window Variant (90.23% EffRec)",
            "window_sec": 1.0, "window_samples": WINDOW_SAMPLES_1S,
            "theta_a_budget35": theta_a_1s,
            "n_trees": n_t1, "total_nodes": n_n1,
            "c_files": ["kd_gbdt_1s_model.h", "kd_gbdt_1s_model.c"],
            "test_vectors": "test_vectors_100_1s.npz",
            "drone_wake_rate_pct": round(float(dec_1s[labels == 1].mean() * 100.0), 1),
            "bg_wake_rate_pct": round(float(dec_1s[labels == 0].mean() * 100.0), 1),
            "bg_wake_rate_val_only_pct": round(float(dec_1s[(labels == 0) & (in_val == 1)].mean() * 100.0), 1),
            "c99_verification": ver_1s,
        },
    }
    with open(os.path.join(SCRIPT_DIR, "gate_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print("✅ Exported BOTH matched 10-s main & 1-s variant STM32 packages!")


if __name__ == "__main__":
    main()
