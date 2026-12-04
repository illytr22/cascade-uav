"""
Export STM32 Acoustic Gate Package (E0 & E1):
  1. Fixed trained KD-896D-GBDT model (seed=42, fold=1) + threshold theta_a (budget 35%)
  2. Exact (128 x 513) Mel filterbank matrix (.npy + C header .h)
  3. Zero-dependency pure C99 inference code (kd_gbdt_model.h / kd_gbdt_model.c)
  4. 100 x 1-second test vectors (50 Drone + 50 Background):
       raw 16 kHz int16 PCM + Python 896-D features + Python scores & decisions
  5. Standalone C verifier (verify_c_model.c) compiled & verified against Python via gcc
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

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from cascade.p1_improve_deployable_gate import get_ordered_all_samples
from hardware_handoff.e0_e1_acoustic_gate.extract_896d_spec import (
    extract_896d_from_int16, get_mel_filterbank_matrix, SAMPLE_RATE, WINDOW_SAMPLES_1S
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


def export_histgbdt_to_c99(model, theta_a, out_h, out_c):
    baseline = float(np.asarray(model._baseline_prediction).ravel()[0])
    n_trees = len(model._predictors)
    total_nodes = sum(len(p[0].nodes) for p in model._predictors)

    h_code = f"""#ifndef KD_GBDT_MODEL_H
#define KD_GBDT_MODEL_H

#include <stdint.h>

#define KD_GBDT_NUM_FEATURES 896
#define KD_GBDT_NUM_TREES    {n_trees}
#define KD_GBDT_TOTAL_NODES  {total_nodes}
#define KD_GBDT_THETA_A      {theta_a:.9g}f   /* Budget FPR <= 35% (fold 1, seed 42) */

/* Returns clipped gate score in [0.0f, 1.0f] */
float kd_gbdt_predict(const float x[KD_GBDT_NUM_FEATURES]);

/* Returns 1 (WAKE RF/CAM) if score >= KD_GBDT_THETA_A, else 0 (SLEEP) */
int kd_gbdt_decide(const float x[KD_GBDT_NUM_FEATURES]);

#endif /* KD_GBDT_MODEL_H */
"""
    with open(out_h, "w", encoding="utf-8") as f:
        f.write(h_code)

    lines = [
        '#include "kd_gbdt_model.h"',
        "",
        "float kd_gbdt_predict(const float x[KD_GBDT_NUM_FEATURES]) {",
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
        "int kd_gbdt_decide(const float x[KD_GBDT_NUM_FEATURES]) {",
        "    return (kd_gbdt_predict(x) >= KD_GBDT_THETA_A) ? 1 : 0;",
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


def load_1s_int16(audio_path):
    w, sr = sf.read(audio_path, dtype="float32")
    if w.ndim > 1:
        w = np.mean(w, axis=1)
    if sr != SAMPLE_RATE:
        w = librosa.resample(w, orig_sr=sr, target_sr=SAMPLE_RATE)
    # Take middle 1-second window (seconds 2.0..3.0 if clip >= 3s, else start) for rich signal
    start = SAMPLE_RATE * 2 if len(w) >= SAMPLE_RATE * 3 else 0
    seg = w[start:start + WINDOW_SAMPLES_1S]
    if len(seg) < WINDOW_SAMPLES_1S:
        seg = np.pad(seg, (0, WINDOW_SAMPLES_1S - len(seg)))
    seg_int16 = np.clip(np.round(seg * 32767.0), -32768, 32767).astype(np.int16)
    return seg_int16


def main():
    ckpt_path = os.path.join(REPO_ROOT, "cascade", "checkpoints", "kd_896d_gbdt_5fold.joblib")
    ckpt = joblib.load(ckpt_path)
    f1 = ckpt["folds"]["fold_1"]
    model = f1["model"]
    theta_a = float(f1["thresholds"]["budget_35"])

    # 1. Save single fixed fold-1 model + metadata
    single_model_path = os.path.join(SCRIPT_DIR, "kd_gbdt_fold1_seed42.joblib")
    joblib.dump({
        "model": model,
        "seed": 42,
        "fold": 1,
        "theta_a_budget35": theta_a,
        "all_thresholds": f1["thresholds"],
        "val_sessions": f1["val_sessions"],
        "ledger_sha256": ckpt["ledger_sha256"],
    }, single_model_path, compress=3)

    # 2. Export Mel filterbank (.npy + .h)
    fb = get_mel_filterbank_matrix()
    np.save(os.path.join(SCRIPT_DIR, "mel_filterbank_128x513.npy"), fb)
    export_mel_filterbank_header(fb, os.path.join(SCRIPT_DIR, "mel_filterbank_128x513.h"))

    # 3. Export pure C99 GBDT model
    out_h = os.path.join(SCRIPT_DIR, "kd_gbdt_model.h")
    out_c = os.path.join(SCRIPT_DIR, "kd_gbdt_model.c")
    n_trees, total_nodes = export_histgbdt_to_c99(model, theta_a, out_h, out_c)
    print(f"✅ Exported pure C99 model: {n_trees} trees, {total_nodes} nodes -> {out_c}")

    # 4. Generate 100 x 1-second test vectors (50 Drone + 50 Background, prioritizing fold_1 val sessions)
    base_dir = os.environ.get("TRIDENT_DATASET_DIR", os.path.join(REPO_ROOT, "Dataset"))
    all_samples = get_ordered_all_samples(base_dir)
    val_sess_set = set(f1["val_sessions"])

    # Sort so fold_1 validation sessions come first, then remaining sessions deterministically
    drones = sorted([s for s in all_samples if s["label"] == 1],
                    key=lambda s: (0 if s["group"] in val_sess_set else 1, s["group"], s["clip_id"]))
    bgs = sorted([s for s in all_samples if s["label"] == 0],
                 key=lambda s: (0 if s["group"] in val_sess_set else 1, s["group"], s["clip_id"]))

    selected = drones[:50] + bgs[:50]
    assert len(selected) == 100

    audio_arr = np.zeros((100, WINDOW_SAMPLES_1S), dtype=np.int16)
    feat_arr = np.zeros((100, 896), dtype=np.float32)
    scores_py = np.zeros(100, dtype=np.float32)
    decs_py = np.zeros(100, dtype=np.int32)
    labels = np.zeros(100, dtype=np.int32)
    clip_ids = []
    sessions = []
    in_val = []

    for i, s in enumerate(selected):
        a16 = load_1s_int16(s["audio_path"])
        f896 = extract_896d_from_int16(a16)
        sc = float(np.clip(model.predict(f896.reshape(1, -1))[0], 0.0, 1.0))
        dec = 1 if sc >= theta_a else 0

        audio_arr[i] = a16
        feat_arr[i] = f896
        scores_py[i] = sc
        decs_py[i] = dec
        labels[i] = int(s["label"])
        clip_ids.append(s["clip_id"])
        sessions.append(s["group"])
        in_val.append(1 if s["group"] in val_sess_set else 0)

    npz_path = os.path.join(SCRIPT_DIR, "test_vectors_100.npz")
    np.savez_compressed(
        npz_path,
        audio_int16=audio_arr,
        feat_896=feat_arr,
        score_python=scores_py,
        decision_python=decs_py,
        label=labels,
        clip_id=np.array(clip_ids),
        session=np.array(sessions),
        in_fold1_val=np.array(in_val, dtype=np.int32),
        theta_a=np.float32(theta_a),
        sample_rate=np.int32(SAMPLE_RATE),
    )

    df_sum = pd.DataFrame({
        "idx": np.arange(100),
        "clip_id": clip_ids,
        "session": sessions,
        "in_fold1_val": in_val,
        "label": labels,
        "score_python": np.round(scores_py, 6),
        "decision_python": decs_py,
    })
    df_sum.to_csv(os.path.join(SCRIPT_DIR, "test_vectors_100_summary.csv"), index=False)

    # Also write binary float32 dump for C verification + sample0 C header
    feat_bin = os.path.join(SCRIPT_DIR, "_verify_feats_100.bin")
    scores_bin = os.path.join(SCRIPT_DIR, "_verify_scores_100.bin")
    feat_arr.astype(np.float32).tofile(feat_bin)
    scores_py.astype(np.float32).tofile(scores_bin)

    verify_c = os.path.join(SCRIPT_DIR, "verify_c_model.c")
    with open(verify_c, "w", encoding="utf-8") as f:
        f.write(r'''#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "kd_gbdt_model.h"

int main(int argc, char **argv) {
    const char *feat_path = (argc > 1) ? argv[1] : "_verify_feats_100.bin";
    const char *score_path = (argc > 2) ? argv[2] : "_verify_scores_100.bin";

    FILE *ff = fopen(feat_path, "rb");
    FILE *fs = fopen(score_path, "rb");
    if (!ff || !fs) {
        fprintf(stderr, "Failed to open binary test files.\n");
        return 1;
    }

    float feats[100][KD_GBDT_NUM_FEATURES];
    float py_scores[100];
    if (fread(feats, sizeof(float), 100 * KD_GBDT_NUM_FEATURES, ff) != 100 * KD_GBDT_NUM_FEATURES) return 2;
    if (fread(py_scores, sizeof(float), 100, fs) != 100) return 3;
    fclose(ff);
    fclose(fs);

    float max_diff = 0.0f;
    int dec_match = 0;
    for (int i = 0; i < 100; ++i) {
        float c_sc = kd_gbdt_predict(feats[i]);
        int c_dec = kd_gbdt_decide(feats[i]);
        int py_dec = (py_scores[i] >= KD_GBDT_THETA_A) ? 1 : 0;
        float diff = fabsf(c_sc - py_scores[i]);
        if (diff > max_diff) max_diff = diff;
        if (c_dec == py_dec) dec_match++;
    }

    printf("C99 Verification on 100 test vectors: max_abs_diff=%.3e, decision_match=%d/100\n",
           max_diff, dec_match);
    return (max_diff < 1e-5f && dec_match == 100) ? 0 : 4;
}
''')

    # Compile and run C99 verification!
    exe_path = os.path.join(SCRIPT_DIR, "_verify_c_model")
    subprocess.run(["gcc", "-O2", "-std=c99", out_c, verify_c, "-lm", "-o", exe_path], check=True)
    res = subprocess.run([exe_path, feat_bin, scores_bin], check=True, capture_output=True, text=True)
    print(f"🔬 {res.stdout.strip()}")

    # Clean up temporary binary & executable
    for tmp in [exe_path, feat_bin, scores_bin]:
        if os.path.exists(tmp):
            os.remove(tmp)

    meta = {
        "model": "KD-896D-GBDT (HistGradientBoostingRegressor)",
        "seed": 42,
        "fold": 1,
        "ledger_sha256": ckpt["ledger_sha256"],
        "budget_fpr": 0.35,
        "theta_a_budget35": theta_a,
        "all_budget_thresholds": f1["thresholds"],
        "n_trees": n_trees,
        "total_nodes": total_nodes,
        "window_sec": 1.0,
        "sample_rate": SAMPLE_RATE,
        "n_test_vectors": 100,
        "test_vectors_drone_wake_rate_pct": round(float(decs_py[labels == 1].mean() * 100.0), 1),
        "test_vectors_bg_wake_rate_pct": round(float(decs_py[labels == 0].mean() * 100.0), 1),
        "c99_verification": res.stdout.strip(),
    }
    with open(os.path.join(SCRIPT_DIR, "gate_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"✅ Part 1 complete! Drone wake={meta['test_vectors_drone_wake_rate_pct']}%, BG wake={meta['test_vectors_bg_wake_rate_pct']}%")


if __name__ == "__main__":
    main()
