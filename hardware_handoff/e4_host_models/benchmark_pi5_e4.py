"""
Raspberry Pi 5 Host Inference Verification & 100-Run Latency Benchmark (Experiment E4)
======================================================================================
Only requires: torch, numpy, pandas (no training codebase needed).

Usage on Raspberry Pi 5:
  python3 benchmark_pi5_e4.py --threads 1
  python3 benchmark_pi5_e4.py --threads 4
"""

import os
import time
import argparse
import numpy as np
import pandas as pd
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def bench_model(fn, warmup=20, runs=100):
    with torch.no_grad():
        for _ in range(warmup):
            fn()
        lat_ms = []
        for _ in range(runs):
            t0 = time.perf_counter()
            fn()
            lat_ms.append((time.perf_counter() - t0) * 1000.0)
    return np.array(lat_ms, dtype=np.float64)


def main():
    parser = argparse.ArgumentParser(description="E4 Host Model Parity & 100-Run Latency Benchmark")
    parser.add_argument("--threads", type=int, default=1, help="PyTorch CPU intra-op threads (1 or 4)")
    parser.add_argument("--warmup", type=int, default=20, help="Warmup iterations")
    parser.add_argument("--runs", type=int, default=100, help="Timed consecutive runs")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    print(f"🖥️  E4 Benchmark | torch={torch.__version__} | threads={args.threads} | warmup={args.warmup} | runs={args.runs}")

    m_rf = torch.jit.load(os.path.join(SCRIPT_DIR, "rf_fastpath.ts.pt"), map_location="cpu").eval()
    m_ac = torch.jit.load(os.path.join(SCRIPT_DIR, "cam_ac_fusion.ts.pt"), map_location="cpu").eval()
    m_tri = torch.jit.load(os.path.join(SCRIPT_DIR, "tri_fusion.ts.pt"), map_location="cpu").eval()

    # 1. Verify numerical parity on 10 reference samples
    d = np.load(os.path.join(SCRIPT_DIR, "sample_io_10.npz"))
    A = torch.from_numpy(d["audio"])
    R = torch.from_numpy(d["rf"])
    C = torch.from_numpy(d["cam_roi"])

    with torch.no_grad():
        out_rf = m_rf(R).numpy()
        out_ac = m_ac(A, C).numpy()
        out_tri = m_tri(A, R, C).numpy()

    err_rf = float(np.max(np.abs(out_rf - d["ref_p_rf"])))
    err_ac = float(np.max(np.abs(out_ac - d["ref_p_ac"])))
    err_tri = float(np.max(np.abs(out_tri - d["ref_p_tri"])))
    print(f"🔬 Reference Parity (10 samples): max_abs_diff RF={err_rf:.2e}, AC={err_ac:.2e}, Tri={err_tri:.2e}")
    assert max(err_rf, err_ac, err_tri) < 1e-4, "Reference output mismatch!"

    # 2. 100 consecutive single-sample timed runs
    a1, r1, c1 = A[:1], R[:1], C[:1]
    lat_rf = bench_model(lambda: m_rf(r1), warmup=args.warmup, runs=args.runs)
    lat_ac = bench_model(lambda: m_ac(a1, c1), warmup=args.warmup, runs=args.runs)
    lat_tri = bench_model(lambda: m_tri(a1, r1, c1), warmup=args.warmup, runs=args.runs)

    rows = []
    for name, arr in [("rf_fastpath", lat_rf), ("cam_ac_fusion", lat_ac), ("tri_fusion", lat_tri)]:
        print(f"  • {name:<15} | mean={arr.mean():6.2f} ms | p50={np.percentile(arr,50):6.2f} ms | "
              f"p95={np.percentile(arr,95):6.2f} ms | p99={np.percentile(arr,99):6.2f} ms | std={arr.std():5.2f} ms")
        for idx, val in enumerate(arr):
            rows.append({"threads": args.threads, "model": name, "run_idx": idx, "latency_ms": round(float(val), 4)})

    out_csv = os.path.join(SCRIPT_DIR, f"e4_latency_100runs_t{args.threads}.csv")
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"✅ Saved per-run latencies to {out_csv}")


if __name__ == "__main__":
    main()
