# Cascade-UAV: Acoustic-Gated Multi-Modal UAV Detection

Official code, prediction ledgers, pretrained deployable acoustic gate checkpoints, and reproducibility scripts for **event-triggered multi-modal (Audio → RF → Optical) UAV detection** evaluated on the [TRIDENT](https://github.com/trimodaldataset/multi-modal-drone-data) dataset.

> **Highlights (DGX Spark Unified Benchmark, SHA-256 Verified)**
> - **Deployable Distilled Audio Gate (`KD-896D-GBDT`)**: Distills an 86.2M-parameter AST teacher into a compact HistGBDT gate running in **0.99 ms** (1s window, single-thread ARM64 CPU — **1,895× faster than AST**).
> - **Power–Recall Trade-off**: Reduces expected total system power by **61.7%** (`2,150.5 mW` vs. always-on tri-modal `AO-Tri` `5,622.0 mW`) while keeping effective recall within **−1.51 pp** (`95.05%` vs. `96.56%`, 31-session paired 95% CI `[-4.46%, +1.79%]`).
> - **Strict Deployment Calibration & Stress Tests**: Includes leak-free 4-partition session-split robustness (`Default` + 3 `shuffle=True` partitions × 3 seeds), window-level periodic duty cycling, disjoint ESC-50 acoustic noise & Noise-Aware KD-GBDT, RF interference adaptive fast-path, and off-center visual translation tests.
> - **Hardware Validation**: Models timed and T1 / T4 / T5-Conflict wake-up schedules replayed on a **Raspberry Pi 3** with a real RF receiver, webcam and microphone (see [Section 6](#6-hardware-validation)).

---

## 1. Repository Structure

```text
cascade-uav/
├── README.md
├── .gitignore
├── cascade/
│   ├── prepare_trident_dataset.py              # Extract/link & verify the 277-clip TRIDENT dataset
│   ├── reproduce_all_tables_and_figures.py     # One-click SHA-256 audit + 300-DPI figure regeneration
│   ├── cascade_dataset.py                      # Tri-modal alignment & PyTorch Dataset
│   ├── train.py                                # Lightweight CNN encoder (EnhancedLightweightEncoder)
│   ├── topology_rules.py                       # Cascade topology routing rules
│   ├── step0_export_master_ledger.py           # UnifiedBenchmarkModel, Center-ROI, compute_method_outputs
│   ├── build_spark_master_ledger.py            # Builds canonical spark_master_ledger.csv + .sha256 + Table IV
│   ├── unified_spark_master_eval.py            # SHA-256 verified Table 1A, Pareto (Table 2A), & Sensitivity
│   ├── p1_improve_deployable_gate.py           # Deployable gates (KD-GBDT, MLP, TinyCNN, Temporal Aggregation)
│   ├── p1_periodic_duty_cycling_window.py      # Window-level periodic duty cycling (L=1..10s) & wait latency
│   ├── p1_noise_aware_kd_gbdt.py               # Disjoint ESC-50 acoustic noise & Noise-Aware KD-GBDT
│   ├── p1_shuffled_splits_robustness.py        # 4-partition x 3-seed end-to-end robustness check
│   ├── p1_t4prime_validation_and_vis.py        # T4' ablation (no gamma) & 3-seed visual translation
│   ├── p2_multiseed_stress_tests.py            # 3-seed RF interference stress test (Table 5A)
│   ├── p2_table7_3seeds_fixed.py               # 3-seed off-center visual translation stress test (Table 5B)
│   ├── p2_direct_ledger_fahr.py                # Direct empirical FA/hr from Spark master ledger
│   ├── p2_strict_deployment_table_ci.py        # Strict deployment table with 31-session paired 95% CIs
│   ├── requirements.txt                        # Python & PyTorch/CUDA environment specification
│   ├── checkpoints/
│   │   └── kd_896d_gbdt_5fold.joblib           # Pretrained 5-fold KD-896D-GBDT gate + calibrated thresholds
│   └── results/
│       ├── spark_master_ledger.csv             # Canonical 3-seed x 5-fold x 8-method prediction ledger
│       ├── spark_master_ledger.sha256          # SHA-256 integrity hash (verified by all downstream scripts)
│       ├── session_splits_4partitions.json     # Exact session IDs per fold for all 4 CV partitions
│       ├── spark_cpu_gate_benchmark.json       # Same-platform single-thread ARM64 CPU timings (incl. AST)
│       ├── EXPERIMENTS_SUMMARY.md              # Full compiled tables and findings
│       ├── p1_power_recall_pareto_curve.png    # 300-DPI dual-panel Pareto & first-detection wait figure
│       ├── p1_noise_aware_kd_gbdt_comparison.png # 300-DPI Clean vs. Noise-Aware KD-GBDT noise figure
│       └── *.csv                               # All derived paper tables (tagged with ledger_sha256)
└── hardware_handoff/
    ├── e0_e1_acoustic_gate/                    # C99 acoustic gate & test vectors
    ├── e2_e3_e5_e6_hw_control/                 # Sensor wake-up, USB power & schedule replay scripts
    ├── e4_host_models/                         # TorchScript RF / camera / tri-modal heads
    └── hardware_validation/                    # Raspberry Pi 3 bench measurements (data, scripts, figures)
```

---

## 2. Environment Setup

Tested on **Ubuntu 24.04 (`aarch64`, NVIDIA DGX Spark GB10)**, **Python 3.12.3**, **CUDA 13.0**, **PyTorch 2.14.1+cu130**.

```bash
git clone -b cascade https://github.com/illytr22/cascade-uav.git
cd cascade-uav

python3 -m venv .venv
source .venv/bin/activate

# Install CUDA-enabled PyTorch (adjust index URL for your CUDA version)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu130
pip install -r cascade/requirements.txt
```

---

## 3. Dataset Download & Preparation (TRIDENT)

**Raw TRIDENT audio, RF, and video files are not redistributed in this repository** to respect the original dataset's license. Only derived sample IDs, model scores, and predictions are stored in `cascade/results/spark_master_ledger.csv`.

1. Download the official ~10 GB TRIDENT dataset from the original repository:
   - GitHub: https://github.com/trimodaldataset/multi-modal-drone-data
   - Google Drive: https://drive.google.com/drive/folders/12fRKBzepelfA4897mKtPerIv6-TJyGqg
2. Extract or symlink it into `./Dataset` and verify the 277 aligned tri-modal clips (31 distinct sessions):
   ```bash
   # Option A: from downloaded .zip files
   python cascade/prepare_trident_dataset.py --zip-dir /path/to/trident_zips --out-dir ./Dataset

   # Option B: from an already-extracted folder containing Audio/, RF_Spectrograms/, Video/
   python cascade/prepare_trident_dataset.py --existing-dir /path/to/TRIDENT/dataset --out-dir ./Dataset
   ```

*(Alternatively, set `export TRIDENT_DATASET_DIR=/path/to/TRIDENT/dataset`.)*

---

## 4. Reproducing All Paper Tables & Figures

### Quick Verification (No Raw Dataset Needed)
Verify the SHA-256 provenance of `spark_master_ledger.csv` across all 12 ledger-derived CSVs and regenerate the 300-DPI paper figures directly:

```bash
python cascade/reproduce_all_tables_and_figures.py
```

### Full End-to-End Reproduction (Requires TRIDENT Dataset in `./Dataset`)

| Paper Table / Figure | Output File(s) | Reproduction Command |
| :--- | :--- | :--- |
| **Canonical Ledger & Table IV** (8 methods, AST gate) | `spark_master_ledger.csv`, `.sha256`, `spark_table4_8methods_ast.csv` | `python cascade/build_spark_master_ledger.py` |
| **CPU Benchmark, Table 1A, Pareto (Table 2A), Sensitivity** | `spark_cpu_gate_benchmark.json`, `unified_table1a_gates.csv`, `unified_table2a_pareto.csv`, `unified_sens_*.csv` | `OMP_NUM_THREADS=1 python cascade/unified_spark_master_eval.py` |
| **Window-Level Periodic Duty Cycling & Fig. Pareto** | `spark_periodic_duty_cycling_window.csv`, `p1_power_recall_pareto_curve.png` | `python cascade/p1_periodic_duty_cycling_window.py` |
| **ESC-50 Acoustic Noise & Noise-Aware KD-GBDT (Table 4A)** | `p1_noise_aware_kd_gbdt.csv`, `p1_noise_aware_kd_gbdt_comparison.png` | `OMP_NUM_THREADS=1 python cascade/p1_noise_aware_kd_gbdt.py` |
| **4-Partition × 3-Seed Session-Split Robustness** | `p1_shuffled_splits_robustness_3seeds.csv`, `session_splits_4partitions.json` | `OMP_NUM_THREADS=1 python cascade/p1_shuffled_splits_robustness.py` |
| **3-Seed RF Interference Stress Test (Table 5A)** | `p2_table7_rf_interference_3seeds.csv` | `python cascade/p2_multiseed_stress_tests.py` |
| **3-Seed Visual Off-Center Translation (Table 5B)** | `p2_table7_visual_translation_3seeds_fixed.csv` | `OMP_NUM_THREADS=1 python cascade/p2_table7_3seeds_fixed.py` |
| **Strict Deployment Table & Direct FA/hr** | `spark_strict_deployment_table_with_ci.csv`, `spark_direct_sys_fahr_*.csv` | `python cascade/p2_strict_deployment_table_ci.py && python cascade/p2_direct_ledger_fahr.py` |
| **`T4'` Ablation (No-$\gamma$ Escalation) & Visual Shift** | `p1_t4prime_shuffled_validation.csv`, `p2_table7_visual_translation_t4prime_3seeds.csv` | `OMP_NUM_THREADS=1 python cascade/p1_t4prime_validation_and_vis.py` |

*(Note: On ARM64 Linux with PyTorch + scikit-learn HistGBDT in the same process, set `OMP_NUM_THREADS=1` to avoid OpenMP thread contention.)*

---

## 5. Pretrained Deployable Gate Checkpoint & Session Splits

- **Pretrained 5-Fold `KD-896D-GBDT` Gate**: [`cascade/checkpoints/kd_896d_gbdt_5fold.joblib`](cascade/checkpoints/kd_896d_gbdt_5fold.joblib) (~4.0 MB) contains all 5 outer-fold models, exact validation session IDs, feature extraction parameters, and inner-4-fold OOF calibrated thresholds (`budget_5` through `budget_35`).
- **4-Partition Session Splits**: [`cascade/results/session_splits_4partitions.json`](cascade/results/session_splits_4partitions.json) explicitly records the exact disjoint `train_sessions` and `val_sessions` for every fold of `Default (shuffle=False)` and `Shuffled A/B/C (seeds 101, 202, 303)`.

---

## 6. Hardware Validation

The cascade was tested on a physical bench: a Raspberry Pi 3 Model B with an RTL-SDR Blog V4 receiver, a USB webcam and a USB microphone, metered at the wall and on two USB branches (14–21 December 2026).

- **Same gate decisions**: the acoustic gate matched the reference on 100/100 test vectors for both the 1 s and 10 s models.
- **Inference time on the Pi 3** (mean of 100 runs): gate 58.2 ms (1 s window) / 530.9 ms (10 s window); RF head 44.7 ms; audio-camera head 55.3 ms; tri-modal head 100.9 ms.
- **Schedule replays**: five 30-minute replays of T1, T4 and T5-Conflict (900 windows) completed without a device error; four further attempts ended early and are included in the data.
- **Device power**: 1.32–1.34 W measured during the replays with the USB supply always on, against 2.29 W for the sum of the three active devices. Switching the supply off between uses would lower this to 0.43 W (T1), 0.49 W (T5-Conflict) and 0.85 W (T4); these three values are **calculated, not measured**, and exclude the Raspberry Pi itself.

The replays follow fixed schedules; they do not classify live audio or detect a flying UAV. Data, scripts and full notes: [`hardware_handoff/hardware_validation/`](hardware_handoff/hardware_validation/README.md).

The bench was designed, built and measured by Sachin Raosaheb Dalvi ([DALVI12](https://github.com/DALVI12), ComARC project, VILNIUS TECH).

---

## Acknowledgments

This codebase builds on the multi-modal TRIDENT framework and dataset (UC Irvine IASL) and uses the ESC-50 environmental sound dataset (Piczak, 2015) for disjoint acoustic noise stress testing.
