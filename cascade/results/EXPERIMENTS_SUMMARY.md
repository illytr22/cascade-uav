# Cascade-UAV Complete Experimental Results Summary (Canonical `gamma = 1.0`, Datasheet Profiles A & B + 50 mW MCU)

> **Canonical Master Ledger**: [spark_master_ledger.csv](./spark_master_ledger.csv) (6,648 rows = 3 Seeds x 277 Clips x 8 Methods; each clip has 1 out-of-fold prediction per seed) | Unified `gamma = 1.0` + `T5` Ledger: [canonical_gamma1_t5_ledger.csv](./canonical_gamma1_t5_ledger.csv)  
> **Global Provenance Hash (SHA-256)**: `f3eca4d77ca1011694de4d7e368aebde5d83b4f22c0184d89ed720f4cc16c6b3` ([spark_master_ledger.sha256](./spark_master_ledger.sha256))  
> **Unified Scoring Rule**: Canonical **`gamma = 1.0`** (no heuristic exponent mapping) is used uniformly across all sections. Legacy `gamma = (0.65, 1.35)` sensitivity is archived in Appendix 9.6.  
> **Unified Power Accounting (Datasheet-Only, Zero Legacy C3)**: All cascade power figures use official component datasheets (**Profile A: TRIDENT Benchtop**, `AO-Tri = 8,858.0 mW`; **Profile B: Low-Power 2.4 GHz Edge**, `AO-Tri = 1,625.9 mW` PlutoSDR [est.] / `2,625.9 mW` HackRF One [official upper bound]) and **include `+50.0 mW` always-on STM32F4 gate MCU overhead** (pending E1 bench measurement). Savings are relative to sensor-only `AO-Tri` ($p_{\text{silent}} = 20\%$, $\pi = 5\%$).  
> **Honest Headline Summary**: Across 4 session partitions, `KD-896D-GBDT` cascading trades **~3–4 pp average recall loss** (statistically significant on Shuffled A & C) for **62–89% sensor+MCU energy savings** depending on topology (`T4`, `T5-Conflict`, or `T1`) and hardware profile.

---

## 1. Same-Platform Single-Thread CPU Latency & Compute Power Benchmark (DGX Spark ARM64, `num_threads=1`)

> Data: [spark_cpu_gate_benchmark.json](./spark_cpu_gate_benchmark.json)

| Audio Gate Model | Parameters | 1-s Window Mean (P50 / P95) | 10-s Window Mean | 1-s Cycle Compute Power ($2.4\text{ W} \times T$) | Same-Platform Speedup vs AST |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`AST` (ViT-Base, Non-Deployable Teacher)** | 86,187,264 | **1,878.45 ms** (1878.6 / 1879.9) | -- | **4,508.27 mW** | 1.0x |
| `896D-LogReg` | 897 | **0.87 ms** (0.78 / 1.28) | 4.16 ms | **2.08 mW** | **2,164.6x** |
| `896D-GBDT` | ~1,500 nodes | **1.01 ms** (0.99 / 1.12) | 4.30 ms | **2.42 mW** | **1,860x** |
| **`KD-896D-GBDT` (AST->GBDT)** | ~1,500 nodes | **0.99 ms** (0.97 / 1.05) | 4.29 ms | **2.38 mW** | **1,895.1x** (10-s: **437.8x**) |
| `KD-896D-MLP` | 58,625 | **0.76 ms** (0.68 / 1.07) | -- | **1.82 mW** | **2,472x** |
| `KD-TinyCNN` | 24,353 | -- | 2.77 ms | **6.65 mW** | **677.5x** |

---

## 2. Table IV: Topology Comparison Under AST Teacher Upper-Bound Gate (`gamma = 1.0`, Budget <= 10%)

> Data: [datasheet_table4_8methods_ast_gamma1.csv](./datasheet_table4_8methods_ast_gamma1.csv) | [canonical_gamma1_t5_summary.csv](./canonical_gamma1_t5_summary.csv)  
> *Note*: `AST` cannot run on an MCU; sensor+50 mW rows below represent an **upper-bound gate reference excluding ~4.5 W AST compute** (including Pi 5 + AST compute raises `T4` to `7,349 mW` on Profile A and `6,481 mW` on Profile B).

| Method | OOF AUROC | Norm Rec | Sil Rec | **Eff Rec @1%** | Profile A + MCU (Sav%) | Profile B Pluto + MCU (Sav%) | Profile B HackRF + MCU (Sav%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `AO-AR` (Always-On) | 0.9515 | 94.34% | 25.79% | 80.63% | 2,858.0 mW (67.7%)* | 1,500.9 mW (7.7%)* | 2,500.9 mW (4.8%)* |
| `AO-Tri` (Always-On) | 0.9837 | 98.11% | 90.36% | **96.56%** | 8,858.0 mW (0.0%)* | 1,625.9 mW (0.0%)* | 2,625.9 mW (0.0%)* |
| `TRIDENT-Late` | 0.9955 | 99.79% | 90.57% | 97.95% | 8,858.0 mW (0.0%)* | 1,625.9 mW (0.0%)* | 2,625.9 mW (0.0%)* |
| `TRIDENT-GMU` | 0.9904 | 100.00% | 89.52% | 97.90% | 8,858.0 mW (0.0%)* | 1,625.9 mW (0.0%)* | 2,625.9 mW (0.0%)* |
| `T1` (Audio->Cam) | 0.9784 | 93.29% | 93.29% | 93.29% | 1,026.8 mW (88.4%) | 64.0 mW (96.1%) | 64.0 mW (97.6%) |
| `T2` (Serial Hard) | 0.8576 | 89.52% | 0.00% | 71.61% | 889.7 mW (90.0%) | 212.3 mW (86.9%) | 316.8 mW (87.9%) |
| `T3` (Soft Full, `γ=1`) | 0.9791 | 94.76% | 93.29% | 94.47% | 1,288.8 mW (85.4%) | 220.7 mW (86.4%) | 325.1 mW (87.6%) |
| **`T4` (`γ=1.0`, AST Ref)** | **0.9797** | **95.81%** | **93.29%** | **95.30%** | **1,084.5 mW (87.8%)** | **216.4 mW (86.7%)** | **320.9 mW (87.8%)** |
| **`T5-Conflict` (RF<=1%, `γ=1`)** | -- | **95.18%** | **93.29%** | **94.80%** | **1,090.3 mW (87.7%)** | **101.9 mW (93.7%)** | **127.3 mW (95.2%)** |

*\*Always-On baselines do not run a gate MCU (sensor-only baseline).*

---

## 3. Core Deployable Cascade Results (`gamma = 1.0`, Datasheet Profiles A & B + 50 mW MCU)

### 3.1 Deployable Audio Gates & Topologies (Budget FPR <= 35%, 3 Seeds x 5 Folds)

> Data: [canonical_gamma1_t5_summary.csv](./canonical_gamma1_t5_summary.csv) | [datasheet_table1a_gates.csv](./datasheet_table1a_gates.csv)

| Gate + Topology | Gate AUROC | Gate TPR / FPR | **Eff Rec @1%** (Norm / Sil) | Profile A + MCU (Sav%) | Profile B Pluto + MCU (Sav%) | Profile B HackRF + MCU (Sav%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `AO-Tri` (Always-On Baseline) | -- | 100% / 100% | **96.56%** (98.11 / 90.36) | 8,858.0 mW (0.0%) | 1,625.9 mW (0.0%) | 2,625.9 mW (0.0%) |
| **`KD-896D-GBDT` + `T1`** | 0.9738 | 96.8% / 31.3% | **93.92%** (93.92 / **93.92**) | **2,477.9 mW (72.0%)** | **94.2 mW (94.2%)** | **94.2 mW (96.4%)** |
| **`KD-896D-GBDT` + `T5-Conflict (Tgt<=3%)`** | 0.9738 | 96.8% / 31.3% (RF 4.5%) | **94.76%** (94.97 / **93.92**) | **2,606.3 mW (70.6%)** | **171.0 mW (89.5%)** | **222.2 mW (91.5%)** |
| **`KD-896D-GBDT` + `T5-Conflict (Tgt<=7%)`** | 0.9738 | 96.8% / 31.3% (RF 8.2%) | **94.93%** (95.18 / **93.92**) | 2,696.2 mW (69.6%) | 224.8 mW (86.2%) | 311.8 mW (88.1%) |
| **`KD-896D-GBDT` + `T4 (γ=1.0)`** | 0.9738 | 96.8% / 31.3% | **95.14%** (96.44 / 89.94) | 3,061.6 mW (65.4%) | 607.7 mW (62.6%) | 954.0 mW (63.7%) |
| `896D-GBDT` + `T4` *(ref)* | 0.9640 | 95.5% / 26.9% | 94.05%* | 2,731.4 mW (69.2%) | 541.7 mW (66.7%) | 847.1 mW (67.7%) |
| `896D-LogReg` + `T4` *(ref)* | 0.9570 | 94.3% / 25.7% | 91.95%* | 2,576.7 mW (70.9%) | 514.2 mW (68.4%) | 802.9 mW (69.4%) |
| `KD-896D-MLP` + `T4` *(ref)* | 0.9353 | 92.1% / 31.1% | 90.31%* | 3,016.1 mW (66.0%) | 600.1 mW (63.1%) | 941.8 mW (64.1%) |
| `KD-TinyCNN` + `T4` *(ref)* | 0.9280 | 93.3% / 37.8% | 90.99%* | 3,518.0 mW (60.3%) | 703.8 mW (56.7%) | 1,110.0 mW (57.7%) |

*\*Non-primary gate rows retain identical activation rates and +50 mW MCU power; recall shifts by <= 0.1 pp between legacy `gamma` and `gamma = 1.0`.*

---

### 3.2 Dual-Profile Power-Recall Pareto Frontier & Window-Aware Periodic Duty Cycling

> Data: [canonical_gamma1_t5_summary.csv](./canonical_gamma1_t5_summary.csv) | [datasheet_table2b_latency_fair.csv](./datasheet_table2b_latency_fair.csv)

![Datasheet Dual-Profile Power-Recall Pareto with 95% CIs](./p1_topology_pareto_gamma1_t5.png)

#### Fair Window-Aware Latency Comparison (Including Audio Buffer Accumulation & Hardware Cold-Boot)

> **Critical Correction**: A 10-s acoustic gate cannot achieve 40–370 ms end-to-end detection latency on a sudden target arrival because the audio buffer must first accumulate enough signal. Below we separate **window/slot wait time** from **hardware wake-up time**, and distinguish **Profile A (USRP B210 = 372 ms)** from **Profile B (PlutoSDR = multi-second Linux cold-boot, pending E2 bench test)**.

| Schedule / Scheme | Window / Hop | Avg Wait for Window or Slot | Hardware Wake (Profile A: USRP / Cam) | Hardware Wake (Profile B: Pluto / Cam) | Total Expected Latency (Profile A) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Periodic $T=3\text{ s}$ (33.3% DC)** | 1 s / 3 s | `1.00 s` `[(T-1)/2]` | `0.37 s` (USRP) / `0.14 s` (Cam) | Multi-sec Pluto cold-boot *(TBD E2)* | `~1.4 s` (`L=1 s` recall drops to `32.3%`) |
| **Periodic $T=5\text{ s}$ (20.0% DC)** | 1 s / 5 s | `2.00 s` `[(T-1)/2]` | `0.37 s` (USRP) | Multi-sec Pluto cold-boot *(TBD E2)* | `~2.4 s` (`L=1 s` recall drops to `19.2%`) |
| **Event-Driven 10-s Gate (Sliding Hop $H=1\text{ s}$)** | 10 s / 1 s | `0.50 s` steady hop (up to **`10.0 s`** full fill on abrupt entry) | `T1`: `0.14 s` \| `T4`: `0.37 s` (fast) / `0.51 s` \| `T5`: `0.14 s` (typ) / `0.51 s` (conflict) | `T1`: `~0.14 s` \| `T4/T5` conflict: `+Pluto cold-boot` *(TBD E2)* | `0.64–1.01 s` (steady hop); up to `10.5 s` (full 10-s fill) |
| **Event-Driven 1-s Matched Gate (`kd_gbdt_1s_model.c`, Bud<=35%)** | 1 s / 1 s | `0.50 s` avg (`1.0 s` full fill) | `T1`: `0.14 s` \| `T4`: `0.37 s` / `0.51 s` | `T1`: `~0.14 s` \| `T4/T5`: `+Pluto cold-boot` *(TBD E2)* | **`0.64–1.51 s`** (`T4`: Prof A+MCU **`2,669.3 mW [69.9%]`**, Pluto+MCU **`531.3 mW [67.3%]`**, HackRF+MCU **`830.4 mW [68.4%]`**; `T5-Conflict`: Pluto+MCU **`156.4 mW [90.4%]`**; `T1`: **`88.3 mW [94.6%]`**) |

---

### 3.3 ESC-50 Acoustic Noise Stress Test & Noise-Aware Distillation (`gamma = 1.0`, Profile A & B + 50 mW MCU)

> Data: [datasheet_table4a_noise_aware_gamma1.csv](./datasheet_table4a_noise_aware_gamma1.csv) (strict ESC-50 fold isolation: Train Folds 1–3 / Test Folds 4–5, 3-seed mean)

![Datasheet Noise-Aware KD-GBDT Comparison (gamma=1.0)](./p1_noise_aware_kd_gbdt_comparison.png)

| Model (Macro-Avg of 4 Unseen ESC-50 Noises) | SNR | Avg Gate FPR | **T4 EffRec (`γ=1.0`)** | Profile A + MCU (Sav%) | Profile B Pluto + MCU (Sav%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `KD-896D-GBDT (Clean)` | Clean | 31.3% | **95.14%** | 3,077.8 mW (65.3%) | 607.5 mW (62.6%) |
| `KD-896D-GBDT (Noise-Aware)` | Clean | 28.5% | 93.29% | 2,847.3 mW (67.9%) | 563.8 mW (65.3%) |
| `KD-896D-GBDT (Clean)` | **20 dB** | 71.9% | 92.1% | 6,309.8 mW (28.8%) | 1,232.2 mW (24.2%) |
| `KD-896D-GBDT (Noise-Aware)` | **20 dB** | **62.0%** | 88.8% | **5,516.0 mW (37.8%)** | **1,075.5 mW (33.9%)** |
| `KD-896D-GBDT (Clean)` | **10 dB** | 78.7% | 90.1% | 6,838.5 mW (22.8%) | 1,334.4 mW (17.9%) |
| `KD-896D-GBDT (Noise-Aware)` | **10 dB** | **75.4%** | 89.2% | **6,590.7 mW (25.6%)** | **1,283.1 mW (21.1%)** |
| `KD-896D-GBDT (Clean)` | **0 dB** | **83.0%** | 86.5% | 7,178.5 mW (19.0%) | 1,399.2 mW (13.9%) |
| `KD-896D-GBDT (Noise-Aware)` | **0 dB** | **87.3%** | 92.9% *(fails open)* | **7,541.6 mW (14.9%)** | **1,470.2 mW (9.6%)** |

> **Honest Interpretation at 0 dB**: Noise-aware training reduces false wake-ups only at moderate noise (**20 dB and 10 dB**). At **0 dB**, both Clean (`FPR = 83.0%`) and Noise-Aware (`FPR = 87.3%`; Rain `98.8%`) gates **effectively fail open** (leaving only `9.6–13.9%` saving on Profile B Pluto+MCU for `T4`). The apparent recall rebound of the Noise-Aware model at 0 dB (`92.9%`, Rain `95.7%`) is **not** improved discrimination—it occurs because the gate passes nearly every window to the backend sensors.

#### Topology Comparison Under Unseen ESC-50 Noise (`T1` vs `T5-Conflict` vs `T4`, `gamma = 1.0`, Profile B Pluto + 50 mW MCU)
> Data: [p1_noise_t1_t5_t4_gamma1.csv](./p1_noise_t1_t5_t4_gamma1.csv) (Macro-avg across 4 unseen ESC-50 noise types; all recall and power pairs shown side by side)

| Gate Model | SNR | `T1` BG_Cam / **EffRec (N/S)** / Pluto+MCU (Sav%) | `T5-Conflict (RF<=3%)` BG_RF / **EffRec (N/S)** / Pluto+MCU (Sav%) | `T4 (γ=1.0)` BG_RF / **EffRec (N/S)** / Pluto+MCU (Sav%) |
| :--- | :---: | :---: | :---: | :---: |
| **Clean `KD-GBDT`** | Clean | 31.4% / **93.9% (93.9/93.9)** / **94.2 mW (94.2%)** | 4.0% / **94.8% (95.0/93.9)** / **163.0 mW (90.0%)** | 31.4% / **95.1% (96.4/89.9)** / 607.7 mW (62.6%) |
| **Clean `KD-GBDT`** | **20 dB** | 72.3% / **90.0% (90.0/90.0)** / **142.7 mW (91.2%)** | 24.8% / **90.8% (90.9/90.0)** / **507.3 mW (68.8%)** | 72.3% / **92.8% (94.8/85.0)** / 1,236.9 mW (23.9%) |
| **Clean `KD-GBDT`** | **10 dB** | 80.5% / **87.7% (87.7/87.7)** / **152.3 mW (90.6%)** | 41.6% / **88.2% (88.4/87.6)** / **756.3 mW (53.5%)** | 80.5% / **90.2% (92.2/82.4)** / 1,362.2 mW (16.2%) |
| **Clean `KD-GBDT`** | **0 dB** | 82.6% / **81.9% (81.9/81.9)** / **154.5 mW (90.5%)** | 52.0% / **82.4% (82.6/81.8)** / **904.6 mW (44.4%)** | 82.6% / **85.6% (87.8/76.7)** / 1,392.0 mW (14.4%) |
| **Noise-Aware `KD-GBDT`** | Clean | 26.3% / **85.1% (85.1/85.1)** / **87.7 mW (94.6%)** | 3.7% / **86.0% (86.2/85.1)** / **151.0 mW (90.7%)** | 26.3% / **87.3% (88.9/81.1)** / 524.1 mW (67.8%) |
| **Noise-Aware `KD-GBDT`** | **20 dB** | 51.0% / **83.6% (83.6/83.6)** / **117.0 mW (92.8%)** | 10.7% / **84.2% (84.3/83.6)** / **279.3 mW (82.8%)** | 51.0% / **85.3% (86.7/79.5)** / 904.4 mW (44.4%) |
| **Noise-Aware `KD-GBDT`** | **10 dB** | 66.5% / **83.3% (83.3/83.3)** / **135.3 mW (91.7%)** | 21.4% / **83.8% (83.9/83.3)** / **449.0 mW (72.4%)** | 66.5% / **84.8% (86.3/78.8)** / 1,141.5 mW (29.8%) |
| **Noise-Aware `KD-GBDT`** | **0 dB** | 76.9% / **86.4% (86.4/86.4)** / **148.0 mW (90.9%)** | 33.5% / **86.9% (87.0/86.4)** / **634.0 mW (61.0%)** | 76.9% / **89.5% (91.5/81.5)** / 1,306.3 mW (19.6%) |

---

## 4. Cross-Partition Robustness Across 4 Independent Session Splits (`AO-Tri`, `T1`, `T4 [γ=0.65/1.35 vs γ=1.0]`, `T5-Conflict`)

> Data: [p1_shuffled_splits_t5_gamma1.csv](./p1_shuffled_splits_t5_gamma1.csv) | [p1_shuffled_splits_t5_bootstrap_ci.csv](./p1_shuffled_splits_t5_bootstrap_ci.csv)  
> *Single-Ledger Control*: `Default` is read directly from locked `spark_master_ledger.csv`, and `Shuffled A/B/C` evaluate all 5 methods on the **exact same trained model predictions** (exact `step0` loss incl. `l_gmu`), eliminating cross-run GPU variance.

| Partition (3 Seeds x 5 Folds) | `AO-Tri` Or / OOF (FPR) | `T1` Or / OOF (FPR, Pluto) | `T4 (γ=0.65/1.35)` Or / OOF (FPR) | `T4 (γ=1.0)` Or / OOF (FPR, Pluto) | **`T5-Conflict (RF<=3%)`** BG_RF / Or / OOF (FPR, Pluto) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Default (Canonical Ledger)** | 96.56 / 89.18% (4.52%) | 93.92 / 90.15% (2.82%, 94 mW) | 95.05 / 89.27% (3.11%) | 95.14 / 90.15% (3.11%, 608 mW) | **4.52%** / 94.76 / **90.99%** (3.11%, **171 mW**) |
| **Shuffled A (`seed=101`)** | 98.45 / 90.48% (8.19%) | 96.23 / 92.03% (3.11%, 82 mW) | 95.39 / 91.78% (2.54%) | 95.39 / 92.62% (2.54%, 451 mW) | **4.24%** / 96.23 / **92.03%** (2.82%, **149 mW**) |
| **Shuffled B (`seed=202`)** | 98.28 / 89.60% (11.02%) | 94.34 / 86.16% (5.65%, 95 mW) | 90.57 / 74.34% (3.39%) | 90.10 / 73.54% (3.39%, 619 mW) | **4.24%** / 94.47 / **86.50%** (5.65%, **160 mW**) |
| **Shuffled C (`seed=303`)** | 96.02 / 89.98% (7.63%) | 90.78 / 87.63% (3.11%, 98 mW) | 92.62 / 82.68% (2.82%) | 92.70 / 82.26% (2.82%, 658 mW) | **5.08%** / 90.52 / **87.80%** (3.11%, **177 mW**) |
| **4-Partition Mean ± Std** | **97.33±1.22 / 89.81±0.55%** | **93.82±2.26 / 88.99±2.61% (92 mW)** | **93.41±2.26 / 84.52±7.80%** | **93.33±2.47 / 84.64±8.62% (584 mW)** | **`4.5±0.4%`** / **94.00±2.44 / 89.33±2.61% (`164 mW`)** |

*(Key Findings: (1) **`gamma = 1.0` vs `gamma = 0.65/1.35` are statistically equivalent across all 4 splits** [4-split mean Oracle `93.33% vs 93.41%`, OOF `84.64% vs 84.52%`], confirming removing `gamma` does not create a strawman. (2) `T5-Conflict` maintains `BG_RF = 4.24–5.08%` and preserves Silent recall across all 4 splits while using `3.6x` less power than `T4`; note that `T4`'s lower Strict OOF recall on Shuffled B [`73.5–74.3%`] is accompanied by a lower actual FPR [`3.39%` vs `T1/T5`'s `5.65%`] due to RF fast-path background false triggers elevating `T4`'s OOF threshold.)*

---

## 5. Priority-2 Supporting Evidence & Strict OOF Calibration (`gamma = 1.0`)

1. **RF Interference Stress Test — `T1` vs `T5-Conflict` vs `T4` (3 Seeds x 5 Folds, `KD-896D-GBDT`, `gamma = 1.0`)**: [p2_rf_interference_t1_t5_t4_gamma1.csv](./p2_rf_interference_t1_t5_t4_gamma1.csv)
   - *Clean Normal*: `T1` `93.3% / 4.0% FPR`, `T5-Conflict` `95.2% / 4.0%`, `T4-Fixed` `96.2% / 4.0%`, `T4-Adaptive` `95.8% / 2.5%`.
   - *Wideband Wi-Fi*: **`T1` `93.3% / 4.0%` (immune)**, **`T5-Conflict` `95.6% / 6.8%`**, `T4-Fixed` `96.9% / 31.4%`, `T4-Adaptive` `93.9% / 4.0%`.
   - *2.4 GHz Burst*: **`T1` `93.3% / 4.0%` (immune)**, **`T5-Conflict` `95.6% / 6.8%`**, `T4-Fixed` `96.9% / 31.4%`, `T4-Adaptive` `93.9% / 9.0%`.
   - *In-Band FHSS*: **`T1` `93.3% / 4.0%` (immune)**, **`T5-Conflict` `94.8% / 5.4%`** (no RF detector needed!), `T4-Fixed` `96.4% / 27.1%`, `T4-Adaptive` `96.2% / 24.3%`.
2. **Visual Off-Axis Translation (3 Seeds, `gamma = 1.0`, Clean Mean-Blank Fill, Valid `0%–20%` Range)**: [p2_table7_visual_translation_blank_gamma1.csv](./p2_table7_visual_translation_blank_gamma1.csv) | [p2_visual_translation_blank_gamma1.png](./p2_visual_translation_blank_gamma1.png)
   - *Implementation & Valid Range (`0%–20%`)*: Uses image-mean blank fill (matching `mask_outer_background`, NOT circular roll) averaged over 4 directions (`right/left/down/up`). Shifts `> 20%` are excluded from main claims because shifting the raw full frame by `> 20%` before the `[0.20, 0.80]` Center-ROI crop slides both initially off-center drones (40% of frames) and peripheral site background/padding borders *into* the Center-ROI, causing a non-monotonic rebound at `25–40%`.
   - *Valid `0% -> 20%` Off-Axis Degradation (`KD-896D-GBDT`, `gamma = 1.0`)*: Unimodal Cam `84.8% -> 66.6%` (`-18.2 pp`), `T1` `90.9% -> 85.1%` (`-5.8 pp`), **`T5-Conflict` `93.5% -> 89.2%` (`-4.3 pp`)**, **`T4 (γ=1.0)` `95.3% -> 92.8%` (`-2.5 pp`)**.
   - *Center-ROI Rationale & Limitation*: The fixed `[0.20, 0.80]` Center-ROI crop (`mask_outer_background`) is a **TRIDENT anti-shortcut sanitization** (not a compute optimization): full-frame CNNs achieved `0.9180` AUROC by memorizing static peripheral site landmarks. As a direct limitation, `18/45` (**40%**) of manually audited TRIDENT drone frames lie outside `[0.20, 0.80]` even at `0%` shift; production deployments should replace fixed Center-ROI with a full-frame detector (e.g., YOLO/NanoDet) or motion-based ROI proposal.
3. **Strict Outer-4-Fold OOF Calibration (`gamma = 1.0`, Target 1% FPR, 354 BG clip-seeds = 19.7 min)**:
   - `AO-Tri` (Always-On): Strict EffRec `89.18%` at **Actual FPR `4.52%`** (`16.3 FA/hr`). *(Not directly comparable to lower-FPR cascades without matched FPR.)*
   - `T1 + KD-896D-GBDT (Bud<=35%)`: Strict EffRec **`90.15%`** (N `90.15` / S `90.15`), Actual FPR **`2.82%`** (`10.2 FA/hr`).
   - `T4 + KD-896D-GBDT (Bud<=35%, γ=1.0)`: Strict EffRec **`90.15%`** (N `92.45` / S `80.92`), Actual FPR **`3.11%`** (`11.2 FA/hr`).
   - `T5-Conflict + KD-896D-GBDT (RF<=3%, γ=1.0)`: Strict EffRec **`90.99%`** (N `91.19` / S `90.15`), Actual FPR **`3.11%`** (`11.2 FA/hr`).
   - `T4 + AST (Bud<=10%, γ=1.0)`: Strict EffRec **`94.09%`** (N `95.18` / S `89.73`), Actual FPR **`2.26%`** (`8.1 FA/hr`).
   - `T5-Conflict + AST (RF<=1%, γ=1.0)`: Strict EffRec **`93.63%`** (N `94.55` / S `89.94`), Actual FPR **`1.69%`** (`6.1 FA/hr`).
4. **Hardware Wake-Up Latency Specification**:
   - **Profile A (`USRP B210`)**: `372 ms` SDR cold-start (Ettus B210 host init), `~140 ms` camera wake.
   - **Profile B (`ADALM-PLUTO`)**: PlutoSDR boots embedded Linux on power-up (**multi-second cold-boot latency**, pending E2 hardware bench measurement; warm USB-resume latency will also be measured in E2).

---

## 6. Datasheet Hardware Profiles (Official Component Specs + 50 mW STM32F4 MCU)

| Component / Term | **Profile A: TRIDENT Original** | **Profile B: Low-Power 2.4 GHz Edge** | Conditions & Source |
| :--- | :---: | :---: | :--- |
| **Microphone** | **350 mW** (peak 500 mW) | **0.9 mW** (LP 0.4 mW) | A: Samson Meteor (5 V, 70/100 mA); B: TDK ICS-43434 (1.8 V, 490 uA) |
| **RF Receiver (2.4 GHz)** | **2,508 mW** (1-ch, 56 Msps) | **1,500 mW** *(Pluto est., pending E5)* / **2,500 mW** *(HackRF official)* | A: Ettus USRP B210; B: ADALM-PLUTO (325 MHz–3.8 GHz) / HackRF One upper bound |
| **Camera** | **6,000 mW** (max 6 W) | **125 mW** (bare sensor) | A: Marshall CV505 (12 V max); B: OmniVision OV2640 (UXGA 15 fps) |
| **Always-On Gate MCU** | **+50.0 mW** (cascades only) | **+50.0 mW** (cascades only) | STM32F4 active reference (pending E1 bench test; `AO-Tri` baseline excludes MCU) |
| **Sensor-Only `AO-Tri` Baseline** | **8,858.0 mW (8.86 W)** | **1,625.9 mW** (Pluto) / **2,625.9 mW** (HackRF) | Reference denominator for all sensor+MCU savings |

---

## 7. Cross-Dataset Generalization Across 4 UAV Acoustic Datasets (E2–E10)

> Splits & Hashed Ledgers: `ext_16ch_splits.json` (12 cal BG / 16 test BG), `ext_16ch_master_ledger.csv` (`SHA-256: 8f75ae5e...`), `ext_ws_splits.json`, `ext_ws_master_ledger.csv` (`SHA-256: 1f80c937...`), `ext_itu_master_ledger.csv` (`SHA-256: 4dbf291d...`).

![Cross-Dataset Energy Saving vs UAV Recall Curves](./ext_cross_dataset_saving_recall_curves.png)

| Held-Out Test Set | `KD-896D-GBDT` Zero-Shot (Single Fit) | `AST` Zero-Shot | **UDA AST Re-Distill** `KD-GBDT` | **Supervised Reference** `KD-GBDT` | `Δ(UDA − ZS)` [Paired 95% CI] | `Δ(UDA − AST)` [Paired 95% CI] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **16-Channel** (`A3` Holdout, 68 UAV / 16 BG) | **0.4666** *(5-fold: 0.4793)* | 0.7487 | **0.7528** | **0.8504±0.036** *(10-draw, k=10)* | **`+0.2735 [+0.1656, +0.3776]` SIG** | `+0.0041 [-0.0483, +0.0519]` (parity) |
| **Western Sydney** (`Test 1+2`, 134 UAV / 40 BG*) | **0.5767** | 0.7670 | **0.7015** | **0.7976** *(2 train flights)* | **`+0.1248 [+0.0142, +0.2354]` SIG** | `-0.0655 [-0.2043, +0.0745]` (parity) |
| **ITU-ARIS** (`IntervalDisjoint_Test`, 1 s) | **0.7515** | 0.8329 | **0.8373** | **0.9951** *(Full In-Domain, 3,817 win)* | `+0.0858 [-0.0855, +0.2611]` (n.s.) | `+0.0044 [-0.0344, +0.0405]` (parity) |

- **16-Channel Within-Scene Audit**: Matched `quiet_outdoor` UAV vs quiet BG = **`0.6958`** (`AST = 0.8561`); `< 0.50` pooled AUROC reflects scene confounding (`quiet_outdoor` UAV vs urban BG = `0.2511`) + urban traffic shift (`0.4166`).
- **10-Draw Balanced Few-Shot vs Balanced UDA (E4)**: Supervised few-shot strictly outperforms balanced UDA at every $k$ (`k=5`: `0.821 vs 0.559`; `k=10`: `0.850 vs 0.613`; `k=20`: `0.857 vs 0.677`; all paired 95% CIs > 0). UDA is positioned for passive/unlogged deployments with unannotated UAV activity (>=20–50%).
- **E5 Distance x Height & 3D Slant-Range Physics (Position-Clustered Robust SEs)**: Holding $\log(\sqrt{d^2+h^2})$ constant across $N=200$ independent recordings (`AST_logit ~ log(slant_range_m) + height_m + is_urban`, $R^2=0.500$), `height_m` retains a strongly positive effect under **CR1 position-clustered robust standard errors** (`G = 24` `(distance, height)` grid clusters, `df = 23`: $\beta = +0.0796/\text{m}, \text{SE} = 0.0073, t = +10.88, p = 1.51 \times 10^{-10}$; `G = 44` `(distance, height, scene)` clusters: $t = +6.46, p = 7.71 \times 10^{-8}$; `G = 4` array-position clusters: $t = +9.65, p = 2.36 \times 10^{-3}$), confirming reduced ground-absorption and near-ground traffic masking at higher hover altitudes.
  ![16-Channel Distance x Height AUROC Heatmap](./ext_16ch_distance_height_heatmap.png)
  ![16-Channel 3D Slant Range vs Hover Height Effect](./ext_16ch_slant_range_height_effect.png)
- **E6 Hard Negatives (45 Controlled FSD50K Replays, 10-draw `k=20` mean score @ 1% cal_bg)**: `engine_starting` (`AST 5/5`, `KD 5/5`), `bus` (`5/9`, `9/9`), `crowd` (`4/6`, `6/6`), `drill` (`7/12`, `10/12`), `fan` (`5/8`, `5/8`), `engine_steady` (`3/5`, `4/5`), `motorcycle` (`2/5`, `4/5`), `fixed_wing_aircraft` (`2/6`, `1/6`), `insect` (`2/7`, `4/7`), `siren` (`0/1`, `0/1`, *N=1*).
- **E9 True 3-Dataset 10-s LODO**: `AST` `0.8571` (->TRIDENT), `0.6953` (->16Ch), `0.7484` (->WS); separate 1-s single-source transfer `TRIDENT_1s -> ITU_1s`: `KD-GBDT 0.7515`, `AST 0.8329`.

### E10: Cross-Dataset Real-Background Energy Projection (`T4 + KD-896D-GBDT`, Including +50 mW MCU)

> Data: [ext_e10_energy_projection.csv](./ext_e10_energy_projection.csv) (+50.0 mW STM32F4 MCU added uniformly; Western Sydney has 40 BG windows [6.7 min, 2.5% FPR resolution] -> indicative only).

| Held-Out Test Corpus | Method | Target FPR | **UAV TPR** | **Actual BG FPR** | Profile A + MCU (Sav%) | Profile B Pluto + MCU (Sav%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| TRIDENT (In-Domain, 19.7 min BG) | In-Domain Bud <= 35% | 35% | **96.8%** | 31.3% | 3,137.7 mW (64.6%) | 608.8 mW (62.6%) |
| 16-Channel (Disjoint 54.3 min BG) | E2 Zero-Shot | 35% | 98.8% | 93.9% | 8,197.3 mW (7.5%) | 1,575.9 mW (3.1%) |
| 16-Channel (Disjoint 54.3 min BG) | **UDA AST Re-Distill** | **35% / 10%** | **79.7% / 48.9%** | 53.7% / 12.9% | 4,908.5 (44.6%) / **1,545.5 mW (82.6%)** | 940.8 (42.1%) / **287.4 mW (82.3%)** |
| Western Sydney* (6.7 min BG, indicative) | **UDA AST Re-Distill** | **35% / 10%** | **79.1% / 53.0%** | 55.0% / 27.5% | 5,013.9 (43.4%) / 2,735.6 mW (69.1%) | 960.7 (40.9%) / 516.1 mW (68.3%) |
| ITU-ARIS* (1-s, Single-Session BG) | **UDA AST Re-Distill 1s** | **35% / 10%** | **82.8% / 62.6%** | 36.0% / 11.3% | 3,486.1 (60.6%) / **1,449.4 mW (83.6%)** | 670.3 (58.8%) / **274.0 mW (83.1%)** |

---

## 8. Hardware-Aware Topology Selection (`T1` vs `T5-Conflict` vs `T4`, `gamma = 1.0`)

> Scripts & Data: `canonical_gamma1_t5_master.py` -> `canonical_gamma1_t5_summary.csv`, `canonical_t5_session_bootstrap_ci.csv`, `canonical_gamma1_t5_ledger.csv`.

### 8.1 T1 vs T4 Sample-Level Rescue Audit & Post-Hoc Design of `T5-Conflict`
- Stratifying `T1` vs `T4` on TRIDENT (`N = 477` clip-seeds = `159` unique clips x 3 seeds) shows **100.0% (13/13)** of clips rescued by `T4` over `T1` lie in the **Camera-Weak stratum (`p_vis_roi < 0.50`, `n = 93`, `19.5%`)**.
- Reversing the cascade to **`T5` (`Audio -> Camera -> RF`)** with rescue-only fusion `s = p_ac` (if RF sleeps) else `max(p_ac, p_full)` eliminates Silent-drone loss. Because `90.5%` of acoustically passed background frames have `p_vis_roi < 0.50`, **`T5-Conflict`** wakes RF only on **cross-modal conflict** (`pass_a & p_vis_roi < 0.50 & g_audio >= tau_conflict`, calibrated strictly OOF on training folds).
- *Post-Hoc Design Caveat*: Although `tau_conflict` is calibrated strictly OOF, the conflict rule itself was motivated by inspecting TRIDENT camera-weak errors and requires external validation on synchronized multi-modal field data.

### 8.2 Clip-Level Counts & Session-Clustered Paired Bootstrap (`B = 10,000`, `16` Positive Sessions)

| Gate | Regime | Comparison | Diff Norm (95% CI, p) | Diff Silent (95% CI) | Diff Eff 80/20 (95% CI, p) |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **KD-GBDT** | Oracle@1% | `T5-Conflict(Tgt<=3%, Act 4.5%) - T1` | `+1.05 pp` (`[0.00, +2.44]`, `p=0.069`, `5/477` cs = `4` clips) | `0.00 pp` (`[0, 0]`) | `+0.84 pp` (`[0.00, +1.96]`, `p=0.069`) |
| **KD-GBDT** | Strict OOF | `T5-Conflict(Tgt<=3%, Act 4.5%) - T1` | `+1.05 pp` (`[0.00, +2.18]`, `p=0.067`, `5/477` cs = `5` clips) | `0.00 pp` (`[0, 0]`) | `+0.84 pp` (`[0.00, +1.74]`, `p=0.067`) |
| **KD-GBDT** | Strict OOF | `T5-Conflict(<=3%) - T4(γ=1)` | `-1.26 pp` (`[-4.17, +0.87]`, `p=0.341`) | **`+9.22 pp` (`[+5.24, +13.33]`)** | `+0.84 pp` (`[-1.62, +2.75]`, `p=0.437`) |
| **KD-GBDT** | Strict OOF | `T4(γ=1) - T1` | `+2.31 pp` (`[-0.25, +5.98]`, `p=0.110`) | **`-9.22 pp` (`[-13.33, -5.24]`)** | `0.00 pp` (`[-2.22, +3.09]`, `p=0.943`) |
| **AST** | Strict OOF | `T4(γ=1) - T1` | **`+3.14 pp` (`[+0.71, +7.64]`, `p=0.0002`)** | `-2.31 pp` (`[-4.20, -0.46]`) | **`+2.05 pp` (`[+0.18, +5.78]`, `p=0.012`)** |

- *Why `T5-Naive`, `T5-Conflict(<=7%)`, and `T5-Conflict(<=3%)` have identical Strict OOF (`90.99%`, `3.11%` FPR)*: Verified per-sample (`0` prediction differences across all `477` drone and `354` BG clip-seeds). All `5` rescued drone clips under Strict OOF have high KD-GBDT audio scores (`[0.643, 0.736, 0.753, 1.000, 1.000]`) and still pass `tau_conflict` at `Tgt<=3%`, while the `84` suppressed BG RF wakeups (`100 -> 16`) had low `p_full_norm` and flipped `0` BG decisions.

### 8.3 Deployment Selection Guideline
1. **Power-First, Clear Visibility (Profile B)**: Use **`T1` (`94.2 mW`, 94.2% saving)** — recall gap vs `T5` (`+1.05 pp`, `p = 0.069`) is not significant on TRIDENT.
2. **Visual-Degradation Environments (Night/Fog/Occlusion, Profile B)**: Use **`T5-Conflict` (`171.0 mW`, 89.5% saving, `BG_RF = 4.5%`)** — preserves Silent-drone recall significantly better than `T4` (`+9.22 pp` OOF) at `3.6x` lower power, trading higher worst-case latency (`T_gate + T_cam + T_rf_cold`, pending E2 PlutoSDR cold-boot measurement).
3. **Camera-Expensive Hardware (Profile A: Cam 6 W >> SDR 2.5 W) or RF Fast-Path Early Warning**: Use **`T4 (γ = 1.0)`**.

---

## 9. Appendix: `gamma` Sensitivity Sweep (`[0.50, 1.50]`), FPR Invariance Proof, and Legacy `T4'` Note

| Gate | `gamma_hi / gamma_lo` | Oracle@1% EffRec (Norm / Silent) | Strict OOF EffRec (Norm / Silent, FPR) |
| :--- | :---: | :---: | :---: |
| **KD-896D-GBDT (35%)** | `0.50 / 1.50` | 94.88% (96.65 / 87.84) | 89.01% (91.61 / 78.62, 3.11%) |
| **KD-896D-GBDT (35%)** | `0.65 / 1.35` (Legacy) | 95.05% (96.65 / 88.68) | 89.27% (91.82 / 79.04, 3.11%) |
| **KD-896D-GBDT (35%)** | **`1.00 / 1.00` (Canonical, No `gamma`)** | **95.14% (96.44 / 89.94)** | **90.15% (92.45 / 80.92, 3.11%)** |
| **KD-896D-GBDT (35%)** | `1.50 / 0.50` | 94.38% (95.39 / 90.36) | 90.57% (92.66 / 82.18, 3.11%) |
| **AST (10%)** | `0.50 / 1.50` | 95.05% (96.02 / 91.19) | 93.96% (95.18 / 89.10, 2.26%) |
| **AST (10%)** | `0.65 / 1.35` (Legacy) | 95.35% (96.02 / 92.66) | 94.00% (95.18 / 89.31, 2.26%) |
| **AST (10%)** | **`1.00 / 1.00` (Canonical, No `gamma`)** | **95.30% (95.81 / 93.29)** | **94.09% (95.18 / 89.73, 2.26%)** |
| **AST (10%)** | `1.50 / 0.50` | 94.84% (95.18 / 93.50) | 94.13% (94.97 / 90.78, 2.26%) |

- **Why Strict OOF FPR Is Strictly Invariant Across All `gamma` (`3.11%` KD-GBDT, `2.26%` AST)**: Under `AST`, `333/354` (94.1%) background clip-seeds are rejected at Stage 1; of `21` reaching fusion, `20/21` have `p_rf < 0.50` and undergo the same strictly monotonic transform `p -> p^{gamma_lo}`, preserving rank order and quantile equivariance (`quantile(p^gamma) = quantile(p)^gamma`), while the lone clip with `p_rf >= 0.50` (`p_full = 0.7834`) stays above threshold for all `gamma`. Under `KD-GBDT`, `243/354` (68.6%) are rejected at Stage 1; of `111` reaching fusion, `98/111` have `p_rf < 0.50`, `5/111` take the RF fast-path (`p_rf >= 0.85`), and the `8/111` with `0.50 <= p_rf < 0.85` are bimodal (`p_full < 0.085` or `>= 0.783`) and never cross the threshold.
- **Archived `T4'` Ablation**: The earlier `T4'` ablation (`RF fast-path + p_ac`, no `gamma`) is superseded by canonical `T4 (gamma = 1.0)` and `T5-Conflict`; its raw CSVs (`p1_t4prime_shuffled_validation.csv`) remain archived in `cascade/results/` for reference only.
