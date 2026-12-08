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
| **Event-Driven 1-s Matched Gate (10-Slice `kd_gbdt_1s_model.c`, Bud<=35%)** | 1 s / 1 s | `0.50 s` avg (`1.0 s` full fill) | `T1`: `0.14 s` \| `T4`: `0.37 s` / `0.51 s` | `T1`: `~0.14 s` \| `T4/T5`: `+Pluto cold-boot` *(TBD E2)* | **`0.64–1.51 s`** (`T1`: **`87.38%`**, Pluto+MCU **`99.9 mW [93.9%]`**; **`T5-Conflict`**: **`87.65%`** [`N=87.78/S=87.13`, `BG_RF=4.0%`], Pluto+MCU **`166.4 mW [89.8%]`**, ProfA+MCU `2,862.7 mW [67.7%]`; `T4`: **`90.39%`** [`N=92.39/S=82.39`], Pluto+MCU **`681.0 mW [58.1%]`**, HackRF+MCU `1,072.9 mW [59.1%]`, ProfA+MCU `3,409.8 mW [61.5%]`) |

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

## 4. Cross-Partition Robustness Across 4 Independent Session Splits (Single Unified Ledger: `AO-Tri`, `T1`, `T4_KD`, `T4_LogReg`, `T5-Conflict`)

> Data: [p1_shuffled_splits_t5_gamma1.csv](./p1_shuffled_splits_t5_gamma1.csv) | [p1_shuffled_splits_t5_bootstrap_ci.csv](./p1_shuffled_splits_t5_bootstrap_ci.csv)  
> *Single-Ledger Control*: `Default` is read directly from locked `spark_master_ledger.csv`, and `Shuffled A/B/C` evaluate all 6 methods on the **exact same trained model predictions** (exact `step0` loss incl. `l_gmu`), so every recall, power, and `Δ` gap below comes from one unified ledger.

| Partition (3 Seeds x 5 Folds) | `AO-Tri` Or / OOF (FPR) | `T1` Or / OOF (Pluto+MCU) | `T4_KD (γ=0.65/1.35)` Or / OOF | `T4_KD (γ=1.0)` Or / OOF (Pluto+MCU) | `T4_LogReg (γ=1.0)` Or / OOF (Pluto+MCU) | **`T5-Conflict (RF<=3%)`** BG_RF / Or / OOF (Pluto+MCU) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Default (Canonical Ledger)** | 96.56 / 89.18% (4.52%) | 93.92 / 90.15% (94.2 mW) | 95.05 / 89.27% | 95.14 / 90.15% (607.7 mW) | 91.99 / 88.64% (513.8 mW) | **4.52%** / 94.76 / **90.99%** (**171.0 mW**) |
| **Shuffled A (`seed=101`)** | 99.25 / 84.91% (9.89%) | 94.13 / 85.74% (82.1 mW) | 92.03 / 68.34% | 92.12 / 68.18% (449.9 mW) | 90.36 / 67.80% (475.1 mW) | **4.24%** / 94.13 / **86.46%** (**151.0 mW**) |
| **Shuffled B (`seed=202`)** | 99.16 / 91.03% (7.34%) | 94.76 / 87.21% (95.1 mW) | 93.96 / 86.88% | 94.17 / 86.92% (618.0 mW) | 90.99 / 73.04% (512.9 mW) | **4.52%** / 94.76 / **87.21%** (**165.2 mW**) |
| **Shuffled C (`seed=303`)** | 96.10 / 83.40% (5.93%) | 90.99 / 78.83% (98.2 mW) | 87.17 / 68.26% | 87.09 / 68.13% (655.9 mW) | 87.63 / 70.57% (749.8 mW) | **4.80%** / 91.15 / **79.20%** (**174.6 mW**) |
| **4-Partition Mean ± Std** | **97.77±1.67 / 87.13±3.57%** | **93.45±1.68 / 85.48±4.80% (92.4 mW)** | **92.05±3.49 / 78.19±11.46%** | **92.13±3.59 / 78.34±11.84% (582.9 mW)** | **90.24±1.87 / 75.01±9.33% (562.9 mW)** | **`4.5±0.2%`** / **93.70±1.73 / 85.96±4.93% (`165.4 mW`)** |

- **Unified 4-Split Differences (Oracle@1%, Same Ledger)**: `Δ(T5-Conflict − AO-Tri) = -4.07 ± 1.54 pp`; `Δ(T4_KD − AO-Tri) = -5.64 ± 3.25 pp`; `Δ(T4_KD − T4_LogReg) = +1.89 ± 1.75 pp`; `Δ(T4_KD γ=1.0 − γ=0.65/1.35) = +0.08 pp` Oracle / `+0.15 pp` OOF (identical).
- **Frozen Ledger & Run-to-Run Sensitivity Note**: All 12 canonical paper tables are frozen with SHA-256 checksums in [FROZEN_PAPER_LEDGER_SHA256.txt](./FROZEN_PAPER_LEDGER_SHA256.txt) (`p1_shuffled_splits_t5_gamma1.csv`: `19667915b4257a6f03bf74a9159e00e68c581f03e5a3a5f72f89c80437823456`). Because each 4-fold training set has only ~95 background clips, the 99th-percentile Strict OOF threshold is governed by the single highest background score; in `T4`, if GPU training variance pushes even one background clip across the RF fast-path boundary (`p_rf >= 0.85`), `tau_st` jumps sharply (causing large `T4` OOF variance `±11.8%`), whereas `T1` and `T5-Conflict` avoid RF fast-path jumps and remain far more stable (`±4.8–4.9%`). All reported numbers per partition are drawn strictly from this single frozen ledger.

---

## 5. Priority-2 Supporting Evidence & Strict OOF Calibration (`gamma = 1.0`)

1. **RF Interference Stress Test — `T1` vs `T5-Conflict` vs `T4` (3 Seeds x 5 Folds, `KD-896D-GBDT`, `gamma = 1.0`)**: [p2_rf_interference_t1_t5_t4_gamma1.csv](./p2_rf_interference_t1_t5_t4_gamma1.csv)
   - *Clean Normal*: `T1` `93.3% / 4.0% FPR`, `T5-Conflict` `95.2% / 4.0%`, `T4-Fixed` `96.2% / 4.0%`, `T4-Adaptive` `95.8% / 2.5%`.
   - *Wideband Wi-Fi*: **`T1` `93.3% / 4.0%` (immune)**, **`T5-Conflict` `95.6% / 6.8%`**, `T4-Fixed` `96.9% / 31.4%`, `T4-Adaptive` `93.9% / 4.0%`.
   - *2.4 GHz Burst*: **`T1` `93.3% / 4.0%` (immune)**, **`T5-Conflict` `95.6% / 6.8%`**, `T4-Fixed` `96.9% / 31.4%`, `T4-Adaptive` `93.9% / 9.0%`.
   - *In-Band FHSS*: **`T1` `93.3% / 4.0%` (immune)**, **`T5-Conflict` `94.8% / 5.4%`** (no RF detector needed!), `T4-Fixed` `96.4% / 27.1%`, `T4-Adaptive` `96.2% / 24.3%`.
2. **Visual Off-Axis Translation & ROI Ablation (3 Seeds, `gamma = 1.0`, Clean Mean-Blank Fill, Valid `0%–20%` Range)**: [q1_exp3_visual_roi_ablation.csv](./q1_exp3_visual_roi_ablation.csv) | [q1_exp3_visual_roi_ablation.png](./q1_exp3_visual_roi_ablation.png)
   - *Implementation & Valid Range (`0%–20%`)*: Uses image-mean blank fill (matching `mask_outer_background`, NOT circular roll) averaged over 4 directions (`right/left/down/up`). Shifts `> 20%` are excluded from main claims because shifting the raw full frame by `> 20%` before the `[0.20, 0.80]` Center-ROI crop slides both initially off-center drones (40% of frames) and peripheral site background/padding borders *into* the Center-ROI.
   - *Unified `0% -> 20%` Off-Axis Degradation (`KD-896D-GBDT`, `gamma = 1.0`, `Centre_Crop` — single source for Section 5 & Section 10.3)*: Unimodal Cam `87.6% -> 67.6%` (`-20.0 pp`), `T1` `93.9% -> 85.9%` (`-8.0 pp`), **`T5-Conflict` `93.9% -> 90.2%` (`-3.7 pp`)**, **`T4 (γ=1.0)` `93.5% -> 91.5%` (`-2.0 pp`)**.
   - *Center-ROI Rationale & Future-Work Recommendation*: The fixed `[0.20, 0.80]` Center-ROI crop (`mask_outer_background`) is a **TRIDENT anti-shortcut sanitization**: `Full_Frame` achieves `96.7%` at `0%` shift but drops `-25.4 pp` (`71.2%`) at `20%` shift, confirming it relies heavily on static scene context rather than the UAV itself. As a limitation, `18/45` (**40%**) of manually audited TRIDENT drone frames lie outside `[0.20, 0.80]` even at `0%` shift; as future work for production deployments, we recommend replacing fixed Center-ROI with a multi-site full-frame object detector (e.g., YOLO/NanoDet) or motion-based ROI proposal.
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


---

## 10. Q1 Revision Supplemental Experimental Suite (Experiments 1–7)

> **Scripts**: [q1_exp12456_ledger_suite.py](../q1_exp12456_ledger_suite.py), [q1_exp2_exp3_gpu.py](../q1_exp2_exp3_gpu.py), [q1_exp7_combined_interference.py](../q1_exp7_combined_interference.py)  
> All ledger-based ablations (Exp 1, 4, 5, 6) are strictly anchored to SHA-256 verified `spark_master_ledger.csv` (no retraining of frozen tables).

### 10.1 Exp 1: `T5-Conflict` Decision-Rule Ablation
> Data: [q1_exp1_t5_ablation.csv](./q1_exp1_t5_ablation.csv) | Figure: [q1_exp1_t5_ablation_pareto.png](./q1_exp1_t5_ablation_pareto.png)

| Variant | Ablated Component | BG RF Wake | DR RF Wake | Oracle Eff (Sil) | Strict OOF Eff (Sil) | Profile B Pluto + MCU (Sav%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `T1 (Audio->Cam)` | Base cascade (no RF) | 0.00% | 0.0% | 93.92% (93.92%) | 90.15% (90.15%) | **94.2 mW (94.2%)** |
| **`T5` (Full Conflict, RF<=3%)** | Complete rule (Audio + Cam<0.5 + No-veto) | **4.52%** | **16.6%** | **94.76% (93.92%)** | **90.99% (90.15%)** | **171.0 mW (89.5%)** |
| `T5-A` (No Audio Conf) | Remove `g >= tau_c` | **28.25%** | 19.5% | 94.93% (93.92%) | 90.99% (90.15%) | **511.4 mW (68.5%)** *(3.0x power)* |
| `T5-B` (No Cam Disagree) | Remove `p_vis < 0.50` | 4.24% | **86.2%** | 94.76% (93.92%) | 90.99% (90.15%) | 219.2 mW (86.5%) *(5.2x DR RF wake)* |
| `T5-C` (Allow RF Veto) | Replace `max(p_ac, p_full)` with `p_full` | 4.52% | 16.6% | 94.55% (93.71%) | 90.19% (**87.84%**) | 171.0 mW (89.5%) *(-2.31 pp OOF Sil)* |
| `T4` (`γ=1.0`, Ref) | RF-first cascade | 31.36% | 96.9% | 95.14% (89.94%) | 90.15% (80.92%) | 607.7 mW (62.6%) |

*Takeaway*: Every clause of `T5-Conflict` serves a distinct, verifiable role: removing Audio confidence (`T5-A`) inflates BG RF wake `6.3x` (`4.5% -> 28.3%`); removing Camera disagreement (`T5-B`) inflates drone RF wake `5.2x` (`16.6% -> 86.2%`) for `0.00 pp` recall gain; allowing RF veto (`T5-C`) degrades Strict OOF Silent recall by `-2.31 pp` for zero power saving.

### 10.2 Exp 2: `T5-Conflict` Threshold Stability Across All 4 Partitions (`1%–15%`)
> Data: [q1_exp2_t5_threshold_stability_4splits.csv](./q1_exp2_t5_threshold_stability_4splits.csv) | Figure: [q1_exp2_t5_threshold_stability_4splits.png](./q1_exp2_t5_threshold_stability_4splits.png)

Across `RF_Tgt in {1%, 3%, 5%, 7%, 10%, 15%}` on all 4 partitions (`Default`, `Shuffled A/B/C`), **all 4 partitions share the same stable operating band (`Tgt = 1%–5%`, Actual `BG_RF = 1.7%–7.1%`)**: radio-silent recall remains flat (`93.92%` Default, `94.34–94.76%` A, `93.92%` B, `91.40%` C) while Profile B Pluto+MCU power stays `114–207 mW` (`87–93%` saving). Raising `RF_Tgt` above `7%` (`10%–15%`) yields `0.00 pp` additional recall on every split while roughly doubling power (`249–346 mW`).

### 10.3 Exp 3: Visual Spatial Offset & ROI Strategy Ablation (4 Input Modes)
> Data: [q1_exp3_visual_roi_ablation.csv](./q1_exp3_visual_roi_ablation.csv) | Figure: [q1_exp3_visual_roi_ablation.png](./q1_exp3_visual_roi_ablation.png) (unified single-source visual translation table)

- `Full_Frame` (`96.7%` at 0% shift) drops sharply (`-25.4 pp` to `71.2%`) under 20% clean blank-fill translation, directly confirming that full-frame models rely heavily on static scene geometry rather than the UAV itself.
- `Centre_Crop` (`[0.20, 0.80]`) drops `-20.0 pp` on Unimodal Cam (`87.6% -> 67.6%`), whereas **`T5-Conflict` holds `93.9% -> 90.2%` (`-3.7 pp`)** and `T4` holds `93.5% -> 91.5%` (`-2.0 pp`), demonstrating multi-modal rescue of off-axis visual loss.
- Naïve peripheral pooling on a centre-trained CNN (`Multi_Region_5Crop`: `55.7%` Cam @ 0% shift; `Centre_Plus_Saliency`: `61.2%`) raises background max-scores and degrades 0%-shift sensitivity; as future work for production deployment, we recommend training a dedicated multi-site full-frame object detector (e.g., YOLO/NanoDet).

### 10.4 Exp 4: Low-FPR Statistical Reliability (`0.5%–5%` FPR & 15-Session False-Alarm Breakdown)
> Data: [q1_exp4a_fpr_operating_points.csv](./q1_exp4a_fpr_operating_points.csv) | [q1_exp4a_fpr_bootstrap_ci.csv](./q1_exp4a_fpr_bootstrap_ci.csv) | [q1_exp4b_bg_session_false_alarms.csv](./q1_exp4b_bg_session_false_alarms.csv) | Figure: [q1_exp4_low_fpr_reliability_and_sessions.png](./q1_exp4_low_fpr_reliability_and_sessions.png)

- *Finite-Sample Tail-Resolution Caveat (`0.5%` vs `1%`)*: Because each 4-fold training set contains only ~95 background clips, both the `0.5%` and `1%` target-FPR thresholds are governed by the single highest background score; `0.5%` is therefore reported as a reference point alongside `1%`, `2%`, and `5%`.
- *Multi-FPR Effective Recall (Oracle / Strict OOF) & Paired Session Bootstrap (`B=10,000`)*:
  - `0.5%`: `T5` `94.76 / 89.81%` vs `T4` `95.05 / 89.43%` (`Δ_OOF = +0.38 pp [-2.34, +2.59]`, comparable; Silent `+9.43 pp [+5.13, +13.79]` SIG).
  - `1.0%`: `T5` `94.76 / 90.99%` vs `T4` `95.14 / 90.15%` (`Δ_OOF = +0.84 pp [-1.62, +2.75]`, comparable; Silent `+9.22 pp [+5.24, +13.33]` SIG).
  - `2.0%`: `T5` `95.26 / 91.45%` vs `T4` `95.18 / 91.49%` (`Δ_OOF = -0.04 pp [-2.45, +1.46]`, comparable; Silent `+8.18 pp [+3.86, +12.89]` SIG).
  - `5.0%`: `T5` `95.85 / 94.84%` vs `T4` `95.30 / 94.47%` (`Δ_OOF = +0.38 pp [-1.07, +1.80]`, comparable; Silent `+3.56 pp [+1.68, +5.62]` SIG).
  - Across all four operating points, overall Effective Recall between `T5-Conflict` and `T4` is **statistically comparable** (all 95% CIs cross 0), while `T5-Conflict` **significantly outperforms `T4` on Silent-drone Strict OOF recall at every operating point**.
- *Per-Session False-Alarm Concentration (15 BG Sessions, Strict OOF @ 1%)*: False alarms are **heavily concentrated in just 2 of the 15 background sessions**. Each individual cascade (`T1`, `T4`, and `T5-Conflict`) raises **zero false alarms in 11 of the 15 sessions**, and **9 of the 15 sessions** are completely alarm-free across all three cascades jointly (`6` sessions have >=1 FA from at least one cascade: `BG_2, BG_4, BG_6, BG_7, BG_9, BG_10`): `AO-Tri` (`Background_2` 8 + `Background_4` 5 = `13/16` [81.3%]); `T1` (`Background_4` 5 + `Background_10` 3 = `8/10` [80.0%]); `T4` (`Background_4` alone = `8/11` [72.7%]); `T5-Conflict` (`Background_4` 5 + `Background_10` 4 = `9/11` [81.8%], reducing `Background_2` from 8 FAs in `AO-Tri` to 0).

### 10.5 Exp 5: Radio-Silent UAV Share Sensitivity (`0%–50%`) & Energy per Detected UAV (Model-Based)
> Data: [q1_exp5_silent_share_sensitivity.csv](./q1_exp5_silent_share_sensitivity.csv) | Figure: [q1_exp5_silent_share_energy_per_uav.png](./q1_exp5_silent_share_energy_per_uav.png)  
> *Note*: Model-based sensitivity analysis assuming $\pi = 5\%$ and 10-s windows (not a field measurement).

- **Recall Crossover at `p_silent = 30%`**: `T5-Conflict` (`94.65%`) overtakes `T4` (`94.49%`) at `30%` silent share and overtakes `AO-Tri` (`94.44% vs 94.23%`) at `50%`.
- **Energy per Detected UAV (Profile B Pluto+MCU)**: `AO-Tri` = `331–345 J`, `T4` = `126–131 J`, **`T5-Conflict` = `36.0–36.2 J`** (`3.5x` more efficient per detected target than `T4`), **`T1` = `20.1 J`**.

### 10.6 Exp 6: Comprehensive Audio-Gate Synthesis (Accuracy, Latency, Compute + Sensor Power)
> Data: [q1_exp6_audio_gate_synthesis.csv](./q1_exp6_audio_gate_synthesis.csv) | Figure: [q1_exp6_audio_gate_comprehensive_comparison.png](./q1_exp6_audio_gate_comprehensive_comparison.png)

Jointly comparing all 6 gates shows why `KD-896D-GBDT` (`0.99 ms` CPU, `50 mW` MCU, `AUROC 0.9738`, `EffRec 95.14%`, total Profile B `T4 = 608 mW` / `T5 = 171 mW`) dominates the deployment trade-off: `AST` (`1,878 ms`, `4,508 mW` compute) totals `4,793 mW` (`2.9x` higher than `AO-Tri`!), while lighter linear/MLP/TinyCNN gates lose `3.2–4.8 pp` recall.

### 10.7 Exp 7: Combined Environmental Interference (`4 x 4` Acoustic SNR x RF Interference Matrix + Zero-Cost Self-Monitor Fallback)
> Data: [q1_exp7_combined_noise_rf_matrix.csv](./q1_exp7_combined_noise_rf_matrix.csv) | Figure: [q1_exp7_combined_noise_rf_heatmap.png](./q1_exp7_combined_noise_rf_heatmap.png)

- **`T1` (Audio->Cam)**: 100% immune to all RF interference even at `0 dB` acoustic noise (`FPR = 8.9%`, `154.4 mW` Pluto+MCU across Clean/Wi-Fi/Burst/FHSS).
- **`T4-Fixed`**: Collapses under compound stress (`0 dB + Wi-Fi/Burst`: `82.4%` FPR, `1,293 mW`; `0 dB + FHSS`: `76.9%` FPR).
- **`T4-Adaptive`**: Controls Wi-Fi (`9.0%`) and Burst (`23.4%`) at `0 dB`, but collapses on `0 dB + In-Band FHSS` (`66.8%` FPR, `1,317 mW`).
- **Raw `T5-Conflict` Weakness**: Under simultaneous `0 dB` acoustic noise + wideband Wi-Fi/Burst, noise forces `g_audio >= tau_conflict` open (`782.8 mW`) and RF interference raises raw `T5-Conflict` FPR to `45.2–46.1%` (`33.1%` on FHSS).
- **Zero-Cost Fixes (`T5-AdaptiveRF` & `T5-SelfMonitor`)**:
  - Adding `T4-Adaptive`'s RF ambient-floor check to `T5`'s rescue branch (`T5-AdaptiveRF`) cuts `0 dB + Wi-Fi` FPR from `45.2% -> 8.9%` and `0 dB + Burst` from `46.1% -> 17.7%` (Clean Wi-Fi/Burst `7.0% -> 3.7%`).
  - Adding a zero-cost **self-monitoring gate-rate fallback** (`T5-SelfMonitor`: suspend RF rescue -> `T1` whenever rolling ambient gate pass rate `> 50%`) keeps full `T5-AdaptiveRF` on Clean audio (`150.2 mW`, `3.7–5.6%` FPR) while capping **ALL** `0 dB` compound-interference scenarios at **`8.9–10.3%` FPR** (`10.1%` even on `0 dB + In-Band FHSS`, vs `66.8%` for `T4-Adaptive`) and slashing `0 dB` power **`4.1x`** (`782.8 mW -> 192.8 mW`).
