# Cascade-UAV Complete Experimental Results Summary (DGX Spark Canonical Ledger, SHA-256 Verified)

> **Canonical Master Ledger**: [spark_master_ledger.csv](./spark_master_ledger.csv) (6,648 rows = 3 Seeds × 5 Folds × 277 Samples × 8 Methods)  
> **Global Provenance Hash (SHA-256)**: `f3eca4d77ca1011694de4d7e368aebde5d83b4f22c0184d89ed720f4cc16c6b3` (stored in [spark_master_ledger.sha256](./spark_master_ledger.sha256); all 18 ledger-derived CSVs pass mandatory SHA-256 `assert` verification)  
> **Unified Compute Platform**: NVIDIA DGX Spark (`aarch64` ARM64 1-thread CPU benchmarking + NVIDIA GB10 GPU training, PyTorch 2.14.1 + CUDA 13.0)  
> **Legacy C3 Power Model**: $P_{\text{idle}}=500\text{ mW}$, $P_{\text{mic}}=50\text{ mW}$, $P_{\text{rf}}=1536\text{ mW}$, $P_{\text{cam}}=3536\text{ mW}$, $p_{\text{silent}}=20\%$, $\pi=5\%$ (`AO-Tri` reference $= 5622.0\text{ mW}$ / `96.56%` EffRec@1%). See **Section 7** for full recalculation using official component datasheets.

---

## 1. Same-Platform Single-Thread CPU Latency & Compute Power Benchmark (DGX Spark ARM64, `num_threads=1`)

> Data: [spark_cpu_gate_benchmark.json](./spark_cpu_gate_benchmark.json)

| Audio Gate Model | Parameters | 1-s Window Mean (P50 / P95) | 10-s Window Mean | 1-s Cycle Compute Power ($2.4\text{ W} \times T$) | Same-Platform Speedup vs AST |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`AST` (ViT-Base)** | 86,187,264 | **1,878.45 ms** (1878.6 / 1879.9) | — | **4,508.27 mW** | 1.0× |
| `896D-LogReg` | 897 | **0.87 ms** (0.78 / 1.28) | 4.16 ms | **2.08 mW** | **2,164.6×** |
| `896D-GBDT` | ~1,500 nodes | **1.01 ms** (0.99 / 1.12) | 4.30 ms | **2.42 mW** | **1,860×** |
| **`KD-896D-GBDT` (AST→GBDT)** | ~1,500 nodes | **0.99 ms** (0.97 / 1.05) | 4.29 ms | **2.38 mW** | **1,895.1×** (10-s: **437.8×**) |
| `KD-896D-MLP` | 58,625 | **0.76 ms** (0.68 / 1.07) | — | **1.82 mW** | **2,472×** |
| `KD-TinyCNN` | 24,353 | — | 2.77 ms | **6.65 mW** | **677.5×** |

---

## 2. Table IV: 8-Method Comparison Under AST Gate (Spark Canonical Ledger, Budget ≤ 10%)

> Data: [spark_table4_8methods_ast.csv](./spark_table4_8methods_ast.csv)

| Method | OOF AUROC | Norm Rec | Sil Rec | **Eff Rec @1%** | **Δ(T4 − M) [31-Sess 95% CI]** | Sensor-Only Power (C3) | Full Power incl. AST+Idle (Saving) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `AO-AR` | 0.9515 | 94.34% | 25.79% | 80.63% | `+14.72% [+9.80, +18.86]` | 1,550.0 mW | 2,086.0 mW (+62.9%) |
| `AO-Tri` | 0.9837 | 98.11% | 90.36% | **96.56%** | `-1.22% [-5.23, +2.22]` | 5,050.0 mW | 5,622.0 mW (0.0%) |
| `TRIDENT-Late` | 0.9955 | 99.79% | 90.57% | 97.95% | `-2.60% [-6.39, +0.27]` | 5,050.0 mW | 5,622.0 mW (0.0%) |
| `TRIDENT-GMU` | 0.9904 | 100.00% | 89.52% | 97.90% | `-2.56% [-5.97, -0.24]` | 5,050.0 mW | 5,622.0 mW (0.0%) |
| `T1` (Audio→Cam) | 0.9784 | 93.29% | 93.29% | 93.29% | `+2.05% [-0.04, +6.15]` | 415.6 mW | 5,427.7 mW (+3.5%) |
| `T2` (Serial Hard) | 0.8576 | 89.52% | 0.00% | 71.61% | `+23.73% [+19.40, +29.66]` | 339.5 mW | 5,352.9 mW (+4.8%) |
| `T3` (Soft Full) | 0.9790 | 95.81% | 92.66% | 95.18% | `+0.17% [+0.00, +0.56]` | 572.3 mW | 5,588.1 mW (+0.6%) |
| **`T4` (AST Gate)** | **0.9794** | **96.02%** | **92.66%** | **95.35%** | **Reference (0.0)** | **453.2 mW** | **5,467.8 mW (+2.7%, AST overhead)** |

---

## 3. Priority-1 Core Results (Derived from the Single Canonical Spark Ledger)

### 3.1 Deployable Audio Gates (Table 1A: Pre-registered Budget FPR ≤ 35%, 3 Seeds × 5 Folds)

> Data: [unified_table1a_gates.csv](./unified_table1a_gates.csv)

| Gate Model | Gate AUROC | Gate TPR / FPR | **Eff Rec @1%** | **Δ(T4 − AO-Tri) [31-Sess 95% CI]** | Full Power C3 (Saving) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `896D-LogReg` (Baseline) | 0.9570 | 94.25% / 25.65% | **91.95%** | `-4.61% [-9.10, +0.11]` (0-in-CI) | **1,851.6 mW** (67.1%) |
| `KD-896D-MLP` (AST→MLP) | 0.9353 | 92.11% / 31.12% | 90.31% | `-6.25% [-11.42, -1.28]` | 2,113.4 mW (62.4%) |
| `KD-TinyCNN` (AST→CNN) | 0.9280 | 93.32% / 37.84% | 90.99% | `-5.58% [-10.41, -0.43]` | 2,417.7 mW (57.0%) |
| **`896D-GBDT`** | **0.9640** | **95.54% / 26.91%** | **94.05%** | **`-2.52% [-5.34, +0.24]` (0-in-CI)** | **1,944.1 mW** (65.4%) |
| **`KD-896D-GBDT` (AST→GBDT)** | **0.9738** | **96.82% / 31.32%** | **95.05%** | **`-1.51% [-4.46, +1.79]` (0-in-CI)** | **2,150.5 mW** (61.7%) |
| `AST` (ViT-Base Teacher) | 0.9805 | 96.92% / 13.56% | 94.42% | `-2.14% [-5.91, +1.32]` (0-in-CI) | **5,836.0 mW** (**−3.8%**) |

---

### 3.2 Periodic Duty Cycling & 5%–50% Power–Recall Pareto Frontier (Tables 2A & 2B)

> Data: [unified_table2a_pareto.csv](./unified_table2a_pareto.csv) | [spark_duty_cycling_baseline.csv](./spark_duty_cycling_baseline.csv)

![Spark Unified Power-Recall Pareto Frontier](./p1_power_recall_pareto_curve.png)

#### Table 2A: Inner-4-Fold OOF Gate Budget Sweep (5%–50%, Exact Match with Table 1A at 35%)

| Gate Budget | `T4 + KD-896D-GBDT`<br>EffRec / Power (Sav%) | `T1 + KD-896D-GBDT`<br>EffRec / Power (Sav%) | `T4 + 896D-LogReg`<br>EffRec / Power (Sav%) | `T1 + 896D-LogReg`<br>EffRec / Power (Sav%) |
| :---: | :---: | :---: | :---: | :---: |
| **5%** | 84.99% / 864.9 mW (84.6%) | 84.07% / 845.9 mW (85.0%) | 85.91% / 858.5 mW (84.7%) | 84.28% / 847.9 mW (84.9%) |
| **10%** | 90.99% / 1,037.1 mW (81.6%) | 90.15% / 970.9 mW (82.7%) | 88.22% / 1,091.1 mW (80.6%) | 86.16% / 1,023.1 mW (81.8%) |
| **15%** | 91.61% / 1,317.7 mW (76.6%) | 90.15% / 1,172.4 mW (79.1%) | 89.60% / 1,331.5 mW (76.3%) | 85.95% / 1,197.3 mW (78.7%) |
| **20%** | 93.92% / 1,584.4 mW (71.8%) | 92.66% / 1,376.2 mW (75.5%) | 89.60% / 1,372.4 mW (75.6%) | 85.95% / 1,225.7 mW (78.2%) |
| **25%** | **95.14% / 1,708.9 mW (69.6%)** | 93.92% / 1,463.8 mW (74.0%) | 90.23% / 1,448.0 mW (74.2%) | 86.58% / 1,283.8 mW (77.2%) |
| **30%** | 95.14% / 2,028.0 mW (63.9%) | 93.92% / 1,691.5 mW (69.9%) | 91.32% / 1,605.9 mW (71.4%) | 87.84% / 1,401.0 mW (75.1%) |
| **35%** | **95.05% / 2,150.5 mW (61.7%)** | 93.92% / 1,776.9 mW (68.4%) | **91.95% / 1,851.6 mW (67.1%)** | 88.47% / 1,572.9 mW (72.0%) |
| **40%** | 95.05% / 2,150.5 mW (61.7%) | 93.92% / 1,776.9 mW (68.4%) | 93.21% / 2,016.3 mW (64.1%) | 89.73% / 1,689.0 mW (70.0%) |
| **50%** | 94.93% / 2,994.3 mW (46.7%) | 90.99% / 2,377.0 mW (57.7%) | 93.21% / 2,057.2 mW (63.4%) | 89.73% / 1,717.5 mW (69.5%) |

#### Table 2B: Window-Level Periodic Duty Cycling (1 s ON every $T$ s, Random Arrival Phase)

> Data: [spark_periodic_duty_cycling_window.csv](./spark_periodic_duty_cycling_window.csv)

| Schedule / Period $T$ | Duty Cycle | Power C3 (Saving) | Expected First-Wake Wait | Flight Before Wake (15 m/s) | **$L=1\text{ s}$ Recall** | $L=2\text{ s}$ | $L=3\text{ s}$ | $L=5\text{ s}$ | **$L=10\text{ s}$** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`T4 + KD-GBDT` (1-s win, Bud ≤ 35%)** | Event-driven | **2,460.9 mW (56.2%)** | **0.04–0.37 s** | **0.6–5.6 m** | **90.23%** | — | — | — | — |
| **`T4 + KD-GBDT` (10-s win, Bud ≤ 35%)** | Event-driven | **2,150.5 mW (61.7%)** | **0.04–0.37 s** | **0.6–5.6 m** | — | — | — | — | **95.05%** |
| Periodic $T=1\text{ s}$ (`AO-Tri`) | 100.0% | 5,622.0 mW (0.0%) | 0.0 s | 0.0 m | 96.56% | 96.56% | 96.56% | 96.56% | 96.56% |
| Periodic $T=2\text{ s}$ | 50.0% | 3,086.0 mW (45.1%) | 0.5 s | 7.5 m | 48.26% | 96.56% | 96.56% | 96.56% | 96.56% |
| **Periodic $T=3\text{ s}$** | **33.3%** | **2,240.7 mW (60.1%)** | **1.0 s** | **15.0 m** | **32.29%** | **64.26%** | 96.56% | 96.56% | 96.56% |
| **Periodic $T=5\text{ s}$** | **20.0%** | **1,564.4 mW (72.2%)** | **2.0 s** | **30.0 m** | **19.16%** | **38.76%** | **58.00%** | 96.56% | 96.56% |
| **Periodic $T=10\text{ s}$** | **10.0%** | **1,057.2 mW (81.2%)** | **4.5 s** | **67.5 m** | **9.66%** | **19.21%** | **29.11%** | **48.34%** | **96.56%** |
| Periodic $T=20\text{ s}$ | 5.0% | 803.6 mW (85.7%) | 9.5 s | 142.5 m | 4.80% | 9.72% | 14.48% | 24.12% | 48.34% |

> [!NOTE]
> **Key Comparison Takeaway**:
> 1. **Long-dwell targets ($L \ge T$, e.g., 10-s clips)**: Periodic duty cycling at $T=10\text{ s}$ achieves `96.56%` recall at `1,057 mW` (81.2% saving), outperforming event-driven cascades in steady-state power, but incurs an unavoidable **4.5 s expected blind-window wait (67.5 m UAV transit at 15 m/s before sensor wake-up)**.
> 2. **Brief fly-by targets ($L=1\text{ s}$, matched 1-s window)**: `T4 + KD-GBDT (1-s win)` achieves **90.23%** (`2,461 mW`), whereas power-matched periodic cycling ($T=3\text{ s}, 2,241\text{ mW}$) drops to **32.29%** (**+57.9 pp** advantage).
> 3. Thus, the acoustic cascade's core advantage lies in **low-latency event-driven response (42–372 ms)** and **short-dwell target capture**, rather than static long-dwell scanning.

---

### 3.3 ESC-50 Acoustic Noise Stress Test & Noise-Aware Distillation (Table 4A)

> Data: [p1_noise_aware_kd_gbdt.csv](./p1_noise_aware_kd_gbdt.csv) (strict ESC-50 fold isolation: Train Folds 1–3 / Test Folds 4–5, 3-seed mean ± std)

![Spark Noise-Aware KD-GBDT Comparison](./p1_noise_aware_kd_gbdt_comparison.png)

| Noise Type | SNR | Clean `KD-896D-GBDT`<br>Gate AUROC | Clean `KD-896D-GBDT`<br>EffRec / Power (Sav%) | Noise-Aware `KD-896D-GBDT`<br>Gate AUROC | Noise-Aware `KD-896D-GBDT`<br>EffRec / Power (Sav%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Clean** | ∞ | **0.9738** | **95.1±1.5%** / 2,150.5 mW (61.7%) | 0.9654±0.0087 | 93.1±1.1% / **2,013.2 mW (64.2%)** |
| **Wind** | 20 / 10 / 0 dB | 0.9425 / 0.8876 / 0.8221 | 94.9 / 93.3 / 93.0% (48.9 / 38.6 / 27.2% Sav) | 0.9310 / 0.8873 / **0.8465** | 91.9 / 91.1 / 92.5% (**54.5 / 42.0** / 24.9% Sav) |
| **Rain** | 20 / 10 / 0 dB | 0.8017 / **0.6749 / 0.5103** | 83.5 / **77.2 / 66.5%** (36.3 / 34.6 / 32.9% Sav) | 0.7955 / **0.7408 / 0.5839** | 85.1 / **90.7 / 95.6%** (25.2 / 10.0 / 4.6% Sav) |
| **Traffic** | 20 / 10 / 0 dB | 0.8829 / 0.8163 / 0.7417 | 93.2 / 93.0 / 90.2% (19.9 / 10.6 / 9.3% Sav) | 0.8671 / 0.8043 / **0.7633** | 90.2 / 88.6 / **92.7%** (**27.5 / 17.1 / 12.8% Sav**) |
| **Human** | 20 / 10 / 0 dB | 0.8880 / 0.8219 / 0.7605 | 96.3 / 96.2 / 96.2% (4.7 / 3.6 / 3.6% Sav) | 0.8520 / 0.8123 / **0.7919** | 87.5 / 86.0 / 90.8% (**36.3 / 28.9 / 15.3% Sav**) |
| **4-Noise Macro Avg** | **20 / 10 / 0 dB** | 0.8788 / 0.8002 / 0.7087 | 92.0 / 89.9 / **86.5%** (27.5 / 21.9 / 18.3% Sav) | 0.8614 / **0.8112 / 0.7464** | 88.7 / 89.1 / **92.9%** (**35.9 / 24.5** / 14.4% Sav) |

---

## 4. Cross-Partition Robustness Across 4 Independent Session Splits (4 Partitions × 3 Seeds × 5 Folds = 60 Models)

> Data: [p1_shuffled_splits_robustness_3seeds.csv](./p1_shuffled_splits_robustness_3seeds.csv)

| 5-Fold Partition (3 Seeds each) | `AO-Tri` EffRec | `T4 + KD-GBDT` EffRec (Sav%) | `Δ(T4_KD − AO-Tri)` [95% CI] | **`Δ(T4_KD − T4_LogReg)` [95% CI]** | `Δ(T4_KD − T1_KD)` [95% CI] |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Default (Spark Ledger, 3s)** | **96.56%** | **95.05% (61.7%)** | `-1.51% [-4.46, +1.79]` | `+3.10% [-0.23, +7.19]` | `+1.13% [-1.49, +5.56]` |
| **Shuffled A (`seed=101`)** | 99.12% | 95.72% (70.4%) | `-3.40% [-6.37, -0.76]` | `+2.14% [-0.79, +5.47]` | `-0.29% [-2.21, +1.38]` |
| **Shuffled B (`seed=202`)** | 99.54% | 95.18% (60.9%) | `-4.36% [-8.88, -0.69]` | `+1.89% [-0.81, +5.52]` | `+1.89% [+0.00, +5.55]` |
| **Shuffled C (`seed=303`)** | 95.97% | 87.63% (58.8%) | `-8.34% [-11.38, -5.57]` | `+1.76% [-1.06, +4.61]` | `-2.31% [-9.86, +6.10]` |
| **4-Partition Mean ± Std** | **97.80±1.80%** | **93.40±3.85% (63.0±5.1%)** | **`-4.40 ± 2.88%`** | **`+2.22 ± 0.61%`** | **`+0.11 ± 1.85%`** |

*(Note: `Default` is taken directly from `spark_master_ledger.csv` and matches Tables IV, 1A, and 2A identically. `KD-GBDT` consistently outperforms `LogReg` by ~2–3 pp across all 4 partitions, though each single-partition 95% CI slightly crosses 0.)*

---

## 5. Priority-2 Supporting Evidence (All Recomputed on DGX Spark)

1. **Table 5A (RF Interference, 3 Seeds)**: [p2_table7_rf_interference_3seeds.csv](./p2_table7_rf_interference_3seeds.csv) — Wideband Wi-Fi Fixed FPR `25.4 ± 0.0%` → Adaptive **`2.8 ± 2.1%`**; 2.4 GHz Burst `25.1 ± 0.5%` → **`6.2 ± 2.1%`**.
2. **Table 5B (Visual Off-Axis Translation, 3 Seeds, Step 4 Protocol)**: [p2_table7_visual_translation_3seeds_fixed.csv](./p2_table7_visual_translation_3seeds_fixed.csv) — Under 40% translation with `KD-896D-GBDT`: Unimodal Cam `88.2 → 79.7%` (−25.2 pp at 20%), `T1` `92.5 → 85.3%` (`−7.2 pp`), `T4 Silent` `89.2 → 81.5%` (`−7.7 pp`), whereas **`T4 Eff` drops only `−2.8 pp` (`94.3 → 91.5%`)**.
3. **Three Sensitivity Sweeps (`T4 + KD-896D-GBDT`, SHA-256 Verified)**:
   - $\tau_{\text{fast}} \in [0.70, 0.95]$ ([unified_sens_fast_threshold.csv](./unified_sens_fast_threshold.csv)): EffRec **94.76%–95.05%**, C3 saving **61.1%–62.6%**;
   - $p_{\text{silent}} \in [0\%, 50\%]$ ([unified_sens_silent_ratio.csv](./unified_sens_silent_ratio.csv)): EffRec **96.65% → 92.66%**, C3 saving **62.5% → 60.7%**;
   - $\pi \in [1\%, 20\%]$ ([unified_sens_uav_prior.csv](./unified_sens_uav_prior.csv)): C3 saving **62.4% → 59.2%**.
4. **Wake-up Latency & 15 m/s Flight-Distance Margin**: [p2_wakeup_latency_analysis.csv](./p2_wakeup_latency_analysis.csv) — T4 Fast-Path wake+inference 42 ms (cold-start SDR 372 ms, end-to-end 15.6–20.6 m); extreme cold-start + 3-s persistence (4.6 s → 68.9 m) retains 31.1–81.1 m margin at 100–150 m detection radius.
5. **Strict Deployment Calibration Table (Actual FPR + FA/hr + Strict Recall + 31-Session Paired 95% CI)** ([spark_strict_deployment_table_with_ci.csv](./spark_strict_deployment_table_with_ci.csv) | [spark_direct_sys_fahr_window_persistence.csv](./spark_direct_sys_fahr_window_persistence.csv)):
   - *Background Duration*: 118 distinct 10-s background clips (19.7 min across 15 background sessions), evaluated over 3 seeds (354 clip-seed evaluations; $\text{FA/hr} = \text{Actual FPR} \times 360\text{ clips/hr}$).
   - *Calibration Protocol*: Upper block (`T1–T4`) uses **AST gate (budget FPR ≤ 10%)** with training-set calibrated `tau_sys`; lower block uses **deployable gates (budget FPR ≤ 35%)** with leak-free outer-4-fold OOF negative 99th-percentile `tau_sys`.
   - *Why T3 and T4 coincide under strict calibration*: 406/459 (88.5%) gate-passed drones take T4's RF fast-path (0 background samples; 321 samples have distinct `sys_score_norm`) and every fast-path drone is also confirmed by the camera in T3, while T4 avoids camera wake-up and lowers sensor power.

   | Method & Gate | Actual FPR | FA/hr [95% CI] | **ΔFA/hr (M − AO-Tri) [95% CI]** | Strict EffRec (N / S) | ΔEffRec (M − AO-Tri) [95% CI] |
   | :--- | :---: | :---: | :---: | :---: | :---: |
   | `AO-AR` (Always-On) | 7.34% | 26.4 [10.5, 46.7] | `-16.3 [-48.9, +14.0]` | 81.76% (94.5 / 30.6) | `-17.53% [-22.52, -13.06]` |
   | `AO-Tri` (Always-On) | 11.86% | 42.7 [16.5, 72.9] | Reference (0.0) | **99.29%** (100.0 / 96.4) | Reference (0.0) |
   | `TRIDENT-Late` (Always-On) | 3.39% | 12.2 [2.7, 28.2] | **`-30.5 [-58.8, -3.5]` SIG** | 97.02% (99.0 / 89.3) | `-2.26% [-4.04, -0.78]` |
   | `TRIDENT-GMU` (Always-On) | 11.02% | 39.7 [17.0, 68.1] | `-3.1 [-23.5, +18.7]` | 98.78% (100.0 / 93.9) | `-0.50% [-1.11, -0.09]` |
   | `T1` (AST, Bud ≤ 10%) | 2.54% | 9.2 [1.4, 18.1] | **`-33.6 [-57.3, -13.9]` SIG** | 96.02% (96.0 / 96.0) | `-3.27% [-6.54, -0.76]` |
   | `T2` (AST, Bud ≤ 10%) | 0.28% | 1.0 [0.0, 3.5] | **`-41.7 [-72.6, -15.6]` SIG** | 71.61% (89.5 / 0.0) | `-27.67% [-34.90, -22.60]` |
   | `T3` (AST, Bud ≤ 10%) | 1.98% | 7.1 [0.0, 15.5] | **`-35.6 [-58.7, -15.3]` SIG** | 96.02% (96.2 / 95.2) | `-3.27% [-6.58, -0.73]` |
   | **`T4` (AST, Bud ≤ 10%)** | **1.98%** | **7.1 [0.0, 15.5]** | **`-35.6 [-58.7, -15.3]` SIG** | **96.02%** (96.2 / 95.2) | `-3.27% [-6.58, -0.73]` |
   | **`T4 + KD-896D-GBDT` (Bud ≤ 35%)** | **3.11%** | **11.2 [1.0, 31.6]** | **`-31.5 [-64.7, +0.0]`** | **89.27%** (91.8 / 79.0) | `-10.02% [-16.37, -4.79]` |
   | `T1 + KD-896D-GBDT` (Bud ≤ 35%) | 2.82% | 10.2 [1.1, 23.8] | **`-32.5 [-58.7, -8.6]` SIG** | 90.15% (90.1 / 90.1) | `-9.14% [-14.73, -4.55]` |
   | `T4 + 896D-LogReg` (Bud ≤ 35%) | 3.95% | 14.2 [0.0, 36.0] | `-28.5 [-64.1, +2.5]` | 88.47% (90.6 / 80.1) | `-10.82% [-17.22, -5.65]` |

   - **1-s Window Persistence (`T4 + KD-896D-GBDT 1s` + Spark Backend, 3,600 decisions/hr)**:
     - Budget 5% (Oracle @ 1%): `Single 1s` = `49.8 FA/hr` (EffRec `73.88%`) → `Mean-3s` reduces to **`44.5 FA/hr`** while raising EffRec to **`80.93%` (+7.05 pp)**; `2-of-3` gives **`45.8 FA/hr`** (`80.16%`).
     - Budget 10% (Strict): `Single 1s` = `158.6 FA/hr` (EffRec `82.98%`) → `3-of-5` reduces to **`135.6 FA/hr`** while raising EffRec to **`87.74%` (+4.76 pp)**.

---

## 6. `T4'` Architectural Simplification Ablation (RF Fast-Path `p_rf ≥ 0.85` + Audio-Camera Head `p_ac`, No $\gamma$)

> Data: [p1_t4prime_shuffled_validation.csv](./p1_t4prime_shuffled_validation.csv) | [p2_table7_visual_translation_t4prime_3seeds.csv](./p2_table7_visual_translation_t4prime_3seeds.csv)

1. **Default (Spark Ledger) + Shuffled A/B/C Validation (`KD-896D-GBDT`, Budget ≤ 35%, 3 Seeds × 5 Folds)**:

| Partition | Oracle `T4'` vs `T4` (`Δ`) | Strict `T4'` (FPR) vs `T4` (FPR) | `Δ(T4' − T4)` [Strict 95% CI] | `Δ(T4' − T1)` [Strict 95% CI] |
| :--- | :---: | :---: | :---: | :---: |
| **Default (Spark Ledger)** | 94.84% vs 95.05% (`-0.21%`) | 91.28% (3.39%) vs 89.27% (3.11%) | `+2.01% [+1.01, +3.16]` | `+1.13% [-0.97, +4.29]` |
| **Shuffled A (`seed=101`)** | 95.14% vs 94.47% (`+0.67%`) | 93.67% (4.52%) vs 94.59% (2.54%) | `-0.92% [-1.87, +0.05]` | `+4.99% [+1.11, +9.79]` |
| **Shuffled B (`seed=202`)** | 94.26% vs 94.72% (`-0.46%`) | 89.35% (2.26%) vs 91.57% (2.26%) | `-2.22% [-3.73, -0.83]` | `+1.51% [-3.09, +5.85]` |
| **Shuffled C (`seed=303`)** | 91.87% vs 91.53% (`+0.34%`) | 82.98% (3.95%) vs 84.70% (4.52%) | `-1.72% [-3.83, +0.00]` | `+2.47% [-4.37, +10.89]` |

   - *Silent-Recall Audit*: On Default, unified-threshold `T4'` silent recall (84.91%) is lower than `T1` (90.15%) because 5/354 background clips trigger the RF fast-path and elevate the unified threshold `tau_T4'`. Using decoupled branch thresholds (`p_rf ≥ 0.85` OR `p_ac ≥ tau_ac`) restores silent recall to exactly `90.15%` (`EffRec = 93.84%`, FPR `3.95%`).
   - *$\gamma=0.65/1.35$ Transparency*: In `T3/T4`, $s = p_{\text{full}}^{\gamma}$ ($\gamma=0.65$ if `p_rf ≥ 0.5`, else $1.35$) is a fixed heuristic exponent mapping the earlier dual-threshold rule (`0.35 / 0.65`) onto a single continuous score. Removing $\gamma$ (`T4'`) preserves Oracle @ 1% performance (+0.18% mean across Shuffled A/B/C), but does not replicate the Default strict gain on Shuffled A/B/C (`−0.92%` to `−2.22%`), so `T4'` is reported as an architectural simplification ablation.

2. **`T4'` Visual Off-Axis Translation (3 Seeds, `KD-896D-GBDT`, Step 4 Protocol)**:
   - `Shift 0% → 20% → 40%`: Unimodal Cam `89.6 → 64.2 (−25.4) → 76.6%`; `T1` `94.3 → 83.2 (−11.1) → 83.2% (−11.1)`; `T4` `94.9 → 89.4 (−5.5) → 90.0% (−4.9)`; **`T4'` `94.0 → 89.6 (−4.4) → 89.4% (−4.6)`**.

---

## 7. Datasheet-Backed Hardware Power Recalculation (Replacing Placeholder Constants)

> Script: [recompute_datasheet_power.py](../recompute_datasheet_power.py) | Data: `datasheet_table4_8methods_ast.csv`, `datasheet_table1a_gates.csv`, `datasheet_table2a_pareto.csv`, `datasheet_table2b_periodic_duty_cycling.csv`, `datasheet_table4a_noise_aware.csv`, `datasheet_sensitivities.csv` (all verified against `spark_master_ledger.sha256` and exact 0.0 mW legacy C3 cross-check)

![Datasheet Dual-Profile Power-Recall Pareto](./p1_power_recall_pareto_datasheet_profiles.png)

### Hardware Component Specifications (Official Datasheets & Published Measurements)

| Component / Term | **Profile A: TRIDENT Original** | **Profile B: Low-Power 2.4 GHz Edge** | Conditions & Source |
| :--- | :---: | :---: | :--- |
| **Microphone** | **350 mW** (peak 500 mW) | **0.9 mW** (LP 0.4 mW) | A: Samson Meteor (5 V, 70/100 mA); B: TDK ICS-43434 (1.8 V, 490/230 µA) |
| **RF Receiver (2.4 GHz)** | **2,508 mW** (1-ch, 56 Msps) | **1,500 mW** *(est., pending E5 bench test)* / **2,500 mW** *(HackRF One official)* | A: Ettus USRP B210 (Ettus KB, 6 V); B: ADALM-PLUTO (AD9363, 325 MHz–3.8 GHz, ~1.5 W estimated RX pending E5 bench measurement); official HackRF One 2.5 W (500 mA @ 5 V) upper bound yields `AO-Tri = 2,625.9 mW`, `T4+KD-GBDT = 904.4 mW` (**65.6%** sensor saving, `EffRec = 95.05%` — nearly identical to Pluto's `65.7%` because RF dominates 92–95% of Profile B sensor power so saving ≈ $1 - r_{\text{rf}} = 65.4\%$), and `T1+KD-GBDT = 44.2 mW` (**98.3%** saving, `EffRec = 93.92%`, because `T1` omits the 2.5 W RF receiver completely [$r_{\text{rf}}=0\%$] and gates the 125 mW OV2640 at $r_{\text{cam}}=34.63\%$) |
| **Camera** | **6,000 mW** (max 6 W) | **125 mW** (bare sensor) | A: Marshall CV505 (12 V max); B: OmniVision OV2640 (UXGA 15 fps, excl. ISP/USB bridge) |
| **Sensor-Only `AO-Tri`** | **8,858.0 mW (8.86 W)** | **1,625.9 mW (1.63 W)** *(HackRF: 2,625.9 mW)* | $P_{\text{mic}} + P_{\text{rf}} + P_{\text{cam}}$ (**excludes always-on gate MCU**; adding a +50 mW STM32F4 reference pending E1 bench test shifts `T1` saving from `97.3% -> 94.2%` [Pluto] / `98.3% -> 96.4%` [HackRF] and `T4` saving from `65.7% -> 62.6%` [Pluto] / `65.6% -> 63.7%` [HackRF] / `65.8% -> 65.3%` [TRIDENT]) |
| **With Pi 5 Host Idle `AO-Tri`** | **10,730.0 mW (10.73 W)** | **3,497.9 mW (3.50 W)** | Adds Raspberry Pi 5 idle 1,800 mW (Geerling) + 36 mW/modality backend CNN inference delta |

### Core Table Recalculation Summary (Budget ≤ 35%, $p_{\text{silent}}=20\%$, $\pi=5\%$)

| Gate + Topology | EffRec@1% | RF / Cam Active Rate | **TRIDENT Original**<br>Sensor-Only (Saving) | **TRIDENT Original**<br>With Pi 5 Host (Saving) | **Low-Power 2.4 GHz Edge**<br>Sensor-Only (Saving) | **Low-Power 2.4 GHz Edge**<br>With Pi 5 Host (Saving) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `AO-Tri` (Always-On) | 96.56% | 100% / 100% | 8,858.0 mW (0.0%) | 10,730.0 mW (0.0%) | 1,625.9 mW (0.0%) | 3,497.9 mW (0.0%) |
| **`T4 + KD-896D-GBDT`** | **95.05%** | 34.6% / 30.2% | **3,027.7 mW (65.8%)** | **4,853.4 mW (54.8%)** | **558.1 mW (65.7%)** | **2,383.8 mW (31.9%)** |
| `T4 + 896D-GBDT` | 94.05% | 30.5% / 26.1% | 2,681.4 mW (69.7%) | 4,504.2 mW (58.0%) | 491.7 mW (69.8%) | 2,314.5 mW (33.8%) |
| `T4 + 896D-LogReg` | 91.95% | 28.9% / 24.2% | 2,526.7 mW (71.5%) | 4,347.9 mW (59.5%) | 464.2 mW (71.4%) | 2,285.4 mW (34.7%) |
| `T4 + AST` (ViT-Base) | 94.42% | 17.7% / 14.3% | 1,652.2 mW (81.3%) | **7,972.0 mW (25.7%)** | 284.6 mW (82.5%) | **6,604.4 mW (−88.8%)** |
| **`T1 + KD-896D-GBDT`** | 93.92% | 0.0% / 34.6% | **2,427.9 mW (72.6%)** | **4,242.7 mW (60.5%)** | **44.2 mW (97.3%)** | **1,859.0 mW (46.9%)** |
| Periodic $T=3\text{ s}$ ($L=1\text{ s}$: 32.3%) | 32.29% ($L=1\text{ s}$) | 33.3% / 33.3% | 3,186.0 mW (64.0%) | 5,010.0 mW (53.3%) | 542.6 mW (66.6%) | 2,366.6 mW (32.3%) |
| Periodic $T=10\text{ s}$ (4.5 s wait) | 96.56% ($L=10\text{ s}$) | 10.0% / 10.0% | 1,200.8 mW (86.4%) | 3,008.0 mW (72.0%) | 163.4 mW (90.0%) | 1,970.6 mW (43.7%) |

---

## 8. Cross-Dataset Generalization Across 4 UAV Acoustic Datasets (E2–E10)

> Scripts: [ext_16ch_e2_e3_e5.py](../ext_16ch_e2_e3_e5.py), [ext_16ch_e4_e6.py](../ext_16ch_e4_e6.py), [ext_ws_e7.py](../ext_ws_e7.py), [ext_itu_e8_e9_e10.py](../ext_itu_e8_e9_e10.py), [ext_audit_and_fixes.py](../ext_audit_and_fixes.py)  
> Splits & Hashed Ledgers: `ext_16ch_splits.json` (12 cal BG recs / 43.3 min vs 16 disjoint test BG recs / 54.3 min), `ext_16ch_master_ledger.csv` (`SHA-256: 8f75ae5efada702b...`), `ext_ws_splits.json`, `ext_ws_master_ledger.csv` (`SHA-256: 1f80c937c3c0604c...`), `ext_itu_master_ledger.csv` (`SHA-256: 4dbf291d1ce3a89b...`)

### External Datasets, Licenses, and Scope Boundaries
- **16-Channel UAV Acoustic Dataset v1.1.0** (CC BY 4.0; Southeast University): 273 recordings (200 hovering DJI Flip, 28 real field background ~97.6 min split 12 cal / 16 test by `recording_id`, 45 controlled FSD50K replays kept strictly separate), 48 kHz -> 16 kHz. *Boundary*: single UAV model, hovering only (cross-array / cross-site generalization).
- **Western Sydney Multi-Array Acoustic UAV Dataset**: 4 real outdoor moving flights across 2 sites (445 active 10-s windows with 3D GPS 4–183 m + 101 ambient outdoor windows: 61 cal / 40 test), 48 kHz -> 16 kHz. *Boundary*: ~10 min Site-1 calibration background is insufficient for tight tail-quantile calibration across Site 2 (Target 10% -> Actual 27.5% FPR under UDA).
- **ITU-ARIS Lab Acoustic Drone Dataset v1.0.0** (DOI `10.5281/zenodo.22682339`, CC BY 4.0): 5,491 1-s segments (4,491 drone + 1,000 background), 22.05 kHz -> 16 kHz, strictly split via `groups.json` / `split_interval_disjoint.json` (50% overlap). *Boundary*: single continuous session (~8.3 min BG); not used for FA/hr claims; evaluated strictly with 1-s models.
- **Hardware Latency Scope**: `KD-896D-GBDT` inference time (`0.99 ms`) is measured on DGX Spark ARM64 1-thread CPU; the model is designed for STM32 deployment (`kd_gbdt_model.c`, 1,008 nodes), with on-MCU E1 latency pending hardware measurement.

### Core External-Generalization Figure: Threshold-Free Energy Saving vs. UAV Recall

![Cross-Dataset Energy Saving vs UAV Recall Curves](./ext_cross_dataset_saving_recall_curves.png)

> Data: [ext_uda_paired_bootstrap_ci.csv](./ext_uda_paired_bootstrap_ci.csv) | [ext_16ch_within_scene_auroc.csv](./ext_16ch_within_scene_auroc.csv) | [ext_uda_vs_supervised_same_pool.csv](./ext_uda_vs_supervised_same_pool.csv) | [ext_uda_uav_ratio_sensitivity.csv](./ext_uda_uav_ratio_sensitivity.csv)

| Held-Out Test Set | `KD-896D-GBDT`<br>Zero-Shot AUROC (Single Fit) | `AST` Teacher<br>Zero-Shot AUROC | **UDA AST Re-Distill**<br>`KD-896D-GBDT` AUROC | **Supervised Reference**<br>`KD-896D-GBDT` AUROC | `Δ(UDA − ZS)` [Paired 95% CI] | `Δ(UDA − AST)` [Paired 95% CI] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **16-Channel** (`A3` Holdout, 68 UAV / 16 BG) | **0.4666** *(5-fold ens: 0.4793)* | 0.7487 | **0.7528** | **0.8504±0.036** *(10-draw few-shot, k=10)* | **`+0.2735 [+0.1656, +0.3776]` SIG** | `+0.0041 [-0.0483, +0.0519]` (parity) |
| **Western Sydney** (`Test 1+2`, 134 UAV / 40 BG*) | **0.5767** | 0.7670 | **0.7015** | **0.7976** *(2 train flights)* | **`+0.1248 [+0.0142, +0.2354]` SIG** | `-0.0655 [-0.2043, +0.0745]` (parity) |
| **ITU-ARIS** (`IntervalDisjoint_Test`, 1 s) | **0.7515** | 0.8329 | **0.8373** | **0.9951** *(Full In-Domain, 3,817 win — not few-shot)* | `+0.0858 [-0.0855, +0.2611]` (n.s.) | `+0.0044 [-0.0344, +0.0405]` (parity) |

- **Canonical Single-Model Zero-Shot & Within-Scene Audit**:
  - Main-text zero-shot uses the **single full-TRIDENT deployed model** (`0.5042` on full 200+28 16-Channel; `0.4666` on `A3` Holdout; 5-fold ensemble `0.5273` / `0.4793` noted in footnote only).
  - **Within-Scene vs Cross-Scene Audit** ([ext_16ch_within_scene_auroc.csv](./ext_16ch_within_scene_auroc.csv)): Label integrity verified 100%. In matched quiet conditions (`quiet_outdoor` UAV vs quiet BG), zero-shot `KD-896D-GBDT` achieves **`0.6958`** (`AST = 0.8561`); the `< 0.50` pooled AUROC arises from both scene-composition confounding (`quiet_outdoor` UAV vs urban traffic BG = **`0.2511`**) and genuine urban-traffic acoustic shift (`urban_outdoor` UAV vs urban BG = **`0.4166`**).
- **10-Draw Class-Balanced Few-Shot Sweep: Supervised vs. Balanced UDA (E4)** ([ext_16ch_fewshot_10draws_ci.csv](./ext_16ch_fewshot_10draws_ci.csv)):
  - With identical inverse-frequency class-balanced weights applied to **BOTH** UDA (using AST pseudo-label classes) and Supervised models across 10 random draws per $k$ on `A3` Holdout, supervised performance increases monotonically and **significantly outperforms balanced UDA at every $k$**:
    - $k=5$: UDA(bal) `0.559±0.043` vs Sup(bal) **`0.821±0.038`** (`Δ = +0.3099 [+0.197, +0.398]` SIG)
    - $k=10$: UDA(bal) `0.613±0.043` vs Sup(bal) **`0.850±0.036`** (`Δ = +0.2717 [+0.169, +0.354]` SIG)
    - $k=20$: UDA(bal) `0.677±0.021` vs Sup(bal) **`0.857±0.032`** (`Δ = +0.1954 [+0.118, +0.265]` SIG)
    - $k=50$: UDA(bal) `0.731±0.011` vs Sup(bal) **`0.867±0.017`** (`Δ = +0.1397 [+0.074, +0.209]` SIG)
    - $k=132$ (Full): UDA(bal) `0.760` vs Sup(bal) **`0.862`** (`Δ = +0.1017 [+0.042, +0.165]` SIG)
  - **Positioning**: When flight-log labels exist, supervised few-shot (`k=5–10`) is strictly superior; UDA via AST re-distillation is positioned specifically for passive/unlogged deployments containing unannotated UAV activity (≥20–50% UAV fraction).
- **E5 Leak-Free Distance × Height & 3D Slant-Range Physics (No `70 m` in Training, 10 Draws)** ([ext_16ch_e5_distance_no70m_leakfree.csv](./ext_16ch_e5_distance_no70m_leakfree.csv) | [ext_16ch_e5_distance_height_grid.csv](./ext_16ch_e5_distance_height_grid.csv) | [ext_16ch_slant_height_regression.csv](./ext_16ch_slant_height_regression.csv)):

  ![16-Channel Distance x Height AUROC Heatmap](./ext_16ch_distance_height_heatmap.png)
  ![16-Channel 3D Slant Range vs Hover Height Effect](./ext_16ch_slant_range_height_effect.png)

  - *Marginal trends only (individual Panel (b) cells have $n=2\text{--}3$ recs and are shown for completeness only)*: Aggregated across heights on `A3` Holdout (`k=20` trained strictly on `5–50 m`, ZERO `70 m` recordings in training), `KD-896D-GBDT` jumps from Zero-Shot `0.481 / 0.462 / 0.474 / 0.422 / 0.497 / 0.465` (`5–70 m`) to **`0.935±0.027 / 0.934±0.021 / 0.928±0.019 / 0.928±0.020 / 0.773±0.037 / 0.741±0.059`** (`AST`: `0.907→0.966` at 5 m; **`0.431→0.734±0.087`** at unseen 70 m).
  - *3D Slant-Range Regression ($N=200$ independent recordings, zero window pseudoreplication)*: Marginal zero-shot `AST` AUROC rises with hover height (`5 m: 0.704` -> `10 m: 0.746` -> `20 m: 0.812` -> `30 m: 0.816`, $n=50$ recs each) even though mean 3D slant range $\sqrt{d^2+h^2}$ increases (`28.5 -> 44.2 m`). Fitting `AST_logit ~ log(slant_range_m) + height_m + is_urban` ($R^2 = 0.500$) confirms both strong slant-range attenuation ($\beta = -1.631, t = -12.27, p = 4.9 \times 10^{-26}$) and a **highly significant positive altitude effect at matched 3D slant range** ($\beta_{\text{height}} = +0.0796/\text{m}, t = +9.49, p = 8.2 \times 10^{-18}$), consistent with reduced ground-absorption and near-ground traffic/multipath masking at higher altitudes.
- **E6 Noise Stress Test & 45 Controlled FSD50K Hard Negatives (Exact Counts)** ([ext_16ch_e6_snr_noise.csv](./ext_16ch_e6_snr_noise.csv) | [ext_16ch_e6_hard_negatives_counts.csv](./ext_16ch_e6_hard_negatives_counts.csv)):
  - Held-out `A3` mixed with Test BG at `Clean / 20 / 10 / 5 / 0 dB`: `E4 (k=20) KD-896D-GBDT` AUROC = `0.885 -> 0.870 -> 0.813 -> 0.790 -> 0.713`; `AST` = `0.931 -> 0.914 -> 0.872 -> 0.850 -> 0.784`.
  - Controlled FSD50K Replays (45 recs, 10 categories; evaluated using the **10-draw ensemble mean score of the `k=20` no-70m adapted model**, thresholded at the Target 1% `cal_bg` quantile; exact `windows [recs]` counts): `engine_starting` (`AST 5/5 [5/5]`, `KD 5/5 [5/5]`), `bus` (`5/9 [3/5]`, `9/9 [5/5]`), `crowd` (`4/6 [4/4]`, `6/6 [4/4]`), `drill_power_tool` (`7/12 [4/5]`, `10/12 [5/5]`), `mechanical_fan` (`5/8 [4/6]`, `5/8 [5/6]`), `engine_steady` (`3/5 [3/5]`, `4/5 [4/5]`), `motorcycle` (`2/5 [2/5]`, `4/5 [4/5]`), `fixed_wing_aircraft` (`2/6 [2/5]`, `1/6 [1/5]`), `insect` (`2/7 [2/4]`, `4/7 [3/4]`), `siren_alarm` (`0/1 [0/1]`, `0/1 [0/1]`, *N=1 window, statistically uninformative*).
- **E10 Footnotes & UAV Prior Sensitivity Appendix** ([ext_e10_prior_sensitivity.csv](./ext_e10_prior_sensitivity.csv)): (1) Western Sydney test BG has only **40 windows (6.7 min)** -> minimum FPR resolution `2.5%`, so Western Sydney energy numbers are **indicative only**. (2) TRIDENT vs ITU-ARIS at `31.3%` BG FPR differ by `72 mW` due to the `0.05 * TPR` prior term (`96.8%` vs `62.5%` TPR). (3) Across `prior ∈ {1%, 5%, 20%}`, E10 conclusions are invariant (e.g., TRIDENT saving `65.8% / 65.1% / 62.7%`; 16-Channel UDA `44.6% / 45.2% / 47.1%`; ITU-ARIS UDA `61.4% / 61.2% / 60.4%`).

### E9: True 3-Dataset 10-s LODO vs 1-s Single-Source Transfer

> Data: [ext_e9_lodo_summary.csv](./ext_e9_lodo_summary.csv)

- **True 3-Dataset LODO (10-s window)**:
  - `16Ch + Western Sydney -> TRIDENT`: `KD-896D-GBDT` `0.7364`, `896D-LogReg` `0.8116`, `AST` **`0.8571`**
  - `TRIDENT + Western Sydney -> 16Ch`: `KD-896D-GBDT` `0.5426`, `896D-LogReg` `0.5667`, `AST` **`0.6953`**
  - `TRIDENT + 16Ch -> Western Sydney`: `KD-896D-GBDT` `0.5799`, `896D-LogReg` `0.5653`, `AST` **`0.7484`**
- **Single-Source 1-s Cross-Dataset Transfer (separate from LODO)**:
  - `TRIDENT_1s -> ITU_ARIS_1s` (all 5,491 / `IntervalDisjoint_Test`): `KD-896D-GBDT` `0.8200 / 0.7515`, `AST` **`0.8867 / 0.8329`**.

### E10: Cross-Dataset Real-Background Energy Projection (`T4 + KD-896D-GBDT`, Matched Target 35% & 10% + UAV TPR)

> Data: [ext_e10_energy_projection.csv](./ext_e10_energy_projection.csv)

| Held-Out Test Corpus | Method | Target FPR | **UAV TPR** | **Actual BG FPR** | TRIDENT Original<br>Sensor-Only (Saving) | ADALM-PLUTO Edge<br>Sensor-Only (Saving) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| TRIDENT (In-Domain, 19.7 min BG) | In-Domain Bud ≤ 35% | 35% | **96.8%** | 31.3% | 3,087.7 mW (65.1%) | 558.8 mW (65.6%) |
| 16-Channel (Disjoint 54.3 min Test BG) | E2 Zero-Shot (TRIDENT $\theta_a$) | 35% | 98.8% | 93.9% | 8,147.3 mW (8.0%) | 1,525.9 mW (6.2%) |
| 16-Channel (Disjoint 54.3 min Test BG) | BG-Recal (no UAV samples) | 35% | **26.1%** | 46.9% | 4,199.0 mW (52.6%) | 745.5 mW (54.1%) |
| 16-Channel (Disjoint 54.3 min Test BG) | **UDA AST Re-Distill** | **35%** | **79.7%** | 53.7% | 4,858.5 mW (45.2%) | 890.8 mW (45.2%) |
| 16-Channel (Disjoint 54.3 min Test BG) | BG-Recal (no UAV samples) | 10% | **3.1%** | 11.3% | 1,274.0 mW (85.6%) | 178.5 mW (89.0%) |
| 16-Channel (Disjoint 54.3 min Test BG) | **UDA AST Re-Distill** | **10%** | **48.9%** | 12.9% | **1,495.5 mW (83.1%)** | **237.4 mW (85.4%)** |
| Western Sydney (6.7 min Test BG) | E7 Zero-Shot (TRIDENT $\theta_a$) | 35% | 96.3% | 92.5% | 8,031.5 mW (9.3%) | 1,502.8 mW (7.6%) |
| Western Sydney (6.7 min Test BG) | BG-Recal (no UAV samples) | 35% | **41.0%** | 20.0% | 2,053.9 mW (76.8%) | 341.2 mW (79.0%) |
| Western Sydney (6.7 min Test BG) | **UDA AST Re-Distill** | **35%** | **79.1%** | 55.0% | 4,963.9 mW (44.0%) | 910.7 mW (44.0%) |
| Western Sydney (6.7 min Test BG) | BG-Recal (no UAV samples) | 10% | **29.1%** | 17.5% | 1,826.4 mW (79.4%) | 293.4 mW (82.0%) |
| Western Sydney (6.7 min Test BG) | **UDA AST Re-Distill** | **10%** | **53.0%** | 27.5% | 2,685.6 mW (69.7%) | 466.1 mW (71.3%) |
| ITU-ARIS* (1-s, Single-Session Test BG) | E8 Zero-Shot 1s (TRIDENT $\theta_a$) | 35% | 100.0% | 97.3% | 8,429.8 mW (4.8%) | 1,580.3 mW (2.8%) |
| ITU-ARIS* (1-s, Single-Session Test BG) | BG-Recal 1s (no UAV samples) | 35% | **62.5%** | 31.3% | 3,015.6 mW (66.0%) | 532.6 mW (67.2%) |
| ITU-ARIS* (1-s, Single-Session Test BG) | **UDA AST Re-Distill 1s** | **35%** | **82.8%** | 36.0% | 3,436.1 mW (61.2%) | 620.3 mW (61.9%) |
| ITU-ARIS* (1-s, Single-Session Test BG) | BG-Recal 1s (no UAV samples) | 10% | **37.7%** | 6.7% | 969.1 mW (89.1%) | 132.8 mW (91.8%) |
| ITU-ARIS* (1-s, Single-Session Test BG) | **UDA AST Re-Distill 1s** | **10%** | **62.6%** | 11.3% | **1,399.4 mW (84.2%)** | **224.0 mW (86.2%)** |


---

## 10. Canonical `gamma = 1.0` Re-Run & Hardware-Aware Topology Selection (`T1` vs `T5-Conflict` vs `T4`)

> **Scripts & Artifacts**: `cascade/audit_t1_vs_t4_and_gamma_sweep.py`, `cascade/eval_t5_and_gamma1_canonical.py`, `cascade/canonical_gamma1_t5_master.py` -> `canonical_gamma1_t5_summary.csv`, `canonical_t5_session_bootstrap_ci.csv`, `canonical_gamma1_t5_ledger.csv`, `datasheet_table4_8methods_ast_gamma1.csv`, `audit_gamma_sensitivity_sweep.csv`, `p1_topology_pareto_gamma1_t5.png`.

### 10.1 Removal of Heuristic `gamma` Exponent (`gamma = 1.0` Canonical)
Sensitivity analysis across `gamma_hi / gamma_lo in [0.50, 1.50]` (see Appendix 10.6) showed that removing the heuristic exponent (`gamma = 1.0`, identity mapping) matches the legacy `(0.65, 1.35)` setting on Oracle@1% Effective Recall (`95.14%` vs `95.05%` for `KD-896D-GBDT`; `95.30%` vs `95.35%` for `AST`) while improving Strict OOF Effective Recall (`90.15%` vs `89.27%` for `KD-896D-GBDT`) and Silent-drone recall (`+1.26 pp` Oracle, `+1.88 pp` Strict OOF). All canonical `T4` tables below use `gamma = 1.0`.

### 10.2 T1 vs T4 Sample-Level Rescue Audit & Motivation for Reversed Cascade (`T5`)
Stratifying `T1` (`Audio -> Cam`) vs `T4` (`Audio -> RF -> Cam`) on TRIDENT (`N = 477` clip-seeds = `159` unique clips x 3 seeds) reveals that **100.0% (13/13)** of the clip-seeds rescued by `T4` over `T1` fall in the **Camera-Weak stratum (`p_vis_roi < 0.50`, `n = 93`, `19.5%`)**, where `T4` lifts Normal-drone recall by `+12.9 to +14.0 pp` (`84.9% -> 97.8%` at `gamma = 1.0`), while Camera-Mid (`0.50-0.85`) and Camera-Strong (`>= 0.85`) show `+0.0 pp` gain. However, on **Profile B** (PlutoSDR `1,500 mW` [est.] >> OV2640 `125 mW`), waking RF before the camera costs `607.7 mW` (`6.5x` T1's `94.2 mW`, including `+50 mW` STM32F4 MCU) and reduces Silent-drone recall (`89.94%` vs `93.92%`).

Reversing the stage order to **`T5` (`Audio -> Camera -> RF`)** with rescue-only / no-veto fusion `s = p_ac` (if RF sleeps) else `max(p_ac, p_full)` eliminates Silent-drone loss completely. Crucially, waking RF naively whenever `p_vis_roi < 0.50` (`T5-Naive`) does **not** suppress background RF wakeups because `90.5%` of acoustically passed background frames naturally have `p_vis_roi < 0.50` (`BG_RF = 28.25%`). Instead, **`T5-Conflict`** wakes RF only on **cross-modal conflict** (`pass_a & p_vis_roi < 0.50 & g_audio >= tau_conflict`), where `tau_conflict` is calibrated strictly OOF on training folds for a target BG RF wake budget.

> **Post-Hoc Design Caveat**: Although `tau_conflict` is calibrated strictly OOF on training folds, the cross-modal conflict rule itself was formulated after inspecting TRIDENT's camera-weak error distribution. External validation on synchronized multi-modal field recordings (e.g., hardware testbed deployment) is required to confirm out-of-dataset generalization.

### 10.3 Unified Canonical Table (`gamma = 1.0`, Clip-Seed & Unique-Clip Counts, Profile A & B + 50 mW MCU)

All cascade power figures include `+50 mW` STM32F4 MCU overhead; savings are relative to sensor-only `AO-Tri` (`8,858.0 mW` Profile A; `1,625.9 mW` Profile B Pluto; `2,625.9 mW` Profile B HackRF).

| Gate | Topology | Tgt / Act BG RF Wake | Oracle@1% Norm (Clip-Seeds / Unique Clips) | Oracle@1% Sil | Oracle@1% Eff | Strict OOF Eff (FPR) | Profile A + MCU | Profile B Pluto + MCU | Profile B HackRF + MCU |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **KD-896D-GBDT (35%)** | `AO-Tri` (Sensor Baseline) | 100% / 100.0% | 98.11% (`468/477`, `156.0/159`) | 90.36% | 96.56% | 89.18% (4.52%) | 8,858.0 mW (0.0%) | 1,625.9 mW (0.0%) | 2,625.9 mW (0.0%) |
| **KD-896D-GBDT (35%)** | `T1 (Audio->Cam)` | 0% / 0.0% | 93.92% (`448/477`, `149.3/159`) | **93.92%** | 93.92% | 90.15% (2.82%) | 2,477.9 mW (72.0%) | **94.2 mW (94.2%)** | **94.2 mW (96.4%)** |
| **KD-896D-GBDT (35%)** | `T4 (gamma=1.0)` | -- / 31.4% | 96.44% (`460/477`, `153.3/159`) | 89.94% | 95.14% | 90.15% (3.11%) | 3,061.6 mW (65.4%) | 607.7 mW (62.6%) | 954.0 mW (63.7%) |
| **KD-896D-GBDT (35%)** | `T5-Naive (p_vis<0.5)` | -- / 28.2% | 95.18% (`454/477`, `151.3/159`) | 93.92% | 94.93% | 90.99% (3.11%) | 3,175.4 mW (64.2%) | 511.4 mW (68.5%) | 789.5 mW (69.9%) |
| **KD-896D-GBDT (35%)** | `T5-Conflict (Tgt<=7%)` | 7.0% / 8.2% | 95.18% (`454/477`, `151.3/159`) | 93.92% | 94.93% | 90.99% (3.11%) | 2,696.2 mW (69.6%) | 224.8 mW (86.2%) | 311.8 mW (88.1%) |
| **KD-896D-GBDT (35%)** | **`T5-Conflict (Tgt<=3%)`** | **3.0% / 4.5%** | **94.97% (`453/477`, `151.0/159`)** | **93.92%** | **94.76%** | **90.99% (3.11%)** | **2,606.3 mW (70.6%)** | **171.0 mW (89.5%)** | **222.2 mW (91.5%)** |
| **AST (10%)** | `T1 (Audio->Cam)` | 0% / 0.0% | 93.29% (`445/477`, `148.3/159`) | 93.29% | 93.29% | 92.03% (1.69%) | 1,026.8 mW (88.4%) | 64.0 mW (96.1%) | 64.0 mW (97.6%) |
| **AST (10%)** | `T4 (gamma=1.0)` | -- / 5.9% | 95.81% (`457/477`, `152.3/159`) | 93.29% | 95.30% | 94.09% (2.26%) | 1,084.5 mW (87.8%) | 216.4 mW (86.7%) | 320.9 mW (87.8%) |
| **AST (10%)** | **`T5-Conflict (Tgt<=1%)`** | **1.0% / 1.7%** | **95.18% (`454/477`, `151.3/159`)** | **93.29%** | **94.80%** | **93.63% (1.69%)** | **1,090.3 mW (87.7%)** | **101.9 mW (93.7%)** | **127.3 mW (95.2%)** |

*Note on Identical Strict OOF Results Across T5 Variants (`90.99%`, `3.11%` FPR on KD-GBDT)*: Verified per-sample (`0` prediction differences across all `477` drone and `354` background clip-seeds between `T5-Naive` and `T5-Conflict (Tgt<=3%)`). Under Strict OOF, all `5` clip-seeds (`5` unique clips) rescued over `T1` have high KD-GBDT audio scores (`[0.643, 0.736, 0.753, 1.000, 1.000]`), so all `5` still exceed `tau_conflict` at `Tgt<=3%`, while the `84` suppressed background RF wakeups (`100 -> 16`) had low `p_full_norm` and flipped `0` background decisions. Comparisons against `AO-Tri` under Strict OOF are not directly equivalent because their actual FPRs differ (`3.11%` vs `4.52%`).

### 10.4 Session-Clustered Paired Bootstrap (`B = 10,000` over `16` Positive Sessions)

| Gate | Regime | Comparison | Diff Norm (95% CI, p) | Diff Silent (95% CI) | Diff Eff 80/20 (95% CI, p) | Diff Cam-Weak Norm (95% CI) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **KD-GBDT** | Oracle@1% | `T5-Conflict(<=3%) - T1` | `+1.05 pp` (`[0.00, +2.44]`, `p=0.069`) | `0.00 pp` (`[0, 0]`) | `+0.84 pp` (`[0.00, +1.96]`, `p=0.069`) | `+5.38 pp` (`[0.00, +13.33]`) |
| **KD-GBDT** | Strict OOF | `T5-Conflict(<=3%) - T1` | `+1.05 pp` (`[0.00, +2.18]`, `p=0.067`) | `0.00 pp` (`[0, 0]`) | `+0.84 pp` (`[0.00, +1.74]`, `p=0.067`) | `+5.38 pp` (`[0.00, +11.36]`) |
| **KD-GBDT** | Oracle@1% | `T5-Conflict(<=3%) - T4(γ=1)` | `-1.47 pp` (`[-5.11, 0.00]`, `p=0.703`) | `+3.98 pp` (`[0.00, +9.16]`) | `-0.38 pp` (`[-3.74, +1.57]`, `p=0.927`) | `-7.53 pp` (`[-19.81, 0.00]`) |
| **KD-GBDT** | Strict OOF | `T5-Conflict(<=3%) - T4(γ=1)` | `-1.26 pp` (`[-4.17, +0.87]`, `p=0.341`) | **`+9.22 pp` (`[+5.24, +13.33]`)** | `+0.84 pp` (`[-1.62, +2.75]`, `p=0.437`) | `-3.23 pp` (`[-19.75, +5.45]`) |
| **KD-GBDT** | Strict OOF | `T4(γ=1) - T1` | `+2.31 pp` (`[-0.25, +5.98]`, `p=0.110`) | **`-9.22 pp` (`[-13.33, -5.24]`)** | `0.00 pp` (`[-2.22, +3.09]`, `p=0.943`) | `+8.60 pp` (`[-3.39, +29.82]`) |
| **AST** | Oracle@1% | `T5-Conflict(<=1%) - T1` | `+1.89 pp` (`[0.00, +5.13]`, `p=0.069`) | `0.00 pp` (`[0, 0]`) | `+1.51 pp` (`[0.00, +4.10]`, `p=0.069`) | `+9.68 pp` (`[0.00, +21.05]`) |
| **AST** | Strict OOF | `T4(γ=1) - T1` | **`+3.14 pp` (`[+0.71, +7.64]`, `p=0.0002`)** | `-2.31 pp` (`[-4.20, -0.46]`) | **`+2.05 pp` (`[+0.18, +5.78]`, `p=0.012`)** | `+12.90 pp` (`[+2.38, +33.96]`) |

**Honest Interpretation**: On TRIDENT's `16` positive sessions, the recall gap between `T5-Conflict` and `T1` (`+1.05 pp`, `5/477` clip-seeds = `4` unique clips, `p = 0.069`) is **not statistically significant at `alpha = 0.05`**. Conversely, `T5-Conflict` matches `T4` in Effective Recall (`p = 0.44-0.93`) while **significantly outperforming `T4` on Silent drones under Strict OOF (`+9.22 pp`, `[+5.24, +13.33]`)** at `3.6x` lower Profile B power (`171 mW` vs `608 mW`).

### 10.5 Latency Trade-Off & Hardware-Aware Deployment Guideline

| Topology | Normal-Path Latency | Camera-Weak / Worst-Case Latency | Recommended Deployment Regime |
| :--- | :--- | :--- | :--- |
| **`T1 (Audio->Cam)`** | `T_gate + T_cam_wake + T_cam_inf` | Same (`T_rf` never invoked) | **Power-first, clear-visibility Profile B** (`94.2 mW`, 94.2% saving; statistically indistinguishable from `T5` on TRIDENT). |
| **`T5-Conflict (Audio->Cam->RF)`** | `T_gate + T_cam_wake + T_cam_inf` (when `p_vis >= 0.50`) | **`T_gate + T_cam_wake + T_cam_inf + T_rf_wake + T_rf_inf`** (PlutoSDR Linux cold-boot may add several seconds; pending E2 bench test) | **Visual-degradation Profile B** (night/fog/occlusion) when `~1.8x` T1 power (`171 mW`, `BG_RF = 4.5%`) and higher worst-case cold-boot latency are acceptable. |
| **`T4 (Audio->RF->Cam, γ=1)`** | `T_gate + T_rf_wake + T_rf_inf` (RF fast-path) | `T_gate + T_rf_wake + T_rf_inf + T_cam_wake + T_cam_inf` | **Camera-expensive hardware (Profile A: Cam 6 W >> SDR 2.5 W)** or missions requiring **low-latency RF fast-path early warning** before visual lock. |

### 10.6 Appendix: `gamma` Exponent Sensitivity Sweep (`[0.50, 1.50]`) & Strict OOF FPR Invariance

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

*Footnote on Strict OOF FPR Invariance (`3.11%` KD-GBDT, `2.26%` AST across all `gamma`)*: Under `AST`, `333/354` (94.1%) background clip-seeds are rejected at Stage 1 (`score = 0`); of the `21` reaching fusion, `20/21` have `p_rf < 0.50` (`0/21` fast-path) and share the same strictly monotonic transform `p -> p^{gamma_lo}`, which preserves rank order and quantile equivariance (`quantile(p^gamma) = quantile(p)^gamma`), leaving binary OOF decisions strictly invariant (the lone clip with `p_rf >= 0.50`, `p_full = 0.7834`, remains above threshold for all `gamma`). Under `KD-GBDT`, `243/354` (68.6%) are rejected at Stage 1; of `111` reaching fusion, `98/111` have `p_rf < 0.50` (strictly monotonic), `5/111` bypass `gamma` via fast-path (`p_rf >= 0.85`), and the `8/111` with `0.50 <= p_rf < 0.85` have bimodal `p_full` (`< 0.085` or `>= 0.783`) that never cross the OOF threshold.
