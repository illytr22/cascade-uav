# Cascade-UAV 论文全量实验数据汇总（DGX Spark 单一账本 SHA-256 校验终版）

> **唯一权威账本**：[spark_master_ledger.csv](file:///home/student/dl_project/cascade-uav/cascade/results/spark_master_ledger.csv)（6,648 行 = 3 Seeds × 5 Folds × 277 Samples × 8 Methods）  
> **全局一致性哈希（SHA-256）**：`f3eca4d77ca1011694de4d7e368aebde5d83b4f22c0184d89ed720f4cc16c6b3`（已写入 [spark_master_ledger.sha256](file:///home/student/dl_project/cascade-uav/cascade/results/spark_master_ledger.sha256)，全部 8 张账本派生 CSV 均通过强制哈希 `assert` 校验）  
> **统一实验平台**：NVIDIA DGX Spark（`aarch64` ARM64 单核 CPU 计时 + NVIDIA GB10 GPU 训练，PyTorch 2.14.1 + CUDA 13.0）  
> **C3 新功耗模型**：$P_{\text{idle}}=500\text{ mW}$, $P_{\text{mic}}=50\text{ mW}$, $P_{\text{rf}}=1536\text{ mW}$, $P_{\text{cam}}=3536\text{ mW}$, $p_{\text{silent}}=20\%$, $\text{prior}=5\%$；**`AO-Tri` 基准 $= 5622.0\text{ mW}$ / `96.56%` EffRec@1%**

---

## 一、同平台单核 CPU 延迟与算力功耗基准（DGX Spark ARM64，`num_threads=1`）

> 数据：[spark_cpu_gate_benchmark.json](file:///home/student/dl_project/cascade-uav/cascade/results/spark_cpu_gate_benchmark.json)

| 音频门控模型 | 参数量 | 1s 窗口 Mean (P50 / P95) | 10s 窗口 Mean | 1s 周期算力功耗 ($2.4\text{ W} \times T$) | 同平台相对 AST 加速比 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`AST` (ViT-Base)** | 86,187,264 | **1,878.45 ms** (1878.6 / 1879.9) | — | **4,508.27 mW** | 1.0× |
| `896D-LogReg` | 897 | **0.87 ms** (0.78 / 1.28) | 4.16 ms | **2.08 mW** | **2,164.6×** |
| `896D-GBDT` | ~1,500 节点 | **1.01 ms** (0.99 / 1.12) | 4.30 ms | **2.42 mW** | **1,860×** |
| **`KD-896D-GBDT` (AST→GBDT)** | ~1,500 节点 | **0.99 ms** (0.97 / 1.05) | 4.29 ms | **2.38 mW** | **1,895.1×** (10s 窗 **437.8×**) |
| `KD-896D-MLP` | 58,625 | **0.76 ms** (0.68 / 1.07) | — | **1.82 mW** | **2,472×** |
| `KD-TinyCNN` | 24,353 | — | 2.77 ms | **6.65 mW** | **677.5×** |

---

## 二、表 IV：AST 门控下 8 种方法全量对比（Spark 单一账本，预算 ≤ 10%）

> 数据：[spark_table4_8methods_ast.csv](file:///home/student/dl_project/cascade-uav/cascade/results/spark_table4_8methods_ast.csv)

| 方法 | OOF AUROC | Norm Rec | Sil Rec | **Eff Rec @1%** | **Δ(T4 − M) [31-Sess 95% CI]** | 仅传感器功耗 | 含 AST+Idle 整机功耗 (节能率) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `AO-AR` | 0.9515 | 94.34% | 25.79% | 80.63% | `+14.72% [+9.80, +18.86]` | 1,550.0 mW | 2,086.0 mW (+62.9%) |
| `AO-Tri` | 0.9837 | 98.11% | 90.36% | **96.56%** | `-1.22% [-5.23, +2.22]` ✅ | 5,050.0 mW | 5,622.0 mW (0.0%) |
| `TRIDENT-Late` | 0.9955 | 99.79% | 90.57% | 97.95% | `-2.60% [-6.39, +0.27]` ✅ | 5,050.0 mW | 5,622.0 mW (0.0%) |
| `TRIDENT-GMU` | 0.9904 | 100.00% | 89.52% | 97.90% | `-2.56% [-5.97, -0.24]` | 5,050.0 mW | 5,622.0 mW (0.0%) |
| `T1` (Audio→Cam) | 0.9784 | 93.29% | 93.29% | 93.29% | `+2.05% [-0.04, +6.15]` | 415.6 mW | 5,427.7 mW (+3.5%) |
| `T2` (Serial Hard) | 0.8576 | 89.52% | 0.00% | 71.61% | `+23.73% [+19.40, +29.66]` | 339.5 mW | 5,352.9 mW (+4.8%) |
| `T3` (Soft Full) | 0.9790 | 95.81% | 92.66% | 95.18% | `+0.17% [+0.00, +0.56]` | 572.3 mW | 5,588.1 mW (+0.6%) |
| **`T4` (AST Gate)** | **0.9794** | **96.02%** | **92.66%** | **95.35%** | **Reference (0.0)** | **453.2 mW** | **5,467.8 mW (+2.7%, AST 过重)** |

---

## 三、第一优先核心结果（全部派生自同一 Spark 账本）

### 1. 可部署门控对比（表 1A：预注册预算 Gate FPR ≤ 35%，3 Seeds × 5 Folds）

> 数据：[unified_table1a_gates.csv](file:///home/student/dl_project/cascade-uav/cascade/results/unified_table1a_gates.csv)

| 门控方案 | Gate AUROC | Gate TPR / FPR | **Eff Rec @1%** | **Δ(T4 − AO-Tri) [31-Sess 95% CI]** | 整机功耗 (节能率) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `896D-LogReg` (原基线) | 0.9570 | 94.25% / 25.65% | **91.95%** | `-4.61% [-9.10, +0.11]` ✅ | **1,851.6 mW** (67.1%) |
| `KD-896D-MLP` (AST→MLP) | 0.9353 | 92.11% / 31.12% | 90.31% | `-6.25% [-11.42, -1.28]` | 2,113.4 mW (62.4%) |
| `KD-TinyCNN` (AST→CNN) | 0.9280 | 93.32% / 37.84% | 90.99% | `-5.58% [-10.41, -0.43]` | 2,417.7 mW (57.0%) |
| **`896D-GBDT`** | **0.9640** | **95.54% / 26.91%** | **94.05%** | **`-2.52% [-5.34, +0.24]` ✅** | **1,944.1 mW** (65.4%) |
| **`KD-896D-GBDT` (AST→GBDT)** | **0.9738** | **96.82% / 31.32%** | **95.05%** | **`-1.51% [-4.46, +1.79]` ✅** | **2,150.5 mW** (61.7%) |
| `AST` (ViT-Base 教师对照) | 0.9805 | 96.92% / 13.56% | 94.42% | `-2.14% [-5.91, +1.32]` ✅ | **5,836.0 mW** (**−3.8%**) |

---

### 2 & 3. 定时轮询基线 & 5%–50% 功耗–召回率帕累托前沿（表 2A & 2B）

> 数据：[unified_table2a_pareto.csv](file:///home/student/dl_project/cascade-uav/cascade/results/unified_table2a_pareto.csv) | [spark_duty_cycling_baseline.csv](file:///home/student/dl_project/cascade-uav/cascade/results/spark_duty_cycling_baseline.csv)

![Spark Unified Power-Recall Pareto Frontier](/home/student/.gemini/antigravity/brain/818b0d6c-8237-453b-acc9-0ce4a405b3e7/p1_power_recall_pareto_curve.png)

#### 表 2A：统一内层 OOF 门控预算 5%–50% 扫描（与表 1A 在 35% 处 100.00% 逐位一致）

| 门预算 | `T4 + KD-896D-GBDT`<br>EffRec / Power (Sav%) | `T1 + KD-896D-GBDT`<br>EffRec / Power (Sav%) | `T4 + 896D-LogReg`<br>EffRec / Power (Sav%) | `T1 + 896D-LogReg`<br>EffRec / Power (Sav%) |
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

#### 表 2B：窗口级周期调度（Periodic Duty Cycling：每 $T$ 秒开 1 秒，随机到达相位，含 $L=10\text{ s}$ 与同窗口 $L=1\text{ s}$ 公平对照）

> 数据：[spark_periodic_duty_cycling_window.csv](file:///home/student/dl_project/cascade-uav/cascade/results/spark_periodic_duty_cycling_window.csv)（均基于唯一 Spark 账本 `SHA-256: f3eca4d7...`）

| 调度方式 / 周期 $T$ | 占空比 | 整机功耗 (节能率) | 期望首检等待 | 唤醒前飞行距离 (15 m/s) | **$L=1\text{ s}$ 窗召回** | $L=2\text{ s}$ | $L=3\text{ s}$ | $L=5\text{ s}$ | **$L=10\text{ s}$** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`T4 + KD-GBDT` (1s 窗，预算≤35%)** | 事件触发 | **2,460.9 mW (56.2%)** | **0.04–0.37 s** | **0.6–5.6 m** | **90.23%** | — | — | — | — |
| **`T4 + KD-GBDT` (10s 窗，预算≤35%)** | 事件触发 | **2,150.5 mW (61.7%)** | **0.04–0.37 s** | **0.6–5.6 m** | — | — | — | — | **95.05%** |
| Periodic $T=1\text{ s}$ (`AO-Tri`) | 100.0% | 5,622.0 mW (0.0%) | 0.0 s | 0.0 m | 96.56% | 96.56% | 96.56% | 96.56% | 96.56% |
| Periodic $T=2\text{ s}$ | 50.0% | 3,086.0 mW (45.1%) | 0.5 s | 7.5 m | 48.26% | 96.56% | 96.56% | 96.56% | 96.56% |
| **Periodic $T=3\text{ s}$** | **33.3%** | **2,240.7 mW (60.1%)** | **1.0 s** | **15.0 m** | **32.29%** | **64.26%** | 96.56% | 96.56% | 96.56% |
| **Periodic $T=5\text{ s}$** | **20.0%** | **1,564.4 mW (72.2%)** | **2.0 s** | **30.0 m** | **19.16%** | **38.76%** | **58.00%** | 96.56% | 96.56% |
| **Periodic $T=10\text{ s}$** | **10.0%** | **1,057.2 mW (81.2%)** | **4.5 s** | **67.5 m** | **9.66%** | **19.21%** | **29.11%** | **48.34%** | **96.56%** |
| Periodic $T=20\text{ s}$ | 5.0% | 803.6 mW (85.7%) | 9.5 s | 142.5 m | 4.80% | 9.72% | 14.48% | 24.12% | 48.34% |

> [!NOTE]
> **诚实对比结论**：
> 1. **长驻留目标（$L \ge T$，如 10s 片段）**：周期调度在 $T=10\text{ s}$ 时仅用 `1,057 mW`（节能 81.2%）即可达到 `AO-Tri` 的 `96.56%` 召回，稳态功耗与召回率均优于声学级联；但代价是不可避免的 **4.5 s 期望盲区等待（15 m/s 下飞出 67.5 m 传感器才开机）**；
> 2. **短时飞越目标（$L=1\text{ s}$，同为 1s 窗口严格公平对比）**：`T4 + KD-GBDT (1s 窗)` 达到 **90.23%**（`2,461 mW`），而同等功耗的周期调度（$T=3\text{ s}, 2,241\text{ mW}$）仅 **32.29%**（差距 **+57.9 pp**）；
> 3. 因此声学级联的本质优势在于 **低延迟事件触发响应（42–372 ms）** 与 **短暂飞越目标捕获**，而非长驻留静态扫描。

---

### 4. ESC-50 声学环境噪声压力测试 & Noise-Aware 蒸馏（表 4A，Spark 账本）

> 数据：[p1_noise_aware_kd_gbdt.csv](file:///home/student/dl_project/cascade-uav/cascade/results/p1_noise_aware_kd_gbdt.csv)（严格隔离 ESC-50：Train Folds 1–3 / Test Folds 4–5，3 Seeds 均值 ± 标准差）

![Spark Noise-Aware KD-GBDT Comparison](/home/student/.gemini/antigravity/brain/818b0d6c-8237-453b-acc9-0ce4a405b3e7/p1_noise_aware_kd_gbdt_comparison.png)

| 噪声类型 | SNR | Clean `KD-896D-GBDT`<br>Gate AUROC | Clean `KD-896D-GBDT`<br>EffRec / Power (Sav%) | Noise-Aware `KD-896D-GBDT`<br>Gate AUROC | Noise-Aware `KD-896D-GBDT`<br>EffRec / Power (Sav%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Clean** | ∞ | **0.9738** | **95.1±1.5%** / 2,150.5 mW (61.7%) | 0.9654±0.0087 | 93.1±1.1% / **2,013.2 mW (64.2%)** |
| **Wind** | 20 / 10 / 0 dB | 0.9425 / 0.8876 / 0.8221 | 94.9 / 93.3 / 93.0% (48.9 / 38.6 / 27.2% Sav) | 0.9310 / 0.8873 / **0.8465** | 91.9 / 91.1 / 92.5% (**54.5 / 42.0** / 24.9% Sav) |
| **Rain** | 20 / 10 / 0 dB | 0.8017 / **0.6749 / 0.5103** | 83.5 / **77.2 / 66.5%** (36.3 / 34.6 / 32.9% Sav) | 0.7955 / **0.7408 / 0.5839** | 85.1 / **90.7 / 95.6%** (25.2 / 10.0 / 4.6% Sav) |
| **Traffic** | 20 / 10 / 0 dB | 0.8829 / 0.8163 / 0.7417 | 93.2 / 93.0 / 90.2% (19.9 / 10.6 / 9.3% Sav) | 0.8671 / 0.8043 / **0.7633** | 90.2 / 88.6 / **92.7%** (**27.5 / 17.1 / 12.8% Sav**) |
| **Human** | 20 / 10 / 0 dB | 0.8880 / 0.8219 / 0.7605 | 96.3 / 96.2 / 96.2% (4.7 / 3.6 / 3.6% Sav) | 0.8520 / 0.8123 / **0.7919** | 87.5 / 86.0 / 90.8% (**36.3 / 28.9 / 15.3% Sav**) |
| **4类宏平均** | **20 / 10 / 0 dB** | 0.8788 / 0.8002 / 0.7087 | 92.0 / 89.9 / **86.5%** (27.5 / 21.9 / 18.3% Sav) | 0.8614 / **0.8112 / 0.7464** | 88.7 / 89.1 / **92.9%** (**35.9 / 24.5** / 14.4% Sav) |

---

## 四、跨随机 Session 划分稳健性（4 组划分 × 3 Seeds × 5 Folds = 60 个端到端模型）

> 数据：[p1_shuffled_splits_robustness_3seeds.csv](file:///home/student/dl_project/cascade-uav/cascade/results/p1_shuffled_splits_robustness_3seeds.csv)

| 5-Fold 划分（每组 3 Seeds） | `AO-Tri` EffRec | `T4 + KD-GBDT` EffRec (Sav%) | `Δ(T4_KD − AO-Tri)` [95% CI] | **`Δ(T4_KD − T4_LogReg)` [95% CI]** | `Δ(T4_KD − T1_KD)` [95% CI] |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Default (Spark Ledger, 3s)** | **96.56%** | **95.05% (61.7%)** | `-1.51% [-4.46, +1.79]` ✅ | `+3.10% [-0.23, +7.19]` | `+1.13% [-1.49, +5.56]` |
| **Shuffled A (`seed=101`)** | 99.12% | 95.72% (70.4%) | `-3.40% [-6.37, -0.76]` | `+2.14% [-0.79, +5.47]` | `-0.29% [-2.21, +1.38]` |
| **Shuffled B (`seed=202`)** | 99.54% | 95.18% (60.9%) | `-4.36% [-8.88, -0.69]` | `+1.89% [-0.81, +5.52]` | `+1.89% [+0.00, +5.55]` |
| **Shuffled C (`seed=303`)** | 95.97% | 87.63% (58.8%) | `-8.34% [-11.38, -5.57]` | `+1.76% [-1.06, +4.61]` | `-2.31% [-9.86, +6.10]` |
| **全部 4 组划分 Mean ± Std** | **97.80±1.80%** | **93.40±3.85% (63.0±5.1%)** | **`-4.40 ± 2.88%`** | **`+2.22 ± 0.61%`** | **`+0.11 ± 1.85%`** |

*(注：`Default` 行直接取自唯一权威 `spark_master_ledger.csv`，与表 IV / 表 1A / 表 2A 100% 逐位一致；全部 4 组划分中 `KD-GBDT` 均一致领先 `LogReg` 约 2–3 pp，方向完全一致但单划分 95% CI 均略跨过 0。)*

---

## 五、第二优先补全证据（全部在 DGX Spark 统一生成）

1. **表 5A（RF 干扰 3 Seeds，Spark 重训）**：[p2_table7_rf_interference_3seeds.csv](file:///home/student/dl_project/cascade-uav/cascade/results/p2_table7_rf_interference_3seeds.csv) — 宽带 Wi-Fi Fixed FPR `25.4 ± 0.0%` → Adaptive **`2.8 ± 2.1%`**；2.4GHz 突发 `25.1 ± 0.5%` → **`6.2 ± 2.1%`**。
2. **表 5B（视觉离轴平移 3 Seeds，Spark 重训，原 Step 4 协议）**：[p2_table7_visual_translation_3seeds_fixed.csv](file:///home/student/dl_project/cascade-uav/cascade/results/p2_table7_visual_translation_3seeds_fixed.csv) — 40% 平移下 `KD-896D-GBDT`: Unimodal Cam `88.2 → 79.7%`（20% 时跌 `−25.2 pp`），`T1` `92.5 → 85.3%` (`−7.2 pp`)，`T4 Silent` `89.2 → 81.5%` (`−7.7 pp`)，而 **`T4 Eff` 仅跌 `−2.8 pp` (`94.3 → 91.5%`)**。
3. **三项敏感性分析（`T4 + KD-896D-GBDT`，Spark 账本 SHA-256 一致）**：
   - $\tau_{\text{fast}} \in [0.70, 0.95]$（[unified_sens_fast_threshold.csv](file:///home/student/dl_project/cascade-uav/cascade/results/unified_sens_fast_threshold.csv)）：EffRec **94.76%–95.05%**，节能 **61.1%–62.6%**；
   - $p_{\text{silent}} \in [0\%, 50\%]$（[unified_sens_silent_ratio.csv](file:///home/student/dl_project/cascade-uav/cascade/results/unified_sens_silent_ratio.csv)）：EffRec **96.65% → 92.66%**，节能 **62.5% → 60.7%**；
   - $\pi \in [1\%, 20\%]$（[unified_sens_uav_prior.csv](file:///home/student/dl_project/cascade-uav/cascade/results/unified_sens_uav_prior.csv)）：节能 **62.4% → 59.2%**。
4. **唤醒延迟与 15 m/s 飞行距离**：[p2_wakeup_latency_analysis.csv](file:///home/student/dl_project/cascade-uav/cascade/results/p2_wakeup_latency_analysis.csv) — T4 Fast-Path 唤醒+推理 42 ms（冷启动 SDR 372 ms，端到端 15.6–20.6 m），极端冷启动+3s 持续性（4.6 s → 68.9 m）在 100–150 m 探测半径下仍有 31.1–81.1 m 裕度。
5. **严格部署态标定表（Actual FPR + FA/hr + Strict Recall + 31-Session 配对 95% CI）**（[spark_strict_deployment_table_with_ci.csv](file:///home/student/dl_project/cascade-uav/cascade/results/spark_strict_deployment_table_with_ci.csv) | [spark_direct_sys_fahr_window_persistence.csv](file:///home/student/dl_project/cascade-uav/cascade/results/spark_direct_sys_fahr_window_persistence.csv)）：
   - *表注 1（背景时长）*：118 distinct 10-s background clips (19.7 min across 15 background sessions), evaluated over 3 training seeds (354 clip-seed evaluations; $\text{FA/hr} = \text{Actual FPR} \times 360\text{ clips/hr}$)。
   - *表注 2（门控与阈值口径）*：上半表 `T1–T4` 采用 **AST 门控（预算 FPR ≤ 10%）** 与训练集内标定 `tau_sys`；下半表为**可部署门控（预算 FPR ≤ 35%）**，系统阈值 `tau_sys` 采用严格无泄漏的外层其余 4 折 OOF 负样本 99% 分位数标定。
   - *表注 3（T3 与 T4 一致原因）*：T3 and T4 coincide under strict calibration because 406/459 (88.5%) gate-passed drones take T4's RF fast-path (0 background samples; 321 samples have distinct `sys_score_norm`) and every fast-path drone is also confirmed by the camera in T3, while T4 avoids camera wake-up and lowers sensor power.

   | 方法与门控 | Actual FPR | FA/hr [95% CI] | **ΔFA/hr (M − AO-Tri) [95% CI]** | Strict EffRec (N / S) | ΔEffRec (M − AO-Tri) [95% CI] |
   | :--- | :---: | :---: | :---: | :---: | :---: |
   | `AO-AR` (Always-On) | 7.34% | 26.4 [10.5, 46.7] | `-16.3 [-48.9, +14.0]` | 81.76% (94.5 / 30.6) | `-17.53% [-22.52, -13.06]` |
   | `AO-Tri` (Always-On) | 11.86% | 42.7 [16.5, 72.9] | Reference (0.0) | **99.29%** (100.0 / 96.4) | Reference (0.0) |
   | `TRIDENT-Late` (Always-On) | 3.39% | 12.2 [2.7, 28.2] | **`-30.5 [-58.8, -3.5]` ✅ SIG** | 97.02% (99.0 / 89.3) | `-2.26% [-4.04, -0.78]` |
   | `TRIDENT-GMU` (Always-On) | 11.02% | 39.7 [17.0, 68.1] | `-3.1 [-23.5, +18.7]` | 98.78% (100.0 / 93.9) | `-0.50% [-1.11, -0.09]` |
   | `T1` (AST, Bud ≤ 10%) | 2.54% | 9.2 [1.4, 18.1] | **`-33.6 [-57.3, -13.9]` ✅ SIG** | 96.02% (96.0 / 96.0) | `-3.27% [-6.54, -0.76]` |
   | `T2` (AST, Bud ≤ 10%) | 0.28% | 1.0 [0.0, 3.5] | **`-41.7 [-72.6, -15.6]` ✅ SIG** | 71.61% (89.5 / 0.0) | `-27.67% [-34.90, -22.60]` |
   | `T3` (AST, Bud ≤ 10%) | 1.98% | 7.1 [0.0, 15.5] | **`-35.6 [-58.7, -15.3]` ✅ SIG** | 96.02% (96.2 / 95.2) | `-3.27% [-6.58, -0.73]` |
   | **`T4` (AST, Bud ≤ 10%)** | **1.98%** | **7.1 [0.0, 15.5]** | **`-35.6 [-58.7, -15.3]` ✅ SIG** | **96.02%** (96.2 / 95.2) | `-3.27% [-6.58, -0.73]` |
   | **`T4 + KD-896D-GBDT` (Bud ≤ 35%)** | **3.11%** | **11.2 [1.0, 31.6]** | **`-31.5 [-64.7, +0.0]`** | **89.27%** (91.8 / 79.0) | `-10.02% [-16.37, -4.79]` |
   | `T1 + KD-896D-GBDT` (Bud ≤ 35%) | 2.82% | 10.2 [1.1, 23.8] | **`-32.5 [-58.7, -8.6]` ✅ SIG** | 90.15% (90.1 / 90.1) | `-9.14% [-14.73, -4.55]` |
   | `T4 + 896D-LogReg` (Bud ≤ 35%) | 3.95% | 14.2 [0.0, 36.0] | `-28.5 [-64.1, +2.5]` | 88.47% (90.6 / 80.1) | `-10.82% [-17.22, -5.65]` |

   - **1s 窗口持续性实测（`T4 + KD-896D-GBDT 1s` + 真实 Spark 后端，每秒 1 次决策 = 3,600 次/小时）**：
     - 预算 5%（Oracle @ 1%）：`Single 1s` = `49.8 FA/hr`（EffRec `73.88%`）→ `Mean-3s` 降至 **`44.5 FA/hr`** 且 EffRec 升至 **`80.93%` (+7.05 pp)**；`2-of-3` 为 **`45.8 FA/hr`**（EffRec `80.16%`）；
     - 预算 10%（Strict）：`Single 1s` = `158.6 FA/hr`（EffRec `82.98%`）→ `3-of-5` 降至 **`135.6 FA/hr`** 且 EffRec 升至 **`87.74%` (+4.76 pp)**。

---

## 六、`T4'` 架构简化消融（RF 快速通道 `p_rf ≥ 0.85` + 音频相机头 `p_ac` 复核，无 $\gamma$ 超参）

> 数据：[p1_t4prime_shuffled_validation.csv](file:///home/student/dl_project/cascade-uav/cascade/results/p1_t4prime_shuffled_validation.csv) | [p2_table7_visual_translation_t4prime_3seeds.csv](file:///home/student/dl_project/cascade-uav/cascade/results/p2_table7_visual_translation_t4prime_3seeds.csv)

1. **Default（Spark Ledger）+ Shuffled A/B/C 独立验证（`KD-896D-GBDT`，预算 ≤ 35%，3 Seeds × 5 Folds）**：

| 划分 | Oracle `T4'` vs `T4` (`Δ`) | Strict `T4'` (FPR) vs `T4` (FPR) | `Δ(T4' − T4)` [Strict 95% CI] | `Δ(T4' − T1)` [Strict 95% CI] |
| :--- | :---: | :---: | :---: | :---: |
| **Default (Spark Ledger)** | 94.84% vs 95.05% (`-0.21%`) | 91.28% (3.39%) vs 89.27% (3.11%) | `+2.01% [+1.01, +3.16]` | `+1.13% [-0.97, +4.29]` |
| **Shuffled A (`seed=101`)** | 95.14% vs 94.47% (`+0.67%`) | 93.67% (4.52%) vs 94.59% (2.54%) | `-0.92% [-1.87, +0.05]` | `+4.99% [+1.11, +9.79]` |
| **Shuffled B (`seed=202`)** | 94.26% vs 94.72% (`-0.46%`) | 89.35% (2.26%) vs 91.57% (2.26%) | `-2.22% [-3.73, -0.83]` | `+1.51% [-3.09, +5.85]` |
| **Shuffled C (`seed=303`)** | 91.87% vs 91.53% (`+0.34%`) | 82.98% (3.95%) vs 84.70% (4.52%) | `-1.72% [-3.83, +0.00]` | `+2.47% [-4.37, +10.89]` |

   - *静默召回机制核查*：Default 上统一阈值 `T4'` 静默召回（84.91%）低于 `T1`（90.15%），原因已定位为 5/354 条背景触发 RF 快速通道拉高了统一阈值 `tau_T4'`；若采用分支解耦阈值（`p_rf ≥ 0.85` OR `p_ac ≥ tau_ac`），静默召回立即恢复至 `90.15%`（`EffRec = 93.84%`，FPR `3.95%`）。
   - *$\gamma=0.65/1.35$ 说明*：原 `T3 / T4` 代码中的 $s = p_{\text{full}}^{\gamma}$（`p_rf ≥ 0.5` 时 $\gamma=0.65$，否则 $1.35$）是将早期双阈值规则（`0.35 / 0.65`）映射为单一连续得分的启发式校准因子（非训练参数）；论文保留 `T3/T4` 时须在 Methods 中如实写出该公式，并用 `T4'` 消融证明去掉 $\gamma$ 在 Oracle @ 1% 下零损失。
   - *诚实结论*：去掉 $\gamma=0.65/1.35$ 后，`T4'` 在 Oracle @ 1% 下与 `T4` 完全等价（3 组随机划分平均 `+0.18%`），但在 Strict 标定下未在随机划分上复现 Default 的 `+2.01%` 优势（Shuffled A/B/C 上略低 `−0.92% ~ −2.22%`），因此论文应将其作为诚实的**架构简化消融**呈现，而非宣称严格支配原 `T4`。

2. **`T4'` 视觉离轴平移 3-Seed 鲁棒性（`KD-896D-GBDT`，原 Step 4 协议）**：
   - `Shift 0% → 20% → 40%`：Unimodal Cam `89.6 → 64.2 (−25.4) → 76.6%`；`T1` `94.3 → 83.2 (−11.1) → 83.2% (−11.1)`；`T4` `94.9 → 89.4 (−5.5) → 90.0% (−4.9)`；**`T4'` `94.0 → 89.6 (−4.4) → 89.4% (−4.6)`**（静默路径 20% 平移时 `T4'` `80.7%` 略优于 `T4` `77.3%`，且整体远稳于 `T1`）。
