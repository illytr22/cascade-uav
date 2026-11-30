# Cascade Experiments — NVIDIA Spark (Linux) Quickstart Guide

本目录包含 `cascade` 分支的全部多模态级联架构代码、第 0~5 步定稿实验脚本与预测账本数据（`cascade/results/`），不依赖也不修改外层 TRIDENT 原始代码。

---

## 1. 在办公室 PC 推送分支到 GitHub

```bash
git checkout cascade
git push -u origin cascade
```

---

## 2. 在 NVIDIA Spark 服务器上拉取代码与配置环境

通过 SSH 登录 NVIDIA Spark 后：

```bash
# 1) 克隆仓库并切换到 cascade 分支
git clone -b cascade <你的GitHub仓库地址> Rigid_Fusion_Sensor_Jitter
cd Rigid_Fusion_Sensor_Jitter

# 2) 安装 Python 依赖 (建议使用现有的 PyTorch/CUDA Conda 环境)
pip install -r cascade/requirements.txt
```

---

## 3. 关联 NVIDIA Spark 上已下载的 TRIDENT 数据集（二选一，无需改代码）

所有 `cascade/*.py` 脚本已配置为自动优先读取环境变量 `TRIDENT_DATASET_DIR`，若未设置则默认读取项目根目录下的 `./Dataset`。

- **方式 A（推荐，软链接到项目根目录）**：
  ```bash
  ln -s /你在NVIDIA上下载的TRIDENT数据集绝对路径/Dataset ./Dataset
  ```
- **方式 B（设置环境变量）**：
  ```bash
  export TRIDENT_DATASET_DIR="/你在NVIDIA上下载的TRIDENT数据集绝对路径/Dataset"
  ```

> **目录结构校验**：请确保 `Dataset/` 下包含 `Audio/`、`RF_Spectrograms/`、`Video/` 三个子目录（每个子目录下有 `Train/`、`Validation/`、`Test/`）。可运行以下命令一键验证 277 个对齐样本是否正常读取：
> ```bash
> python cascade/cascade_dataset.py
> ```

---

## 4. 按步运行实验与复现实验图表

在项目根目录 `Rigid_Fusion_Sensor_Jitter/` 下执行：

```bash
# 第 0 步：生成全量 3 Seeds × 5 Folds × 8 Methods 逐样本预测账本 CSV
# (注：cascade/results/master_predictions_ledger.csv 已随 Git 附上，如需重新训练生成可运行)
python cascade/step0_export_master_ledger.py

# 第 0 步核查 & 第 1 步 C3 主表生成（直接从账本生成表 A、表 B、逐折对比与误报溯源）
python cascade/verify_step0_and_step1.py
python cascade/generate_tables_from_ledger.py

# 第 2 步：单线程 CPU 测量 AST 与 896-D 音频门计算开销 + 运行 C3 下 896-D 可部署版
python cascade/step2_audio_gate_benchmark_and_c3_896d.py

# 第 3 步：纳入处理器空闲/激活功耗与音频门算力功耗的新功耗模型 + 生成敏感性双面板热力图
python cascade/step3_new_power_model_and_heatmap.py

# 第 4 步：45 帧无人机真实位置分布标注核验 + 0%~40% 偏离中心平移测试
python cascade/step4_visual_robustness_and_translation.py

# 第 5 步：RF 同频干扰测试与基于环境能量底噪/峰均比的自适应快速通道阈值实验
python cascade/step5_rf_interference_adaptive_fastpath.py
```
