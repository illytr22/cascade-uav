# Cascade-UAV 硬件验证交付包（STM32 + Raspberry Pi 5）

本目录包含面向硬件验证同事（实验 **E0–E6**）的全部模型、特征规范、测试向量、纯 C99 推理代码与树莓派 5 硬件控制脚本初版，均与主仓库 `spark_master_ledger.csv`（`SHA-256: f3eca4d77ca10116...`）严格一致。

---

## 目录结构

```text
hardware_handoff/
├── README.md                                  # 本交付说明
├── e0_e1_acoustic_gate/                       # 【第1部分】STM32 声学门控 (E0 数值对齐 / E1 延迟功耗)
│   ├── extract_896d_spec.py                   # 896-D 特征提取完整规范与参考实现
│   ├── mel_filterbank_128x513.h / .npy        # 精确 128×513 HTK Mel 滤波矩阵（直接给 CMSIS-DSP 用）
│   ├── kd_gbdt_fold1_seed42.joblib            # 固定模型（seed=42, fold=1）及预算 35% 阈值 θa=0.219239
│   ├── kd_gbdt_model.h / kd_gbdt_model.c      # 零依赖纯 C99 推理代码（100 棵树 / 1,008 节点）
│   ├── verify_c_model.c                       # 独立 C 验证程序（gcc 实测 max_abs_diff = 3.58e-7, 100/100）
│   ├── test_vectors_100.npz                   # 100 段 1s 测试向量（int16 音频 + 896-D 特征 + 分数/判决）
│   ├── test_vectors_100_summary.csv           # 100 段测试向量明细表
│   ├── gate_metadata.json                     # 模型参数、阈值与 C99 校验摘要
│   └── export_gate_and_vectors.py             # 一键重生成脚本
├── e4_host_models/                            # 【第2部分】树莓派 5 后端 RF/相机模型 (E4)
│   ├── rf_fastpath.ts.pt                      # TorchScript：RF 快速通道（50,785 参数，T4/T4'）
│   ├── cam_ac_fusion.ts.pt                    # TorchScript：Audio+Cam 确认头（109,473 参数，T4'/T1）
│   ├── tri_fusion.ts.pt                       # TorchScript：三模态融合头（164,289 参数，T4/AO-Tri）
│   ├── preprocess_host.py                     # 独立预处理（含 Center-ROI 外围 20% 均值填充）
│   ├── sample_io_10.npz / sample_io_10_ref.json # 10 组真实样本输入与参考输出（0.00e+00 误差校验）
│   ├── benchmark_pi5_e4.py                    # 树莓派 5 校验 + 预热 20 次后连续 100 次计时脚本
│   └── train_and_export_fold1.py              # 一键重训 fold=1 并导出脚本
└── e2_e3_e5_e6_hw_control/                    # 【第3部分】树莓派 5 硬件唤醒与供电控制初版 (E2/E3/E5/E6)
    ├── hw_common.py                           # Pi 5 gpiozero/gpiod 封装 + uhubctl 封装 + USB 枚举轮询
    ├── e2_rtlsdr_wakeup.py                    # E2：RTL-SDR 冷/热唤醒 → 首帧 IQ → 拉高 GPIO_DONE
    ├── e3_camera_wakeup.py                    # E3：USB 相机冷/热唤醒 → 首帧与首帧可用画面 → 拉高 GPIO_DONE
    ├── e5_usb_power_control.py                # E5：uhubctl USB 端口探测与通断电控制
    ├── e6_schedule_replay.py                  # E6：按 Schedule CSV 回放级联唤醒并记录精确时间戳
    └── e6_schedule_example.csv                # E6 调度表示例
```

---

## 一、STM32 声学门控（E0、E1）关键对齐要点

1. **896-D 特征参数（必须逐项一致，见 `extract_896d_spec.py`）**：
   - 采样率 `16,000 Hz`，1 秒窗 `16,000` 点（`int16 / 32768.0f`），**先做每样本 Z-score**（总体标准差 `ddof=0`）；
   - STFT：`n_fft=1024`、`hop_length=256`、周期 Hann 窗、**`center=True`（首尾反射填充 512 点，1s 共 63 帧）**、**`power=2.0`（功率谱 `Re²+Im²`）**；
   - Mel 滤波：请直接使用导出的 **`mel_filterbank_128x513.h`**（`torchaudio` 默认 HTK 标度、`norm=None`，非 Slaney 面积归一化）；
   - 对数与平移：`log_mel = 10 * log10(max(mel, 1e-10))`，再减去整张谱图的**全局最大值**；
   - 一阶/二阶差分：`win_length=5`、边缘复制填充、核 `[-2, -1, 0, +1, +2] / 10`；
   - 池化拼接：`[log_mel.mean, log_mel.std, log_mel.max, d1.mean, d1.std, d2.mean, d2.std]`，其中 **`.std()` 使用无偏标准差（分母 `T-1`）**。
2. **二分排错流程（E0）**：
   - 先把 `test_vectors_100.npz` 中的 `feat_896` 直接喂给 `kd_gbdt_model.c`（`kd_gbdt_predict`），确认 C 模型推理误差 `< 1e-5`（本机 gcc 实测 `3.58e-7`，100/100 判决一致）；
   - 再把 `audio_int16` 喂给 STM32 的 CMSIS-DSP 896-D 特征代码，与 `feat_896` 逐维比对。

---

## 二、树莓派 5 后端模型（E4）快速验证

在树莓派 5 上仅需 `torch`、`numpy`、`pandas`（无需安装训练仓库）：

```bash
cd hardware_handoff/e4_host_models
python3 benchmark_pi5_e4.py --threads 1
python3 benchmark_pi5_e4.py --threads 4
```

- 脚本会自动先核对 `sample_io_10.npz` 的 10 组参考输出（断言 `max_abs_diff < 1e-4`），再对 `rf_fastpath`、`cam_ac_fusion`（T4'/T1）、`tri_fusion`（T4/AO-Tri）各预热 20 次并连续计时 100 次，输出 `e4_latency_100runs_t*.csv`。
- **预处理注意**：相机输入使用 `preprocess_host.py` 中的 `preprocess_camera_image(..., apply_center_roi=True)`，外围 20% 边框会被替换为该图通道均值（Center-ROI 净化）；若输入来自 OpenCV，请先 `BGR -> RGB`。

---

## 三、硬件控制脚本（E2、E3、E5、E6）注意事项

1. **RTL-SDR Blog V4 频率上限**：R828D 调谐器最高仅支持约 **1,766 MHz**，无法直接调谐到 `2441.5 MHz`（会报 PLL 失锁）。`e2_rtlsdr_wakeup.py` 默认使用 **`--freq-mhz 1500.0`** 测量 USB 枚举 + PLL 调谐 + 首帧 IQ 唤醒延迟与功耗；如需实采 2.4 GHz 需外接下变频器或改用支持 2.4 GHz 的 SDR。
2. **树莓派 5 GPIO**：Pi 5 换用了 RP1 芯片，旧版 `RPi.GPIO` 不可用。脚本默认使用 `python3-gpiozero` + `python3-lgpio`（备选 `python3-libgpiod` v2）。
3. **首次上板先探测 USB Hub/Port**：
   ```bash
   sudo apt install -y uhubctl python3-gpiozero python3-lgpio
   python3 e5_usb_power_control.py --list
   ```
   确认 RTL-SDR 与摄像头所接的 `--hub` 与 `--port` 后再运行 E2 / E3 / E6。所有脚本均支持 `--dry-run` 离线联调。
