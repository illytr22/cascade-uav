# Cascade-UAV Hardware Validation Handoff Package (STM32 + Raspberry Pi 5)

This directory contains all models, feature specifications, verification test vectors, zero-dependency C99 inference code, and Raspberry Pi 5 hardware control scripts for real-hardware validation (**Experiments E0–E6**). All artifacts are strictly aligned with the canonical ledger `spark_master_ledger.csv` (`SHA-256: f3eca4d77ca10116...`).

---

## Directory Structure

```text
hardware_handoff/
├── README.md                                  # This handoff guide
├── e0_e1_acoustic_gate/                       # [Part 1] STM32 Acoustic Gate (E0 Parity / E1 Latency & Power)
│   ├── extract_896d_spec.py                   # Exact 896-D spec (batch + STM32 streaming reference)
│   ├── mel_filterbank_128x513.h / .npy        # Exact 128x513 HTK Mel filterbank matrix (for CMSIS-DSP)
│   ├── kd_gbdt_fold1_seed42.joblib            # Main paper 10-s model (seed=42, fold=1, theta_a=0.219239)
│   ├── kd_gbdt_model.h / kd_gbdt_model.c      # Zero-dependency C99 for 10-s main model (100 trees, 1,008 nodes)
│   ├── verify_kd_gbdt.c                       # Standalone C99 verifier (max_abs_diff = 3.58e-7, 100/100)
│   ├── test_vectors_100_10s.npz / _summary.csv# 100 x 10-s test vectors (160,000 int16 PCM + 896-D + scores; BG wake 28%)
│   ├── kd_gbdt_1s_fold1_seed42.joblib         # Dedicated 1-s low-latency variant (trained & calibrated on 1-s windows)
│   ├── kd_gbdt_1s_model.h / kd_gbdt_1s_model.c# Zero-dependency C99 for 1-s variant (max_abs_diff = 2.38e-7, 100/100)
│   ├── verify_kd_gbdt_1s.c                    # Standalone C99 verifier for 1-s variant
│   ├── test_vectors_100_1s.npz / _summary.csv # 100 x 1-s test vectors (16,000 int16 PCM + 896-D + scores; BG wake 16%)
│   ├── gate_metadata.json                     # Metadata, thresholds, wake rates, and C99 verification summary
│   └── export_gate_and_vectors.py             # One-click export & verification script
├── e4_host_models/                            # [Part 2] Raspberry Pi 5 Host RF/Camera Models (E4)
│   ├── rf_fastpath.ts.pt                      # TorchScript: RF fast-path (50,785 params; T4 / T4')
│   ├── cam_ac_fusion.ts.pt                    # TorchScript: Audio+Camera confirmation head (109,473 params; T4' / T1)
│   ├── tri_fusion.ts.pt                       # TorchScript: Tri-modal fusion head (164,289 params; T4 / AO-Tri)
│   ├── preprocess_host.py                     # Standalone preprocessing (includes Center-ROI outer-20% mean masking)
│   ├── sample_io_10.npz / sample_io_10_ref.json # 10 real validation samples & reference outputs (0.00e+00 diff)
│   ├── benchmark_pi5_e4.py                    # Pi 5 parity check + 20 warmups + 100 consecutive timed runs
│   └── train_and_export_fold1.py              # One-click fold-1 training & TorchScript export script
└── e2_e3_e5_e6_hw_control/                    # [Part 3] Raspberry Pi 5 Hardware Control Scripts (E2/E3/E5/E6)
    ├── hw_common.py                           # Pi 5 gpiozero/gpiod wrapper + uhubctl wrapper + USB enum polling
    ├── e2_rtlsdr_wakeup.py                    # E2: RTL-SDR cold/warm wake-up -> first IQ buffer -> GPIO_DONE HIGH
    ├── e3_camera_wakeup.py                    # E3: USB camera wake-up -> first & usable frame (NaN on timeout!)
    ├── e5_usb_power_control.py                # E5: uhubctl USB hub/port discovery & power switching
    ├── e6_schedule_replay.py                  # E6: Schedule replay supporting BOTH `--mode cold` and `--mode warm`
    └── e6_schedule_paper_180win.csv           # Paper 180-window schedule (seed=42: 54 RF_THEN_CAM, 8 RF_ONLY, 118 SLEEP, hold=9s)
```

---

## 1. STM32 Acoustic Gate (E0, E1) — Matched 10-s Main & 1-s Variant

Two strictly matched model/vector pairs are provided — **never mix a 10-s model with 1-s vectors**:

- **Main Paper Model (10-s window, Table 1A / 2A: `95.05%` EffRec)**:
  - `kd_gbdt_model.c` + `test_vectors_100_10s.npz` (`160,000` samples/clip, `theta_a = 0.219239`, Drone wake `100.0%`, BG wake `28.0%`).
  - **STM32F4 Streaming Implementation**: Do **not** buffer 320 KB of raw 10-s PCM in RAM. Run frame-by-frame STFT with a 1,024-sample ring buffer; per-window Z-score scaling $\sigma$ adds a constant $-20\log_{10}(\sigma)$ in log-Mel space that cancels identically when subtracting `log_mel.max()` at the end of the 10-s window (`extract_896d_streaming_ref()` achieves **100/100 identical decisions** vs batch Z-score).
- **Low-Latency Variant (1-s window, Table 2B: `90.23%` EffRec)**:
  - `kd_gbdt_1s_model.c` + `test_vectors_100_1s.npz` (`16,000` samples/clip, trained & OOF-calibrated strictly on 1-s windows, Drone wake `98.0%`, BG wake `16.0%`).

**Exact 896-D Parameters (`extract_896d_spec.py`)**:
- `sr=16000`, `n_fft=1024`, `hop_length=256`, periodic Hann window, `center=True` (512-sample reflect padding), **`power=2.0`** (power spectrum, not magnitude).
- Use **`mel_filterbank_128x513.h`** directly (HTK Mel scale, `norm=None`, no Slaney normalization).
- `log_mel = 10 * log10(max(mel, 1e-10)) - max(log_mel)`, deltas `win_length=5` (`mode="replicate"`), pooling `[mean, std, max, d1_mean, d1_std, d2_mean, d2_std]` with **unbiased `std` (`ddof=1`, denominator `T - 1`)**.

---

## 2. Raspberry Pi 5 Host Backend Models (E4)

Only `torch`, `numpy`, and `pandas` are required on the Raspberry Pi 5:

```bash
cd hardware_handoff/e4_host_models
python3 benchmark_pi5_e4.py --threads 1
python3 benchmark_pi5_e4.py --threads 4
```

---

## 3. Hardware Control Scripts (E2, E3, E5, E6)

1. **SDR 2.4 GHz Note**: In the paper's Low-Power Edge datasheet profile (Profile B), we use **Analog Devices ADALM-PLUTO (PlutoSDR, 325 MHz–3.8 GHz, 1.5 W typ. RX)** which natively covers the 2.4415 GHz UAV band (RTL-SDR V4 maxes out at ~1.77 GHz). For E2 USB/PLL wake-up bench tests with an RTL-SDR V4, `e2_rtlsdr_wakeup.py` defaults to `--freq-mhz 1500.0`.
2. **E3 Timeout Handling**: If no usable AE-settled frame arrives within `--max-frames`, `e3_camera_wakeup.py` leaves `GPIO_DONE` LOW, logs `usable_found=False` and `t_usable_frame_total_ms=NaN`, and reports the timeout count separately.
3. **E6 180-Window Schedule (Cold & Warm Modes)**:
   ```bash
   # Cold-boot mode (USB power-cycled via uhubctl between wake-ups, 3 rounds):
   python3 e6_schedule_replay.py --schedule e6_schedule_paper_180win.csv --mode cold --rf-hub 1-1 --rf-port 2 --cam-hub 1-1 --cam-port 3
   # Warm-standby mode (USB stays powered ON between wake-ups, 3 rounds):
   python3 e6_schedule_replay.py --schedule e6_schedule_paper_180win.csv --mode warm --rf-hub 1-1 --rf-port 2 --cam-hub 1-1 --cam-port 3
   ```
4. **Raspberry Pi 5 GPIO & USB Discovery**: Pi 5 requires `python3-gpiozero python3-lgpio` (legacy `RPi.GPIO` is incompatible with RP1). Run `python3 e5_usb_power_control.py --list` first to identify `--hub` and `--port`.
