# Cascade-UAV Hardware Validation Handoff Package (STM32 + Raspberry Pi 5)

This directory contains all models, feature specifications, verification test vectors, zero-dependency C99 inference code, and Raspberry Pi 5 hardware control scripts for real-hardware validation (**Experiments E0–E6**). All artifacts are strictly aligned with the canonical ledger `spark_master_ledger.csv` (`SHA-256: f3eca4d77ca10116...`).

---

## Directory Structure

```text
hardware_handoff/
├── README.md                                  # This handoff guide
├── e0_e1_acoustic_gate/                       # [Part 1] STM32 Acoustic Gate (E0 Parity / E1 Latency & Power)
│   ├── extract_896d_spec.py                   # Exact 896-D feature extraction spec & Python reference
│   ├── mel_filterbank_128x513.h / .npy        # Exact 128x513 HTK Mel filterbank matrix (for CMSIS-DSP)
│   ├── kd_gbdt_fold1_seed42.joblib            # Fixed model (seed=42, fold=1) + budget-35% threshold theta_a=0.219239
│   ├── kd_gbdt_model.h / kd_gbdt_model.c      # Zero-dependency pure C99 inference (100 trees / 1,008 nodes)
│   ├── verify_c_model.c                       # Standalone C99 verifier (gcc verified: max_abs_diff = 3.58e-7, 100/100)
│   ├── test_vectors_100.npz                   # 100 x 1-s test vectors (int16 PCM + 896-D features + scores/decisions)
│   ├── test_vectors_100_summary.csv           # Summary table for all 100 test vectors
│   ├── gate_metadata.json                     # Model metadata, thresholds, and C99 verification summary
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
    ├── e3_camera_wakeup.py                    # E3: USB camera wake-up -> first frame & first usable frame -> GPIO_DONE
    ├── e5_usb_power_control.py                # E5: uhubctl USB hub/port discovery & power switching
    ├── e6_schedule_replay.py                  # E6: Schedule-driven cascade wake-up replay with exact timestamps
    └── e6_schedule_example.csv                # Example E6 replay schedule
```

---

## 1. STM32 Acoustic Gate (E0, E1) — Numerical Parity Checklist

1. **Exact 896-D Feature Parameters (see `extract_896d_spec.py`)**:
   - Sample rate: `16,000 Hz`, 1-second window = `16,000` samples (`int16 / 32768.0f`), followed by **per-window Z-score normalization** (population std, `ddof=0`).
   - STFT: `n_fft=1024`, `hop_length=256`, periodic Hann window, **`center=True` (512-sample reflect padding on both ends -> 63 frames per 1 s)**, **`power=2.0` (power spectrum `Re^2 + Im^2`, not magnitude)**.
   - Mel filterbank: use the exported **`mel_filterbank_128x513.h`** directly on STM32 (`torchaudio` default HTK Mel scale with `norm=None`, not Slaney area normalization).
   - Log compression & peak shift: `log_mel = 10 * log10(max(mel, 1e-10))`, then subtract the **global maximum** across all bins and frames.
   - 1st & 2nd order deltas: `win_length=5`, replicate edge padding, regression kernel `[-2, -1, 0, +1, +2] / 10`.
   - Temporal pooling: `[log_mel.mean, log_mel.std, log_mel.max, d1.mean, d1.std, d2.mean, d2.std]`, where **`.std()` uses unbiased standard deviation (`ddof=1`, denominator `T - 1`)**.
2. **Two-Stage Debugging Workflow (E0)**:
   - First feed `feat_896` from `test_vectors_100.npz` directly into `kd_gbdt_predict()` in `kd_gbdt_model.c` to verify tree inference parity (`max_abs_diff < 1e-5`; verified with `gcc` at `3.58e-7`, 100/100 identical decisions).
   - Next feed `audio_int16` into the STM32 CMSIS-DSP 896-D extractor and compare element-wise against `feat_896`.

---

## 2. Raspberry Pi 5 Host Backend Models (E4)

Only `torch`, `numpy`, and `pandas` are required on the Raspberry Pi 5 (no training codebase needed):

```bash
cd hardware_handoff/e4_host_models
python3 benchmark_pi5_e4.py --threads 1
python3 benchmark_pi5_e4.py --threads 4
```

- The script first asserts numerical parity against `sample_io_10.npz` (`max_abs_diff < 1e-4`), then executes 20 warmup runs followed by 100 consecutive timed inferences for `rf_fastpath`, `cam_ac_fusion` (`T4'` / `T1`), and `tri_fusion` (`T4` / `AO-Tri`), writing per-run timings to `e4_latency_100runs_t*.csv`.
- **Preprocessing note**: Camera frames use `preprocess_camera_image(..., apply_center_roi=True)` in `preprocess_host.py`, which replaces the outer 20% border with the per-channel image mean (Center-ROI purification). Convert OpenCV BGR frames to RGB before calling.

---

## 3. Hardware Control Scripts (E2, E3, E5, E6) — Important Caveats

1. **RTL-SDR Blog V4 Frequency Ceiling**: The R828D tuner supports up to **~1,766 MHz** and cannot natively tune to `2441.5 MHz` (PLL out-of-range error). `e2_rtlsdr_wakeup.py` defaults to **`--freq-mhz 1500.0`** to measure USB enumeration, PLL lock, first IQ buffer arrival, and power draw. Native 2.4 GHz RF capture requires a downconverter or a 2.4 GHz-capable SDR (e.g., USRP B210, PlutoSDR, HackRF).
2. **Raspberry Pi 5 GPIO**: Pi 5 uses the RP1 I/O controller, so legacy `RPi.GPIO` is incompatible. Scripts use `python3-gpiozero` + `python3-lgpio` (with `python3-libgpiod` v2 fallback).
3. **Discover USB Hub/Port IDs First**:
   ```bash
   sudo apt install -y uhubctl python3-gpiozero python3-lgpio
   python3 e5_usb_power_control.py --list
   ```
   Pass the discovered `--hub` and `--port` values to E2, E3, and E6. All scripts support `--dry-run` for offline testing.
