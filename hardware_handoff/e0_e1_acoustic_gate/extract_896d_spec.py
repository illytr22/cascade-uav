"""
Exact Reference Specification for Cascade-UAV 896-D Acoustic Gate Features
==========================================================================
Target MCU implementation: STM32 (CMSIS-DSP) for Experiments E0 / E1.

TWO MATCHED WINDOW CONFIGURATIONS:
  - Main Paper Model (10-s window): WINDOW_SAMPLES_10S = 160,000 (626 STFT frames)
      -> Matches paper Table 1A / Table 2A (95.05% EffRec, 65.8% TRIDENT sensor saving).
      -> On STM32F4 (limited RAM), compute via streaming STFT (1,024-sample ring buffer)
         instead of buffering 320 KB raw PCM: per-window scale `sigma` adds a constant
         `-20*log10(sigma)` to all log-Mel bins and cancels out identically when
         subtracting `log_mel.max()`! Only DC offset (mean) affects bin 0 (negligible if
         high-pass / DC-blocked mic input is used).
  - Low-Latency Variant (1-s window): WINDOW_SAMPLES_1S = 16,000 (63 STFT frames)
      -> Matches paper Table 2B 1-s variant (90.23% EffRec, 0.99 ms ARM64 latency).
      -> Uses its OWN dedicated 1-s trained model (`kd_gbdt_1s_model.c`) and 1-s threshold!

CRITICAL PARAMETERS (must match 100% for numerical parity with Python):
  1. Input waveform:
       - Sample rate      : 16,000 Hz (mono)
       - Per-sample norm  : Z-score on the window (int16 -> float32 / 32768.0):
                            mean = mean(w), std = sqrt(mean((w - mean)^2))  [ddof=0]
                            if std > 1e-6: w = (w - mean) / std
  2. STFT Power Spectrum (matches torchaudio.transforms.MelSpectrogram defaults):
       - n_fft            : 1024  (one-sided bins: 513, indices 0..512)
       - win_length       : 1024
       - hop_length       : 256
       - window           : periodic Hann window (torch.hann_window(1024, periodic=True))
       - center           : True  (reflect-pad 512 samples on both ends)
       - power            : 2.0   (magnitude squared: Re^2 + Im^2, NOT magnitude!)
  3. Mel Filterbank (128 x 513):
       - n_mels           : 128, f_min=0.0 Hz, f_max=8000.0 Hz
       - mel_scale        : "htk" (torchaudio default), norm=None (NO Slaney norm!)
       - Use exported `mel_filterbank_128x513.h` / `.npy` directly on STM32.
  4. Log Compression & Per-Sample Peak Shift:
       - log_mel = 10.0 * log10(max(mel, 1e-10))
       - log_mel = log_mel - max_over_all_bins_and_frames(log_mel)
  5. First & Second Order Temporal Deltas (torchaudio.functional.compute_deltas):
       - win_length=5, padding="replicate", kernel=[-2, -1, 0, +1, +2] / 10.0
  6. Temporal Pooling -> 896-D Vector (7 x 128 = 896):
       - [0..127]   : mean(log_mel, axis=time)
       - [128..255] : std(log_mel,  axis=time, ddof=1)   <-- unbiased (T-1)!
       - [256..383] : max(log_mel,  axis=time)
       - [384..511] : mean(d1,      axis=time)
       - [512..639] : std(d1,       axis=time, ddof=1)
       - [640..767] : mean(d2,      axis=time)
       - [768..895] : std(d2,       axis=time, ddof=1)
"""

import numpy as np
import torch
import torchaudio

SAMPLE_RATE = 16000
N_FFT = 1024
HOP_LENGTH = 256
N_MELS = 128
WINDOW_SAMPLES_10S = 160000
WINDOW_SAMPLES_1S = 16000

MEL_SPEC_16K = torchaudio.transforms.MelSpectrogram(
    sample_rate=SAMPLE_RATE,
    n_fft=N_FFT,
    win_length=N_FFT,
    hop_length=HOP_LENGTH,
    f_min=0.0,
    f_max=SAMPLE_RATE / 2.0,
    n_mels=N_MELS,
    power=2.0,
    center=True,
    pad_mode="reflect",
    norm=None,
    mel_scale="htk",
)


def normalize_waveform_int16(audio_int16: np.ndarray) -> np.ndarray:
    """Convert 1-D int16 PCM array to Z-score normalized float32 waveform."""
    w = audio_int16.astype(np.float32) / 32768.0
    std = float(np.std(w))  # ddof=0
    if std > 1e-6:
        w = (w - float(np.mean(w))) / std
    return w.astype(np.float32)


def extract_896d_from_float_wave(w_norm_float32: np.ndarray) -> np.ndarray:
    """Exact torchaudio 896-D feature extractor used during KD-896D-GBDT training."""
    w_t = torch.from_numpy(np.asarray(w_norm_float32, dtype=np.float32))
    with torch.no_grad():
        mel = MEL_SPEC_16K(w_t)  # (128, T)
        log_mel = 10.0 * torch.log10(torch.clamp(mel, min=1e-10))
        log_mel = log_mel - log_mel.max()
        d1 = torchaudio.functional.compute_deltas(log_mel, win_length=5, mode="replicate")
        d2 = torchaudio.functional.compute_deltas(d1, win_length=5, mode="replicate")
        stat = torch.cat([
            log_mel.mean(dim=-1),
            log_mel.std(dim=-1, unbiased=True),
            log_mel.amax(dim=-1),
            d1.mean(dim=-1),
            d1.std(dim=-1, unbiased=True),
            d2.mean(dim=-1),
            d2.std(dim=-1, unbiased=True),
        ], dim=0)
        return stat.numpy().astype(np.float32)


def extract_896d_from_int16(audio_int16: np.ndarray) -> np.ndarray:
    """End-to-end helper: int16 PCM -> Z-score float32 -> 896-D float32 feature vector."""
    w_norm = normalize_waveform_int16(audio_int16)
    return extract_896d_from_float_wave(w_norm)


def extract_896d_streaming_ref(audio_int16: np.ndarray) -> np.ndarray:
    """
    STM32-friendly streaming reference (no 320 KB raw PCM buffer required!):
      - Feeds raw scaled float32 audio (without global Z-score!) into STFT frame-by-frame.
      - Because global variance `sigma` only shifts `10*log10(mel)` by `-20*log10(sigma)`,
        subtracting `global_max` at the end of the 10-s window cancels `sigma` identically
        (except for very quiet bins clipped at 1e-10 floor).
      - Uses Welford/running sums + 5-frame ring buffer for d1/d2 in C on STM32.
    """
    w_raw = audio_int16.astype(np.float32) / 32768.0
    # Note: on STM32, a simple 1st-order DC-blocker removes mean in streaming mode.
    w_t = torch.from_numpy(w_raw - float(np.mean(w_raw)))
    with torch.no_grad():
        mel = MEL_SPEC_16K(w_t)
        log_mel = 10.0 * torch.log10(torch.clamp(mel, min=1e-10))
        log_mel = log_mel - log_mel.max()
        d1 = torchaudio.functional.compute_deltas(log_mel, win_length=5, mode="replicate")
        d2 = torchaudio.functional.compute_deltas(d1, win_length=5, mode="replicate")
        stat = torch.cat([
            log_mel.mean(dim=-1),
            log_mel.std(dim=-1, unbiased=True),
            log_mel.amax(dim=-1),
            d1.mean(dim=-1),
            d1.std(dim=-1, unbiased=True),
            d2.mean(dim=-1),
            d2.std(dim=-1, unbiased=True),
        ], dim=0)
        return stat.numpy().astype(np.float32)


def get_mel_filterbank_matrix() -> np.ndarray:
    """Return exact (128, 513) float32 Mel filterbank matrix (rows=mel bins, cols=rfft bins)."""
    return MEL_SPEC_16K.mel_scale.fb.detach().cpu().numpy().T.astype(np.float32)
