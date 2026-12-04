"""
Exact Reference Specification for Cascade-UAV 896-D Acoustic Gate Features
==========================================================================
Target MCU implementation: STM32 (CMSIS-DSP) for Experiments E0 / E1.

CRITICAL PARAMETERS (must match 100% for numerical parity with Python):
  1. Input waveform:
       - Sample rate      : 16,000 Hz (mono)
       - Window length    : 1.0 s = 16,000 samples (int16 -> float32 / 32768.0)
       - Per-sample norm  : Z-score on the 16,000-sample window:
                            mean = mean(w), std = sqrt(mean((w - mean)^2))  [ddof=0]
                            if std > 1e-6: w = (w - mean) / std
  2. STFT Power Spectrum (matches torchaudio.transforms.MelSpectrogram defaults):
       - n_fft            : 1024  (one-sided bins: 513, indices 0..512)
       - win_length       : 1024
       - hop_length       : 256
       - window           : periodic Hann window (torch.hann_window(1024, periodic=True))
       - center           : True  (reflect-pad 512 samples on both ends -> length 17,024)
                            Number of frames T = 1 + (17024 - 1024) // 256 = 63 frames for 1s
       - power            : 2.0   (magnitude squared: Re^2 + Im^2, NOT magnitude!)
  3. Mel Filterbank (128 x 513):
       - n_mels           : 128
       - f_min / f_max    : 0.0 Hz / 8000.0 Hz
       - mel_scale        : "htk" (torchaudio default)
       - norm             : None  (NO Slaney area normalization!)
       - NOTE: Use the exported `mel_filterbank_128x513.h` / `.npy` directly on STM32!
  4. Log Compression & Per-Sample Peak Shift:
       - log_mel = 10.0 * log10(max(mel, 1e-10))
       - log_mel = log_mel - max_over_all_bins_and_frames(log_mel)
  5. First & Second Order Temporal Deltas (torchaudio.functional.compute_deltas):
       - win_length       : 5 (half-width N = 2)
       - padding mode     : "replicate" (repeat frame 0 twice on left, frame T-1 twice on right)
       - kernel weights   : [-2, -1, 0, +1, +2] / 10.0  (denom = 2 * sum_{n=1..2} n^2 = 10)
       - d1 = compute_deltas(log_mel), d2 = compute_deltas(d1)
  6. Temporal Pooling -> 896-D Vector (7 x 128 = 896):
       - [0..127]   : mean(log_mel, axis=time)
       - [128..255] : std(log_mel,  axis=time, ddof=1)   <-- PyTorch .std() uses unbiased=True (T-1)!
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
    std = float(np.std(w))  # ddof=0, matches np.std in training script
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


def get_mel_filterbank_matrix() -> np.ndarray:
    """Return exact (128, 513) float32 Mel filterbank matrix (rows=mel bins, cols=rfft bins)."""
    # torchaudio MelScale.fb has shape (513, 128); transpose to (128, 513) for C dot-product
    return MEL_SPEC_16K.mel_scale.fb.detach().cpu().numpy().T.astype(np.float32)


if __name__ == "__main__":
    rng = np.random.RandomState(0)
    dummy = rng.randint(-10000, 10000, size=WINDOW_SAMPLES_1S, dtype=np.int16)
    feat = extract_896d_from_int16(dummy)
    fb = get_mel_filterbank_matrix()
    print(f"896-D shape: {feat.shape}, dtype: {feat.dtype}, min={feat.min():.3f}, max={feat.max():.3f}")
    print(f"Mel filterbank shape: {fb.shape}, dtype: {fb.dtype}, nnz={(fb > 0).sum()}")
