"""
Standalone Host Preprocessing for Raspberry Pi 5 (Experiment E4)
================================================================
Zero dependency on the training repository. Matches `cascade/cascade_dataset.py`
and `cascade/step0_export_master_ledger.py` identically.

Inputs & Shapes:
  1. RF spectrogram image  -> float32 tensor (1, 3, 224, 224), RGB, [0.0, 1.0]
  2. Camera RGB frame      -> float32 tensor (1, 3, 224, 224), RGB, [0.0, 1.0]
                              + Center-ROI background masking (outer 20% border
                                replaced with per-channel image mean; center
                                [44:179, 44:179] preserved intact)
  3. Audio waveform (16kHz)-> float32 tensor (1, 1, 128, 128):
                              MelSpectrogram(sr=16000, n_mels=128, n_fft=1024, hop=512)
                              -> AmplitudeToDB(stype="power", top_db=80.0)
                              -> per-sample Z-score (x - mean)/(std + 1e-6)
                              -> truncate/zero-pad time axis to 128 frames
"""

import numpy as np
import torch
from PIL import Image


def mask_outer_background(c_tensor: torch.Tensor) -> torch.Tensor:
    """
    Center-ROI purification used in Cascade-UAV:
    Replaces outer 20% border on all four sides with per-channel mean,
    preserving center [int(0.2*H):int(0.8*H), int(0.2*W):int(0.8*W)].
    """
    _, _, H, W = c_tensor.shape
    h1, h2 = int(H * 0.2), int(H * 0.8)
    w1, w2 = int(W * 0.2), int(W * 0.8)
    c_clean = torch.ones_like(c_tensor) * c_tensor.mean(dim=(2, 3), keepdim=True)
    c_clean[:, :, h1:h2, w1:w2] = c_tensor[:, :, h1:h2, w1:w2]
    return c_clean


def preprocess_rf_image(img_or_path) -> torch.Tensor:
    """Load/convert RF spectrogram to (1, 3, 224, 224) float32 tensor in [0, 1]."""
    if isinstance(img_or_path, str):
        img = Image.open(img_or_path).convert("RGB")
    elif isinstance(img_or_path, np.ndarray):
        img = Image.fromarray(img_or_path.astype(np.uint8)).convert("RGB")
    else:
        img = img_or_path.convert("RGB")
    img = img.resize((224, 224), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0  # (224, 224, 3)
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).contiguous()


def preprocess_camera_image(img_or_path, apply_center_roi: bool = True) -> torch.Tensor:
    """
    Load/convert camera frame (RGB PIL/ndarray or file path) to (1, 3, 224, 224)
    float32 tensor in [0, 1], with Center-ROI masking applied by default.
    Note: If passing an OpenCV BGR frame, convert via cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) first!
    """
    t = preprocess_rf_image(img_or_path)
    if apply_center_roi:
        t = mask_outer_background(t)
    return t


def preprocess_audio_for_backend(wave_16k_float32: np.ndarray) -> torch.Tensor:
    """
    Convert mono 16 kHz float32 waveform to backend encoder input (1, 1, 128, 128).
    Requires torchaudio.
    """
    import torchaudio
    mel_tf = torchaudio.transforms.MelSpectrogram(
        sample_rate=16000, n_mels=128, n_fft=1024, hop_length=512
    )
    db_tf = torchaudio.transforms.AmplitudeToDB(stype="power", top_db=80.0)
    w = torch.from_numpy(np.asarray(wave_16k_float32, dtype=np.float32)).unsqueeze(0)  # (1, N)
    with torch.no_grad():
        db_mel = db_tf(mel_tf(w))  # (1, 128, T)
        feat = (db_mel - db_mel.mean()) / (db_mel.std() + 1e-6)
        if feat.shape[2] > 128:
            feat = feat[:, :, :128]
        elif feat.shape[2] < 128:
            feat = torch.nn.functional.pad(feat, (0, 128 - feat.shape[2]))
    return feat.unsqueeze(0).contiguous()  # (1, 1, 128, 128)
