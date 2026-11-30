import os
import sys
import warnings
import numpy as np
import soundfile as sf
import librosa
import torch
import torch.nn as nn
from torch.utils.data import Subset
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, roc_curve

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

warnings.filterwarnings("ignore")

from cascade.cascade_dataset import get_dataloaders


# ==============================================================================
# 1. 原始音频读取与统一重采样
# ==============================================================================
def load_raw_waveforms(samples, target_sr=16000, max_sec=10.0):
    """直接读取 277 个样本的原始音频文件，转为单声道并重采样至 target_sr"""
    waves = []
    target_len = int(target_sr * max_sec)
    for s in samples:
        # 兼容不同字段命名
        audio_path = s.get("audio_path") or s.get("audio") or s.get("wav_path")
        if audio_path is None:
            raise KeyError(f"无法在样本字典中找到音频路径字段，可用键: {list(s.keys())}")
        y, sr = sf.read(audio_path, dtype="float32")
        if y.ndim > 1:
            y = np.mean(y, axis=1)
        if sr != target_sr:
            y = librosa.resample(y, orig_sr=sr, target_sr=target_sr)
        if len(y) > target_len:
            y = y[:target_len]
        elif len(y) < target_len:
            y = np.pad(y, (0, target_len - len(y)))
        # 逐样本峰值/RMS归一化，消除录音声压级捷径
        std = np.std(y)
        if std > 1e-6:
            y = (y - np.mean(y)) / std
        waves.append(y)
    return waves


# ==============================================================================
# 2. 冻结预训练音频模型特征提取器 (支持 AST / WavLM / Wav2Vec2 / PANNs)
# ==============================================================================
def extract_frozen_embeddings(waves, device):
    """
    自动探测可用的预训练音频基础模型并提取冻结嵌入 (Mean + Max Pooling)。
    返回 dict: {model_name: np.ndarray of shape (N, D)}
    """
    embeddings_dict = {}

    # 候选 1：AudioSet 预训练 Audio Spectrogram Transformer (AST) - 环境声与无人机旋翼最强基线
    # 候选 2 & 3：微软 WavLM-Base+ 与 Wav2Vec2-Base (通用声学表征)
    hf_candidates = [
        ("AST-AudioSet (MIT)", "MIT/ast-finetuned-audioset-10-10-0.4593"),
        ("WavLM-Base+", "microsoft/wavlm-base-plus"),
        ("Wav2Vec2-Base", "facebook/wav2vec2-base"),
    ]

    try:
        from transformers import AutoFeatureExtractor, AutoModel
        for display_name, repo_id in hf_candidates:
            try:
                print(f"  [探测模型] 正在加载冻结模型: {display_name} ({repo_id}) ...", end="", flush=True)
                fe = AutoFeatureExtractor.from_pretrained(repo_id)
                model = AutoModel.from_pretrained(repo_id).to(device)
                model.eval()
                for p in model.parameters():
                    p.requires_grad = False

                feats = []
                with torch.no_grad():
                    for w in waves:
                        inputs = fe(w, sampling_rate=16000, return_tensors="pt")
                        inputs = {k: v.to(device) for k, v in inputs.items()}
                        out = model(**inputs)
                        # last_hidden_state: (1, T, D) -> 拼接时间维度的均值与最大值池化
                        hs = out.last_hidden_state.squeeze(0)
                        emb = torch.cat([hs.mean(dim=0), hs.amax(dim=0)], dim=0).cpu().numpy()
                        feats.append(emb)

                embeddings_dict[display_name] = np.vstack(feats)
                print(f" 成功! 特征维度 = {embeddings_dict[display_name].shape}")
            except Exception as e:
                print(f" 跳过 ({type(e).__name__}: {str(e)[:60]}...)")
    except ImportError:
        print("  [提示] 未检测到 transformers 库，跳过 HuggingFace 模型。")

    # 候选 4：若安装有 panns_inference，同步提取 PANNs Cnn14 AudioSet 嵌入
    try:
        from panns_inference import AudioTagging
        print("  [探测模型] 正在加载冻结模型: PANNs-Cnn14 (AudioSet) ...", end="", flush=True)
        at = AudioTagging(checkpoint_path=None, device=str(device))
        # PANNs 采样率为 32kHz
        waves_32k = np.vstack([librosa.resample(w, orig_sr=16000, target_sr=32000) for w in waves])
        _, emb_panns = at.inference(waves_32k)
        embeddings_dict["PANNs-Cnn14 (AudioSet)"] = emb_panns
        print(f" 成功! 特征维度 = {emb_panns.shape}")
    except Exception:
        pass

    # 若以上外部预训练权重均因断网无法加载，提供高频谱分辨率 Log-Mel + Delta 物理声学基线兜底
    if len(embeddings_dict) == 0:
        print("  [兜底基线] 提取高维物理声学特征 (Log-Mel 128 + Delta + Delta2 统计池化)...")
        feats = []
        for w in waves:
            mel = librosa.feature.melspectrogram(y=w, sr=16000, n_fft=1024, hop_length=256, n_mels=128)
            log_mel = librosa.power_to_db(mel, ref=np.max)
            d1 = librosa.feature.delta(log_mel)
            d2 = librosa.feature.delta(log_mel, order=2)
            stat = np.concatenate([
                log_mel.mean(axis=1), log_mel.std(axis=1), log_mel.max(axis=1),
                d1.mean(axis=1), d1.std(axis=1),
                d2.mean(axis=1), d2.std(axis=1)
            ])
            feats.append(stat)
        embeddings_dict["Acoustic-Handcrafted-Stats"] = np.vstack(feats)

    return embeddings_dict


# ==============================================================================
# 3. 31-Session 级 Bootstrap 95% 置信区间计算器
# ==============================================================================
def session_bootstrap_ci(y, score, groups, metric_fn, n_boot=2000, seed=42):
    rng = np.random.RandomState(seed)
    unique_sessions = sorted(list(set(groups)))
    n_s = len(unique_sessions)
    sess_indices = {g: np.where(groups == g)[0] for g in unique_sessions}

    vals = []
    for _ in range(n_boot):
        sampled_g = rng.choice(unique_sessions, size=n_s, replace=True)
        idx = np.concatenate([sess_indices[g] for g in sampled_g])
        y_b, s_b = y[idx], score[idx]
        if len(np.unique(y_b)) < 2:
            continue
        v = metric_fn(y_b, s_b)
        if not np.isnan(v):
            vals.append(v)
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


# ==============================================================================
# 4. 5 折组隔离线性探针 + 收益/召回代价双向审计
# ==============================================================================
def run_linear_probe_audit():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_dir = os.environ.get("TRIDENT_DATASET_DIR", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Dataset"))

    train_loader, val_loader = get_dataloaders(base_dir, batch_size=16, num_workers=0)
    def extract_samples(loader):
        ds = loader.dataset
        return [ds.dataset.samples[i] for i in ds.indices] if isinstance(ds, Subset) else list(ds.samples)

    all_samples = extract_samples(train_loader) + extract_samples(val_loader)
    y = np.array([int(s['label']) for s in all_samples], dtype=int)
    groups = np.array([str(s['group']) for s in all_samples])

    print("=" * 115)
    print(f"🔬 启动冻结预训练音频模型线性探测 (Linear Probe) | 样本数: {len(all_samples)}, 独立 Session: {len(set(groups))}")
    print("=" * 115)

    waves = load_raw_waveforms(all_samples, target_sr=16000)
    emb_dict = extract_frozen_embeddings(waves, device)

    sgkf = StratifiedGroupKFold(n_splits=5)

    for model_name, X in emb_dict.items():
        print("\n" + "=" * 115)
        print(f"📌 模型结果: {model_name} (冻结骨干 + 仅训练 L2 线性分类器)")
        print("=" * 115)

        oof_probs = np.zeros(len(y))
        fold_aucs = []

        for fold, (tr_idx, va_idx) in enumerate(sgkf.split(X, y, groups)):
            # 仅在训练折内拟合标准化器与 L2 线性分类器 (C=0.1 防止高维小样本过拟合)
            clf = make_pipeline(
                StandardScaler(),
                LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=42)
            )
            clf.fit(X[tr_idx], y[tr_idx])
            probs_va = clf.predict_proba(X[va_idx])[:, 1]
            oof_probs[va_idx] = probs_va
            f_auc = roc_auc_score(y[va_idx], probs_va)
            fold_aucs.append(f_auc)

        oof_auc = roc_auc_score(y, oof_probs)
        auc_lo, auc_hi = session_bootstrap_ci(y, oof_probs, groups, roc_auc_score)

        print(f"  ▶ 全局 OOF AUROC : {oof_auc:.4f} (31-Session 95% CI: [{auc_lo:.4f}, {auc_hi:.4f}])")
        print(f"  ▶ 5 折独立 AUROC : {[round(x, 4) for x in fold_aucs]} (Mean ± Std: {np.mean(fold_aucs):.4f} ± {np.std(fold_aucs, ddof=1):.4f})")
        print("-" * 115)
        print(f"  {'工作点设定 (Operating Point)':<30} | {'音频门召回 TPR [95% CI]':<26} | {'召回代价 (首级漏检率 FNR)':<26} | {'背景放行 FPR [95% CI]'}")
        print("-" * 115)

        # 四个核心权衡工作点：双向报告收益与代价（绝不单报有利指标）
        operating_points = [
            ("省电预算约束: FPR <= 35%", "fpr", 0.35),
            ("适度省电预算: FPR <= 50%", "fpr", 0.50),
            ("高安全召回目标: TPR >= 90%", "tpr", 0.90),
            ("极高安全召回目标: TPR >= 95%", "tpr", 0.95),
        ]

        fpr_curve, tpr_curve, ths_curve = roc_curve(y, oof_probs)

        for label_str, mode, target_val in operating_points:
            if mode == "fpr":
                valid = np.where(fpr_curve <= target_val)[0]
                idx = valid[-1] if len(valid) > 0 else 0
            else:
                valid = np.where(tpr_curve >= target_val)[0]
                idx = valid[0] if len(valid) > 0 else len(ths_curve) - 1

            th = ths_curve[idx]
            pred = (oof_probs >= th).astype(int)
            tpr_val = pred[y == 1].mean() * 100
            fnr_val = (1.0 - pred[y == 1].mean()) * 100
            fpr_val = pred[y == 0].mean() * 100

            tpr_lo, tpr_hi = session_bootstrap_ci(y, pred, groups, lambda yb, pb: pb[yb == 1].mean() * 100)
            fnr_lo, fnr_hi = session_bootstrap_ci(y, pred, groups, lambda yb, pb: (1.0 - pb[yb == 1].mean()) * 100)
            fpr_lo, fpr_hi = session_bootstrap_ci(y, pred, groups, lambda yb, pb: pb[yb == 0].mean() * 100)

            print(f"  {label_str:<30} | {tpr_val:5.1f}% [{tpr_lo:5.1f}, {tpr_hi:5.1f}]   | "
                  f"{fnr_val:5.1f}% [{fnr_lo:5.1f}, {fnr_hi:5.1f}]   | "
                  f"{fpr_val:5.1f}% [{fpr_lo:5.1f}, {fpr_hi:5.1f}]")
        print("=" * 115)


if __name__ == "__main__":
    run_linear_probe_audit()