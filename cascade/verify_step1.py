import os
import sys
import warnings
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

warnings.filterwarnings("ignore", category=UserWarning)

from cascade.cascade_dataset import get_dataloaders, CascadeDroneDataset
from cascade.train import EnhancedLightweightEncoder, ConditionalCascadeWakeUpModel

def run_step1_verification():
    seeds = [42, 100, 2026]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_dir = os.environ.get("TRIDENT_DATASET_DIR", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Dataset"))
    
    print("="*70)
    print("🔍 [Step 1 验证] 关闭模态丢弃 (modality_dropout_rate=0.0) 多种子测试")
    print("="*70)

    # 1. 显式加载数据集，确保 dropout=0.0
    # 注意：如果你的 get_dataloaders 内部硬编码了 dropout，请直接在这里实例化 CascadeDroneDataset
    train_loader, val_loader = get_dataloaders(base_dir, batch_size=16)
    
    # 尝试安全提取底层全量样本并重新初始化 Dataset，强制关闭丢弃
    def extract_all_samples(loader):
        ds = loader.dataset
        if isinstance(ds, Subset):
            base_ds = ds.dataset
            indices = ds.indices
            return [base_ds.samples[i] for i in indices]
        elif hasattr(ds, 'samples'):
            return list(ds.samples)
        raise RuntimeError("无法提取 samples")

    train_samples = extract_all_samples(train_loader)
    val_samples = extract_all_samples(val_loader)
    all_samples = train_samples + val_samples
    
    y = np.array([int(s['label']) for s in all_samples], dtype=int)
    groups = np.array([os.path.basename(os.path.dirname(s['audio_path'])) if 'audio_path' in s else "grp" for s in all_samples])

    # 划分固定的一折进行快速消融对比
    sgkf = StratifiedGroupKFold(n_splits=5)
    train_idx, val_idx = next(sgkf.split(np.arange(len(all_samples)), y, groups))

    results_summary = []

    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        # 实例化数据集：显式关闭 modality_dropout_rate
        train_ds = CascadeDroneDataset([all_samples[i] for i in train_idx], is_train=True, modality_dropout_rate=0.0)
        val_ds = CascadeDroneDataset([all_samples[i] for i in val_idx], is_train=False, modality_dropout_rate=0.0)

        t_loader = DataLoader(train_ds, batch_size=16, shuffle=True)
        v_loader = DataLoader(val_ds, batch_size=16, shuffle=False)

        model = ConditionalCascadeWakeUpModel(feature_dim=64).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=25, eta_min=1e-5)
        criterion = nn.BCEWithLogitsLoss()

        # 训练 25 轮
        for epoch in range(25):
            model.train()
            for audio, rf, video, labels, _ in t_loader:
                audio, rf, video = audio.to(device), rf.to(device), video.to(device)
                labels = labels.to(device=device, dtype=torch.float32).view(-1)

                outputs = model.forward_all_stages(audio, rf, video)
                loss = criterion(outputs["audio"], labels) + criterion(outputs["audio_rf"], labels) + criterion(outputs["full"], labels)

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            scheduler.step()

        # 评估验证集
        model.eval()
        y_val, c_a, c_ar, c_full = [], [], [], []
        with torch.no_grad():
            for audio, rf, video, labels, _ in v_loader:
                audio, rf, video = audio.to(device), rf.to(device), video.to(device)
                out = model.forward_all_stages(audio, rf, video)
                c_a.append(out["audio"].cpu().numpy())
                c_ar.append(out["audio_rf"].cpu().numpy())
                c_full.append(out["full"].cpu().numpy())
                y_val.append(labels.view(-1).cpu().numpy())

        y_true = np.concatenate(y_val)
        auc_a = roc_auc_score(y_true, np.concatenate(c_a))
        auc_ar = roc_auc_score(y_true, np.concatenate(c_ar))
        auc_full = roc_auc_score(y_true, np.concatenate(c_full))

        print(f"Seed {seed:<5} | Stage 1 (Audio): {auc_a:.4f} | Stage 2 (Audio+RF): {auc_ar:.4f} | Stage 3 (Full): {auc_full:.4f}")
        results_summary.append((auc_a, auc_ar, auc_full))

    results_summary = np.array(results_summary)
    print("-" * 70)
    print(f"平均表现   | Stage 1: {results_summary[:, 0].mean():.4f} ± {results_summary[:, 0].std():.4f} | "
          f"Stage 2: {results_summary[:, 1].mean():.4f} ± {results_summary[:, 1].std():.4f} | "
          f"Stage 3: {results_summary[:, 2].mean():.4f} ± {results_summary[:, 2].std():.4f}")
    print("="*70)

if __name__ == "__main__":
    run_step1_verification()