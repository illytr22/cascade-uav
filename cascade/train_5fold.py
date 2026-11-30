import os
import sys
import warnings
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score, roc_curve

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

warnings.filterwarnings("ignore", category=UserWarning)

from cascade.cascade_dataset import get_dataloaders, CascadeDroneDataset
from cascade.train import EnhancedLightweightEncoder

class TwoStageCascadeModel(nn.Module):
    """两级能耗感知级联模型 (Audio -> RF)"""
    def __init__(self, feature_dim=64):
        super().__init__()
        self.audio_encoder = EnhancedLightweightEncoder(1, feature_dim)
        self.rf_encoder = EnhancedLightweightEncoder(3, feature_dim)
        
        self.head_audio = nn.Linear(feature_dim, 1)
        self.head_audio_rf = nn.Linear(feature_dim * 2, 1)

    def forward_all_stages(self, audio, rf):
        f_a = self.audio_encoder(audio)
        f_r = self.rf_encoder(rf)
        
        logits_a = self.head_audio(f_a)
        logits_ar = self.head_audio_rf(torch.cat([f_a, f_r], dim=1))
        
        return {
            "audio": logits_a.view(-1),
            "audio_rf": logits_ar.view(-1)
        }

def run_5fold_cross_validation():
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_dir = os.environ.get("TRIDENT_DATASET_DIR", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Dataset"))
    
    print("=" * 75)
    print("🔄 开始 5 折 Stratified Group K-Fold 交叉验证评估 (Audio -> RF 两级架构)")
    print("=" * 75)

    train_loader, val_loader = get_dataloaders(base_dir, batch_size=16, num_workers=0)
    
    def extract_all_samples(loader):
        ds = loader.dataset
        if isinstance(ds, Subset):
            return [ds.dataset.samples[i] for i in ds.indices]
        elif hasattr(ds, 'samples'):
            return list(ds.samples)
        raise RuntimeError("无法提取 samples 属性")

    all_samples = extract_all_samples(train_loader) + extract_all_samples(val_loader)
    y = np.array([int(s['label']) for s in all_samples], dtype=int)
    groups = np.array([
        str(s['group']) if 'group' in s 
        else os.path.basename(os.path.dirname(s['audio_path'])) 
        for s in all_samples
    ])

    sgkf = StratifiedGroupKFold(n_splits=5)
    
    fold_aucs_audio = []
    fold_aucs_ar = []
    fold_powers = []

    P_T0, P_T1 = 50.0, 1600.0  # 音频常开 50 mW，Audio+RF 常开 1600 mW

    for fold, (train_idx, val_idx) in enumerate(sgkf.split(np.arange(len(all_samples)), y, groups)):
        print(f"\n--- 正在执行 Fold {fold + 1} / 5 ---")
        
        train_ds = CascadeDroneDataset([all_samples[i] for i in train_idx], is_train=True, modality_dropout_rate=0.0)
        val_ds = CascadeDroneDataset([all_samples[i] for i in val_idx], is_train=False, modality_dropout_rate=0.0)

        t_loader = DataLoader(train_ds, batch_size=16, shuffle=True, num_workers=0)
        v_loader = DataLoader(val_ds, batch_size=16, shuffle=False, num_workers=0)

        model = TwoStageCascadeModel(feature_dim=64).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=20, eta_min=1e-5)
        criterion = nn.BCEWithLogitsLoss()

        # 训练 20 轮
        for epoch in range(20):
            model.train()
            for audio, rf, _, labels, _ in t_loader:
                audio, rf, labels = audio.to(device), rf.to(device), labels.to(device, dtype=torch.float32).view(-1)
                outputs = model.forward_all_stages(audio, rf)
                loss = criterion(outputs["audio"], labels) + criterion(outputs["audio_rf"], labels)

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            scheduler.step()

        # 验证评估
        model.eval()
        y_val, c_a, c_ar = [], [], []
        with torch.no_grad():
            for audio, rf, _, labels, _ in v_loader:
                audio, rf = audio.to(device), rf.to(device)
                out = model.forward_all_stages(audio, rf)
                c_a.append(out["audio"].cpu().numpy())
                c_ar.append(out["audio_rf"].cpu().numpy())
                y_val.append(labels.view(-1).cpu().numpy())

        y_true = np.concatenate(y_val)
        logits_a = np.concatenate(c_a)
        logits_ar = np.concatenate(c_ar)

        auc_a = roc_auc_score(y_true, logits_a)
        auc_ar = roc_auc_score(y_true, logits_ar)
        
        fold_aucs_audio.append(auc_a)
        fold_aucs_ar.append(auc_ar)

        # 测算在 TPR >= 95% 目标下的真实唤醒率与期望功耗
        probs_a = 1 / (1 + np.exp(-logits_a))
        fpr, tpr, _ = roc_curve(y_true, probs_a)
        valid_idx = np.where(tpr >= 0.95)[0]
        
        if len(valid_idx) > 0:
            best_idx = valid_idx[0]
            actual_tpr = tpr[best_idx]
            actual_fpr = fpr[best_idx]
            
            # 在 5% 无人机先验下的射频唤醒率 r1
            r1 = 0.05 * actual_tpr + 0.95 * actual_fpr
            exp_power = P_T0 + r1 * (P_T1 - P_T0)
            saving = 1.0 - (exp_power / P_T1)
            fold_powers.append(saving)
            print(f"  -> Fold {fold+1} AUROC [Audio]: {auc_a:.4f} | [Audio+RF]: {auc_ar:.4f} | RF唤醒率: {r1:.1%} | 相对省电: {saving:.1%}")
        else:
            print(f"  -> Fold {fold+1} AUROC [Audio]: {auc_a:.4f} | [Audio+RF]: {auc_ar:.4f}")

    print("\n" + "=" * 75)
    print("📊 5 折交叉验证最终汇总报告 (Mean ± Std)")
    print("=" * 75)
    print(f"Stage 1 (Audio Only) AUROC : {np.mean(fold_aucs_audio):.4f} ± {np.std(fold_aucs_audio):.4f}")
    print(f"Stage 2 (Audio+RF) AUROC   : {np.mean(fold_aucs_ar):.4f} ± {np.std(fold_aucs_ar):.4f}")
    if len(fold_powers) > 0:
        print(f"Expected Power Saving (TPR>=95%): {np.mean(fold_powers)*100:.1f}% ± {np.std(fold_powers)*100:.1f}%")
    print("=" * 75)

if __name__ == "__main__":
    run_5fold_cross_validation()