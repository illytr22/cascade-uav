import os
import sys
import warnings
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import StratifiedGroupKFold, StratifiedShuffleSplit
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix

# 确保项目根目录在 sys.path 中
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

warnings.filterwarnings("ignore", category=UserWarning)

from cascade.cascade_dataset import get_dataloaders, CascadeDroneDataset
from cascade.train import EnhancedLightweightEncoder, ConditionalCascadeWakeUpModel


# ==========================================
# 0. 安全提取完整 Dataset 与 (y, groups)
# ==========================================
def build_full_dataset_from_loaders(base_dir):
    """
    通过调用原有的 get_dataloaders 获取已解析好的样本字典列表，
    避免直接将路径字符串传给 CascadeDroneDataset 导致 TypeError。
    """
    train_loader, val_loader = get_dataloaders(base_dir, batch_size=16)
    
    def unwrap_samples(ds):
        # 如果是被 Subset 包装过的，取底层 dataset 并按 indices 提取
        if isinstance(ds, Subset):
            base_samples = ds.dataset.samples
            return [base_samples[i] for i in ds.indices]
        elif hasattr(ds, 'samples'):
            return list(ds.samples)
        else:
            raise RuntimeError("无法从 dataset 中找到 samples 属性")

    # 如果 train_loader.dataset 和 val_loader.dataset 指向同一个底层全量 dataset (Subset 模式)
    if isinstance(train_loader.dataset, Subset) and isinstance(val_loader.dataset, Subset):
        if train_loader.dataset.dataset is val_loader.dataset.dataset:
            full_dataset = train_loader.dataset.dataset
            all_samples = full_dataset.samples
        else:
            all_samples = unwrap_samples(train_loader.dataset) + unwrap_samples(val_loader.dataset)
            full_dataset = CascadeDroneDataset(all_samples)
    else:
        # 如果是两个分别实例化的 CascadeDroneDataset(train_samples) 和 CascadeDroneDataset(val_samples)
        all_samples = unwrap_samples(train_loader.dataset) + unwrap_samples(val_loader.dataset)
        full_dataset = CascadeDroneDataset(all_samples)

    y = np.array([int(s['label']) for s in all_samples], dtype=int)
    
    # 提取 group 字段（兼容不同的键名，如 'group', 'folder', 或从 audio_path 提取父目录名）
    groups = []
    for s in all_samples:
        if 'group' in s:
            groups.append(str(s['group']))
        elif 'folder' in s:
            groups.append(str(s['folder']))
        elif 'audio_path' in s:
            groups.append(os.path.basename(os.path.dirname(s['audio_path'])))
        else:
            groups.append("unknown_group")
    groups = np.array(groups)

    return full_dataset, y, groups


# ==========================================
# 1. 补充的单模态与公平基线模型定义
# ==========================================
class SingleModalNet(nn.Module):
    """用于单独测试 Audio / RF / Video 的真实区分能力与场景捷径"""
    def __init__(self, modality="audio", feature_dim=64):
        super().__init__()
        self.modality = modality
        in_ch = 1 if modality == "audio" else 3
        self.encoder = EnhancedLightweightEncoder(in_ch, feature_dim)
        self.head = nn.Linear(feature_dim, 1)

    def forward(self, audio, rf, video):
        if self.modality == "audio":
            x = audio
        elif self.modality == "rf":
            x = rf
        else:
            x = video
        return self.head(self.encoder(x)).view(-1)


class FairAlwaysOnAudioRF(nn.Module):
    """真正的两模态常开基线 (Audio + RF)，带单模态辅助监督"""
    def __init__(self, feature_dim=64):
        super().__init__()
        self.audio_encoder = EnhancedLightweightEncoder(1, feature_dim)
        self.rf_encoder = EnhancedLightweightEncoder(3, feature_dim)
        self.head_a = nn.Linear(feature_dim, 1)
        self.head_r = nn.Linear(feature_dim, 1)
        self.head_fusion = nn.Sequential(
            nn.Linear(feature_dim * 2, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, audio, rf, video=None):
        f_a = self.audio_encoder(audio)
        f_r = self.rf_encoder(rf)
        logits_fusion = self.head_fusion(torch.cat([f_a, f_r], dim=1)).view(-1)
        return {
            "fusion": logits_fusion,
            "aux_a": self.head_a(f_a).view(-1),
            "aux_r": self.head_r(f_r).view(-1)
        }


class FairAlwaysOnGMU3Modal(nn.Module):
    """常开三模态 GMU 基线，带同等深度监督"""
    def __init__(self, feature_dim=64):
        super().__init__()
        self.audio_encoder = EnhancedLightweightEncoder(1, feature_dim)
        self.rf_encoder = EnhancedLightweightEncoder(3, feature_dim)
        self.video_encoder = EnhancedLightweightEncoder(3, feature_dim)
        
        self.gate_net = nn.Linear(feature_dim * 3, 3)
        self.head_fusion = nn.Linear(feature_dim, 1)
        
        self.aux_a = nn.Linear(feature_dim, 1)
        self.aux_r = nn.Linear(feature_dim, 1)
        self.aux_v = nn.Linear(feature_dim, 1)

    def forward(self, audio, rf, video):
        f_a = torch.tanh(self.audio_encoder(audio))
        f_r = torch.tanh(self.rf_encoder(rf))
        f_v = torch.tanh(self.video_encoder(video))
        
        concat = torch.cat([f_a, f_r, f_v], dim=1)
        gates = torch.softmax(self.gate_net(concat), dim=1)
        
        f_gmu = (gates[:, 0:1] * f_a) + (gates[:, 1:2] * f_r) + (gates[:, 2:3] * f_v)
        logits_fusion = self.head_fusion(f_gmu).view(-1)
        
        return {
            "fusion": logits_fusion,
            "aux_a": self.aux_a(f_a).view(-1),
            "aux_r": self.aux_r(f_r).view(-1),
            "aux_v": self.aux_v(f_v).view(-1)
        }


# ==========================================
# 2. 通用训练与评估工具函数
# ==========================================
def train_and_eval_single(modality, train_loader, val_loader, device, epochs=25):
    model = SingleModalNet(modality=modality).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.BCEWithLogitsLoss()

    for _ in range(epochs):
        model.train()
        for a, r, v, y, _ in train_loader:
            a, r, v, y = a.to(device), r.to(device), v.to(device), y.to(device, dtype=torch.float32).view(-1)
            loss = crit(model(a, r, v), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()

    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for a, r, v, y, _ in val_loader:
            a, r, v = a.to(device), r.to(device), v.to(device)
            preds.append(model(a, r, v).cpu().numpy())
            labels.append(y.view(-1).numpy())
    return roc_auc_score(np.concatenate(labels), np.concatenate(preds))


def get_fpr_at_tpr(y_true, logits, target_tpr):
    fpr, tpr, thresholds = roc_curve(y_true, logits)
    idx = np.where(tpr >= target_tpr)[0][0]
    return fpr[idx], tpr[idx], thresholds[idx]


def compute_prior_adjusted_metrics(tn, fp, fn, tp, prior=0.05):
    """直接用数学期望计算 5% 先验下的 Precision 和 F1"""
    tpr = tp / max(tp + fn, 1)
    fpr = fp / max(fp + tn, 1)
    
    expected_tp_rate = prior * tpr
    expected_fp_rate = (1.0 - prior) * fpr
    
    precision = expected_tp_rate / max(expected_tp_rate + expected_fp_rate, 1e-8)
    f1 = 2 * (precision * tpr) / max(precision + tpr, 1e-8)
    return tpr, fpr, precision, f1


# ==========================================
# 3. 核心审计主流程
# ==========================================
def run_deep_audit():
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_dir = os.environ.get("TRIDENT_DATASET_DIR", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Dataset"))
    
    full_dataset, y, groups = build_full_dataset_from_loaders(base_dir)
    X = np.arange(len(full_dataset))
    print(f"成功合并全量数据集：共 {len(X)} 个样本 | 无人机={np.sum(y==1)}, 背景={np.sum(y==0)} | 独立录制分组数={len(np.unique(groups))}")

    # 1. 准备两套划分：随机划分 (测试背景泄露) vs StratifiedGroupKFold (严苛泛化)
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    rand_train_idx, rand_val_idx = next(sss.split(X, y))
    
    sgkf = StratifiedGroupKFold(n_splits=5)
    grp_train_idx, grp_val_idx = next(sgkf.split(X, y, groups))

    rand_train_loader = DataLoader(Subset(full_dataset, rand_train_idx), batch_size=16, shuffle=True)
    rand_val_loader = DataLoader(Subset(full_dataset, rand_val_idx), batch_size=16, shuffle=False)
    
    grp_train_loader = DataLoader(Subset(full_dataset, grp_train_idx), batch_size=16, shuffle=True)
    grp_val_loader = DataLoader(Subset(full_dataset, grp_val_idx), batch_size=16, shuffle=False)

    # ---------------------------------------------------------
    # 实验一：检验【问题 2】—— 视频模态是否存在“场景记忆捷径”
    # ---------------------------------------------------------
    print("\n" + "="*70)
    print("🕵️ 实验 1：单模态 AUROC 对比 (随机划分 vs 分组划分 - 检验场景捷径)")
    print("="*70)
    print(f"{'Modality':<12} | {'Random Split AUROC':<20} | {'GroupKFold AUROC':<20} | {'Drop (泄露程度)'}")
    print("-" * 70)
    for mod in ["audio", "rf", "video"]:
        auc_rand = train_and_eval_single(mod, rand_train_loader, rand_val_loader, device)
        auc_grp = train_and_eval_single(mod, grp_train_loader, grp_val_loader, device)
        drop = auc_rand - auc_grp
        print(f"{mod.upper():<12} | {auc_rand:<20.4f} | {auc_grp:<20.4f} | {drop:+.4f}")

    # ---------------------------------------------------------
    # 实验二：检验【问题 1】—— 公平辅助监督下的常开基线 vs 级联模型 (GroupKFold)
    # ---------------------------------------------------------
    print("\n" + "="*70)
    print("⚖️ 实验 2：公平训练预算与深度监督下的基线对比 (GroupKFold Fold 1)")
    print("="*70)
    epochs = 30
    crit = nn.BCEWithLogitsLoss()
    
    cascade_model = ConditionalCascadeWakeUpModel(feature_dim=64).to(device)
    opt_cas = torch.optim.AdamW(cascade_model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched_cas = torch.optim.lr_scheduler.CosineAnnealingLR(opt_cas, T_max=epochs)
    
    ar_baseline = FairAlwaysOnAudioRF(feature_dim=64).to(device)
    opt_ar = torch.optim.AdamW(ar_baseline.parameters(), lr=2e-3, weight_decay=1e-4)
    sched_ar = torch.optim.lr_scheduler.CosineAnnealingLR(opt_ar, T_max=epochs)

    gmu_baseline = FairAlwaysOnGMU3Modal(feature_dim=64).to(device)
    opt_gmu = torch.optim.AdamW(gmu_baseline.parameters(), lr=2e-3, weight_decay=1e-4)
    sched_gmu = torch.optim.lr_scheduler.CosineAnnealingLR(opt_gmu, T_max=epochs)

    for _ in range(epochs):
        cascade_model.train(); ar_baseline.train(); gmu_baseline.train()
        for a, r, v, labels, _ in grp_train_loader:
            a, r, v, labels = a.to(device), r.to(device), v.to(device), labels.to(device, dtype=torch.float32).view(-1)
            
            # 1. Cascade
            out_c = cascade_model.forward_all_stages(a, r, v)
            loss_c = crit(out_c["audio"], labels) + crit(out_c["audio_rf"], labels) + crit(out_c["full"], labels)
            opt_cas.zero_grad(set_to_none=True); loss_c.backward(); opt_cas.step()
            
            # 2. Fair Audio+RF
            out_ar = ar_baseline(a, r)
            loss_ar = crit(out_ar["fusion"], labels) + 0.5 * crit(out_ar["aux_a"], labels) + 0.5 * crit(out_ar["aux_r"], labels)
            opt_ar.zero_grad(set_to_none=True); loss_ar.backward(); opt_ar.step()

            # 3. Fair GMU 3-Modal
            out_gmu = gmu_baseline(a, r, v)
            loss_gmu = crit(out_gmu["fusion"], labels) + 0.3 * (crit(out_gmu["aux_a"], labels) + crit(out_gmu["aux_r"], labels) + crit(out_gmu["aux_v"], labels))
            opt_gmu.zero_grad(set_to_none=True); loss_gmu.backward(); opt_gmu.step()
            
        sched_cas.step(); sched_ar.step(); sched_gmu.step()

    cascade_model.eval(); ar_baseline.eval(); gmu_baseline.eval()
    y_val, c_a, c_ar, c_full, b_ar, b_gmu = [], [], [], [], [], []
    with torch.no_grad():
        for a, r, v, labels, _ in grp_val_loader:
            a, r, v = a.to(device), r.to(device), v.to(device)
            out_c = cascade_model.forward_all_stages(a, r, v)
            c_a.append(out_c["audio"].cpu().numpy())
            c_ar.append(out_c["audio_rf"].cpu().numpy())
            c_full.append(out_c["full"].cpu().numpy())
            b_ar.append(ar_baseline(a, r)["fusion"].cpu().numpy())
            b_gmu.append(gmu_baseline(a, r, v)["fusion"].cpu().numpy())
            y_val.append(labels.view(-1).numpy())

    y_val = np.concatenate(y_val)
    c_a, c_ar, c_full = np.concatenate(c_a), np.concatenate(c_ar), np.concatenate(c_full)
    b_ar, b_gmu = np.concatenate(b_ar), np.concatenate(b_gmu)

    print(f"- Cascade Stage 1 (Audio) AUROC         : {roc_auc_score(y_val, c_a):.4f}")
    print(f"- Cascade Stage 2 (Audio+RF) AUROC      : {roc_auc_score(y_val, c_ar):.4f}")
    print(f"- Cascade Stage 3 (Full 3-Modal) AUROC  : {roc_auc_score(y_val, c_full):.4f}")
    print(f"- [Fair Baseline] Always-On Audio+RF    : {roc_auc_score(y_val, b_ar):.4f}")
    print(f"- [Fair Baseline] Always-On GMU 3-Modal : {roc_auc_score(y_val, b_gmu):.4f}")

    # ---------------------------------------------------------
    # 实验三：检验【问题 3】—— 第一级真实过滤能力与相对 Audio+RF 的省电率
    # ---------------------------------------------------------
    print("\n" + "="*70)
    print("🔋 实验 3：第一级 (Audio) 真实 ROC 工作点与对【常开 Audio+RF】的省电核算")
    print("="*70)
    P_T0, P_T1 = 100.0, 1600.0
    for target_tpr in [0.90, 0.95, 0.99]:
        fpr_1, tpr_1, th_logit = get_fpr_at_tpr(y_val, c_a, target_tpr)
        prob_th = 1 / (1 + np.exp(-th_logit))
        r1 = 0.05 * tpr_1 + 0.95 * fpr_1
        exp_power = P_T0 + r1 * (P_T1 - P_T0)
        saving_vs_ar = 1.0 - (exp_power / P_T1)
        print(f"目标召回 TPR>={target_tpr:.0%} (实际 {tpr_1:.1%}, Safe_Th={prob_th:.3f}):")
        print(f"  └── 背景误放行率 (FPR) = {fpr_1:.1%} | RF 唤醒率 r1 = {r1:.1%} | 期望功耗 = {exp_power:.0f} mW | 相对常开(A+RF)省电 = {saving_vs_ar:.1%}")

    # ---------------------------------------------------------
    # 实验四：检验【问题 4】—— 追查流式 F1=0.5714 低迷的真凶 (同一批预测对比)
    # ---------------------------------------------------------
    print("\n" + "="*70)
    print("🔍 实验 4：追查 F1 低迷真凶 —— 双向退出 vs 仅安全退出 (Audio -> RF 两级级联)")
    print("="*70)
    prob_a = 1 / (1 + np.exp(-c_a))
    prob_ar = 1 / (1 + np.exp(-c_ar))

    # 策略 A：原方案 (Stage 1 双向退出: <0.10 安全退出, >0.90 直接报警退出)
    preds_A = np.zeros_like(y_val)
    s1_alarm_fp = 0
    for i in range(len(y_val)):
        if prob_a[i] < 0.10:
            preds_A[i] = 0
        elif prob_a[i] > 0.90:
            preds_A[i] = 1
            if y_val[i] == 0: s1_alarm_fp += 1
        else:
            preds_A[i] = 1 if prob_ar[i] >= 0.5 else 0

    tn_A, fp_A, fn_A, tp_A = confusion_matrix(y_val, preds_A, labels=[0, 1]).ravel()
    tpr_A, fpr_A, prec_A, f1_A = compute_prior_adjusted_metrics(tn_A, fp_A, fn_A, tp_A, prior=0.05)

    # 策略 B：修正方案 (Stage 1 仅做安全过滤: <Safe_Th 退出，绝不提前拉警报，报警权全交 RF)
    _, _, th_logit_95 = get_fpr_at_tpr(y_val, c_a, 0.95)
    safe_th_95 = 1 / (1 + np.exp(-th_logit_95))
    preds_B = np.zeros_like(y_val)
    for i in range(len(y_val)):
        if prob_a[i] < safe_th_95:
            preds_B[i] = 0
        else:
            preds_B[i] = 1 if prob_ar[i] >= 0.5 else 0

    tn_B, fp_B, fn_B, tp_B = confusion_matrix(y_val, preds_B, labels=[0, 1]).ravel()
    tpr_B, fpr_B, prec_B, f1_B = compute_prior_adjusted_metrics(tn_B, fp_B, fn_B, tp_B, prior=0.05)

    print(f"[策略 A: Stage 1 允许 >0.90 直接报警 (原方案)]")
    print(f"  混淆矩阵 (验证集原分布): TP={tp_A}, FP={fp_A} (其中 Stage1 提前误报占 {s1_alarm_fp} 个!), TN={tn_A}, FN={fn_A}")
    print(f"  5% 先验下理论表现      : Recall={tpr_A:.2%}, FAR={fpr_A:.2%}, Precision={prec_A:.2%}, F1-Score={f1_A:.4f}")
    
    print(f"\n[策略 B: Stage 1 仅允许 <{safe_th_95:.3f} 安全退出，报警权全部交给 Stage 2 (修正方案)]")
    print(f"  混淆矩阵 (验证集原分布): TP={tp_B}, FP={fp_B}, TN={tn_B}, FN={fn_B}")
    print(f"  5% 先验下理论表现      : Recall={tpr_B:.2%}, FAR={fpr_B:.2%}, Precision={prec_B:.2%}, F1-Score={f1_B:.4f}")
    print("="*70)


if __name__ == "__main__":
    run_deep_audit()