import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
import numpy as np
import warnings

warnings.filterwarnings("ignore", category=UserWarning)

# 导入你的数据加载器和我们在 train.py 里定义好的组件
from cascade.cascade_dataset import get_dataloaders
from cascade.train import EnhancedLightweightEncoder, ConditionalCascadeWakeUpModel

# ==========================================
# 1. 真正的常开基线模型
# ==========================================
class LateFusion3Modal(nn.Module):
    def __init__(self, feature_dim=64):
        super().__init__()
        self.audio_encoder = EnhancedLightweightEncoder(1, feature_dim)
        self.rf_encoder = EnhancedLightweightEncoder(3, feature_dim)
        self.video_encoder = EnhancedLightweightEncoder(3, feature_dim)
        
        self.classifier = nn.Sequential(
            nn.Linear(feature_dim * 3, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 1)
        )

    def forward(self, audio, rf, video):
        f_a = self.audio_encoder(audio)
        f_r = self.rf_encoder(rf)
        f_v = self.video_encoder(video)
        features = torch.cat([f_a, f_r, f_v], dim=1)
        logits = self.classifier(features)
        return logits.view(-1)

# ==========================================
# 2. 训练逻辑整合
# ==========================================
def train_both_models(cascade_model, baseline_model, loader, optimizer_c, optimizer_b, device):
    cascade_model.train()
    baseline_model.train()
    criterion = nn.BCEWithLogitsLoss()
    
    total_loss_c, total_loss_b = 0.0, 0.0
    total_count = 0

    for audio, rf, video, labels, _ in loader:
        audio, rf, video = audio.to(device), rf.to(device), video.to(device)
        labels = labels.to(device=device, dtype=torch.float32).view(-1)
        batch_size = labels.size(0)

        # --- 训练 Cascade 模型 ---
        out_c = cascade_model.forward_all_stages(audio, rf, video)
        loss_c = criterion(out_c["audio"], labels) + criterion(out_c["audio_rf"], labels) + criterion(out_c["full"], labels)
        
        optimizer_c.zero_grad(set_to_none=True)
        loss_c.backward()
        optimizer_c.step()
        total_loss_c += loss_c.item() * batch_size

        # --- 训练 Baseline 模型 ---
        out_b = baseline_model(audio, rf, video)
        loss_b = criterion(out_b, labels)
        
        optimizer_b.zero_grad(set_to_none=True)
        loss_b.backward()
        optimizer_b.step()
        total_loss_b += loss_b.item() * batch_size
        
        total_count += batch_size

    return total_loss_c / max(total_count, 1), total_loss_b / max(total_count, 1)

# ==========================================
# 3. 诊断与评估函数
# ==========================================
@torch.no_grad()
def collect_logits_and_diagnose(cascade_model, baseline_model, loader, device):
    cascade_model.eval()
    baseline_model.eval()
    
    all_labels = []
    logits_a_list, logits_ar_list, logits_full_list = [], [], []
    logits_baseline_list = []

    for audio, rf, video, labels, _ in loader:
        audio, rf, video = audio.to(device), rf.to(device), video.to(device)
        labels = labels.to(device=device, dtype=torch.float32).view(-1)
        
        # 级联模型前向传播
        out_cascade = cascade_model.forward_all_stages(audio, rf, video)
        logits_a_list.append(out_cascade["audio"].cpu().numpy())
        logits_ar_list.append(out_cascade["audio_rf"].cpu().numpy())
        logits_full_list.append(out_cascade["full"].cpu().numpy())
        
        # 常开基线前向传播
        out_baseline = baseline_model(audio, rf, video)
        logits_baseline_list.append(out_baseline.cpu().numpy())
        
        all_labels.append(labels.cpu().numpy())

    y_true = np.concatenate(all_labels)
    logits_a = np.concatenate(logits_a_list)
    logits_ar = np.concatenate(logits_ar_list)
    logits_full = np.concatenate(logits_full_list)
    logits_baseline = np.concatenate(logits_baseline_list)

    print("\n" + "="*50)
    print("🔬 独立出口 AUROC 与基线对比诊断 (30 Epochs)")
    print("="*50)
    
    auc_a = roc_auc_score(y_true, logits_a)
    auc_ar = roc_auc_score(y_true, logits_ar)
    auc_full = roc_auc_score(y_true, logits_full)
    auc_baseline = roc_auc_score(y_true, logits_baseline)
    
    print(f"[Stage 1] 仅音频 (Audio Only) AUROC      : {auc_a:.4f}")
    print(f"[Stage 2] 音频+射频 (Audio+RF) AUROC    : {auc_ar:.4f}")
    print(f"[Stage 3] 级联全开 (Cascade Full) AUROC : {auc_full:.4f}")
    print("-" * 50)
    print(f"[Baseline] 纯常开晚期融合 AUROC        : {auc_baseline:.4f}")
    print("="*50)

    if auc_a < 0.75:
        print("⚠️ 诊断 1: 第一级过滤能力弱。目前的音频特征提取器无法有效区分背景噪声。")
    else:
        print("✅ 诊断 1: 第一级 (Audio) 具备了合格的初步过滤能力！")
        
    if auc_full <= auc_ar + 0.02:
        print("⚠️ 诊断 2: 第三级（视觉）增益微弱。RF+Audio 已经包办了大部分判断。")
    else:
        print("✅ 诊断 2: 第三级 (Video) 带来了显著的精度提升，三模态融合合理！")
        
    if auc_baseline > auc_full + 0.03:
        print("⚠️ 诊断 3: 级联结构的门控学习损失了显著的精度，常开依然是准确率天花板。")
    else:
        print("✅ 诊断 3: 级联结构成功逼近甚至超越了常开基线的性能上限，架构被完美证明！")

# ==========================================
# 4. 执行入口
# ==========================================
if __name__ == "__main__":
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_dir = os.environ.get("TRIDENT_DATASET_DIR", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Dataset"))
    
    train_loader, val_loader = get_dataloaders(base_dir, batch_size=16)
    if train_loader is None:
        exit("数据加载失败。")

    cascade_model = ConditionalCascadeWakeUpModel(feature_dim=64).to(device)
    baseline_model = LateFusion3Modal(feature_dim=64).to(device)
    
    opt_c = torch.optim.AdamW(cascade_model.parameters(), lr=1e-3, weight_decay=1e-4)
    opt_b = torch.optim.AdamW(baseline_model.parameters(), lr=1e-3, weight_decay=1e-4)
    
    epochs = 30
    print(f"🚀 开始同时训练 Cascade 模型与 Baseline 模型 (共 {epochs} 轮)...")
    
    for epoch in range(epochs):
        loss_c, loss_b = train_both_models(cascade_model, baseline_model, train_loader, opt_c, opt_b, device)
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"Epoch [{epoch+1:02d}/{epochs}] | Cascade Loss: {loss_c:.4f} | Baseline Loss: {loss_b:.4f}")
            
    print("\n✅ 模型训练完成，开始诊断验证集...")
    collect_logits_and_diagnose(cascade_model, baseline_model, val_loader, device)