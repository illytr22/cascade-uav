import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
import random
import warnings

# 抑制音频转换时的无害警告
warnings.filterwarnings("ignore", category=UserWarning)

# 导入我们之前写好的真实数据加载器
from cascade.cascade_dataset import get_dataloaders, CascadeDroneDataset

# ==========================================
# 1. 支持级联提前退出的网络模型
# ==========================================
class EnhancedLightweightEncoder(nn.Module):
    def __init__(self, in_channels, out_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # 使用自适应池化将特征图统一池化到 7x7，保留高分辨率特征的分布
            nn.AdaptiveAvgPool2d((7, 7)), 
            nn.Flatten(),
            nn.Linear(16 * 7 * 7, out_dim)
        )
    def forward(self, x):
        # 删掉了之前的 x = interpolate(..., size=(64,64))
        return self.net(x)

class ConditionalCascadeWakeUpModel(nn.Module):
    def __init__(self, feature_dim=64):
        super().__init__()
        self.audio_encoder = EnhancedLightweightEncoder(1, feature_dim)
        self.rf_encoder = EnhancedLightweightEncoder(3, feature_dim)
        self.video_encoder = EnhancedLightweightEncoder(3, feature_dim)

        self.head_audio = nn.Linear(feature_dim, 1)
        self.head_audio_rf = nn.Linear(feature_dim * 2, 1)
        self.head_full = nn.Linear(feature_dim * 3, 1)

    def forward_all_stages(self, audio, rf, video):
        f_a = self.audio_encoder(audio)
        f_r = self.rf_encoder(rf)
        f_v = self.video_encoder(video)

        logits_a = self.head_audio(f_a)
        logits_ar = self.head_audio_rf(torch.cat([f_a, f_r], dim=1))
        logits_full = self.head_full(torch.cat([f_a, f_r, f_v], dim=1))

        return {
            "audio": logits_a.view(-1),
            "audio_rf": logits_ar.view(-1),
            "full": logits_full.view(-1)
        }

    @torch.no_grad()
    # 【修改点 1】：引入不对称的 safe_th 和 alarm_th
    def predict_cascade(self, audio, rf, video, safe_th=0.10, alarm_th=0.90):
        batch_size = audio.size(0)
        device = audio.device
        
        final_logits = torch.zeros(batch_size, device=device)
        stage_used = torch.zeros(batch_size, device=device, dtype=torch.long)
        
        for i in range(batch_size):
            # T0: 音频
            f_a = self.audio_encoder(audio[i:i+1])
            logit_a = self.head_audio(f_a).view(-1)
            prob_a = torch.sigmoid(logit_a).item()
            
            # 如果确认极度安全 (<safe_th) 或 确认有无人机 (>alarm_th)，直接退出
            if prob_a < safe_th or prob_a > alarm_th:
                final_logits[i] = logit_a
                stage_used[i] = 1
                continue
                
            # T1: RF
            f_r = self.rf_encoder(rf[i:i+1])
            logit_ar = self.head_audio_rf(torch.cat([f_a, f_r], dim=1)).view(-1)
            prob_ar = torch.sigmoid(logit_ar).item()
            
            if prob_ar < safe_th or prob_ar > alarm_th:
                final_logits[i] = logit_ar
                stage_used[i] = 2
                continue
                
            # T2: Video
            f_v = self.video_encoder(video[i:i+1])
            logit_full = self.head_full(torch.cat([f_a, f_r, f_v], dim=1)).view(-1)
            final_logits[i] = logit_full
            stage_used[i] = 3

        return {
            "logits": final_logits,
            "probabilities": torch.sigmoid(final_logits),
            "stage_used": stage_used
        }

# ==========================================
# 2. 训练函数
# ==========================================
def train_one_epoch(model, loader, optimizer, device, loss_weights=(1.0, 1.0, 1.0)):
    model.train()
    total_loss, total_count = 0.0, 0
    criterion = nn.BCEWithLogitsLoss()

    for audio, rf, video, labels, _ in loader:
        audio, rf, video = audio.to(device), rf.to(device), video.to(device)
        labels = labels.to(device=device, dtype=torch.float32).view(-1)

        outputs = model.forward_all_stages(audio, rf, video)
        loss_a = criterion(outputs["audio"], labels)
        loss_ar = criterion(outputs["audio_rf"], labels)
        loss_full = criterion(outputs["full"], labels)

        loss = loss_weights[0]*loss_a + loss_weights[1]*loss_ar + loss_weights[2]*loss_full

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        batch = labels.size(0)
        total_loss += loss.item() * batch
        total_count += batch

    return total_loss / max(total_count, 1)

# ==========================================
# 3. 论文核心：流式评估与功耗-精度 Pareto 曲线
# ==========================================
@torch.no_grad()
def simulate_streaming_and_pareto(model, val_dataset, device):
    print("\n" + "="*85)
    print("🌍 Initiated Streaming Simulation Testing (Realistic Scenario: Drones account for only 5% of cases)")
    print("="*85)
    model.eval()
    
    bg_indices = [i for i, s in enumerate(val_dataset.samples) if s['label'] == 0]
    drone_indices = [i for i, s in enumerate(val_dataset.samples) if s['label'] == 1]
    
    if not bg_indices or not drone_indices:
        print("Insufficient samples in the validation set, rendering simulation impossible.。")
        return
        
    num_samples = 1000
    drone_ratio = 0.05
    stream_indices = [
        random.choice(drone_indices) if random.random() < drone_ratio else random.choice(bg_indices)
        for _ in range(num_samples)
    ]
            
    P_Stage1 = 100   # 100 mW
    P_Stage2 = 1600  # 1600 mW
    P_Stage3 = 5100  # 5100 mW

    # 【修改点 2】：配置多组不对称阈值对 (安全阈值, 报警阈值)
    # 从“激进省电型”逐渐变化到“保守堆料型”
    threshold_pairs = [
        (0.40, 0.60), # 极度容易退出（极度省电，但误报可能较高）
        (0.30, 0.70),
        (0.20, 0.80),
        (0.10, 0.90), # 推荐的均衡点
        (0.05, 0.95),
        (0.01, 0.99), # 极度谨慎（很难退出，大量启动全开，最费电）
    ]
    
    results_power = []
    results_f1 = []
    
    print(f"{'Safe/Alarm Th':<13} | {'Avg Power(mW)':<13} | {'F1-Score':<8} | {'FAR(误报)':<9} | {'Recall':<8} | {'T0(省电)%':<9} | {'全开%':<5}")
    print("-" * 85)
    
    for safe_th, alarm_th in threshold_pairs:
        all_preds, all_labels, stages_used = [], [], []
        
        for idx in stream_indices:
            audio, rf, video, label, _ = val_dataset[idx]
            
            res = model.predict_cascade(
                audio.unsqueeze(0).to(device), 
                rf.unsqueeze(0).to(device), 
                video.unsqueeze(0).to(device), 
                safe_th=safe_th, 
                alarm_th=alarm_th
            )
            
            all_preds.append(1 if res["probabilities"].item() >= 0.5 else 0)
            all_labels.append(int(label.item()))
            stages_used.append(res["stage_used"].item())
            
        all_preds, all_labels, stages_used = np.array(all_preds), np.array(all_labels), np.array(stages_used)
        
        # 【修改点 3】：计算完整的论文指标
        TP = np.sum((all_preds == 1) & (all_labels == 1))
        FP = np.sum((all_preds == 1) & (all_labels == 0))
        TN = np.sum((all_preds == 0) & (all_labels == 0))
        FN = np.sum((all_preds == 0) & (all_labels == 1))
        
        FAR = FP / max(FP + TN, 1)  # 误报率
        Recall = TP / max(TP + FN, 1) # 召回率
        Precision = TP / max(TP + FP, 1) # 精确率
        F1 = 2 * (Precision * Recall) / max(Precision + Recall, 1e-8) # F1分数
        
        pct_s1 = np.mean(stages_used == 1)
        pct_s2 = np.mean(stages_used == 2)
        pct_s3 = np.mean(stages_used == 3)
        
        avg_power = pct_s1 * P_Stage1 + pct_s2 * P_Stage2 + pct_s3 * P_Stage3
        
        results_power.append(avg_power)
        results_f1.append(F1)
        
        th_str = f"{safe_th:.2f}/{alarm_th:.2f}"
        print(f"{th_str:<13} | {avg_power:<13.1f} | {F1:<8.4f} | {FAR:<9.2%} | {Recall:<8.2%} | {pct_s1:<9.1%} | {pct_s3:<5.1%}")

    # 将 Y 轴替换为更有学术价值的 F1-Score
    plt.figure(figsize=(8, 5))
    plt.plot(results_power, results_f1, marker='o', linestyle='-', color='#2ca02c', linewidth=2.5, markersize=8)
    plt.axvline(x=P_Stage3, color='#d62728', linestyle='--', label=f'Always-on Baseline ({P_Stage3} mW)')
    
    for i, (safe_th, alarm_th) in enumerate(threshold_pairs):
        plt.annotate(f"{safe_th}/{alarm_th}", (results_power[i], results_f1[i]), textcoords="offset points", xytext=(0,10), ha='center')

    plt.title('Power vs F1-Score Pareto Frontier (5% UAV Prior)', fontsize=14)
    plt.xlabel('Average Power Consumption (mW)', fontsize=12)
    plt.ylabel('System F1-Score', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend()
    plt.tight_layout()
    plt.savefig('pareto_f1_curve.png', dpi=300)
    print("\n📊 Evaluation complete! The latest Pareto frontier curve has been saved to: 'pareto_f1_curve.png'。")

# ==========================================
# 4. 主程序入口
# ==========================================
if __name__ == "__main__":
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"current device: {device}")
    
    base_directory = os.environ.get("TRIDENT_DATASET_DIR", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Dataset")) 
    train_loader, val_loader = get_dataloaders(base_directory, batch_size=16) # 加大了 Batch Size
    
    if train_loader is None:
        exit("Data loading failed; please check the dataset path.。")

    model = ConditionalCascadeWakeUpModel(feature_dim=64).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    
    # 【修改点 4】：大幅增加 Epoch，并引入余弦退火学习率
    epochs = 30
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    
    print("\n🚀 Initiating training of the cascaded network. (30 Epochs)...")
    for epoch in range(epochs):
        train_loss = train_one_epoch(model, train_loader, optimizer, device)
        scheduler.step()
        
        # 每 5 个 Epoch 打印一次简报避免刷屏
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"Epoch [{epoch+1:02d}/{epochs}] | Train Loss: {train_loss:.4f} | LR: {scheduler.get_last_lr()[0]:.6f}")
            
    print("\n✅ Model training complete! Ready for hardware energy-efficiency simulation and evaluation...")
    simulate_streaming_and_pareto(model, val_loader.dataset, device)