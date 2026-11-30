import os
import sys
import warnings
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_curve

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

warnings.filterwarnings("ignore", category=UserWarning)

from cascade.cascade_dataset import get_dataloaders, CascadeDroneDataset
from cascade.train import EnhancedLightweightEncoder

# ==========================================
# 1. 硬件时延与功耗参数配置
# ==========================================
PARAMS = {
    "P_audio": 50.0,        # mW (常开)
    "P_rf": 1500.0,         # mW
    "P_camera": 3500.0,     # mW
    "T_wake_rf": 50.0,      # ms
    "T_wake_cam": 300.0,    # ms
    "T_inf_a": 10.0,        # ms
    "T_inf_r": 20.0,        # ms
    "T_inf_c": 40.0,        # ms
    "PRIOR_DRONE": 0.05,    # 5% 先验
    "WINDOW_SEC": 1.0       # 采样窗口
}

# ==========================================
# 2. 统一多模态证据融合模型
# ==========================================
class TacticalEvidenceModel(nn.Module):
    def __init__(self, feature_dim=64):
        super().__init__()
        self.enc_a = EnhancedLightweightEncoder(1, feature_dim)
        self.enc_r = EnhancedLightweightEncoder(3, feature_dim)
        self.enc_c = EnhancedLightweightEncoder(3, feature_dim)
        
        self.head_a = nn.Linear(feature_dim, 1)
        self.head_r = nn.Linear(feature_dim, 1)
        self.head_c = nn.Linear(feature_dim, 1)
        
        self.head_ac = nn.Sequential(
            nn.Linear(feature_dim * 2, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )
        
        self.head_full = nn.Sequential(
            nn.Linear(feature_dim * 3 + 1, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, audio, rf, camera, rf_energy_mask=None):
        fa = self.enc_a(audio)
        fr = self.enc_r(rf)
        fc = self.enc_c(camera)
        
        la = self.head_a(fa).view(-1)
        lr = self.head_r(fr).view(-1)
        lc = self.head_c(fc).view(-1)
        lac = self.head_ac(torch.cat([fa, fc], dim=1)).view(-1)
        
        prob_r = torch.sigmoid(lr)
        # 物理硬约束：如果处于物理静默状态 (mask == 0)，置信度强制为 0
        if rf_energy_mask is not None:
            prob_r = prob_r * rf_energy_mask
            
        prob_r_in = prob_r.unsqueeze(1)
        l_full = self.head_full(torch.cat([fa, fr, fc, prob_r_in], dim=1)).view(-1)
        
        return {
            "logit_a": la,
            "logit_r": lr,
            "logit_c": lc,
            "logit_ac": lac,
            "logit_full": l_full,
            "prob_r_effective": prob_r
        }

# ==========================================
# 3. 战术评估与仿真引擎
# ==========================================
def evaluate_tactical_topologies():
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_dir = os.environ.get("TRIDENT_DATASET_DIR", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Dataset"))
    
    print("=" * 85)
    print("⚔️ 战术拓扑对抗评估 (已注入物理电磁能量硬截断)")
    print("=" * 85)

    train_loader, val_loader = get_dataloaders(base_dir, batch_size=16, num_workers=0)
    
    def extract_samples(loader):
        ds = loader.dataset
        if isinstance(ds, Subset):
            return [ds.dataset.samples[i] for i in ds.indices]
        return list(ds.samples)

    all_samples = extract_samples(train_loader) + extract_samples(val_loader)
    y = np.array([int(s['label']) for s in all_samples], dtype=int)
    groups = np.array([str(s['group']) if 'group' in s else os.path.basename(os.path.dirname(s['audio_path'])) for s in all_samples])

    sgkf = StratifiedGroupKFold(n_splits=5)
    metrics_recorder = {f"T{i}": {"rec_norm": [], "rec_silent": [], "fa_per_hour": [], "power": [], "latency": []} for i in range(1, 5)}

    for fold, (train_idx, val_idx) in enumerate(sgkf.split(np.arange(len(all_samples)), y, groups)):
        print(f"\n--- 正在评估 Fold {fold + 1} / 5 ---")
        
        train_ds = CascadeDroneDataset([all_samples[i] for i in train_idx], is_train=True, modality_dropout_rate=0.0)
        val_ds = CascadeDroneDataset([all_samples[i] for i in val_idx], is_train=False, modality_dropout_rate=0.0)

        t_loader = DataLoader(train_ds, batch_size=16, shuffle=True, num_workers=0)
        v_loader = DataLoader(val_ds, batch_size=16, shuffle=False, num_workers=0)

        model = TacticalEvidenceModel(feature_dim=64).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
        criterion = nn.BCEWithLogitsLoss()

        for epoch in range(25):
            model.train()
            for audio, rf, camera, labels, _ in t_loader:
                audio, rf, camera = audio.to(device), rf.to(device), camera.to(device)
                labels = labels.to(device=device, dtype=torch.float32).view(-1)
                
                out = model(audio, rf, camera)
                loss = (criterion(out["logit_a"], labels) + 
                        criterion(out["logit_r"], labels) + 
                        criterion(out["logit_c"], labels) + 
                        criterion(out["logit_ac"], labels) + 
                        criterion(out["logit_full"], labels))
                
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

        model.eval()
        preds_normal, preds_silent, labels_list = [], [], []

        with torch.no_grad():
            for audio, rf, camera, labels, _ in v_loader:
                audio, camera, rf = audio.to(device), camera.to(device), rf.to(device)
                B = audio.size(0)
                
                # 正常情况前向传播
                mask_norm = torch.ones(B, device=device)
                out_norm = model(audio, rf, camera, rf_energy_mask=mask_norm)
                
                # 模拟无线电静默：RF 张量强制清零且设置能量掩码为 0
                rf_zero = torch.zeros_like(rf)
                mask_silent = torch.zeros(B, device=device)
                out_silent = model(audio, rf_zero, camera, rf_energy_mask=mask_silent)
                
                preds_normal.append({k: v.cpu().numpy() for k, v in out_norm.items()})
                preds_silent.append({k: v.cpu().numpy() for k, v in out_silent.items()})
                labels_list.append(labels.numpy())

        y_true = np.concatenate(labels_list)
        norm_dict = {k: np.concatenate([p[k] for p in preds_normal]) for k in preds_normal[0]}
        silent_dict = {k: np.concatenate([p[k] for p in preds_silent]) for k in preds_silent[0]}

        # 音频安全阈值校准：在全体验证集上确保 95% 召回
        probs_a = 1 / (1 + np.exp(-norm_dict["logit_a"]))
        fpr_a, tpr_a, ths_a = roc_curve(y_true, probs_a)
        valid_idx = np.where(tpr_a >= 0.95)[0]
        th_audio_safe = ths_a[valid_idx[0]] if len(valid_idx) > 0 else 0.5

        N_val = len(y_true)
        total_pos = np.sum(y_true == 1)
        total_neg = np.sum(y_true == 0)

        for t_name in ["T1", "T2", "T3", "T4"]:
            tp_norm, tp_silent = 0, 0
            fp_count = 0
            powers_background = []
            latencies_drone = []

            for i in range(N_val):
                lbl = y_true[i]
                pa = probs_a[i]
                pass_audio = (pa >= th_audio_safe)

                if lbl == 1:
                    # 1. 评估正常无人机
                    p_rf_n = norm_dict["prob_r_effective"][i]
                    p_ac_n = 1 / (1 + np.exp(-norm_dict["logit_ac"][i]))
                    p_full_n = 1 / (1 + np.exp(-norm_dict["logit_full"][i]))
                    
                    alarm_n = False
                    lat_n = PARAMS["T_inf_a"]
                    
                    if pass_audio:
                        if t_name == "T1":
                            lat_n += PARAMS["T_wake_cam"] + PARAMS["T_inf_c"]
                            alarm_n = (p_ac_n >= 0.50)
                        elif t_name == "T2":
                            lat_n += PARAMS["T_wake_rf"] + PARAMS["T_inf_r"]
                            if p_rf_n >= 0.50:
                                lat_n += PARAMS["T_wake_cam"] + PARAMS["T_inf_c"]
                                alarm_n = (p_full_n >= 0.50)
                            else:
                                alarm_n = False
                        elif t_name == "T3":
                            lat_n += max(PARAMS["T_wake_rf"] + PARAMS["T_inf_r"], PARAMS["T_wake_cam"]) + PARAMS["T_inf_c"]
                            eff_th = 0.35 if p_rf_n >= 0.50 else 0.65
                            alarm_n = (p_full_n >= eff_th)
                        elif t_name == "T4":
                            lat_n += PARAMS["T_wake_rf"] + PARAMS["T_inf_r"]
                            if p_rf_n >= 0.85:
                                alarm_n = True  # 快速通道命中，免去相机延迟
                            else:
                                lat_n += PARAMS["T_wake_cam"] + PARAMS["T_inf_c"]
                                eff_th = 0.65
                                alarm_n = (p_full_n >= eff_th)

                    if alarm_n:
                        tp_norm += 1
                    latencies_drone.append(lat_n)

                    # 2. 评估模拟无线电静默无人机
                    p_rf_s = silent_dict["prob_r_effective"][i]  # 物理掩码下强制为 0.0
                    p_ac_s = 1 / (1 + np.exp(-silent_dict["logit_ac"][i]))
                    p_full_s = 1 / (1 + np.exp(-silent_dict["logit_full"][i]))
                    
                    alarm_s = False
                    if pass_audio:
                        if t_name == "T1":
                            alarm_s = (p_ac_s >= 0.50)
                        elif t_name == "T2":
                            # 关键：由于 p_rf_s == 0.0 < 0.50，T2 必然直接误判为安全！
                            alarm_s = False
                        elif t_name == "T3":
                            # RF 为 0，走严格阈值 0.65，相机终审
                            alarm_s = (p_full_s >= 0.65)
                        elif t_name == "T4":
                            # RF 无信号，无法走快速通道，走相机兜底
                            alarm_s = (p_full_s >= 0.65)
                    if alarm_s:
                        tp_silent += 1

                else:
                    # 3. 评估背景样本功耗与误警率
                    p_rf_b = norm_dict["prob_r_effective"][i]
                    p_ac_b = 1 / (1 + np.exp(-norm_dict["logit_ac"][i]))
                    p_full_b = 1 / (1 + np.exp(-norm_dict["logit_full"][i]))

                    alarm_b = False
                    p_val = PARAMS["P_audio"]

                    if pass_audio:
                        if t_name == "T1":
                            p_val += PARAMS["P_camera"]
                            alarm_b = (p_ac_b >= 0.50)
                        elif t_name == "T2":
                            p_val += PARAMS["P_rf"]
                            if p_rf_b >= 0.50:
                                p_val += PARAMS["P_camera"]
                                alarm_b = (p_full_b >= 0.50)
                            else:
                                alarm_b = False
                        elif t_name == "T3":
                            p_val += PARAMS["P_rf"] + PARAMS["P_camera"]
                            eff_th = 0.35 if p_rf_b >= 0.50 else 0.65
                            alarm_b = (p_full_b >= eff_th)
                        elif t_name == "T4":
                            p_val += PARAMS["P_rf"]
                            if p_rf_b >= 0.85:
                                alarm_b = True
                            else:
                                p_val += PARAMS["P_camera"]
                                eff_th = 0.65
                                alarm_b = (p_full_b >= eff_th)

                    if alarm_b:
                        fp_count += 1
                    powers_background.append(p_val)

            rec_n = tp_norm / max(total_pos, 1)
            rec_s = tp_silent / max(total_pos, 1)
            fpr = fp_count / max(total_neg, 1)
            
            # 5% 先验下的指标核算
            avg_p = np.mean(powers_background) if len(powers_background) > 0 else PARAMS["P_audio"]
            fa_hour = fpr * (1.0 - PARAMS["PRIOR_DRONE"]) * 3600.0
            avg_lat = np.mean(latencies_drone) if len(latencies_drone) > 0 else 0.0

            metrics_recorder[t_name]["rec_norm"].append(rec_n)
            metrics_recorder[t_name]["rec_silent"].append(rec_s)
            metrics_recorder[t_name]["fa_per_hour"].append(fa_hour)
            metrics_recorder[t_name]["power"].append(avg_p)
            metrics_recorder[t_name]["latency"].append(avg_lat)

    print("\n" + "=" * 95)
    print("📋 5 折交叉验证综合战术对比报告 (5% 先验, 模拟真实无线电静默, Mean ± Std)")
    print("=" * 95)
    headers = f"{'Topology':<18} | {'Normal Rec (%)':<15} | {'Silent Rec (%)':<15} | {'FA / Hour':<15} | {'Avg Power (mW)':<18} | {'Alarm Lat (ms)'}"
    print(headers)
    print("-" * 95)
    
    desc = {
        "T1": "T1 (A->C)",
        "T2": "T2 (A->R->C strict)",
        "T3": "T3 (Conditioned)",
        "T4": "T4 (T3 + Fast-Path)"
    }
    
    for t in ["T1", "T2", "T3", "T4"]:
        m = metrics_recorder[t]
        rn_str = f"{np.mean(m['rec_norm'])*100:.1f} ± {np.std(m['rec_norm'])*100:.1f}"
        rs_str = f"{np.mean(m['rec_silent'])*100:.1f} ± {np.std(m['rec_silent'])*100:.1f}"
        fa_str = f"{np.mean(m['fa_per_hour']):.1f} ± {np.std(m['fa_per_hour']):.1f}"
        pw_str = f"{np.mean(m['power']):.1f} ± {np.std(m['power']):.1f}"
        lt_str = f"{np.mean(m['latency']):.1f} ± {np.std(m['latency']):.1f}"
        print(f"{desc[t]:<18} | {rn_str:<15} | {rs_str:<15} | {fa_str:<15} | {pw_str:<18} | {lt_str}")
    print("=" * 95)

if __name__ == "__main__":
    evaluate_tactical_topologies()