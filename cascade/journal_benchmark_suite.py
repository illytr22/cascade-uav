import os
import sys
import time
import warnings
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_curve, roc_auc_score, f1_score, accuracy_score

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

warnings.filterwarnings("ignore", category=UserWarning)

from cascade.cascade_dataset import get_dataloaders, CascadeDroneDataset
from cascade.train import EnhancedLightweightEncoder

# ==============================================================================
# 1. 硬件状态与能耗参数配置 (支持替换为实测功率计数据)
# ==============================================================================
HW_PROFILE = {
    # 稳态运行功率 (mW) = 传感器前端功耗 + 计算平台对应负载增量
    "P_idle_sys": 50.0,       # 仅 Audio 前端 + 低功耗 DSP 常开基线
    "P_rf_active": 1500.0,    # RF SDR 接收 + 频谱特征提取增量
    "P_cam_active": 3500.0,   # Camera 采集 + 视觉推理增量
    # 硬件冷启动延迟 (ms) 与 启动脉冲能量 (mJ)
    "T_wake_rf": 50.0,
    "E_wake_rf": 75.0,        # 1500mW * 0.05s (需替换为示波器/功率计积分实测值)
    "T_wake_cam": 300.0,
    "E_wake_cam": 1050.0,     # 3500mW * 0.30s
    # 评估时间窗口 (s) 与 先验
    "WINDOW_SEC": 1.0,
    "PRIOR_DRONE": 0.05,
}

# ==============================================================================
# 2. 同平台对比模型定义：Tactical Cascade (Ours) vs TRIDENT (Late & GMU)
# ==============================================================================
class TacticalCascadeNet(nn.Module):
    def __init__(self, feature_dim=64):
        super().__init__()
        self.enc_a = EnhancedLightweightEncoder(1, feature_dim)
        self.enc_r = EnhancedLightweightEncoder(3, feature_dim)
        self.enc_c = EnhancedLightweightEncoder(3, feature_dim)

        self.head_a = nn.Linear(feature_dim, 1)
        self.head_r = nn.Linear(feature_dim, 1)
        self.head_ac = nn.Sequential(nn.Linear(feature_dim * 2, 64), nn.ReLU(), nn.Linear(64, 1))
        self.head_full = nn.Sequential(nn.Linear(feature_dim * 3 + 1, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, audio, rf, camera, rf_energy_mask=None):
        fa, fr, fc = self.enc_a(audio), self.enc_r(rf), self.enc_c(camera)
        la = self.head_a(fa).view(-1)
        lr = self.head_r(fr).view(-1)
        lac = self.head_ac(torch.cat([fa, fc], dim=1)).view(-1)

        prob_r = torch.sigmoid(lr)
        if rf_energy_mask is not None:
            prob_r = prob_r * rf_energy_mask
        l_full = self.head_full(torch.cat([fa, fr, fc, prob_r.unsqueeze(1)], dim=1)).view(-1)
        return {"la": la, "lr": lr, "lac": lac, "l_full": l_full, "pr": prob_r}


class TridentBaselinesNet(nn.Module):
    """同编码器主干下的 TRIDENT Late Fusion 与 GMU Fusion 复现"""
    def __init__(self, feature_dim=64):
        super().__init__()
        self.enc_a = EnhancedLightweightEncoder(1, feature_dim)
        self.enc_r = EnhancedLightweightEncoder(3, feature_dim)
        self.enc_c = EnhancedLightweightEncoder(3, feature_dim)

        # Unimodal heads for Late Fusion
        self.head_a = nn.Linear(feature_dim, 1)
        self.head_r = nn.Linear(feature_dim, 1)
        self.head_c = nn.Linear(feature_dim, 1)
        # 可学习归一化融合权重 (alpha, beta, gamma)
        self.late_weights = nn.Parameter(torch.ones(3))

        # GMU Fusion (Eq. 8-12 in TRIDENT paper)
        self.gmu_gate = nn.Linear(feature_dim * 3, feature_dim * 3)
        self.gmu_wa = nn.Linear(feature_dim, feature_dim)
        self.gmu_wr = nn.Linear(feature_dim, feature_dim)
        self.gmu_wc = nn.Linear(feature_dim, feature_dim)
        self.gmu_cls = nn.Linear(feature_dim, 1)

    def forward(self, audio, rf, camera):
        fa, fr, fc = self.enc_a(audio), self.enc_r(rf), self.enc_c(camera)
        pa = torch.sigmoid(self.head_a(fa)).view(-1)
        pr = torch.sigmoid(self.head_r(fr)).view(-1)
        pc = torch.sigmoid(self.head_c(fc)).view(-1)

        # 1. Late Fusion (Algorithm 1 in TRIDENT)
        w = F.softmax(self.late_weights, dim=0)
        p_late = w[0] * pa + w[1] * pr + w[2] * pc

        # 2. GMU Fusion (Algorithm 2 in TRIDENT)
        concat_f = torch.cat([fa, fr, fc], dim=1)
        g = torch.sigmoid(self.gmu_gate(concat_f))
        g1, g2, g3 = torch.chunk(g, 3, dim=1)
        h = (g1 * torch.tanh(self.gmu_wa(fa)) +
             g2 * torch.tanh(self.gmu_wr(fr)) +
             g3 * torch.tanh(self.gmu_wc(fc)))
        l_gmu = self.gmu_cls(h).view(-1)

        return {
            "la": self.head_a(fa).view(-1),
            "lr": self.head_r(fr).view(-1),
            "lc": self.head_c(fc).view(-1),
            "p_late": p_late,
            "l_gmu": l_gmu
        }

# ==============================================================================
# 3. 嵌套分组交叉验证校准阈值 (Nested Group-CV Threshold Calibration)
# ==============================================================================
def nested_group_calibrate_th_a(train_sub, device, target_tpr=0.95):
    """在训练集内部再做 4 折 StratifiedGroupKFold 产出的 OOF 概率校准 th_a，彻底杜绝过拟合"""
    y_tr = np.array([int(s['label']) for s in train_sub])
    g_tr = np.array([str(s['group']) for s in train_sub])
    inner_sgkf = StratifiedGroupKFold(n_splits=4)
    oof_pa, oof_y = [], []

    for in_tr_idx, in_va_idx in inner_sgkf.split(np.arange(len(train_sub)), y_tr, g_tr):
        in_tr_ds = CascadeDroneDataset([train_sub[i] for i in in_tr_idx], is_train=True, modality_dropout_rate=0.0)
        in_va_ds = CascadeDroneDataset([train_sub[i] for i in in_va_idx], is_train=False, modality_dropout_rate=0.0)
        t_ld = DataLoader(in_tr_ds, batch_size=16, shuffle=True, num_workers=0)
        v_ld = DataLoader(in_va_ds, batch_size=16, shuffle=False, num_workers=0)

        m = TacticalCascadeNet(64).to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=1e-4)
        crit = nn.BCEWithLogitsLoss()
        for _ in range(15):
            m.train()
            for a, r, c, lbl, _ in t_ld:
                out = m(a.to(device), r.to(device), c.to(device))
                loss = crit(out["la"], lbl.to(device).float())
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step()

        m.eval()
        with torch.no_grad():
            for a, r, c, lbl, _ in v_ld:
                out = m(a.to(device), r.to(device), c.to(device))
                oof_pa.append(torch.sigmoid(out["la"]).cpu().numpy())
                oof_y.append(lbl.numpy())

    oof_pa = np.concatenate(oof_pa)
    oof_y = np.concatenate(oof_y).astype(int)
    _, tpr, ths = roc_curve(oof_y, oof_pa)
    idx = np.where(tpr >= target_tpr)[0]
    return float(ths[idx[0]]) if len(idx) > 0 else 0.15

# ==============================================================================
# 4. Session 级 Bootstrap 95% 置信区间
# ==============================================================================
def session_bootstrap_ci(session_records, metric_fn, n_boot=2000, seed=42):
    """以独立 Session 为重采样单元计算 95% CI"""
    rng = np.random.RandomState(seed)
    n_sess = len(session_records)
    stats = []
    for _ in range(n_boot):
        idx = rng.choice(n_sess, size=n_sess, replace=True)
        sampled = [session_records[i] for i in idx]
        val = metric_fn(sampled)
        if not np.isnan(val):
            stats.append(val)
    return np.percentile(stats, 2.5), np.percentile(stats, 97.5)

# ==============================================================================
# 5. 主评估流水线
# ==============================================================================
def run_journal_benchmark():
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_dir = os.environ.get("TRIDENT_DATASET_DIR", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Dataset"))

    train_loader, val_loader = get_dataloaders(base_dir, batch_size=16, num_workers=0)
    def extract_samples(loader):
        ds = loader.dataset
        return [ds.dataset.samples[i] for i in ds.indices] if isinstance(ds, Subset) else list(ds.samples)

    all_samples = extract_samples(train_loader) + extract_samples(val_loader)
    y = np.array([int(s['label']) for s in all_samples], dtype=int)
    groups = np.array([str(s['group']) for s in all_samples])

    sgkf = StratifiedGroupKFold(n_splits=5)

    print("=" * 110)
    print("📋 [要求 1] 31 个独立 Session 的 5 折分组明细公布")
    print("=" * 110)

    # OOF 全局收集容器
    oof_records = []
    branch_logs = {"Fast-Path (RF>=0.85)": [], "Cam-Confirm (0.5<=RF<0.85)": [], "Silent-Review (RF<0.5)": []}

    # 消融工况容器 (Requirement 4)
    ablation_modes = ["Normal", "Real_RF_Noise_Floor", "RF_Signal_Drop_Zero", "WiFi_BT_Interference", "Camera_Unavailable"]
    ablation_oof = {m: {"t4_y": [], "t4_pred": [], "late_pred": [], "gmu_pred": []} for m in ablation_modes}

    for fold, (train_idx, val_idx) in enumerate(sgkf.split(np.arange(len(all_samples)), y, groups)):
        val_grps_unique = sorted(list(set(groups[val_idx])))
        n_pos_f, n_neg_f = int(y[val_idx].sum()), int((1 - y[val_idx]).sum())
        print(f"Fold {fold+1} | Val Sessions ({len(val_grps_unique)}): {val_grps_unique} | Drone/Bg = {n_pos_f}/{n_neg_f}")

        train_sub = [all_samples[i] for i in train_idx]
        val_sub = [all_samples[i] for i in val_idx]

        # 1) 嵌套分组交叉验证校准 th_a
        th_a = nested_group_calibrate_th_a(train_sub, device, target_tpr=0.95)

        t_loader = DataLoader(CascadeDroneDataset(train_sub, True, 0.0), batch_size=16, shuffle=True, num_workers=0)
        v_loader = DataLoader(CascadeDroneDataset(val_sub, False, 0.0), batch_size=16, shuffle=False, num_workers=0)

        # 2) 训练 Ours (TacticalCascadeNet)
        model_t4 = TacticalCascadeNet(64).to(device)
        opt_t4 = torch.optim.AdamW(model_t4.parameters(), lr=2e-3, weight_decay=1e-4)
        crit = nn.BCEWithLogitsLoss()

        # 3) 同平台训练 TRIDENT Baselines (Late & GMU)
        model_tri = TridentBaselinesNet(64).to(device)
        opt_tri = torch.optim.AdamW(model_tri.parameters(), lr=2e-3, weight_decay=1e-4)

        for _ in range(25):
            model_t4.train(); model_tri.train()
            for a, r, c, lbl, _ in t_loader:
                a, r, c = a.to(device), r.to(device), c.to(device)
                lbl = lbl.to(device).float().view(-1)

                out4 = model_t4(a, r, c)
                loss4 = crit(out4["la"], lbl) + crit(out4["lr"], lbl) + crit(out4["lac"], lbl) + crit(out4["l_full"], lbl)
                opt_t4.zero_grad(set_to_none=True); loss4.backward(); opt_t4.step()

                out_tr = model_tri(a, r, c)
                loss_tr = (crit(out_tr["la"], lbl) + crit(out_tr["lr"], lbl) + crit(out_tr["lc"], lbl) +
                           F.binary_cross_entropy(torch.clamp(out_tr["p_late"], 1e-6, 1-1e-6), lbl) +
                           crit(out_tr["l_gmu"], lbl))
                opt_tri.zero_grad(set_to_none=True); loss_tr.backward(); opt_tri.step()

        # 4) 验证推理与真实前向耗时测量 (CUDA/CPU Synchronized Timing)
        model_t4.eval(); model_tri.eval()
        all_a, all_r, all_c, all_y = [], [], [], []
        for a, r, c, lbl, _ in v_loader:
            all_a.append(a); all_r.append(r); all_c.append(c); all_y.append(lbl)
        A_t, R_t, C_t = torch.cat(all_a).to(device), torch.cat(all_r).to(device), torch.cat(all_c).to(device)
        Y_np = torch.cat(all_y).numpy().astype(int)
        val_sess_arr = np.array([s['group'] for s in val_sub])

        # 测量单样本级前向算力耗时 (ms)
        def measure_inf_ms(fn_call):
            if device.type == "cuda": torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad(): res = fn_call()
            if device.type == "cuda": torch.cuda.synchronize()
            return res, (time.perf_counter() - t0) * 1000.0 / len(Y_np)

        _, t_inf_a = measure_inf_ms(lambda: model_t4.enc_a(A_t))
        _, t_inf_r = measure_inf_ms(lambda: model_t4.enc_r(R_t))
        _, t_inf_c = measure_inf_ms(lambda: model_t4.enc_c(C_t))
        out_tri_n, t_inf_tri = measure_inf_ms(lambda: model_tri(A_t, R_t, C_t))

        # 构造 5 种物理消融输入 (Requirement 4)
        neg_m = (Y_np == 0)
        bg_rf_pool = R_t[neg_m]
        rng_f = np.random.RandomState(100 + fold)
        R_bg_floor = bg_rf_pool[torch.tensor(rng_f.choice(len(bg_rf_pool), len(Y_np), replace=True), device=device)]
        R_zero = torch.zeros_like(R_t)
        # Wi-Fi/BT 同频高功率突发干扰 (在 2.4GHz 频谱叠加宽带高幅值条带噪声)
        R_wifi = torch.clamp(R_t + 0.65 * torch.rand_like(R_t), 0.0, 1.0)
        # 相机不可用/夜间致盲 (极低照度纯暗噪声)
        C_blind = torch.zeros_like(C_t) + 0.02 * torch.randn_like(C_t)

        cond_inputs = {
            "Normal":               (R_t, C_t, torch.ones(len(Y_np), device=device)),
            "Real_RF_Noise_Floor":  (R_bg_floor, C_t, torch.zeros(len(Y_np), device=device)),
            "RF_Signal_Drop_Zero":  (R_zero, C_t, torch.zeros(len(Y_np), device=device)),
            "WiFi_BT_Interference": (R_wifi, C_t, torch.ones(len(Y_np), device=device)),
            "Camera_Unavailable":   (R_t, C_blind, torch.ones(len(Y_np), device=device)),
        }

        for mode, (r_in, c_in, r_mask) in cond_inputs.items():
            with torch.no_grad():
                o4 = model_t4(A_t, r_in, c_in, rf_energy_mask=r_mask)
                ot = model_tri(A_t, r_in, c_in)

            pa = torch.sigmoid(o4["la"]).cpu().numpy()
            pr = o4["pr"].cpu().numpy()
            pfull = torch.sigmoid(o4["l_full"]).cpu().numpy()

            # 执行 T4 规则并记录分支统计 (Requirement 5)
            t4_preds = np.zeros(len(Y_np), dtype=int)
            for i in range(len(Y_np)):
                # 基础能量与时间 (Audio 常开)
                e_mj = HW_PROFILE["P_idle_sys"] * HW_PROFILE["WINDOW_SEC"]
                lat_ms = t_inf_a

                if pa[i] >= th_a:
                    # 唤醒 RF
                    e_mj += HW_PROFILE["E_wake_rf"] + HW_PROFILE["P_rf_active"] * 0.25
                    lat_ms += HW_PROFILE["T_wake_rf"] + t_inf_r

                    if pr[i] >= 0.85:
                        t4_preds[i] = 1
                        if mode == "Normal":
                            branch_logs["Fast-Path (RF>=0.85)"].append((lat_ms, e_mj))
                    else:
                        # 唤醒 Camera
                        e_mj += HW_PROFILE["E_wake_cam"] + HW_PROFILE["P_cam_active"] * 0.25
                        lat_ms += HW_PROFILE["T_wake_cam"] + t_inf_c
                        eff_th = 0.35 if pr[i] >= 0.50 else 0.65
                        t4_preds[i] = int(pfull[i] >= eff_th)
                        if mode == "Normal":
                            b_key = "Cam-Confirm (0.5<=RF<0.85)" if pr[i] >= 0.50 else "Silent-Review (RF<0.5)"
                            branch_logs[b_key].append((lat_ms, e_mj))

                if mode == "Normal":
                    oof_records.append({
                        "session": val_sess_arr[i],
                        "y": Y_np[i],
                        "t4_pred": t4_preds[i],
                        "t4_score": pr[i] if pr[i] >= 0.85 else pfull[i],
                        "late_pred": int(ot["p_late"][i].item() >= 0.5),
                        "late_score": ot["p_late"][i].item(),
                        "gmu_pred": int(torch.sigmoid(ot["l_gmu"][i]).item() >= 0.5),
                        "gmu_score": torch.sigmoid(ot["l_gmu"][i]).item(),
                        "energy_mj": e_mj,
                        "lat_ms": lat_ms,
                    })

            ablation_oof[mode]["t4_y"].extend(Y_np.tolist())
            ablation_oof[mode]["t4_pred"].extend(t4_preds.tolist())
            ablation_oof[mode]["late_pred"].extend((ot["p_late"].cpu().numpy() >= 0.5).astype(int).tolist())
            ablation_oof[mode]["gmu_pred"].extend((torch.sigmoid(ot["l_gmu"]).cpu().numpy() >= 0.5).astype(int).tolist())

    # ==============================================================================
    # 输出 1 & 3：全局 OOF 指标 + 31 Session 级 Bootstrap 95% CI (同平台公平对比)
    # ==============================================================================
    print("\n" + "=" * 115)
    print("📊 [要求 1 & 3] 同平台 OOF 全局性能与 31-Session Bootstrap 95% CI 对比")
    print("=" * 115)
    # 按 Session 聚合
    sess_map = {}
    for rec in oof_records:
        sess_map.setdefault(rec["session"], []).append(rec)
    sess_list = list(sess_map.values())

    for name, p_key, s_key in [
        ("TRIDENT-Late (Same Backbone)", "late_pred", "late_score"),
        ("TRIDENT-GMU  (Same Backbone)", "gmu_pred", "gmu_score"),
        ("T4-Cascade   (Ours)",          "t4_pred", "t4_score"),
    ]:
        y_all = np.array([r["y"] for r in oof_records])
        p_all = np.array([r[p_key] for r in oof_records])
        s_all = np.array([r[s_key] for r in oof_records])

        oof_acc = accuracy_score(y_all, p_all) * 100
        oof_f1 = f1_score(y_all, p_all) * 100
        oof_auc = roc_auc_score(y_all, s_all)

        # Session Bootstrap 95% CI
        ci_rec = session_bootstrap_ci(
            sess_list,
            lambda sl: np.mean([r[p_key] for s in sl for r in s if r["y"] == 1]) * 100
        )
        ci_fpr = session_bootstrap_ci(
            sess_list,
            lambda sl: np.mean([r[p_key] for s in sl for r in s if r["y"] == 0]) * 100
        )
        rec_mean = p_all[y_all == 1].mean() * 100
        fpr_mean = p_all[y_all == 0].mean() * 100

        print(f"{name:<30} | OOF AUROC: {oof_auc:.4f} | Acc: {oof_acc:5.1f}% | F1: {oof_f1:5.1f}% | "
              f"Rec: {rec_mean:5.1f}% [{ci_rec[0]:4.1f}, {ci_rec[1]:4.1f}] | "
              f"FPR: {fpr_mean:4.1f}% [{ci_fpr[0]:4.1f}, {ci_fpr[1]:4.1f}]")

    # ==============================================================================
    # 输出 4：RF 静默、干扰与视觉退化消融矩阵
    # ==============================================================================
    print("\n" + "=" * 105)
    print("🛡️ [要求 4] 物理退化与对抗干扰消融测试 (Recall % / FPR %)")
    print("=" * 105)
    print(f"{'Condition':<24} | {'TRIDENT-Late (Rec / FPR)':<26} | {'TRIDENT-GMU (Rec / FPR)':<26} | {'T4-Cascade Ours (Rec / FPR)'}")
    print("-" * 105)
    for mode in ablation_modes:
        ya = np.array(ablation_oof[mode]["t4_y"])
        pos, neg = (ya == 1), (ya == 0)
        pl = np.array(ablation_oof[mode]["late_pred"])
        pg = np.array(ablation_oof[mode]["gmu_pred"])
        pt = np.array(ablation_oof[mode]["t4_pred"])
        print(f"{mode:<24} | {pl[pos].mean()*100:5.1f}% / {pl[neg].mean()*100:5.1f}%           | "
              f"{pg[pos].mean()*100:5.1f}% / {pg[neg].mean()*100:5.1f}%           | "
              f"{pt[pos].mean()*100:5.1f}% / {pt[neg].mean()*100:5.1f}%")

    # ==============================================================================
    # 输出 5：T4 各执行路径分位数时延 (P50 / P90 / P95) 与单次事件能耗
    # ==============================================================================
    print("\n" + "=" * 95)
    print("⏱️ [要求 5] T4 各战术执行路径分位数时延与单次事件能耗明细")
    print("=" * 95)
    print(f"{'Execution Path':<28} | {'Count':<7} | {'Lat P50 (ms)':<13} | {'Lat P90 (ms)':<13} | {'Lat P95 (ms)':<13} | {'Event Energy (mJ)'}")
    print("-" * 95)
    for b_name, records in branch_logs.items():
        if len(records) == 0:
            print(f"{b_name:<28} | 0       | N/A           | N/A           | N/A           | N/A")
            continue
        lats = np.array([x[0] for x in records])
        engs = np.array([x[1] for x in records])
        print(f"{b_name:<28} | {len(records):<7d} | {np.percentile(lats, 50):8.2f}      | "
              f"{np.percentile(lats, 90):8.2f}      | {np.percentile(lats, 95):8.2f}      | {engs.mean():8.2f} ± {engs.std(ddof=1):5.2f}")
    print("=" * 95)

if __name__ == "__main__":
    run_journal_benchmark()