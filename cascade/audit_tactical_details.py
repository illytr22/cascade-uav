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
from cascade.run_tactical_eval import TacticalEvidenceModel, PARAMS

def run_full_forensic_audit():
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

    print("=" * 95)
    print("🔬 逐折原始明细、OOD 假象排查与静默分支阈值扫描审计")
    print("=" * 95)
    print(f"说明1 [训练配置]: modality_dropout_rate = 0.0 (训练时未注入全零掩码)")
    print(f"说明2 [时延口径]: 全部基于代码内预设的硬件常数累加 (Audio=10ms, RF=50+20ms, Cam=300+40ms)")
    print(f"说明3 [FA/Hour ]: 假设 1s/窗 (3600窗/时)，5% 先验下背景占 3420 窗/时，FA/Hour = FPR * 3420")
    print("=" * 95)

    pareto_thresholds = [0.50, 0.70, 0.85, 0.92, 0.96, 0.99]
    pareto_results = {th: {"silent_rec": [], "silent_fpr": [], "power": []} for th in pareto_thresholds}

    for fold, (train_idx, val_idx) in enumerate(sgkf.split(np.arange(len(all_samples)), y, groups)):
        train_ds = CascadeDroneDataset([all_samples[i] for i in train_idx], is_train=True, modality_dropout_rate=0.0)
        val_ds = CascadeDroneDataset([all_samples[i] for i in val_idx], is_train=False, modality_dropout_rate=0.0)

        t_loader = DataLoader(train_ds, batch_size=16, shuffle=True, num_workers=0)
        v_loader = DataLoader(val_ds, batch_size=16, shuffle=False, num_workers=0)

        model = TacticalEvidenceModel(feature_dim=64).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
        criterion = nn.BCEWithLogitsLoss()

        for _ in range(25):
            model.train()
            for audio, rf, camera, labels, _ in t_loader:
                audio, rf, camera = audio.to(device), rf.to(device), camera.to(device)
                labels = labels.to(device=device, dtype=torch.float32).view(-1)
                out = model(audio, rf, camera)
                loss = (criterion(out["logit_a"], labels) + criterion(out["logit_r"], labels) +
                        criterion(out["logit_c"], labels) + criterion(out["logit_ac"], labels) +
                        criterion(out["logit_full"], labels))
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

        model.eval()
        all_a, all_r, all_c, all_y = [], [], [], []
        val_groups = [all_samples[i]['group'] for i in val_idx]
        with torch.no_grad():
            for audio, rf, camera, labels, _ in v_loader:
                all_a.append(audio)
                all_r.append(rf)
                all_c.append(camera)
                all_y.append(labels)

        A_t = torch.cat(all_a).to(device)
        R_t = torch.cat(all_r).to(device)
        C_t = torch.cat(all_c).to(device)
        Y_np = torch.cat(all_y).numpy().astype(int)

        # 提取验证集真实背景 RF 作为“真实电磁底噪”，用于对比“全零 RF”的 OOD 假象
        bg_rf_pool = R_t[Y_np == 0]
        rand_bg_idx = torch.randint(0, len(bg_rf_pool), (len(Y_np),), device=device)
        R_real_silent = bg_rf_pool[rand_bg_idx]
        R_zero_silent = torch.zeros_like(R_t)

        with torch.no_grad():
            out_norm = model(A_t, R_t, C_t, rf_energy_mask=torch.ones(len(Y_np), device=device))
            # 1) 全零张量注入静默
            out_zero = model(A_t, R_zero_silent, C_t, rf_energy_mask=torch.zeros(len(Y_np), device=device))
            # 2) 真实背景 RF 替换注入静默（避免 BatchNorm 看到全零 OOD）
            out_real_bg = model(A_t, R_real_silent, C_t, rf_energy_mask=torch.zeros(len(Y_np), device=device))

        pa = torch.sigmoid(out_norm["logit_a"]).cpu().numpy()
        pr_norm = out_norm["prob_r_effective"].cpu().numpy()
        pfull_norm = torch.sigmoid(out_norm["logit_full"]).cpu().numpy()
        pfull_zero = torch.sigmoid(out_zero["logit_full"]).cpu().numpy()
        pfull_real_bg = torch.sigmoid(out_real_bg["logit_full"]).cpu().numpy()

        # 校准音频门 (TPR >= 95%)
        fpr_a, tpr_a, ths_a = roc_curve(Y_np, pa)
        th_a = ths_a[np.where(tpr_a >= 0.95)[0][0]]
        pass_a = (pa >= th_a)

        pos_mask = (Y_np == 1)
        neg_mask = (Y_np == 0)

        # 打印本折原始逐项指标
        print(f"\n[Fold {fold+1}] 验证集: 无人机={pos_mask.sum()}, 背景={neg_mask.sum()} | 音频阈值 th_a={th_a:.3f}")
        print(f"  1. 到达率 (5%先验期望): 音频放行(到RF)={0.05*pass_a[pos_mask].mean() + 0.95*pass_a[neg_mask].mean():.1%} | "
              f"背景误放行率={pass_a[neg_mask].mean():.1%}")
        
        # T3 正常 vs 静默（对比全零 OOD 与真实背景替换）
        alarm_norm = pass_a & (pfull_norm >= np.where(pr_norm >= 0.5, 0.35, 0.65))
        alarm_zero = pass_a & (pfull_zero >= 0.65)
        alarm_real_bg = pass_a & (pfull_real_bg >= 0.65)

        print(f"  2. T3 正常模式   : 召回={alarm_norm[pos_mask].mean():.1%} | 背景误报率={alarm_norm[neg_mask].mean():.1%} "
              f"(FA/h={alarm_norm[neg_mask].mean()*3420:.1f})")
        print(f"  3. T3 静默(全零) : 召回={alarm_zero[pos_mask].mean():.1%} | 背景误报率={alarm_zero[neg_mask].mean():.1%}  <-- 检查是否双高(OOD)")
        print(f"  4. T3 静默(真底噪): 召回={alarm_real_bg[pos_mask].mean():.1%} | 背景误报率={alarm_real_bg[neg_mask].mean():.1%}  <-- 真实物理底噪替换")

        # 定位造成误报的具体背景文件夹
        fp_indices = np.where(neg_mask & alarm_norm)[0]
        if len(fp_indices) > 0:
            fp_grps = set([val_groups[idx] for idx in fp_indices])
            print(f"  ⚠️ 本折误报样本 ({len(fp_indices)}个) 全部来自背景组: {fp_grps}")

        # 扫描改进版 T3：RF 静默时使用更高的音频门槛 th_silent 才唤醒相机
        for th_s in pareto_thresholds:
            # 简化分析：假设处于静默环境，只有 pa >= max(th_a, th_s) 才唤醒相机并由 pfull_real_bg >= 0.65 判决
            eff_a_gate = (pa >= max(th_a, th_s))
            s_rec = (eff_a_gate[pos_mask] & (pfull_real_bg[pos_mask] >= 0.65)).mean()
            s_fpr = (eff_a_gate[neg_mask] & (pfull_real_bg[neg_mask] >= 0.65)).mean()
            # 5% 先验下期望功耗: Audio常开(50) + 常规音频门放行唤醒RF(1500) + 高门槛音频门唤醒相机(3500)
            r_rf = 0.05 * pass_a[pos_mask].mean() + 0.95 * pass_a[neg_mask].mean()
            r_cam = 0.05 * eff_a_gate[pos_mask].mean() + 0.95 * eff_a_gate[neg_mask].mean()
            avg_pw = 50.0 + 1500.0 * r_rf + 3500.0 * r_cam
            pareto_results[th_s]["silent_rec"].append(s_rec)
            pareto_results[th_s]["silent_fpr"].append(s_fpr)
            pareto_results[th_s]["power"].append(avg_pw)

    print("\n" + "=" * 95)
    print("📈 改进版 T3 扫描结果：静默分支音频唤醒阈值 (th_silent) 对 [静默召回 vs 功耗] 的 Pareto 权衡")
    print("=" * 95)
    print(f"{'th_silent':<12} | {'Silent Recall (%)':<20} | {'Silent FPR (%)':<18} | {'Avg Power (mW)':<18}")
    print("-" * 95)
    for th_s in pareto_thresholds:
        sr = np.array(pareto_results[th_s]["silent_rec"]) * 100
        sf = np.array(pareto_results[th_s]["silent_fpr"]) * 100
        pw = np.array(pareto_results[th_s]["power"])
        # 使用样本标准差 ddof=1
        print(f"{th_s:<12.2f} | {sr.mean():5.1f} ± {sr.std(ddof=1):5.1f}      | {sf.mean():5.1f} ± {sf.std(ddof=1):5.1f}    | {pw.mean():6.1f} ± {pw.std(ddof=1):6.1f}")
    print("=" * 95)

if __name__ == "__main__":
    run_full_forensic_audit()