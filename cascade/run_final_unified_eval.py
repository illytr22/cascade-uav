import os
import sys
import warnings
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_curve

# 路径对齐
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

warnings.filterwarnings("ignore", category=UserWarning)

from cascade.cascade_dataset import get_dataloaders, CascadeDroneDataset
from cascade.run_tactical_eval import TacticalEvidenceModel
from cascade.topology_rules import evaluate_topology, PARAMS

def calibrate_audio_threshold_on_train(train_samples, model, device, target_tpr=0.95):
    """严格在训练集上寻找满足 target_tpr 的音频阈值"""
    ds = CascadeDroneDataset(train_samples, is_train=False, modality_dropout_rate=0.0)
    loader = DataLoader(ds, batch_size=16, shuffle=False, num_workers=0)
    model.eval()
    probs, labels = [], []
    with torch.no_grad():
        for a, r, c, y, _ in loader:
            out = model(a.to(device), r.to(device), c.to(device))
            probs.append(torch.sigmoid(out["logit_a"]).cpu().numpy())
            labels.append(y.numpy())
    probs = np.concatenate(probs)
    labels = np.concatenate(labels).astype(int)
    fpr, tpr, ths = roc_curve(labels, probs)
    valid_idx = np.where(tpr >= target_tpr)[0]
    return float(ths[valid_idx[0]]) if len(valid_idx) > 0 else 0.5

def run_unified_evaluation():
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
    topologies = ["T1", "T2", "T3", "T4"]
    
    # 记录各拓扑的 5 折指标
    results_norm = {t: [] for t in topologies}
    results_silent = {t: [] for t in topologies}

    print("=" * 105)
    print("🚀 启动统一拓扑评估 (5-Fold SGKF + 规范化 topology_rules 引擎)")
    print("=" * 105)

    for fold, (train_idx, val_idx) in enumerate(sgkf.split(np.arange(len(all_samples)), y, groups)):
        train_sub = [all_samples[i] for i in train_idx]
        val_sub = [all_samples[i] for i in val_idx]

        train_ds = CascadeDroneDataset(train_sub, is_train=True, modality_dropout_rate=0.0)
        val_ds = CascadeDroneDataset(val_sub, is_train=False, modality_dropout_rate=0.0)

        t_loader = DataLoader(train_ds, batch_size=16, shuffle=True, num_workers=0)
        v_loader = DataLoader(val_ds, batch_size=16, shuffle=False, num_workers=0)

        model = TacticalEvidenceModel(feature_dim=64).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
        criterion = nn.BCEWithLogitsLoss()

        # 联合训练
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

        # 严格在训练折内部校准音频门限
        th_a_cal = calibrate_audio_threshold_on_train(train_sub, model, device, target_tpr=0.95)

        # 提取验证折特征
        model.eval()
        all_a, all_r, all_c, all_y = [], [], [], []
        with torch.no_grad():
            for audio, rf, camera, labels, _ in v_loader:
                all_a.append(audio); all_r.append(rf); all_c.append(camera); all_y.append(labels)

        A_t = torch.cat(all_a).to(device)
        R_t = torch.cat(all_r).to(device)
        C_t = torch.cat(all_c).to(device)
        Y_np = torch.cat(all_y).numpy().astype(int)
        neg_m = (Y_np == 0)

        # 构造真实环境底噪替换（避免全零 OOD 假象）
        bg_pool = R_t[neg_m]
        rng_fold = np.random.RandomState(42 + fold)
        bg_idx = torch.tensor(rng_fold.choice(len(bg_pool), size=len(Y_np), replace=True), device=device)
        R_silent = bg_pool[bg_idx]

        with torch.no_grad():
            out_n = model(A_t, R_t, C_t, rf_energy_mask=torch.ones(len(Y_np), device=device))
            out_s = model(A_t, R_silent, C_t, rf_energy_mask=torch.zeros(len(Y_np), device=device))

        # 准备输入给 topology_rules 的纯 NumPy 概率
        pa = torch.sigmoid(out_n["logit_a"]).cpu().numpy()
        pr_n = out_n["prob_r_effective"].cpu().numpy()
        pac_n = torch.sigmoid(out_n["logit_ac"]).cpu().numpy()
        pfull_n = torch.sigmoid(out_n["logit_full"]).cpu().numpy()

        # 静默场景：p_rf=0.0，特征层为真实背景底噪
        pac_s = torch.sigmoid(out_s["logit_ac"]).cpu().numpy()
        pfull_s = torch.sigmoid(out_s["logit_full"]).cpu().numpy()
        pr_s = np.zeros_like(pr_n)

        # 调用 topology_rules 评估
        for t in topologies:
            res_n = evaluate_topology(t, Y_np, pa, pr_n, pac_n, pfull_n, th_a=th_a_cal, prior=0.05)
            res_s = evaluate_topology(t, Y_np, pa, pr_s, pac_s, pfull_s, th_a=th_a_cal, prior=0.05)
            results_norm[t].append(res_n)
            results_silent[t].append(res_s)

        print(f"Fold {fold+1} 评估完成 | 校准 th_a: {th_a_cal:.3f} | 验证集正/负: {np.sum(Y_np==1)}/{np.sum(Y_np==0)}")

    # ==========================================
    # 汇总输出 Table I 与 Table II
    # ==========================================
    print("\n" + "=" * 115)
    print("TABLE I: 5-Fold Stratified Group CV Performance via Unified Topology Rules (Mean ± Std, ddof=1)")
    print("=" * 115)
    print(f"{'Topology':<10} | {'Normal Rec (%)':<16} | {'Silent Rec (%)':<16} | {'Observed FP/N':<15} | {'FA / Hour':<14} | {'Exp Power (mW)':<16} | {'Alarm Lat (ms)'}")
    print("-" * 115)

    summary_data = {}
    for t in topologies:
        r_n = np.array([r["recall"] for r in results_norm[t]]) * 100
        r_s = np.array([r["recall"] for r in results_silent[t]]) * 100
        fps = [r["fp"] for r in results_norm[t]]
        n_negs = [r["n_neg"] for r in results_norm[t]]
        fa_h = np.array([r["fa_per_hour"] for r in results_norm[t]])
        pw = np.array([r["power_expected"] for r in results_norm[t]])
        lat = np.array([r["latency_detected"] for r in results_norm[t]])

        total_fp = sum(fps)
        total_neg = sum(n_negs)
        summary_data[t] = {
            "rec_n": r_n.mean(), "rec_s": r_s.mean(), "power": pw.mean()
        }

        print(f"{t:<10} | {r_n.mean():5.1f} ± {r_n.std(ddof=1):4.1f}    | "
              f"{r_s.mean():5.1f} ± {r_s.std(ddof=1):4.1f}    | "
              f"{total_fp:>2d} / {total_neg:<7d}    | "
              f"{fa_h.mean():5.1f} ± {fa_h.std(ddof=1):4.1f}   | "
              f"{pw.mean():6.1f} ± {pw.std(ddof=1):5.1f}    | "
              f"{lat.mean():5.1f} ± {lat.std(ddof=1):4.1f}")
    print("=" * 115)

    print("\n" + "=" * 90)
    print("TABLE II: Effective Recall (%) Sensitivity to Radio-Silent UAV Prevalence (p)")
    print("=" * 90)
    p_levels = [0.0, 0.05, 0.10, 0.20, 0.30, 0.50]
    header = f"{'Topology':<10} | {'Exp Power (mW)':<16} | " + " | ".join([f"p={int(p*100):2d}%" for p in p_levels])
    print(header)
    print("-" * 90)
    for t in topologies:
        rn = summary_data[t]["rec_n"]
        rs = summary_data[t]["rec_s"]
        pw = summary_data[t]["power"]
        row = " | ".join([f"{(1 - p) * rn + p * rs:5.1f}" for p in p_levels])
        print(f"{t:<10} | {pw:8.1f} mW        | {row}")
    print("=" * 90)

if __name__ == "__main__":
    run_unified_evaluation()