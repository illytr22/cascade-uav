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
from cascade.topology_rules import evaluate_topology

# ==========================================
# 1. V2 模型定义（带梯度保护的双路 RF 融合）
# ==========================================
class TacticalEvidenceModelV2(nn.Module):
    def __init__(self, feature_dim=64):
        super().__init__()
        self.enc_a = EnhancedLightweightEncoder(1, feature_dim)
        self.enc_r = EnhancedLightweightEncoder(3, feature_dim)
        self.enc_c = EnhancedLightweightEncoder(3, feature_dim)

        self.head_a = nn.Linear(feature_dim, 1)
        self.head_r = nn.Linear(feature_dim, 1)
        self.head_c = nn.Linear(feature_dim, 1)
        self.head_ac = nn.Sequential(nn.Linear(feature_dim * 2, 64), nn.ReLU(), nn.Linear(64, 1))
        self.head_full = nn.Sequential(nn.Linear(feature_dim * 3, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, audio, rf, camera, rf_fusion=None, replaced_mask=None):
        fa = self.enc_a(audio)
        fr = self.enc_r(rf)
        fc = self.enc_c(camera)

        if rf_fusion is None:
            fr_f = fr
        else:
            fr_f = self.enc_r(rf_fusion)
            # 防止被替换成背景底噪的样本反向污染 RF 编码器权重
            if replaced_mask is not None and replaced_mask.any():
                fr_f = torch.where(replaced_mask.unsqueeze(1), fr_f.detach(), fr_f)

        la = self.head_a(fa).view(-1)
        lr = self.head_r(fr).view(-1)
        lc = self.head_c(fc).view(-1)
        lac = self.head_ac(torch.cat([fa, fc], dim=1)).view(-1)
        l_full = self.head_full(torch.cat([fa, fr_f, fc], dim=1)).view(-1)

        return {
            "logit_a": la,
            "logit_r": lr,
            "logit_c": lc,
            "logit_ac": lac,
            "logit_full": l_full,
            "prob_r_effective": torch.sigmoid(lr),
        }


def make_rf_for_fusion(rf, labels, q=0.3):
    """以概率 q 把无人机样本的 RF 替换为同批背景样本的 RF，并返回替换掩码"""
    out = rf.clone()
    replaced_mask = torch.zeros(len(labels), dtype=torch.bool, device=rf.device)
    dr = (labels == 1).nonzero(as_tuple=True)[0]
    bg = (labels == 0).nonzero(as_tuple=True)[0]
    if len(dr) == 0 or len(bg) == 0:
        return out, replaced_mask
    sel = dr[torch.rand(len(dr), device=rf.device) < q]
    if len(sel) > 0:
        src = bg[torch.randint(len(bg), (len(sel),), device=rf.device)]
        out[sel] = rf[src]
        replaced_mask[sel] = True
    return out, replaced_mask


# ==========================================
# 2. 训练集内层校准音频门限
# ==========================================
def calibrate_audio_threshold_on_train(train_samples, model, device, target_tpr=0.95):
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
    _, tpr, ths = roc_curve(labels, probs)
    valid_idx = np.where(tpr >= target_tpr)[0]
    return float(ths[valid_idx[0]]) if len(valid_idx) > 0 else 0.15


# ==========================================
# 3. 5 折全流程评估
# ==========================================
def run_v2_evaluation():
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_dir = os.environ.get("TRIDENT_DATASET_DIR", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Dataset"))

    # 快速张量自检
    dummy_m = TacticalEvidenceModelV2(64).to(device)
    d_a = torch.randn(4, 1, 128, 128, device=device)
    d_r = torch.randn(4, 3, 224, 224, device=device)
    d_c = torch.randn(4, 3, 224, 224, device=device)
    d_y = torch.tensor([1, 1, 0, 0], device=device)
    rf_f, r_mask = make_rf_for_fusion(d_r, d_y, q=0.5)
    d_out = dummy_m(d_a, d_r, d_c, rf_fusion=rf_f, replaced_mask=r_mask)
    assert d_out["logit_full"].shape == (4,), "V2 前向输出维度异常"
    print("✅ TacticalEvidenceModelV2 维度与前向自检通过。")

    train_loader, val_loader = get_dataloaders(base_dir, batch_size=16, num_workers=0)
    def extract_samples(loader):
        ds = loader.dataset
        return [ds.dataset.samples[i] for i in ds.indices] if isinstance(ds, Subset) else list(ds.samples)

    all_samples = extract_samples(train_loader) + extract_samples(val_loader)
    y = np.array([int(s['label']) for s in all_samples], dtype=int)
    groups = np.array([str(s['group']) for s in all_samples])

    sgkf = StratifiedGroupKFold(n_splits=5)
    topologies = ["T1", "T2", "T3", "T4"]
    results_norm = {t: [] for t in topologies}
    results_silent = {t: [] for t in topologies}

    print("=" * 105)
    print("🚀 启动 V2 抗堆叠泄漏统一拓扑评估 (5-Fold SGKF + q=0.3 底噪融合增强)")
    print("=" * 105)

    for fold, (train_idx, val_idx) in enumerate(sgkf.split(np.arange(len(all_samples)), y, groups)):
        train_sub = [all_samples[i] for i in train_idx]
        val_sub = [all_samples[i] for i in val_idx]

        t_loader = DataLoader(CascadeDroneDataset(train_sub, True, 0.0), batch_size=16, shuffle=True, num_workers=0)
        v_loader = DataLoader(CascadeDroneDataset(val_sub, False, 0.0), batch_size=16, shuffle=False, num_workers=0)

        model = TacticalEvidenceModelV2(feature_dim=64).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
        criterion = nn.BCEWithLogitsLoss()

        for _ in range(25):
            model.train()
            for audio, rf, camera, labels, _ in t_loader:
                audio, rf, camera = audio.to(device), rf.to(device), camera.to(device)
                labels = labels.to(device=device, dtype=torch.float32).view(-1)

                # 构造融合分支的随机背景 RF 替换
                rf_f, rep_mask = make_rf_for_fusion(rf, labels, q=0.3)
                out = model(audio, rf, camera, rf_fusion=rf_f, replaced_mask=rep_mask)

                loss = (criterion(out["logit_a"], labels) +
                        criterion(out["logit_r"], labels) +
                        criterion(out["logit_c"], labels) +
                        criterion(out["logit_ac"], labels) +
                        criterion(out["logit_full"], labels))
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

        th_a_cal = calibrate_audio_threshold_on_train(train_sub, model, device, target_tpr=0.95)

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

        # 验证集真实背景底噪替换
        bg_pool = R_t[neg_m]
        rng_fold = np.random.RandomState(42 + fold)
        bg_idx = torch.tensor(rng_fold.choice(len(bg_pool), size=len(Y_np), replace=True), device=device)
        R_silent = bg_pool[bg_idx]

        with torch.no_grad():
            out_n = model(A_t, R_t, C_t)
            # 静默测试：融合分支输入真实背景 RF 底噪
            out_s = model(A_t, R_t, C_t, rf_fusion=R_silent)

        pa = torch.sigmoid(out_n["logit_a"]).cpu().numpy()
        pr_n = out_n["prob_r_effective"].cpu().numpy()
        pac_n = torch.sigmoid(out_n["logit_ac"]).cpu().numpy()
        pfull_n = torch.sigmoid(out_n["logit_full"]).cpu().numpy()

        pac_s = torch.sigmoid(out_s["logit_ac"]).cpu().numpy()
        pfull_s = torch.sigmoid(out_s["logit_full"]).cpu().numpy()
        pr_s = np.zeros_like(pr_n)  # 静默无人机无射频发射

        for t in topologies:
            results_norm[t].append(evaluate_topology(t, Y_np, pa, pr_n, pac_n, pfull_n, th_a=th_a_cal, prior=0.05))
            results_silent[t].append(evaluate_topology(t, Y_np, pa, pr_s, pac_s, pfull_s, th_a=th_a_cal, prior=0.05))

        print(f"Fold {fold+1} 完成 | 校准 th_a: {th_a_cal:.3f} | T4 Normal Rec: {results_norm['T4'][-1]['recall']*100:5.1f}% | T4 Silent Rec: {results_silent['T4'][-1]['recall']*100:5.1f}%")

    print("\n" + "=" * 115)
    print("TABLE I (V2): 5-Fold Stratified Group CV Performance (Mean ± Std, ddof=1)")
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

        summary_data[t] = {"rec_n": r_n.mean(), "rec_s": r_s.mean(), "power": pw.mean()}
        print(f"{t:<10} | {r_n.mean():5.1f} ± {r_n.std(ddof=1):4.1f}    | "
              f"{r_s.mean():5.1f} ± {r_s.std(ddof=1):4.1f}    | "
              f"{sum(fps):>2d} / {sum(n_negs):<7d}    | "
              f"{fa_h.mean():5.1f} ± {fa_h.std(ddof=1):4.1f}   | "
              f"{pw.mean():6.1f} ± {pw.std(ddof=1):5.1f}    | "
              f"{lat.mean():5.1f} ± {lat.std(ddof=1):4.1f}")
    print("=" * 115)

    print("\n" + "=" * 90)
    print("TABLE II (V2): Effective Recall (%) Sensitivity to Radio-Silent UAV Prevalence (p)")
    print("=" * 90)
    p_levels = [0.0, 0.05, 0.10, 0.20, 0.30, 0.50]
    print(f"{'Topology':<10} | {'Exp Power (mW)':<16} | " + " | ".join([f"p={int(p*100):2d}%" for p in p_levels]))
    print("-" * 90)
    for t in topologies:
        rn, rs, pw = summary_data[t]["rec_n"], summary_data[t]["rec_s"], summary_data[t]["power"]
        row = " | ".join([f"{(1 - p) * rn + p * rs:5.1f}" for p in p_levels])
        print(f"{t:<10} | {pw:8.1f} mW        | {row}")
    print("=" * 90)

if __name__ == "__main__":
    run_v2_evaluation()