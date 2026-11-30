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
from cascade.topology_rules import evaluate_topology, PARAMS

# ==============================================================================
# 1. V2 模型与底噪增强
# ==============================================================================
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
        self.head_ar = nn.Sequential(nn.Linear(feature_dim * 2, 64), nn.ReLU(), nn.Linear(64, 1))
        self.head_full = nn.Sequential(nn.Linear(feature_dim * 3, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, audio, rf, camera, rf_fusion=None, replaced_mask=None):
        fa = self.enc_a(audio)
        fr = self.enc_r(rf)
        fc = self.enc_c(camera)

        if rf_fusion is None:
            fr_f = fr
        else:
            fr_f = self.enc_r(rf_fusion)
            if replaced_mask is not None and replaced_mask.any():
                fr_f = torch.where(replaced_mask.unsqueeze(1), fr_f.detach(), fr_f)

        la = self.head_a(fa).view(-1)
        lr = self.head_r(fr).view(-1)
        lc = self.head_c(fc).view(-1)
        lac = self.head_ac(torch.cat([fa, fc], dim=1)).view(-1)
        lar = self.head_ar(torch.cat([fa, fr], dim=1)).view(-1)
        l_full = self.head_full(torch.cat([fa, fr_f, fc], dim=1)).view(-1)

        return {
            "logit_a": la,
            "logit_r": lr,
            "logit_c": lc,
            "logit_ac": lac,
            "logit_ar": lar,
            "logit_full": l_full,
            "prob_r_effective": torch.sigmoid(lr),
        }


def make_rf_for_fusion(rf, labels, q=0.3):
    out = rf.clone()
    replaced_mask = torch.zeros(len(labels), dtype=torch.bool, device=rf.device)
    dr = (labels == 1).nonzero(as_tuple=True)[0]
    bg = (labels == 0).nonzero(as_tuple=True)[0]
    if len(dr) == 0 or len(bg) == 0 or q <= 0.0:
        return out, replaced_mask
    sel = dr[torch.rand(len(dr), device=rf.device) < q]
    if len(sel) > 0:
        src = bg[torch.randint(len(bg), (len(sel),), device=rf.device)]
        out[sel] = rf[src]
        replaced_mask[sel] = True
    return out, replaced_mask


# ==============================================================================
# 2. 常开基线评估规则 (与 topology_rules 同口径)
# ==============================================================================
def evaluate_always_on(mode, y, p_ar, p_full, prior=0.05, P=PARAMS):
    """
    Always-On 基线：传感器常开，无唤醒延迟，但整机持续处于高功耗稳态。
    - AO-AR: 音频 + RF 常开 (50 + 1500 = 1550 mW)
    - AO-Tri: 音频 + RF + 相机全常开 (50 + 1500 + 3500 = 5050 mW)
    """
    y = np.asarray(y).astype(int)
    pos, neg = (y == 1), (y == 0)

    if mode == "AO-AR":
        alarm = (p_ar >= 0.50)
        power_const = P["P_audio"] + P["P_rf"]
        lat_const = max(P["T_inf_a"], P["T_inf_r"])
    elif mode == "AO-Tri":
        alarm = (p_full >= 0.50)
        power_const = P["P_audio"] + P["P_rf"] + P["P_camera"]
        lat_const = max(P["T_inf_a"], P["T_inf_r"], P["T_inf_c"])
    else:
        raise ValueError(mode)

    fpr = alarm[neg].mean() if neg.any() else np.nan
    return {
        "recall": alarm[pos].mean() if pos.any() else np.nan,
        "fpr": fpr,
        "fp": int(alarm[neg].sum()),
        "n_neg": int(neg.sum()),
        "fa_per_hour": fpr * (1.0 - prior) * 3600.0 / P["WINDOW_SEC"],
        "power_expected": power_const,
        "latency_detected": lat_const if (pos & alarm).any() else np.nan,
    }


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


# ==============================================================================
# 3. 完整评估主循环 (支持 q 扫描)
# ==============================================================================
def run_comprehensive_v2():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_dir = os.environ.get("TRIDENT_DATASET_DIR", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Dataset"))

    train_loader, val_loader = get_dataloaders(base_dir, batch_size=16, num_workers=0)
    def extract_samples(loader):
        ds = loader.dataset
        return [ds.dataset.samples[i] for i in ds.indices] if isinstance(ds, Subset) else list(ds.samples)

    all_samples = extract_samples(train_loader) + extract_samples(val_loader)
    y = np.array([int(s['label']) for s in all_samples], dtype=int)
    groups = np.array([str(s['group']) for s in all_samples])

    q_values = [0.0, 0.15, 0.30, 0.50]
    q_summary = {}

    for q in q_values:
        torch.manual_seed(42)
        np.random.seed(42)
        sgkf = StratifiedGroupKFold(n_splits=5)

        all_methods = ["AO-AR", "AO-Tri", "T1", "T2", "T3", "T4"]
        res_norm = {m: [] for m in all_methods}
        res_silent = {m: [] for m in all_methods}
        rf_sens_diffs = []  # 记录无人机样本上 p_full(真实RF) - p_full(底噪RF)

        if q == 0.30:
            print("\n" + "=" * 105)
            print("🔍 [要求 1] 逐折音频门 (Audio Gate) 真实表现明细 (q = 0.30)")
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

                    rf_f, rep_mask = make_rf_for_fusion(rf, labels, q=q)
                    out = model(audio, rf, camera, rf_fusion=rf_f, replaced_mask=rep_mask)

                    loss = (criterion(out["logit_a"], labels) +
                            criterion(out["logit_r"], labels) +
                            criterion(out["logit_c"], labels) +
                            criterion(out["logit_ac"], labels) +
                            criterion(out["logit_ar"], labels) +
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
            pos_m, neg_m = (Y_np == 1), (Y_np == 0)

            # 真实背景底噪池
            bg_pool = R_t[neg_m]
            rng_fold = np.random.RandomState(42 + fold)
            bg_idx = torch.tensor(rng_fold.choice(len(bg_pool), size=len(Y_np), replace=True), device=device)
            R_silent = bg_pool[bg_idx]

            with torch.no_grad():
                out_n = model(A_t, R_t, C_t)
                out_s = model(A_t, R_silent, C_t, rf_fusion=R_silent)

            pa = torch.sigmoid(out_n["logit_a"]).cpu().numpy()
            pr_n = out_n["prob_r_effective"].cpu().numpy()
            pac_n = torch.sigmoid(out_n["logit_ac"]).cpu().numpy()
            par_n = torch.sigmoid(out_n["logit_ar"]).cpu().numpy()
            pfull_n = torch.sigmoid(out_n["logit_full"]).cpu().numpy()

            pac_s = torch.sigmoid(out_s["logit_ac"]).cpu().numpy()
            par_s = torch.sigmoid(out_s["logit_ar"]).cpu().numpy()
            pfull_s = torch.sigmoid(out_s["logit_full"]).cpu().numpy()
            pr_s = np.zeros_like(pr_n)

            # [要求 1] 打印各折音频门真实放行率 (仅在主配置 q=0.30 打印详细明细)
            if q == 0.30:
                pass_a = (pa >= th_a_cal)
                aud_tpr = pass_a[pos_m].mean() * 100
                aud_fpr = pass_a[neg_m].mean() * 100
                exp_pass = (0.05 * pass_a[pos_m].mean() + 0.95 * pass_a[neg_m].mean()) * 100
                print(f"Fold {fold+1} | 校准 th_a = {th_a_cal:.3f} | 无人机放行率(TPR) = {aud_tpr:5.1f}% "
                      f"({pass_a[pos_m].sum()}/{pos_m.sum()}) | 背景误放行率(FPR) = {aud_fpr:5.1f}% "
                      f"({pass_a[neg_m].sum()}/{neg_m.sum()}) | 5%先验综合唤醒率 = {exp_pass:5.1f}%")

            # [要求 3] 记录 RF 敏感性差异 (无人机样本上真实 RF vs 底噪 RF 的融合分数差)
            rf_sens_diffs.append((pfull_n[pos_m] - pfull_s[pos_m]).mean())

            # [要求 2] 评估常开基线
            res_norm["AO-AR"].append(evaluate_always_on("AO-AR", Y_np, par_n, pfull_n, prior=0.05))
            res_silent["AO-AR"].append(evaluate_always_on("AO-AR", Y_np, par_s, pfull_s, prior=0.05))
            res_norm["AO-Tri"].append(evaluate_always_on("AO-Tri", Y_np, par_n, pfull_n, prior=0.05))
            res_silent["AO-Tri"].append(evaluate_always_on("AO-Tri", Y_np, par_s, pfull_s, prior=0.05))

            # 评估级联拓扑 T1~T4
            for t in ["T1", "T2", "T3", "T4"]:
                res_norm[t].append(evaluate_topology(t, Y_np, pa, pr_n, pac_n, pfull_n, th_a=th_a_cal, prior=0.05))
                res_silent[t].append(evaluate_topology(t, Y_np, pa, pr_s, pac_s, pfull_s, th_a=th_a_cal, prior=0.05))

        q_summary[q] = {
            "norm": res_norm,
            "silent": res_silent,
            "rf_diff": np.array(rf_sens_diffs)
        }

    # ==========================================================================
    # 输出要求 2：含常开基线的完整对比表 (以 q=0.30 为主配置)
    # ==========================================================================
    main_res = q_summary[0.30]
    print("\n" + "=" * 120)
    print("📊 [要求 2] 级联拓扑 vs 常开基线 (Always-On) 同平台全指标对比 (q = 0.30, Mean ± Std, ddof=1)")
    print("=" * 120)
    print(f"{'Architecture':<14} | {'Normal Rec (%)':<16} | {'Silent Rec (%)':<16} | {'Observed FP/N':<15} | {'FA / Hour':<14} | {'Exp Power (mW)':<16} | {'Alarm Lat (ms)'}")
    print("-" * 120)

    for m in ["AO-AR", "AO-Tri", "T1", "T2", "T3", "T4"]:
        rn = np.array([r["recall"] for r in main_res["norm"][m]]) * 100
        rs = np.array([r["recall"] for r in main_res["silent"][m]]) * 100
        fps = sum(r["fp"] for r in main_res["norm"][m])
        n_negs = sum(r["n_neg"] for r in main_res["norm"][m])
        fa_h = np.array([r["fa_per_hour"] for r in main_res["norm"][m]])
        pw = np.array([r["power_expected"] for r in main_res["norm"][m]])
        lat = np.array([r["latency_detected"] for r in main_res["norm"][m]])

        print(f"{m:<14} | {rn.mean():5.1f} ± {rn.std(ddof=1):4.1f}    | "
              f"{rs.mean():5.1f} ± {rs.std(ddof=1):4.1f}    | "
              f"{fps:>2d} / {n_negs:<7d}    | "
              f"{fa_h.mean():5.1f} ± {fa_h.std(ddof=1):4.1f}   | "
              f"{pw.mean():6.1f} ± {pw.std(ddof=1):5.1f}    | "
              f"{lat.mean():5.1f} ± {lat.std(ddof=1):4.1f}")
    print("=" * 120)

    # ==========================================================================
    # 输出要求 3：RF 敏感性检查与训练替换比例 q 的消融扫描
    # ==========================================================================
    print("\n" + "=" * 115)
    print("🔬 [要求 3] RF 敏感性检查 (Δp_full = p_real_RF - p_noise_RF) 与底噪注入比例 q 扫描")
    print("=" * 115)
    print(f"{'Train q':<10} | {'RF Sens Δp_full':<18} | {'AO-Tri Norm/Sil':<18} | {'T3 Norm/Sil (%)':<18} | {'T4 Norm/Sil (%)':<18} | {'T4 FPR (%)'}")
    print("-" * 115)
    for q in q_values:
        d = q_summary[q]
        diff_arr = d["rf_diff"]
        ao_n = np.mean([r["recall"] for r in d["norm"]["AO-Tri"]]) * 100
        ao_s = np.mean([r["recall"] for r in d["silent"]["AO-Tri"]]) * 100
        t3_n = np.mean([r["recall"] for r in d["norm"]["T3"]]) * 100
        t3_s = np.mean([r["recall"] for r in d["silent"]["T3"]]) * 100
        t4_n = np.mean([r["recall"] for r in d["norm"]["T4"]]) * 100
        t4_s = np.mean([r["recall"] for r in d["silent"]["T4"]]) * 100
        t4_fpr = np.mean([r["fpr"] for r in d["norm"]["T4"]]) * 100

        print(f"q = {q:<6.2f} | {diff_arr.mean():+6.4f} ± {diff_arr.std(ddof=1):.4f}   | "
              f"{ao_n:5.1f}% / {ao_s:5.1f}%    | "
              f"{t3_n:5.1f}% / {t3_s:5.1f}%    | "
              f"{t4_n:5.1f}% / {t4_s:5.1f}%    | "
              f"{t4_fpr:5.1f}%")
    print("=" * 115)

if __name__ == "__main__":
    run_comprehensive_v2()