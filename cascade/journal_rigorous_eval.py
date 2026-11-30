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
from sklearn.metrics import roc_curve

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

warnings.filterwarnings("ignore", category=UserWarning)

from cascade.cascade_dataset import get_dataloaders, CascadeDroneDataset
from cascade.train import EnhancedLightweightEncoder
from cascade.topology_rules import PARAMS


# ==============================================================================
# 1. 强化版音频编码器：多尺度频带卷积 + SE注意力 + 多窗口时序聚合
# ==============================================================================
class SEBlock(nn.Module):
    def __init__(self, channels, reduction=4):
        super().__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, max(channels // reduction, 4)),
            nn.ReLU(inplace=True),
            nn.Linear(max(channels // reduction, 4), channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        w = self.fc(x).unsqueeze(-1).unsqueeze(-1)
        return x * w


class StrongAudioEncoder(nn.Module):
    def __init__(self, feature_dim=64):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=(5, 3), stride=2, padding=(2, 1), bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
        )
        self.block1 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
            SEBlock(64)
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.SiLU(inplace=True),
            SEBlock(128)
        )
        self.block3 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, stride=(2, 1), padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.SiLU(inplace=True),
            SEBlock(256)
        )
        self.proj = nn.Sequential(
            nn.Conv1d(512, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(128),
            nn.SiLU(inplace=True),
            nn.Conv1d(128, feature_dim, kernel_size=1)
        )

    def forward(self, x):
        if self.training:
            if torch.rand(1).item() < 0.5:
                f0 = torch.randint(0, 112, (1,)).item()
                x = x.clone()
                x[:, :, f0:f0 + 12, :] = 0.0
            if torch.rand(1).item() < 0.5:
                t0 = torch.randint(0, 112, (1,)).item()
                x = x.clone()
                x[:, :, :, t0:t0 + 12] = 0.0

        h = self.stem(x)
        h = self.block1(h)
        h = self.block2(h)
        h = self.block3(h)

        h_freq = torch.cat([h.mean(dim=2), h.amax(dim=2)], dim=1)
        h_seq = self.proj(h_freq)

        T_len = h_seq.shape[-1]
        win_size = max(T_len // 2, 1)
        stride = max((T_len - win_size) // 3, 1)
        win_feats = []
        for start in range(0, T_len - win_size + 1, stride):
            win_feats.append(h_seq[:, :, start:start + win_size].mean(dim=-1))
        win_stack = torch.stack(win_feats, dim=-1)
        k = min(2, win_stack.shape[-1])
        top_k_feat = torch.topk(win_stack, k=k, dim=-1).values.mean(dim=-1)
        return top_k_feat


# ==============================================================================
# 2. 统一证据融合模型 (集成 StrongAudioEncoder + V2 双路 RF 融合)
# ==============================================================================
class TacticalCascadeV3(nn.Module):
    def __init__(self, feature_dim=64):
        super().__init__()
        self.enc_a = StrongAudioEncoder(feature_dim)
        self.enc_r = EnhancedLightweightEncoder(3, feature_dim)
        self.enc_c = EnhancedLightweightEncoder(3, feature_dim)

        self.head_a = nn.Linear(feature_dim, 1)
        self.head_r = nn.Linear(feature_dim, 1)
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
        lac = self.head_ac(torch.cat([fa, fc], dim=1)).view(-1)
        lar = self.head_ar(torch.cat([fa, fr], dim=1)).view(-1)
        l_full = self.head_full(torch.cat([fa, fr_f, fc], dim=1)).view(-1)

        return {
            "la": la, "lr": lr, "lac": lac, "lar": lar, "l_full": l_full,
            "pr": torch.sigmoid(lr)
        }


def make_rf_for_fusion(rf, labels, q=0.35):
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
# 3. 修复 1：在 FPR <= max_fpr (35%) 的功耗预算硬约束下，最大化音频门 TPR
# ==============================================================================
def inner_oof_calibrate_audio_gate(train_sub, device, seed=42, max_fpr=0.35):
    y_tr = np.array([int(s['label']) for s in train_sub])
    g_tr = np.array([str(s['group']) for s in train_sub])
    inner_sgkf = StratifiedGroupKFold(n_splits=4)
    oof_pa, oof_y = [], []

    for in_idx, (itr, iva) in enumerate(inner_sgkf.split(np.arange(len(train_sub)), y_tr, g_tr)):
        torch.manual_seed(seed + in_idx * 10)
        t_ld = DataLoader(CascadeDroneDataset([train_sub[i] for i in itr], True, 0.0), batch_size=16, shuffle=True, num_workers=0)
        v_ld = DataLoader(CascadeDroneDataset([train_sub[i] for i in iva], False, 0.0), batch_size=16, shuffle=False, num_workers=0)

        enc = StrongAudioEncoder(64).to(device)
        head = nn.Linear(64, 1).to(device)
        opt = torch.optim.AdamW(list(enc.parameters()) + list(head.parameters()), lr=2e-3, weight_decay=1e-3)
        crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([1.5], device=device))

        for _ in range(22):
            enc.train(); head.train()
            for a, _, _, lbl, _ in t_ld:
                a, lbl = a.to(device), lbl.to(device).float().view(-1)
                loss = crit(head(enc(a)).view(-1), lbl)
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step()

        enc.eval(); head.eval()
        with torch.no_grad():
            for a, _, _, lbl, _ in v_ld:
                oof_pa.append(torch.sigmoid(head(enc(a.to(device))).view(-1)).cpu().numpy())
                oof_y.append(lbl.numpy())

    oof_pa = np.concatenate(oof_pa)
    oof_y = np.concatenate(oof_y).astype(int)
    fpr, tpr, ths = roc_curve(oof_y, oof_pa)

    # 省电预算优先：筛出满足 FPR <= max_fpr 的所有候选阈值，选 TPR 最大的点
    budget_ok = np.where(fpr <= max_fpr)[0]
    if len(budget_ok) > 0:
        max_tpr_in_budget = np.max(tpr[budget_ok])
        best_candidates = budget_ok[tpr[budget_ok] >= max_tpr_in_budget - 1e-6]
        best_i = best_candidates[0]
    else:
        best_i = np.argmax(tpr - fpr)

    chosen_th = float(np.clip(ths[best_i], 0.05, 0.90))
    return chosen_th, float(tpr[best_i]), float(fpr[best_i])


# ==============================================================================
# 4. 修复 2：平滑幂次温度缩放，消除静默分支 0.85 截断
# ==============================================================================
def compute_method_scores_and_power(method, pa, pr_n, pac_n, par_n, pfull_n,
                                    pr_s, pac_s, par_s, pfull_s, th_a, p_silent=0.20, prior=0.05, P=PARAMS):
    n = len(pa)
    pass_a = (pa >= th_a)

    if method == "AO-AR":
        score_n, score_s = par_n, par_s
        pw_n = np.full(n, P["P_audio"] + P["P_rf"])
        pw_s = pw_n.copy()

    elif method == "AO-Tri":
        score_n, score_s = pfull_n, pfull_s
        pw_n = np.full(n, P["P_audio"] + P["P_rf"] + P["P_camera"])
        pw_s = pw_n.copy()

    elif method == "T1":
        score_n = np.where(pass_a, pac_n, 0.0)
        score_s = np.where(pass_a, pac_s, 0.0)
        pw_n = P["P_audio"] + np.where(pass_a, P["P_camera"], 0.0)
        pw_s = pw_n.copy()

    elif method == "T2":
        rf_det_n = pass_a & (pr_n >= 0.50)
        rf_det_s = pass_a & (pr_s >= 0.50)
        score_n = np.where(rf_det_n, pfull_n, 0.0)
        score_s = np.where(rf_det_s, pfull_s, 0.0)
        pw_n = P["P_audio"] + np.where(pass_a, P["P_rf"], 0.0) + np.where(rf_det_n, P["P_camera"], 0.0)
        pw_s = P["P_audio"] + np.where(pass_a, P["P_rf"], 0.0) + np.where(rf_det_s, P["P_camera"], 0.0)

    elif method == "T3":
        gamma_n = np.where(pr_n >= 0.50, 0.65, 1.35)
        gamma_s = np.where(pr_s >= 0.50, 0.65, 1.35)
        score_n = np.where(pass_a, np.power(np.clip(pfull_n, 0.0, 1.0), gamma_n), 0.0)
        score_s = np.where(pass_a, np.power(np.clip(pfull_s, 0.0, 1.0), gamma_s), 0.0)
        pw_n = P["P_audio"] + np.where(pass_a, P["P_rf"] + P["P_camera"], 0.0)
        pw_s = pw_n.copy()

    elif method == "T4":
        fast_n = pass_a & (pr_n >= 0.85)
        fast_s = pass_a & (pr_s >= 0.85)
        gamma_n = np.where(pr_n >= 0.50, 0.65, 1.35)
        gamma_s = np.where(pr_s >= 0.50, 0.65, 1.35)
        cond_n = np.power(np.clip(pfull_n, 0.0, 1.0), gamma_n)
        cond_s = np.power(np.clip(pfull_s, 0.0, 1.0), gamma_s)

        score_n = np.where(~pass_a, 0.0, np.where(fast_n, pr_n, cond_n))
        score_s = np.where(~pass_a, 0.0, np.where(fast_s, pr_s, cond_s))

        pw_n = P["P_audio"] + np.where(pass_a, P["P_rf"], 0.0) + np.where(pass_a & (~fast_n), P["P_camera"], 0.0)
        pw_s = P["P_audio"] + np.where(pass_a, P["P_rf"], 0.0) + np.where(pass_a & (~fast_s), P["P_camera"], 0.0)

    else:
        raise ValueError(method)

    return score_n, score_s, pw_n, pw_s


def eval_at_target_fpr(y, score_n, score_s, pw_n, pw_s, target_fpr, p_silent=0.20, prior=0.05):
    pos, neg = (y == 1), (y == 0)
    neg_scores = score_n[neg]
    tau = np.quantile(neg_scores, 1.0 - target_fpr) if len(neg_scores) > 0 else 0.5
    tau = max(float(tau), 1e-5)

    rec_n = (score_n[pos] >= tau).mean()
    rec_s = (score_s[pos] >= tau).mean()
    actual_fpr = (score_n[neg] >= tau).mean()
    eff_rec = (1.0 - p_silent) * rec_n + p_silent * rec_s

    exp_pw_norm = (1.0 - prior) * pw_n[neg].mean() + prior * pw_n[pos].mean()
    exp_pw_sil = (1.0 - prior) * pw_s[neg].mean() + prior * pw_s[pos].mean()
    exp_pw = (1.0 - p_silent) * exp_pw_norm + p_silent * exp_pw_sil

    return {
        "tau": tau,
        "actual_fpr": actual_fpr,
        "rec_n": rec_n,
        "rec_s": rec_s,
        "eff_rec": eff_rec,
        "power": exp_pw,
        "alarm_n": (score_n >= tau),
        "alarm_s": (score_s >= tau),
    }


def session_bootstrap_paired_ci(sess_dict, fn_metric, n_boot=2000, seed=42):
    rng = np.random.RandomState(seed)
    sess_keys = sorted(list(sess_dict.keys()))
    n_s = len(sess_keys)
    vals = []
    for _ in range(n_boot):
        chosen = rng.choice(n_s, size=n_s, replace=True)
        sampled_sessions = [sess_dict[sess_keys[i]] for i in chosen]
        v = fn_metric(sampled_sessions)
        if not np.isnan(v):
            vals.append(v)
    return float(np.mean(vals)), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


# ==============================================================================
# 5. 主流程：3 种子 × 5 折交叉验证 (含实时训练进度)
# ==============================================================================
def run_rigorous_journal_eval():
    t_global_start = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_dir = os.environ.get("TRIDENT_DATASET_DIR", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Dataset"))

    train_loader, val_loader = get_dataloaders(base_dir, batch_size=16, num_workers=0)
    def extract_samples(loader):
        ds = loader.dataset
        return [ds.dataset.samples[i] for i in ds.indices] if isinstance(ds, Subset) else list(ds.samples)

    all_samples = extract_samples(train_loader) + extract_samples(val_loader)
    y_all = np.array([int(s['label']) for s in all_samples], dtype=int)
    groups_all = np.array([str(s['group']) for s in all_samples])

    seeds = [42, 1024, 2026]
    methods = ["AO-AR", "AO-Tri", "T1", "T2", "T3", "T4"]
    P_SILENT_DEFAULT = 0.20
    EPOCHS = 25

    fold_records = {sd: {f: {} for f in range(5)} for sd in seeds}
    audio_gate_stats = []

    print("=" * 115)
    print(f"🚀 启动多随机种子 ({seeds}) × 5 折组隔离严谨评估 | 设备: {device}")
    print("=" * 115)

    total_runs = len(seeds) * 5
    current_run = 0

    for sd_idx, sd in enumerate(seeds):
        torch.manual_seed(sd)
        np.random.seed(sd)
        sgkf = StratifiedGroupKFold(n_splits=5)

        for fold, (train_idx, val_idx) in enumerate(sgkf.split(np.arange(len(all_samples)), y_all, groups_all)):
            current_run += 1
            t_run_start = time.time()
            train_sub = [all_samples[i] for i in train_idx]
            val_sub = [all_samples[i] for i in val_idx]

            print(f"\n[{current_run:02d}/{total_runs:02d}] Seed {sd} | Fold {fold+1}/5 "
                  f"(Train={len(train_sub)}, Val={len(val_sub)})")
            print("  ├─ 阶段 1/3: 训练集内层 4 折 OOF 校准音频门限 (FPR <= 35%)...", end="", flush=True)
            th_a, in_tpr, in_fpr = inner_oof_calibrate_audio_gate(train_sub, device, seed=sd + fold, max_fpr=0.35)
            print(f" 完成! 选定 th_a={th_a:.3f} (内层 TPR={in_tpr*100:.1f}%, FPR={in_fpr*100:.1f}%)")

            t_loader = DataLoader(CascadeDroneDataset(train_sub, True, 0.0), batch_size=16, shuffle=True, num_workers=0)
            v_loader = DataLoader(CascadeDroneDataset(val_sub, False, 0.0), batch_size=16, shuffle=False, num_workers=0)

            model = TacticalCascadeV3(feature_dim=64).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-3)
            crit = nn.BCEWithLogitsLoss()

            print("  ├─ 阶段 2/3: 主网络训练进度: ", end="", flush=True)
            for ep in range(1, EPOCHS + 1):
                model.train()
                ep_loss = 0.0
                for a, r, c, lbl, _ in t_loader:
                    a, r, c = a.to(device), r.to(device), c.to(device)
                    lbl = lbl.to(device).float().view(-1)
                    rf_f, rep_mask = make_rf_for_fusion(r, lbl, q=0.35)
                    out = model(a, r, c, rf_fusion=rf_f, replaced_mask=rep_mask)
                    loss = (1.5 * crit(out["la"], lbl) + crit(out["lr"], lbl) +
                            crit(out["lac"], lbl) + crit(out["lar"], lbl) + crit(out["l_full"], lbl))
                    opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
                    ep_loss += loss.item()

                if ep % 5 == 0 or ep == EPOCHS:
                    print(f"[Ep {ep}/{EPOCHS} loss={ep_loss/len(t_loader):.3f}] ", end="", flush=True)
            print("")

            # 验证折盲推
            model.eval()
            all_a, all_r, all_c, all_y = [], [], [], []
            with torch.no_grad():
                for a, r, c, lbl, _ in v_loader:
                    all_a.append(a); all_r.append(r); all_c.append(c); all_y.append(lbl)

            A_t, R_t, C_t = torch.cat(all_a).to(device), torch.cat(all_r).to(device), torch.cat(all_c).to(device)
            Y_np = torch.cat(all_y).numpy().astype(int)
            pos_m, neg_m = (Y_np == 1), (Y_np == 0)
            val_sessions = [s['group'] for s in val_sub]

            bg_pool = R_t[neg_m]
            rng_f = np.random.RandomState(sd * 10 + fold)
            R_silent = bg_pool[torch.tensor(rng_f.choice(len(bg_pool), len(Y_np), replace=True), device=device)]

            with torch.no_grad():
                out_n = model(A_t, R_t, C_t)
                out_s = model(A_t, R_silent, C_t, rf_fusion=R_silent)

            pa = torch.sigmoid(out_n["la"]).cpu().numpy()
            pr_n = out_n["pr"].cpu().numpy()
            pac_n = torch.sigmoid(out_n["lac"]).cpu().numpy()
            par_n = torch.sigmoid(out_n["lar"]).cpu().numpy()
            pfull_n = torch.sigmoid(out_n["l_full"]).cpu().numpy()

            pac_s = torch.sigmoid(out_s["lac"]).cpu().numpy()
            par_s = torch.sigmoid(out_s["lar"]).cpu().numpy()
            pfull_s = torch.sigmoid(out_s["l_full"]).cpu().numpy()
            pr_s = np.zeros_like(pr_n)

            pass_a = (pa >= th_a)
            val_aud_tpr = pass_a[pos_m].mean() * 100
            val_aud_fpr = pass_a[neg_m].mean() * 100
            audio_gate_stats.append({
                "seed": sd, "fold": fold + 1, "th_a": th_a,
                "tpr": val_aud_tpr, "fpr": val_aud_fpr
            })

            for m in methods:
                sn, ss, pwn, pws = compute_method_scores_and_power(
                    m, pa, pr_n, pac_n, par_n, pfull_n, pr_s, pac_s, par_s, pfull_s, th_a, p_silent=P_SILENT_DEFAULT
                )
                res_1pct = eval_at_target_fpr(Y_np, sn, ss, pwn, pws, target_fpr=0.01, p_silent=P_SILENT_DEFAULT)
                res_2pct = eval_at_target_fpr(Y_np, sn, ss, pwn, pws, target_fpr=0.02, p_silent=P_SILENT_DEFAULT)
                fold_records[sd][fold][m] = {
                    "y": Y_np, "sn": sn, "ss": ss, "pwn": pwn, "pws": pws,
                    "fpr1": res_1pct, "fpr2": res_2pct, "sessions": val_sessions
                }

            t4_f1 = fold_records[sd][fold]["T4"]["fpr1"]
            elapsed = time.time() - t_run_start
            print(f"  └─ 阶段 3/3: 盲测完成 ({elapsed:.1f}s) | 音频门 Val TPR={val_aud_tpr:5.1f}%, FPR={val_aud_fpr:5.1f}% "
                  f"| T4@1%FPR: 有效召回={t4_f1['eff_rec']*100:5.1f}% (静默={t4_f1['rec_s']*100:5.1f}%), 功耗={t4_f1['power']:.0f}mW")

    print(f"\n✅ 全部 {total_runs} 轮训练与评估完成！总耗时: {time.time() - t_global_start:.1f} 秒")

    # ==============================================================================
    # 输出 1：强化版音频门跨种子统计
    # ==============================================================================
    print("\n" + "=" * 100)
    print("🎙️ [要求 3] 强化版音频门 (预算硬约束 FPR<=35% + 内层OOF校准) 跨种子表现")
    print("=" * 100)
    for f in range(5):
        f_rows = [r for r in audio_gate_stats if r["fold"] == f + 1]
        tprs = [r["tpr"] for r in f_rows]
        fprs = [r["fpr"] for r in f_rows]
        ths = [r["th_a"] for r in f_rows]
        print(f"Fold {f+1} | Avg th_a = {np.mean(ths):.3f} | 真实放行 TPR = {np.mean(tprs):5.1f}% ± {np.std(tprs, ddof=1):4.1f}% "
              f"| 背景放行 FPR = {np.mean(fprs):5.1f}% ± {np.std(fprs, ddof=1):4.1f}%")
    all_tprs = [r["tpr"] for r in audio_gate_stats]
    all_fprs = [r["fpr"] for r in audio_gate_stats]
    print("-" * 100)
    print(f"全局均值 (3 Seeds × 5 Folds) | 音频门 TPR = {np.mean(all_tprs):5.1f}% ± {np.std(all_tprs, ddof=1):4.1f}% "
          f"| 音频门 FPR = {np.mean(all_fprs):5.1f}% ± {np.std(all_fprs, ddof=1):4.1f}%")
    print("=" * 100)

    # ==============================================================================
    # 输出 2：等误报率 (FPR = 1% & 2%) 公平对比 + 逐折配对差 + Session Bootstrap CI
    # ==============================================================================
    for target_key, fpr_label in [("fpr1", "FPR = 1.0%"), ("fpr2", "FPR = 2.0%")]:
        print("\n" + "=" * 125)
        print(f"📊 [要求 1 & 2] 等误报率 ({fpr_label}, p_silent=20%) 绝对指标与逐折配对差 (Δ = T4 - Baseline, Session Bootstrap 95% CI)")
        print("=" * 125)
        print(f"{'Method':<10} | {'Normal Rec (%)':<15} | {'Silent Rec (%)':<15} | {'Eff Rec (%)':<14} | "
              f"{'Δ Eff Rec (T4 - M) [95% CI]':<28} | {'Exp Power (mW)':<15} | {'Δ Power (T4 - M)'}")
        print("-" * 125)

        for m in methods:
            rn_list, rs_list, eff_list, pw_list = [], [], [], []
            diff_eff_folds, diff_pw_folds = [], []
            sess_data = {}

            for sd in seeds:
                for f in range(5):
                    rec_m = fold_records[sd][f][m][target_key]
                    rec_t4 = fold_records[sd][f]["T4"][target_key]
                    y_f = fold_records[sd][f][m]["y"]
                    sess_f = fold_records[sd][f][m]["sessions"]

                    rn_list.append(rec_m["rec_n"] * 100)
                    rs_list.append(rec_m["rec_s"] * 100)
                    eff_list.append(rec_m["eff_rec"] * 100)
                    pw_list.append(rec_m["power"])

                    diff_eff_folds.append((rec_t4["eff_rec"] - rec_m["eff_rec"]) * 100)
                    diff_pw_folds.append(rec_t4["power"] - rec_m["power"])

                    for idx_s, s_name in enumerate(sess_f):
                        sess_data.setdefault(s_name, []).append({
                            "y": y_f[idx_s],
                            "m_n": rec_m["alarm_n"][idx_s], "m_s": rec_m["alarm_s"][idx_s],
                            "t4_n": rec_t4["alarm_n"][idx_s], "t4_s": rec_t4["alarm_s"][idx_s],
                        })

            if m == "T4":
                diff_str = "Reference (0.0)"
                dpw_str = "Reference (0.0)"
            else:
                def paired_eff_diff(sampled_sess_list):
                    pos_items = [it for s in sampled_sess_list for it in s if it["y"] == 1]
                    if len(pos_items) == 0:
                        return np.nan
                    m_eff = 0.8 * np.mean([it["m_n"] for it in pos_items]) + 0.2 * np.mean([it["m_s"] for it in pos_items])
                    t4_eff = 0.8 * np.mean([it["t4_n"] for it in pos_items]) + 0.2 * np.mean([it["t4_s"] for it in pos_items])
                    return (t4_eff - m_eff) * 100.0

                _, ci_lo, ci_hi = session_bootstrap_paired_ci(sess_data, paired_eff_diff)
                diff_str = f"{np.mean(diff_eff_folds):+5.1f}% [{ci_lo:+5.1f}, {ci_hi:+5.1f}]"
                dpw_str = f"{np.mean(diff_pw_folds):+6.1f} ± {np.std(diff_pw_folds, ddof=1):5.1f}"

            print(f"{m:<10} | {np.mean(rn_list):5.1f} ± {np.std(rn_list, ddof=1):4.1f}   | "
                  f"{np.mean(rs_list):5.1f} ± {np.std(rs_list, ddof=1):4.1f}   | "
                  f"{np.mean(eff_list):5.1f} ± {np.std(eff_list, ddof=1):4.1f}  | "
                  f"{diff_str:<28} | {np.mean(pw_list):6.1f} ± {np.std(pw_list, ddof=1):5.1f}   | {dpw_str}")
        print("=" * 125)

    # ==============================================================================
    # 输出 3：扫描决策阈值生成的 [平均功耗 vs 有效召回率] Pareto 权衡数据
    # ==============================================================================
    print("\n" + "=" * 105)
    print("📈 [要求 2] 扫描决策阈值生成的 [平均功耗 (mW) vs 有效召回率 (%)] Pareto 权衡数据 (p_silent=20%)")
    print("=" * 105)
    sweep_fprs = [0.005, 0.01, 0.02, 0.03, 0.05, 0.10]
    header = f"{'Target FPR':<12} | " + " | ".join([f"{m} (Rec% / mW)" for m in ["AO-AR", "AO-Tri", "T2", "T3", "T4"]])
    print(header)
    print("-" * 105)
    for tf in sweep_fprs:
        row_cells = []
        for m in ["AO-AR", "AO-Tri", "T2", "T3", "T4"]:
            recs, pws = [], []
            for sd in seeds:
                for f in range(5):
                    d = fold_records[sd][f][m]
                    r_pt = eval_at_target_fpr(d["y"], d["sn"], d["ss"], d["pwn"], d["pws"], target_fpr=tf, p_silent=P_SILENT_DEFAULT)
                    recs.append(r_pt["eff_rec"] * 100)
                    pws.append(r_pt["power"])
            row_cells.append(f"{np.mean(recs):4.1f}% / {np.mean(pws):4.0f}")
        print(f"{tf*100:5.1f}%       | " + " | ".join(row_cells))
    print("=" * 105)


if __name__ == "__main__":
    run_rigorous_journal_eval()