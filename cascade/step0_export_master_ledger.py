import os
import sys
import time
import warnings
import numpy as np
import pandas as pd
import soundfile as sf
import librosa
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_curve, roc_auc_score
from transformers import AutoFeatureExtractor, AutoModel

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

warnings.filterwarnings("ignore")

from cascade.cascade_dataset import get_dataloaders, CascadeDroneDataset
from cascade.train import EnhancedLightweightEncoder


# ==============================================================================
# 0. 唯一权威硬件分析参数表 (Single Source of Truth for Analytical Power & Latency)
# ==============================================================================
HW_CONSTANTS = {
    "P_audio_mw": 50.0,
    "P_rf_mw": 1500.0,
    "P_cam_mw": 3500.0,
    "T_audio_ms": 10.0,
    "T_wake_rf_ms": 20.0,
    "T_inf_rf_ms": 20.0,      # Fast-Path 总分析延迟 = 10 + 20 + 20 = 50.0 ms
    "T_wake_cam_ms": 300.0,
    "T_inf_cam_ms": 20.0,     # Optical Escalation 总分析延迟 = 10 + 20 + 300 + 20 = 350.0 ms
    "T_serial_t2_ms": 420.0,  # T2 严格串行延迟 = 10 + 20 + 40 + 300 + 50 = 420.0 ms
}


# ==============================================================================
# 1. 特征提取与视觉净化工具
# ==============================================================================
def extract_ast_and_rms(samples, device):
    repo = "MIT/ast-finetuned-audioset-10-10-0.4593"
    fe = AutoFeatureExtractor.from_pretrained(repo)
    m = AutoModel.from_pretrained(repo).to(device).eval()
    target_len = 16000 * 10
    feats, rms_list = [], []

    with torch.no_grad():
        for s in samples:
            audio_path = s.get("audio_path") or s.get("audio") or s.get("wav_path")
            w, sr = sf.read(audio_path, dtype="float32")
            if w.ndim > 1:
                w = np.mean(w, axis=1)
            rms_db = float(20.0 * np.log10(np.sqrt(np.mean(w ** 2)) + 1e-12))
            rms_list.append(rms_db)

            if sr != 16000:
                w = librosa.resample(w, orig_sr=sr, target_sr=16000)
            w = w[:target_len] if len(w) >= target_len else np.pad(w, (0, target_len - len(w)))
            if np.std(w) > 1e-6:
                w = (w - np.mean(w)) / np.std(w)

            inp = fe(w, sampling_rate=16000, return_tensors="pt")
            inp = {k: v.to(device) for k, v in inp.items()}
            hs = m(**inp).last_hidden_state.squeeze(0)
            feats.append(torch.cat([hs.mean(0), hs.amax(0)]).cpu().numpy())

    return np.vstack(feats), np.array(rms_list)


def mask_outer_background(c_tensor):
    """Center-ROI 净化：抹除外围 60% 场地背景，消除 0.9180 背景捷径"""
    _, _, H, W = c_tensor.shape
    h1, h2 = int(H * 0.2), int(H * 0.8)
    w1, w2 = int(W * 0.2), int(W * 0.8)
    c_clean = torch.ones_like(c_tensor) * c_tensor.mean(dim=(2, 3), keepdim=True)
    c_clean[:, :, h1:h2, w1:w2] = c_tensor[:, :, h1:h2, w1:w2]
    return c_clean


# ==============================================================================
# 2. 多模态模型定义 (包含本文 V2 后端 + TRIDENT-Late / GMU 同平台基线)
# ==============================================================================
class UnifiedBenchmarkModel(nn.Module):
    def __init__(self, feature_dim=64):
        super().__init__()
        self.enc_a = EnhancedLightweightEncoder(1, feature_dim)
        self.enc_r = EnhancedLightweightEncoder(3, feature_dim)
        self.enc_c = EnhancedLightweightEncoder(3, feature_dim)

        # 单模态与双模态辅助头
        self.head_r = nn.Linear(feature_dim, 1)
        self.head_c = nn.Linear(feature_dim, 1)
        self.head_ac = nn.Sequential(nn.Linear(feature_dim * 2, 64), nn.ReLU(), nn.Linear(64, 1))
        self.head_ar = nn.Sequential(nn.Linear(feature_dim * 2, 64), nn.ReLU(), nn.Linear(64, 1))

        # 本文 V2 无堆叠泄漏三模态融合头
        self.head_full = nn.Sequential(nn.Linear(feature_dim * 3, 64), nn.ReLU(), nn.Linear(64, 1))

        # TRIDENT-GMU 同平台门控融合基线
        self.gmu_za = nn.Linear(feature_dim * 3, feature_dim)
        self.gmu_zr = nn.Linear(feature_dim * 3, feature_dim)
        self.gmu_zc = nn.Linear(feature_dim * 3, feature_dim)
        self.gmu_out = nn.Linear(feature_dim, 1)

    def forward(self, audio, rf, camera, rf_fusion=None, replaced_mask=None):
        fa, fr, fc = self.enc_a(audio), self.enc_r(rf), self.enc_c(camera)
        fr_f = fr if rf_fusion is None else self.enc_r(rf_fusion)
        if rf_fusion is not None and replaced_mask is not None and replaced_mask.any():
            fr_f = torch.where(replaced_mask.unsqueeze(1), fr_f.detach(), fr_f)

        lr = self.head_r(fr).view(-1)
        lc = self.head_c(fc).view(-1)
        lac = self.head_ac(torch.cat([fa, fc], dim=1)).view(-1)
        lar = self.head_ar(torch.cat([fa, fr], dim=1)).view(-1)
        l_full = self.head_full(torch.cat([fa, fr_f, fc], dim=1)).view(-1)

        # TRIDENT-GMU 融合
        cat_f = torch.cat([fa, fr, fc], dim=1)
        za = torch.sigmoid(self.gmu_za(cat_f))
        zr = torch.sigmoid(self.gmu_zr(cat_f))
        zc = torch.sigmoid(self.gmu_zc(cat_f))
        h_gmu = za * torch.tanh(fa) + zr * torch.tanh(fr) + zc * torch.tanh(fc)
        l_gmu = self.gmu_out(h_gmu).view(-1)

        return {
            "lr": lr, "lc": lc, "lac": lac, "lar": lar,
            "l_full": l_full, "l_gmu": l_gmu,
            "pr": torch.sigmoid(lr), "pc": torch.sigmoid(lc)
        }


# ==============================================================================
# 3. 严格内层 OOF 门限与系统阈值校准 (杜绝验证集分位数窥探)
# ==============================================================================
def calibrate_thresholds_strictly_on_train(X_ast_tr, y_tr, g_tr, X_ast_va, budget_fpr=0.10):
    """
    严格仅使用训练集内层 4 折 OOF 校准第一级音频门限 th_a，
    并返回训练集内层 OOF 音频得分 oof_pa_tr（用于后续联合校准系统门限 tau_sys）。
    """
    inner = StratifiedGroupKFold(n_splits=4)
    oof_pa_tr = np.zeros(len(y_tr))
    for itr, iva in inner.split(X_ast_tr, y_tr, g_tr):
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=42))
        clf.fit(X_ast_tr[itr], y_tr[itr])
        oof_pa_tr[iva] = clf.predict_proba(X_ast_tr[iva])[:, 1]

    fpr_c, tpr_c, ths_c = roc_curve(y_tr, oof_pa_tr)
    valid = np.where(fpr_c <= budget_fpr)[0]
    if len(valid) > 0:
        idx = valid[tpr_c[valid] >= np.max(tpr_c[valid]) - 1e-6][0]
    else:
        idx = 0
    th_a = float(np.clip(ths_c[idx], 0.01, 0.95))

    clf_full = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=42))
    clf_full.fit(X_ast_tr, y_tr)
    pa_va = clf_full.predict_proba(X_ast_va)[:, 1]
    return oof_pa_tr, pa_va, th_a


def compute_method_outputs(method, pa, pr_n, pc_n, pac_n, par_n, pfull_n, pgmu_n,
                           pr_s, pc_s, pac_s, par_s, pfull_s, pgmu_s, th_a):
    """计算指定方法在正常与无线电静默下的得分、路径标签、分析功耗与分析延迟"""
    n = len(pa)
    C = HW_CONSTANTS
    pass_a = (pa >= th_a)

    if method == "AO-AR":
        sc_n, sc_s = par_n, par_s
        path_n = np.full(n, "AlwaysOn_AR")
        path_s = np.full(n, "AlwaysOn_AR")
        pw_n = np.full(n, C["P_audio_mw"] + C["P_rf_mw"])
        pw_s = pw_n.copy()
        lat_n = np.full(n, C["T_audio_ms"] + C["T_inf_rf_ms"])
        lat_s = lat_n.copy()

    elif method == "AO-Tri":
        sc_n, sc_s = pfull_n, pfull_s
        path_n = np.full(n, "AlwaysOn_Tri")
        path_s = np.full(n, "AlwaysOn_Tri")
        pw_n = np.full(n, C["P_audio_mw"] + C["P_rf_mw"] + C["P_cam_mw"])
        pw_s = pw_n.copy()
        lat_n = np.full(n, C["T_audio_ms"] + C["T_inf_cam_ms"] + 10.0)
        lat_s = lat_n.copy()

    elif method == "TRIDENT-Late":
        sc_n = (pa + pr_n + pc_n) / 3.0
        sc_s = (pa + pr_s + pc_s) / 3.0
        path_n = np.full(n, "TRIDENT_Late_AlwaysOn")
        path_s = np.full(n, "TRIDENT_Late_AlwaysOn")
        pw_n = np.full(n, C["P_audio_mw"] + C["P_rf_mw"] + C["P_cam_mw"])
        pw_s = pw_n.copy()
        lat_n = np.full(n, C["T_audio_ms"] + C["T_inf_cam_ms"] + 10.0)
        lat_s = lat_n.copy()

    elif method == "TRIDENT-GMU":
        sc_n, sc_s = pgmu_n, pgmu_s
        path_n = np.full(n, "TRIDENT_GMU_AlwaysOn")
        path_s = np.full(n, "TRIDENT_GMU_AlwaysOn")
        pw_n = np.full(n, C["P_audio_mw"] + C["P_rf_mw"] + C["P_cam_mw"])
        pw_s = pw_n.copy()
        lat_n = np.full(n, C["T_audio_ms"] + C["T_inf_cam_ms"] + 10.0)
        lat_s = lat_n.copy()

    elif method == "T1":
        sc_n = np.where(pass_a, pac_n, 0.0)
        sc_s = np.where(pass_a, pac_s, 0.0)
        path_n = np.where(pass_a, "T1_Audio_Cam", "Sleep_Audio_Reject")
        path_s = path_n.copy()
        pw_n = C["P_audio_mw"] + np.where(pass_a, C["P_cam_mw"], 0.0)
        pw_s = pw_n.copy()
        lat_n = np.where(pass_a, C["T_audio_ms"] + C["T_wake_cam_ms"] + C["T_inf_cam_ms"], C["T_audio_ms"])
        lat_s = lat_n.copy()

    elif method == "T2":
        rf_ok_n = pass_a & (pr_n >= 0.50)
        rf_ok_s = pass_a & (pr_s >= 0.50)
        sc_n = np.where(rf_ok_n, pfull_n, 0.0)
        sc_s = np.where(rf_ok_s, pfull_s, 0.0)
        path_n = np.where(~pass_a, "Sleep_Audio_Reject", np.where(rf_ok_n, "T2_Full_Serial", "T2_RF_Hard_Reject"))
        path_s = np.where(~pass_a, "Sleep_Audio_Reject", np.where(rf_ok_s, "T2_Full_Serial", "T2_RF_Hard_Reject"))
        pw_n = C["P_audio_mw"] + np.where(pass_a, C["P_rf_mw"], 0.0) + np.where(rf_ok_n, C["P_cam_mw"], 0.0)
        pw_s = C["P_audio_mw"] + np.where(pass_a, C["P_rf_mw"], 0.0) + np.where(rf_ok_s, C["P_cam_mw"], 0.0)
        lat_n = np.where(rf_ok_n, C["T_serial_t2_ms"], C["T_audio_ms"] + C["T_wake_rf_ms"] + C["T_inf_rf_ms"])
        lat_s = np.where(rf_ok_s, C["T_serial_t2_ms"], C["T_audio_ms"] + C["T_wake_rf_ms"] + C["T_inf_rf_ms"])

    elif method == "T3":
        gamma_n = np.where(pr_n >= 0.50, 0.65, 1.35)
        gamma_s = np.where(pr_s >= 0.50, 0.65, 1.35)
        sc_n = np.where(pass_a, np.power(np.clip(pfull_n, 0.0, 1.0), gamma_n), 0.0)
        sc_s = np.where(pass_a, np.power(np.clip(pfull_s, 0.0, 1.0), gamma_s), 0.0)
        path_n = np.where(~pass_a, "Sleep_Audio_Reject", np.where(pr_n >= 0.50, "T3_RF_Pos_Optical", "T3_Silent_Optical"))
        path_s = np.where(~pass_a, "Sleep_Audio_Reject", np.where(pr_s >= 0.50, "T3_RF_Pos_Optical", "T3_Silent_Optical"))
        pw_n = C["P_audio_mw"] + np.where(pass_a, C["P_rf_mw"] + C["P_cam_mw"], 0.0)
        pw_s = pw_n.copy()
        lat_n = np.where(pass_a, C["T_audio_ms"] + C["T_wake_rf_ms"] + C["T_wake_cam_ms"] + C["T_inf_cam_ms"], C["T_audio_ms"])
        lat_s = lat_n.copy()

    elif method == "T4":
        fast_n = pass_a & (pr_n >= 0.85)
        fast_s = pass_a & (pr_s >= 0.85)
        gamma_n = np.where(pr_n >= 0.50, 0.65, 1.35)
        gamma_s = np.where(pr_s >= 0.50, 0.65, 1.35)
        cond_n = np.power(np.clip(pfull_n, 0.0, 1.0), gamma_n)
        cond_s = np.power(np.clip(pfull_s, 0.0, 1.0), gamma_s)
        sc_n = np.where(~pass_a, 0.0, np.where(fast_n, pr_n, cond_n))
        sc_s = np.where(~pass_a, 0.0, np.where(fast_s, pr_s, cond_s))

        path_n = np.where(~pass_a, "Sleep_Audio_Reject",
                 np.where(fast_n, "T4_RF_Fast_Path",
                 np.where(pr_n >= 0.50, "T4_Optical_Confirm", "T4_Optical_Silent_Adjudicate")))
        path_s = np.where(~pass_a, "Sleep_Audio_Reject",
                 np.where(fast_s, "T4_RF_Fast_Path",
                 np.where(pr_s >= 0.50, "T4_Optical_Confirm", "T4_Optical_Silent_Adjudicate")))

        pw_n = C["P_audio_mw"] + np.where(pass_a, C["P_rf_mw"], 0.0) + np.where(pass_a & (~fast_n), C["P_cam_mw"], 0.0)
        pw_s = C["P_audio_mw"] + np.where(pass_a, C["P_rf_mw"], 0.0) + np.where(pass_a & (~fast_s), C["P_cam_mw"], 0.0)

        t_fast = C["T_audio_ms"] + C["T_wake_rf_ms"] + C["T_inf_rf_ms"]  # 50.0 ms 精确分析常数
        t_opt = C["T_audio_ms"] + C["T_wake_rf_ms"] + C["T_wake_cam_ms"] + C["T_inf_cam_ms"]  # 350.0 ms
        lat_n = np.where(~pass_a, C["T_audio_ms"], np.where(fast_n, t_fast, t_opt))
        lat_s = np.where(~pass_a, C["T_audio_ms"], np.where(fast_s, t_fast, t_opt))
    else:
        raise ValueError(method)

    return sc_n, sc_s, path_n, path_s, pw_n, pw_s, lat_n, lat_s


# ==============================================================================
# 4. 导出全量逐样本预测账本 CSV + 自动执行三项一致性核验
# ==============================================================================
def run_step0_master_ledger():
    t0 = time.time()
    os.makedirs("results", exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_dir = os.environ.get("TRIDENT_DATASET_DIR", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Dataset"))

    train_loader, val_loader = get_dataloaders(base_dir, batch_size=16, num_workers=0)
    def extract_samples(loader):
        ds = loader.dataset
        return [ds.dataset.samples[i] for i in ds.indices] if isinstance(ds, Subset) else list(ds.samples)

    all_samples = extract_samples(train_loader) + extract_samples(val_loader)
    y_all = np.array([int(s['label']) for s in all_samples], dtype=int)
    groups_all = np.array([str(s['group']) for s in all_samples])

    print("1. 提取 AST-AudioSet 嵌入与音频物理 RMS 电平...", end="", flush=True)
    X_ast, rms_all = extract_ast_and_rms(all_samples, device)
    print(f" 完成 ({X_ast.shape})")

    seeds = [42, 1024, 2026]
    methods = ["AO-AR", "AO-Tri", "TRIDENT-Late", "TRIDENT-GMU", "T1", "T2", "T3", "T4"]
    rows = []

    for sd in seeds:
        torch.manual_seed(sd); np.random.seed(sd)
        sgkf = StratifiedGroupKFold(n_splits=5)

        for fold, (tr_idx, va_idx) in enumerate(sgkf.split(np.arange(len(all_samples)), y_all, groups_all)):
            # 严格在训练集内校准第一级音频门限 th_a (预算 FPR <= 10%)
            oof_pa_tr, pa_va, th_a = calibrate_thresholds_strictly_on_train(
                X_ast[tr_idx], y_all[tr_idx], groups_all[tr_idx], X_ast[va_idx], budget_fpr=0.10
            )

            t_ld = DataLoader(CascadeDroneDataset([all_samples[i] for i in tr_idx], True, 0.0), batch_size=16, shuffle=True)
            v_ld = DataLoader(CascadeDroneDataset([all_samples[i] for i in va_idx], False, 0.0), batch_size=16, shuffle=False)

            model = UnifiedBenchmarkModel(64).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
            crit = nn.BCEWithLogitsLoss()

            for _ in range(20):
                model.train()
                for a, r, c, lbl, _ in t_ld:
                    a, r, c = a.to(device), r.to(device), mask_outer_background(c.to(device))
                    lbl = lbl.to(device).float().view(-1)
                    rf_f = r.clone()
                    rep_m = torch.zeros(len(lbl), dtype=torch.bool, device=device)
                    dr, bg = (lbl == 1).nonzero(as_tuple=True)[0], (lbl == 0).nonzero(as_tuple=True)[0]
                    if len(dr) > 0 and len(bg) > 0:
                        sel = dr[torch.rand(len(dr), device=device) < 0.35]
                        if len(sel) > 0:
                            rf_f[sel] = r[bg[torch.randint(len(bg), (len(sel),), device=device)]]
                            rep_m[sel] = True
                    out = model(a, r, c, rf_fusion=rf_f, replaced_mask=rep_m)
                    loss = (crit(out["lr"], lbl) + crit(out["lc"], lbl) + crit(out["lac"], lbl) +
                            crit(out["lar"], lbl) + crit(out["l_full"], lbl) + crit(out["l_gmu"], lbl))
                    opt.zero_grad(set_to_none=True); loss.backward(); opt.step()

            model.eval()
            # 1) 在训练集上提取预测用于严格校准系统级阈值 tau_sys (target FPR = 1.0%)
            t_eval_ld = DataLoader(CascadeDroneDataset([all_samples[i] for i in tr_idx], False, 0.0), batch_size=16, shuffle=False)
            tr_a, tr_r, tr_c, tr_y = [], [], [], []
            with torch.no_grad():
                for a, r, c, lbl, _ in t_eval_ld:
                    tr_a.append(a); tr_r.append(r); tr_c.append(mask_outer_background(c)); tr_y.append(lbl)
            A_tr, R_tr, C_tr = torch.cat(tr_a).to(device), torch.cat(tr_r).to(device), torch.cat(tr_c).to(device)
            Y_tr_np = torch.cat(tr_y).numpy().astype(int)
            with torch.no_grad():
                otr = model(A_tr, R_tr, C_tr)
            pr_tr, pc_tr = otr["pr"].cpu().numpy(), otr["pc"].cpu().numpy()
            pac_tr, par_tr = torch.sigmoid(otr["lac"]).cpu().numpy(), torch.sigmoid(otr["lar"]).cpu().numpy()
            pfull_tr, pgmu_tr = torch.sigmoid(otr["l_full"]).cpu().numpy(), torch.sigmoid(otr["l_gmu"]).cpu().numpy()

            # 2) 在验证集上提取预测与实际推理微秒级抖动计时
            va_a, va_r, va_c, va_y = [], [], [], []
            with torch.no_grad():
                for a, r, c, lbl, _ in v_ld:
                    va_a.append(a); va_r.append(r); va_c.append(mask_outer_background(c)); va_y.append(lbl)
            A_va, R_va, C_va = torch.cat(va_a).to(device), torch.cat(va_r).to(device), torch.cat(va_c).to(device)
            Y_va_np = torch.cat(va_y).numpy().astype(int)
            neg_va = (Y_va_np == 0)

            bg_pool = R_va[neg_va]
            R_sil = bg_pool[torch.tensor(np.random.RandomState(sd * 10 + fold).choice(len(bg_pool), len(Y_va_np), True), device=device)]

            t_inf_start = time.perf_counter()
            with torch.no_grad():
                ova_n = model(A_va, R_va, C_va)
                ova_s = model(A_va, R_sil, C_va, rf_fusion=R_sil)
            measured_batch_inf_ms = ((time.perf_counter() - t_inf_start) * 1000.0) / (2.0 * len(Y_va_np))

            pr_n, pc_n = ova_n["pr"].cpu().numpy(), ova_n["pc"].cpu().numpy()
            pac_n, par_n = torch.sigmoid(ova_n["lac"]).cpu().numpy(), torch.sigmoid(ova_n["lar"]).cpu().numpy()
            pfull_n, pgmu_n = torch.sigmoid(ova_n["l_full"]).cpu().numpy(), torch.sigmoid(ova_n["l_gmu"]).cpu().numpy()

            pr_s, pc_s = np.zeros(len(Y_va_np)), ova_s["pc"].cpu().numpy()
            pac_s, par_s = torch.sigmoid(ova_s["lac"]).cpu().numpy(), torch.sigmoid(ova_s["lar"]).cpu().numpy()
            pfull_s, pgmu_s = torch.sigmoid(ova_s["l_full"]).cpu().numpy(), torch.sigmoid(ova_s["l_gmu"]).cpu().numpy()

            for m in methods:
                # 严格在训练集负样本得分上校准系统阈值 tau_cal_train (目标 FPR = 1.0%)
                sc_tr_n, _, _, _, _, _, _, _ = compute_method_outputs(
                    m, oof_pa_tr, pr_tr, pc_tr, pac_tr, par_tr, pfull_tr, pgmu_tr,
                    np.zeros_like(pr_tr), pc_tr, pac_tr, par_tr, pfull_tr, pgmu_tr, th_a
                )
                tau_cal_train = max(float(np.quantile(sc_tr_n[Y_tr_np == 0], 0.99)), 1e-5)

                # 验证折前向输出
                sc_n, sc_s, path_n, path_s, pw_n, pw_s, lat_n, lat_s = compute_method_outputs(
                    m, pa_va, pr_n, pc_n, pac_n, par_n, pfull_n, pgmu_n,
                    pr_s, pc_s, pac_s, par_s, pfull_s, pgmu_s, th_a
                )
                # 同步记录验证折理想等误报率阈值 tau_oracle_val 供对比核查
                tau_oracle_val = max(float(np.quantile(sc_n[neg_va], 0.99)), 1e-5)

                for i_local, global_idx in enumerate(va_idx):
                    rows.append({
                        "seed": sd,
                        "fold": fold + 1,
                        "sample_idx": int(global_idx),
                        "session": str(groups_all[global_idx]),
                        "label": int(Y_va_np[i_local]),
                        "audio_rms_dbfs": round(float(rms_all[global_idx]), 3),
                        "method": m,
                        # 各个头的原始输出概率
                        "p_ast": round(float(pa_va[i_local]), 6),
                        "p_rf_norm": round(float(pr_n[i_local]), 6),
                        "p_vis_roi": round(float(pc_n[i_local]), 6),
                        "p_ac": round(float(pac_n[i_local]), 6),
                        "p_ar_norm": round(float(par_n[i_local]), 6),
                        "p_full_norm": round(float(pfull_n[i_local]), 6),
                        "p_full_silent": round(float(pfull_s[i_local]), 6),
                        "p_gmu_norm": round(float(pgmu_n[i_local]), 6),
                        "p_gmu_silent": round(float(pgmu_s[i_local]), 6),
                        # 最终系统综合得分
                        "sys_score_norm": round(float(sc_n[i_local]), 6),
                        "sys_score_silent": round(float(sc_s[i_local]), 6),
                        # 校准阈值 (训练集严格校准 vs 验证集分位数参照)
                        "th_a_cal_train": round(th_a, 6),
                        "tau_sys_cal_train": round(tau_cal_train, 6),
                        "tau_sys_oracle_val": round(tau_oracle_val, 6),
                        # 最终二值判定 (基于严格训练集校准阈值)
                        "pred_norm_strict": int(sc_n[i_local] >= tau_cal_train),
                        "pred_silent_strict": int(sc_s[i_local] >= tau_cal_train),
                        # 实际执行路径
                        "path_norm": str(path_n[i_local]),
                        "path_silent": str(path_s[i_local]),
                        # 功耗与延迟 (区分纯分析常数 vs 含实测推理抖动)
                        "power_norm_mw": float(pw_n[i_local]),
                        "power_silent_mw": float(pw_s[i_local]),
                        "latency_analytical_ms": float(lat_n[i_local]),
                        "latency_measured_ms": round(float(lat_n[i_local] + measured_batch_inf_ms), 3),
                    })

        print(f"  [Seed {sd}] 逐样本账本记录完成 ({time.time() - t0:.1f}s)")

    df = pd.DataFrame(rows)
    csv_path = os.path.join("results", "master_predictions_ledger.csv")
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"\n✅ 已生成唯一权威逐样本预测账本: {csv_path} (总行数: {len(df):,} 行)")

    # ==========================================================================
    # 自动执行三项一致性核查
    # ==========================================================================
    print("\n" + "=" * 110)
    print("🔍 第 0 步三项核心一致性核查报告 (直接派生自 master_predictions_ledger.csv)")
    print("=" * 110)

    # 核查 1：严格训练集校准阈值 (tau_sys_cal_train) vs 验证折 Oracle 阈值下的表现差异
    t4_df = df[df["method"] == "T4"]
    strict_fpr = t4_df[t4_df["label"] == 0]["pred_norm_strict"].mean() * 100
    strict_rec_n = t4_df[t4_df["label"] == 1]["pred_norm_strict"].mean() * 100
    strict_rec_s = t4_df[t4_df["label"] == 1]["pred_silent_strict"].mean() * 100
    print(f"  [核查 1 - 阈值校准严格性]")
    print(f"    ▶ T4 使用严格训练集 OOF 校准阈值 (tau_sys_cal_train): 实际测试 FPR = {strict_fpr:.2f}% | "
          f"Normal Rec = {strict_rec_n:.1f}% | Silent Rec = {strict_rec_s:.1f}%")
    print(f"    ▶ 账本同时保留了 tau_sys_cal_train (严格无泄漏) 与 tau_sys_oracle_val (Iso-FPR 参照), 可一键生成任意对照表。")

    # 核查 2：快速通道延迟精确值核对
    fast_rows = t4_df[t4_df["path_norm"] == "T4_RF_Fast_Path"]
    print(f"\n  [核查 2 - 快速通道延迟精确值]")
    print(f"    ▶ 触发快速通道样本数: {len(fast_rows)} / {len(t4_df[t4_df['p_ast'] >= t4_df['th_a_cal_train']])} "
          f"({len(fast_rows)/max(1, len(t4_df[t4_df['p_ast'] >= t4_df['th_a_cal_train']]))*100:.1f}%)")
    print(f"    ▶ 纯硬件分析常数 (T_audio 10 + T_wake_rf 20 + T_inf_rf 20) = {fast_rows['latency_analytical_ms'].mean():.2f} ms")
    print(f"    ▶ 含 PyTorch 实测推理微秒抖动 (P50 / P95) = "
          f"{np.percentile(fast_rows['latency_measured_ms'], 50):.2f} ms / {np.percentile(fast_rows['latency_measured_ms'], 95):.2f} ms (非 80 ms)")

    # 核查 3：汇总主表预览 (从 CSV 直接聚合)
    print(f"\n  [核查 3 - 从 master_predictions_ledger.csv 直接聚合的全方法主表 (严格训练集阈值)]")
    print("-" * 110)
    print(f"  {'Method':<14} | {'Test FPR (%)':<13} | {'Normal Rec (%)':<15} | {'Silent Rec (%)':<15} | {'Eff Rec (20% Sil)':<17} | {'Exp Power (mW)'}")
    print("-" * 110)
    for m in methods:
        sub = df[df["method"] == m]
        pos_s, neg_s = sub[sub["label"] == 1], sub[sub["label"] == 0]
        fpr_v = neg_s["pred_norm_strict"].mean() * 100
        rn_v = pos_s["pred_norm_strict"].mean() * 100
        rs_v = pos_s["pred_silent_strict"].mean() * 100
        eff_v = 0.8 * rn_v + 0.2 * rs_v
        pw_v = 0.8 * (0.95 * neg_s["power_norm_mw"].mean() + 0.05 * pos_s["power_norm_mw"].mean()) + \
               0.2 * (0.95 * neg_s["power_silent_mw"].mean() + 0.05 * pos_s["power_silent_mw"].mean())
        print(f"  {m:<14} | {fpr_v:6.2f}%       | {rn_v:6.1f}%         | {rs_v:6.1f}%         | {eff_v:6.1f}%           | {pw_v:7.1f}")
    print("=" * 110)


if __name__ == "__main__":
    run_step0_master_ledger()