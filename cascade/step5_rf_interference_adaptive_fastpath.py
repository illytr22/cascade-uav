import os
import sys
import time
import warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_curve

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

warnings.filterwarnings("ignore")

from cascade.cascade_dataset import get_dataloaders, CascadeDroneDataset
from cascade.step0_export_master_ledger import mask_outer_background, UnifiedBenchmarkModel
try:
    from cascade.p1_improve_deployable_gate import extract_or_load_features as _extract_or_load_features
except ImportError:
    _extract_or_load_features = None


def compute_rf_ambient_stats(rf_tensor):
    """
    计算每个 RF 频谱图样本的环境能量基线 (Ambient Noise Floor) 与峰均平坦度指标:
      - e_floor: 频谱图归一化强度的中位数 (Median / 50% quantile), 反映宽带环境底噪抬升
      - e_mean : 频谱图全局均值
      - pfr    : 峰值与底噪比 (Q95 - Q50) / (Q50 + 1e-4), 窄带跳频信号高、宽带干扰低
    """
    B = rf_tensor.shape[0]
    flat = rf_tensor.view(B, -1)
    q50 = torch.quantile(flat, 0.50, dim=1)
    q95 = torch.quantile(flat, 0.95, dim=1)
    e_mean = flat.mean(dim=1)
    pfr = (q95 - q50) / (q50 + 1e-4)
    return q50.cpu().numpy(), e_mean.cpu().numpy(), pfr.cpu().numpy()


def adaptive_fast_path_threshold(e_floor, pfr, tr_floor_mean, tr_floor_std,
                                 tr_pfr_mean, tr_pfr_std,
                                 base_th=0.85, alpha_floor=0.12, beta_flat=0.08):
    """
    自适应快速通道阈值:
      tau_fast_adapt = base_th
                       + alpha_floor * max(0, (e_floor - tr_floor_mean) / (tr_floor_std + 1e-4))
                       + beta_flat   * max(0, (tr_pfr_mean - pfr) / (tr_pfr_std + 1e-4))
    物理含义:
      1. 当环境宽带 RF 底噪 e_floor 高于训练集正常背景底噪均值时，说明存在宽带同频干扰 (如 Wi-Fi/BT 突发)，
         自动抬高快速通道门槛 tau_fast_adapt；当 tau_fast_adapt > 1.0 时，自动关闭 RF 快速通道，强制转交光学相机复核！
      2. 当频谱峰均比 pfr 异常平坦时，同样抬高快速通道门槛。
    """
    z_floor = np.maximum(0.0, (e_floor - tr_floor_mean) / (tr_floor_std + 1e-4))
    z_flat = np.maximum(0.0, (tr_pfr_mean - pfr) / (tr_pfr_std + 1e-4))
    return base_th + alpha_floor * z_floor + beta_flat * z_flat


def run_step5_rf_interference_experiment():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_dir = os.environ.get("TRIDENT_DATASET_DIR", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Dataset"))

    train_loader, val_loader = get_dataloaders(base_dir, batch_size=16, num_workers=0)
    def extract_samples(loader):
        ds = loader.dataset
        return [ds.dataset.samples[i] for i in ds.indices] if isinstance(ds, Subset) else list(ds.samples)

    all_samples = extract_samples(train_loader) + extract_samples(val_loader)
    y_all = np.array([int(s["label"]) for s in all_samples], dtype=int)
    groups_all = np.array([str(s["group"]) for s in all_samples])

    # 提取 896-D 音频特征
    X_896 = extract_all_896d_features(all_samples)

    print("=" * 125)
    print("🛡️ STEP 5: RF 干扰测试与自适应快速通道阈值 (Adaptive Fast-Path Threshold) 实验")
    print("=" * 125)

    # 我们同时测试三种干扰场景:
    # 1) Legacy_Broadband_WiFi (复现 journal_benchmark_suite.py 中造成 88.1% 误报的宽带干扰: R_wifi = clamp(R + 0.65*rand, 0, 1))
    # 2) BandLimited_24GHz_Burst (2.4GHz 局部频带突发高能量 Wi-Fi/蓝牙信道冲突: 随机覆盖 40% 频带 + 0.55 幅值)
    # 3) InBand_FHSS_Spoof (带内非合作跳频遥控器干扰: 将背景样本的 RF 替换为高置信度非无人机遥控器/跳频纹理)
    scenarios = ["Clean_Normal", "Legacy_Broadband_WiFi", "BandLimited_24GHz_Burst", "InBand_FHSS_Interference"]

    # 记录两种设置下的结果:
    # Setting I: 复现旧版高召回音频门 (TPR>=95%, 对应 88.1% 音频门背景放行率) 下的 T4 Fixed vs Adaptive
    # Setting II: C3 可部署版 (896-D 音频门 FPR<=35% + Center-ROI 视觉) 下的 T4 Fixed vs Adaptive
    results_legacy_gate = {sc: {"fixed_rec": [], "fixed_fpr": [], "fixed_fp_fast": [],
                                "adapt_rec": [], "adapt_fpr": [], "adapt_fp_fast": []} for sc in scenarios}
    results_c3_deploy = {sc: {"fixed_rec": [], "fixed_fpr": [], "fixed_fp_fast": [],
                              "adapt_rec": [], "adapt_fpr": [], "adapt_fp_fast": []} for sc in scenarios}

    sgkf = StratifiedGroupKFold(n_splits=5)
    torch.manual_seed(42)
    np.random.seed(42)

    for fold, (tr_idx, va_idx) in enumerate(sgkf.split(np.arange(len(all_samples)), y_all, groups_all)):
        # 1) 内层 4 折 OOF 校准 896-D 音频门 (分别获取 TPR>=95% 旧版门限 与 FPR<=35% 预注册门限)
        inner = StratifiedGroupKFold(n_splits=4)
        oof_pa = np.zeros(len(tr_idx))
        for itr, iva in inner.split(X_896[tr_idx], y_all[tr_idx], groups_all[tr_idx]):
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=42))
            clf.fit(X_896[tr_idx][itr], y_all[tr_idx][itr])
            oof_pa[iva] = clf.predict_proba(X_896[tr_idx][iva])[:, 1]

        fpr_c, tpr_c, ths_c = roc_curve(y_all[tr_idx], oof_pa)
        # 旧版 TPR>=95% 门限 (复现 88.1% 误报场景)
        idx_tpr95 = np.where(tpr_c >= 0.95)[0][0]
        th_a_legacy = float(ths_c[idx_tpr95])
        # C3 预注册 FPR<=35% 门限
        valid_35 = np.where(fpr_c <= 0.35)[0]
        idx_fpr35 = valid_35[tpr_c[valid_35] >= np.max(tpr_c[valid_35]) - 1e-6][0] if len(valid_35) > 0 else 0
        th_a_c3 = float(np.clip(ths_c[idx_fpr35], 0.01, 0.95))

        clf_full = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=42))
        clf_full.fit(X_896[tr_idx], y_all[tr_idx])
        pa_va = clf_full.predict_proba(X_896[va_idx])[:, 1]

        # 2) 训练 C3 后端多模态模型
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
                        crit(out["lar"], lbl) + crit(out["l_full"], lbl))
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step()

        model.eval()
        # 统计训练集正常样本的 RF 环境底噪分布 (用于自适应阈值标定，严禁窥探验证集!)
        tr_rf_list, tr_y_list = [], []
        t_eval_ld = DataLoader(CascadeDroneDataset([all_samples[i] for i in tr_idx], False, 0.0), batch_size=16, shuffle=False)
        with torch.no_grad():
            for _, r, _, lbl, _ in t_eval_ld:
                tr_rf_list.append(r)
                tr_y_list.append(lbl)
        R_tr_all = torch.cat(tr_rf_list).to(device)
        Y_tr_all = torch.cat(tr_y_list).numpy().astype(int)
        tr_q50, _, tr_pfr = compute_rf_ambient_stats(R_tr_all[Y_tr_all == 0])
        tr_floor_mean, tr_floor_std = float(np.mean(tr_q50)), float(np.std(tr_q50) + 1e-4)
        tr_pfr_mean, tr_pfr_std = float(np.mean(tr_pfr)), float(np.std(tr_pfr) + 1e-4)

        va_a, va_r, va_c, va_y = [], [], [], []
        with torch.no_grad():
            for a, r, c, lbl, _ in v_ld:
                va_a.append(a); va_r.append(r); va_c.append(mask_outer_background(c)); va_y.append(lbl)
        A_va, R_va, C_va = torch.cat(va_a).to(device), torch.cat(va_r).to(device), torch.cat(va_c).to(device)
        Y_va = torch.cat(va_y).numpy().astype(int)
        pos_m, neg_m = (Y_va == 1), (Y_va == 0)

        rng_torch = torch.Generator(device=device).manual_seed(100 + fold)
        # 构造各种 RF 干扰张量
        # 1) Legacy Broadband WiFi (journal_benchmark_suite.py line 273)
        noise_broad = torch.rand(R_va.shape, generator=rng_torch, device=device)
        R_wifi_broad = torch.clamp(R_va + 0.65 * noise_broad, 0.0, 1.0)

        # 2) BandLimited 2.4GHz Burst (覆盖 40% 连续频带的高能突发干扰)
        R_wifi_burst = R_va.clone()
        H_rf = R_va.shape[2]
        b_start = int(H_rf * 0.3)
        b_end = int(H_rf * 0.7)
        R_wifi_burst[:, :, b_start:b_end, :] = torch.clamp(
            R_wifi_burst[:, :, b_start:b_end, :] + 0.60 * noise_broad[:, :, b_start:b_end, :], 0.0, 1.0
        )

        # 3) InBand FHSS Interference (带内跳频窄带干扰：从训练正样本 RF 频谱抽取跳频信号叠加到背景上)
        pos_rf_pool = R_tr_all[Y_tr_all == 1]
        idx_spoof = torch.randint(0, len(pos_rf_pool), (len(Y_va),), generator=rng_torch, device=device)
        R_fhss_inband = pos_rf_pool[idx_spoof]

        rf_inputs = {
            "Clean_Normal": R_va,
            "Legacy_Broadband_WiFi": R_wifi_broad,
            "BandLimited_24GHz_Burst": R_wifi_burst,
            "InBand_FHSS_Interference": R_fhss_inband,
        }

        for sc_name, R_cur in rf_inputs.items():
            with torch.no_grad():
                out_c = model(A_va, R_cur, C_va)
            pr = out_c["pr"].cpu().numpy()
            pac = torch.sigmoid(out_c["lac"]).cpu().numpy()
            pfull = torch.sigmoid(out_c["l_full"]).cpu().numpy()

            e_floor, _, pfr = compute_rf_ambient_stats(R_cur)
            tau_fast_adapt = adaptive_fast_path_threshold(
                e_floor, pfr, tr_floor_mean, tr_floor_std, tr_pfr_mean, tr_pfr_std,
                base_th=0.85, alpha_floor=0.12, beta_flat=0.08
            )

            for th_a, res_dict in [(th_a_legacy, results_legacy_gate), (th_a_c3, results_c3_deploy)]:
                pass_a = (pa_va >= th_a)

                # (A) Fixed Fast-Path (tau_fast = 0.85)
                fast_fixed = pass_a & (pr >= 0.85)
                opt_confirm_fixed = pass_a & (~fast_fixed) & (pfull >= np.where(pr >= 0.50, 0.35, 0.65))
                pred_fixed = (fast_fixed | opt_confirm_fixed).astype(int)

                # (B) Adaptive Fast-Path (tau_fast = tau_fast_adapt(R))
                # 当检测到宽带 RF 底噪异常抬升 (tau_fast_adapt > 1.0) 时：
                # 不仅关闭 RF Fast-Path，且说明当前 RF 通道已被宽带干扰污染，第二级自动降级信任 Audio-Camera (pac >= 0.65)！
                rf_polluted = (tau_fast_adapt > 1.0)
                fast_adapt = pass_a & (~rf_polluted) & (pr >= tau_fast_adapt)
                opt_score_adapt = np.where(rf_polluted, pac, pfull)
                opt_th_adapt = np.where((~rf_polluted) & (pr >= 0.50), 0.35, 0.65)
                opt_confirm_adapt = pass_a & (~fast_adapt) & (opt_score_adapt >= opt_th_adapt)
                pred_adapt = (fast_adapt | opt_confirm_adapt).astype(int)

                res_dict[sc_name]["fixed_rec"].extend(pred_fixed[pos_m].tolist())
                res_dict[sc_name]["fixed_fpr"].extend(pred_fixed[neg_m].tolist())
                res_dict[sc_name]["fixed_fp_fast"].extend(fast_fixed[neg_m].tolist())

                res_dict[sc_name]["adapt_rec"].extend(pred_adapt[pos_m].tolist())
                res_dict[sc_name]["adapt_fpr"].extend(pred_adapt[neg_m].tolist())
                res_dict[sc_name]["adapt_fp_fast"].extend(fast_adapt[neg_m].tolist())

    print("\n1️⃣ [工况一：复现旧版高召回音频门 (TPR>=95%, 对应 88.1% 误报基准) 下的固定阈值 vs 自适应阈值]")
    print("-" * 125)
    print(f"{'Interference Scenario':<26} | {'Fixed (tau=0.85) Rec / FPR (Fast-Path FPR)':<44} | {'Adaptive (Energy+PFR) Rec / FPR (Fast-Path FPR)':<46}")
    print("-" * 125)
    rows_out = []
    for sc in scenarios:
        d = results_legacy_gate[sc]
        f_rec, f_fpr, f_fp_fast = np.mean(d["fixed_rec"])*100, np.mean(d["fixed_fpr"])*100, np.mean(d["fixed_fp_fast"])*100
        a_rec, a_fpr, a_fp_fast = np.mean(d["adapt_rec"])*100, np.mean(d["adapt_fpr"])*100, np.mean(d["adapt_fp_fast"])*100
        print(f"{sc:<26} | Rec={f_rec:5.1f}% / FPR={f_fpr:5.1f}% (FastFP={f_fp_fast:5.1f}%)     | "
              f"Rec={a_rec:5.1f}% / FPR={a_fpr:5.1f}% (FastFP={a_fp_fast:5.1f}%)")
        rows_out.append({
            "gate_setting": "Legacy_TPR95_Gate", "scenario": sc,
            "fixed_rec_pct": round(f_rec, 2), "fixed_fpr_pct": round(f_fpr, 2), "fixed_fastpath_fpr_pct": round(f_fp_fast, 2),
            "adapt_rec_pct": round(a_rec, 2), "adapt_fpr_pct": round(a_fpr, 2), "adapt_fastpath_fpr_pct": round(a_fp_fast, 2),
        })
    print("-" * 125)

    print("\n2️⃣ [工况二：C3 可部署版 (896-D 门 FPR<=35% + Center-ROI 视觉) 下的固定阈值 vs 自适应阈值]")
    print("-" * 125)
    print(f"{'Interference Scenario':<26} | {'Fixed (tau=0.85) Rec / FPR (Fast-Path FPR)':<44} | {'Adaptive (Energy+PFR) Rec / FPR (Fast-Path FPR)':<46}")
    print("-" * 125)
    for sc in scenarios:
        d = results_c3_deploy[sc]
        f_rec, f_fpr, f_fp_fast = np.mean(d["fixed_rec"])*100, np.mean(d["fixed_fpr"])*100, np.mean(d["fixed_fp_fast"])*100
        a_rec, a_fpr, a_fp_fast = np.mean(d["adapt_rec"])*100, np.mean(d["adapt_fpr"])*100, np.mean(d["adapt_fp_fast"])*100
        print(f"{sc:<26} | Rec={f_rec:5.1f}% / FPR={f_fpr:5.1f}% (FastFP={f_fp_fast:5.1f}%)     | "
              f"Rec={a_rec:5.1f}% / FPR={a_fpr:5.1f}% (FastFP={a_fp_fast:5.1f}%)")
        rows_out.append({
            "gate_setting": "C3_896D_FPR35_Gate", "scenario": sc,
            "fixed_rec_pct": round(f_rec, 2), "fixed_fpr_pct": round(f_fpr, 2), "fixed_fastpath_fpr_pct": round(f_fp_fast, 2),
            "adapt_rec_pct": round(a_rec, 2), "adapt_fpr_pct": round(a_fpr, 2), "adapt_fastpath_fpr_pct": round(a_fp_fast, 2),
        })
    print("=" * 125)

    pd.DataFrame(rows_out).to_csv(os.path.join(parent_dir, "results", "step5_rf_adaptive_threshold_results.csv"), index=False)
    print("✅ 已保存 Step 5 实验结果至 results/step5_rf_adaptive_threshold_results.csv")


if __name__ == "__main__":
    run_step5_rf_interference_experiment()
