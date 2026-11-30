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
from cascade.step0_export_master_ledger import (
    HW_CONSTANTS,
    extract_ast_and_rms,
    mask_outer_background,
    UnifiedBenchmarkModel,
    compute_method_outputs,
)


# ==============================================================================
# 1. 召回锚定校准函数 (公平应用于所有方法: 常开与级联使用完全一致的端到端规则)
# ==============================================================================
def calibrate_stage2_tau(scores_pos_all, scores_neg_stage2, keep_recall=0.98, min_neg=20):
    """
    在训练集内层 OOF 样本上定阈值：
    - scores_pos_all: 训练集全部正样本在当前方法下的端到端得分 (级联未过第一级的正样本得分为 0.0)
    - scores_neg_stage2: 到达第二级的训练负样本得分 (用于诊断为何传统 FPR 校准会坍缩)
    """
    tau_rec = float(np.quantile(scores_pos_all, 1.0 - keep_recall))
    # 防止极少数情况下出现全 0 塌缩，设置最小物理非零下界 1e-4
    tau_rec = max(tau_rec, 1e-4)

    # 同步计算旧版 FPR=1% 校准阈值仅用于诊断对比
    if len(scores_neg_stage2) > 0:
        tau_old_fpr = float(np.quantile(scores_neg_stage2, 0.99))
    else:
        tau_old_fpr = 1e-5

    info = {
        "n_neg_stage2": int(len(scores_neg_stage2)),
        "fpr_based_ok": bool(len(scores_neg_stage2) >= min_neg),
        "tau_old_fpr": tau_old_fpr,
        "old_collapsed": bool(tau_old_fpr <= 1e-3),
        "tau_rec": tau_rec,
    }
    return tau_rec, info


# ==============================================================================
# 2. 31-Session 级 Bootstrap 95% 置信区间
# ==============================================================================
def session_bootstrap_ci(df_sub, metric_fn, n_boot=2000, seed=42):
    rng = np.random.RandomState(seed)
    sessions = sorted(df_sub["session"].unique())
    n_s = len(sessions)
    sess_groups = {s: df_sub[df_sub["session"] == s] for s in sessions}

    vals = []
    for _ in range(n_boot):
        chosen = rng.choice(sessions, size=n_s, replace=True)
        boot_df = pd.concat([sess_groups[s] for s in chosen], ignore_index=True)
        v = metric_fn(boot_df)
        if not np.isnan(v):
            vals.append(v)
    return float(np.mean(vals)), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


# ==============================================================================
# 3. 严格的内层 OOF 训练与校准主流程 (训练折内模型输出也用 OOF 生成, 彻底防过拟合虚高)
# ==============================================================================
def run_recall_anchored_evaluation():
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

    # 打印重点难例样本的原始文件路径供人工复核标签
    print("=" * 120)
    print("📂 [误报难例原始文件路径清单] (供人工核查音频、RF、视频帧是否存在标签问题)")
    print("=" * 120)
    for target_idx in [93, 151]:
        if target_idx < len(all_samples):
            s = all_samples[target_idx]
            print(f"  • Sample {target_idx:3d} | Session = {s['group']:<15} | Label = {s['label']}")
            for k, v in s.items():
                if k not in ["label", "group"]:
                    print(f"      - {k}: {v}")
    # 顺便列出 Background_13 所有样本路径
    b13_indices = [i for i, s in enumerate(all_samples) if str(s['group']) == 'Background_13']
    print(f"  • Background_13 全部样本索引: {b13_indices} (示例路径: {all_samples[b13_indices[0]] if b13_indices else 'N/A'})")
    print("=" * 120)

    print("\n1. 提取 AST-AudioSet 嵌入...", end="", flush=True)
    X_ast, _ = extract_ast_and_rms(all_samples, device)
    print(f" 完成 ({X_ast.shape})")

    seeds = [42, 1024, 2026]
    methods = ["AO-AR", "AO-Tri", "TRIDENT-Late", "TRIDENT-GMU", "T1", "T2", "T3", "T4"]
    keep_recalls = [0.95, 0.98, 0.99]

    diag_logs = []
    ledger_rows = []

    def train_one_model(tr_sub_samples, seed_val):
        torch.manual_seed(seed_val)
        np.random.seed(seed_val)
        t_ld = DataLoader(CascadeDroneDataset(tr_sub_samples, True, 0.0), batch_size=16, shuffle=True)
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
        return model

    def predict_loader(model, sub_samples):
        ld = DataLoader(CascadeDroneDataset(sub_samples, False, 0.0), batch_size=16, shuffle=False)
        aa, rr, cc, yy = [], [], [], []
        with torch.no_grad():
            for a, r, c, lbl, _ in ld:
                aa.append(a); rr.append(r); cc.append(mask_outer_background(c)); yy.append(lbl)
        A_t, R_t, C_t = torch.cat(aa).to(device), torch.cat(rr).to(device), torch.cat(cc).to(device)
        Y_np = torch.cat(yy).numpy().astype(int)
        with torch.no_grad():
            o = model(A_t, R_t, C_t)
        return (
            A_t, R_t, C_t, Y_np,
            o["pr"].cpu().numpy(), o["pc"].cpu().numpy(),
            torch.sigmoid(o["lac"]).cpu().numpy(), torch.sigmoid(o["lar"]).cpu().numpy(),
            torch.sigmoid(o["l_full"]).cpu().numpy(), torch.sigmoid(o["l_gmu"]).cpu().numpy(),
        )

    for sd in seeds:
        sgkf = StratifiedGroupKFold(n_splits=5)
        for fold, (tr_idx, va_idx) in enumerate(sgkf.split(np.arange(len(all_samples)), y_all, groups_all)):
            # 1) 训练集内层 4 折 OOF：同时生成音频门和后端多模态头的真实 OOF 预测（彻底杜绝训练集拟合虚高导致阈值偏高）
            inner = StratifiedGroupKFold(n_splits=4)
            n_tr = len(tr_idx)
            oof_pa = np.zeros(n_tr)
            oof_pr = np.zeros(n_tr)
            oof_pc = np.zeros(n_tr)
            oof_pac = np.zeros(n_tr)
            oof_par = np.zeros(n_tr)
            oof_pfull = np.zeros(n_tr)
            oof_pgmu = np.zeros(n_tr)

            for in_f, (itr, iva) in enumerate(inner.split(X_ast[tr_idx], y_all[tr_idx], groups_all[tr_idx])):
                clf_in = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=42))
                clf_in.fit(X_ast[tr_idx][itr], y_all[tr_idx][itr])
                oof_pa[iva] = clf_in.predict_proba(X_ast[tr_idx][iva])[:, 1]

                m_in = train_one_model([all_samples[tr_idx[i]] for i in itr], sd * 100 + fold * 10 + in_f)
                _, _, _, _, pr_i, pc_i, pac_i, par_i, pfull_i, pgmu_i = predict_loader(
                    m_in, [all_samples[tr_idx[i]] for i in iva]
                )
                oof_pr[iva], oof_pc[iva] = pr_i, pc_i
                oof_pac[iva], oof_par[iva] = pac_i, par_i
                oof_pfull[iva], oof_pgmu[iva] = pfull_i, pgmu_i

            # 校准第一级音频门限 th_a (预算 FPR <= 10%)
            fpr_c, tpr_c, ths_c = roc_curve(y_all[tr_idx], oof_pa)
            valid = np.where(fpr_c <= 0.10)[0]
            idx_th = valid[tpr_c[valid] >= np.max(tpr_c[valid]) - 1e-6][0] if len(valid) > 0 else 0
            th_a = float(np.clip(ths_c[idx_th], 0.01, 0.95))

            # 全量训练折拟合最终音频门与最终后端模型预测验证折
            clf_full = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=42))
            clf_full.fit(X_ast[tr_idx], y_all[tr_idx])
            pa_va = clf_full.predict_proba(X_ast[va_idx])[:, 1]

            model_full = train_one_model([all_samples[i] for i in tr_idx], sd * 10 + fold)
            A_va, R_va, C_va, Y_va, pr_n, pc_n, pac_n, par_n, pfull_n, pgmu_n = predict_loader(
                model_full, [all_samples[i] for i in va_idx]
            )

            # 构造无线电静默验证流
            neg_va = (Y_va == 0)
            bg_pool = R_va[neg_va]
            R_sil = bg_pool[torch.tensor(np.random.RandomState(sd * 10 + fold).choice(len(bg_pool), len(Y_va), True), device=device)]
            with torch.no_grad():
                os_ = model_full(A_va, R_sil, C_va, rf_fusion=R_sil)
            pr_s, pc_s = np.zeros(len(Y_va)), os_["pc"].cpu().numpy()
            pac_s, par_s = torch.sigmoid(os_["lac"]).cpu().numpy(), torch.sigmoid(os_["lar"]).cpu().numpy()
            pfull_s, pgmu_s = torch.sigmoid(os_["l_full"]).cpu().numpy(), torch.sigmoid(os_["l_gmu"]).cpu().numpy()

            Y_tr = y_all[tr_idx]
            pass_a_tr_neg = (Y_tr == 0) & (oof_pa >= th_a)

            for m in methods:
                # 训练集内层 OOF 得分
                sc_oof_n, _, _, _, _, _, _, _ = compute_method_outputs(
                    m, oof_pa, oof_pr, oof_pc, oof_pac, oof_par, oof_pfull, oof_pgmu,
                    np.zeros_like(oof_pr), oof_pc, oof_pac, oof_par, oof_pfull, oof_pgmu, th_a
                )
                # 到达第二级的训练负样本得分 (常开方法为全部训练负样本; 级联方法为过音频门的训练负样本)
                if m in ["AO-AR", "AO-Tri", "TRIDENT-Late", "TRIDENT-GMU"]:
                    neg_stage2_scores = sc_oof_n[Y_tr == 0]
                else:
                    neg_stage2_scores = sc_oof_n[pass_a_tr_neg]

                # 预先固定的三档 keep_recall 全部校准
                taus_by_kr = {}
                for kr in keep_recalls:
                    tau_val, info = calibrate_stage2_tau(sc_oof_n[Y_tr == 1], neg_stage2_scores, keep_recall=kr)
                    taus_by_kr[kr] = tau_val
                    if m == "T4" and kr == 0.98:
                        diag_logs.append({
                            "seed": sd, "fold": fold + 1,
                            "n_neg_stage2": info["n_neg_stage2"],
                            "tau_old_fpr": info["tau_old_fpr"],
                            "old_collapsed": info["old_collapsed"],
                            "tau_rec_98": tau_val
                        })

                sc_n, sc_s, path_n, path_s, pw_n, pw_s, lat_n, lat_s = compute_method_outputs(
                    m, pa_va, pr_n, pc_n, pac_n, par_n, pfull_n, pgmu_n,
                    pr_s, pc_s, pac_s, par_s, pfull_s, pgmu_s, th_a
                )

                for i_loc, g_idx in enumerate(va_idx):
                    row = {
                        "seed": sd, "fold": fold + 1, "sample_idx": int(g_idx),
                        "session": str(groups_all[g_idx]), "label": int(Y_va[i_loc]),
                        "method": m,
                        "p_ast": float(pa_va[i_loc]), "th_a": th_a,
                        "p_rf_norm": float(pr_n[i_loc]), "p_vis_roi": float(pc_n[i_loc]),
                        "sc_norm": float(sc_n[i_loc]), "sc_silent": float(sc_s[i_loc]),
                        "path_norm": str(path_n[i_loc]), "path_silent": str(path_s[i_loc]),
                        "pw_norm": float(pw_n[i_loc]), "pw_silent": float(pw_s[i_loc]),
                        "lat_norm": float(lat_n[i_loc]), "lat_silent": float(lat_s[i_loc]),
                    }
                    for kr in keep_recalls:
                        tk = int(round(kr * 100))
                        tau_k = taus_by_kr[kr]
                        row[f"tau_kr{tk}"] = tau_k
                        row[f"pred_n_kr{tk}"] = int(sc_n[i_loc] >= tau_k)
                        row[f"pred_s_kr{tk}"] = int(sc_s[i_loc] >= tau_k)
                    ledger_rows.append(row)

        print(f"  [Seed {sd}] 嵌套 OOF 校准与评估完成 ({time.time() - t0:.1f}s)")

    df = pd.DataFrame(ledger_rows)
    df.to_csv(os.path.join("results", "master_predictions_ledger_v2.csv"), index=False, encoding="utf-8-sig")

    # ==========================================================================
    # [步骤 1 输出] 诊断原因为何坍缩
    # ==========================================================================
    print("\n" + "=" * 115)
    print("🩺 [修复步骤 1 诊断] 训练集 OOF 到达第二级的背景数量 vs 旧版 FPR 校准坍缩检查 (T4)")
    print("=" * 115)
    for d in diag_logs:
        print(f"  Seed {d['seed']:<4} | Fold {d['fold']} | 到达第二级训练背景数 n_neg_stage2 = {d['n_neg_stage2']:2d} (<20 样本不足!) | "
              f"旧版 FPR=1% 选出 tau = {d['tau_old_fpr']:.6f} (坍缩={d['old_collapsed']}) -> 新版 Recall=98% 校准 tau = {d['tau_rec_98']:.4f}")
    print("=" * 115)

    # ==========================================================================
    # [步骤 2 & 3 输出] 召回锚定校准后的新版表 B (预先固定的三档 keep_recall 全部报告)
    # ==========================================================================
    p_silent, prior = 0.20, 0.05
    for kr in keep_recalls:
        tk = int(round(kr * 100))
        print("\n" + "=" * 170)
        print(f"🚀 [新版表 B | 预注册目标保留召回率 Keep-Recall = {tk}%] 严格内层 OOF 校准 -> 验证集零窥探实测 (含 31-Session 95% CI, p_silent=20%)")
        print("=" * 170)
        header = (f"{'Method':<14} | {'Actual FPR [95% CI]':<23} | {'Δ FPR (M - AO-Tri) [95% CI]':<28} | "
                  f"{'Stage-2 Bg Rej':<14} | {'Norm Rec':<9} | {'Sil Rec':<8} | {'Eff Rec':<8} | {'Est. Power':<11} | {'Est. Lat'}")
        print(header)
        print("-" * 170)

        aotri_df = df[df["method"] == "AO-Tri"]
        aotri_fpr = aotri_df[aotri_df["label"] == 0][f"pred_n_kr{tk}"].mean() * 100.0

        for m in methods:
            sub = df[df["method"] == m]
            pos = sub[sub["label"] == 1]
            neg = sub[sub["label"] == 0]

            act_fpr = neg[f"pred_n_kr{tk}"].mean() * 100.0
            _, fpr_lo, fpr_hi = session_bootstrap_ci(
                sub, lambda b: b[b["label"] == 0][f"pred_n_kr{tk}"].mean() * 100.0 if len(b[b["label"] == 0]) > 0 else np.nan
            )
            act_fpr_str = f"{act_fpr:5.2f}% [{fpr_lo:4.2f}, {fpr_hi:5.2f}]"

            if m == "AO-Tri":
                dfpr_str = "Reference (0.00%)"
            else:
                merged_neg = pd.merge(
                    neg[["seed", "session", "sample_idx", f"pred_n_kr{tk}"]],
                    aotri_df[aotri_df["label"] == 0][["seed", "sample_idx", f"pred_n_kr{tk}"]],
                    on=["seed", "sample_idx"], suffixes=("_m", "_ao")
                )
                _, d_lo, d_hi = session_bootstrap_ci(
                    merged_neg,
                    lambda b: (b[f"pred_n_kr{tk}_m"].mean() - b[f"pred_n_kr{tk}_ao"].mean()) * 100.0 if len(b) > 0 else np.nan
                )
                dfpr_str = f"{act_fpr - aotri_fpr:+6.2f}% [{d_lo:+6.2f}, {d_hi:+6.2f}]"

            # 计算到达第二级的背景中，第二级成功挡掉了多少比例 (Stage-2 Background Rejection Rate)
            if m in ["AO-AR", "AO-Tri", "TRIDENT-Late", "TRIDENT-GMU"]:
                s2_rej_str = f"{100.0 - act_fpr:5.1f}% (All)"
            else:
                neg_s2 = neg[neg["p_ast"] >= neg["th_a"]]
                if len(neg_s2) > 0:
                    rej_rate = (1.0 - neg_s2[f"pred_n_kr{tk}"].mean()) * 100.0
                    s2_rej_str = f"{rej_rate:5.1f}% ({int((1-neg_s2[f'pred_n_kr{tk}'].mean())*len(neg_s2))}/{len(neg_s2)})"
                else:
                    s2_rej_str = "N/A"

            rec_n = pos[f"pred_n_kr{tk}"].mean() * 100.0
            rec_s = pos[f"pred_s_kr{tk}"].mean() * 100.0
            eff_rec = (1.0 - p_silent) * rec_n + p_silent * rec_s

            exp_pw = (1.0 - p_silent) * ((1.0 - prior) * neg["pw_norm"].mean() + prior * pos["pw_norm"].mean()) + \
                     p_silent * ((1.0 - prior) * neg["pw_silent"].mean() + prior * pos["pw_silent"].mean())

            det_n = pos[pos[f"pred_n_kr{tk}"] == 1]
            det_s = pos[pos[f"pred_s_kr{tk}"] == 1]
            lat_n = det_n["lat_norm"].mean() if len(det_n) > 0 else np.nan
            lat_s = det_s["lat_silent"].mean() if len(det_s) > 0 else np.nan
            est_lat = lat_n if np.isnan(lat_s) else ((1.0 - p_silent) * lat_n + p_silent * lat_s)

            print(f"{m:<14} | {act_fpr_str:<23} | {dfpr_str:<28} | {s2_rej_str:<14} | "
                  f"{rec_n:6.1f}%   | {rec_s:6.1f}%  | {eff_rec:6.1f}%  | {exp_pw:6.1f} mW  | {est_lat:5.1f} ms")
        print("=" * 170)


if __name__ == "__main__":
    run_recall_anchored_evaluation()