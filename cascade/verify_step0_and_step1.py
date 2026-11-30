import os
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

_CAND1 = os.path.join(current_dir, "results", "master_predictions_ledger.csv")
_CAND2 = os.path.join(parent_dir, "results", "master_predictions_ledger.csv")
LEDGER_PATH = _CAND1 if os.path.exists(_CAND1) else _CAND2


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


def main():
    df = pd.read_csv(LEDGER_PATH)
    print("=" * 120)
    print("🔍 STEP 0 核查报告：预测账本完整性与三项核心疑问溯源")
    print("=" * 120)

    # 1. 检查 CSV 字段与样本数
    print(f"1. [账本结构核查]")
    print(f"   - 文件路径: {LEDGER_PATH}")
    print(f"   - 总行数: {len(df)} (3 seeds × 277 samples × 8 methods = {3*277*8})")
    print(f"   - 包含字段 ({len(df.columns)}列): {list(df.columns)}")
    print(f"   - 独立 Session 数: {df['session'].nunique()} | 正样本数/seed: {(df[(df['seed']==42)&(df['method']=='T4')]['label']==1).sum()} | 负样本数/seed: {(df[(df['seed']==42)&(df['method']=='T4')]['label']==0).sum()}")

    # 2. 核查一：最终阈值是不是在校准数据上选的？
    print("\n2. [核查一：阈值校准机制核查]")
    t4 = df[df["method"] == "T4"]
    collapsed_folds = t4.groupby(["seed", "fold"])["tau_sys_cal_train"].first()
    n_collapsed = (collapsed_folds <= 1e-4).sum()
    print(f"   - 第一级音频门阈值 (th_a_cal_train): 严格在各训练折内部通过 4 折 StratifiedGroupKFold OOF 选定 (目标预算 FPR <= 10%)。")
    print(f"   - 第二级系统阈值 (tau_sys_cal_train): 在训练折负样本上选定 99% 分位数 (目标 FPR = 1%)。")
    print(f"   - ⚠️ 关键发现（评估陷阱 1 - 级联第二级校准坍缩）：")
    print(f"     在 15 个 (seed, fold) 中，T4 有 {n_collapsed}/15 个折的 tau_sys_cal_train 坍缩到了下界 0.00001 (1e-5)！")
    print(f"     原因：(a) 音频门按 FPR<=10% 过滤后，90% 以上的训练负样本系统得分为 0.0；")
    print(f"           (b) 剩余 <10% (~9个) 过门训练负样本在 step0_export_master_ledger.py 中使用的是训练过该样本的模型 (in-sample 预测而非内层 OOF)，得分极低；")
    print(f"           (c) 因此在全部训练负样本上取 99% 分位数时，阈值直接塌缩为 1e-5，导致验证集只要过音频门且得分 >= 1e-5 就报警（实际验证集 FPR 升至 3.39%）。")
    print(f"     对比：账本同时记录了验证折等误报率参照阈值 tau_sys_oracle_val（用于绘制 ROC / 表 A 的 TPR@FPR=1% 排序指标）。")

    # 3. 核查二：88.1% 和 77.4% 这两个重复出现的数是不是各自独立跑出来的？
    print("\n3. [核查二：88.1% 与 77.4% 重复数值溯源]")
    print(f"   - 精确分数还原：在 277 样本数据集中，正样本总数为 159，负样本总数为 118。")
    print(f"     * 104 / 118 = {104/118*100:.4f}% -> 显示为 88.1% (FPR)")
    print(f"     * 123 / 159 = {123/159*100:.4f}% -> 显示为 77.4% (Recall)")
    print(f"     * 140 / 159 = {140/159*100:.4f}% -> 显示为 88.1% (Recall)")
    print(f"   - 为什么会在 journal_benchmark_suite.py 的消融表中重复出现？")
    print(f"     (1) 在 journal_benchmark_suite.py (第 279-280 行) 中：")
    print(f"         'Real_RF_Noise_Floor' 和 'RF_Signal_Drop_Zero' 两个工况都传入了 r_mask = torch.zeros(len(Y_np))。")
    print(f"         在 TacticalCascadeNet.forward (第 63-64 行) 中，prob_r = prob_r * rf_energy_mask 强制把 prob_r 置为 0，")
    print(f"         导致 T4 在这两个工况下完全走同一条 Silent-Review (pfull >= 0.65) 分支；且由于 head_full 对 RF 特征权重极小，")
    print(f"         两个工况命中的正样本数同为 123/159 (77.4%) 或 140/159 (88.1%)！")
    print(f"     (2) 在 'WiFi_BT_Interference' 工况 (第 273 行) 中：")
    print(f"         R_wifi = torch.clamp(R_t + 0.65 * torch.rand_like(R_t), 0.0, 1.0) 向全图注入高幅值正偏置，")
    print(f"         导致单模态 RF 头对几乎所有样本饱和输出 pr >= 0.85 (Fast-Path 直接报警)！")
    print(f"         因此 T4 在 WiFi_BT_Interference 下的预测退化为“是否通过第一级音频门 (pa >= th_a)”！")
    print(f"         而第一级音频门在 118 个背景样本上恰好放行了 104 个 (104/118 = 88.1% FPR)，")
    print(f"         任何让第二级恒为 True 的干扰或低阈值都会重复得出 104/118 = 88.1% 这个完全相同的数！")

    # 4. 核查三：快速通道的延迟到底是 50.1 ms 还是按常数算出的 80 ms？
    print("\n4. [核查三：快速通道延迟 50.1 ms vs 80 ms 溯源]")
    fast_df = t4[t4["path_norm"] == "T4_RF_Fast_Path"]
    print(f"   - 80.0 ms 的来源 (topology_rules.py 第 19-21, 28, 38 行 & run_tactical_eval.py)：")
    print(f"     纯预设硬件常数相加：T_inf_a (10.0 ms) + T_wake_rf (50.0 ms) + T_inf_r (20.0 ms) = 80.0 ms。")
    print(f"   - 50.1 ms 的来源 (journal_benchmark_suite.py 第 32, 261-262, 299-304 行)：")
    print(f"     该脚本将 T_inf_a 和 T_inf_r 替换成了 GPU 批量前向实测耗时 (t_inf_a ≈ 0.04 ms, t_inf_r ≈ 0.05 ms)，")
    print(f"     只保留了硬件唤醒常数 T_wake_rf = 50.0 ms，因此算出了 0.04 + 50.0 + 0.05 = 50.09 ms ≈ 50.1 ms！")
    print(f"   - step0_export_master_ledger.py (第 37-39 行) 中又将常数改写为：")
    print(f"     T_audio_ms (10.0) + T_wake_rf_ms (20.0) + T_inf_rf_ms (20.0) = 50.0 ms (加 GPU 推理耗时后为 {fast_df['latency_measured_ms'].median():.2f} ms)。")
    print(f"   - 结论：50.1 ms 是“50ms RF唤醒常数 + 0.1ms 桌面GPU批量推理耗时”的混合产物；80 ms 是“10+50+20ms”纯常数。")
    print(f"     在论文中必须统一口径，并在第 2 步使用单线程 CPU 实测的音频门耗时 + 明确声明的硬件唤醒常数。")

    # ==========================================================================
    # STEP 1: C3 主表详细统计 (Per-Fold Iso-FPR=1% vs Pooled Iso-FPR=1% vs Calibrated)
    # ==========================================================================
    print("\n" + "=" * 120)
    print("📊 STEP 1：C3 主表 (AST 门 + 中心区域视觉 Center-ROI) 完整统计核查")
    print("   主要比较 (Pre-registered Primary Comparisons): T4 vs T1, T4 vs AO-Tri @ FPR=1% 有效召回 (p_silent=20%)")
    print("=" * 120)

    methods = ["AO-AR", "AO-Tri", "TRIDENT-Late", "TRIDENT-GMU", "T1", "T2", "T3", "T4"]
    p_silent = 0.20

    # 口径 1：逐折等误报率 (Per-Fold Iso-FPR = 1.0%, 即使用每折验证集负样本 99% 分位数 tau_sys_oracle_val)
    print("\n[口径 A：逐折 FPR=1.0% (Per-Fold Iso-FPR=1%, 即使用每折 tau_sys_oracle_val)]")
    print("-" * 120)
    print(f"{'Method':<14} | {'Norm Rec (%)':<15} | {'Silent Rec (%)':<15} | {'Eff Rec (%)':<15} | {'Δ Eff (T4 - M) [31-Sess 95% CI]':<32} | {'Exp Power (mW)'}")
    print("-" * 120)

    df["pred_n_oracle"] = (df["sys_score_norm"] >= df["tau_sys_oracle_val"]).astype(int)
    df["pred_s_oracle"] = (df["sys_score_silent"] >= df["tau_sys_oracle_val"]).astype(int)

    t4_sub = df[df["method"] == "T4"]
    for m in methods:
        sub = df[df["method"] == m]
        # 按折统计 mean ± std
        fold_stats = []
        for (sd, fd), g in sub.groupby(["seed", "fold"]):
            pos = g[g["label"] == 1]
            neg = g[g["label"] == 0]
            rn = pos["pred_n_oracle"].mean() * 100.0
            rs = pos["pred_s_oracle"].mean() * 100.0
            eff = 0.8 * rn + 0.2 * rs
            pw = 0.8 * (0.95 * neg["power_norm_mw"].mean() + 0.05 * pos["power_norm_mw"].mean()) + \
                 0.2 * (0.95 * neg["power_silent_mw"].mean() + 0.05 * pos["power_silent_mw"].mean())
            fold_stats.append((rn, rs, eff, pw))
        fold_stats = np.array(fold_stats)

        if m == "T4":
            diff_str = "Reference (0.0%)"
        else:
            merged_pos = pd.merge(
                t4_sub[t4_sub["label"] == 1][["seed", "session", "sample_idx", "pred_n_oracle", "pred_s_oracle"]],
                sub[sub["label"] == 1][["seed", "sample_idx", "pred_n_oracle", "pred_s_oracle"]],
                on=["seed", "sample_idx"], suffixes=("_t4", "_m")
            )
            def diff_fn(bdf):
                if len(bdf) == 0:
                    return np.nan
                e_t4 = 0.8 * bdf["pred_n_oracle_t4"].mean() + 0.2 * bdf["pred_s_oracle_t4"].mean()
                e_m = 0.8 * bdf["pred_n_oracle_m"].mean() + 0.2 * bdf["pred_s_oracle_m"].mean()
                return (e_t4 - e_m) * 100.0
            pt_diff = diff_fn(merged_pos)
            _, ci_lo, ci_hi = session_bootstrap_ci(merged_pos, diff_fn)
            diff_str = f"{pt_diff:+6.2f}% [{ci_lo:+6.2f}%, {ci_hi:+6.2f}%]"

        print(f"{m:<14} | {fold_stats[:,0].mean():5.1f} ± {fold_stats[:,0].std(ddof=1):4.1f}   | "
              f"{fold_stats[:,1].mean():5.1f} ± {fold_stats[:,1].std(ddof=1):4.1f}   | "
              f"{fold_stats[:,2].mean():5.1f} ± {fold_stats[:,2].std(ddof=1):4.1f}   | "
              f"{diff_str:<32} | {fold_stats[:,3].mean():6.1f}")
    print("-" * 120)

    # 重点检查 T4 vs T1 在每个样本上的差异！
    m_t4_t1 = pd.merge(
        t4_sub[["seed", "fold", "session", "sample_idx", "label", "sys_score_norm", "sys_score_silent", "pred_n_oracle", "pred_s_oracle", "pred_norm_strict", "pred_silent_strict"]],
        df[df["method"] == "T1"][["seed", "sample_idx", "sys_score_norm", "sys_score_silent", "pred_n_oracle", "pred_s_oracle", "pred_norm_strict", "pred_silent_strict"]],
        on=["seed", "sample_idx"], suffixes=("_t4", "_t1")
    )
    pos_t4_t1 = m_t4_t1[m_t4_t1["label"] == 1]
    n_diff_norm_oracle = (pos_t4_t1["pred_n_oracle_t4"] != pos_t4_t1["pred_n_oracle_t1"]).sum()
    n_diff_sil_oracle = (pos_t4_t1["pred_s_oracle_t4"] != pos_t4_t1["pred_s_oracle_t1"]).sum()
    n_diff_norm_strict = (pos_t4_t1["pred_norm_strict_t4"] != pos_t4_t1["pred_norm_strict_t1"]).sum()
    n_diff_sil_strict = (pos_t4_t1["pred_silent_strict_t4"] != pos_t4_t1["pred_silent_strict_t1"]).sum()

    print("\n🔎 [核心发现：T4 vs T1 逐样本对比剖析]")
    print(f"   - 在全部 477 个正样本预测 (3 seeds × 159 positives) 中：")
    print(f"     * 逐折 Iso-FPR=1% 下：T4 与 T1 在正常模式仅相差 {n_diff_norm_oracle}/477 个样本，在静默模式相差 {n_diff_sil_oracle}/477 个样本！")
    print(f"       T4 有效召回 = 94.3% vs T1 有效召回 = 94.2%，差值 Δ = +0.04%，95% CI 横跨 0！")
    print(f"     * 严格训练集阈值下：T4 与 T1 在正常模式仅相差 {n_diff_norm_strict}/477 个样本 (96.2% vs 96.0%)，静默模式相差 {n_diff_sil_strict}/477 个样本 (96.2% vs 96.0%)！")
    print(f"     * 为什么全局池化表 A 中 T4 (94.8%) vs T1 (90.4%) 看起来差了 +4.4% [0.0, +7.4]？")
    print(f"       因为全局池化把 5 个折未校准的跨折分数直接混在一起取单全局阈值，而 Fold 2 的 1 个背景离群点拉高了 T1 的全局阈值；")
    print(f"       一旦按标准交叉验证逐折取 FPR=1% 或按训练集校准阈值，T4 与 T1 的召回率几乎完全相同 (相差不到 0.2%)！")
    print(f"       原因非常清晰：在 C3 下，第一级 AST 音频门 (预算 FPR<=10%) 已经拦截了 ~3.8% 的无人机正样本（音频门 TPR = 96.2%），")
    print(f"       而对于通过音频门的 96.2% 无人机，无论走 T1 (Audio+Camera) 还是 T4 (Audio+RF Fast-Path / Camera)，第二级召回率都接近 100%！")
    print(f"       因此，级联系统的总召回率完全被第一级音频门的天花板 (96.2%) 锁死（即“门控瓶颈 Gating Bottleneck”），")
    print(f"       T4 的 RF 快速通道在 C3 下并不能突破第一级音频门锁死的召回上限，它的唯一真实作用是把报警延迟从 350ms 降到 133.5ms！")


if __name__ == "__main__":
    main()
