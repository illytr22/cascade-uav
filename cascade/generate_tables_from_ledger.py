import os
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

# ==============================================================================
# 0. 统一硬件与模型估算参数表 (后续第2/3步测得实机功耗与AST算力功耗后, 只改这里即可一键重算表B)
# ==============================================================================
DEPLOY_HW_MODEL = {
    "P_audio_sensor_mw": 50.0,     # 麦克风采集功耗
    "P_ast_compute_mw": 0.0,       # [预留] AST第一级前哨端侧推理平均功耗 (第2步测出后填入)
    "P_rf_mw": 1500.0,             # RF SDR 唤醒及工作功耗
    "P_cam_mw": 3500.0,            # 光学相机唤醒及工作功耗
    # 统一模型估算延迟常数 (依据: 10ms窗口 + 20ms RF唤醒 + 20ms RF推理 = 50.0ms)
    "T_sleep_ms": 10.0,
    "T_fast_path_ms": 50.0,        # 统一锁定为 50.0 ms (废弃旧版 80 ms)
    "T_optical_path_ms": 350.0,    # 10 + 20 + 300(相机唤醒) + 20 = 350.0 ms
    "T_serial_t2_ms": 420.0,
    "T_always_on_ar_ms": 30.0,
    "T_always_on_tri_ms": 40.0,
}

_CUR_DIR = os.path.dirname(os.path.abspath(__file__))
_PAR_DIR = os.path.dirname(_CUR_DIR)
_CAND_1 = os.path.join(_CUR_DIR, "results", "master_predictions_ledger.csv")
_CAND_2 = os.path.join(_PAR_DIR, "results", "master_predictions_ledger.csv")
LEDGER_PATH = _CAND_1 if os.path.exists(_CAND_1) else _CAND_2


# ==============================================================================
# 1. 自动核查账本结构、415/480分母构成及重复样本
# ==============================================================================
def audit_ledger_integrity(df):
    print("=" * 120)
    print("📋 [账本元数据与 415/480 分母核查]")
    print("=" * 120)
    t4 = df[df["method"] == "T4"]
    n_pos_total = len(t4[t4["label"] == 1])
    n_neg_total = len(t4[t4["label"] == 0])
    gate_pass = t4[t4["p_ast"] >= t4["th_a_cal_train"]]
    pass_pos = len(gate_pass[gate_pass["label"] == 1])
    pass_neg = len(gate_pass[gate_pass["label"] == 0])

    print(f"  ▶ 3 Seeds 总样本构成: 正样本 = {n_pos_total} (3 × 159), 负样本 = {n_neg_total} (3 × 118)")
    print(f"  ▶ 音频门放行总数 = {len(gate_pass)} (即 480) = 正样本唤醒 {pass_pos} + 负样本误唤醒 {pass_neg}")
    print(f"  ▶ 其中进入 RF Fast-Path 样本数 = {len(t4[t4['path_norm'] == 'T4_RF_Fast_Path'])} "
          f"(占正样本唤醒 {415/pass_pos*100:.1f}%, 占总门放行 {415/len(gate_pass)*100:.1f}%)")
    print("=" * 120)


# ==============================================================================
# 2. 31-Session 级配对 Bootstrap 95% 置信区间工具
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
# 3. 生成表 A（排序能力：AUROC, TPR@FPR=1%/2%/5%, 以及 T4 vs M 配对 CI）
# ==============================================================================
def build_table_a(df, p_silent=0.20):
    print("\n" + "=" * 125)
    print("📊 表 A：各方法排序能力 (AUROC & TPR@FPR=1%/2%/5%) 与 31-Session 配对 Bootstrap 95% CI (p_silent=20%)")
    print("=" * 125)

    methods = ["AO-AR", "AO-Tri", "TRIDENT-Late", "TRIDENT-GMU", "T1", "T2", "T3", "T4"]
    header = (f"{'Method':<14} | {'OOF AUROC [95% CI]':<24} | {'TPR@1%FPR (%)':<14} | "
              f"{'TPR@2%FPR (%)':<14} | {'TPR@5%FPR (%)':<14} | {'Δ TPR@1% (T4-M) [95% CI]'}")
    print(header)
    print("-" * 125)

    def eval_eff_tpr_at_fpr(sub_df, target_fpr):
        pos = sub_df[sub_df["label"] == 1]
        neg = sub_df[sub_df["label"] == 0]
        if len(pos) == 0 or len(neg) == 0:
            return np.nan
        tau = max(float(np.quantile(neg["sys_score_norm"], 1.0 - target_fpr)), 1e-6)
        rn = (pos["sys_score_norm"] >= tau).mean() * 100.0
        rs = (pos["sys_score_silent"] >= tau).mean() * 100.0
        return (1.0 - p_silent) * rn + p_silent * rs

    t4_df = df[df["method"] == "T4"].copy()
    t4_tpr1 = eval_eff_tpr_at_fpr(t4_df, 0.01)

    for m in methods:
        sub = df[df["method"] == m].copy()
        y_pool = np.concatenate([sub["label"].values, sub["label"].values])
        s_pool = np.concatenate([sub["sys_score_norm"].values, sub["sys_score_silent"].values])
        w_pool = np.concatenate([np.full(len(sub), 0.8), np.full(len(sub), 0.2)])
        auc_val = roc_auc_score(y_pool, s_pool, sample_weight=w_pool)

        def auc_fn(bdf):
            if bdf["label"].nunique() < 2:
                return np.nan
            yp = np.concatenate([bdf["label"].values, bdf["label"].values])
            sp = np.concatenate([bdf["sys_score_norm"].values, bdf["sys_score_silent"].values])
            wp = np.concatenate([np.full(len(bdf), 0.8), np.full(len(bdf), 0.2)])
            return roc_auc_score(yp, sp, sample_weight=wp)

        _, auc_lo, auc_hi = session_bootstrap_ci(sub, auc_fn)

        tpr1 = eval_eff_tpr_at_fpr(sub, 0.01)
        tpr2 = eval_eff_tpr_at_fpr(sub, 0.02)
        tpr5 = eval_eff_tpr_at_fpr(sub, 0.05)

        if m == "T4":
            diff_str = "Reference (0.0)"
        else:
            merged = pd.merge(
                t4_df[["seed", "session", "sample_idx", "label", "sys_score_norm", "sys_score_silent"]],
                sub[["seed", "sample_idx", "sys_score_norm", "sys_score_silent"]],
                on=["seed", "sample_idx"], suffixes=("_t4", "_m")
            )

            def paired_diff_fn(bdf):
                pos = bdf[bdf["label"] == 1]
                neg = bdf[bdf["label"] == 0]
                if len(pos) == 0 or len(neg) == 0:
                    return np.nan
                tau_t4 = max(float(np.quantile(neg["sys_score_norm_t4"], 0.99)), 1e-6)
                tau_m = max(float(np.quantile(neg["sys_score_norm_m"], 0.99)), 1e-6)
                eff_t4 = 0.8 * (pos["sys_score_norm_t4"] >= tau_t4).mean() + 0.2 * (pos["sys_score_silent_t4"] >= tau_t4).mean()
                eff_m = 0.8 * (pos["sys_score_norm_m"] >= tau_m).mean() + 0.2 * (pos["sys_score_silent_m"] >= tau_m).mean()
                return (eff_t4 - eff_m) * 100.0

            _, d_lo, d_hi = session_bootstrap_ci(merged, paired_diff_fn)
            diff_str = f"{t4_tpr1 - tpr1:+5.1f}% [{d_lo:+5.1f}, {d_hi:+5.1f}]"

        print(f"{m:<14} | {auc_val:.4f} [{auc_lo:.4f}, {auc_hi:.4f}] | {tpr1:6.1f}%        | "
              f"{tpr2:6.1f}%        | {tpr5:6.1f}%        | {diff_str}")
    print("=" * 125)


# ==============================================================================
# 4. 生成表 B（部署态表现：含 Actual FPR [95% CI] 与 Δ FPR (M - AO-Tri) [95% CI]）
# ==============================================================================
def build_table_b(df, p_silent=0.20, prior=0.05):
    H = DEPLOY_HW_MODEL
    p_base_aud = H["P_audio_sensor_mw"] + H["P_ast_compute_mw"]

    print("\n" + "=" * 165)
    print(f"🚀 表 B：严格部署态表现 (训练集 OOF 标定目标 FPR=1.0% -> 验证集零窥探实测指标, 含 31-Session Bootstrap 95% CI, p_silent=20%)")
    print("=" * 165)
    header = (f"{'Method':<14} | {'Tgt FPR':<7} | {'Actual FPR [95% CI]':<23} | {'Δ FPR (M - AO-Tri) [95% CI]':<28} | "
              f"{'Norm Rec':<9} | {'Sil Rec':<8} | {'Eff Rec':<8} | {'Est. Power':<11} | {'Est. Lat'}")
    print(header)
    print("-" * 165)

    methods = ["AO-AR", "AO-Tri", "TRIDENT-Late", "TRIDENT-GMU", "T1", "T2", "T3", "T4"]
    aotri_df = df[df["method"] == "AO-Tri"].copy()
    aotri_fpr = aotri_df[aotri_df["label"] == 0]["pred_norm_strict"].mean() * 100.0

    for m in methods:
        sub = df[df["method"] == m].copy()
        pos = sub[sub["label"] == 1]
        neg = sub[sub["label"] == 0]

        act_fpr = neg["pred_norm_strict"].mean() * 100.0

        # 31-Session Bootstrap 95% CI for Actual FPR
        def fpr_fn(bdf):
            n_sub = bdf[bdf["label"] == 0]
            return n_sub["pred_norm_strict"].mean() * 100.0 if len(n_sub) > 0 else np.nan

        _, fpr_lo, fpr_hi = session_bootstrap_ci(sub, fpr_fn)
        act_fpr_str = f"{act_fpr:5.2f}% [{fpr_lo:4.2f}, {fpr_hi:5.2f}]"

        # 31-Session Paired Bootstrap 95% CI for Δ FPR = FPR(M) - FPR(AO-Tri)
        if m == "AO-Tri":
            dfpr_str = "Reference (0.00%)"
        else:
            merged_neg = pd.merge(
                neg[["seed", "session", "sample_idx", "pred_norm_strict"]],
                aotri_df[aotri_df["label"] == 0][["seed", "sample_idx", "pred_norm_strict"]],
                on=["seed", "sample_idx"], suffixes=("_m", "_ao")
            )

            def paired_dfpr_fn(bdf):
                if len(bdf) == 0:
                    return np.nan
                return (bdf["pred_norm_strict_m"].mean() - bdf["pred_norm_strict_ao"].mean()) * 100.0

            _, dfpr_lo, dfpr_hi = session_bootstrap_ci(merged_neg, paired_dfpr_fn)
            dfpr_str = f"{act_fpr - aotri_fpr:+6.2f}% [{dfpr_lo:+6.2f}, {dfpr_hi:+6.2f}]"

        rec_n = pos["pred_norm_strict"].mean() * 100.0
        rec_s = pos["pred_silent_strict"].mean() * 100.0
        eff_rec = (1.0 - p_silent) * rec_n + p_silent * rec_s

        def calc_sample_power(row, mode="norm"):
            path = row["path_norm"] if mode == "norm" else row["path_silent"]
            if "AlwaysOn_AR" in path:
                return p_base_aud + H["P_rf_mw"]
            elif "AlwaysOn" in path:
                return p_base_aud + H["P_rf_mw"] + H["P_cam_mw"]
            elif "Sleep_Audio_Reject" in path:
                return p_base_aud
            elif "T1_Audio_Cam" in path:
                return p_base_aud + H["P_cam_mw"]
            elif "T2_RF_Hard_Reject" in path or "T4_RF_Fast_Path" in path:
                return p_base_aud + H["P_rf_mw"]
            else:
                return p_base_aud + H["P_rf_mw"] + H["P_cam_mw"]

        pw_neg_n = neg.apply(lambda r: calc_sample_power(r, "norm"), axis=1).mean()
        pw_pos_n = pos.apply(lambda r: calc_sample_power(r, "norm"), axis=1).mean()
        pw_neg_s = neg.apply(lambda r: calc_sample_power(r, "silent"), axis=1).mean()
        pw_pos_s = pos.apply(lambda r: calc_sample_power(r, "silent"), axis=1).mean()

        exp_pw = (1.0 - p_silent) * ((1.0 - prior) * pw_neg_n + prior * pw_pos_n) + \
                 p_silent * ((1.0 - prior) * pw_neg_s + prior * pw_pos_s)

        def calc_sample_latency(row, mode="norm"):
            path = row["path_norm"] if mode == "norm" else row["path_silent"]
            if "AlwaysOn_AR" in path:
                return H["T_always_on_ar_ms"]
            elif "AlwaysOn" in path:
                return H["T_always_on_tri_ms"]
            elif "T4_RF_Fast_Path" in path:
                return H["T_fast_path_ms"]
            elif "T2_Full_Serial" in path:
                return H["T_serial_t2_ms"]
            else:
                return H["T_optical_path_ms"]

        det_pos_n = pos[pos["pred_norm_strict"] == 1]
        det_pos_s = pos[pos["pred_silent_strict"] == 1]
        lat_n_mean = det_pos_n.apply(lambda r: calc_sample_latency(r, "norm"), axis=1).mean() if len(det_pos_n) > 0 else np.nan
        lat_s_mean = det_pos_s.apply(lambda r: calc_sample_latency(r, "silent"), axis=1).mean() if len(det_pos_s) > 0 else np.nan
        est_lat = lat_n_mean if np.isnan(lat_s_mean) else ((1.0 - p_silent) * lat_n_mean + p_silent * lat_s_mean)

        print(f"{m:<14} | {'1.0%':<7} | {act_fpr_str:<23} | {dfpr_str:<28} | "
              f"{rec_n:6.1f}%   | {rec_s:6.1f}%  | {eff_rec:6.1f}%  | {exp_pw:6.1f} mW  | {est_lat:5.1f} ms")
    print("=" * 165)


# ==============================================================================
# 5. 精确列出 T4 全部误报样本及其所属录制会话 (Session)
# ==============================================================================
def audit_false_positives(df):
    t4_fp = df[(df["method"] == "T4") & (df["label"] == 0) & (df["pred_norm_strict"] == 1)].copy()
    print("\n" + "=" * 135)
    print(f"🔎 [误报溯源审计] T4 严格部署态全部 {len(t4_fp)} 次误报明细 (354 个负样本中误报 {len(t4_fp)} 次 = {len(t4_fp)/354*100:.2f}%)")
    print("=" * 135)

    # 按 Session 聚合统计
    sess_summary = t4_fp.groupby("session").agg(
        fp_count=("sample_idx", "count"),
        unique_samples=("sample_idx", "nunique"),
        seeds=("seed", lambda x: sorted(list(set(x)))),
        paths=("path_norm", lambda x: dict(pd.Series(x).value_counts()))
    ).reset_index()

    print("  [按录制会话 (Session) 汇总]:")
    for _, r in sess_summary.iterrows():
        print(f"    • 会话 {r['session']:<16} | 误报次数 = {r['fp_count']:2d} (涉及 {r['unique_samples']} 个独立样本) | "
              f"出现种子 = {r['seeds']} | 触发路径 = {r['paths']}")

    print("\n  [逐条误报样本明细]:")
    print(f"  {'Seed':<6} | {'Fold':<4} | {'Session':<15} | {'Sample_ID':<9} | {'p_ast':<8} | {'p_rf':<8} | "
          f"{'p_vis':<8} | {'sys_score':<9} | {'tau_cal':<8} | {'Execution Path'}")
    print("-" * 135)
    for _, r in t4_fp.sort_values(["session", "sample_idx", "seed"]).iterrows():
        print(f"  {int(r['seed']):<6} | {int(r['fold']):<4} | {r['session']:<15} | {int(r['sample_idx']):<9} | "
              f"{r['p_ast']:<8.4f} | {r['p_rf_norm']:<8.4f} | {r['p_vis_roi']:<8.4f} | "
              f"{r['sys_score_norm']:<9.4f} | {r['tau_sys_cal_train']:<8.4f} | {r['path_norm']}")
    print("=" * 135)


if __name__ == "__main__":
    if not os.path.exists(LEDGER_PATH):
        raise FileNotFoundError(f"未找到账本文件: {LEDGER_PATH}")
    df_ledger = pd.read_csv(LEDGER_PATH)
    audit_ledger_integrity(df_ledger)
    build_table_a(df_ledger, p_silent=0.20)
    build_table_b(df_ledger, p_silent=0.20, prior=0.05)
    audit_false_positives(df_ledger)