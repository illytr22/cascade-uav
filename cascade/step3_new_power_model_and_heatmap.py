import os
import sys
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)


def compute_method_power_new_model(df_sub, p_cpu_idle_mw, p_mic_mw, p_gate_compute_mw,
                                   p_rf_total_mw, p_cam_total_mw,
                                   p_silent=0.20, prior=0.05):
    """
    新功耗模型公式:
      P_sample(path) = P_cpu_idle + P_mic + I(has_gate)*P_gate_compute
                       + I(rf_active)*P_rf_total + I(cam_active)*P_cam_total
    注意:
      - 对于常开基线 (AO-AR, AO-Tri, TRIDENT-Late, TRIDENT-GMU):
        不需要运行第一级唤醒门 (或者在跑轻量化编码器), 传感器常开:
        AO-AR: P_cpu_idle + P_mic + P_rf_total
        AO-Tri / TRIDENT-Late / GMU: P_cpu_idle + P_mic + P_rf_total + P_cam_total
      - 对于级联方法 (T1 ~ T4):
        常开功耗基底 P_base_cascade = P_cpu_idle + P_mic + P_gate_compute
        按每个样本实际走的路径叠加 P_rf_total 与 P_cam_total。
    """
    def path_to_power(path_series):
        pw = np.full(len(path_series), p_cpu_idle_mw + p_mic_mw, dtype=float)
        p_arr = path_series.values.astype(str)

        is_ao_ar = np.char.find(p_arr, "AlwaysOn_AR") >= 0
        is_ao_tri = (np.char.find(p_arr, "AlwaysOn_Tri") >= 0) | \
                    (np.char.find(p_arr, "TRIDENT_Late") >= 0) | \
                    (np.char.find(p_arr, "TRIDENT_GMU") >= 0)
        is_cascade = ~(is_ao_ar | is_ao_tri)

        # 常开方法
        pw[is_ao_ar] += p_rf_total_mw
        pw[is_ao_tri] += (p_rf_total_mw + p_cam_total_mw)

        # 级联方法均需承担音频门常开计算功耗 P_gate_compute
        pw[is_cascade] += p_gate_compute_mw

        # T1: 唤醒 Camera
        is_t1_cam = np.char.find(p_arr, "T1_Audio_Cam") >= 0
        pw[is_t1_cam] += p_cam_total_mw

        # T2 / T4 仅唤醒 RF (未唤醒 Camera)
        is_rf_only = (np.char.find(p_arr, "T2_RF_Hard_Reject") >= 0) | \
                     (np.char.find(p_arr, "T4_RF_Fast_Path") >= 0)
        pw[is_rf_only] += p_rf_total_mw

        # T2_Full_Serial / T3_* / T4_Optical_*: 同时唤醒 RF 和 Camera
        is_rf_and_cam = (np.char.find(p_arr, "T2_Full_Serial") >= 0) | \
                        (np.char.find(p_arr, "T3_") >= 0) | \
                        (np.char.find(p_arr, "T4_Optical_") >= 0)
        pw[is_rf_and_cam] += (p_rf_total_mw + p_cam_total_mw)
        return pw

    pos = df_sub[df_sub["label"] == 1]
    neg = df_sub[df_sub["label"] == 0]

    pw_neg_n = path_to_power(neg["path_norm"]).mean()
    pw_pos_n = path_to_power(pos["path_norm"]).mean()
    pw_neg_s = path_to_power(neg["path_silent"]).mean()
    pw_pos_s = path_to_power(pos["path_silent"]).mean()

    exp_n = (1.0 - prior) * pw_neg_n + prior * pw_pos_n
    exp_s = (1.0 - prior) * pw_neg_s + prior * pw_pos_s
    return (1.0 - p_silent) * exp_n + p_silent * exp_s


def _resolve_res(filename):
    c1 = os.path.join(current_dir, "results", filename)
    c2 = os.path.join(parent_dir, "results", filename)
    return c1 if os.path.exists(c1) else c2


def main():
    os.makedirs(os.path.join(parent_dir, "results"), exist_ok=True)
    os.makedirs(os.path.join(current_dir, "results"), exist_ok=True)
    bench_path = _resolve_res("step2_cpu_gate_benchmark.json")
    with open(bench_path, "r", encoding="utf-8") as f:
        bench = json.load(f)

    df_ast = pd.read_csv(_resolve_res("master_predictions_ledger.csv"))
    df_896 = pd.read_csv(_resolve_res("master_predictions_ledger_896d_c3.csv"))

    # 从 Step 2 实测结果读取单线程 CPU 音频门计算功耗
    # P_gate_compute = P_cpu_active_delta * min(1.0, T_gate_ms / 1000.0)
    p_cpu_idle_mw = 500.0        # 嵌入式 SoC 基础空闲功耗 (500 mW)
    p_cpu_active_mw = bench["p_cpu_active_edge_mw"]  # 2400.0 mW 活跃核增量功耗
    p_mic_mw = 50.0              # 麦克风前端功耗 (50 mW)

    t_ast_ms = bench["ast"]["lat_mean_ms"]
    t_896_1s_ms = bench["896d_1s"]["lat_mean_ms"]
    t_896_10s_ms = bench["896d_10s"]["lat_mean_ms"]

    # 按 1s 窗口周期计算常开门计算功耗 (注: 若单窗耗时超过 1000ms，则单核 100% 满载甚至需多核并行，即不封顶按实际能耗/s 计)
    p_gate_ast_mw = p_cpu_active_mw * (t_ast_ms / 1000.0)
    p_gate_896_1s_mw = p_cpu_active_mw * (t_896_1s_ms / 1000.0)
    p_gate_896_10s_mw = p_cpu_active_mw * (t_896_10s_ms / 1000.0)

    # 后端轻量级 CNN 编码器单次推理 CPU 功耗增量 (~15ms on CPU -> 2400 * 0.015 = 36 mW)
    p_rf_total_mw = 1500.0 + 36.0
    p_cam_total_mw = 3500.0 + 36.0

    print("=" * 130)
    print("⚡ STEP 3: 新功耗模型核算 (纳入处理器空闲功耗 P_cpu_idle、激活功耗 P_cpu_active 与实测音频门计算功耗 P_gate_compute)")
    print("=" * 130)
    print(f"  [功耗模型参数设定 (1.0s 决策周期, p_silent=20%, prior=5%)]:")
    print(f"    • P_cpu_idle         = {p_cpu_idle_mw:7.1f} mW  (嵌入式处理器基础空闲功耗)")
    print(f"    • P_cpu_active_delta = {p_cpu_active_mw:7.1f} mW  (单核满载计算功耗增量)")
    print(f"    • P_mic_sensor       = {p_mic_mw:7.1f} mW  (麦克风模拟前端常开功耗)")
    print(f"    • P_gate_AST         = {p_gate_ast_mw:7.1f} mW  (实测单线程耗时 {t_ast_ms:.1f} ms/win -> 单窗能耗 {p_gate_ast_mw:.1f} mJ)")
    print(f"    • P_gate_896D (1s窗) = {p_gate_896_1s_mw:7.1f} mW  (实测单线程耗时 {t_896_1s_ms:.2f} ms/win -> 单窗能耗 {p_gate_896_1s_mw:.1f} mJ)")
    print(f"    • P_gate_896D (10s窗)= {p_gate_896_10s_mw:7.1f} mW  (实测单线程耗时 {t_896_10s_ms:.2f} ms/win -> 单窗能耗 {p_gate_896_10s_mw:.1f} mJ)")
    print(f"    • P_rf_active_total  = {p_rf_total_mw:7.1f} mW  (SDR 接收前端 1500 mW + RF 编码器激活计算 36 mW)")
    print(f"    • P_cam_active_total = {p_cam_total_mw:7.1f} mW  (光学相机采集 3500 mW + 视觉编码器激活计算 36 mW)")
    print("-" * 130)

    methods = ["AO-AR", "AO-Tri", "TRIDENT-Late", "TRIDENT-GMU", "T1", "T2", "T3", "T4"]
    print(f"{'Method':<14} | {'Old Model (AST, mW)':<21} | {'New Model: AST Gate (mW) [Sav%]':<33} | {'New Model: 896-D (1s) [Sav%]':<31} | {'New Model: 896-D (10s) [Sav%]'}")
    print("-" * 130)

    # 先算 AO-Tri 在新模型下的基准总功耗
    p_aotri_new = compute_method_power_new_model(
        df_ast[df_ast["method"] == "AO-Tri"],
        p_cpu_idle_mw, p_mic_mw, 0.0, p_rf_total_mw, p_cam_total_mw
    )

    summary_rows = []
    for m in methods:
        sub_ast = df_ast[df_ast["method"] == m]
        sub_896 = df_896[df_896["method"] == m]

        # Old model (no P_cpu_idle, P_gate_compute=0, P_rf=1500, P_cam=3500)
        p_old = compute_method_power_new_model(sub_ast, 0.0, 50.0, 0.0, 1500.0, 3500.0)
        p_new_ast = compute_method_power_new_model(sub_ast, p_cpu_idle_mw, p_mic_mw, p_gate_ast_mw, p_rf_total_mw, p_cam_total_mw)
        p_new_896_1s = compute_method_power_new_model(sub_896, p_cpu_idle_mw, p_mic_mw, p_gate_896_1s_mw, p_rf_total_mw, p_cam_total_mw)
        p_new_896_10s = compute_method_power_new_model(sub_896, p_cpu_idle_mw, p_mic_mw, p_gate_896_10s_mw, p_rf_total_mw, p_cam_total_mw)

        sav_ast = (1.0 - p_new_ast / p_aotri_new) * 100.0
        sav_896_1s = (1.0 - p_new_896_1s / p_aotri_new) * 100.0
        sav_896_10s = (1.0 - p_new_896_10s / p_aotri_new) * 100.0

        print(f"{m:<14} | {p_old:8.1f} mW           | {p_new_ast:8.1f} mW ({sav_ast:+6.1f}%)           | "
              f"{p_new_896_1s:8.1f} mW ({sav_896_1s:+6.1f}%)         | {p_new_896_10s:8.1f} mW ({sav_896_10s:+6.1f}%)")

        summary_rows.append({
            "method": m,
            "old_power_mw": round(p_old, 1),
            "new_ast_power_mw": round(p_new_ast, 1),
            "new_ast_saving_pct": round(sav_ast, 2),
            "new_896d_1s_power_mw": round(p_new_896_1s, 1),
            "new_896d_1s_saving_pct": round(sav_896_1s, 2),
            "new_896d_10s_power_mw": round(p_new_896_10s, 1),
            "new_896d_10s_saving_pct": round(sav_896_10s, 2),
        })
    print("=" * 130)

    pd.DataFrame(summary_rows).to_csv(os.path.join(parent_dir, "results", "step3_new_power_model_table.csv"), index=False)

    # ==========================================================================
    # C3 下的功耗比敏感性分析与热力图绘制
    # ==========================================================================
    rf_ratios = [5.0, 10.0, 20.0, 30.0, 50.0]     # P_rf / P_mic (50mW)
    cam_ratios = [10.0, 20.0, 40.0, 70.0, 100.0]  # P_cam / P_mic (50mW)

    heat_896 = np.zeros((len(rf_ratios), len(cam_ratios)))
    heat_ast = np.zeros((len(rf_ratios), len(cam_ratios)))

    t4_ast = df_ast[df_ast["method"] == "T4"]
    t4_896 = df_896[df_896["method"] == "T4"]
    ao_sub = df_ast[df_ast["method"] == "AO-Tri"]

    print("\n📈 [STEP 3.2: C3 新功耗模型下 T4 相对 AO-Tri 的整机节能率 (%) 敏感性矩阵 (含 P_cpu_idle=500mW + P_gate_compute)]")
    print("-" * 120)
    header = f"{'Gate / RF:Mic':<22} | " + " | ".join([f"Cam = {int(cr):3d}x" for cr in cam_ratios])
    print(header)
    print("-" * 120)

    for i_r, rr in enumerate(rf_ratios):
        cells_896 = []
        for i_c, cr in enumerate(cam_ratios):
            p_rf_cur = p_mic_mw * rr + 36.0
            p_cam_cur = p_mic_mw * cr + 36.0
            p_ao_cur = compute_method_power_new_model(ao_sub, p_cpu_idle_mw, p_mic_mw, 0.0, p_rf_cur, p_cam_cur)

            p_t4_896 = compute_method_power_new_model(t4_896, p_cpu_idle_mw, p_mic_mw, p_gate_896_1s_mw, p_rf_cur, p_cam_cur)
            p_t4_ast = compute_method_power_new_model(t4_ast, p_cpu_idle_mw, p_mic_mw, p_gate_ast_mw, p_rf_cur, p_cam_cur)

            sav_896 = (1.0 - p_t4_896 / p_ao_cur) * 100.0
            sav_ast = (1.0 - p_t4_ast / p_ao_cur) * 100.0
            heat_896[i_r, i_c] = sav_896
            heat_ast[i_r, i_c] = sav_ast
            cells_896.append(f" {sav_896:+6.1f}%  ")
        print(f"896-D | RF = {int(rr):2d}x       | " + " | ".join(cells_896))
    print("-" * 120)
    for i_r, rr in enumerate(rf_ratios):
        cells_ast = [f" {heat_ast[i_r, i_c]:+6.1f}%  " for i_c in range(len(cam_ratios))]
        print(f"AST   | RF = {int(rr):2d}x       | " + " | ".join(cells_ast))
    print("=" * 120)

    # 绘制双面板热力图 (896-D Deployable Gate vs AST Foundation Gate under New Power Model)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=200)
    configs = [
        (axes[0], heat_896, f"(a) C3 + 896-D Deployable Gate\n(P_idle=500mW, P_gate={p_gate_896_1s_mw:.1f}mW)", "YlGn"),
        (axes[1], heat_ast, f"(b) C3 + AST Transformer Gate\n(P_idle=500mW, P_gate={p_gate_ast_mw:.1f}mW)", "RdYlGn"),
    ]

    for ax, mat, title, cmap_name in configs:
        vmin = min(float(mat.min()), -10.0) if "AST" in title else 0.0
        vmax = max(float(mat.max()), 75.0)
        im = ax.imshow(mat, cmap=cmap_name, vmin=vmin, vmax=vmax, aspect="auto")
        ax.set_title(title, fontsize=11, fontweight="bold", pad=10)
        ax.set_xticks(np.arange(len(cam_ratios)))
        ax.set_yticks(np.arange(len(rf_ratios)))
        ax.set_xticklabels([f"{int(c)}x\n({int(c*50)}mW)" for c in cam_ratios], fontsize=9)
        ax.set_yticklabels([f"{int(r)}x ({int(r*50)}mW)" for r in rf_ratios], fontsize=9)
        ax.set_xlabel("Camera-to-Mic Power Ratio ($P_{cam} / P_{mic}$)", fontsize=10)
        ax.set_ylabel("RF-to-Mic Power Ratio ($P_{rf} / P_{mic}$)", fontsize=10)

        for i in range(len(rf_ratios)):
            for j in range(len(cam_ratios)):
                val = mat[i, j]
                color = "white" if abs(val - vmin) > 0.65 * (vmax - vmin) else "black"
                box_str = f"{val:+.1f}%"
                if rf_ratios[i] == 30.0 and cam_ratios[j] == 70.0:
                    box_str += "\n[Base]"
                ax.text(j, i, box_str, ha="center", va="center", color=color, fontsize=8.5, fontweight="bold")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Power Saving vs. AO-Tri (%)")

    plt.suptitle("Step 3: C3 Power Sensitivity Heatmap Under New Processor + Gate Compute Power Model", fontsize=12.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    os.makedirs(os.path.join(current_dir, "results"), exist_ok=True)
    out_fig1 = os.path.join(parent_dir, "results", "step3_c3_power_heatmap.png")
    out_fig2 = os.path.join(current_dir, "results", "step3_c3_power_heatmap.png")
    plt.savefig(out_fig1, bbox_inches="tight")
    plt.savefig(out_fig2, bbox_inches="tight")
    plt.close(fig)
    print(f"\n✅ 已重新生成并保存 C3 新功耗模型敏感性热力图: {out_fig1} 与 {out_fig2}")


if __name__ == "__main__":
    main()
