import os
import sys
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from cascade.step0_export_master_ledger import compute_method_outputs


def compute_method_power_new_model(df_sub, p_cpu_idle_mw, p_mic_mw, p_gate_compute_mw,
                                   p_rf_total_mw, p_cam_total_mw,
                                   p_silent=0.20, prior=0.05):
    def path_to_power(path_series):
        p_arr = np.asarray(path_series.tolist(), dtype=str)
        pw = np.full(len(p_arr), p_cpu_idle_mw + p_mic_mw, dtype=float)
        is_ao_ar = np.char.find(p_arr, "AlwaysOn_AR") >= 0
        is_ao_tri = (np.char.find(p_arr, "AlwaysOn_Tri") >= 0) | \
                    (np.char.find(p_arr, "TRIDENT_Late") >= 0) | \
                    (np.char.find(p_arr, "TRIDENT_GMU") >= 0)
        is_cascade = ~(is_ao_ar | is_ao_tri)
        pw[is_ao_ar] += p_rf_total_mw
        pw[is_ao_tri] += (p_rf_total_mw + p_cam_total_mw)
        pw[is_cascade] += p_gate_compute_mw
        is_t1_cam = np.char.find(p_arr, "T1_Audio_Cam") >= 0
        pw[is_t1_cam] += p_cam_total_mw
        is_rf_only = (np.char.find(p_arr, "T2_RF_Hard_Reject") >= 0) | \
                     (np.char.find(p_arr, "T4_RF_Fast_Path") >= 0)
        pw[is_rf_only] += p_rf_total_mw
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

RESULTS_DIR = os.path.join(current_dir, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def load_ledgers_and_bench():
    df_ast = pd.read_csv(os.path.join(RESULTS_DIR, "master_predictions_ledger.csv"))
    df_896 = pd.read_csv(os.path.join(RESULTS_DIR, "master_predictions_ledger_896d_c3.csv"))
    with open(os.path.join(RESULTS_DIR, "step2_cpu_gate_benchmark.json"), "r", encoding="utf-8") as f:
        bench = json.load(f)
    return df_ast, df_896, bench


def get_base_backend_table(df_ast, df_896):
    """Merge per-sample backend probabilities with both AST and 896-D gate scores."""
    cols_ast = [
        "seed", "fold", "sample_idx", "session", "label",
        "p_ast", "p_rf_norm", "p_vis_roi", "p_ac", "p_ar_norm",
        "p_full_norm", "p_full_silent", "p_gmu_norm", "p_gmu_silent"
    ]
    base = df_ast[df_ast["method"] == "T4"][cols_ast].copy()
    g896 = df_896[df_896["method"] == "T4"][["seed", "fold", "sample_idx", "p_gate_896d"]].copy()
    merged = pd.merge(base, g896, on=["seed", "fold", "sample_idx"], how="inner")
    return merged


def eval_cascade_at_budget(base_df, gate_col, method, budget_fpr,
                           p_cpu_idle_mw, p_mic_mw, p_gate_compute_mw,
                           p_rf_total_mw, p_cam_total_mw,
                           p_silent=0.20, prior=0.05, fast_th=0.85):
    """
    Evaluate T1 or T4 across all 3 seeds x 5 folds at a given gate FPR budget.
    Gate threshold th_a for fold k is calibrated strictly on the OTHER 4 folds (zero val peeking).
    """
    rows = []
    for sd in sorted(base_df["seed"].unique()):
        df_sd = base_df[base_df["seed"] == sd]
        for fold in sorted(df_sd["fold"].unique()):
            tr = df_sd[df_sd["fold"] != fold]
            va = df_sd[df_sd["fold"] == fold].reset_index(drop=True)

            # Calibrate th_a strictly on training folds' OOF gate scores
            fpr_c, tpr_c, ths_c = roc_curve(tr["label"].values, tr[gate_col].values)
            valid = np.where(fpr_c <= budget_fpr)[0]
            if len(valid) > 0:
                idx = valid[tpr_c[valid] >= np.max(tpr_c[valid]) - 1e-6][0]
            else:
                idx = 0
            th_a = float(np.clip(ths_c[idx], 1e-4, 0.9999))

            pa = va[gate_col].values
            pr_n = va["p_rf_norm"].values
            pc_n = va["p_vis_roi"].values
            pac_n = va["p_ac"].values
            par_n = va["p_ar_norm"].values
            pfull_n = va["p_full_norm"].values
            pfull_s = va["p_full_silent"].values
            pgmu_n = va["p_gmu_norm"].values
            pgmu_s = va["p_gmu_silent"].values

            pr_s = np.zeros_like(pr_n)
            pc_s = pc_n.copy()
            pac_s = pac_n.copy()
            par_s = np.minimum(par_n, 0.05)

            # Support custom fast_th for T4 sensitivity analysis
            if method == "T4" and abs(fast_th - 0.85) > 1e-9:
                pass_a = (pa >= th_a)
                fast_n = pass_a & (pr_n >= fast_th)
                fast_s = pass_a & (pr_s >= fast_th)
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
            else:
                sc_n, sc_s, path_n, path_s, _, _, _, _ = compute_method_outputs(
                    method, pa, pr_n, pc_n, pac_n, par_n, pfull_n, pgmu_n,
                    pr_s, pc_s, pac_s, par_s, pfull_s, pgmu_s, th_a
                )

            y_va = va["label"].values.astype(int)
            neg_va = (y_va == 0)
            tau_oracle = max(float(np.quantile(sc_n[neg_va], 0.99)), 1e-5)

            for i in range(len(va)):
                rows.append({
                    "seed": sd, "fold": fold, "sample_idx": int(va.loc[i, "sample_idx"]),
                    "session": str(va.loc[i, "session"]), "label": int(y_va[i]),
                    "gate_pass": int(pa[i] >= th_a),
                    "pred_n": int(sc_n[i] >= tau_oracle),
                    "pred_s": int(sc_s[i] >= tau_oracle),
                    "path_norm": str(path_n[i]),
                    "path_silent": str(path_s[i]),
                })

    df_out = pd.DataFrame(rows)
    pos = df_out[df_out["label"] == 1]
    neg = df_out[df_out["label"] == 0]
    rn = pos["pred_n"].mean() * 100.0
    rs = pos["pred_s"].mean() * 100.0
    eff_rec = (1.0 - p_silent) * rn + p_silent * rs
    gate_tpr = pos["gate_pass"].mean() * 100.0
    gate_fpr = neg["gate_pass"].mean() * 100.0

    power_mw = compute_method_power_new_model(
        df_out, p_cpu_idle_mw, p_mic_mw, p_gate_compute_mw,
        p_rf_total_mw, p_cam_total_mw, p_silent=p_silent, prior=prior
    )
    return {
        "budget_fpr": budget_fpr,
        "gate_tpr_pct": round(gate_tpr, 2),
        "gate_fpr_pct": round(gate_fpr, 2),
        "norm_rec_pct": round(rn, 2),
        "sil_rec_pct": round(rs, 2),
        "eff_rec_pct": round(eff_rec, 2),
        "power_mw": round(power_mw, 1),
    }


def eval_duty_cycling(base_df, duty_cycles,
                      p_cpu_idle_mw, p_mic_mw, p_rf_total_mw, p_cam_total_mw,
                      p_silent=0.20, n_mc=500, seed=42):
    """
    Simulate unguided periodic/random Duty Cycling baseline (RF + Camera wake up together
    with probability d, no acoustic gate compute overhead).
    When awake: uses AO-Tri backend (p_full_norm / p_full_silent) with fold-level 1% FPR threshold.
    When asleep: outputs 0 (miss), consumes only P_cpu_idle + P_mic.
    """
    rng = np.random.RandomState(seed)

    # First get per-sample AO-Tri oracle predictions (at 1% FPR per fold)
    ao_rows = []
    for sd in sorted(base_df["seed"].unique()):
        df_sd = base_df[base_df["seed"] == sd]
        for fold in sorted(df_sd["fold"].unique()):
            va = df_sd[df_sd["fold"] == fold].reset_index(drop=True)
            y_va = va["label"].values.astype(int)
            neg_va = (y_va == 0)
            sc_n = va["p_full_norm"].values
            sc_s = va["p_full_silent"].values
            tau = max(float(np.quantile(sc_n[neg_va], 0.99)), 1e-5)
            for i in range(len(va)):
                ao_rows.append({
                    "label": int(y_va[i]),
                    "pred_n": int(sc_n[i] >= tau),
                    "pred_s": int(sc_s[i] >= tau),
                })
    df_ao = pd.DataFrame(ao_rows)
    pos_ao = df_ao[df_ao["label"] == 1]
    rn_ao = pos_ao["pred_n"].mean() * 100.0
    rs_ao = pos_ao["pred_s"].mean() * 100.0
    eff_ao = (1.0 - p_silent) * rn_ao + p_silent * rs_ao

    p_sleep = p_cpu_idle_mw + p_mic_mw
    p_awake_tri = p_cpu_idle_mw + p_mic_mw + p_rf_total_mw + p_cam_total_mw
    p_awake_cam = p_cpu_idle_mw + p_mic_mw + p_cam_total_mw

    dc_rows = []
    n_pos = len(pos_ao)
    pn_arr = pos_ao["pred_n"].values
    ps_arr = pos_ao["pred_s"].values

    for d in duty_cycles:
        # Monte Carlo simulation of random/periodic arrival against duty cycle d
        mc_eff = []
        for _ in range(n_mc):
            awake = (rng.rand(n_pos) < d).astype(int)
            rn_sim = (pn_arr * awake).mean() * 100.0
            rs_sim = (ps_arr * awake).mean() * 100.0
            mc_eff.append((1.0 - p_silent) * rn_sim + p_silent * rs_sim)

        p_dc_tri = (1.0 - d) * p_sleep + d * p_awake_tri
        p_dc_cam = (1.0 - d) * p_sleep + d * p_awake_cam
        dc_rows.append({
            "duty_cycle": d,
            "power_tri_mw": round(p_dc_tri, 1),
            "power_cam_mw": round(p_dc_cam, 1),
            "eff_rec_analytical_pct": round(d * eff_ao, 2),
            "eff_rec_mc_mean_pct": round(float(np.mean(mc_eff)), 2),
            "eff_rec_mc_std_pct": round(float(np.std(mc_eff)), 2),
        })

    ao_tri_summary = {
        "norm_rec_pct": round(rn_ao, 2),
        "sil_rec_pct": round(rs_ao, 2),
        "eff_rec_pct": round(eff_ao, 2),
        "power_mw": round(p_awake_tri, 1),
    }
    return pd.DataFrame(dc_rows), ao_tri_summary


def run_sensitivity_analyses(base_df, p_cpu_idle_mw, p_mic_mw, p_gate_896_mw,
                             p_rf_total_mw, p_cam_total_mw):
    """Priority 2 Item 4: Sensitivity to fast-path threshold, silent UAV ratio, and UAV prior."""
    # 1) Fast-path threshold sweep (0.70 - 0.95) for T4 (896-D, budget=0.35)
    fast_rows = []
    for fth in [0.70, 0.75, 0.80, 0.85, 0.90, 0.95]:
        res = eval_cascade_at_budget(
            base_df, "p_gate_896d", "T4", 0.35,
            p_cpu_idle_mw, p_mic_mw, p_gate_896_mw, p_rf_total_mw, p_cam_total_mw,
            p_silent=0.20, prior=0.05, fast_th=fth
        )
        res["fast_th"] = fth
        fast_rows.append(res)
    df_fast = pd.DataFrame(fast_rows)

    # 2) Silent UAV ratio sweep (0% - 50%)
    silent_rows = []
    p_ao = p_cpu_idle_mw + p_mic_mw + p_rf_total_mw + p_cam_total_mw
    for ps in [0.0, 0.10, 0.20, 0.30, 0.40, 0.50]:
        r_t4 = eval_cascade_at_budget(
            base_df, "p_gate_896d", "T4", 0.35,
            p_cpu_idle_mw, p_mic_mw, p_gate_896_mw, p_rf_total_mw, p_cam_total_mw,
            p_silent=ps, prior=0.05
        )
        r_t1 = eval_cascade_at_budget(
            base_df, "p_gate_896d", "T1", 0.35,
            p_cpu_idle_mw, p_mic_mw, p_gate_896_mw, p_rf_total_mw, p_cam_total_mw,
            p_silent=ps, prior=0.05
        )
        silent_rows.append({
            "p_silent_pct": int(ps * 100),
            "T4_eff_rec_pct": r_t4["eff_rec_pct"],
            "T4_power_mw": r_t4["power_mw"],
            "T4_saving_pct": round((1.0 - r_t4["power_mw"] / p_ao) * 100.0, 1),
            "T1_eff_rec_pct": r_t1["eff_rec_pct"],
            "T1_power_mw": r_t1["power_mw"],
            "T1_saving_pct": round((1.0 - r_t1["power_mw"] / p_ao) * 100.0, 1),
        })
    df_silent = pd.DataFrame(silent_rows)

    # 3) UAV prior probability sweep (1% - 20%)
    prior_rows = []
    for pr in [0.01, 0.02, 0.05, 0.10, 0.15, 0.20]:
        r_t4 = eval_cascade_at_budget(
            base_df, "p_gate_896d", "T4", 0.35,
            p_cpu_idle_mw, p_mic_mw, p_gate_896_mw, p_rf_total_mw, p_cam_total_mw,
            p_silent=0.20, prior=pr
        )
        r_t1 = eval_cascade_at_budget(
            base_df, "p_gate_896d", "T1", 0.35,
            p_cpu_idle_mw, p_mic_mw, p_gate_896_mw, p_rf_total_mw, p_cam_total_mw,
            p_silent=0.20, prior=pr
        )
        prior_rows.append({
            "uav_prior_pct": int(pr * 100),
            "T4_power_mw": r_t4["power_mw"],
            "T4_saving_pct": round((1.0 - r_t4["power_mw"] / p_ao) * 100.0, 1),
            "T1_power_mw": r_t1["power_mw"],
            "T1_saving_pct": round((1.0 - r_t1["power_mw"] / p_ao) * 100.0, 1),
        })
    df_prior = pd.DataFrame(prior_rows)
    return df_fast, df_silent, df_prior


def run_wakeup_latency_analysis():
    """
    Priority 2 Item 3: Wake-up latency & UAV travel distance analysis.
    Combines hardware cold-start/warm-start datasheet latencies with UAV flight speed (15 m/s)
    and acoustic detection range (50m - 150m).
    """
    # Datasheet / typical embedded hardware wake-up times
    scenarios = [
        {"mode": "T4 Fast-Path (Warm Standby SDR)", "t_audio_win_ms": 1000, "t_gate_ms": 2.0,
         "t_rf_wake_ms": 20.0, "t_rf_inf_ms": 20.0, "t_cam_wake_ms": 0.0, "t_cam_inf_ms": 0.0},
        {"mode": "T4 Fast-Path (Cold-Start SDR, e.g. USRP B210)", "t_audio_win_ms": 1000, "t_gate_ms": 2.0,
         "t_rf_wake_ms": 350.0, "t_rf_inf_ms": 20.0, "t_cam_wake_ms": 0.0, "t_cam_inf_ms": 0.0},
        {"mode": "T4 Optical Escalation (Warm Standby Cam)", "t_audio_win_ms": 1000, "t_gate_ms": 2.0,
         "t_rf_wake_ms": 20.0, "t_rf_inf_ms": 20.0, "t_cam_wake_ms": 300.0, "t_cam_inf_ms": 20.0},
        {"mode": "T4 Optical Escalation (Cold-Start Cam+SDR)", "t_audio_win_ms": 1000, "t_gate_ms": 2.0,
         "t_rf_wake_ms": 350.0, "t_rf_inf_ms": 20.0, "t_cam_wake_ms": 1200.0, "t_cam_inf_ms": 20.0},
        {"mode": "T4 Cold-Start + 3s Temporal Persistence (2-of-3)", "t_audio_win_ms": 3000, "t_gate_ms": 6.0,
         "t_rf_wake_ms": 350.0, "t_rf_inf_ms": 20.0, "t_cam_wake_ms": 1200.0, "t_cam_inf_ms": 20.0},
    ]
    rows = []
    uav_speed_mps = 15.0  # 15 m/s (~54 km/h, DJI Mini 2/3 Pro max S-mode speed ~16 m/s)
    for sc in scenarios:
        t_wake_only_ms = sc["t_gate_ms"] + sc["t_rf_wake_ms"] + sc["t_rf_inf_ms"] + sc["t_cam_wake_ms"] + sc["t_cam_inf_ms"]
        t_total_ms = sc["t_audio_win_ms"] + t_wake_only_ms
        dist_wake_m = uav_speed_mps * (t_wake_only_ms / 1000.0)
        dist_total_m = uav_speed_mps * (t_total_ms / 1000.0)
        rows.append({
            "mode": sc["mode"],
            "t_wake_and_inf_ms": round(t_wake_only_ms, 1),
            "t_end_to_end_ms": round(t_total_ms, 1),
            "uav_dist_wake_only_m_at_15mps": round(dist_wake_m, 1),
            "uav_dist_e2e_m_at_15mps": round(dist_total_m, 1),
            "margin_from_100m_detect_m": round(100.0 - dist_total_m, 1),
            "margin_from_150m_detect_m": round(150.0 - dist_total_m, 1),
        })
    return pd.DataFrame(rows)


def main():
    df_ast, df_896, bench = load_ledgers_and_bench()
    base_df = get_base_backend_table(df_ast, df_896)

    p_cpu_idle_mw = 500.0
    p_mic_mw = 50.0
    p_rf_total_mw = 1536.0
    p_cam_total_mw = 3536.0
    p_gate_896_mw = bench["896d_1s"]["power_compute_1s_mw"]
    p_gate_ast_mw = bench["ast"]["power_compute_1s_mw"]

    budgets = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]

    print("=" * 115)
    print("📈 P1-2 & P1-3: Full Power-Recall Pareto Sweep (Budget 5% -> 50%) + Duty Cycling Baseline")
    print("=" * 115)

    pareto_rows = []
    for b in budgets:
        for gate_name, gcol, pg in [("896-D", "p_gate_896d", p_gate_896_mw), ("AST", "p_ast", p_gate_ast_mw)]:
            for m in ["T1", "T4"]:
                r = eval_cascade_at_budget(
                    base_df, gcol, m, b,
                    p_cpu_idle_mw, p_mic_mw, pg, p_rf_total_mw, p_cam_total_mw
                )
                r["gate"] = gate_name
                r["method"] = m
                pareto_rows.append(r)

    df_pareto = pd.DataFrame(pareto_rows)
    df_pareto.to_csv(os.path.join(RESULTS_DIR, "p1_pareto_budget_sweep.csv"), index=False)

    duty_cycles = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00]
    df_dc, ao_tri = eval_duty_cycling(
        base_df, duty_cycles, p_cpu_idle_mw, p_mic_mw, p_rf_total_mw, p_cam_total_mw
    )
    df_dc.to_csv(os.path.join(RESULTS_DIR, "p1_duty_cycling_baseline.csv"), index=False)

    print(f"\n[AO-Tri Reference]: Eff Rec@1% = {ao_tri['eff_rec_pct']:.2f}% | Power = {ao_tri['power_mw']:.1f} mW")
    print("\n--- T4 (896-D Deployable Gate) Budget Sweep ---")
    t4_896 = df_pareto[(df_pareto["gate"] == "896-D") & (df_pareto["method"] == "T4")]
    print(t4_896[["budget_fpr", "gate_tpr_pct", "gate_fpr_pct", "eff_rec_pct", "power_mw"]].to_string(index=False))

    print("\n--- T1 (896-D Deployable Gate) Budget Sweep ---")
    t1_896 = df_pareto[(df_pareto["gate"] == "896-D") & (df_pareto["method"] == "T1")]
    print(t1_896[["budget_fpr", "gate_tpr_pct", "gate_fpr_pct", "eff_rec_pct", "power_mw"]].to_string(index=False))

    print("\n--- Duty Cycling Baseline (RF+Cam Periodic/Random Wake-up) ---")
    print(df_dc[["duty_cycle", "power_tri_mw", "eff_rec_analytical_pct", "eff_rec_mc_mean_pct", "eff_rec_mc_std_pct"]].to_string(index=False))

    # Plot Power-Recall Pareto Curve (896-D T1, T4 vs Duty Cycling vs AO-Tri)
    fig, ax = plt.subplots(figsize=(8.5, 5.6), dpi=220)

    t4_896_s = t4_896.sort_values("power_mw")
    t1_896_s = t1_896.sort_values("power_mw")
    t4_ast_s = df_pareto[(df_pareto["gate"] == "AST") & (df_pareto["method"] == "T4")].sort_values("power_mw")

    ax.plot(t4_896_s["power_mw"] / 1000.0, t4_896_s["eff_rec_pct"],
            "-o", color="#1f77b4", lw=2.4, ms=6.5, label="T4 Cascade (896-D Deployable Gate, 5%-50% budget)")
    ax.plot(t1_896_s["power_mw"] / 1000.0, t1_896_s["eff_rec_pct"],
            "-s", color="#2ca02c", lw=2.0, ms=5.5, label="T1 Cascade (896-D Deployable Gate, 5%-50% budget)")
    ax.plot(df_dc["power_tri_mw"] / 1000.0, df_dc["eff_rec_mc_mean_pct"],
            "--^", color="#d62728", lw=2.0, ms=5.5, label="Unguided Duty Cycling (RF+Cam, MC mean)")
    ax.fill_between(
        df_dc["power_tri_mw"] / 1000.0,
        df_dc["eff_rec_mc_mean_pct"] - df_dc["eff_rec_mc_std_pct"],
        df_dc["eff_rec_mc_mean_pct"] + df_dc["eff_rec_mc_std_pct"],
        color="#d62728", alpha=0.12
    )
    ax.scatter([ao_tri["power_mw"] / 1000.0], [ao_tri["eff_rec_pct"]],
               marker="*", s=260, color="#ff7f0e", edgecolor="black", zorder=10,
               label=f"AO-Tri Always-On ({ao_tri['power_mw']/1000:.2f} W, {ao_tri['eff_rec_pct']:.1f}%)")

    # Annotate key budgets on T4
    for b_mark in [0.05, 0.15, 0.35, 0.50]:
        row = t4_896_s[np.isclose(t4_896_s["budget_fpr"], b_mark)].iloc[0]
        ax.annotate(f"{int(b_mark*100)}%",
                    xy=(row["power_mw"] / 1000.0, row["eff_rec_pct"]),
                    xytext=(4, 6), textcoords="offset points", fontsize=8.5, color="#1f77b4", fontweight="bold")

    ax.set_xlabel("Expected Total System Power (W) [New Model: Idle + Gate + Sensors]", fontsize=11)
    ax.set_ylabel("Effective Recall @ 1% FPR (%) [p_silent = 20%]", fontsize=11)
    ax.set_title("Power–Recall Pareto Frontier: Acoustic-Gated Cascade vs. Unguided Duty Cycling", fontsize=12, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.set_xlim(0.5, 6.0)
    ax.set_ylim(0, 102)
    ax.legend(loc="lower right", fontsize=8.8, framealpha=0.95)
    plt.tight_layout()
    fig_path = os.path.join(RESULTS_DIR, "p1_power_recall_pareto_curve.png")
    plt.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)
    print(f"\n✅ Saved Pareto curve: {fig_path}")

    # Priority 2: Sensitivity analyses & Wake-up latency
    df_fast, df_silent, df_prior = run_sensitivity_analyses(
        base_df, p_cpu_idle_mw, p_mic_mw, p_gate_896_mw, p_rf_total_mw, p_cam_total_mw
    )
    df_fast.to_csv(os.path.join(RESULTS_DIR, "p2_sensitivity_fast_threshold.csv"), index=False)
    df_silent.to_csv(os.path.join(RESULTS_DIR, "p2_sensitivity_silent_ratio.csv"), index=False)
    df_prior.to_csv(os.path.join(RESULTS_DIR, "p2_sensitivity_uav_prior.csv"), index=False)

    print("\n--- P2-4a: Fast-Path Threshold Sensitivity (0.70 -> 0.95) ---")
    print(df_fast[["fast_th", "norm_rec_pct", "sil_rec_pct", "eff_rec_pct", "power_mw"]].to_string(index=False))
    print("\n--- P2-4b: Silent UAV Ratio Sensitivity (0% -> 50%) ---")
    print(df_silent.to_string(index=False))
    print("\n--- P2-4c: UAV Prior Probability Sensitivity (1% -> 20%) ---")
    print(df_prior.to_string(index=False))

    df_wake = run_wakeup_latency_analysis()
    df_wake.to_csv(os.path.join(RESULTS_DIR, "p2_wakeup_latency_analysis.csv"), index=False)
    print("\n--- P2-3: Wake-up Latency & UAV Travel Distance (15 m/s) ---")
    print(df_wake.to_string(index=False))


if __name__ == "__main__":
    main()
