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

from cascade.build_spark_master_ledger import assert_spark_ledger_hash, SPARK_LEDGER_PATH

RESULTS_DIR = os.path.join(current_dir, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def main():
    ledger_sha = assert_spark_ledger_hash()
    print(f"🔒 Verified Spark Master Ledger SHA-256: {ledger_sha}", flush=True)

    df = pd.read_csv(SPARK_LEDGER_PATH)
    ao = df[df["method"] == "AO-Tri"]
    pos = ao[ao["label"] == 1]

    # Exact Spark ledger AO-Tri per-sample oracle predictions (1% FPR per fold)
    pn_arr = pos["pred_n_oracle"].values.astype(int)
    ps_arr = pos["pred_s_oracle"].values.astype(int)
    p_silent = 0.20
    eff_ao = ((1.0 - p_silent) * pn_arr.mean() + p_silent * ps_arr.mean()) * 100.0
    print(f"📊 Spark Ledger AO-Tri Baseline: EffRec@1% = {eff_ao:.2f}%", flush=True)

    # C3 New Power Model (no acoustic gate compute overhead for unguided periodic duty cycling!)
    p_idle, p_mic, p_rf, p_cam = 500.0, 50.0, 1536.0, 3536.0
    p_sleep = p_idle + p_mic
    p_awake_tri = p_idle + p_mic + p_rf + p_cam  # 5622.0 mW

    # Window-level periodic scheduler: wake up for 1s every T seconds (duty cycle d = 1/T)
    periods_T = [1, 2, 3, 4, 5, 6, 8, 10, 15, 20]
    dwell_times_L = [1, 2, 3, 5, 10]  # UAV presence duration (seconds)
    uav_speed_mps = 15.0

    rng = np.random.RandomState(42)
    n_pos = len(pos)
    n_trials = 500

    rows = []
    for T in periods_T:
        d = 1.0 / T
        power_mw = (1.0 - d) * p_sleep + d * p_awake_tri
        saving_pct = (1.0 - power_mw / p_awake_tri) * 100.0

        # Expected wait time until first ON window under uniform random arrival phase phi in {0, ..., T-1}
        # If phi == 0: 0s wait; phi == 1: 1s wait; ...; phi == T-1: (T-1)s wait -> mean = (T-1)/2 s
        exp_wait_s = (T - 1) / 2.0
        exp_dist_m = exp_wait_s * uav_speed_mps

        row = {
            "ledger_sha256": ledger_sha,
            "period_T_sec": T,
            "duty_cycle_pct": round(d * 100.0, 2),
            "power_mw": round(power_mw, 1),
            "saving_pct": round(saving_pct, 1),
            "exp_first_wake_wait_s": round(exp_wait_s, 2),
            "exp_uav_flight_before_wake_m_15mps": round(exp_dist_m, 1),
        }

        # Simulate periodic window schedule: sensor is ON at t = 0, T, 2T, ...
        # For each positive clip, UAV arrives at random phase phi in {0, ..., T-1} and stays for L consecutive 1s windows
        # -> number of awake windows intersecting [phi, phi + L - 1] is n_on = sum((phi + k) % T == 0 for k in range(L))
        for L in dwell_times_L:
            mc_eff = []
            for _ in range(n_trials):
                phis = rng.randint(0, T, size=n_pos)
                # Check if at least one window in [phi, phi + L - 1] hits a multiple of T
                # Equivalent to: (phi == 0) or (phi + L - 1 >= T)
                hit_on = ((phis == 0) | ((phis + L - 1) >= T)).astype(int)
                rn_sim = (pn_arr * hit_on).mean() * 100.0
                rs_sim = (ps_arr * hit_on).mean() * 100.0
                mc_eff.append((1.0 - p_silent) * rn_sim + p_silent * rs_sim)
            row[f"eff_rec_L{L}s_mean"] = round(float(np.mean(mc_eff)), 2)
            row[f"eff_rec_L{L}s_std"] = round(float(np.std(mc_eff)), 2)
        rows.append(row)

    df_pdc = pd.DataFrame(rows)
    out_csv = os.path.join(RESULTS_DIR, "spark_periodic_duty_cycling_window.csv")
    df_pdc.to_csv(out_csv, index=False)

    print("\n" + "=" * 140)
    print("⏱️ WINDOW-LEVEL PERIODIC DUTY CYCLING (1s ON every T sec, Random Arrival Phase, Spark Master Ledger)")
    print("=" * 140)
    cols_show = [
        "period_T_sec", "duty_cycle_pct", "power_mw", "saving_pct",
        "exp_first_wake_wait_s", "exp_uav_flight_before_wake_m_15mps",
        "eff_rec_L1s_mean", "eff_rec_L2s_mean", "eff_rec_L3s_mean", "eff_rec_L5s_mean"
    ]
    print(df_pdc[cols_show].to_string(index=False))

    # Plot updated 2-panel Pareto & First-Wake-Latency comparison figure!
    df_pareto = pd.read_csv(os.path.join(RESULTS_DIR, "unified_table2a_pareto.csv"))
    assert set(df_pareto["ledger_sha256"].unique()) == {ledger_sha}, "Pareto SHA-256 mismatch!"

    with open(os.path.join(RESULTS_DIR, "spark_cpu_gate_benchmark.json"), "r") as f:
        bench = json.load(f)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=240)

    # Panel (a): Power-Recall Pareto Frontier with Window-Level Periodic Duty Cycling (L=1s, L=2s, L=3s)
    ax = axes[0]
    for g, m, col, mk, ls, lbl in [
        ("KD-896D-GBDT", "T4", "#0052cc", "D", "-", f"T4 + KD-896D-GBDT ({bench['KD-896D-GBDT_1s']['lat_mean_ms']} ms)"),
        ("896D-LogReg", "T4", "#1f77b4", "s", "--", f"T4 + 896D-LogReg ({bench['896D-LogReg_1s']['lat_mean_ms']} ms)"),
        ("KD-896D-GBDT", "T1", "#2ca02c", "v", ":", "T1 + KD-896D-GBDT (Audio→Cam)"),
    ]:
        sub = df_pareto[(df_pareto["gate"] == g) & (df_pareto["method"] == m)].sort_values("power_mw")
        ax.plot(sub["power_mw"] / 1000.0, sub["eff_rec_pct"], linestyle=ls, marker=mk, color=col, lw=2.2 if "KD" in g and m == "T4" else 1.8, ms=5.5, label=lbl)

    pdc_s = df_pdc.sort_values("power_mw")
    ax.plot(pdc_s["power_mw"] / 1000.0, pdc_s["eff_rec_L1s_mean"], "-^", color="#d62728", lw=2.0, ms=5.5, label="Periodic Duty Cycling (1s Window, L=1s)")
    ax.plot(pdc_s["power_mw"] / 1000.0, pdc_s["eff_rec_L2s_mean"], "--^", color="#e377c2", lw=1.6, ms=4.5, label="Periodic Duty Cycling (Event L=2s)")
    ax.plot(pdc_s["power_mw"] / 1000.0, pdc_s["eff_rec_L3s_mean"], ":^", color="#8c564b", lw=1.6, ms=4.5, label="Periodic Duty Cycling (Event L=3s)")
    ax.scatter([5.622], [eff_ao], marker="*", s=260, color="#ff7f0e", edgecolor="black", zorder=10, label=f"AO-Tri Always-On (5.62 W, {eff_ao:.1f}%)")
    ax.axhline(eff_ao, color="#ff7f0e", linestyle=":", lw=1.1, alpha=0.6)

    ax.set_xlabel("Expected Total System Power (W) [DGX Spark C3 Model]", fontsize=10.5)
    ax.set_ylabel("Effective Recall @ 1% FPR (%)", fontsize=10.5)
    ax.set_title("(a) Power–Recall Frontier: Cascade vs. Periodic Duty Cycling", fontsize=11, fontweight="bold")
    ax.set_xlim(0.5, 6.0); ax.set_ylim(0, 103); ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", fontsize=8.0, framealpha=0.95)

    # Panel (b): Power vs Expected First-Wake Wait Time (and UAV flight distance @ 15 m/s)
    ax2 = axes[1]
    ax2.plot(pdc_s["power_mw"] / 1000.0, pdc_s["exp_first_wake_wait_s"], "-^", color="#d62728", lw=2.2, ms=6.0, label="Periodic Duty Cycling (Wait = (T-1)/2)")
    # Annotate period T on key points
    for T_mark in [2, 3, 5, 10, 20]:
        r = pdc_s[pdc_s["period_T_sec"] == T_mark].iloc[0]
        ax2.annotate(f"T={T_mark}s", xy=(r["power_mw"] / 1000.0, r["exp_first_wake_wait_s"]),
                     xytext=(4, 5), textcoords="offset points", fontsize=8.5, color="#d62728", fontweight="bold")

    # T4 + KD-896D-GBDT wakes immediately on acoustic trigger (~0.042s warm / 0.372s cold SDR)
    ax2.scatter([2.1505], [0.042], marker="D", s=110, color="#0052cc", zorder=10, label="T4 + KD-896D-GBDT (Warm SDR: 0.04s @ 2.15 W)")
    ax2.scatter([2.1505], [0.372], marker="o", s=90, color="#00a3bf", zorder=10, label="T4 + KD-896D-GBDT (Cold SDR: 0.37s @ 2.15 W)")
    ax2.set_xlabel("Expected Total System Power (W)", fontsize=10.5)
    ax2.set_ylabel("Expected Wait Before First Detection (s)", fontsize=10.5)
    ax2.set_title("(b) First-Detection Wait Time vs. Power (Periodic vs. Event-Triggered)", fontsize=11, fontweight="bold")
    ax2.set_xlim(0.5, 6.0); ax2.set_ylim(-0.3, 10.5); ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="upper right", fontsize=8.2, framealpha=0.95)

    # Secondary y-axis: UAV travel distance at 15 m/s
    ax2_r = ax2.twinx()
    ax2_r.set_ylim(-0.3 * 15.0, 10.5 * 15.0)
    ax2_r.set_ylabel("UAV Travel Distance Before Wake @ 15 m/s (m)", fontsize=10, color="#555555")

    plt.tight_layout()
    fig_path = os.path.join(RESULTS_DIR, "p1_power_recall_pareto_curve.png")
    plt.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)
    print(f"\n✅ Saved window-level periodic duty cycling CSV & updated dual-panel Pareto figure: {fig_path}")


if __name__ == "__main__":
    main()
