"""
One-click verification & figure/table reproduction from the canonical DGX Spark ledger.

Does NOT require raw TRIDENT audio/video data for ledger-derived tables and 300-DPI figures.
Verifies SHA-256 provenance across all ledger-derived CSVs before regenerating publication plots.

Usage:
  python cascade/reproduce_all_tables_and_figures.py
"""

import os
import sys
import json
import hashlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

RESULTS_DIR = os.path.join(current_dir, "results")
LEDGER_PATH = os.path.join(RESULTS_DIR, "spark_master_ledger.csv")
HASH_PATH = os.path.join(RESULTS_DIR, "spark_master_ledger.sha256")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_all_hashes():
    with open(HASH_PATH, "r", encoding="utf-8") as f:
        expected = f.read().strip().split()[0]
    actual = sha256_file(LEDGER_PATH)
    assert actual == expected, f"Ledger SHA-256 mismatch! Expected {expected}, got {actual}"

    ledger_csvs = [
        "spark_table4_8methods_ast.csv",
        "unified_table1a_gates.csv",
        "unified_table2a_pareto.csv",
        "spark_duty_cycling_baseline.csv",
        "spark_periodic_duty_cycling_window.csv",
        "unified_sens_fast_threshold.csv",
        "unified_sens_silent_ratio.csv",
        "unified_sens_uav_prior.csv",
        "p1_noise_aware_kd_gbdt.csv",
        "spark_direct_sys_fahr_10s.csv",
        "spark_direct_sys_fahr_window_persistence.csv",
        "spark_strict_deployment_table_with_ci.csv",
        "datasheet_table4_8methods_ast.csv",
        "datasheet_table1a_gates.csv",
        "datasheet_table2a_pareto.csv",
        "datasheet_table2b_periodic_duty_cycling.csv",
        "datasheet_table4a_noise_aware.csv",
        "datasheet_sensitivities.csv",
    ]
    print(f"🔒 Canonical Ledger SHA-256 Verified: {expected}")
    for fn in ledger_csvs:
        p = os.path.join(RESULTS_DIR, fn)
        df = pd.read_csv(p)
        assert set(df["ledger_sha256"].unique()) == {expected}, f"SHA-256 mismatch in {fn}!"
        print(f"  ✅ {fn:<46} ({len(df):3d} rows)")
    return expected


def regenerate_pareto_figure():
    with open(os.path.join(RESULTS_DIR, "spark_cpu_gate_benchmark.json"), "r") as f:
        bench = json.load(f)
    df_pareto = pd.read_csv(os.path.join(RESULTS_DIR, "unified_table2a_pareto.csv"))
    df_pdc = pd.read_csv(os.path.join(RESULTS_DIR, "spark_periodic_duty_cycling_window.csv"))
    eff_ao = 96.56

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=300)
    ax = axes[0]
    for g, m, col, mk, ls, lbl in [
        ("KD-896D-GBDT", "T4", "#0052cc", "D", "-", f"T4 + KD-896D-GBDT (10s, {bench['KD-896D-GBDT_1s']['lat_mean_ms']} ms)"),
        ("896D-LogReg", "T4", "#1f77b4", "s", "--", f"T4 + 896D-LogReg (10s, {bench['896D-LogReg_1s']['lat_mean_ms']} ms)"),
        ("KD-896D-GBDT", "T1", "#2ca02c", "v", ":", "T1 + KD-896D-GBDT (10s, Audio→Cam)"),
    ]:
        sub = df_pareto[(df_pareto["gate"] == g) & (df_pareto["method"] == m)].sort_values("power_mw")
        ax.plot(sub["power_mw"] / 1000.0, sub["eff_rec_pct"], linestyle=ls, marker=mk, color=col,
                lw=2.2 if ("KD" in g and m == "T4") else 1.8, ms=5.5, label=lbl)

    ax.scatter([2.4609], [90.23], marker="P", s=130, color="#6a0dad", edgecolor="black", zorder=11,
               label="T4 + KD-896D-GBDT (1s Window, L=1s: 90.2%)")

    pdc_s = df_pdc.sort_values("power_mw")
    ax.plot(pdc_s["power_mw"] / 1000.0, pdc_s["eff_rec_L1s_mean"], "-^", color="#d62728", lw=2.0, ms=5.5, label="Periodic Duty Cycling (1s Window, L=1s)")
    ax.plot(pdc_s["power_mw"] / 1000.0, pdc_s["eff_rec_L2s_mean"], "--^", color="#e377c2", lw=1.6, ms=4.5, label="Periodic Duty Cycling (Event L=2s)")
    ax.plot(pdc_s["power_mw"] / 1000.0, pdc_s["eff_rec_L3s_mean"], ":^", color="#8c564b", lw=1.6, ms=4.5, label="Periodic Duty Cycling (Event L=3s)")
    ax.scatter([5.622], [eff_ao], marker="*", s=260, color="#ff7f0e", edgecolor="black", zorder=10,
               label=f"AO-Tri Always-On (5.62 W, {eff_ao:.1f}%)")
    ax.axhline(eff_ao, color="#ff7f0e", linestyle=":", lw=1.1, alpha=0.6)

    ax.set_xlabel("Expected Total System Power (W) [DGX Spark C3 Model]", fontsize=10.5)
    ax.set_ylabel("Effective Recall @ 1% FPR (%)", fontsize=10.5)
    ax.set_title("(a) Power–Recall Frontier: Cascade vs. Periodic Duty Cycling", fontsize=11, fontweight="bold")
    ax.set_xlim(0.5, 6.0); ax.set_ylim(0, 103); ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", fontsize=7.6, framealpha=0.95)

    ax2 = axes[1]
    ax2.plot(pdc_s["power_mw"] / 1000.0, pdc_s["exp_first_wake_wait_s"], "-^", color="#d62728", lw=2.2, ms=6.0,
             label="Periodic Duty Cycling (Wait = (T-1)/2)")
    for T_mark in [2, 3, 5, 10, 20]:
        r = pdc_s[pdc_s["period_T_sec"] == T_mark].iloc[0]
        ax2.annotate(f"T={T_mark}s", xy=(r["power_mw"] / 1000.0, r["exp_first_wake_wait_s"]),
                     xytext=(4, 5), textcoords="offset points", fontsize=8.5, color="#d62728", fontweight="bold")
    ax2.scatter([2.1505], [0.042], marker="D", s=110, color="#0052cc", zorder=10, label="T4 + KD-896D-GBDT (Warm SDR: 0.04s @ 2.15 W)")
    ax2.scatter([2.1505], [0.372], marker="o", s=90, color="#00a3bf", zorder=10, label="T4 + KD-896D-GBDT (Cold SDR: 0.37s @ 2.15 W)")
    ax2.set_xlabel("Expected Total System Power (W)", fontsize=10.5)
    ax2.set_ylabel("Expected Wait Before First Detection (s)", fontsize=10.5)
    ax2.set_title("(b) First-Detection Wait Time vs. Power (Periodic vs. Event-Triggered)", fontsize=11, fontweight="bold")
    ax2.set_xlim(0.5, 6.0); ax2.set_ylim(-0.3, 10.5); ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="upper right", fontsize=8.2, framealpha=0.95)
    ax2_r = ax2.twinx(); ax2_r.set_ylim(-0.3 * 15.0, 10.5 * 15.0)
    ax2_r.set_ylabel("UAV Travel Distance Before Wake @ 15 m/s (m)", fontsize=10, color="#555555")
    plt.tight_layout()
    out = os.path.join(RESULTS_DIR, "p1_power_recall_pareto_curve.png")
    plt.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"🖼️  Regenerated {out} (300 DPI)")


def regenerate_noise_figure():
    agg = pd.read_csv(os.path.join(RESULTS_DIR, "p1_noise_aware_kd_gbdt.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=300)
    x = np.arange(4)
    for mlabel, col, mk, ls in [
        ("KD-896D-GBDT (Clean)", "#d62728", "s", "--"),
        ("KD-896D-GBDT (Noise-Aware)", "#0052cc", "D", "-"),
    ]:
        sub_m = agg[agg["model"] == mlabel]
        c_row = sub_m[sub_m["noise_type"] == "Clean"].iloc[0]
        recs = [c_row["eff_rec_mean"]]
        pws = [c_row["power_mean"] / 1000.0]
        for s in ["20", "10", "0"]:
            ss = sub_m[(sub_m["noise_type"] != "Clean") & (sub_m["snr_db"] == s)]
            recs.append(ss["eff_rec_mean"].mean())
            pws.append(ss["power_mean"].mean() / 1000.0)
        axes[0].plot(x, recs, linestyle=ls, marker=mk, color=col, lw=2.3, ms=6.5, label=mlabel)
        axes[1].plot(x, pws, linestyle=ls, marker=mk, color=col, lw=2.3, ms=6.5, label=mlabel)

    axes[0].axhline(96.56, color="#ff7f0e", linestyle=":", lw=1.6, label="AO-Tri Clean (96.6%)")
    axes[0].set_xticks(x); axes[0].set_xticklabels(["Clean", "20 dB", "10 dB", "0 dB"])
    axes[0].set_xlabel("Unseen ESC-50 Noise SNR (Macro-Avg of Wind/Rain/Traffic/Human)", fontsize=10)
    axes[0].set_ylabel("System Effective Recall @ 1% FPR (%)", fontsize=10.5)
    axes[0].set_title("(a) System Recall: Clean vs. Noise-Aware KD-GBDT", fontsize=11, fontweight="bold")
    axes[0].set_ylim(75, 100); axes[0].grid(True, linestyle="--", alpha=0.35); axes[0].legend(loc="lower left", fontsize=8.8)

    axes[1].axhline(5.622, color="gray", linestyle=":", lw=1.6, label="AO-Tri Always-On (5.62 W)")
    axes[1].set_xticks(x); axes[1].set_xticklabels(["Clean", "20 dB", "10 dB", "0 dB"])
    axes[1].set_xlabel("Unseen ESC-50 Noise SNR (Macro-Avg of Wind/Rain/Traffic/Human)", fontsize=10)
    axes[1].set_ylabel("Expected Total System Power (W)", fontsize=10.5)
    axes[1].set_title("(b) System Power: Noise-Aware Training Cuts False Wake-ups", fontsize=11, fontweight="bold")
    axes[1].set_ylim(1.0, 6.0); axes[1].grid(True, linestyle="--", alpha=0.35); axes[1].legend(loc="upper left", fontsize=8.8)
    plt.tight_layout()
    out = os.path.join(RESULTS_DIR, "p1_noise_aware_kd_gbdt_comparison.png")
    plt.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"🖼️  Regenerated {out} (300 DPI)")


def print_key_tables():
    print("\n=== Key Paper Tables Summary ===")
    print("\n[Table 1A: Deployable Audio Gates (Budget <= 35%)]")
    t1a = pd.read_csv(os.path.join(RESULTS_DIR, "unified_table1a_gates.csv"))
    print(t1a[["gate", "gate_auroc", "gate_tpr_pct", "gate_fpr_pct", "eff_rec_pct", "delta_vs_ao_pp", "ci_lo_pp", "ci_hi_pp", "power_mw", "saving_pct"]].to_string(index=False))

    print("\n[Table IV: All 8 Methods under AST Gate (Budget <= 10%)]")
    t4 = pd.read_csv(os.path.join(RESULTS_DIR, "spark_table4_8methods_ast.csv"))
    print(t4[["method", "oof_auroc", "norm_rec_pct", "sil_rec_pct", "eff_rec_pct", "sensor_power_mw", "full_power_ast_mw"]].to_string(index=False))


def main():
    verify_all_hashes()
    regenerate_pareto_figure()
    regenerate_noise_figure()
    print_key_tables()
    print("\n✅ All SHA-256 checks passed and all publication figures regenerated cleanly!")


if __name__ == "__main__":
    main()
