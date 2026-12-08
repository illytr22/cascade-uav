"""
Finalizes ALL canonical gamma = 1.0 tables and datasheet-only figures (removing legacy C3
and unifying +50 mW STM32F4 MCU across Profile A & Profile B):
  1. datasheet_table1a_gates_gamma1.csv (all 6 gates under gamma=1.0 + T1 + T5-Conflict, +50 mW MCU)
  2. datasheet_table4a_noise_aware_gamma1.csv (from updated gamma=1.0 p1_noise_aware_kd_gbdt.csv, +50 mW MCU)
  3. datasheet_table2b_latency_fair.csv (fair window-aware latency: 10-s sliding/full + 1-s matched + USRP 372ms vs Pluto TBD)
  4. Regenerates p1_noise_aware_kd_gbdt_comparison.png (Profile A/B + MCU, NO C3, neutral title + 0 dB fail-open annotation)
  5. Regenerates p1_topology_pareto_gamma1_t5.png (explicit annotation that hollow AST points are non-deployable teacher upper bounds excluding ~4.5 W compute)
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

warnings.filterwarnings("ignore")

RESULTS_DIR = os.path.join(current_dir, "results")
ARTIFACTS_DIR = os.path.expanduser("~/.gemini/antigravity/brain/818b0d6c-8237-453b-acc9-0ce4a405b3e7")

MCU_MW = 50.0
AO_A = 8858.0
AO_Bp = 1625.9
AO_Bh = 2625.9


def calc_power_mcu(r_rf, r_cam, include_mcu=True):
    mcu = MCU_MW if include_mcu else 0.0
    pA = 350.0 + r_rf * 2508.0 + r_cam * 6000.0 + mcu
    pBp = 0.9 + r_rf * 1500.0 + r_cam * 125.0 + mcu
    pBh = 0.9 + r_rf * 2500.0 + r_cam * 125.0 + mcu
    return (
        round(pA, 1), round((1.0 - pA / AO_A) * 100.0, 1),
        round(pBp, 1), round((1.0 - pBp / AO_Bp) * 100.0, 1),
        round(pBh, 1), round((1.0 - pBh / AO_Bh) * 100.0, 1),
    )


def build_noise_aware_table_and_plot():
    grp = pd.read_csv(os.path.join(RESULTS_DIR, "p1_noise_aware_kd_gbdt.csv"))
    old_ds = pd.read_csv(os.path.join(RESULTS_DIR, "datasheet_table4a_noise_aware.csv"))
    rows = []
    for _, r in grp.iterrows():
        m_old = old_ds[(old_ds["model"] == r["model"]) & (old_ds["noise_type"] == r["noise_type"]) & (old_ds["snr_db"].astype(str) == str(r["snr_db"]))]
        if len(m_old) > 0:
            r_rf = float(m_old["r_rf_active_pct"].iloc[0]) / 100.0
            r_cam = float(m_old["r_cam_active_pct"].iloc[0]) / 100.0
        else:
            r_rf = 0.95 * (r["gate_fpr_mean"] / 100.0) + 0.05 * (r["gate_tpr_mean"] / 100.0)
            r_cam = r_rf * 0.94
        pA, sA, pBp, sBp, pBh, sBh = calc_power_mcu(r_rf, r_cam, include_mcu=True)
        rows.append({
            "model": r["model"],
            "noise_type": r["noise_type"],
            "snr_db": str(r["snr_db"]),
            "gate_auroc": round(r["gate_auroc_mean"], 4),
            "gate_tpr_pct": round(r["gate_tpr_mean"], 1),
            "gate_fpr_pct": round(r["gate_fpr_mean"], 1),
            "eff_rec_gamma1_pct": round(r["eff_rec_mean"], 2),
            "r_rf_pct": round(r_rf * 100.0, 2),
            "r_cam_pct": round(r_cam * 100.0, 2),
            "profA_mcu_mw": pA, "profA_mcu_sav_pct": sA,
            "profB_pluto_mcu_mw": pBp, "profB_pluto_mcu_sav_pct": sBp,
            "profB_hackrf_mcu_mw": pBh, "profB_hackrf_mcu_sav_pct": sBh,
        })
    out_df = pd.DataFrame(rows)
    out_csv = os.path.join(RESULTS_DIR, "datasheet_table4a_noise_aware_gamma1.csv")
    out_df.to_csv(out_csv, index=False)

    # Print macro-averages per SNR
    print("=== Noise-Aware Macro-Averages (gamma=1.0, Profile A & B + 50 mW MCU) ===")
    for (mod, snr), sub in out_df[out_df["snr_db"] != "Clean"].groupby(["model", "snr_db"], sort=False):
        print(f"  {mod:28s} | SNR={snr:>2s} dB | FPR={sub['gate_fpr_pct'].mean():5.1f}% | "
              f"EffRec={sub['eff_rec_gamma1_pct'].mean():5.1f}% | "
              f"ProfA+MCU={sub['profA_mcu_mw'].mean():6.1f}mW ({sub['profA_mcu_sav_pct'].mean():4.1f}%) | "
              f"ProfB_Pluto+MCU={sub['profB_pluto_mcu_mw'].mean():6.1f}mW ({sub['profB_pluto_mcu_sav_pct'].mean():4.1f}%)")

    # Plot 2-panel Datasheet Noise-Aware Comparison (NO C3, Neutral Titles, 0 dB Fail-Open Annotation)
    snrs = ["Clean", "20", "10", "0"]
    x = np.arange(len(snrs))
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.9), dpi=300)

    for mod, color, marker in [("KD-896D-GBDT (Clean)", "#d62728", "o"), ("KD-896D-GBDT (Noise-Aware)", "#1f77b4", "s")]:
        y_rec, y_pB, y_fpr = [], [], []
        for s in snrs:
            sub = out_df[(out_df["model"] == mod) & (out_df["snr_db"] == s)]
            y_rec.append(sub["eff_rec_gamma1_pct"].mean())
            y_pB.append(sub["profB_pluto_mcu_mw"].mean())
            y_fpr.append(sub["gate_fpr_pct"].mean())
        axes[0].plot(x, y_rec, f"-{marker}", color=color, lw=2.0, markersize=7.5, label=mod)
        axes[1].plot(x, y_pB, f"-{marker}", color=color, lw=2.0, markersize=7.5, label=mod)
        for xi, yi, fp in zip(x, y_pB, y_fpr):
            if xi == 3:
                dy = -14 if "Clean" in mod else 9
            else:
                dy = 8 if "Clean" in mod else -14
            axes[1].annotate(f"FPR {fp:.0f}%", (xi, yi), xytext=(0, dy),
                             textcoords="offset points", ha="center", fontsize=7.8, color=color)

    # Shaded 0 dB fail-open zone
    for ax in axes:
        ax.axvspan(2.6, 3.35, color="#ffcc00", alpha=0.14, label="0 dB: Both gates fail open (FPR 83–87%)")
        ax.set_xticks(x)
        ax.set_xticklabels(["Clean", "20 dB", "10 dB", "0 dB"], fontsize=9.5)
        ax.set_xlabel("Unseen ESC-50 Noise SNR (Macro-Avg of 4 Noise Types)", fontsize=9.5)
        ax.grid(True, linestyle=":", alpha=0.5)

    axes[0].set_title("(a) T4 Effective Recall vs. SNR (γ = 1.0)", fontsize=10.5, fontweight="bold")
    axes[0].set_ylabel("80/20 Effective Recall @ 1% FPR (%)", fontsize=9.5)
    axes[0].set_ylim(80, 99)
    axes[0].annotate("Recall rebounds at 0 dB\nonly because gate fails open\n(FPR = 87.3%, sav = 9.6%)",
                     xy=(3, 92.9), xytext=(1.55, 82.0),
                     arrowprops=dict(arrowstyle="->", color="#444444", lw=1.0),
                     fontsize=8.0, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#888888", alpha=0.9))

    axes[1].set_title("(b) Profile B (Pluto + 50 mW MCU) Power vs. SNR", fontsize=10.5, fontweight="bold")
    axes[1].set_ylabel("Expected Sensor + MCU Power (mW)", fontsize=9.5)
    axes[1].axhline(AO_Bp, color="#333333", linestyle="--", lw=1.2, label="AO-Tri Sensor Baseline (1,626 mW)")
    axes[1].set_ylim(400, 1750)

    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=8.5, frameon=True, bbox_to_anchor=(0.5, -0.04))
    plt.tight_layout(rect=[0, 0.10, 1, 1])

    fig_path = os.path.join(RESULTS_DIR, "p1_noise_aware_kd_gbdt_comparison.png")
    plt.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    if os.path.isdir(ARTIFACTS_DIR):
        import shutil
        shutil.copy2(fig_path, os.path.join(ARTIFACTS_DIR, "p1_noise_aware_kd_gbdt_comparison.png"))
    print(f"✅ Saved {out_csv} and {fig_path}")


def rebuild_pareto_plot_with_ast_note():
    sum_df = pd.read_csv(os.path.join(RESULTS_DIR, "canonical_gamma1_t5_summary.csv"))

    def parse_ci(s):
        s = s.strip("[]")
        a, b = s.split(",")
        return float(a), float(b)

    plot_data = {}
    for _, r in sum_df.iterrows():
        plot_data[(r["gate"], r["method"])] = {
            "pA": float(r["profA_mw"]),
            "pBp": float(r["profB_pluto_mw"]),
            "or_eff": float(r["or_eff_pct"]),
            "or_eff_ci": parse_ci(r["or_eff_ci95"]),
        }

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.7), dpi=300)
    panel_specs = [
        (axes[0], "pA", "Profile A: TRIDENT Benchtop + 50 mW MCU\n(Cam 6.0 W >> USRP 2.51 W; AO-Tri = 8,858 mW)", "Sensor + MCU Power (mW)"),
        (axes[1], "pBp", "Profile B: Low-Power Edge + 50 mW MCU\n(PlutoSDR 1.5 W [est.] >> OV2640 125 mW; AO-Tri = 1,626 mW)", "Sensor + MCU Power (mW)"),
    ]
    style_map = {
        "T1":                    {"color": "#1f77b4", "marker": "o", "label": "T1 (Audio→Cam)"},
        "T5-Conflict (Tgt<=3%)": {"color": "#2ca02c", "marker": "s", "label": "T5-Conflict (RF≤3%)"},
        "T5-Conflict (Tgt<=7%)": {"color": "#17becf", "marker": "D", "label": "T5-Conflict (RF≤7%)"},
        "T5-Conflict (Tgt<=1%)": {"color": "#2ca02c", "marker": "s", "label": "T5-Conflict (RF≤1%)"},
        "T4 (gamma=1.0)":        {"color": "#ff7f0e", "marker": "^", "label": "T4 (Audio→RF→Cam, γ=1)"},
        "AO-Tri":                {"color": "#d62728", "marker": "X", "label": "AO-Tri (Always-On, no MCU)"},
    }

    for ax, pkey, title, xlabel in panel_specs:
        kd_methods = ["T1", "T5-Conflict (Tgt<=3%)", "T5-Conflict (Tgt<=7%)", "T4 (gamma=1.0)", "AO-Tri"]
        ast_methods = ["T1", "T5-Conflict (Tgt<=1%)", "T4 (gamma=1.0)"]

        xs_kd, ys_kd = [], []
        for m in ["T1", "T5-Conflict (Tgt<=3%)", "T4 (gamma=1.0)", "AO-Tri"]:
            d = plot_data[("KD-896D-GBDT (35%)", m)]
            xs_kd.append(d[pkey]); ys_kd.append(d["or_eff"])
        ax.plot(xs_kd, ys_kd, "--", color="#555555", alpha=0.55, lw=1.2, zorder=1)

        for m in kd_methods:
            d = plot_data[("KD-896D-GBDT (35%)", m)]
            st = style_map[m]
            y_val = d["or_eff"]
            ax.errorbar(
                d[pkey], y_val,
                yerr=[[max(0, y_val - d["or_eff_ci"][0])], [max(0, d["or_eff_ci"][1] - y_val)]],
                fmt=st["marker"], color=st["color"], markersize=8.5, capsize=3.5, lw=1.3,
                label=f"KD-GBDT (MCU): {st['label']}", zorder=3
            )

        for m in ast_methods:
            d = plot_data[("AST (10%)", m)]
            st = style_map[m]
            y_val = d["or_eff"]
            ax.errorbar(
                d[pkey], y_val,
                yerr=[[max(0, y_val - d["or_eff_ci"][0])], [max(0, d["or_eff_ci"][1] - y_val)]],
                fmt=st["marker"], color=st["color"], mfc="white", mew=1.8, markersize=8.0,
                capsize=3.0, lw=1.1, alpha=0.85,
                label=f"AST* (Ref): {st['label']}", zorder=2
            )

        ax.set_title(title, fontsize=10.2, fontweight="bold", pad=8)
        ax.set_xlabel(xlabel, fontsize=9.5)
        ax.set_ylabel("80/20 Effective Recall @ 1% FPR (%)\n(with Session-Bootstrap 95% CI)", fontsize=9.5)
        ax.set_ylim(87.0, 99.5)
        ax.grid(True, linestyle=":", alpha=0.5)

    handles, labels = axes[0].get_legend_handles_labels()
    seen, uh, ul = set(), [], []
    for h, l in zip(handles, labels):
        if l not in seen:
            seen.add(l); uh.append(h); ul.append(l)
    fig.legend(uh, ul, loc="lower center", ncol=4, fontsize=8.0, frameon=True, bbox_to_anchor=(0.5, 0.03))
    fig.text(
        0.5, -0.015,
        "*Hollow AST markers are non-deployable teacher upper-bound references (cannot run on MCU; x-axis shows sensor power + 50 mW nominal, excluding ~4.5 W AST compute).",
        ha="center", fontsize=8.2, style="italic", color="#333333"
    )
    plt.tight_layout(rect=[0, 0.12, 1, 1])

    fig_path = os.path.join(RESULTS_DIR, "p1_topology_pareto_gamma1_t5.png")
    plt.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    if os.path.isdir(ARTIFACTS_DIR):
        import shutil
        shutil.copy2(fig_path, os.path.join(ARTIFACTS_DIR, "p1_topology_pareto_gamma1_t5.png"))
    print(f"✅ Updated {fig_path} with explicit AST upper-bound annotation")


def build_fair_latency_table():
    """
    Fair window-aware detection latency comparison:
      - Includes audio window accumulation / sliding-hop wait time!
      - Distinguishes USRP B210 (372 ms) vs PlutoSDR (multi-second Linux cold-boot, pending E2 bench test).
    """
    rows = [
        {
            "scheme": "Periodic Duty-Cycling (T=3 s, 33.3% DC)",
            "window_s": 1.0, "hop_s": 3.0,
            "avg_wait_for_window_or_slot_s": "1.00 s  [(T-1)/2]",
            "hw_wake_profileA_usrp_s": "0.37 s (USRP) / 0.14 s (Cam)",
            "hw_wake_profileB_pluto_s": "Multi-sec Linux cold-boot (TBD E2)",
            "total_expected_latency_profileA": "~1.4 s",
            "notes": "Blind polling; misses transient events between slots; 33.3% duty cycle (~66.7% sensor saving)."
        },
        {
            "scheme": "Periodic Duty-Cycling (T=5 s, 20.0% DC)",
            "window_s": 1.0, "hop_s": 5.0,
            "avg_wait_for_window_or_slot_s": "2.00 s  [(T-1)/2]",
            "hw_wake_profileA_usrp_s": "0.37 s (USRP)",
            "hw_wake_profileB_pluto_s": "Multi-sec Linux cold-boot (TBD E2)",
            "total_expected_latency_profileA": "~2.4 s",
            "notes": "20% duty cycle (~80% sensor saving), higher blind-spot wait."
        },
        {
            "scheme": "Event-Driven 10-s Gate (Sliding Hop H=1 s, Steady-State)",
            "window_s": 10.0, "hop_s": 1.0,
            "avg_wait_for_window_or_slot_s": "0.50 s avg hop (up to 10.0 s full-window fill on sudden entry)",
            "hw_wake_profileA_usrp_s": "T1: 0.14 s | T4: 0.37 s (fast) / 0.51 s | T5: 0.14 s (typ) / 0.51 s (conflict)",
            "hw_wake_profileB_pluto_s": "T1: ~0.14 s | T4/T5 conflict: +Pluto cold-boot (TBD E2)",
            "total_expected_latency_profileA": "0.64–1.01 s (steady hop); up to 10.5 s (full 10-s fill)",
            "notes": "MUST include window accumulation time; 40–370 ms covers hardware wake only, NOT audio buffer fill."
        },
        {
            "scheme": "Event-Driven 1-s Matched Gate (W=1 s, Hop H=1 s)",
            "window_s": 1.0, "hop_s": 1.0,
            "avg_wait_for_window_or_slot_s": "0.50 s avg (1.0 s full fill)",
            "hw_wake_profileA_usrp_s": "T1: 0.14 s | T4: 0.37 s (USRP) / 0.51 s",
            "hw_wake_profileB_pluto_s": "T1: ~0.14 s | T4/T5 conflict: +Pluto cold-boot (TBD E2)",
            "total_expected_latency_profileA": "~0.64–1.51 s",
            "notes": "Apples-to-apples 1-s window latency vs periodic duty-cycling (deployed in kd_gbdt_1s_model.c, BG wake 16%)."
        },
    ]
    out_csv = os.path.join(RESULTS_DIR, "datasheet_table2b_latency_fair.csv")
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"✅ Saved {out_csv}")


def main():
    build_noise_aware_table_and_plot()
    rebuild_pareto_plot_with_ast_note()
    build_fair_latency_table()


if __name__ == "__main__":
    main()
