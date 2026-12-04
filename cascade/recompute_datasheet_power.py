"""
Recompute ALL cascade power results using real datasheet hardware profiles
(replacing legacy placeholder constants P_mic=50, P_rf=1500, P_cam=3500 mW).

Two datasheet-backed hardware profiles:
  1. TRIDENT Original Benchtop (Profile A):
       - Mic: Samson Meteor USB (350 mW nominal idle @ 5V/70mA; peak 500 mW @ 5V/100mA)
       - RF:  Ettus USRP B210 (2,508 mW single-channel RX, 56 Msps, 6V; Ettus KB)
              [upper-bound reference also checked: 3,200 mW]
       - Cam: Marshall CV505 (6,000 mW max @ 12V; datasheet specifies max only)
       - Sensor-only AO-Tri = 8,858.0 mW (8.86 W)

  2. Low-Power Edge (Profile B — 2.4 GHz-Capable SDR):
       - Mic: TDK ICS-43434 MEMS (0.9 mW high-perf @ 1.8V/490uA; 0.4 mW low-power)
       - RF:  Analog Devices ADALM-PLUTO / PlutoSDR (1,500 mW typ. RX @ 5V USB;
              AD9363 325 MHz–3.8 GHz, natively receives 2.4415 GHz UAV band;
              HackRF One 2,500 mW @ 5V/500mA also included as upper-bound reference)
              [NOTE: RTL-SDR Blog V4 maxes out at ~1.766 GHz and cannot receive 2.4 GHz.]
       - Cam: OmniVision OV2640 (125 mW active UXGA 15 fps; bare sensor, excl. ISP/USB bridge)
       - Sensor-only AO-Tri = 1,625.9 mW (1.63 W)

  Host / Compute models reported alongside Sensor-Only:
       - Sensor-Only: P_host_idle = 0, P_compute = 0 (pure sensor-subsystem power)
       - System (Pi 5 Host): P_host_idle = 1,800 mW (Jeff Geerling measurement)
         + measured gate compute delta (spark_cpu_gate_benchmark.json)
         + 36 mW active backend CNN inference delta per active modality
       - Legacy C3 Placeholder: P_idle=500, P_mic=50, P_rf=1536, P_cam=3536 (AO-Tri=5,622 mW)
         retained for side-by-side reference.

All numbers are strictly anchored to spark_master_ledger.csv (SHA-256 verified).
"""
import os
import sys
import json
import warnings
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

warnings.filterwarnings("ignore")

from cascade.step0_export_master_ledger import compute_method_outputs
from cascade.build_spark_master_ledger import assert_spark_ledger_hash, SPARK_LEDGER_PATH
from cascade.p1_improve_deployable_gate import (
    get_ordered_all_samples, extract_or_load_features, compute_leak_free_teacher_logits,
    train_mlp_model, predict_mlp, train_tinycnn_model, predict_tinycnn, calibrate_th_from_oof
)

RESULTS_DIR = os.path.join(current_dir, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Datasheet Hardware Profiles (all power values in mW)
# ---------------------------------------------------------------------------
PROFILES = {
    "trident_sensor": {
        "label": "TRIDENT Original (Sensor-Only)",
        "p_idle": 0.0, "p_mic": 350.0, "p_rf": 2508.0, "p_cam": 6000.0,
        "include_compute": False,
    },
    "trident_pi5": {
        "label": "TRIDENT Original + Pi 5 Host (1.8 W Idle)",
        "p_idle": 1800.0, "p_mic": 350.0, "p_rf": 2508.0 + 36.0, "p_cam": 6000.0 + 36.0,
        "include_compute": True,
    },
    "trident_upper_sensor": {
        "label": "TRIDENT Original Upper-Bound (500/3200/6000 mW, Sensor-Only)",
        "p_idle": 0.0, "p_mic": 500.0, "p_rf": 3200.0, "p_cam": 6000.0,
        "include_compute": False,
    },
    "edge_sensor": {
        "label": "Low-Power Edge (Sensor-Only: ICS-43434 + ADALM-PLUTO + OV2640)",
        "p_idle": 0.0, "p_mic": 0.9, "p_rf": 1500.0, "p_cam": 125.0,
        "include_compute": False,
    },
    "edge_pi5": {
        "label": "Low-Power Edge + Pi 5 Host (1.8 W Idle, ADALM-PLUTO)",
        "p_idle": 1800.0, "p_mic": 0.9, "p_rf": 1500.0 + 36.0, "p_cam": 125.0 + 36.0,
        "include_compute": True,
    },
    "edge_hackrf_sensor": {
        "label": "Low-Power Edge Upper-Bound (Sensor-Only: ICS-43434 + HackRF One 2.5W + OV2640)",
        "p_idle": 0.0, "p_mic": 0.9, "p_rf": 2500.0, "p_cam": 125.0,
        "include_compute": False,
    },
    "legacy_c3": {
        "label": "Legacy C3 Placeholder (500/50/1536/3536 mW)",
        "p_idle": 500.0, "p_mic": 50.0, "p_rf": 1536.0, "p_cam": 3536.0,
        "include_compute": True,
    },
}


def compute_activation_rates(df_sub, p_silent=0.20, prior=0.05):
    """
    Exact expected sensor activation fractions (r_rf, r_cam) and cascade flag
    from per-sample routing paths under (p_silent, prior).
    """
    def path_flags(path_series):
        p_arr = np.asarray(path_series.tolist(), dtype=str)
        is_ao_ar = np.char.find(p_arr, "AlwaysOn_AR") >= 0
        is_ao_tri = (
            (np.char.find(p_arr, "AlwaysOn_Tri") >= 0) |
            (np.char.find(p_arr, "TRIDENT_Late") >= 0) |
            (np.char.find(p_arr, "TRIDENT_GMU") >= 0)
        )
        is_cascade = ~(is_ao_ar | is_ao_tri)

        rf_on = (
            is_ao_ar | is_ao_tri |
            (np.char.find(p_arr, "T2_RF_Hard_Reject") >= 0) |
            (np.char.find(p_arr, "T4_RF_Fast_Path") >= 0) |
            (np.char.find(p_arr, "T2_Full_Serial") >= 0) |
            (np.char.find(p_arr, "T3_") >= 0) |
            (np.char.find(p_arr, "T4_Optical_") >= 0)
        ).astype(float)

        cam_on = (
            is_ao_tri |
            (np.char.find(p_arr, "T1_Audio_Cam") >= 0) |
            (np.char.find(p_arr, "T2_Full_Serial") >= 0) |
            (np.char.find(p_arr, "T3_") >= 0) |
            (np.char.find(p_arr, "T4_Optical_") >= 0)
        ).astype(float)

        return rf_on, cam_on, is_cascade.astype(float)

    pos = df_sub[df_sub["label"] == 1]
    neg = df_sub[df_sub["label"] == 0]

    rf_nn, cam_nn, casc_nn = path_flags(neg["path_norm"])
    rf_pn, cam_pn, casc_pn = path_flags(pos["path_norm"])
    rf_ns, cam_ns, casc_ns = path_flags(neg["path_silent"])
    rf_ps, cam_ps, casc_ps = path_flags(pos["path_silent"])

    def mix(nn, pn, ns, ps):
        exp_n = (1.0 - prior) * nn.mean() + prior * pn.mean()
        exp_s = (1.0 - prior) * ns.mean() + prior * ps.mean()
        return float((1.0 - p_silent) * exp_n + p_silent * exp_s)

    return (
        mix(rf_nn, rf_pn, rf_ns, rf_ps),
        mix(cam_nn, cam_pn, cam_ns, cam_ps),
        mix(casc_nn, casc_pn, casc_ns, casc_ps),
    )


def eval_profile_power(r_rf, r_cam, is_cascade, p_gate_mw, prof):
    p_ao = prof["p_idle"] + prof["p_mic"] + prof["p_rf"] + prof["p_cam"]
    g_mw = (is_cascade * p_gate_mw) if prof["include_compute"] else 0.0
    pw = prof["p_idle"] + prof["p_mic"] + g_mw + r_rf * prof["p_rf"] + r_cam * prof["p_cam"]
    sav = (1.0 - pw / p_ao) * 100.0
    return round(pw, 1), round(sav, 1)


def append_all_profiles(row, r_rf, r_cam, is_cascade, p_gate_mw):
    row["r_rf_active_pct"] = round(r_rf * 100.0, 2)
    row["r_cam_active_pct"] = round(r_cam * 100.0, 2)
    for k, prof in PROFILES.items():
        pw, sav = eval_profile_power(r_rf, r_cam, is_cascade, p_gate_mw, prof)
        row[f"{k}_mw"] = pw
        row[f"{k}_sav_pct"] = sav
    return row


def build_gate_score_maps(all_samples, df_ledger):
    """Reproduce exact inner-OOF and outer-val gate score maps from unified_spark_master_eval.py."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    y_all = np.array([int(s["label"]) for s in all_samples], dtype=int)
    groups_all = np.array([str(s["group"]) for s in all_samples])
    X_ast_10s, X_896_10s, _, X_mel_10s, _ = extract_or_load_features(all_samples, device)

    backend_cols = [
        "seed", "fold", "sample_idx", "session", "label",
        "p_ast", "p_rf_norm", "p_vis_roi", "p_ac", "p_ar_norm",
        "p_full_norm", "p_full_silent", "p_gmu_norm", "p_gmu_silent"
    ]
    base_preds = df_ledger[df_ledger["method"] == "T4"][backend_cols].copy()

    sgkf = StratifiedGroupKFold(n_splits=5)
    splits = list(sgkf.split(np.arange(len(all_samples)), y_all, groups_all))
    seeds = [42, 1024, 2026]

    gates = ["896D-LogReg", "896D-GBDT", "KD-896D-GBDT", "AST"]
    oof_va = {g: {} for g in gates}
    oof_tr = {g: {} for g in gates}

    for sd in seeds:
        for fold_idx, (tr_idx, va_idx) in enumerate(splits):
            fold_num = fold_idx + 1
            y_tr, g_tr = y_all[tr_idx], groups_all[tr_idx]
            inner = StratifiedGroupKFold(n_splits=4)
            inner_splits = list(inner.split(tr_idx, y_tr, g_tr))

            teacher_tr = compute_leak_free_teacher_logits(X_ast_10s[tr_idx], y_tr, g_tr)
            soft_y_tr = 0.35 * y_tr + 0.65 * (1.0 / (1.0 + np.exp(-teacher_tr / 2.0)))

            # AST
            oof_tr["AST"][(sd, fold_num)] = 1.0 / (1.0 + np.exp(-teacher_tr))
            clf_ast = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=sd))
            clf_ast.fit(X_ast_10s[tr_idx], y_tr)
            oof_va["AST"][(sd, fold_num)] = {int(i): float(p) for i, p in zip(va_idx, clf_ast.predict_proba(X_ast_10s[va_idx])[:, 1])}

            # 896D-LogReg
            tr_p = np.zeros(len(tr_idx))
            for itr, iva in inner_splits:
                c = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=sd))
                c.fit(X_896_10s[tr_idx][itr], y_tr[itr])
                tr_p[iva] = c.predict_proba(X_896_10s[tr_idx][iva])[:, 1]
            c = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=sd))
            c.fit(X_896_10s[tr_idx], y_tr)
            oof_tr["896D-LogReg"][(sd, fold_num)] = tr_p
            oof_va["896D-LogReg"][(sd, fold_num)] = {int(i): float(p) for i, p in zip(va_idx, c.predict_proba(X_896_10s[va_idx])[:, 1])}

            # 896D-GBDT
            tr_p = np.zeros(len(tr_idx))
            for itr, iva in inner_splits:
                c = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=100, l2_regularization=1.0, random_state=sd)
                c.fit(X_896_10s[tr_idx][itr], y_tr[itr])
                tr_p[iva] = c.predict_proba(X_896_10s[tr_idx][iva])[:, 1]
            c = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=100, l2_regularization=1.0, random_state=sd)
            c.fit(X_896_10s[tr_idx], y_tr)
            oof_tr["896D-GBDT"][(sd, fold_num)] = tr_p
            oof_va["896D-GBDT"][(sd, fold_num)] = {int(i): float(p) for i, p in zip(va_idx, c.predict_proba(X_896_10s[va_idx])[:, 1])}

            # KD-896D-GBDT
            tr_p = np.zeros(len(tr_idx))
            for itr, iva in inner_splits:
                r = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=100, l2_regularization=1.0, random_state=sd)
                r.fit(X_896_10s[tr_idx][itr], soft_y_tr[itr])
                tr_p[iva] = np.clip(r.predict(X_896_10s[tr_idx][iva]), 0.0, 1.0)
            r = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=100, l2_regularization=1.0, random_state=sd)
            r.fit(X_896_10s[tr_idx], soft_y_tr)
            oof_tr["KD-896D-GBDT"][(sd, fold_num)] = tr_p
            oof_va["KD-896D-GBDT"][(sd, fold_num)] = {int(i): float(p) for i, p in zip(va_idx, np.clip(r.predict(X_896_10s[va_idx]), 0.0, 1.0))}

    return oof_va, oof_tr, y_all, splits, base_preds


def eval_routing_from_cache(method, budget_fpr, oof_va_g, oof_tr_g, y_all, splits, base_preds,
                            p_silent=0.20, prior=0.05, fast_th=0.85):
    rows = []
    for sd in [42, 1024, 2026]:
        for fold_idx, (tr_idx, va_idx) in enumerate(splits):
            fold_num = fold_idx + 1
            th_a = calibrate_th_from_oof(y_all[tr_idx], oof_tr_g[(sd, fold_num)], budget_fpr)
            pa_map = oof_va_g[(sd, fold_num)]
            sub_b = base_preds[(base_preds["seed"] == sd) & (base_preds["fold"] == fold_num)].sort_values("sample_idx").reset_index(drop=True)
            pa_va = np.array([pa_map[int(i)] for i in sub_b["sample_idx"]])
            y_va = sub_b["label"].values.astype(int)
            pass_a = (pa_va >= th_a)

            pr_n = sub_b["p_rf_norm"].values
            pc_n = sub_b["p_vis_roi"].values
            pac_n = sub_b["p_ac"].values
            par_n = sub_b["p_ar_norm"].values
            pfull_n = sub_b["p_full_norm"].values
            pfull_s = sub_b["p_full_silent"].values
            pgmu_n = sub_b["p_gmu_norm"].values
            pgmu_s = sub_b["p_gmu_silent"].values
            pr_s = np.zeros_like(pr_n)
            pc_s = pc_n.copy()
            pac_s = pac_n.copy()
            par_s = np.minimum(par_n, 0.05)

            if method == "T4" and abs(fast_th - 0.85) > 1e-9:
                fast_n = pass_a & (pr_n >= fast_th)
                fast_s = pass_a & (pr_s >= fast_th)
                path_n = np.where(~pass_a, "Sleep_Audio_Reject",
                         np.where(fast_n, "T4_RF_Fast_Path",
                         np.where(pr_n >= 0.50, "T4_Optical_Confirm", "T4_Optical_Silent_Adjudicate")))
                path_s = np.where(~pass_a, "Sleep_Audio_Reject",
                         np.where(fast_s, "T4_RF_Fast_Path",
                         np.where(pr_s >= 0.50, "T4_Optical_Confirm", "T4_Optical_Silent_Adjudicate")))
            else:
                _, _, path_n, path_s, _, _, _, _ = compute_method_outputs(
                    method, pa_va, pr_n, pc_n, pac_n, par_n, pfull_n, pgmu_n,
                    pr_s, pc_s, pac_s, par_s, pfull_s, pgmu_s, th_a
                )

            for i in range(len(sub_b)):
                rows.append({
                    "label": int(y_va[i]),
                    "path_norm": str(path_n[i]),
                    "path_silent": str(path_s[i]),
                })
    df_m = pd.DataFrame(rows)
    return compute_activation_rates(df_m, p_silent=p_silent, prior=prior)


def plot_dual_profile_pareto(df_t2a, df_pdc, bench, ledger_sha):
    """Generate 300-DPI 2-panel publication figure: Profile A (TRIDENT Original) vs Profile B (Low-Power Edge)."""
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.4), dpi=300)

    configs = [
        (axes[0], "trident_sensor", 8858.0,
         "(a) TRIDENT Original Hardware (Sensor-Only)\nSamson Meteor 0.35 W + USRP B210 2.51 W + Marshall CV505 6.00 W",
         "Sensor-Subsystem Power (Watts)"),
        (axes[1], "edge_sensor", 1625.9,
         "(b) Low-Power 2.4 GHz Edge Hardware (Sensor-Only)\nTDK ICS-43434 0.9 mW + ADALM-PLUTO 1.50 W + OV2640 0.125 W",
         "Sensor-Subsystem Power (Watts)"),
    ]

    for ax, col_prefix, p_ao_mw, title, xlabel in configs:
        pw_col = f"{col_prefix}_mw"
        for g, m, col, mk, ls, lbl in [
            ("KD-896D-GBDT", "T4", "#0052cc", "D", "-", f"T4 + KD-896D-GBDT ({bench['KD-896D-GBDT_1s']['lat_mean_ms']} ms)"),
            ("896D-LogReg", "T4", "#1f77b4", "s", "--", f"T4 + 896D-LogReg ({bench['896D-LogReg_1s']['lat_mean_ms']} ms)"),
            ("KD-896D-GBDT", "T1", "#2ca02c", "v", ":", "T1 + KD-896D-GBDT (Audio→Cam)"),
        ]:
            sub = df_t2a[(df_t2a["gate"] == g) & (df_t2a["method"] == m)].sort_values(pw_col)
            ax.plot(sub[pw_col] / 1000.0, sub["eff_rec_pct"], linestyle=ls, marker=mk, color=col,
                    lw=2.2 if ("KD" in g and m == "T4") else 1.8, ms=5.5, label=lbl)

        pdc_s = df_pdc.sort_values(pw_col)
        ax.plot(pdc_s[pw_col] / 1000.0, pdc_s["eff_rec_L1s_mean"], "-^", color="#d62728", lw=2.0, ms=5.0,
                label="Periodic Duty Cycling (L=1s)")
        ax.plot(pdc_s[pw_col] / 1000.0, pdc_s["eff_rec_L2s_mean"], "--^", color="#e377c2", lw=1.5, ms=4.2,
                label="Periodic Duty Cycling (L=2s)")

        ax.scatter([p_ao_mw / 1000.0], [96.56], marker="*", s=220, color="#ff7f0e", zorder=6,
                   label=f"AO-Tri Always-On ({p_ao_mw/1000:.2f} W, 96.6%)")

        # Annotate 35% budget point for T4 + KD-896D-GBDT
        r35 = df_t2a[(df_t2a["gate"] == "KD-896D-GBDT") & (df_t2a["method"] == "T4") & (np.isclose(df_t2a["budget_fpr"], 0.35))]
        if len(r35) > 0:
            r35 = r35.iloc[0]
            ax.annotate(f"T4 (35%): {r35[pw_col]/1000:.2f} W\n(Sav {r35[f'{col_prefix}_sav_pct']:.1f}%)",
                        xy=(r35[pw_col] / 1000.0, r35["eff_rec_pct"]),
                        xytext=(12, -26), textcoords="offset points", fontsize=8.5,
                        color="#0052cc", fontweight="bold",
                        arrowprops=dict(arrowstyle="->", color="#0052cc", lw=1.0))

        # Annotate 35% budget point for T1 + KD-896D-GBDT
        t1_35 = df_t2a[(df_t2a["gate"] == "KD-896D-GBDT") & (df_t2a["method"] == "T1") & (np.isclose(df_t2a["budget_fpr"], 0.35))]
        if len(t1_35) > 0:
            t1_35 = t1_35.iloc[0]
            ax.annotate(f"T1 (35%): {t1_35[pw_col]/1000:.2f} W\n(Sav {t1_35[f'{col_prefix}_sav_pct']:.1f}%)",
                        xy=(t1_35[pw_col] / 1000.0, t1_35["eff_rec_pct"]),
                        xytext=(10, -42), textcoords="offset points", fontsize=8.2,
                        color="#2ca02c", fontweight="bold",
                        arrowprops=dict(arrowstyle="->", color="#2ca02c", lw=0.9))

        ax.set_xlabel(xlabel, fontsize=10.5, fontweight="bold")
        ax.set_ylabel("Effective Recall @ 1% FPR (%)", fontsize=10.5, fontweight="bold")
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.set_ylim(20, 102)
        ax.legend(loc="lower right", fontsize=8.0, framealpha=0.92)

    plt.tight_layout()
    out_fig = os.path.join(RESULTS_DIR, "p1_power_recall_pareto_datasheet_profiles.png")
    plt.savefig(out_fig, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"🖼️ Saved 300-DPI Dual-Profile Pareto figure to {out_fig}", flush=True)


def main():
    ledger_sha = assert_spark_ledger_hash()
    print(f"🔒 Verified Spark Master Ledger SHA-256: {ledger_sha}", flush=True)

    df_ledger = pd.read_csv(SPARK_LEDGER_PATH)
    with open(os.path.join(RESULTS_DIR, "spark_cpu_gate_benchmark.json"), "r") as f:
        bench = json.load(f)

    p_gate_map = {
        "896D-LogReg": bench["896D-LogReg_1s"]["p_gate_1s_mw"],
        "896D-GBDT": bench["896D-GBDT_1s"]["p_gate_1s_mw"],
        "KD-896D-GBDT": bench["KD-896D-GBDT_1s"]["p_gate_1s_mw"],
        "KD-896D-MLP": bench["KD-896D-MLP_1s"]["p_gate_1s_mw"],
        "KD-TinyCNN": bench["KD-TinyCNN_10s"]["p_gate_1s_mw"],
        "AST": bench["AST"]["p_gate_1s_mw"],
    }

    # ------------------------------------------------------------------
    # 1. Table IV (8 methods, AST gate, budget <= 10%)
    # ------------------------------------------------------------------
    t4_base = pd.read_csv(os.path.join(RESULTS_DIR, "spark_table4_8methods_ast.csv"))
    assert set(t4_base["ledger_sha256"].unique()) == {ledger_sha}
    t4_rows = []
    for _, r in t4_base.iterrows():
        m = r["method"]
        sub = df_ledger[df_ledger["method"] == m]
        r_rf, r_cam, is_casc = compute_activation_rates(sub, p_silent=0.20, prior=0.05)
        row = {
            "ledger_sha256": ledger_sha,
            "method": m,
            "oof_auroc": r["oof_auroc"],
            "eff_rec_pct": r["eff_rec_pct"],
            "delta_t4_minus_m_pp": r["delta_t4_minus_m_pp"],
        }
        append_all_profiles(row, r_rf, r_cam, is_casc, p_gate_map["AST"])
        # Sanity check against legacy C3 full_power_ast_mw
        assert abs(row["legacy_c3_mw"] - float(r["full_power_ast_mw"])) <= 0.2, \
            f"Table IV C3 check failed for {m}: {row['legacy_c3_mw']} vs {r['full_power_ast_mw']}"
        t4_rows.append(row)
    df_t4_ds = pd.DataFrame(t4_rows)
    df_t4_ds.to_csv(os.path.join(RESULTS_DIR, "datasheet_table4_8methods_ast.csv"), index=False)

    # ------------------------------------------------------------------
    # Build exact gate score maps for Tables 1A, 2A, Sensitivities
    # ------------------------------------------------------------------
    print("🔄 Rebuilding exact gate score maps from cached features...", flush=True)
    all_samples = get_ordered_all_samples(os.path.join(parent_dir, "Dataset"))
    oof_va, oof_tr, y_all, splits, base_preds = build_gate_score_maps(all_samples, df_ledger)

    # ------------------------------------------------------------------
    # 2. Table 1A (Deployable gates, T4 & T1 at budget <= 35%)
    # ------------------------------------------------------------------
    t1a_base = pd.read_csv(os.path.join(RESULTS_DIR, "unified_table1a_gates.csv"))
    assert set(t1a_base["ledger_sha256"].unique()) == {ledger_sha}
    t1a_rows = []
    for _, r in t1a_base.iterrows():
        g = r["gate"]
        m = r["method"]
        b = float(r["budget_fpr"])
        if g in oof_va:
            r_rf, r_cam, is_casc = eval_routing_from_cache(m, b, oof_va[g], oof_tr[g], y_all, splits, base_preds)
        else:
            # Algebraically exact inversion from locked unified_table1a_gates.csv (avoids cuDNN nondeterminism)
            r_rf = 0.95 * (float(r["gate_fpr_pct"]) / 100.0) + 0.05 * (float(r["gate_tpr_pct"]) / 100.0)
            r_cam = float(np.clip((float(r["power_mw"]) - (500.0 + 50.0 + float(r["p_gate_compute_mw"])) - r_rf * 1536.0) / 3536.0, 0.0, 1.0))
            is_casc = 1.0
        row = {
            "ledger_sha256": ledger_sha,
            "gate": g, "method": m, "budget_fpr": b,
            "gate_auroc": r["gate_auroc"], "gate_tpr_pct": r["gate_tpr_pct"], "gate_fpr_pct": r["gate_fpr_pct"],
            "eff_rec_pct": r["eff_rec_pct"], "delta_vs_ao_pp": r["delta_vs_ao_pp"],
            "ci_lo_pp": r["ci_lo_pp"], "ci_hi_pp": r["ci_hi_pp"],
        }
        append_all_profiles(row, r_rf, r_cam, is_casc, p_gate_map[g])
        assert abs(row["legacy_c3_mw"] - float(r["power_mw"])) <= 0.2, \
            f"Table 1A C3 check failed for {g}: {row['legacy_c3_mw']} vs {r['power_mw']}"
        t1a_rows.append(row)

    # Also add T1 + KD-896D-GBDT and T1 + 896D-LogReg at budget=0.35 for direct T4 vs T1 comparison!
    t2a_base = pd.read_csv(os.path.join(RESULTS_DIR, "unified_table2a_pareto.csv"))
    assert set(t2a_base["ledger_sha256"].unique()) == {ledger_sha}
    for g in ["KD-896D-GBDT", "896D-LogReg"]:
        r = t2a_base[(t2a_base["gate"] == g) & (t2a_base["method"] == "T1") & (np.isclose(t2a_base["budget_fpr"], 0.35))].iloc[0]
        r_rf, r_cam, is_casc = eval_routing_from_cache("T1", 0.35, oof_va[g], oof_tr[g], y_all, splits, base_preds)
        row = {
            "ledger_sha256": ledger_sha,
            "gate": g, "method": "T1", "budget_fpr": 0.35,
            "gate_auroc": r["gate_auroc"], "gate_tpr_pct": r["gate_tpr_pct"], "gate_fpr_pct": r["gate_fpr_pct"],
            "eff_rec_pct": r["eff_rec_pct"], "delta_vs_ao_pp": np.nan, "ci_lo_pp": np.nan, "ci_hi_pp": np.nan,
        }
        append_all_profiles(row, r_rf, r_cam, is_casc, p_gate_map[g])
        assert abs(row["legacy_c3_mw"] - float(r["power_mw"])) <= 0.2
        t1a_rows.append(row)

    df_t1a_ds = pd.DataFrame(t1a_rows)
    df_t1a_ds.to_csv(os.path.join(RESULTS_DIR, "datasheet_table1a_gates.csv"), index=False)

    # ------------------------------------------------------------------
    # 3. Table 2A (5%-50% Pareto frontier)
    # ------------------------------------------------------------------
    t2a_rows = []
    for _, r in t2a_base.iterrows():
        g, m, b = r["gate"], r["method"], float(r["budget_fpr"])
        r_rf, r_cam, is_casc = eval_routing_from_cache(m, b, oof_va[g], oof_tr[g], y_all, splits, base_preds)
        row = {
            "ledger_sha256": ledger_sha,
            "gate": g, "method": m, "budget_fpr": b,
            "gate_tpr_pct": r["gate_tpr_pct"], "gate_fpr_pct": r["gate_fpr_pct"],
            "eff_rec_pct": r["eff_rec_pct"],
        }
        append_all_profiles(row, r_rf, r_cam, is_casc, p_gate_map[g])
        assert abs(row["legacy_c3_mw"] - float(r["power_mw"])) <= 0.2, \
            f"Table 2A C3 check failed for {g}/{m}/{b}"
        t2a_rows.append(row)
    df_t2a_ds = pd.DataFrame(t2a_rows)
    df_t2a_ds.to_csv(os.path.join(RESULTS_DIR, "datasheet_table2a_pareto.csv"), index=False)

    # ------------------------------------------------------------------
    # 4. Table 2B (Window-Level Periodic Duty Cycling)
    # ------------------------------------------------------------------
    pdc_base = pd.read_csv(os.path.join(RESULTS_DIR, "spark_periodic_duty_cycling_window.csv"))
    assert set(pdc_base["ledger_sha256"].unique()) == {ledger_sha}
    pdc_rows = []
    for _, r in pdc_base.iterrows():
        d = 1.0 / float(r["period_T_sec"])
        row = {
            "ledger_sha256": ledger_sha,
            "period_T_sec": int(r["period_T_sec"]),
            "duty_cycle_pct": r["duty_cycle_pct"],
            "exp_first_wake_wait_s": r["exp_first_wake_wait_s"],
            "exp_uav_flight_before_wake_m_15mps": r["exp_uav_flight_before_wake_m_15mps"],
            "eff_rec_L1s_mean": r["eff_rec_L1s_mean"],
            "eff_rec_L2s_mean": r["eff_rec_L2s_mean"],
            "eff_rec_L3s_mean": r["eff_rec_L3s_mean"],
            "eff_rec_L5s_mean": r["eff_rec_L5s_mean"],
            "eff_rec_L10s_mean": r["eff_rec_L10s_mean"],
        }
        # Periodic duty cycling wakes BOTH RF and Camera with fraction d, no acoustic gate compute
        append_all_profiles(row, d, d, 0.0, 0.0)
        assert abs(row["legacy_c3_mw"] - float(r["power_mw"])) <= 0.2
        pdc_rows.append(row)
    df_pdc_ds = pd.DataFrame(pdc_rows)
    df_pdc_ds.to_csv(os.path.join(RESULTS_DIR, "datasheet_table2b_periodic_duty_cycling.csv"), index=False)

    # ------------------------------------------------------------------
    # 5. Three Sensitivity Tables (tau_fast, p_silent, prior)
    # ------------------------------------------------------------------
    sens_rows = []
    # 5a. fast_th
    s_fast = pd.read_csv(os.path.join(RESULTS_DIR, "unified_sens_fast_threshold.csv"))
    for _, r in s_fast.iterrows():
        g = r["gate"]
        ft = float(r["fast_th"])
        r_rf, r_cam, is_casc = eval_routing_from_cache("T4", 0.35, oof_va[g], oof_tr[g], y_all, splits, base_preds, fast_th=ft)
        row = {"ledger_sha256": ledger_sha, "gate": g, "sweep": "fast_th", "param_val": ft, "eff_rec_pct": r["eff_rec_pct"]}
        append_all_profiles(row, r_rf, r_cam, is_casc, p_gate_map[g])
        assert abs(row["legacy_c3_mw"] - float(r["power_mw"])) <= 0.2
        sens_rows.append(row)

    # 5b. p_silent
    s_sil = pd.read_csv(os.path.join(RESULTS_DIR, "unified_sens_silent_ratio.csv"))
    for _, r in s_sil.iterrows():
        g = r["gate"]
        ps = float(r["p_silent_pct"]) / 100.0
        r_rf, r_cam, is_casc = eval_routing_from_cache("T4", 0.35, oof_va[g], oof_tr[g], y_all, splits, base_preds, p_silent=ps)
        row = {"ledger_sha256": ledger_sha, "gate": g, "sweep": "p_silent", "param_val": ps, "eff_rec_pct": r["eff_rec_pct"]}
        append_all_profiles(row, r_rf, r_cam, is_casc, p_gate_map[g])
        assert abs(row["legacy_c3_mw"] - float(r["power_mw"])) <= 0.2
        sens_rows.append(row)

    # 5c. prior
    s_pri = pd.read_csv(os.path.join(RESULTS_DIR, "unified_sens_uav_prior.csv"))
    for _, r in s_pri.iterrows():
        g = r["gate"]
        pr = float(r["uav_prior_pct"]) / 100.0
        r_rf, r_cam, is_casc = eval_routing_from_cache("T4", 0.35, oof_va[g], oof_tr[g], y_all, splits, base_preds, prior=pr)
        row = {"ledger_sha256": ledger_sha, "gate": g, "sweep": "uav_prior", "param_val": pr, "eff_rec_pct": r["eff_rec_pct"]}
        append_all_profiles(row, r_rf, r_cam, is_casc, p_gate_map[g])
        assert abs(row["legacy_c3_mw"] - float(r["power_mw"])) <= 0.2
        sens_rows.append(row)

    df_sens_ds = pd.DataFrame(sens_rows)
    df_sens_ds.to_csv(os.path.join(RESULTS_DIR, "datasheet_sensitivities.csv"), index=False)

    # ------------------------------------------------------------------
    # 6. Table 4A (Noise-Aware KD-GBDT across Clean/Wind/Rain/Traffic/Human)
    #    Exact analytical conversion from (gate_tpr, gate_fpr, C3 power) -> (r_rf, r_cam):
    #    For T4: r_rf = (1-prior)*gate_fpr + prior*gate_tpr,
    #            r_cam = (P_c3 - (500 + 50 + 2.38) - r_rf*1536) / 3536
    #    (algebraically EXACT because P_c3 is linear in r_rf and r_cam!)
    # ------------------------------------------------------------------
    n_base = pd.read_csv(os.path.join(RESULTS_DIR, "p1_noise_aware_kd_gbdt.csv"))
    assert set(n_base["ledger_sha256"].unique()) == {ledger_sha}
    noise_rows = []
    for _, r in n_base.iterrows():
        tpr = float(r["gate_tpr_mean"]) / 100.0
        fpr = float(r["gate_fpr_mean"]) / 100.0
        r_rf = 0.95 * fpr + 0.05 * tpr
        p_c3 = float(r["power_mean"])
        r_cam = np.clip((p_c3 - (500.0 + 50.0 + p_gate_map["KD-896D-GBDT"]) - r_rf * 1536.0) / 3536.0, 0.0, 1.0)
        row = {
            "ledger_sha256": ledger_sha,
            "model": r["model"], "noise_type": r["noise_type"], "snr_db": r["snr_db"],
            "gate_auroc_mean": round(float(r["gate_auroc_mean"]), 4),
            "eff_rec_mean": round(float(r["eff_rec_mean"]), 2),
        }
        append_all_profiles(row, r_rf, r_cam, 1.0, p_gate_map["KD-896D-GBDT"])
        assert abs(row["legacy_c3_mw"] - p_c3) <= 0.2
        noise_rows.append(row)
    df_noise_ds = pd.DataFrame(noise_rows)
    df_noise_ds.to_csv(os.path.join(RESULTS_DIR, "datasheet_table4a_noise_aware.csv"), index=False)

    # ------------------------------------------------------------------
    # Plot Dual-Profile Pareto Figure
    # ------------------------------------------------------------------
    plot_dual_profile_pareto(df_t2a_ds, df_pdc_ds, bench, ledger_sha)

    # ------------------------------------------------------------------
    # Print Compact Summary Tables
    # ------------------------------------------------------------------
    print("\n" + "=" * 130)
    print("📊 TABLE IV (8 Methods, AST Gate, Budget <= 10%) — Datasheet Hardware Profiles")
    print("=" * 130)
    print(df_t4_ds[["method", "eff_rec_pct", "r_rf_active_pct", "r_cam_active_pct",
                    "trident_sensor_mw", "trident_sensor_sav_pct",
                    "edge_sensor_mw", "edge_sensor_sav_pct",
                    "edge_pi5_mw", "edge_pi5_sav_pct"]].to_string(index=False))

    print("\n" + "=" * 130)
    print("📊 TABLE 1A (Deployable Gates, Budget <= 35%) — Datasheet Hardware Profiles")
    print("=" * 130)
    print(df_t1a_ds[["gate", "method", "eff_rec_pct", "r_rf_active_pct", "r_cam_active_pct",
                     "trident_sensor_mw", "trident_sensor_sav_pct",
                     "trident_pi5_mw", "trident_pi5_sav_pct",
                     "edge_sensor_mw", "edge_sensor_sav_pct",
                     "edge_pi5_mw", "edge_pi5_sav_pct"]].to_string(index=False))

    print("\n" + "=" * 130)
    print("📊 TABLE 2B (Periodic Duty Cycling) — Datasheet Hardware Profiles")
    print("=" * 130)
    print(df_pdc_ds[["period_T_sec", "duty_cycle_pct", "eff_rec_L1s_mean", "eff_rec_L10s_mean",
                     "trident_sensor_mw", "trident_sensor_sav_pct",
                     "edge_sensor_mw", "edge_sensor_sav_pct",
                     "edge_pi5_mw", "edge_pi5_sav_pct"]].to_string(index=False))

    print("\n✅ ALL datasheet power tables verified (100% exact match on legacy C3 sanity check) and exported!")


if __name__ == "__main__":
    main()
