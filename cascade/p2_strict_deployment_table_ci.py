import os
import sys
import json
import warnings
import numpy as np
import pandas as pd

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

warnings.filterwarnings("ignore")

from cascade.build_spark_master_ledger import assert_spark_ledger_hash, SPARK_LEDGER_PATH
from cascade.p1_duty_cycling_and_pareto import compute_method_power_new_model
from cascade.p1_improve_deployable_gate import session_bootstrap_ci

RESULTS_DIR = os.path.join(current_dir, "results")


def main():
    ledger_sha = assert_spark_ledger_hash()
    print(f"🔒 Verified Spark Master Ledger SHA-256: {ledger_sha}", flush=True)

    df = pd.read_csv(SPARK_LEDGER_PATH)
    with open(os.path.join(RESULTS_DIR, "spark_cpu_gate_benchmark.json"), "r") as f:
        bench = json.load(f)

    p_idle, p_mic, p_rf, p_cam = 500.0, 50.0, 1536.0, 3536.0
    p_gate_ast = bench["AST"]["p_gate_1s_mw"]

    methods = ["AO-AR", "AO-Tri", "TRIDENT-Late", "TRIDENT-GMU", "T1", "T2", "T3", "T4"]
    ao_df = df[df["method"] == "AO-Tri"].copy()

    # Verify exact distinct background clips & sessions
    ao_s42_neg = ao_df[(ao_df["seed"] == 42) & (ao_df["label"] == 0)]
    n_distinct_bg = len(ao_s42_neg)
    n_bg_sessions = ao_s42_neg["session"].nunique()
    print(f"📋 Background Audit: {n_distinct_bg} distinct 10-s background clips ({n_distinct_bg*10/60:.1f} min across {n_bg_sessions} background sessions), evaluated over 3 seeds ({len(ao_df[ao_df['label']==0])} clip-seed evaluations).\n")

    print("=" * 165)
    print("📊 STRICT DEPLOYMENT TABLE (Train-OOF Calibrated Target FPR=1.0%, 31-Session Paired Bootstrap 95% CI, Spark Master Ledger)")
    print("   Note: 118 distinct 10-s background clips (~19.7 min), evaluated over 3 seeds; FA/hr = Actual_FPR * 360 clips/hr.")
    print("=" * 165)

    rows = []
    for m in methods:
        sub = df[df["method"] == m].copy()
        neg = sub[sub["label"] == 0]
        pos = sub[sub["label"] == 1]

        fpr_pt = neg["pred_norm_strict"].mean() * 100.0
        fahr_pt = neg["pred_norm_strict"].mean() * 360.0  # 10s clips/hr = 360
        rn = pos["pred_norm_strict"].mean() * 100.0
        rs = pos["pred_silent_strict"].mean() * 100.0
        eff_pt = 0.8 * rn + 0.2 * rs
        pw_sensor = compute_method_power_new_model(sub, 0.0, 50.0, 0.0, 1500.0, 3500.0)
        pw_full = compute_method_power_new_model(sub, p_idle, p_mic, p_gate_ast, p_rf, p_cam)

        # 31-session bootstrap CI for Actual FPR & FA/hr
        def fahr_fn(bdf):
            bn = bdf[bdf["label"] == 0]
            return np.nan if len(bn) == 0 else bn["pred_norm_strict"].mean() * 360.0

        _, fahr_lo, fahr_hi = session_bootstrap_ci(sub, fahr_fn)

        if m == "AO-Tri":
            dfahr_pt, dfahr_lo, dfahr_hi = 0.0, 0.0, 0.0
            deff_pt, deff_lo, deff_hi = 0.0, 0.0, 0.0
            dfahr_str = "Reference (0.0)"
            deff_str = "Reference (0.0)"
            sig_fahr = False
        else:
            mg = pd.merge(
                sub[["seed", "session", "sample_idx", "label", "pred_norm_strict", "pred_silent_strict"]],
                ao_df[["seed", "sample_idx", "pred_norm_strict", "pred_silent_strict"]],
                on=["seed", "sample_idx"], suffixes=("_m", "_ao")
            )

            def diff_fahr_fn(bdf):
                bn = bdf[bdf["label"] == 0]
                if len(bn) == 0:
                    return np.nan
                return (bn["pred_norm_strict_m"].mean() - bn["pred_norm_strict_ao"].mean()) * 360.0

            def diff_eff_fn(bdf):
                bp = bdf[bdf["label"] == 1]
                if len(bp) == 0:
                    return np.nan
                em = 0.8 * bp["pred_norm_strict_m"].mean() + 0.2 * bp["pred_silent_strict_m"].mean()
                ea = 0.8 * bp["pred_norm_strict_ao"].mean() + 0.2 * bp["pred_silent_strict_ao"].mean()
                return (em - ea) * 100.0

            dfahr_pt = diff_fahr_fn(mg)
            _, dfahr_lo, dfahr_hi = session_bootstrap_ci(mg, diff_fahr_fn)
            deff_pt = diff_eff_fn(mg)
            _, deff_lo, deff_hi = session_bootstrap_ci(mg, diff_eff_fn)
            sig_fahr = (dfahr_hi < 0.0) or (dfahr_lo > 0.0)
            dfahr_str = f"{dfahr_pt:+5.1f} [{dfahr_lo:+5.1f}, {dfahr_hi:+5.1f}] {'✅SIG' if sig_fahr else ''}"
            deff_str = f"{deff_pt:+5.2f}% [{deff_lo:+5.2f}, {deff_hi:+5.2f}]"

        print(f"{m:<13} | FPR={fpr_pt:5.2f}% | FA/hr={fahr_pt:4.1f} [{fahr_lo:4.1f}, {fahr_hi:4.1f}] | "
              f"ΔFA/hr(M-AO)={dfahr_str:<26} | Strict EffRec={eff_pt:5.2f}% (N={rn:5.1f}/S={rs:5.1f}) | ΔEff={deff_str}")

        rows.append({
            "ledger_sha256": ledger_sha, "method": m,
            "actual_fpr_pct": round(fpr_pt, 2),
            "fahr_10s": round(fahr_pt, 2), "fahr_ci_lo": round(fahr_lo, 2), "fahr_ci_hi": round(fahr_hi, 2),
            "delta_fahr_vs_ao": round(dfahr_pt, 2), "delta_fahr_ci_lo": round(dfahr_lo, 2), "delta_fahr_ci_hi": round(dfahr_hi, 2),
            "delta_fahr_sig": bool(sig_fahr),
            "strict_norm_rec_pct": round(rn, 2), "strict_sil_rec_pct": round(rs, 2), "strict_eff_rec_pct": round(eff_pt, 2),
            "delta_eff_vs_ao_pp": round(deff_pt, 2), "delta_eff_ci_lo": round(deff_lo, 2), "delta_eff_ci_hi": round(deff_hi, 2),
            "sensor_power_mw": round(pw_sensor, 1), "full_power_ast_mw": round(pw_full, 1),
        })

    out_csv = os.path.join(RESULTS_DIR, "spark_strict_deployment_table_with_ci.csv")
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"\n✅ Saved strict deployment table with 31-session paired CIs to {out_csv}")


if __name__ == "__main__":
    main()
