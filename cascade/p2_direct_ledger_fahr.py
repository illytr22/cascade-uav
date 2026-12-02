import os
import sys
import warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.ensemble import HistGradientBoostingRegressor

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

warnings.filterwarnings("ignore")

from cascade.build_spark_master_ledger import assert_spark_ledger_hash, SPARK_LEDGER_PATH
from cascade.step0_export_master_ledger import compute_method_outputs
from cascade.p1_improve_deployable_gate import (
    get_ordered_all_samples, extract_or_load_features,
    compute_leak_free_teacher_logits, calibrate_th_from_oof
)

RESULTS_DIR = os.path.join(current_dir, "results")


def main():
    ledger_sha = assert_spark_ledger_hash()
    print(f"🔒 Verified Spark Master Ledger SHA-256: {ledger_sha}", flush=True)

    df = pd.read_csv(SPARK_LEDGER_PATH)
    # 1. Direct System-Level FA/hr from Spark Master Ledger (3 seeds x 118 neg clips = 354 clips = 3540s = 0.9833 hr)
    print("\n" + "=" * 125)
    print("📊 PART A: Direct Empirical System-Level False Alarms per Hour (FA/hr) from Spark Master Ledger (354 neg 10s-clips = 0.983 hr)")
    print("=" * 125)
    direct_rows = []
    for m in ["AO-Tri", "TRIDENT-Late", "TRIDENT-GMU", "T1", "T4"]:
        sub = df[df["method"] == m]
        neg = sub[sub["label"] == 0]
        pos = sub[sub["label"] == 1]
        n_neg = len(neg)
        total_bg_hr = (n_neg * 10.0) / 3600.0  # 354 * 10s / 3600 = 0.9833 hr

        fp_strict = int(neg["pred_norm_strict"].sum())
        fpr_strict = fp_strict / n_neg * 100.0
        fahr_strict_10s = fp_strict / total_bg_hr

        fp_oracle = int(neg["pred_n_oracle"].sum())
        fpr_oracle = fp_oracle / n_neg * 100.0
        fahr_oracle_10s = fp_oracle / total_bg_hr

        eff_strict = (0.8 * pos["pred_norm_strict"].mean() + 0.2 * pos["pred_silent_strict"].mean()) * 100.0
        eff_oracle = (0.8 * pos["pred_n_oracle"].mean() + 0.2 * pos["pred_s_oracle"].mean()) * 100.0

        print(f"  {m:<13} (AST) | Strict(Train-Cal): FPR={fpr_strict:5.2f}% ({fp_strict:2d}/354) -> {fahr_strict_10s:5.1f} FA/hr (10s) | EffRec={eff_strict:5.2f}% | "
              f"Oracle@1%: FPR={fpr_oracle:4.2f}% ({fp_oracle:2d}/354) -> {fahr_oracle_10s:4.1f} FA/hr")
        direct_rows.append({
            "ledger_sha256": ledger_sha, "method": f"{m} (AST)",
            "neg_clips": n_neg, "bg_hours": round(total_bg_hr, 4),
            "fp_strict": fp_strict, "fpr_strict_pct": round(fpr_strict, 2), "sys_fahr_strict_10s": round(fahr_strict_10s, 2),
            "eff_rec_strict_pct": round(eff_strict, 2),
            "fp_oracle": fp_oracle, "fpr_oracle_pct": round(fpr_oracle, 2), "sys_fahr_oracle_10s": round(fahr_oracle_10s, 2),
            "eff_rec_oracle_pct": round(eff_oracle, 2),
        })

    # 2. Direct Window-Level Temporal Persistence (k-of-n / Moving Avg) paired with ACTUAL Spark Ledger T4 backend!
    base_dir = os.environ.get("TRIDENT_DATASET_DIR", os.path.join(parent_dir, "Dataset"))
    all_samples = get_ordered_all_samples(base_dir)
    y_all = np.array([int(s["label"]) for s in all_samples], dtype=int)
    groups_all = np.array([str(s["group"]) for s in all_samples])
    X_ast_10s, _, X_896_win1s, _, _ = extract_or_load_features(all_samples, "cpu")

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=False)
    splits = list(sgkf.split(np.arange(len(all_samples)), y_all, groups_all))

    # Extract leak-free 1s-window KD-896D-GBDT OOF scores (277 x 10)
    win_oof = np.zeros((len(all_samples), 10), dtype=np.float32)
    win_tr_oof = {}
    for fold_idx, (tr_idx, va_idx) in enumerate(splits):
        y_tr, g_tr = y_all[tr_idx], groups_all[tr_idx]
        inner = StratifiedGroupKFold(n_splits=4, shuffle=False)
        teacher_tr = compute_leak_free_teacher_logits(X_ast_10s[tr_idx], y_tr, g_tr)
        soft_y_tr = 0.35 * y_tr + 0.65 * (1.0 / (1.0 + np.exp(-teacher_tr / 2.0)))

        tr_mat = np.zeros((len(tr_idx), 10), dtype=np.float32)
        for itr, iva in inner.split(tr_idx, y_tr, g_tr):
            r = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=100, max_bins=64, l2_regularization=1.0, early_stopping=False, random_state=42)
            r.fit(X_896_win1s[tr_idx][itr].reshape(-1, 896), np.repeat(soft_y_tr[itr], 10))
            tr_mat[iva] = np.clip(r.predict(X_896_win1s[tr_idx][iva].reshape(-1, 896)), 0.0, 1.0).reshape(-1, 10)
        win_tr_oof[fold_idx + 1] = (tr_mat, y_tr)

        reg = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=100, max_bins=64, l2_regularization=1.0, early_stopping=False, random_state=42)
        reg.fit(X_896_win1s[tr_idx].reshape(-1, 896), np.repeat(soft_y_tr, 10))
        win_oof[va_idx] = np.clip(reg.predict(X_896_win1s[va_idx].reshape(-1, 896)), 0.0, 1.0).reshape(-1, 10)

    # Pair window-level persistence gate decisions with ACTUAL Spark Ledger T4 backend scores!
    t4_base = df[df["method"] == "T4"].copy()
    print("\n" + "=" * 135)
    print("📊 PART B: Direct System-Level FA/hr under Window-Level Persistence Rules (T4 + KD-896D-GBDT 1s Gate + Actual Spark Ledger Backend)")
    print("=" * 135)

    def apply_rule(mat, rule_name, th):
        # mat: (N, 10) -> returns (N, n_out) boolean pass matrix
        if rule_name == "Single 1s (1/1)":
            return mat >= th
        elif rule_name == "Mean-3s":
            s = np.stack([mat[:, j:j + 3].mean(axis=1) for j in range(8)], axis=1)
            return s >= th
        elif rule_name == "Mean-5s":
            s = np.stack([mat[:, j:j + 5].mean(axis=1) for j in range(6)], axis=1)
            return s >= th
        elif rule_name == "2-of-3":
            return np.stack([(mat[:, j:j + 3] >= th).sum(axis=1) >= 2 for j in range(8)], axis=1)
        elif rule_name == "3-of-5":
            return np.stack([(mat[:, j:j + 5] >= th).sum(axis=1) >= 3 for j in range(6)], axis=1)
        raise ValueError(rule_name)

    def calibrate_rule_th(tr_mat, y_tr, rule_name, budget_fpr=0.35):
        if rule_name == "Single 1s (1/1)":
            return calibrate_th_from_oof(np.repeat(y_tr, 10), tr_mat.ravel(), budget_fpr)
        elif rule_name == "Mean-3s":
            s = np.stack([tr_mat[:, j:j + 3].mean(axis=1) for j in range(8)], axis=1)
            return calibrate_th_from_oof(np.repeat(y_tr, 8), s.ravel(), budget_fpr)
        elif rule_name == "Mean-5s":
            s = np.stack([tr_mat[:, j:j + 5].mean(axis=1) for j in range(6)], axis=1)
            return calibrate_th_from_oof(np.repeat(y_tr, 6), s.ravel(), budget_fpr)
        elif rule_name == "2-of-3":
            # 2-of-3 pass <=> 2nd largest in 3-window >= th
            s = np.stack([np.sort(tr_mat[:, j:j + 3], axis=1)[:, 1] for j in range(8)], axis=1)
            return calibrate_th_from_oof(np.repeat(y_tr, 8), s.ravel(), budget_fpr)
        elif rule_name == "3-of-5":
            # 3-of-5 pass <=> 3rd largest (median) in 5-window >= th
            s = np.stack([np.sort(tr_mat[:, j:j + 5], axis=1)[:, 2] for j in range(6)], axis=1)
            return calibrate_th_from_oof(np.repeat(y_tr, 6), s.ravel(), budget_fpr)

    pers_rows = []
    for rule_name in ["Single 1s (1/1)", "Mean-3s", "2-of-3", "Mean-5s", "3-of-5"]:
        for budget_fpr in [0.35, 0.10, 0.05]:
            tot_neg_win, fp_gate_win, fp_sys_strict_win, fp_sys_oracle_win = 0, 0, 0, 0
            tot_pos_win, tp_sys_strict_win, tp_sys_oracle_win = 0, 0, 0
            tot_pos_s_win, tp_sys_s_strict_win, tp_sys_s_oracle_win = 0, 0, 0

            for fold_num in range(1, 6):
                tr_mat, y_tr = win_tr_oof[fold_num]
                th_r = calibrate_rule_th(tr_mat, y_tr, rule_name, budget_fpr)

                for sd in [42, 1024, 2026]:
                    sub = t4_base[(t4_base["seed"] == sd) & (t4_base["fold"] == fold_num)].sort_values("sample_idx").reset_index(drop=True)
                    idxs = sub["sample_idx"].values.astype(int)
                    y_va = sub["label"].values.astype(int)
                    pos_m, neg_m = (y_va == 1), (y_va == 0)

                    pass_mat = apply_rule(win_oof[idxs], rule_name, th_r)  # (N_va, W)
                    W = pass_mat.shape[1]

                    pr_n = sub["p_rf_norm"].values
                    pfull_n = sub["p_full_norm"].values
                    pfull_s = sub["p_full_silent"].values
                    tau_strict = float(sub["tau_sys_cal_train"].iloc[0])

                    # Compute T4 backend score when gate passes (same formula as compute_method_outputs)
                    fast_n = pr_n >= 0.85
                    cond_n = np.power(np.clip(pfull_n, 0.0, 1.0), np.where(pr_n >= 0.50, 0.65, 1.35))
                    cond_s = np.power(np.clip(pfull_s, 0.0, 1.0), 1.35)
                    back_n = np.where(fast_n, pr_n, cond_n)
                    back_s = cond_s

                    # Window-level system score matrix: (N_va, W)
                    sys_n_mat = np.where(pass_mat, back_n[:, None], 0.0)
                    sys_s_mat = np.where(pass_mat, back_s[:, None], 0.0)
                    tau_oracle = max(float(np.quantile(sys_n_mat[neg_m].ravel(), 0.99)), 1e-5)

                    tot_neg_win += int(neg_m.sum() * W)
                    fp_gate_win += int(pass_mat[neg_m].sum())
                    fp_sys_strict_win += int((sys_n_mat[neg_m] >= tau_strict).sum())
                    fp_sys_oracle_win += int((sys_n_mat[neg_m] >= tau_oracle).sum())

                    tot_pos_win += int(pos_m.sum() * W)
                    tp_sys_strict_win += int((sys_n_mat[pos_m] >= tau_strict).sum())
                    tp_sys_oracle_win += int((sys_n_mat[pos_m] >= tau_oracle).sum())
                    tot_pos_s_win += int(pos_m.sum() * W)
                    tp_sys_s_strict_win += int((sys_s_mat[pos_m] >= tau_strict).sum())
                    tp_sys_s_oracle_win += int((sys_s_mat[pos_m] >= tau_oracle).sum())

            gate_fpr = fp_gate_win / tot_neg_win * 100.0
            sys_fpr_strict = fp_sys_strict_win / tot_neg_win * 100.0
            sys_fpr_oracle = fp_sys_oracle_win / tot_neg_win * 100.0
            # Direct empirical FA/hr at 1 decision/sec (= 3600 decisions/hr):
            fahr_strict = (fp_sys_strict_win / tot_neg_win) * 3600.0
            fahr_oracle = (fp_sys_oracle_win / tot_neg_win) * 3600.0
            eff_strict = (0.8 * (tp_sys_strict_win / tot_pos_win) + 0.2 * (tp_sys_s_strict_win / tot_pos_s_win)) * 100.0
            eff_oracle = (0.8 * (tp_sys_oracle_win / tot_pos_win) + 0.2 * (tp_sys_s_oracle_win / tot_pos_s_win)) * 100.0

            print(f"  {rule_name:<15} | Bud={int(budget_fpr*100):2d}% | GateFPR={gate_fpr:5.2f}% | "
                  f"Direct Strict: SysFPR={sys_fpr_strict:5.2f}% ({fahr_strict:5.1f} FA/hr), EffRec={eff_strict:5.2f}% | "
                  f"Direct Oracle@1%: SysFPR={sys_fpr_oracle:4.2f}% ({fahr_oracle:4.1f} FA/hr), EffRec={eff_oracle:5.2f}%")
            pers_rows.append({
                "ledger_sha256": ledger_sha, "rule": rule_name, "budget_fpr_pct": int(budget_fpr * 100),
                "gate_fpr_pct": round(gate_fpr, 2),
                "sys_fpr_strict_pct": round(sys_fpr_strict, 2), "sys_fahr_strict_1s": round(fahr_strict, 1), "eff_rec_strict_pct": round(eff_strict, 2),
                "sys_fpr_oracle_pct": round(sys_fpr_oracle, 2), "sys_fahr_oracle_1s": round(fahr_oracle, 1), "eff_rec_oracle_pct": round(eff_oracle, 2),
            })

    pd.DataFrame(direct_rows).to_csv(os.path.join(RESULTS_DIR, "spark_direct_sys_fahr_10s.csv"), index=False)
    pd.DataFrame(pers_rows).to_csv(os.path.join(RESULTS_DIR, "spark_direct_sys_fahr_window_persistence.csv"), index=False)
    print("\n✅ Saved direct empirical Spark-ledger FA/hr tables!")


if __name__ == "__main__":
    main()
