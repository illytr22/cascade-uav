import os
import sys
import time
import json
import warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

warnings.filterwarnings("ignore")

from cascade.step0_export_master_ledger import mask_outer_background, UnifiedBenchmarkModel, compute_method_outputs
from cascade.p1_duty_cycling_and_pareto import compute_method_power_new_model
from cascade.p1_improve_deployable_gate import (
    get_ordered_all_samples, extract_or_load_features,
    compute_leak_free_teacher_logits, calibrate_th_from_oof, session_bootstrap_ci
)
from cascade.p2_multiseed_stress_tests import SoundfileCascadeDataset

RESULTS_DIR = os.path.join(current_dir, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def run_partition_3seeds(split_name, splits, y_all, groups_all,
                         X_ast_10s, X_896_10s, A_all, R_all, C_all, Y_all,
                         p_gate_kd_mw, p_gate_lr_mw, device, seeds=(42, 1024, 2026)):
    """
    100% apples-to-apples with step0_export_master_ledger.py & Table 1A:
      - 3 training seeds (42, 1024, 2026) x 5 folds per partition
      - Exact step0 loss including + crit(out["l_gmu"], lbl)
      - Exact inner 4-fold StratifiedGroupKFold(n_splits=4, shuffle=False)
      - Exact C3 power model & 31-session paired Bootstrap 95% CI across all 3 seeds
    """
    p_idle, p_mic, p_rf, p_cam = 500.0, 50.0, 1536.0, 3536.0
    p_aotri = p_idle + p_mic + p_rf + p_cam

    records = {m: [] for m in ["AO-Tri", "T4_KD-GBDT", "T1_KD-GBDT", "T4_LogReg"]}
    gate_stats = {"KD-GBDT": {"tpr": [], "fpr": [], "auc": []}, "LogReg": {"tpr": [], "fpr": [], "auc": []}}

    # Pre-fit deterministic gates once per fold (same across seeds, exact match to Table 1A)
    fold_gates = {}
    for fold_idx, (tr_idx, va_idx) in enumerate(splits):
        assert set(groups_all[tr_idx]).isdisjoint(set(groups_all[va_idx])), "Session leakage!"
        y_tr, g_tr = y_all[tr_idx], groups_all[tr_idx]
        inner = StratifiedGroupKFold(n_splits=4, shuffle=False)
        inner_splits = list(inner.split(tr_idx, y_tr, g_tr))

        # Leak-free AST teacher + KD-896D-GBDT
        teacher_tr = compute_leak_free_teacher_logits(X_ast_10s[tr_idx], y_tr, g_tr)
        soft_y_tr = 0.35 * y_tr + 0.65 * (1.0 / (1.0 + np.exp(-teacher_tr / 2.0)))

        oof_kd = np.zeros(len(tr_idx))
        for itr, iva in inner_splits:
            r = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=100, l2_regularization=1.0, random_state=42)
            r.fit(X_896_10s[tr_idx][itr], soft_y_tr[itr])
            oof_kd[iva] = np.clip(r.predict(X_896_10s[tr_idx][iva]), 0.0, 1.0)
        reg_kd = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=100, l2_regularization=1.0, random_state=42)
        reg_kd.fit(X_896_10s[tr_idx], soft_y_tr)
        pa_kd = np.clip(reg_kd.predict(X_896_10s[va_idx]), 0.0, 1.0)
        th_kd = calibrate_th_from_oof(y_tr, oof_kd, 0.35)

        # Baseline 896D-LogReg
        oof_lr = np.zeros(len(tr_idx))
        for itr, iva in inner_splits:
            c = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=42))
            c.fit(X_896_10s[tr_idx][itr], y_tr[itr])
            oof_lr[iva] = c.predict_proba(X_896_10s[tr_idx][iva])[:, 1]
        clf_lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=42))
        clf_lr.fit(X_896_10s[tr_idx], y_tr)
        pa_lr = clf_lr.predict_proba(X_896_10s[va_idx])[:, 1]
        th_lr = calibrate_th_from_oof(y_tr, oof_lr, 0.35)

        y_va = y_all[va_idx]
        pos_m, neg_m = (y_va == 1), (y_va == 0)
        gate_stats["KD-GBDT"]["tpr"].append((pa_kd[pos_m] >= th_kd).mean() * 100.0)
        gate_stats["KD-GBDT"]["fpr"].append((pa_kd[neg_m] >= th_kd).mean() * 100.0)
        gate_stats["KD-GBDT"]["auc"].append(roc_auc_score(y_va, pa_kd))
        gate_stats["LogReg"]["tpr"].append((pa_lr[pos_m] >= th_lr).mean() * 100.0)
        gate_stats["LogReg"]["fpr"].append((pa_lr[neg_m] >= th_lr).mean() * 100.0)
        gate_stats["LogReg"]["auc"].append(roc_auc_score(y_va, pa_lr))

        fold_gates[fold_idx] = (pa_kd, th_kd, pa_lr, th_lr)

    # Train 3-seed C3 backend models (exact step0 config!)
    for sd in seeds:
        torch.manual_seed(sd)
        np.random.seed(sd)
        for fold_idx, (tr_idx, va_idx) in enumerate(splits):
            pa_kd, th_kd, pa_lr, th_lr = fold_gates[fold_idx]

            model = UnifiedBenchmarkModel(64).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
            crit = nn.BCEWithLogitsLoss()
            A_tr = A_all[tr_idx].to(device)
            R_tr = R_all[tr_idx].to(device)
            C_tr = mask_outer_background(C_all[tr_idx].to(device))
            Y_tr = Y_all[tr_idx].to(device)
            n_tr = len(tr_idx)

            for _ in range(20):
                model.train()
                perm = torch.randperm(n_tr, device=device)
                for i in range(0, n_tr, 16):
                    bi = perm[i:i + 16]
                    a, r, c, lbl = A_tr[bi], R_tr[bi], C_tr[bi], Y_tr[bi]
                    rf_f = r.clone()
                    rep_m = torch.zeros(len(lbl), dtype=torch.bool, device=device)
                    dr, bg = (lbl == 1).nonzero(as_tuple=True)[0], (lbl == 0).nonzero(as_tuple=True)[0]
                    if len(dr) > 0 and len(bg) > 0:
                        sel = dr[torch.rand(len(dr), device=device) < 0.35]
                        if len(sel) > 0:
                            rf_f[sel] = r[bg[torch.randint(len(bg), (len(sel),), device=device)]]
                            rep_m[sel] = True
                    out = model(a, r, c, rf_fusion=rf_f, replaced_mask=rep_m)
                    # Exact step0 loss including l_gmu!
                    loss = (crit(out["lr"], lbl) + crit(out["lc"], lbl) + crit(out["lac"], lbl) +
                            crit(out["lar"], lbl) + crit(out["l_full"], lbl) + crit(out["l_gmu"], lbl))
                    opt.zero_grad(set_to_none=True); loss.backward(); opt.step()

            model.eval()
            A_va = A_all[va_idx].to(device)
            R_va = R_all[va_idx].to(device)
            C_va = mask_outer_background(C_all[va_idx].to(device))
            y_va = y_all[va_idx]
            neg_m = (y_va == 0)

            bg_pool = R_va[neg_m]
            R_sil = bg_pool[torch.tensor(np.random.RandomState(sd * 10 + fold_idx).choice(len(bg_pool), len(y_va), True), device=device)]

            with torch.no_grad():
                on = model(A_va, R_va, C_va)
                os_ = model(A_va, R_sil, C_va, rf_fusion=R_sil)

            pr_n, pc_n = on["pr"].cpu().numpy(), on["pc"].cpu().numpy()
            pac_n, par_n = torch.sigmoid(on["lac"]).cpu().numpy(), torch.sigmoid(on["lar"]).cpu().numpy()
            pfull_n, pgmu_n = torch.sigmoid(on["l_full"]).cpu().numpy(), torch.sigmoid(on["l_gmu"]).cpu().numpy()

            pr_s, pc_s = np.zeros_like(pr_n), os_["pc"].cpu().numpy()
            pac_s, par_s = torch.sigmoid(os_["lac"]).cpu().numpy(), np.minimum(par_n, 0.05)
            pfull_s, pgmu_s = torch.sigmoid(os_["l_full"]).cpu().numpy(), torch.sigmoid(os_["l_gmu"]).cpu().numpy()

            for key, m_name, pa_cur, th_cur in [
                ("AO-Tri", "AO-Tri", pa_kd, th_kd),
                ("T4_KD-GBDT", "T4", pa_kd, th_kd),
                ("T1_KD-GBDT", "T1", pa_kd, th_kd),
                ("T4_LogReg", "T4", pa_lr, th_lr),
            ]:
                sc_n, sc_s, path_n, path_s, _, _, _, _ = compute_method_outputs(
                    m_name, pa_cur, pr_n, pc_n, pac_n, par_n, pfull_n, pgmu_n,
                    pr_s, pc_s, pac_s, par_s, pfull_s, pgmu_s, th_cur
                )
                tau = max(float(np.quantile(sc_n[neg_m], 0.99)), 1e-5)
                for i_loc, g_i in enumerate(va_idx):
                    records[key].append({
                        "seed": sd, "sample_idx": int(g_i), "session": str(groups_all[g_i]), "label": int(y_va[i_loc]),
                        "pred_n": int(sc_n[i_loc] >= tau), "pred_s": int(sc_s[i_loc] >= tau),
                        "path_norm": str(path_n[i_loc]), "path_silent": str(path_s[i_loc]),
                    })

    dfs = {k: pd.DataFrame(v) for k, v in records.items()}
    p_gate_map = {"AO-Tri": 0.0, "T4_KD-GBDT": p_gate_kd_mw, "T1_KD-GBDT": p_gate_kd_mw, "T4_LogReg": p_gate_lr_mw}

    res = {"split": split_name}
    res["kd_gate_auroc"] = round(float(np.mean(gate_stats["KD-GBDT"]["auc"])), 4)
    res["kd_gate_tpr"] = round(float(np.mean(gate_stats["KD-GBDT"]["tpr"])), 2)
    res["kd_gate_fpr"] = round(float(np.mean(gate_stats["KD-GBDT"]["fpr"])), 2)

    for k in ["AO-Tri", "T4_KD-GBDT", "T1_KD-GBDT", "T4_LogReg"]:
        pos = dfs[k][dfs[k]["label"] == 1]
        rn = pos["pred_n"].mean() * 100.0
        rs = pos["pred_s"].mean() * 100.0
        eff = 0.8 * rn + 0.2 * rs
        pw = compute_method_power_new_model(dfs[k], p_idle, p_mic, p_gate_map[k], p_rf, p_cam)
        res[f"{k}_eff"] = round(eff, 2)
        res[f"{k}_pw_mw"] = round(pw, 1)
        res[f"{k}_sav_pct"] = round((1.0 - pw / p_aotri) * 100.0, 1)

    for cmp_name, m1, m2 in [
        ("T4_minus_AOTri", "T4_KD-GBDT", "AO-Tri"),
        ("T4_minus_T1", "T4_KD-GBDT", "T1_KD-GBDT"),
        ("T4KD_minus_T4LR", "T4_KD-GBDT", "T4_LogReg"),
    ]:
        p1 = dfs[m1][dfs[m1]["label"] == 1][["seed", "session", "sample_idx", "pred_n", "pred_s"]]
        p2 = dfs[m2][dfs[m2]["label"] == 1][["seed", "sample_idx", "pred_n", "pred_s"]]
        mg = pd.merge(p1, p2, on=["seed", "sample_idx"], suffixes=("_1", "_2"))
        def dfn(bdf):
            if len(bdf) == 0: return np.nan
            e1 = 0.8 * bdf["pred_n_1"].mean() + 0.2 * bdf["pred_s_1"].mean()
            e2 = 0.8 * bdf["pred_n_2"].mean() + 0.2 * bdf["pred_s_2"].mean()
            return (e1 - e2) * 100.0
        pt = dfn(mg)
        _, lo, hi = session_bootstrap_ci(mg, dfn)
        res[f"{cmp_name}_pp"] = round(pt, 2)
        res[f"{cmp_name}_ci_lo"] = round(lo, 2)
        res[f"{cmp_name}_ci_hi"] = round(hi, 2)
        res[f"{cmp_name}_0inCI"] = bool(lo <= 0.0 <= hi)

    return res


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_dir = os.environ.get("TRIDENT_DATASET_DIR", os.path.join(parent_dir, "Dataset"))
    all_samples = get_ordered_all_samples(base_dir)
    y_all = np.array([int(s["label"]) for s in all_samples], dtype=int)
    groups_all = np.array([str(s["group"]) for s in all_samples])

    with open(os.path.join(RESULTS_DIR, "spark_cpu_gate_benchmark.json"), "r") as f:
        bench = json.load(f)
    p_gate_kd_mw = bench["KD-896D-GBDT_1s"]["p_gate_1s_mw"]
    p_gate_lr_mw = bench["896D-LogReg_1s"]["p_gate_1s_mw"]

    X_ast_10s, X_896_10s, _, _, _ = extract_or_load_features(all_samples, device)

    ds_all = SoundfileCascadeDataset(all_samples)
    A_all, R_all, C_all, Y_all = [], [], [], []
    for i in range(len(ds_all)):
        a, r, c, y = ds_all[i]
        A_all.append(a); R_all.append(r); C_all.append(c); Y_all.append(y)
    A_all, R_all, C_all, Y_all = torch.stack(A_all), torch.stack(R_all), torch.stack(C_all), torch.stack(Y_all)

    split_configs = [
        ("Default (shuffle=False, 3s)", StratifiedGroupKFold(n_splits=5, shuffle=False)),
        ("Shuffled A (seed=101, 3s)", StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=101)),
        ("Shuffled B (seed=202, 3s)", StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=202)),
        ("Shuffled C (seed=303, 3s)", StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=303)),
    ]

    print("=" * 150)
    print("🔀 APPLES-TO-APPLES 3-SEED x 5-FOLD SHUFFLED SPLIT ROBUSTNESS CHECK (Exact Step 0 Loss + Inner shuffle=False)")
    print("=" * 150)
    rows = []
    for s_name, sgkf in split_configs:
        splits = list(sgkf.split(np.arange(len(all_samples)), y_all, groups_all))
        r = run_partition_3seeds(
            s_name, splits, y_all, groups_all,
            X_ast_10s, X_896_10s, A_all, R_all, C_all, Y_all,
            p_gate_kd_mw, p_gate_lr_mw, device, seeds=(42, 1024, 2026)
        )
        rows.append(r)
        ci_ao = f"{r['T4_minus_AOTri_pp']:+5.2f}% [{r['T4_minus_AOTri_ci_lo']:+5.2f}, {r['T4_minus_AOTri_ci_hi']:+5.2f}] {'✅' if r['T4_minus_AOTri_0inCI'] else ''}"
        ci_t1 = f"{r['T4_minus_T1_pp']:+5.2f}% [{r['T4_minus_T1_ci_lo']:+5.2f}, {r['T4_minus_T1_ci_hi']:+5.2f}]"
        ci_lr = f"{r['T4KD_minus_T4LR_pp']:+5.2f}% [{r['T4KD_minus_T4LR_ci_lo']:+5.2f}, {r['T4KD_minus_T4LR_ci_hi']:+5.2f}]"
        print(f"{s_name:<27} | AO-Tri={r['AO-Tri_eff']:5.2f}% | T4_KD={r['T4_KD-GBDT_eff']:5.2f}% (Sav {r['T4_KD-GBDT_sav_pct']:4.1f}%) | "
              f"Δ(KD-AO)={ci_ao:<25} | Δ(KD-LR)={ci_lr:<23} | Δ(T4-T1)={ci_t1}", flush=True)

    df_out = pd.DataFrame(rows)
    df_out.to_csv(os.path.join(RESULTS_DIR, "p1_shuffled_splits_robustness_3seeds.csv"), index=False)

    sub_sh = df_out[df_out["split"].str.startswith("Shuffled")]
    print("-" * 150)
    print(f"3 Shuffled Splits (3s each) | AO-Tri={sub_sh['AO-Tri_eff'].mean():.2f}±{sub_sh['AO-Tri_eff'].std():.2f}% | "
          f"T4_KD={sub_sh['T4_KD-GBDT_eff'].mean():.2f}±{sub_sh['T4_KD-GBDT_eff'].std():.2f}% "
          f"({sub_sh['T4_KD-GBDT_pw_mw'].mean():.1f}±{sub_sh['T4_KD-GBDT_pw_mw'].std():.1f} mW, Sav {sub_sh['T4_KD-GBDT_sav_pct'].mean():.1f}±{sub_sh['T4_KD-GBDT_sav_pct'].std():.1f}%) | "
          f"T1_KD={sub_sh['T1_KD-GBDT_eff'].mean():.2f}±{sub_sh['T1_KD-GBDT_eff'].std():.2f}% | "
          f"T4_LR={sub_sh['T4_LogReg_eff'].mean():.2f}±{sub_sh['T4_LogReg_eff'].std():.2f}% | "
          f"Δ(T4-AO)={sub_sh['T4_minus_AOTri_pp'].mean():+.2f}±{sub_sh['T4_minus_AOTri_pp'].std():.2f}% | "
          f"Δ(T4-T1)={sub_sh['T4_minus_T1_pp'].mean():+.2f}±{sub_sh['T4_minus_T1_pp'].std():.2f}%")
    print(f"\n✅ Saved 3-seed apples-to-apples shuffled split results in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
