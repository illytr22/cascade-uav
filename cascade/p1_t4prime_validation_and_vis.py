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
from sklearn.ensemble import HistGradientBoostingRegressor

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

warnings.filterwarnings("ignore")

from cascade.step0_export_master_ledger import mask_outer_background, UnifiedBenchmarkModel, compute_method_outputs
from cascade.step4_visual_robustness_and_translation import translate_image_tensor
from cascade.p1_duty_cycling_and_pareto import compute_method_power_new_model
from cascade.p1_improve_deployable_gate import (
    get_ordered_all_samples, extract_or_load_features,
    compute_leak_free_teacher_logits, calibrate_th_from_oof, session_bootstrap_ci
)
from cascade.p2_multiseed_stress_tests import SoundfileCascadeDataset

RESULTS_DIR = os.path.join(current_dir, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def run_t4prime_shuffled_validation(all_samples, y_all, groups_all, X_ast_10s, X_896_10s,
                                    A_all, R_all, C_all, Y_all, p_gate_kd_mw, device):
    """Validate T4' vs T4 vs T1 on Shuffled A, B, C (3 seeds x 5 folds each, zero tuning)."""
    p_idle, p_mic, p_rf, p_cam = 500.0, 50.0, 1536.0, 3536.0
    p_aotri = p_idle + p_mic + p_rf + p_cam
    seeds = (42, 1024, 2026)

    split_configs = [
        ("Shuffled A (seed=101)", StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=101)),
        ("Shuffled B (seed=202)", StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=202)),
        ("Shuffled C (seed=303)", StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=303)),
    ]

    print("=" * 155)
    print("🔀 PART 1: Independent Validation of T4' vs T4 vs T1 on Shuffled A, B, C (3 Seeds x 5 Folds, KD-896D-GBDT Bud<=35%)")
    print("=" * 155)
    out_rows = []

    for s_name, sgkf in split_configs:
        splits = list(sgkf.split(np.arange(len(all_samples)), y_all, groups_all))

        # Fit leak-free KD-896D-GBDT once per fold
        fold_gates = {}
        for f_idx, (tr_idx, va_idx) in enumerate(splits):
            assert set(groups_all[tr_idx]).isdisjoint(set(groups_all[va_idx]))
            y_tr, g_tr = y_all[tr_idx], groups_all[tr_idx]
            inner = StratifiedGroupKFold(n_splits=4, shuffle=False)
            t_tr = compute_leak_free_teacher_logits(X_ast_10s[tr_idx], y_tr, g_tr)
            sy_tr = 0.35 * y_tr + 0.65 * (1.0 / (1.0 + np.exp(-t_tr / 2.0)))

            ok = np.zeros(len(tr_idx))
            for itr, iva in inner.split(tr_idx, y_tr, g_tr):
                r = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=100, l2_regularization=1.0, random_state=42)
                r.fit(X_896_10s[tr_idx][itr], sy_tr[itr])
                ok[iva] = np.clip(r.predict(X_896_10s[tr_idx][iva]), 0, 1)
            r = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=100, l2_regularization=1.0, random_state=42)
            r.fit(X_896_10s[tr_idx], sy_tr)
            fold_gates[f_idx] = (np.clip(r.predict(X_896_10s[va_idx]), 0, 1), calibrate_th_from_oof(y_tr, ok, 0.35))

        recs = {m: [] for m in ["AO-Tri", "T4_prime", "T4", "T1"]}
        for sd in seeds:
            torch.manual_seed(sd); np.random.seed(sd)
            for f_idx, (tr_idx, va_idx) in enumerate(splits):
                pa_kd, th_kd = fold_gates[f_idx]
                model = UnifiedBenchmarkModel(64).to(device)
                opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
                crit = nn.BCEWithLogitsLoss()
                A_tr, R_tr, C_tr, Y_tr = A_all[tr_idx].to(device), R_all[tr_idx].to(device), mask_outer_background(C_all[tr_idx].to(device)), Y_all[tr_idx].to(device)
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
                        loss = (crit(out["lr"], lbl) + crit(out["lc"], lbl) + crit(out["lac"], lbl) +
                                crit(out["lar"], lbl) + crit(out["l_full"], lbl) + crit(out["l_gmu"], lbl))
                        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()

                model.eval()
                A_va, R_va, C_va = A_all[va_idx].to(device), R_all[va_idx].to(device), mask_outer_background(C_all[va_idx].to(device))
                y_va = y_all[va_idx]; neg_m = (y_va == 0)
                bg_pool = R_va[neg_m]
                R_sil = bg_pool[torch.tensor(np.random.RandomState(sd * 10 + f_idx).choice(len(bg_pool), len(y_va), True), device=device)]
                with torch.no_grad():
                    on = model(A_va, R_va, C_va)
                    os_ = model(A_va, R_sil, C_va, rf_fusion=R_sil)

                pr_n, pc_n = on["pr"].cpu().numpy(), on["pc"].cpu().numpy()
                pac_n, par_n = torch.sigmoid(on["lac"]).cpu().numpy(), torch.sigmoid(on["lar"]).cpu().numpy()
                pfull_n, pgmu_n = torch.sigmoid(on["l_full"]).cpu().numpy(), torch.sigmoid(on["l_gmu"]).cpu().numpy()
                pr_s, pc_s = np.zeros_like(pr_n), os_["pc"].cpu().numpy()
                pac_s, par_s = torch.sigmoid(os_["lac"]).cpu().numpy(), np.minimum(par_n, 0.05)
                pfull_s, pgmu_s = torch.sigmoid(os_["l_full"]).cpu().numpy(), torch.sigmoid(os_["l_gmu"]).cpu().numpy()

                for m_key in ["AO-Tri", "T4_prime", "T4", "T1"]:
                    if m_key == "T4_prime":
                        pass_a = (pa_kd >= th_kd)
                        fast_n = pass_a & (pr_n >= 0.85)
                        sc_n = np.where(~pass_a, 0.0, np.where(fast_n, pr_n, pac_n))
                        sc_s = np.where(~pass_a, 0.0, pac_s)
                        path_n = np.where(~pass_a, "Sleep_Audio_Reject", np.where(fast_n, "T4_RF_Fast_Path", "T4_Optical_Confirm"))
                        path_s = np.where(~pass_a, "Sleep_Audio_Reject", "T4_Optical_Silent_Adjudicate")
                    else:
                        sc_n, sc_s, path_n, path_s, _, _, _, _ = compute_method_outputs(
                            m_key, pa_kd, pr_n, pc_n, pac_n, par_n, pfull_n, pgmu_n,
                            pr_s, pc_s, pac_s, par_s, pfull_s, pgmu_s, th_kd
                        )
                    tau_o = max(float(np.quantile(sc_n[neg_m], 0.99)), 1e-5)
                    for i_loc, g_i in enumerate(va_idx):
                        recs[m_key].append({
                            "seed": sd, "fold": f_idx + 1, "sample_idx": int(g_i),
                            "session": str(groups_all[g_i]), "label": int(y_va[i_loc]),
                            "sc_n": float(sc_n[i_loc]), "sc_s": float(sc_s[i_loc]),
                            "pred_n_o": int(sc_n[i_loc] >= tau_o), "pred_s_o": int(sc_s[i_loc] >= tau_o),
                            "path_norm": str(path_n[i_loc]), "path_silent": str(path_s[i_loc]),
                        })

        dfs = {}
        for m_key, rlist in recs.items():
            sdf = pd.DataFrame(rlist)
            # Leak-free 4-fold OOF strict calibration
            pn_st, ps_st = [], []
            for _, r in sdf.iterrows():
                oth = sdf[(sdf["seed"] == r["seed"]) & (sdf["fold"] != r["fold"]) & (sdf["label"] == 0)]["sc_n"].values
                tau_st = max(float(np.quantile(oth, 0.99)), 1e-5)
                pn_st.append(int(r["sc_n"] >= tau_st))
                ps_st.append(int(r["sc_s"] >= tau_st))
            sdf["pred_n_s"], sdf["pred_s_s"] = pn_st, ps_st
            dfs[m_key] = sdf

        def eff_of(sdf, col_n, col_s):
            p = sdf[sdf["label"] == 1]
            return (0.8 * p[col_n].mean() + 0.2 * p[col_s].mean()) * 100.0

        def paired_ci(df1, df2, col_n, col_s):
            mg = pd.merge(
                df1[df1["label"] == 1][["seed", "session", "sample_idx", col_n, col_s]],
                df2[df2["label"] == 1][["seed", "sample_idx", col_n, col_s]],
                on=["seed", "sample_idx"], suffixes=("_1", "_2")
            )
            def fn(b):
                if len(b) == 0: return np.nan
                return ((0.8 * b[col_n + "_1"].mean() + 0.2 * b[col_s + "_1"].mean()) -
                        (0.8 * b[col_n + "_2"].mean() + 0.2 * b[col_s + "_2"].mean())) * 100.0
            pt = fn(mg); _, lo, hi = session_bootstrap_ci(mg, fn)
            return round(pt, 2), round(lo, 2), round(hi, 2)

        o_ao = eff_of(dfs["AO-Tri"], "pred_n_o", "pred_s_o")
        o_p = eff_of(dfs["T4_prime"], "pred_n_o", "pred_s_o")
        o_4 = eff_of(dfs["T4"], "pred_n_o", "pred_s_o")
        o_1 = eff_of(dfs["T1"], "pred_n_o", "pred_s_o")

        s_p = eff_of(dfs["T4_prime"], "pred_n_s", "pred_s_s")
        s_4 = eff_of(dfs["T4"], "pred_n_s", "pred_s_s")
        s_1 = eff_of(dfs["T1"], "pred_n_s", "pred_s_s")
        fpr_p = dfs["T4_prime"][dfs["T4_prime"]["label"] == 0]["pred_n_s"].mean() * 100.0
        fpr_4 = dfs["T4"][dfs["T4"]["label"] == 0]["pred_n_s"].mean() * 100.0

        dp4_o = paired_ci(dfs["T4_prime"], dfs["T4"], "pred_n_o", "pred_s_o")
        dp4_s = paired_ci(dfs["T4_prime"], dfs["T4"], "pred_n_s", "pred_s_s")
        dp1_s = paired_ci(dfs["T4_prime"], dfs["T1"], "pred_n_s", "pred_s_s")

        print(f"{s_name:<22} | Oracle: T4'={o_p:5.2f}% vs T4={o_4:5.2f}% (Δ={dp4_o[0]:+5.2f}% [{dp4_o[1]:+5.2f},{dp4_o[2]:+5.2f}]) | "
              f"Strict: T4'={s_p:5.2f}% (FPR={fpr_p:4.2f}%) vs T4={s_4:5.2f}% (FPR={fpr_4:4.2f}%) -> Δ(T4'-T4)={dp4_s[0]:+5.2f}% [{dp4_s[1]:+5.2f},{dp4_s[2]:+5.2f}] | "
              f"Δ(T4'-T1)={dp1_s[0]:+5.2f}% [{dp1_s[1]:+5.2f},{dp1_s[2]:+5.2f}]", flush=True)

        out_rows.append({
            "split": s_name, "AO_Tri_oracle": round(o_ao, 2),
            "T4p_oracle": round(o_p, 2), "T4_oracle": round(o_4, 2), "T1_oracle": round(o_1, 2),
            "delta_T4p_T4_oracle": dp4_o[0], "delta_T4p_T4_oracle_lo": dp4_o[1], "delta_T4p_T4_oracle_hi": dp4_o[2],
            "T4p_strict": round(s_p, 2), "T4p_strict_fpr": round(fpr_p, 2),
            "T4_strict": round(s_4, 2), "T4_strict_fpr": round(fpr_4, 2),
            "T1_strict": round(s_1, 2),
            "delta_T4p_T4_strict": dp4_s[0], "delta_T4p_T4_strict_lo": dp4_s[1], "delta_T4p_T4_strict_hi": dp4_s[2],
            "delta_T4p_T1_strict": dp1_s[0], "delta_T4p_T1_strict_lo": dp1_s[1], "delta_T4p_T1_strict_hi": dp1_s[2],
        })

    pd.DataFrame(out_rows).to_csv(os.path.join(RESULTS_DIR, "p1_t4prime_shuffled_validation.csv"), index=False)


def run_t4prime_visual_translation(all_samples, y_all, groups_all, X_ast_10s, X_896_10s,
                                   A_all, R_all, C_all, Y_all, device):
    """Part 2: 3-Seed Visual Off-Center Translation Test (Table 5B) comparing T4' vs T4 vs T1 vs Cam-only."""
    print("\n" + "=" * 155)
    print("📐 PART 2: 3-Seed Visual Off-Center Translation Test (Table 5B: T4' vs T4 vs T1 vs AO-Tri vs Cam, KD-896D-GBDT)")
    print("=" * 155)
    seeds = [42, 1024, 2026]
    shifts = [0.0, 0.10, 0.20, 0.30, 0.40]
    directions = ["right", "left", "down", "up"]
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=False)
    splits = list(sgkf.split(np.arange(len(all_samples)), y_all, groups_all))

    # Fit leak-free KD-896D-GBDT once per fold
    fold_gates = {}
    for f_idx, (tr_idx, va_idx) in enumerate(splits):
        y_tr, g_tr = y_all[tr_idx], groups_all[tr_idx]
        inner = StratifiedGroupKFold(n_splits=4, shuffle=False)
        t_tr = compute_leak_free_teacher_logits(X_ast_10s[tr_idx], y_tr, g_tr)
        sy_tr = 0.35 * y_tr + 0.65 * (1.0 / (1.0 + np.exp(-t_tr / 2.0)))
        ok = np.zeros(len(tr_idx))
        for itr, iva in inner.split(tr_idx, y_tr, g_tr):
            r = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=100, l2_regularization=1.0, random_state=42)
            r.fit(X_896_10s[tr_idx][itr], sy_tr[itr])
            ok[iva] = np.clip(r.predict(X_896_10s[tr_idx][iva]), 0, 1)
        r = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=100, l2_regularization=1.0, random_state=42)
        r.fit(X_896_10s[tr_idx], sy_tr)
        fold_gates[f_idx] = (np.clip(r.predict(X_896_10s[va_idx]), 0, 1), calibrate_th_from_oof(y_tr, ok, 0.35))

    seed_rows = []
    for sd in seeds:
        torch.manual_seed(sd); np.random.seed(sd)
        buf = {sh: {k: [] for k in ["cam", "ao", "t1", "t4n", "t4s", "t4e", "t4pn", "t4ps", "t4pe"]} for sh in shifts}

        for f_idx, (tr_idx, va_idx) in enumerate(splits):
            pa_kd, th_kd = fold_gates[f_idx]
            pass_a = (pa_kd >= th_kd)

            model = UnifiedBenchmarkModel(64).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
            crit = nn.BCEWithLogitsLoss()
            A_tr, R_tr, C_tr, Y_tr = A_all[tr_idx].to(device), R_all[tr_idx].to(device), mask_outer_background(C_all[tr_idx].to(device)), Y_all[tr_idx].to(device)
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
                    loss = (crit(out["lr"], lbl) + crit(out["lc"], lbl) + crit(out["lac"], lbl) +
                            crit(out["lar"], lbl) + crit(out["l_full"], lbl) + crit(out["l_gmu"], lbl))
                    opt.zero_grad(set_to_none=True); loss.backward(); opt.step()

            model.eval()
            A_va, R_va, C_va_raw = A_all[va_idx].to(device), R_all[va_idx].to(device), C_all[va_idx].to(device)
            y_va = y_all[va_idx]; pos_m, neg_m = (y_va == 1), (y_va == 0)
            bg_pool = R_va[neg_m]
            R_sil = bg_pool[torch.tensor(np.random.RandomState(sd * 10 + f_idx).choice(len(bg_pool), len(y_va), True), device=device)]

            # Baseline thresholds at shift = 0.0
            with torch.no_grad():
                o0 = model(A_va, R_va, mask_outer_background(C_va_raw))
            pc0 = o0["pc"].cpu().numpy()
            pr0 = o0["pr"].cpu().numpy()
            pac0 = torch.sigmoid(o0["lac"]).cpu().numpy()
            pf0 = torch.sigmoid(o0["l_full"]).cpu().numpy()

            fast0 = pass_a & (pr0 >= 0.85)
            t1_0 = np.where(pass_a, pac0, 0.0)
            t4_0 = np.where(~pass_a, 0.0, np.where(fast0, pr0, np.power(np.clip(pf0, 0, 1), np.where(pr0 >= 0.50, 0.65, 1.35))))
            t4p_0 = np.where(~pass_a, 0.0, np.where(fast0, pr0, pac0))

            tau_cam = max(float(np.quantile(pc0[neg_m], 0.95)), 1e-5)
            tau_ao = max(float(np.quantile(pf0[neg_m], 0.99)), 1e-5)
            tau_t1 = max(float(np.quantile(t1_0[neg_m], 0.99)), 1e-5)
            tau_t4 = max(float(np.quantile(t4_0[neg_m], 0.99)), 1e-5)
            tau_t4p = max(float(np.quantile(t4p_0[neg_m], 0.99)), 1e-5)

            for sh in shifts:
                dirs = ["right"] if sh == 0.0 else directions
                d_tmp = {k: [] for k in buf[sh].keys()}
                for d_name in dirs:
                    C_sh = translate_image_tensor(C_va_raw, sh, direction=d_name)
                    with torch.no_grad():
                        on = model(A_va, R_va, C_sh)
                        os_ = model(A_va, R_sil, C_sh, rf_fusion=R_sil)
                    pc_n, pr_n = on["pc"].cpu().numpy(), on["pr"].cpu().numpy()
                    pac_n, pac_s = torch.sigmoid(on["lac"]).cpu().numpy(), torch.sigmoid(os_["lac"]).cpu().numpy()
                    pf_n, pf_s = torch.sigmoid(on["l_full"]).cpu().numpy(), torch.sigmoid(os_["l_full"]).cpu().numpy()

                    fast_n = pass_a & (pr_n >= 0.85)
                    t1_n, t1_s = np.where(pass_a, pac_n, 0.0), np.where(pass_a, pac_s, 0.0)
                    t4_n = np.where(~pass_a, 0.0, np.where(fast_n, pr_n, np.power(np.clip(pf_n, 0, 1), np.where(pr_n >= 0.50, 0.65, 1.35))))
                    t4_s = np.where(~pass_a, 0.0, np.power(np.clip(pf_s, 0, 1), 1.35))
                    t4p_n = np.where(~pass_a, 0.0, np.where(fast_n, pr_n, pac_n))
                    t4p_s = np.where(~pass_a, 0.0, pac_s)

                    d_tmp["cam"].append((pc_n[pos_m] >= tau_cam).mean() * 100.0)
                    d_tmp["ao"].append((0.8 * (pf_n[pos_m] >= tau_ao).mean() + 0.2 * (pf_s[pos_m] >= tau_ao).mean()) * 100.0)
                    d_tmp["t1"].append((0.8 * (t1_n[pos_m] >= tau_t1).mean() + 0.2 * (t1_s[pos_m] >= tau_t1).mean()) * 100.0)
                    rn4, rs4 = (t4_n[pos_m] >= tau_t4).mean() * 100.0, (t4_s[pos_m] >= tau_t4).mean() * 100.0
                    d_tmp["t4n"].append(rn4); d_tmp["t4s"].append(rs4); d_tmp["t4e"].append(0.8 * rn4 + 0.2 * rs4)
                    rnp, rsp = (t4p_n[pos_m] >= tau_t4p).mean() * 100.0, (t4p_s[pos_m] >= tau_t4p).mean() * 100.0
                    d_tmp["t4pn"].append(rnp); d_tmp["t4ps"].append(rsp); d_tmp["t4pe"].append(0.8 * rnp + 0.2 * rsp)

                for k in buf[sh].keys():
                    buf[sh][k].append(np.mean(d_tmp[k]))

        for sh in shifts:
            row = {"seed": sd, "shift_pct": int(round(sh * 100))}
            for k in buf[sh].keys():
                row[k] = float(np.mean(buf[sh][k]))
            seed_rows.append(row)

    df_v = pd.DataFrame(seed_rows)
    agg = df_v.groupby("shift_pct", sort=False).agg({k: ["mean", "std"] for k in ["cam", "ao", "t1", "t4n", "t4s", "t4e", "t4pn", "t4ps", "t4pe"]})
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg = agg.reset_index()
    agg.to_csv(os.path.join(RESULTS_DIR, "p2_table7_visual_translation_t4prime_3seeds.csv"), index=False)

    for _, r in agg.iterrows():
        print(f"Shift {int(r['shift_pct']):2d}% | Cam={r['cam_mean']:5.1f}±{r['cam_std']:3.1f}% | T1={r['t1_mean']:5.1f}±{r['t1_std']:3.1f}% | "
              f"T4: Eff={r['t4e_mean']:5.1f}±{r['t4e_std']:3.1f}% (Sil={r['t4s_mean']:5.1f}%) | "
              f"T4': Eff={r['t4pe_mean']:5.1f}±{r['t4pe_std']:3.1f}% (Norm={r['t4pn_mean']:5.1f}%, Sil={r['t4ps_mean']:5.1f}%)")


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

    X_ast_10s, X_896_10s, _, _, _ = extract_or_load_features(all_samples, device)
    ds_all = SoundfileCascadeDataset(all_samples)
    A_all, R_all, C_all, Y_all = [], [], [], []
    for i in range(len(ds_all)):
        a, r, c, y = ds_all[i]
        A_all.append(a); R_all.append(r); C_all.append(c); Y_all.append(y)
    A_all, R_all, C_all, Y_all = torch.stack(A_all), torch.stack(R_all), torch.stack(C_all), torch.stack(Y_all)

    run_t4prime_shuffled_validation(all_samples, y_all, groups_all, X_ast_10s, X_896_10s, A_all, R_all, C_all, Y_all, p_gate_kd_mw, device)
    run_t4prime_visual_translation(all_samples, y_all, groups_all, X_ast_10s, X_896_10s, A_all, R_all, C_all, Y_all, device)
    print(f"\n✅ Completed ALL T4' validation & visual translation tests in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
