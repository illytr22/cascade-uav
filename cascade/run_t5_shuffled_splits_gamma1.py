"""
Evaluates AO-Tri, T1, T4 (gamma=1.0), and T5-Conflict (BG_RF <= 3%) across ALL 4 session partitions:
  - Default (locked canonical spark_master_ledger.csv -> exact 100% match with Section 3!)
  - Shuffled A (seed=101), Shuffled B (seed=202), Shuffled C (seed=303)
    using 3 seeds x 5 folds each with KD-896D-GBDT (Bud<=35%) and OOF-calibrated tau_conflict.

Reports Normal, Silent, and 80/20 Effective Recall (Oracle@1% & Strict OOF),
Actual BG RF wake rate, Profile A & Profile B (Pluto/HackRF) + 50 mW MCU power,
and Session-Clustered Paired Bootstrap 95% CIs (B=10,000) for T5-T1, T5-T4, T4-AO.
"""

import os
import sys
import time
import warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

warnings.filterwarnings("ignore")

from cascade.step0_export_master_ledger import mask_outer_background, UnifiedBenchmarkModel
from cascade.p1_improve_deployable_gate import (
    get_ordered_all_samples, extract_or_load_features,
    compute_leak_free_teacher_logits, calibrate_th_from_oof
)
from cascade.p2_multiseed_stress_tests import SoundfileCascadeDataset

RESULTS_DIR = os.path.join(current_dir, "results")
MCU_MW = 50.0
AO_A, AO_Bp, AO_Bh = 8858.0, 1625.9, 2625.9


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


def session_boot_diff(sessions_pos, a_n, a_s, b_n, b_s, B=10000, seed=42):
    uniq = np.unique(sessions_pos)
    S = len(uniq)
    sn = np.array([np.sum(sessions_pos == s) for s in uniq], dtype=float)
    san = np.array([np.sum(a_n[sessions_pos == s]) for s in uniq], dtype=float)
    sas = np.array([np.sum(a_s[sessions_pos == s]) for s in uniq], dtype=float)
    sbn = np.array([np.sum(b_n[sessions_pos == s]) for s in uniq], dtype=float)
    sbs = np.array([np.sum(b_s[sessions_pos == s]) for s in uniq], dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, S, size=(B, S))
    tot = sn[idx].sum(axis=1)
    dn = (san[idx].sum(axis=1) - sbn[idx].sum(axis=1)) / tot * 100.0
    ds = (sas[idx].sum(axis=1) - sbs[idx].sum(axis=1)) / tot * 100.0
    de = 0.8 * dn + 0.2 * ds
    pt_n = (a_n.mean() - b_n.mean()) * 100.0
    pt_s = (a_s.mean() - b_s.mean()) * 100.0
    pt_e = 0.8 * pt_n + 0.2 * pt_s
    return {
        "dn": round(pt_n, 2), "ci_n": (round(float(np.quantile(dn, 0.025)), 2), round(float(np.quantile(dn, 0.975)), 2)),
        "ds": round(pt_s, 2), "ci_s": (round(float(np.quantile(ds, 0.025)), 2), round(float(np.quantile(ds, 0.975)), 2)),
        "de": round(pt_e, 2), "ci_e": (round(float(np.quantile(de, 0.025)), 2), round(float(np.quantile(de, 0.975)), 2)),
    }


def eval_partition_predictions(df_p, split_name):
    y = df_p["label"].values.astype(int)
    pos = (y == 1)
    neg = (y == 0)
    sessions_pos = df_p["session"].values[pos]

    pvis = df_p["p_vis_roi"].values
    pac = df_p["p_ac"].values
    prf = df_p["p_rf_norm"].values
    pfn = df_p["p_full_norm"].values
    pfs = df_p["p_full_silent"].values
    pass_a = df_p["pass_a"].values.astype(bool)
    pass_lr = df_p["pass_lr"].values.astype(bool)
    g_kd = df_p["g_kd"].values

    fast_n = pass_a & (prf >= 0.85)
    fast_lr = pass_lr & (prf >= 0.85)
    # OOF-calibrated tau_conflict (BG_RF <= 3%) strictly on training folds
    rf_c = np.zeros(len(df_p), dtype=bool)
    for sd in [42, 1024, 2026]:
        ms = (df_p["seed"].values == sd)
        for f in [1, 2, 3, 4, 5]:
            mv = ms & (df_p["fold"].values == f)
            mt = ms & (df_p["fold"].values != f)
            bg_tr = mt & neg
            eff_g = np.where(pass_a[bg_tr] & (pvis[bg_tr] < 0.50), g_kd[bg_tr], -1.0)
            tau_c = float(np.quantile(eff_g, 0.97))
            rf_c[mv] = pass_a[mv] & (pvis[mv] < 0.50) & (g_kd[mv] >= tau_c)

    ones = np.ones(len(df_p), dtype=float)
    zeros = np.zeros(len(df_p), dtype=float)
    gn = np.where(prf >= 0.50, 0.65, 1.35)
    methods = {
        "AO-Tri": (pfn, pfs, ones, ones, ones, ones, False),
        "T1": (np.where(pass_a, pac, 0.0), np.where(pass_a, pac, 0.0), zeros, zeros, pass_a.astype(float), pass_a.astype(float), True),
        "T4 (gamma=0.65/1.35)": (np.where(~pass_a, 0.0, np.where(fast_n, prf, np.power(np.clip(pfn, 0, 1), gn))),
                                 np.where(~pass_a, 0.0, np.power(np.clip(pfs, 0, 1), 1.35)),
                                 pass_a.astype(float), pass_a.astype(float), (pass_a & (~fast_n)).astype(float), pass_a.astype(float), True),
        "T4 (gamma=1.0)": (np.where(~pass_a, 0.0, np.where(fast_n, prf, pfn)), np.where(~pass_a, 0.0, pfs),
                           pass_a.astype(float), pass_a.astype(float), (pass_a & (~fast_n)).astype(float), pass_a.astype(float), True),
        "T4_LogReg (gamma=1.0)": (np.where(~pass_lr, 0.0, np.where(fast_lr, prf, pfn)), np.where(~pass_lr, 0.0, pfs),
                                  pass_lr.astype(float), pass_lr.astype(float), (pass_lr & (~fast_lr)).astype(float), pass_lr.astype(float), True),
        "T5-Conflict (RF<=3%)": (np.where(~pass_a, 0.0, np.where(rf_c, np.maximum(pac, pfn), pac)),
                                 np.where(~pass_a, 0.0, np.where(rf_c, np.maximum(pac, pfs), pac)),
                                 rf_c.astype(float), rf_c.astype(float), pass_a.astype(float), pass_a.astype(float), True),
    }

    preds = {}
    rows = []
    for mname, (sc_n, sc_s, rf_n, rf_s, cam_n, cam_s, inc_mcu) in methods.items():
        pn_or = np.zeros(len(df_p), int); ps_or = np.zeros(len(df_p), int)
        pn_st = np.zeros(len(df_p), int); ps_st = np.zeros(len(df_p), int)
        for sd in [42, 1024, 2026]:
            ms = (df_p["seed"].values == sd)
            for f in [1, 2, 3, 4, 5]:
                mv = ms & (df_p["fold"].values == f)
                mt = ms & (df_p["fold"].values != f)
                tau_or = max(float(np.quantile(sc_n[mv & neg], 0.99)), 1e-5)
                tau_st = max(float(np.quantile(sc_n[mt & neg], 0.99)), 1e-5)
                pn_or[mv] = (sc_n[mv] >= tau_or).astype(int)
                ps_or[mv] = (sc_s[mv] >= tau_or).astype(int)
                pn_st[mv] = (sc_n[mv] >= tau_st).astype(int)
                ps_st[mv] = (sc_s[mv] >= tau_st).astype(int)
        preds[mname] = (pn_or, ps_or, pn_st, ps_st)

        r_rf_bg = rf_n[neg].mean()
        r_cam_bg = cam_n[neg].mean()
        r_rf = 0.95 * r_rf_bg + 0.05 * (0.8 * rf_n[pos].mean() + 0.2 * rf_s[pos].mean())
        r_cam = 0.95 * r_cam_bg + 0.05 * (0.8 * cam_n[pos].mean() + 0.2 * cam_s[pos].mean())
        pA, sA, pBp, sBp, pBh, sBh = calc_power_mcu(r_rf, r_cam, include_mcu=inc_mcu)

        rn_or, rs_or = pn_or[pos].mean() * 100.0, ps_or[pos].mean() * 100.0
        eff_or = 0.8 * rn_or + 0.2 * rs_or
        rn_st, rs_st = pn_st[pos].mean() * 100.0, ps_st[pos].mean() * 100.0
        eff_st = 0.8 * rn_st + 0.2 * rs_st
        fpr_st = pn_st[neg].mean() * 100.0

        rows.append({
            "split": split_name, "method": mname,
            "bg_cam_pct": round(r_cam_bg * 100.0, 2), "bg_rf_pct": round(r_rf_bg * 100.0, 2),
            "or_norm": round(rn_or, 2), "or_sil": round(rs_or, 2), "or_eff": round(eff_or, 2),
            "st_norm": round(rn_st, 2), "st_sil": round(rs_st, 2), "st_eff": round(eff_st, 2), "st_fpr": round(fpr_st, 2),
            "profA_mw": pA, "profA_sav": sA, "profB_pluto_mw": pBp, "profB_pluto_sav": sBp, "profB_hackrf_mw": pBh, "profB_hackrf_sav": sBh,
        })

    # Bootstrap diffs on Oracle & Strict OOF
    boot = []
    for mA, mB in [("T5-Conflict (RF<=3%)", "T1"),
                   ("T5-Conflict (RF<=3%)", "T4 (gamma=1.0)"),
                   ("T5-Conflict (RF<=3%)", "T4 (gamma=0.65/1.35)"),
                   ("T4 (gamma=1.0)", "T4 (gamma=0.65/1.35)"),
                   ("T4 (gamma=1.0)", "T4_LogReg (gamma=1.0)"),
                   ("T4 (gamma=1.0)", "AO-Tri"),
                   ("T5-Conflict (RF<=3%)", "AO-Tri")]:
        for reg, in_, is_ in [("Oracle@1%", 0, 1), ("Strict_OOF", 2, 3)]:
            b = session_boot_diff(sessions_pos, preds[mA][in_][pos], preds[mA][is_][pos], preds[mB][in_][pos], preds[mB][is_][pos])
            boot.append({
                "split": split_name, "regime": reg, "comp": f"{mA} - {mB}",
                "diff_norm": b["dn"], "ci_norm": str(b["ci_n"]),
                "diff_sil": b["ds"], "ci_sil": str(b["ci_s"]),
                "diff_eff": b["de"], "ci_eff": str(b["ci_e"]),
            })
    return rows, boot


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_dir = os.environ.get("TRIDENT_DATASET_DIR", os.path.join(parent_dir, "Dataset"))
    all_samples = get_ordered_all_samples(base_dir)
    y_all = np.array([int(s["label"]) for s in all_samples], dtype=int)
    groups_all = np.array([str(s["group"]) for s in all_samples])
    X_ast_10s, X_896_10s, _, _, _ = extract_or_load_features(all_samples, torch.device("cpu"))

    # 1. Default split directly from canonical locked spark_master_ledger.csv (100% consistent with Section 3!)
    import joblib
    df_led = pd.read_csv(os.path.join(RESULTS_DIR, "spark_master_ledger.csv"))
    def_df = df_led[df_led["method"] == "T4"].sort_values(["seed", "fold", "sample_idx"]).reset_index(drop=True)
    ckpt = joblib.load(os.path.join(current_dir, "checkpoints", "kd_896d_gbdt_5fold.joblib"))
    sgkf_def = StratifiedGroupKFold(n_splits=5)
    pa_map, g_map, plr_map = {}, {}, {}
    for fi, (tri, vai) in enumerate(sgkf_def.split(np.arange(len(all_samples)), y_all, groups_all)):
        fk = ckpt["folds"][f"fold_{fi+1}"]
        sc = np.clip(fk["model"].predict(X_896_10s[vai]), 0.0, 1.0)
        th = float(fk["thresholds"]["budget_35"])
        # 896D-LogReg gate strictly OOF on tri
        inner = StratifiedGroupKFold(n_splits=4)
        oof_lr = np.zeros(len(tri))
        for itr, iva in inner.split(tri, y_all[tri], groups_all[tri]):
            c = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=42))
            c.fit(X_896_10s[tri][itr], y_all[tri][itr])
            oof_lr[iva] = c.predict_proba(X_896_10s[tri][iva])[:, 1]
        th_lr = calibrate_th_from_oof(y_all[tri], oof_lr, 0.35)
        clf_lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=42))
        clf_lr.fit(X_896_10s[tri], y_all[tri])
        sc_lr = clf_lr.predict_proba(X_896_10s[vai])[:, 1]
        for i_s, sv, slr in zip(vai, sc, sc_lr):
            g_map[int(i_s)] = float(sv); pa_map[int(i_s)] = bool(sv >= th); plr_map[int(i_s)] = bool(slr >= th_lr)
    def_df["g_kd"] = [g_map[int(i)] for i in def_df["sample_idx"].values]
    def_df["pass_a"] = [pa_map[int(i)] for i in def_df["sample_idx"].values]
    def_df["pass_lr"] = [plr_map[int(i)] for i in def_df["sample_idx"].values]

    all_rows, all_boot = eval_partition_predictions(def_df, "Default (Canonical Ledger)")

    # 2. Shuffled A (101), Shuffled B (202), Shuffled C (303)
    ds_all = SoundfileCascadeDataset(all_samples)
    A_all = torch.stack([ds_all[i][0] for i in range(len(ds_all))])
    R_all = torch.stack([ds_all[i][1] for i in range(len(ds_all))])
    C_all = torch.stack([ds_all[i][2] for i in range(len(ds_all))])
    Y_all = torch.tensor(y_all, dtype=torch.float32)

    for sp_name, sp_seed in [("Shuffled A (seed=101)", 101), ("Shuffled B (seed=202)", 202), ("Shuffled C (seed=303)", 303)]:
        print(f"Running {sp_name} (3 seeds x 5 folds on {device})...", flush=True)
        sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=sp_seed)
        splits = list(sgkf.split(np.arange(len(all_samples)), y_all, groups_all))
        rec_list = []
        for sd in [42, 1024, 2026]:
            for f_idx, (tr_i, va_i) in enumerate(splits, start=1):
                # Train KD-896D-GBDT gate strictly on tr_i
                inner = StratifiedGroupKFold(n_splits=4)
                t_tr = compute_leak_free_teacher_logits(X_ast_10s[tr_i], y_all[tr_i], groups_all[tr_i])
                sy_tr = 0.35 * y_all[tr_i] + 0.65 * (1.0 / (1.0 + np.exp(-t_tr / 2.0)))
                oof_kd = np.zeros(len(tr_i))
                for itr, iva in inner.split(tr_i, y_all[tr_i], groups_all[tr_i]):
                    r = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=100, l2_regularization=1.0, random_state=sd)
                    r.fit(X_896_10s[tr_i][itr], sy_tr[itr])
                    oof_kd[iva] = np.clip(r.predict(X_896_10s[tr_i][iva]), 0.0, 1.0)
                th_kd = calibrate_th_from_oof(y_all[tr_i], oof_kd, 0.35)
                reg = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=100, l2_regularization=1.0, random_state=sd)
                reg.fit(X_896_10s[tr_i], sy_tr)
                g_va = np.clip(reg.predict(X_896_10s[va_i]), 0.0, 1.0)
                pa_va = (g_va >= th_kd)

                # Train 896D-LogReg gate strictly on tr_i
                oof_lr = np.zeros(len(tr_i))
                for itr, iva in inner.split(tr_i, y_all[tr_i], groups_all[tr_i]):
                    c = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=sd))
                    c.fit(X_896_10s[tr_i][itr], y_all[tr_i][itr])
                    oof_lr[iva] = c.predict_proba(X_896_10s[tr_i][iva])[:, 1]
                th_lr = calibrate_th_from_oof(y_all[tr_i], oof_lr, 0.35)
                clf_lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=sd))
                clf_lr.fit(X_896_10s[tr_i], y_all[tr_i])
                plr_va = (clf_lr.predict_proba(X_896_10s[va_i])[:, 1] >= th_lr)

                # Train UnifiedBenchmarkModel(64)
                torch.manual_seed(sd + f_idx); np.random.seed(sd + f_idx)
                model = UnifiedBenchmarkModel(64).to(device)
                opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
                crit = nn.BCEWithLogitsLoss()
                A_tr, R_tr = A_all[tr_i].to(device), R_all[tr_i].to(device)
                C_tr = mask_outer_background(C_all[tr_i].to(device))
                y_tr_t = Y_all[tr_i].to(device)
                n_tr = len(tr_i)
                for _ in range(20):
                    model.train()
                    perm = torch.randperm(n_tr, device=device)
                    for i in range(0, n_tr, 16):
                        bi = perm[i:i + 16]
                        a, r, c, lbl = A_tr[bi], R_tr[bi], C_tr[bi], y_tr_t[bi]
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
                        loss = (crit(out["lr"], lbl) + crit(out["lc"], lbl) + crit(out["lac"], lbl)
                                + crit(out["lar"], lbl) + crit(out["l_full"], lbl) + crit(out["l_gmu"], lbl))
                        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()

                model.eval()
                A_va, R_va = A_all[va_i].to(device), R_all[va_i].to(device)
                C_va = mask_outer_background(C_all[va_i].to(device))
                bg_pool = R_va[y_all[va_i] == 0]
                R_sil = bg_pool[torch.tensor(np.random.RandomState(sd * 10 + (f_idx - 1)).choice(len(bg_pool), len(va_i), True), device=device)]
                with torch.no_grad():
                    on = model(A_va, R_va, C_va)
                    os_ = model(A_va, R_sil, C_va, rf_fusion=R_sil)
                pvis = on["pc"].cpu().numpy()
                prf = on["pr"].cpu().numpy()
                pac = torch.sigmoid(on["lac"]).cpu().numpy()
                pfn = torch.sigmoid(on["l_full"]).cpu().numpy()
                pfs = torch.sigmoid(os_["l_full"]).cpu().numpy()

                for k_i, idx_s in enumerate(va_i):
                    rec_list.append({
                        "seed": sd, "fold": f_idx, "sample_idx": int(idx_s),
                        "session": str(groups_all[idx_s]), "label": int(y_all[idx_s]),
                        "p_vis_roi": float(pvis[k_i]), "p_rf_norm": float(prf[k_i]),
                        "p_ac": float(pac[k_i]), "p_full_norm": float(pfn[k_i]),
                        "p_full_silent": float(pfs[k_i]), "g_kd": float(g_va[k_i]),
                        "pass_a": bool(pa_va[k_i]), "pass_lr": bool(plr_va[k_i]),
                    })
        sp_df = pd.DataFrame(rec_list)
        r_sp, b_sp = eval_partition_predictions(sp_df, sp_name)
        all_rows.extend(r_sp)
        all_boot.extend(b_sp)

    res_df = pd.DataFrame(all_rows)
    boot_df = pd.DataFrame(all_boot)
    res_csv = os.path.join(RESULTS_DIR, "p1_shuffled_splits_t5_gamma1.csv")
    boot_csv = os.path.join(RESULTS_DIR, "p1_shuffled_splits_t5_bootstrap_ci.csv")
    res_df.to_csv(res_csv, index=False)
    boot_df.to_csv(boot_csv, index=False)

    print("\n" + "=" * 135)
    print(f"📊 4-PARTITION ROBUSTNESS: AO-Tri vs T1 vs T4(gamma=1) vs T5-Conflict(RF<=3%) [{time.time()-t0:.1f}s]")
    print("=" * 135)
    print(res_df[["split", "method", "bg_rf_pct", "or_norm", "or_sil", "or_eff", "st_eff", "st_fpr", "profA_mw", "profB_pluto_mw"]].to_string(index=False))

    print("\n--- 4-Partition Mean ± Std ---")
    for m in ["AO-Tri", "T1", "T4 (gamma=0.65/1.35)", "T4 (gamma=1.0)", "T4_LogReg (gamma=1.0)", "T5-Conflict (RF<=3%)"]:
        sub = res_df[res_df["method"] == m]
        print(f"  {m:22s}: BG_RF={sub['bg_rf_pct'].mean():5.1f}±{sub['bg_rf_pct'].std():3.1f}% | "
              f"Or_Eff={sub['or_eff'].mean():5.2f}±{sub['or_eff'].std():4.2f}% (N={sub['or_norm'].mean():5.2f}/S={sub['or_sil'].mean():5.2f}) | "
              f"OOF_Eff={sub['st_eff'].mean():5.2f}±{sub['st_eff'].std():4.2f}% | "
              f"Pluto+MCU={sub['profB_pluto_mw'].mean():5.1f}±{sub['profB_pluto_mw'].std():4.1f} mW")

    print("\n--- Key Bootstrap CIs (Oracle@1% & Strict OOF) ---")
    print(boot_df.to_string(index=False))
    print(f"\n✅ Saved {res_csv} & {boot_csv}")


if __name__ == "__main__":
    main()
