import os
import sys
import time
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

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

warnings.filterwarnings("ignore")

from cascade.step0_export_master_ledger import mask_outer_background, UnifiedBenchmarkModel
from cascade.step4_visual_robustness_and_translation import translate_image_tensor
from cascade.p1_improve_deployable_gate import (
    get_ordered_all_samples, extract_or_load_features,
    compute_leak_free_teacher_logits, calibrate_th_from_oof
)
from cascade.p2_multiseed_stress_tests import SoundfileCascadeDataset

RESULTS_DIR = os.path.join(current_dir, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def main():
    """
    Fixed 3-Seed Visual Translation Stress Test (exact Step 4 protocol):
      - Real background RF pool (R_sil = bg_pool[...]) instead of zero tensor
      - Exact 1% FPR / 5% FPR thresholds calibrated at shift=0.0 (NOT hardcoded 0.65!)
      - Averaged over all 4 shift directions (right, left, down, up)
      - Reports ALL methods: Unimodal Camera, AO-Tri, T1 (A->C), T4 Normal, T4 Silent, T4 Eff
      - Tested with BOTH 896D-LogReg (baseline) AND KD-896D-GBDT (improved gate)
    """
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_dir = os.environ.get("TRIDENT_DATASET_DIR", os.path.join(parent_dir, "Dataset"))
    all_samples = get_ordered_all_samples(base_dir)
    y_all = np.array([int(s["label"]) for s in all_samples], dtype=int)
    groups_all = np.array([str(s["group"]) for s in all_samples])

    X_ast_10s, X_896_10s, _, _, _ = extract_or_load_features(all_samples, device)

    ds_all = SoundfileCascadeDataset(all_samples)
    A_all, R_all, C_all, Y_all = [], [], [], []
    for i in range(len(ds_all)):
        a, r, c, y = ds_all[i]
        A_all.append(a); R_all.append(r); C_all.append(c); Y_all.append(y)
    A_all, R_all, C_all, Y_all = torch.stack(A_all), torch.stack(R_all), torch.stack(C_all), torch.stack(Y_all)

    seeds = [42, 1024, 2026]
    shifts = [0.0, 0.10, 0.20, 0.30, 0.40]
    directions = ["right", "left", "down", "up"]
    sgkf = StratifiedGroupKFold(n_splits=5)
    splits = list(sgkf.split(np.arange(len(all_samples)), y_all, groups_all))

    seed_rows = []
    print("🚀 Running Fixed 3-Seed Visual Translation Stress Test (Exact Step 4 Protocol: Cam-Only, AO-Tri, T1, T4)...", flush=True)

    for sd in seeds:
        torch.manual_seed(sd)
        np.random.seed(sd)
        # Store per-fold means for each (gate_name, shift)
        rec_buf = {
            (g, sh): {"cam_only": [], "ao_eff": [], "t1_eff": [], "t4_norm": [], "t4_sil": [], "t4_eff": []}
            for g in ["896D-LogReg", "KD-896D-GBDT"] for sh in shifts
        }

        for fold_idx, (tr_idx, va_idx) in enumerate(splits):
            y_tr, g_tr = y_all[tr_idx], groups_all[tr_idx]
            inner = StratifiedGroupKFold(n_splits=4)
            inner_splits = list(inner.split(tr_idx, y_tr, g_tr))

            # 1) Both gates calibrated strictly on inner-4-fold OOF (budget FPR <= 35%)
            oof_lr = np.zeros(len(tr_idx))
            for itr, iva in inner_splits:
                c = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=sd))
                c.fit(X_896_10s[tr_idx][itr], y_tr[itr])
                oof_lr[iva] = c.predict_proba(X_896_10s[tr_idx][iva])[:, 1]
            clf_lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=sd))
            clf_lr.fit(X_896_10s[tr_idx], y_tr)
            pa_lr = clf_lr.predict_proba(X_896_10s[va_idx])[:, 1]
            th_lr = calibrate_th_from_oof(y_tr, oof_lr, 0.35)

            teacher_tr = compute_leak_free_teacher_logits(X_ast_10s[tr_idx], y_tr, g_tr)
            soft_y_tr = 0.35 * y_tr + 0.65 * (1.0 / (1.0 + np.exp(-teacher_tr / 2.0)))
            oof_kd = np.zeros(len(tr_idx))
            for itr, iva in inner_splits:
                r = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=100, l2_regularization=1.0, random_state=sd)
                r.fit(X_896_10s[tr_idx][itr], soft_y_tr[itr])
                oof_kd[iva] = np.clip(r.predict(X_896_10s[tr_idx][iva]), 0.0, 1.0)
            reg_kd = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=100, l2_regularization=1.0, random_state=sd)
            reg_kd.fit(X_896_10s[tr_idx], soft_y_tr)
            pa_kd = np.clip(reg_kd.predict(X_896_10s[va_idx]), 0.0, 1.0)
            th_kd = calibrate_th_from_oof(y_tr, oof_kd, 0.35)

            # 2) Train C3 UnifiedBenchmarkModel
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
                    loss = crit(out["lr"], lbl) + crit(out["lc"], lbl) + crit(out["lac"], lbl) + crit(out["lar"], lbl) + crit(out["l_full"], lbl)
                    opt.zero_grad(set_to_none=True); loss.backward(); opt.step()

            model.eval()
            A_va, R_va, C_va_raw = A_all[va_idx].to(device), R_all[va_idx].to(device), C_all[va_idx].to(device)
            Y_va = y_all[va_idx]
            pos_m, neg_m = (Y_va == 1), (Y_va == 0)

            # Real background RF spectrograms for silent drone simulation (exact Step 4!)
            bg_pool = R_va[neg_m]
            R_sil = bg_pool[torch.tensor(np.random.RandomState(sd * 10 + fold_idx).choice(len(bg_pool), len(Y_va), True), device=device)]

            # Calibrate shift=0.0 baseline thresholds
            C_0 = mask_outer_background(C_va_raw)
            with torch.no_grad():
                o0 = model(A_va, R_va, C_0)
            pc0 = o0["pc"].cpu().numpy()
            pr0 = o0["pr"].cpu().numpy()
            pac0 = torch.sigmoid(o0["lac"]).cpu().numpy()
            pfull0 = torch.sigmoid(o0["l_full"]).cpu().numpy()

            tau_cam = max(float(np.quantile(pc0[neg_m], 0.95)), 1e-5)
            tau_ao = max(float(np.quantile(pfull0[neg_m], 0.99)), 1e-5)

            gate_configs = [
                ("896D-LogReg", pa_lr >= th_lr),
                ("KD-896D-GBDT", pa_kd >= th_kd),
            ]
            taus = {}
            for gname, pass_a in gate_configs:
                t1_0 = np.where(pass_a, pac0, 0.0)
                fast0 = pass_a & (pr0 >= 0.85)
                cond0 = np.power(np.clip(pfull0, 0, 1), np.where(pr0 >= 0.50, 0.65, 1.35))
                t4_0 = np.where(~pass_a, 0.0, np.where(fast0, pr0, cond0))
                taus[gname] = (
                    max(float(np.quantile(t1_0[neg_m], 0.99)), 1e-5),
                    max(float(np.quantile(t4_0[neg_m], 0.99)), 1e-5),
                )

            for sh in shifts:
                dirs_run = ["right"] if sh == 0.0 else directions
                dir_res = {g: {"cam": [], "ao": [], "t1": [], "t4n": [], "t4s": [], "t4e": []} for g, _ in gate_configs}
                for d_name in dirs_run:
                    C_sh = translate_image_tensor(C_va_raw, sh, direction=d_name)
                    with torch.no_grad():
                        on = model(A_va, R_va, C_sh)
                        os_ = model(A_va, R_sil, C_sh, rf_fusion=R_sil)
                    pc_n = on["pc"].cpu().numpy()
                    pr_n = on["pr"].cpu().numpy()
                    pac_n = torch.sigmoid(on["lac"]).cpu().numpy()
                    pac_s = torch.sigmoid(os_["lac"]).cpu().numpy()
                    pfull_n = torch.sigmoid(on["l_full"]).cpu().numpy()
                    pfull_s = torch.sigmoid(os_["l_full"]).cpu().numpy()

                    cam_r = (pc_n[pos_m] >= tau_cam).mean() * 100.0
                    ao_r = (0.8 * (pfull_n[pos_m] >= tau_ao).mean() + 0.2 * (pfull_s[pos_m] >= tau_ao).mean()) * 100.0

                    for gname, pass_a in gate_configs:
                        tau_t1, tau_t4 = taus[gname]
                        t1_n = np.where(pass_a, pac_n, 0.0)
                        t1_s = np.where(pass_a, pac_s, 0.0)
                        t1_r = (0.8 * (t1_n[pos_m] >= tau_t1).mean() + 0.2 * (t1_s[pos_m] >= tau_t1).mean()) * 100.0

                        fast_n = pass_a & (pr_n >= 0.85)
                        cond_n = np.power(np.clip(pfull_n, 0, 1), np.where(pr_n >= 0.50, 0.65, 1.35))
                        cond_s = np.power(np.clip(pfull_s, 0, 1), 1.35)
                        t4_n = np.where(~pass_a, 0.0, np.where(fast_n, pr_n, cond_n))
                        t4_s = np.where(~pass_a, 0.0, cond_s)

                        rn4 = (t4_n[pos_m] >= tau_t4).mean() * 100.0
                        rs4 = (t4_s[pos_m] >= tau_t4).mean() * 100.0
                        dir_res[gname]["cam"].append(cam_r)
                        dir_res[gname]["ao"].append(ao_r)
                        dir_res[gname]["t1"].append(t1_r)
                        dir_res[gname]["t4n"].append(rn4)
                        dir_res[gname]["t4s"].append(rs4)
                        dir_res[gname]["t4e"].append(0.8 * rn4 + 0.2 * rs4)

                for gname, _ in gate_configs:
                    rec_buf[(gname, sh)]["cam_only"].append(np.mean(dir_res[gname]["cam"]))
                    rec_buf[(gname, sh)]["ao_eff"].append(np.mean(dir_res[gname]["ao"]))
                    rec_buf[(gname, sh)]["t1_eff"].append(np.mean(dir_res[gname]["t1"]))
                    rec_buf[(gname, sh)]["t4_norm"].append(np.mean(dir_res[gname]["t4n"]))
                    rec_buf[(gname, sh)]["t4_sil"].append(np.mean(dir_res[gname]["t4s"]))
                    rec_buf[(gname, sh)]["t4_eff"].append(np.mean(dir_res[gname]["t4e"]))

        for gname in ["896D-LogReg", "KD-896D-GBDT"]:
            for sh in shifts:
                b = rec_buf[(gname, sh)]
                seed_rows.append({
                    "seed": sd, "gate": gname, "shift_pct": int(round(sh * 100)),
                    "cam_only_pct": float(np.mean(b["cam_only"])),
                    "ao_tri_eff_pct": float(np.mean(b["ao_eff"])),
                    "t1_eff_pct": float(np.mean(b["t1_eff"])),
                    "t4_norm_pct": float(np.mean(b["t4_norm"])),
                    "t4_silent_pct": float(np.mean(b["t4_sil"])),
                    "t4_eff_pct": float(np.mean(b["t4_eff"])),
                })
        print(f"  Completed Seed {sd}", flush=True)

    df_raw = pd.DataFrame(seed_rows)
    agg = df_raw.groupby(["gate", "shift_pct"], sort=False).agg(
        cam_mean=("cam_only_pct", "mean"), cam_std=("cam_only_pct", "std"),
        ao_mean=("ao_tri_eff_pct", "mean"), ao_std=("ao_tri_eff_pct", "std"),
        t1_mean=("t1_eff_pct", "mean"), t1_std=("t1_eff_pct", "std"),
        t4n_mean=("t4_norm_pct", "mean"), t4n_std=("t4_norm_pct", "std"),
        t4s_mean=("t4_silent_pct", "mean"), t4s_std=("t4_silent_pct", "std"),
        t4e_mean=("t4_eff_pct", "mean"), t4e_std=("t4_eff_pct", "std"),
    ).reset_index()
    agg.to_csv(os.path.join(RESULTS_DIR, "p2_table7_visual_translation_3seeds_fixed.csv"), index=False)

    print("\n" + "=" * 145)
    print("📊 FIXED TABLE 5B: Visual Off-Center Translation (Exact Step 4 Protocol, 3 Seeds Mean ± Std)")
    print("=" * 145)
    for _, r in agg.iterrows():
        print(f"{r['gate']:<13} | Shift {int(r['shift_pct']):2d}% | "
              f"Cam={r['cam_mean']:5.1f}±{r['cam_std']:3.1f}% | "
              f"AO-Tri={r['ao_mean']:5.1f}±{r['ao_std']:3.1f}% | "
              f"T1={r['t1_mean']:5.1f}±{r['t1_std']:3.1f}% | "
              f"T4_Norm={r['t4n_mean']:5.1f}±{r['t4n_std']:3.1f}% | "
              f"T4_Sil={r['t4s_mean']:5.1f}±{r['t4s_std']:3.1f}% | "
              f"T4_Eff={r['t4e_mean']:5.1f}±{r['t4e_std']:3.1f}%")
    print(f"\n✅ Completed Fixed Visual Translation 3-Seed Test in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
