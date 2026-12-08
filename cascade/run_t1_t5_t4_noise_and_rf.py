"""
Evaluates T1, T5-Conflict (BG_RF<=3%), and T4 (gamma=1.0) on BOTH:
  Part A: 2.4 GHz RF Interference Stress Test (Table XII, 3 Seeds x 5 Folds, KD-896D-GBDT)
          Scenarios: Clean_Normal, Wideband_WiFi, BandLimited_24GHz_Burst, InBand_FHSS
          Compares: T1 (zero RF -> 100% immune), T5-Conflict (RF woken on ~4.5% conflict),
                    T4 Fixed RF, and T4 Adaptive RF.
  Part B: ESC-50 Acoustic Noise Stress Test (Table XIII, 3 Seeds x 5 Folds, Clean & Noise-Aware KD-GBDT)
          Strictly disjoint ESC-50 Train (Folds 1-3) vs Test (Folds 4-5) across Wind, Rain, Traffic, Human
          at Clean / 20 / 10 / 0 dB, reporting EffRec, BG_Cam, BG_RF, and Profile A/B (+50 mW MCU) power
          for ALL THREE topologies: T1, T5-Conflict (RF<=3%), and T4 (gamma=1.0).
"""

import os
import sys
import time
import warnings
import numpy as np
import pandas as pd
import joblib
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.ensemble import HistGradientBoostingRegressor

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

warnings.filterwarnings("ignore")

from cascade.step0_export_master_ledger import mask_outer_background, UnifiedBenchmarkModel
from cascade.step5_rf_interference_adaptive_fastpath import compute_rf_ambient_stats, adaptive_fast_path_threshold
from cascade.p1_improve_deployable_gate import (
    get_ordered_all_samples, extract_or_load_features, extract_896d_from_wave,
    compute_leak_free_teacher_logits, calibrate_th_from_oof
)
from cascade.p2_multiseed_stress_tests import SoundfileCascadeDataset
from cascade.p1_noise_aware_kd_gbdt import load_disjoint_esc50_banks
from cascade.p1_acoustic_noise_stress_test import mix_at_snr

RESULTS_DIR = os.path.join(current_dir, "results")
MCU_MW = 50.0
AO_A, AO_Bp, AO_Bh = 8858.0, 1625.9, 2625.9


def calc_power_mcu(r_rf, r_cam):
    pA = 350.0 + r_rf * 2508.0 + r_cam * 6000.0 + MCU_MW
    pBp = 0.9 + r_rf * 1500.0 + r_cam * 125.0 + MCU_MW
    pBh = 0.9 + r_rf * 2500.0 + r_cam * 125.0 + MCU_MW
    return (
        round(pA, 1), round((1.0 - pA / AO_A) * 100.0, 1),
        round(pBp, 1), round((1.0 - pBp / AO_Bp) * 100.0, 1),
        round(pBh, 1), round((1.0 - pBh / AO_Bh) * 100.0, 1),
    )


def run_part_a_rf_interference(all_samples, y_all, groups_all, X_896_10s, ckpt, device):
    print("\n" + "=" * 115)
    print("📡 PART A: 2.4 GHz RF INTERFERENCE STRESS TEST — T1 vs T5-Conflict vs T4 (Fixed & Adaptive) [3 Seeds, gamma=1.0]")
    print("=" * 115, flush=True)

    ds_all = SoundfileCascadeDataset(all_samples)
    A_all = torch.stack([ds_all[i][0] for i in range(len(ds_all))])
    R_all = torch.stack([ds_all[i][1] for i in range(len(ds_all))])
    C_all = torch.stack([ds_all[i][2] for i in range(len(ds_all))])
    Y_all = torch.tensor(y_all, dtype=torch.float32)

    sgkf = StratifiedGroupKFold(n_splits=5)
    splits = list(sgkf.split(np.arange(len(all_samples)), y_all, groups_all))

    g_kd = np.zeros(len(all_samples)); pass_kd = np.zeros(len(all_samples), bool)
    for fi, (_, vai) in enumerate(splits):
        fk = ckpt["folds"][f"fold_{fi+1}"]
        sc = np.clip(fk["model"].predict(X_896_10s[vai]), 0.0, 1.0)
        g_kd[vai] = sc; pass_kd[vai] = (sc >= float(fk["thresholds"]["budget_35"]))

    scenarios = ["Clean_Normal", "Wideband_WiFi", "BandLimited_24GHz_Burst", "InBand_FHSS"]
    methods = ["T1 (Audio->Cam)", "T5-Conflict (RF<=3%)", "T4-Fixed (gamma=1.0)", "T4-Adaptive (gamma=1.0)"]
    seed_rows = []

    for sd in [42, 1024, 2026]:
        acc = {(sc, m): {"rec": [], "fpr": []} for sc in scenarios for m in methods}
        for fi, (tr_i, va_i) in enumerate(splits):
            torch.manual_seed(sd + fi); np.random.seed(sd + fi)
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
                    rf_f = r.clone(); rep_m = torch.zeros(len(lbl), dtype=torch.bool, device=device)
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
            tr_q50, _, tr_pfr = compute_rf_ambient_stats(R_tr[y_all[tr_i] == 0])
            tr_fm, tr_fs = float(np.mean(tr_q50)), float(np.std(tr_q50) + 1e-4)
            tr_pm, tr_ps = float(np.mean(tr_pfr)), float(np.std(tr_pfr) + 1e-4)

            A_va, R_va = A_all[va_i].to(device), R_all[va_i].to(device)
            C_va = mask_outer_background(C_all[va_i].to(device))
            Y_va = y_all[va_i]; pos_m = (Y_va == 1); neg_m = (Y_va == 0)
            pass_a = pass_kd[va_i]; g_va = g_kd[va_i]

            # Calibrate clean-domain decision thresholds on training fold (or clean val @ 1% FPR for apples-to-apples)
            with torch.no_grad():
                o_tr = model(A_tr, R_tr, C_tr)
            pc_tr = o_tr["pc"].cpu().numpy()
            bg_tr = (y_all[tr_i] == 0)
            tau_conf = float(np.quantile(np.where(pass_kd[tr_i][bg_tr] & (pc_tr[bg_tr] < 0.50), g_kd[tr_i][bg_tr], -1.0), 0.97))

            with torch.no_grad():
                o0 = model(A_va, R_va, C_va)
            pc0 = o0["pc"].cpu().numpy(); pr0 = o0["pr"].cpu().numpy()
            pac0 = torch.sigmoid(o0["lac"]).cpu().numpy(); pf0 = torch.sigmoid(o0["l_full"]).cpu().numpy()
            tau_t1 = max(float(np.quantile(np.where(pass_a, pac0, 0.0)[neg_m], 0.99)), 1e-5)
            rf_c0 = pass_a & (pc0 < 0.50) & (g_va >= tau_conf)
            tau_t5 = max(float(np.quantile(np.where(~pass_a, 0.0, np.where(rf_c0, np.maximum(pac0, pf0), pac0))[neg_m], 0.99)), 1e-5)
            tau_t4 = max(float(np.quantile(np.where(~pass_a, 0.0, np.where(pr0 >= 0.85, pr0, pf0))[neg_m], 0.99)), 1e-5)

            rng_t = torch.Generator(device=device).manual_seed(sd * 10 + fi)
            noise_b = torch.rand(R_va.shape, generator=rng_t, device=device)
            R_wifi = torch.clamp(R_va + 0.65 * noise_b, 0.0, 1.0)
            R_burst = R_va.clone()
            H_rf = R_va.shape[2]; bs, be = int(H_rf * 0.3), int(H_rf * 0.7)
            R_burst[:, :, bs:be, :] = torch.clamp(R_burst[:, :, bs:be, :] + 0.60 * noise_b[:, :, bs:be, :], 0.0, 1.0)
            pos_pool = R_tr[y_all[tr_i] == 1]
            R_fhss = pos_pool[torch.randint(0, len(pos_pool), (len(va_i),), generator=rng_t, device=device)]

            rf_map = {"Clean_Normal": R_va, "Wideband_WiFi": R_wifi, "BandLimited_24GHz_Burst": R_burst, "InBand_FHSS": R_fhss}
            for sc_name, R_cur in rf_map.items():
                with torch.no_grad():
                    oc = model(A_va, R_cur, C_va)
                pc = oc["pc"].cpu().numpy(); pr = oc["pr"].cpu().numpy()
                pac = torch.sigmoid(oc["lac"]).cpu().numpy(); pf = torch.sigmoid(oc["l_full"]).cpu().numpy()

                # 1. T1 (zero RF)
                p_t1 = (np.where(pass_a, pac, 0.0) >= tau_t1).astype(int)
                # 2. T5-Conflict (RF only on conflict)
                rf_c = pass_a & (pc < 0.50) & (g_va >= tau_conf)
                p_t5 = (np.where(~pass_a, 0.0, np.where(rf_c, np.maximum(pac, pf), pac)) >= tau_t5).astype(int)
                # 3. T4-Fixed (gamma=1.0)
                p_t4f = (np.where(~pass_a, 0.0, np.where(pr >= 0.85, pr, pf)) >= tau_t4).astype(int)
                # 4. T4-Adaptive (gamma=1.0)
                ef, _, pfr = compute_rf_ambient_stats(R_cur)
                tau_ad = adaptive_fast_path_threshold(ef, pfr, tr_fm, tr_fs, tr_pm, tr_ps)
                rf_pol = (tau_ad > 1.0)
                sc_ad = np.where(~pass_a, 0.0, np.where(rf_pol, pac, np.where(pr >= tau_ad, pr, pf)))
                p_t4a = (sc_ad >= tau_t4).astype(int)

                for mname, pred in [("T1 (Audio->Cam)", p_t1), ("T5-Conflict (RF<=3%)", p_t5),
                                    ("T4-Fixed (gamma=1.0)", p_t4f), ("T4-Adaptive (gamma=1.0)", p_t4a)]:
                    acc[(sc_name, mname)]["rec"].extend(pred[pos_m].tolist())
                    acc[(sc_name, mname)]["fpr"].extend(pred[neg_m].tolist())

        for sc in scenarios:
            for m in methods:
                seed_rows.append({
                    "seed": sd, "scenario": sc, "method": m,
                    "rec_pct": np.mean(acc[(sc, m)]["rec"]) * 100.0,
                    "fpr_pct": np.mean(acc[(sc, m)]["fpr"]) * 100.0,
                })

    df_rf = pd.DataFrame(seed_rows)
    agg = df_rf.groupby(["scenario", "method"], sort=False).agg(
        rec_mean=("rec_pct", "mean"), rec_std=("rec_pct", "std"),
        fpr_mean=("fpr_pct", "mean"), fpr_std=("fpr_pct", "std"),
    ).reset_index()
    out_csv = os.path.join(RESULTS_DIR, "p2_rf_interference_t1_t5_t4_gamma1.csv")
    agg.to_csv(out_csv, index=False)
    for sc in scenarios:
        print(f"\n  [{sc}]")
        for _, r in agg[agg["scenario"] == sc].iterrows():
            print(f"    {r['method']:25s} | Rec={r['rec_mean']:5.1f}±{r['rec_std']:3.1f}% | Actual FPR={r['fpr_mean']:5.1f}±{r['fpr_std']:3.1f}%")
    print(f"\n✅ Saved {out_csv}")


def run_part_b_noise_t1_t5_t4(all_samples, y_all, groups_all, X_ast_10s, X_896_10s):
    print("\n" + "=" * 115)
    print("🔊 PART B: ESC-50 ACOUSTIC NOISE STRESS TEST — T1 vs T5-Conflict vs T4 (Clean & Noise-Aware, gamma=1.0, +50 mW MCU)")
    print("=" * 115, flush=True)

    train_banks, test_banks = load_disjoint_esc50_banks()
    df_led = pd.read_csv(os.path.join(RESULTS_DIR, "spark_master_ledger.csv"))
    base = df_led[df_led["method"] == "T4"].sort_values(["seed", "fold", "sample_idx"]).reset_index(drop=True)
    y_b = base["label"].values.astype(int); pos = (y_b == 1); neg = (y_b == 0)
    pvis = base["p_vis_roi"].values; pac = base["p_ac"].values; prf = base["p_rf_norm"].values
    pfn = base["p_full_norm"].values; pfs = base["p_full_silent"].values
    sidx = base["sample_idx"].values.astype(int)

    import soundfile as sf
    waves_16k = []
    for s in all_samples:
        w, sr = sf.read(s["audio_path"], dtype="float32")
        if w.ndim > 1: w = w.mean(axis=1)
        if sr != 16000:
            import librosa
            w = librosa.resample(w, orig_sr=sr, target_sr=16000)
        if len(w) < 160000: w = np.pad(w, (0, 160000 - len(w)))
        else: w = w[:160000]
        waves_16k.append(w)

    noise_types = ["Wind", "Rain", "Traffic_Vehicle", "Human_Voice"]
    snrs = [20, 10, 0]
    sgkf = StratifiedGroupKFold(n_splits=5)
    splits = list(sgkf.split(np.arange(len(all_samples)), y_all, groups_all))

    # Precompute noisy 896-D test features (folds 4-5 noise bank) and train augmented features (folds 1-3 noise bank)
    rng_aug = np.random.RandomState(42)
    X_aug_list, y_aug_idx = [], []
    for i_s, w in enumerate(waves_16k):
        for nt in noise_types:
            nw = train_banks[nt][rng_aug.randint(len(train_banks[nt]))]
            nw = np.roll(nw, rng_aug.randint(0, len(nw)))
            snr_c = float(rng_aug.choice([20, 10, 0]))
            wm = mix_at_snr(w, nw, snr_c)
            X_aug_list.append(extract_896d_from_wave(wm))
            y_aug_idx.append(i_s)
    X_aug_all = np.array(X_aug_list, dtype=np.float32)
    y_aug_idx = np.array(y_aug_idx, dtype=int)

    X_test_noisy = {}
    for nt in noise_types:
        for snr in snrs:
            rng_t = np.random.RandomState(1000 + snr)
            feats = []
            for w in waves_16k:
                nw = test_banks[nt][rng_t.randint(len(test_banks[nt]))]
                nw = np.roll(nw, rng_t.randint(0, len(nw)))
                feats.append(extract_896d_from_wave(mix_at_snr(w, nw, float(snr))))
            X_test_noisy[(nt, snr)] = np.array(feats, dtype=np.float32)

    # Train Clean & Noise-Aware KD-896D-GBDT per fold (seed 42 deterministic across topologies)
    rows = []
    for m_label, use_aug in [("Clean KD-GBDT", False), ("Noise-Aware KD-GBDT", True)]:
        g_clean_oof = np.zeros(len(all_samples))
        th_per_fold = {}
        models_per_fold = {}
        for fi, (tr_i, va_i) in enumerate(splits):
            t_tr = compute_leak_free_teacher_logits(X_ast_10s[tr_i], y_all[tr_i], groups_all[tr_i])
            sy_tr = 0.35 * y_all[tr_i] + 0.65 * (1.0 / (1.0 + np.exp(-t_tr / 2.0)))
            tr_set = set(tr_i.tolist())
            if use_aug:
                aug_m = np.array([idx in tr_set for idx in y_aug_idx])
                sy_map = {int(idx): float(v) for idx, v in zip(tr_i, sy_tr)}
                X_fit = np.vstack([X_896_10s[tr_i], X_aug_all[aug_m]])
                y_fit = np.concatenate([sy_tr, np.array([sy_map[int(idx)] for idx in y_aug_idx[aug_m]])])
            else:
                X_fit, y_fit = X_896_10s[tr_i], sy_tr
            inner = StratifiedGroupKFold(n_splits=4)
            oof = np.zeros(len(tr_i))
            for itr, iva in inner.split(tr_i, y_all[tr_i], groups_all[tr_i]):
                if use_aug:
                    itr_set = set(tr_i[itr].tolist())
                    am = np.array([idx in itr_set for idx in y_aug_idx])
                    Xf = np.vstack([X_896_10s[tr_i][itr], X_aug_all[am]])
                    yf = np.concatenate([sy_tr[itr], np.array([sy_map[int(idx)] for idx in y_aug_idx[am]])])
                else:
                    Xf, yf = X_896_10s[tr_i][itr], sy_tr[itr]
                r = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=100, l2_regularization=1.0, random_state=42)
                r.fit(Xf, yf)
                oof[iva] = np.clip(r.predict(X_896_10s[tr_i][iva]), 0, 1)
            th_per_fold[fi] = calibrate_th_from_oof(y_all[tr_i], oof, 0.35)
            reg = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=100, l2_regularization=1.0, random_state=42)
            reg.fit(X_fit, y_fit)
            models_per_fold[fi] = reg
            g_clean_oof[va_i] = np.clip(reg.predict(X_896_10s[va_i]), 0, 1)

        # Calibrate clean-domain tau_conflict (BG_RF <= 3%) per fold
        g_clean_b = g_clean_oof[sidx]
        pa_clean_b = np.zeros(len(base), bool)
        for fi, (_, va_i) in enumerate(splits):
            va_set = set(va_i.tolist())
            m_va = np.array([i in va_set for i in sidx])
            pa_clean_b[m_va] = (g_clean_b[m_va] >= th_per_fold[fi])

        tau_conf_by_fold = {}
        for f in [1, 2, 3, 4, 5]:
            bg_tr = (base["fold"].values != f) & neg
            tau_conf_by_fold[f] = float(np.quantile(np.where(pa_clean_b[bg_tr] & (pvis[bg_tr] < 0.50), g_clean_b[bg_tr], -1.0), 0.97))

        # Evaluate Clean + 4 noises x 3 SNRs
        eval_conds = [("Clean", "Clean", X_896_10s)] + [(nt, str(snr), X_test_noisy[(nt, snr)]) for nt in noise_types for snr in snrs]
        for nt, snr_s, X_ev in eval_conds:
            g_ev = np.zeros(len(all_samples))
            pa_ev = np.zeros(len(all_samples), bool)
            for fi, (_, va_i) in enumerate(splits):
                sc = np.clip(models_per_fold[fi].predict(X_ev[va_i]), 0, 1)
                g_ev[va_i] = sc; pa_ev[va_i] = (sc >= th_per_fold[fi])
            ga = g_ev[sidx]; pa = pa_ev[sidx]
            rf_c = np.zeros(len(base), bool)
            for f in [1, 2, 3, 4, 5]:
                mf = (base["fold"].values == f)
                rf_c[mf] = pa[mf] & (pvis[mf] < 0.50) & (ga[mf] >= tau_conf_by_fold[f])
            fast = pa & (prf >= 0.85)

            for topo, sc_n, sc_s, rfn, rfs, camn, cams in [
                ("T1", np.where(pa, pac, 0.0), np.where(pa, pac, 0.0), np.zeros(len(base)), np.zeros(len(base)), pa.astype(float), pa.astype(float)),
                ("T5-Conflict (RF<=3%)", np.where(~pa, 0.0, np.where(rf_c, np.maximum(pac, pfn), pac)),
                 np.where(~pa, 0.0, np.where(rf_c, np.maximum(pac, pfs), pac)), rf_c.astype(float), rf_c.astype(float), pa.astype(float), pa.astype(float)),
                ("T4 (gamma=1.0)", np.where(~pa, 0.0, np.where(fast, prf, pfn)), np.where(~pa, 0.0, pfs),
                 pa.astype(float), pa.astype(float), (pa & ~fast).astype(float), pa.astype(float)),
            ]:
                pn = np.zeros(len(base), int); ps = np.zeros(len(base), int)
                for sd in [42, 1024, 2026]:
                    ms = base["seed"].values == sd
                    for f in [1, 2, 3, 4, 5]:
                        mv = ms & (base["fold"].values == f)
                        tau = max(float(np.quantile(sc_n[mv & neg], 0.99)), 1e-5)
                        pn[mv] = (sc_n[mv] >= tau).astype(int); ps[mv] = (sc_s[mv] >= tau).astype(int)
                rn, rs = pn[pos].mean() * 100.0, ps[pos].mean() * 100.0
                eff = 0.8 * rn + 0.2 * rs
                r_rf = 0.95 * rfn[neg].mean() + 0.05 * (0.8 * rfn[pos].mean() + 0.2 * rfs[pos].mean())
                r_cam = 0.95 * camn[neg].mean() + 0.05 * (0.8 * camn[pos].mean() + 0.2 * cams[pos].mean())
                pA, sA, pBp, sBp, pBh, sBh = calc_power_mcu(r_rf, r_cam)
                rows.append({
                    "model": m_label, "noise_type": nt, "snr_db": snr_s, "topology": topo,
                    "bg_cam_pct": round(camn[neg].mean() * 100.0, 1),
                    "bg_rf_pct": round(rfn[neg].mean() * 100.0, 1),
                    "eff_rec": round(eff, 2), "norm_rec": round(rn, 2), "sil_rec": round(rs, 2),
                    "profA_mw": pA, "profA_sav": sA, "profB_pluto_mw": pBp, "profB_pluto_sav": sBp,
                })

    df_n = pd.DataFrame(rows)
    out_csv = os.path.join(RESULTS_DIR, "p1_noise_t1_t5_t4_gamma1.csv")
    df_n.to_csv(out_csv, index=False)

    print("\n--- Macro-Average Across 4 Unseen ESC-50 Noises (T1 vs T5-Conflict vs T4, Profile B Pluto + 50 mW MCU) ---")
    for (mod, snr), sub in df_n.groupby(["model", "snr_db"], sort=False):
        print(f"\n  [{mod} | SNR={snr}]")
        for topo in ["T1", "T5-Conflict (RF<=3%)", "T4 (gamma=1.0)"]:
            t = sub[sub["topology"] == topo]
            print(f"    {topo:22s} | BG_Cam={t['bg_cam_pct'].mean():4.1f}% BG_RF={t['bg_rf_pct'].mean():4.1f}% | "
                  f"Eff={t['eff_rec'].mean():5.1f}% (N={t['norm_rec'].mean():5.1f}/S={t['sil_rec'].mean():5.1f}) | "
                  f"ProfA+MCU={t['profA_mw'].mean():6.1f}mW({t['profA_sav'].mean():4.1f}%) | "
                  f"Pluto+MCU={t['profB_pluto_mw'].mean():6.1f}mW({t['profB_pluto_sav'].mean():4.1f}%)")
    print(f"\n✅ Saved {out_csv}")


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_dir = os.environ.get("TRIDENT_DATASET_DIR", os.path.join(parent_dir, "Dataset"))
    all_samples = get_ordered_all_samples(base_dir)
    y_all = np.array([int(s["label"]) for s in all_samples], dtype=int)
    groups_all = np.array([str(s["group"]) for s in all_samples])
    X_ast_10s, X_896_10s, _, _, _ = extract_or_load_features(all_samples, torch.device("cpu"))
    ckpt = joblib.load(os.path.join(current_dir, "checkpoints", "kd_896d_gbdt_5fold.joblib"))

    run_part_a_rf_interference(all_samples, y_all, groups_all, X_896_10s, ckpt, device)
    run_part_b_noise_t1_t5_t4(all_samples, y_all, groups_all, X_ast_10s, X_896_10s)
    print(f"\n🎉 Completed RF Interference + ESC-50 Noise (T1/T5/T4) in {time.time()-t0:.1f}s!")


if __name__ == "__main__":
    main()
