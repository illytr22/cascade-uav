"""
Q1 Revision Experimental Suite — Part 3 (Exp 7: Combined Environmental Interference):
  Full 4 x 4 Stress Matrix:
    Acoustic Noise SNR in {Clean, 20 dB, 10 dB, 0 dB} (macro-avg of 4 unseen ESC-50 noise types)
    x RF Interference in {Clean_RF, Wideband_WiFi, 24GHz_Burst, InBand_FHSS}
  Evaluates T1, T5-Conflict (RF<=3%), T4-Fixed (gamma=1.0), and T4-Adaptive (gamma=1.0)
  using Clean KD-896D-GBDT gate (Bud<=35%) on 3 seeds x 5 folds, reporting:
    - Normal Recall, Actual FPR, BG RF Wake Rate, and Profile B Pluto + 50 mW MCU Power.
  Generates q1_exp7_combined_noise_rf_matrix.csv & q1_exp7_combined_noise_rf_heatmap.png.
"""

import os
import sys
import time
import shutil
import warnings
import numpy as np
import pandas as pd
import joblib
import soundfile as sf
import librosa
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedGroupKFold
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

warnings.filterwarnings("ignore")

from cascade.step0_export_master_ledger import mask_outer_background, UnifiedBenchmarkModel
from cascade.step5_rf_interference_adaptive_fastpath import compute_rf_ambient_stats, adaptive_fast_path_threshold
from cascade.p1_improve_deployable_gate import get_ordered_all_samples, extract_or_load_features, extract_896d_from_wave
from cascade.p2_multiseed_stress_tests import SoundfileCascadeDataset
from cascade.p1_noise_aware_kd_gbdt import load_disjoint_esc50_banks
from cascade.p1_acoustic_noise_stress_test import mix_at_snr

RESULTS_DIR = os.path.join(current_dir, "results")
ARTIFACTS_DIR = os.path.expanduser("~/.gemini/antigravity/brain/818b0d6c-8237-453b-acc9-0ce4a405b3e7")
MCU_MW = 50.0


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_dir = os.environ.get("TRIDENT_DATASET_DIR", os.path.join(parent_dir, "Dataset"))
    all_samples = get_ordered_all_samples(base_dir)
    y_all = np.array([int(s["label"]) for s in all_samples], dtype=int)
    groups_all = np.array([str(s["group"]) for s in all_samples])

    _, X_896_10s, _, _, _ = extract_or_load_features(all_samples, torch.device("cpu"))
    ckpt = joblib.load(os.path.join(current_dir, "checkpoints", "kd_896d_gbdt_5fold.joblib"))

    # Precompute noisy 896-D gate scores for Clean, 20 dB, 10 dB, 0 dB (test ESC-50 folds 4-5)
    _, test_banks = load_disjoint_esc50_banks()
    waves = []
    for s in all_samples:
        w, sr = sf.read(s["audio_path"], dtype="float32")
        if w.ndim > 1: w = w.mean(axis=1)
        if sr != 16000: w = librosa.resample(w, orig_sr=sr, target_sr=16000)
        w = np.pad(w, (0, max(0, 160000 - len(w))))[:160000]
        waves.append(w)

    sgkf = StratifiedGroupKFold(n_splits=5)
    splits = list(sgkf.split(np.arange(len(all_samples)), y_all, groups_all))

    def score_gate_X(X_mat):
        g = np.zeros(len(all_samples)); pa = np.zeros(len(all_samples), bool)
        for fi, (_, vai) in enumerate(splits):
            fk = ckpt["folds"][f"fold_{fi+1}"]
            sc = np.clip(fk["model"].predict(X_mat[vai]), 0.0, 1.0)
            g[vai] = sc; pa[vai] = (sc >= float(fk["thresholds"]["budget_35"]))
        return g, pa

    noise_types = ["Wind", "Rain", "Traffic_Vehicle", "Human_Voice"]
    snr_labels = ["Clean", "20dB", "10dB", "0dB"]
    gate_by_snr = {"Clean": [score_gate_X(X_896_10s)]}
    for snr_v, snr_l in [(20.0, "20dB"), (10.0, "10dB"), (0.0, "0dB")]:
        lst = []
        for nt in noise_types:
            rng_t = np.random.RandomState(2000 + int(snr_v))
            feats = []
            for w in waves:
                nw = test_banks[nt][rng_t.randint(len(test_banks[nt]))]
                nw = np.roll(nw, rng_t.randint(0, len(nw)))
                feats.append(extract_896d_from_wave(mix_at_snr(w, nw, snr_v)))
            lst.append(score_gate_X(np.array(feats, dtype=np.float32)))
        gate_by_snr[snr_l] = lst

    ds_all = SoundfileCascadeDataset(all_samples)
    A_all = torch.stack([ds_all[i][0] for i in range(len(ds_all))])
    R_all = torch.stack([ds_all[i][1] for i in range(len(ds_all))])
    C_all = torch.stack([ds_all[i][2] for i in range(len(ds_all))])
    Y_all = torch.tensor(y_all, dtype=torch.float32)

    rf_names = ["Clean_RF", "Wideband_WiFi", "24GHz_Burst", "InBand_FHSS"]
    methods = ["T1", "T5-Conflict", "T5-AdaptiveRF", "T5-SelfMonitor", "T4-Fixed", "T4-Adaptive"]
    acc = {(sl, rn, m): {"rec": [], "fpr": [], "pwB": []} for sl in snr_labels for rn in rf_names for m in methods}

    g_clean, pa_clean = gate_by_snr["Clean"][0]

    for sd in [42, 1024, 2026]:
        print(f"Running Exp 7 Combined Interference Seed {sd}...", flush=True)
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
                    loss = (crit(out["lr"], lbl) + crit(out["lc"], lbl) + crit(out["lac"], lbl)
                            + crit(out["lar"], lbl) + crit(out["l_full"], lbl) + crit(out["l_gmu"], lbl))
                    opt.zero_grad(set_to_none=True); loss.backward(); opt.step()

            model.eval()
            tr_q50, _, tr_pfr = compute_rf_ambient_stats(R_tr[y_all[tr_i] == 0])
            tr_fm, tr_fs = float(np.mean(tr_q50)), float(np.std(tr_q50) + 1e-4)
            tr_pm, tr_ps = float(np.mean(tr_pfr)), float(np.std(tr_pfr) + 1e-4)

            with torch.no_grad():
                o_tr = model(A_tr, R_tr, C_tr)
            pc_tr = o_tr["pc"].cpu().numpy()
            bg_tr = (y_all[tr_i] == 0)
            tau_conf = float(np.quantile(np.where(pa_clean[tr_i][bg_tr] & (pc_tr[bg_tr] < 0.50), g_clean[tr_i][bg_tr], -1.0), 0.97))

            A_va, R_va = A_all[va_i].to(device), R_all[va_i].to(device)
            C_va = mask_outer_background(C_all[va_i].to(device))
            Y_va = y_all[va_i]; pos_m = (Y_va == 1); neg_m = (Y_va == 0)

            # Clean-domain thresholds @ 1% FPR
            with torch.no_grad():
                o0 = model(A_va, R_va, C_va)
            pc0 = o0["pc"].cpu().numpy(); pr0 = o0["pr"].cpu().numpy()
            pac0 = torch.sigmoid(o0["lac"]).cpu().numpy(); pf0 = torch.sigmoid(o0["l_full"]).cpu().numpy()
            pa0 = pa_clean[va_i]; g0 = g_clean[va_i]
            tau_t1 = max(float(np.quantile(np.where(pa0, pac0, 0.0)[neg_m], 0.99)), 1e-5)
            rf0 = pa0 & (pc0 < 0.50) & (g0 >= tau_conf)
            tau_t5 = max(float(np.quantile(np.where(~pa0, 0.0, np.where(rf0, np.maximum(pac0, pf0), pac0))[neg_m], 0.99)), 1e-5)
            tau_t4 = max(float(np.quantile(np.where(~pa0, 0.0, np.where(pr0 >= 0.85, pr0, pf0))[neg_m], 0.99)), 1e-5)

            rng_t = torch.Generator(device=device).manual_seed(sd * 10 + fi)
            noise_b = torch.rand(R_va.shape, generator=rng_t, device=device)
            R_wifi = torch.clamp(R_va + 0.65 * noise_b, 0.0, 1.0)
            R_burst = R_va.clone()
            H_rf = R_va.shape[2]; bs, be = int(H_rf * 0.3), int(H_rf * 0.7)
            R_burst[:, :, bs:be, :] = torch.clamp(R_burst[:, :, bs:be, :] + 0.60 * noise_b[:, :, bs:be, :], 0.0, 1.0)
            pos_pool = R_tr[y_all[tr_i] == 1]
            R_fhss = pos_pool[torch.randint(0, len(pos_pool), (len(va_i),), generator=rng_t, device=device)]
            rf_map = {"Clean_RF": R_va, "Wideband_WiFi": R_wifi, "24GHz_Burst": R_burst, "InBand_FHSS": R_fhss}

            # Pre-run model on the 4 RF scenarios
            rf_outs = {}
            for rn, R_cur in rf_map.items():
                with torch.no_grad():
                    oc = model(A_va, R_cur, C_va)
                ef, _, pfr = compute_rf_ambient_stats(R_cur)
                tau_ad = adaptive_fast_path_threshold(ef, pfr, tr_fm, tr_fs, tr_pm, tr_ps)
                rf_outs[rn] = (oc["pc"].cpu().numpy(), oc["pr"].cpu().numpy(),
                               torch.sigmoid(oc["lac"]).cpu().numpy(), torch.sigmoid(oc["l_full"]).cpu().numpy(), tau_ad)

            for sl in snr_labels:
                for g_all_n, pa_all_n in gate_by_snr[sl]:
                    pa = pa_all_n[va_i]; ga = g_all_n[va_i]
                    for rn in rf_names:
                        pc, pr, pac, pf, tau_ad = rf_outs[rn]
                        rf_c = pa & (pc < 0.50) & (ga >= tau_conf)
                        rf_pol = (tau_ad > 1.0)

                        # Predictions
                        p_t1 = (np.where(pa, pac, 0.0) >= tau_t1).astype(int)
                        p_t5 = (np.where(~pa, 0.0, np.where(rf_c, np.maximum(pac, pf), pac)) >= tau_t5).astype(int)
                        # T5-AdaptiveRF: ignore RF rescue when RF ambient-floor detector flags pollution (rf_pol)
                        sc_t5_arf = np.where(~pa, 0.0, np.where(rf_c & (~rf_pol), np.maximum(pac, pf), pac))
                        p_t5_arf = (sc_t5_arf >= tau_t5).astype(int)
                        # T5-SelfMonitor: if rolling ambient/BG gate pass rate > 50% (noisy ambient, pi<<1), suspend RF rescue -> T1
                        noisy_env = (pa[neg_m].mean() > 0.50)
                        rf_c_sm = np.zeros_like(rf_c) if noisy_env else (rf_c & (~rf_pol))
                        sc_t5_sm = np.where(~pa, 0.0, np.where(rf_c_sm, np.maximum(pac, pf), pac))
                        p_t5_sm = (sc_t5_sm >= tau_t5).astype(int)

                        p_t4f = (np.where(~pa, 0.0, np.where(pr >= 0.85, pr, pf)) >= tau_t4).astype(int)
                        sc_ad = np.where(~pa, 0.0, np.where(rf_pol, pac, np.where(pr >= tau_ad, pr, pf)))
                        p_t4a = (sc_ad >= tau_t4).astype(int)

                        # Profile B Pluto + 50 mW MCU power
                        r_cam_t1 = 0.95 * pa[neg_m].mean() + 0.05 * pa[pos_m].mean()
                        pw_t1 = 0.9 + r_cam_t1 * 125.0 + MCU_MW

                        r_rf_t5 = 0.95 * rf_c[neg_m].mean() + 0.05 * rf_c[pos_m].mean()
                        pw_t5 = 0.9 + r_rf_t5 * 1500.0 + r_cam_t1 * 125.0 + MCU_MW
                        pw_t5_arf = pw_t5  # RF still woke to sense ambient floor
                        r_rf_sm = 0.0 if noisy_env else r_rf_t5
                        pw_t5_sm = 0.9 + r_rf_sm * 1500.0 + r_cam_t1 * 125.0 + MCU_MW

                        fast_f = pa & (pr >= 0.85)
                        r_rf_t4 = r_cam_t1
                        r_cam_t4 = 0.95 * (pa & ~fast_f)[neg_m].mean() + 0.05 * (pa & ~fast_f)[pos_m].mean()
                        pw_t4f = 0.9 + r_rf_t4 * 1500.0 + r_cam_t4 * 125.0 + MCU_MW

                        fast_a = pa & (~rf_pol) & (pr >= tau_ad)
                        r_cam_t4a = 0.95 * (pa & ~fast_a)[neg_m].mean() + 0.05 * (pa & ~fast_a)[pos_m].mean()
                        pw_t4a = 0.9 + r_rf_t4 * 1500.0 + r_cam_t4a * 125.0 + MCU_MW

                        for m, prd, pw in [("T1", p_t1, pw_t1), ("T5-Conflict", p_t5, pw_t5),
                                           ("T5-AdaptiveRF", p_t5_arf, pw_t5_arf), ("T5-SelfMonitor", p_t5_sm, pw_t5_sm),
                                           ("T4-Fixed", p_t4f, pw_t4f), ("T4-Adaptive", p_t4a, pw_t4a)]:
                            acc[(sl, rn, m)]["rec"].append(prd[pos_m].mean() * 100.0)
                            acc[(sl, rn, m)]["fpr"].append(prd[neg_m].mean() * 100.0)
                            acc[(sl, rn, m)]["pwB"].append(pw)

    rows = []
    for sl in snr_labels:
        for rn in rf_names:
            for m in methods:
                d = acc[(sl, rn, m)]
                rows.append({
                    "acoustic_snr": sl, "rf_interference": rn, "method": m,
                    "rec_pct": round(float(np.mean(d["rec"])), 1),
                    "fpr_pct": round(float(np.mean(d["fpr"])), 1),
                    "profB_pluto_mw": round(float(np.mean(d["pwB"])), 1),
                })
    df_out = pd.DataFrame(rows)
    out_csv = os.path.join(RESULTS_DIR, "q1_exp7_combined_noise_rf_matrix.csv")
    df_out.to_csv(out_csv, index=False)

    print("\n" + "=" * 115)
    print("🌪️  EXP 7: COMBINED ENVIRONMENTAL INTERFERENCE (Acoustic SNR x RF Interference, 3 Seeds)")
    print("=" * 115)
    for m in methods:
        print(f"\n--- {m} (FPR% / Power mW) ---")
        sub = df_out[df_out["method"] == m]
        piv_f = sub.pivot(index="acoustic_snr", columns="rf_interference", values="fpr_pct").loc[snr_labels, rf_names]
        piv_p = sub.pivot(index="acoustic_snr", columns="rf_interference", values="profB_pluto_mw").loc[snr_labels, rf_names]
        for sl in snr_labels:
            vals = " | ".join([f"{rn}: FPR={piv_f.loc[sl, rn]:4.1f}% ({piv_p.loc[sl, rn]:6.1f}mW)" for rn in rf_names])
            print(f"  {sl:6s} -> {vals}")

    # Plot 4-panel Heatmap: T1, T5-Conflict (Raw), T5-SelfMonitor (+AdaptiveRF), T4-Adaptive
    fig, axes = plt.subplots(1, 4, figsize=(16.8, 4.2), dpi=300)
    for ax, m, title in [
        (axes[0], "T1", "(a) T1 (Audio→Cam)"),
        (axes[1], "T5-Conflict", "(b) T5-Conflict (Raw)"),
        (axes[2], "T5-SelfMonitor", "(c) T5 + SelfMonitor & AdaptRF"),
        (axes[3], "T4-Adaptive", "(d) T4-Adaptive (γ=1)"),
    ]:
        sub = df_out[df_out["method"] == m]
        mat_f = sub.pivot(index="acoustic_snr", columns="rf_interference", values="fpr_pct").loc[snr_labels, rf_names].values
        mat_p = sub.pivot(index="acoustic_snr", columns="rf_interference", values="profB_pluto_mw").loc[snr_labels, rf_names].values
        im = ax.imshow(mat_f, cmap="YlOrRd", vmin=0, vmax=55, aspect="auto")
        ax.set_xticks(range(4)); ax.set_xticklabels(["Clean", "Wi-Fi", "Burst", "FHSS"], fontsize=8.8)
        ax.set_yticks(range(4)); ax.set_yticklabels(snr_labels, fontsize=8.8)
        ax.set_title(title, fontsize=10.0, fontweight="bold")
        ax.set_xlabel("2.4 GHz RF Interference", fontsize=9.0)
        if ax == axes[0]: ax.set_ylabel("Unseen ESC-50 Acoustic SNR", fontsize=9.0)
        for i in range(4):
            for j in range(4):
                txt_col = "white" if mat_f[i, j] > 30 else "black"
                ax.text(j, i, f"{mat_f[i, j]:.1f}%\n({mat_p[i, j]:.0f}mW)", ha="center", va="center", fontsize=7.6, color=txt_col, fontweight="bold")
    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.88, pad=0.02)
    cbar.set_label("Actual System FPR (%)", fontsize=9.0)
    fig_path = os.path.join(RESULTS_DIR, "q1_exp7_combined_noise_rf_heatmap.png")
    plt.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    if os.path.isdir(ARTIFACTS_DIR):
        shutil.copy2(fig_path, os.path.join(ARTIFACTS_DIR, "q1_exp7_combined_noise_rf_heatmap.png"))
    print(f"\n✅ Saved {out_csv} & {fig_path} in {time.time()-t0:.1f}s!")


if __name__ == "__main__":
    main()
