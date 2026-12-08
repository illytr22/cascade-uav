"""
3-Seed x 5-Fold Visual Off-Axis Translation Stress Test (Canonical gamma = 1.0):
  - Directly compares Legacy Replicate Padding vs Clean Image-Mean Blank Fill
    (matching mask_outer_background's per-image mean fill so shifted-out regions
    introduce ZERO edge-replication stripe artifacts inside the [0.20, 0.80] Center-ROI).
  - Evaluates Unimodal Camera, AO-Tri, T1, T5-Conflict (BG_RF<=3%), and T4 (gamma=1.0)
    using the canonical KD-896D-GBDT 5-fold gate checkpoint.
  - Saves p2_table7_visual_translation_blank_gamma1.csv and p2_visual_translation_blank_gamma1.png.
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
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

warnings.filterwarnings("ignore")

from cascade.step0_export_master_ledger import mask_outer_background, UnifiedBenchmarkModel
from cascade.p1_improve_deployable_gate import get_ordered_all_samples, extract_or_load_features
from cascade.p2_multiseed_stress_tests import SoundfileCascadeDataset

RESULTS_DIR = os.path.join(current_dir, "results")
ARTIFACTS_DIR = os.path.expanduser("~/.gemini/antigravity/brain/818b0d6c-8237-453b-acc9-0ce4a405b3e7")


def translate_replicate(c_tensor, shift_frac, direction="right"):
    """Legacy replicate padding (causes artificial edge streaks inside [0.20, 0.80] when shift > 20%)."""
    if shift_frac <= 1e-6:
        return mask_outer_background(c_tensor)
    _, _, H, W = c_tensor.shape
    dx, dy = int(round(shift_frac * W)), int(round(shift_frac * H))
    out = c_tensor.clone()
    if direction == "right" and dx > 0:
        out[:, :, :, dx:] = c_tensor[:, :, :, :-dx]
        out[:, :, :, :dx] = c_tensor[:, :, :, 0:1]
    elif direction == "left" and dx > 0:
        out[:, :, :, :-dx] = c_tensor[:, :, :, dx:]
        out[:, :, :, -dx:] = c_tensor[:, :, :, -1:]
    elif direction == "down" and dy > 0:
        out[:, :, dy:, :] = c_tensor[:, :, :-dy, :]
        out[:, :, :dy, :] = c_tensor[:, :, 0:1, :]
    elif direction == "up" and dy > 0:
        out[:, :, :-dy, :] = c_tensor[:, :, dy:, :]
        out[:, :, -dy:, :] = c_tensor[:, :, -1:, :]
    return mask_outer_background(out)


def translate_mean_blank(c_tensor, shift_frac, direction="right"):
    """Clean image-mean blank fill (identical fill value to mask_outer_background; zero edge streaks)."""
    if shift_frac <= 1e-6:
        return mask_outer_background(c_tensor)
    _, _, H, W = c_tensor.shape
    dx, dy = int(round(shift_frac * W)), int(round(shift_frac * H))
    fill = c_tensor.mean(dim=(2, 3), keepdim=True)
    out = torch.ones_like(c_tensor) * fill
    if direction == "right" and dx > 0:
        out[:, :, :, dx:] = c_tensor[:, :, :, :-dx]
    elif direction == "left" and dx > 0:
        out[:, :, :, :-dx] = c_tensor[:, :, :, dx:]
    elif direction == "down" and dy > 0:
        out[:, :, dy:, :] = c_tensor[:, :, :-dy, :]
    elif direction == "up" and dy > 0:
        out[:, :, :-dy, :] = c_tensor[:, :, dy:, :]
    return mask_outer_background(out)


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_dir = os.environ.get("TRIDENT_DATASET_DIR", os.path.join(parent_dir, "Dataset"))
    all_samples = get_ordered_all_samples(base_dir)
    y_all = np.array([int(s["label"]) for s in all_samples], dtype=int)
    groups_all = np.array([str(s["group"]) for s in all_samples])

    _, X_896_10s, _, _, _ = extract_or_load_features(all_samples, torch.device("cpu"))
    ckpt = joblib.load(os.path.join(current_dir, "checkpoints", "kd_896d_gbdt_5fold.joblib"))

    ds_all = SoundfileCascadeDataset(all_samples)
    A_list, R_list, C_list = [], [], []
    for i in range(len(ds_all)):
        a, r, c, _ = ds_all[i]
        A_list.append(a); R_list.append(r); C_list.append(c)
    A_all = torch.stack(A_list)
    R_all = torch.stack(R_list)
    C_all = torch.stack(C_list)

    sgkf = StratifiedGroupKFold(n_splits=5)
    splits = list(sgkf.split(np.arange(len(all_samples)), y_all, groups_all))

    # Precompute KD-896D-GBDT OOF scores & pass_a
    g_kd = np.zeros(len(all_samples), dtype=float)
    pass_kd = np.zeros(len(all_samples), dtype=bool)
    for f_idx, (_, va_i) in enumerate(splits):
        fk = ckpt["folds"][f"fold_{f_idx+1}"]
        sc = np.clip(fk["model"].predict(X_896_10s[va_i]), 0.0, 1.0)
        g_kd[va_i] = sc
        pass_kd[va_i] = (sc >= float(fk["thresholds"]["budget_35"]))

    shifts = [0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40]
    directions = ["right", "left", "down", "up"]
    seeds = [42, 1024, 2026]
    pad_modes = [("blank_fill", translate_mean_blank), ("replicate_legacy", translate_replicate)]

    rows = []
    for sd in seeds:
        print(f"Running seed {sd}...", flush=True)
        buf = {(pm, sh): {k: [] for k in ["cam", "ao", "t1", "t4n", "t4s", "t4e", "t5e"]}
               for pm, _ in pad_modes for sh in shifts}

        for f_idx, (tr_i, va_i) in enumerate(splits):
            torch.manual_seed(sd + f_idx)
            np.random.seed(sd + f_idx)
            model = UnifiedBenchmarkModel(64).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
            loss_fn = nn.BCEWithLogitsLoss()

            A_tr, R_tr = A_all[tr_i].to(device), R_all[tr_i].to(device)
            C_tr = mask_outer_background(C_all[tr_i].to(device))
            y_tr = torch.tensor(y_all[tr_i], dtype=torch.float32, device=device)

            n_tr = len(tr_i)
            for _ in range(20):
                model.train()
                perm = torch.randperm(n_tr, device=device)
                for bi_s in range(0, n_tr, 16):
                    bi = perm[bi_s:bi_s + 16]
                    a, r, c, lbl = A_tr[bi], R_tr[bi], C_tr[bi], y_tr[bi]
                    rf_f = r.clone()
                    rep_m = torch.zeros(len(lbl), dtype=torch.bool, device=device)
                    dr, bg = (lbl == 1).nonzero(as_tuple=True)[0], (lbl == 0).nonzero(as_tuple=True)[0]
                    if len(dr) > 0 and len(bg) > 0:
                        sel = dr[torch.rand(len(dr), device=device) < 0.35]
                        if len(sel) > 0:
                            rf_f[sel] = r[bg[torch.randint(len(bg), (len(sel),), device=device)]]
                            rep_m[sel] = True
                    o = model(a, r, c, rf_fusion=rf_f, replaced_mask=rep_m)
                    loss = (loss_fn(o["lr"], lbl) + loss_fn(o["lc"], lbl) + loss_fn(o["lac"], lbl)
                            + loss_fn(o["lar"], lbl) + loss_fn(o["l_full"], lbl))
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
            model.eval()

            A_va, R_va, C_va = A_all[va_i].to(device), R_all[va_i].to(device), C_all[va_i].to(device)
            # Real background RF pool for silent drone (exact Step 4 protocol)
            bg_rf_pool = R_tr[y_all[tr_i] == 0]
            rng = np.random.default_rng(sd * 100 + f_idx)
            sil_idx = rng.integers(0, len(bg_rf_pool), size=len(va_i))
            R_sil = bg_rf_pool[sil_idx]

            pos_m = (y_all[va_i] == 1)
            neg_m = (y_all[va_i] == 0)
            pass_a = pass_kd[va_i]
            g_va = g_kd[va_i]
            # OOF tau_conflict (BG_RF <= 3%) calibrated on training BG
            bg_tr_mask = (y_all[tr_i] == 0)
            eff_g_bg_tr = np.where(pass_kd[tr_i][bg_tr_mask], g_kd[tr_i][bg_tr_mask], -1.0)
            tau_conf = float(np.quantile(eff_g_bg_tr, 0.97))

            with torch.no_grad():
                o0 = model(A_va, R_va, mask_outer_background(C_va))
            pc0 = o0["pc"].cpu().numpy()
            pr0 = o0["pr"].cpu().numpy()
            pac0 = torch.sigmoid(o0["lac"]).cpu().numpy()
            pf0 = torch.sigmoid(o0["l_full"]).cpu().numpy()

            tau_cam = max(float(np.quantile(pc0[neg_m], 0.95)), 1e-5)
            tau_ao = max(float(np.quantile(pf0[neg_m], 0.99)), 1e-5)
            tau_t1 = max(float(np.quantile(np.where(pass_a, pac0, 0.0)[neg_m], 0.99)), 1e-5)
            tau_t4 = max(float(np.quantile(np.where(~pass_a, 0.0, np.where(pr0 >= 0.85, pr0, pf0))[neg_m], 0.99)), 1e-5)
            rf_c0 = pass_a & (pc0 < 0.50) & (g_va >= tau_conf)
            t5_0 = np.where(~pass_a, 0.0, np.where(rf_c0, np.maximum(pac0, pf0), pac0))
            tau_t5 = max(float(np.quantile(t5_0[neg_m], 0.99)), 1e-5)

            for pm, fn in pad_modes:
                for sh in shifts:
                    dirs = ["right"] if sh == 0.0 else directions
                    d_acc = {k: [] for k in ["cam", "ao", "t1", "t4n", "t4s", "t4e", "t5e"]}
                    for d in dirs:
                        C_sh = fn(C_va, sh, d)
                        with torch.no_grad():
                            on = model(A_va, R_va, C_sh)
                            os_ = model(A_va, R_sil, C_sh, rf_fusion=R_sil)
                        pc = on["pc"].cpu().numpy()
                        pr = on["pr"].cpu().numpy()
                        pac_n = torch.sigmoid(on["lac"]).cpu().numpy()
                        pac_s = torch.sigmoid(os_["lac"]).cpu().numpy()
                        pfn = torch.sigmoid(on["l_full"]).cpu().numpy()
                        pfs = torch.sigmoid(os_["l_full"]).cpu().numpy()

                        d_acc["cam"].append((pc[pos_m] >= tau_cam).mean() * 100.0)
                        d_acc["ao"].append((0.8 * (pfn[pos_m] >= tau_ao).mean() + 0.2 * (pfs[pos_m] >= tau_ao).mean()) * 100.0)
                        d_acc["t1"].append((0.8 * (np.where(pass_a, pac_n, 0.0)[pos_m] >= tau_t1).mean()
                                            + 0.2 * (np.where(pass_a, pac_s, 0.0)[pos_m] >= tau_t1).mean()) * 100.0)

                        rn4 = (np.where(~pass_a, 0.0, np.where(pr >= 0.85, pr, pfn))[pos_m] >= tau_t4).mean() * 100.0
                        rs4 = (np.where(~pass_a, 0.0, pfs)[pos_m] >= tau_t4).mean() * 100.0
                        d_acc["t4n"].append(rn4)
                        d_acc["t4s"].append(rs4)
                        d_acc["t4e"].append(0.8 * rn4 + 0.2 * rs4)

                        rf_c = pass_a & (pc < 0.50) & (g_va >= tau_conf)
                        rn5 = (np.where(~pass_a, 0.0, np.where(rf_c, np.maximum(pac_n, pfn), pac_n))[pos_m] >= tau_t5).mean() * 100.0
                        rs5 = (np.where(~pass_a, 0.0, np.where(rf_c, np.maximum(pac_s, pfs), pac_s))[pos_m] >= tau_t5).mean() * 100.0
                        d_acc["t5e"].append(0.8 * rn5 + 0.2 * rs5)

                    for k in d_acc:
                        buf[(pm, sh)][k].append(np.mean(d_acc[k]))

        for pm, _ in pad_modes:
            for sh in shifts:
                row = {"seed": sd, "pad_mode": pm, "shift_pct": int(round(sh * 100))}
                for k in ["cam", "ao", "t1", "t4n", "t4s", "t4e", "t5e"]:
                    row[k] = np.mean(buf[(pm, sh)][k])
                rows.append(row)

    df_raw = pd.DataFrame(rows)
    agg = df_raw.groupby(["pad_mode", "shift_pct"], sort=False).agg(
        {k: ["mean", "std"] for k in ["cam", "ao", "t1", "t4n", "t4s", "t4e", "t5e"]}
    )
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg = agg.reset_index()

    out_csv = os.path.join(RESULTS_DIR, "p2_table7_visual_translation_blank_gamma1.csv")
    agg.to_csv(out_csv, index=False)

    print("\n" + "=" * 115)
    print("📊 VISUAL OFF-AXIS TRANSLATION: CLEAN MEAN-BLANK FILL vs LEGACY REPLICATE PADDING (3 Seeds, gamma=1.0)")
    print("=" * 115)
    for pm in ["blank_fill", "replicate_legacy"]:
        print(f"\n--- Mode: {pm} ---")
        sub = agg[agg["pad_mode"] == pm]
        for _, r in sub.iterrows():
            print(f"  Shift {int(r['shift_pct']):2d}% | Cam={r['cam_mean']:5.1f}±{r['cam_std']:3.1f}% | "
                  f"T1={r['t1_mean']:5.1f}% | T5={r['t5e_mean']:5.1f}% | "
                  f"T4_Eff={r['t4e_mean']:5.1f}% (N={r['t4n_mean']:5.1f} / S={r['t4s_mean']:5.1f}) | AO={r['ao_mean']:5.1f}%")

    # Plot 2-panel comparison: (a) Clean Mean-Blank Fill (0-30% shaded as valid Center-ROI shift), (b) Diagnostic vs Replicate Padding
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.9), dpi=300)
    bsub = agg[agg["pad_mode"] == "blank_fill"]
    rsub = agg[agg["pad_mode"] == "replicate_legacy"]
    x = bsub["shift_pct"].values

    ax = axes[0]
    ax.plot(x, bsub["cam_mean"], "-o", color="#7f7f7f", lw=1.8, label="Unimodal Camera (@5% FPR)")
    ax.plot(x, bsub["t1_mean"], "-s", color="#1f77b4", lw=2.0, label="T1 (Audio→Cam)")
    ax.plot(x, bsub["t5e_mean"], "-D", color="#2ca02c", lw=2.0, label="T5-Conflict (Audio→Cam→RF, γ=1)")
    ax.plot(x, bsub["t4e_mean"], "-^", color="#ff7f0e", lw=2.0, label="T4 (Audio→RF→Cam, γ=1)")
    ax.axvline(30, color="#666666", linestyle="--", lw=1.1, label="Center-ROI half-width (30%)")
    ax.set_title("(a) Off-Axis Translation (Clean Mean-Blank Fill, γ=1.0)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Image Translation Shift (% of Width/Height, 4-Dir Avg)", fontsize=9.5)
    ax.set_ylabel("Recall (%)", fontsize=9.5)
    ax.set_ylim(30, 100)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(fontsize=8.2, loc="lower left")

    ax2 = axes[1]
    ax2.plot(x, rsub["cam_mean"], "--o", color="#d62728", lw=1.8, label="Unimodal Cam (Legacy Replicate Pad)")
    ax2.plot(x, bsub["cam_mean"], "-o", color="#1f77b4", lw=2.0, label="Unimodal Cam (Clean Mean-Blank Fill)")
    ax2.axvline(20, color="#d62728", linestyle=":", lw=1.2, label="Shift=20%: Replicate streaks enter [0.2, 0.8] ROI")
    ax2.set_title("(b) Padding Artifact Diagnostic: Replicate vs. Blank Fill", fontsize=10.5, fontweight="bold")
    ax2.set_xlabel("Image Translation Shift (% of Width/Height)", fontsize=9.5)
    ax2.set_ylabel("Unimodal Camera Recall @ 5% FPR (%)", fontsize=9.5)
    ax2.set_ylim(30, 100)
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.legend(fontsize=8.2, loc="lower left")

    plt.tight_layout()
    fig_path = os.path.join(RESULTS_DIR, "p2_visual_translation_blank_gamma1.png")
    plt.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    if os.path.isdir(ARTIFACTS_DIR):
        import shutil
        shutil.copy2(fig_path, os.path.join(ARTIFACTS_DIR, "p2_visual_translation_blank_gamma1.png"))
    print(f"\n✅ Saved {out_csv} and {fig_path} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
