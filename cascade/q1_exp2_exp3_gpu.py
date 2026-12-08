"""
Q1 Revision Experimental Suite — Part 2 (GPU Experiments):
  - Exp 2: T5-Conflict Threshold Sensitivity & Stability across RF wake-up targets
           {1%, 3%, 5%, 7%, 10%, 15%} evaluated on ALL 4 session partitions
           (Default canonical ledger + Shuffled A/B/C, 3 seeds x 5 folds),
           generating 2-panel stability plots (BG RF wake vs Recall & Power).
  - Exp 3: Visual Detection Spatial Offset & ROI Ablation (4 input strategies):
           1. Full Frame (no masking — also audits background shortcut!)
           2. Centre Crop ([0.20, 0.80] — current anti-shortcut baseline)
           3. Multi-Region Crop (5 overlapping 0.6x0.6 crops covering center + 4 quadrants,
              evaluated with the centre-trained visual CNN + max-pool score)
           4. Centre + Saliency/High-Gradient ROI (combines [0.20, 0.80] center crop with
              highest spatial-gradient/contrast 0.6x0.6 sub-window to recover edge/off-center UAVs)
           Evaluates overall recall, off-axis translation (0%, 10%, 20% clean blank fill),
           and camera-weak/edge stratum (p_vis_center < 0.50), plus downstream T1/T5/T4 impact.
"""

import os
import sys
import time
import shutil
import warnings
import numpy as np
import pandas as pd
import joblib
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.ensemble import HistGradientBoostingRegressor
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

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
ARTIFACTS_DIR = os.path.expanduser("~/.gemini/antigravity/brain/818b0d6c-8237-453b-acc9-0ce4a405b3e7")
MCU_MW = 50.0
AO_A, AO_Bp = 8858.0, 1625.9


def save_fig(fig, name):
    p = os.path.join(RESULTS_DIR, name)
    fig.savefig(p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    if os.path.isdir(ARTIFACTS_DIR):
        shutil.copy2(p, os.path.join(ARTIFACTS_DIR, name))
    return p


def translate_mean_blank(c_tensor, shift_frac, direction="right"):
    if shift_frac <= 1e-6:
        return c_tensor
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
    return out


def crop_region_to_center_canvas(c_tensor, y1_f, y2_f, x1_f, x2_f):
    """Place a 0.6x0.6 sub-region onto the [0.2, 0.8] center canvas with image-mean background fill."""
    B, C, H, W = c_tensor.shape
    ch1, ch2 = int(H * 0.2), int(H * 0.8)
    cw1, cw2 = int(W * 0.2), int(W * 0.8)
    th, tw = ch2 - ch1, cw2 - cw1
    y1, x1 = int(round(H * y1_f)), int(round(W * x1_f))
    y2, x2 = min(H, y1 + th), min(W, x1 + tw)
    patch = c_tensor[:, :, y1:y2, x1:x2]
    if patch.shape[2] != th or patch.shape[3] != tw:
        patch = F.interpolate(patch, size=(th, tw), mode="bilinear", align_corners=False)
    out = torch.ones_like(c_tensor) * c_tensor.mean(dim=(2, 3), keepdim=True)
    out[:, :, ch1:ch2, cw1:cw2] = patch
    return out


def extract_saliency_roi_canvas(c_tensor):
    """
    Find the highest local spatial-gradient/contrast 0.6x0.6 sub-window (proxy for
    motion/small-target visual saliency in single-frame tensors) and place onto [0.2, 0.8].
    """
    B, C, H, W = c_tensor.shape
    ch1, ch2 = int(H * 0.2), int(H * 0.8)
    cw1, cw2 = int(W * 0.2), int(W * 0.8)
    th, tw = ch2 - ch1, cw2 - cw1
    gray = c_tensor.mean(dim=1, keepdim=True)  # (B,1,H,W)
    # High-pass local contrast energy (suppresses uniform sky & broad horizon gradients)
    blur = F.avg_pool2d(gray, kernel_size=5, stride=1, padding=2)
    hp = (gray - blur).abs()
    # Candidate 0.6x0.6 windows (center + 4 corners shifted by 0.15)
    cand_boxes = [(0.20, 0.80, 0.20, 0.80), (0.05, 0.65, 0.05, 0.65),
                  (0.05, 0.65, 0.35, 0.95), (0.35, 0.95, 0.05, 0.65), (0.35, 0.95, 0.35, 0.95)]
    out = torch.ones_like(c_tensor) * c_tensor.mean(dim=(2, 3), keepdim=True)
    for b in range(B):
        best_e, best_box = -1.0, cand_boxes[0]
        for box in cand_boxes[1:]:  # search peripheral boxes to complement center
            y1, y2, x1, x2 = int(H * box[0]), int(H * box[1]), int(W * box[2]), int(W * box[3])
            e = float(hp[b, 0, y1:y2, x1:x2].mean().item())
            if e > best_e:
                best_e, best_box = e, box
        y1, x1 = int(H * best_box[0]), int(W * best_box[2])
        patch = c_tensor[b:b+1, :, y1:y1+th, x1:x1+tw]
        if patch.shape[2] != th or patch.shape[3] != tw:
            patch = F.interpolate(patch, size=(th, tw), mode="bilinear", align_corners=False)
        out[b:b+1, :, ch1:ch2, cw1:cw2] = patch
    return out


def run_exp2_4partition_sweep(all_samples, y_all, groups_all, X_ast_10s, X_896_10s, A_all, R_all, C_all, Y_all, device):
    print("\n" + "=" * 120)
    print("📈 EXP 2: T5-CONFLICT THRESHOLD SENSITIVITY & STABILITY ({1%, 3%, 5%, 7%, 10%, 15%} x 4 Partitions)")
    print("=" * 120, flush=True)
    targets = [0.01, 0.03, 0.05, 0.07, 0.10, 0.15]

    # 1. Default from locked spark_master_ledger.csv
    df_led = pd.read_csv(os.path.join(RESULTS_DIR, "spark_master_ledger.csv"))
    def_df = df_led[df_led["method"] == "T4"].sort_values(["seed", "fold", "sample_idx"]).reset_index(drop=True)
    ckpt = joblib.load(os.path.join(current_dir, "checkpoints", "kd_896d_gbdt_5fold.joblib"))
    sgkf_def = StratifiedGroupKFold(n_splits=5)
    g_map, pa_map = {}, {}
    for fi, (_, vai) in enumerate(sgkf_def.split(np.arange(len(all_samples)), y_all, groups_all)):
        fk = ckpt["folds"][f"fold_{fi+1}"]
        sc = np.clip(fk["model"].predict(X_896_10s[vai]), 0.0, 1.0)
        th = float(fk["thresholds"]["budget_35"])
        for i_s, sv in zip(vai, sc):
            g_map[int(i_s)] = float(sv); pa_map[int(i_s)] = bool(sv >= th)
    def_df["g_kd"] = [g_map[int(i)] for i in def_df["sample_idx"].values]
    def_df["pass_a"] = [pa_map[int(i)] for i in def_df["sample_idx"].values]

    part_dfs = [("Default (Canonical)", def_df)]

    # 2. Shuffled A/B/C (1 seed=42 x 5 folds each for fast sweep, or 3 seeds x 5 folds for full stability -> 3 seeds!)
    for sp_name, sp_seed in [("Shuffled A (101)", 101), ("Shuffled B (202)", 202), ("Shuffled C (303)", 303)]:
        print(f"  Training {sp_name} (3 seeds x 5 folds)...", flush=True)
        sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=sp_seed)
        splits = list(sgkf.split(np.arange(len(all_samples)), y_all, groups_all))
        rec_list = []
        for sd in [42, 1024, 2026]:
            for f_idx, (tr_i, va_i) in enumerate(splits, start=1):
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
                A_va, R_va = A_all[va_i].to(device), R_all[va_i].to(device)
                C_va = mask_outer_background(C_all[va_i].to(device))
                bg_pool = R_va[y_all[va_i] == 0]
                R_sil = bg_pool[torch.tensor(np.random.RandomState(sd * 10 + (f_idx - 1)).choice(len(bg_pool), len(va_i), True), device=device)]
                with torch.no_grad():
                    on = model(A_va, R_va, C_va)
                    os_ = model(A_va, R_sil, C_va, rf_fusion=R_sil)
                pvis = on["pc"].cpu().numpy(); pac = torch.sigmoid(on["lac"]).cpu().numpy()
                pfn = torch.sigmoid(on["l_full"]).cpu().numpy(); pfs = torch.sigmoid(os_["l_full"]).cpu().numpy()
                for k_i, idx_s in enumerate(va_i):
                    rec_list.append({
                        "seed": sd, "fold": f_idx, "sample_idx": int(idx_s),
                        "label": int(y_all[idx_s]), "p_vis_roi": float(pvis[k_i]),
                        "p_ac": float(pac[k_i]), "p_full_norm": float(pfn[k_i]),
                        "p_full_silent": float(pfs[k_i]), "g_kd": float(g_va[k_i]), "pass_a": bool(pa_va[k_i]),
                    })
        part_dfs.append((sp_name, pd.DataFrame(rec_list)))

    rows = []
    for sp_name, dfp in part_dfs:
        y = dfp["label"].values.astype(int); pos = (y == 1); neg = (y == 0)
        pvis = dfp["p_vis_roi"].values; pac = dfp["p_ac"].values
        pfn = dfp["p_full_norm"].values; pfs = dfp["p_full_silent"].values
        pa = dfp["pass_a"].values.astype(bool); gk = dfp["g_kd"].values

        for tgt in targets:
            rf_c = np.zeros(len(dfp), bool)
            for sd in [42, 1024, 2026]:
                ms = dfp["seed"].values == sd
                for f in [1, 2, 3, 4, 5]:
                    mv = ms & (dfp["fold"].values == f); mt = ms & (dfp["fold"].values != f)
                    bg_tr = mt & neg
                    tau_c = float(np.quantile(np.where(pa[bg_tr] & (pvis[bg_tr] < 0.50), gk[bg_tr], -1.0), 1.0 - tgt))
                    rf_c[mv] = pa[mv] & (pvis[mv] < 0.50) & (gk[mv] >= tau_c)
            sc_n = np.where(~pa, 0.0, np.where(rf_c, np.maximum(pac, pfn), pac))
            sc_s = np.where(~pa, 0.0, np.where(rf_c, np.maximum(pac, pfs), pac))
            pn_or = np.zeros(len(dfp), int); ps_or = np.zeros(len(dfp), int)
            for sd in [42, 1024, 2026]:
                ms = dfp["seed"].values == sd
                for f in [1, 2, 3, 4, 5]:
                    mv = ms & (dfp["fold"].values == f)
                    tau = max(float(np.quantile(sc_n[mv & neg], 0.99)), 1e-5)
                    pn_or[mv] = (sc_n[mv] >= tau).astype(int); ps_or[mv] = (sc_s[mv] >= tau).astype(int)
            rn, rs = pn_or[pos].mean() * 100.0, ps_or[pos].mean() * 100.0
            eff = 0.8 * rn + 0.2 * rs
            bg_rf = rf_c[neg].mean() * 100.0
            r_rf = 0.95 * rf_c[neg].mean() + 0.05 * rf_c[pos].mean()
            r_cam = 0.95 * pa[neg].mean() + 0.05 * pa[pos].mean()
            pBp = 0.9 + r_rf * 1500.0 + r_cam * 125.0 + MCU_MW
            pA = 350.0 + r_rf * 2508.0 + r_cam * 6000.0 + MCU_MW
            rows.append({
                "partition": sp_name, "rf_target_pct": int(tgt * 100),
                "act_bg_rf_pct": round(bg_rf, 2), "or_eff": round(eff, 2),
                "or_norm": round(rn, 2), "or_sil": round(rs, 2),
                "profB_pluto_mw": round(pBp, 1), "profB_sav": round((1 - pBp / AO_Bp) * 100.0, 1),
                "profA_mw": round(pA, 1),
            })

    df_sw = pd.DataFrame(rows)
    out_csv = os.path.join(RESULTS_DIR, "q1_exp2_t5_threshold_stability_4splits.csv")
    df_sw.to_csv(out_csv, index=False)
    print(df_sw.to_string(index=False))

    # Plot Exp 2: 2 panels (a) Act BG RF Wake vs Eff & Silent Recall, (b) Act BG RF Wake vs Profile B Power
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.9), dpi=300)
    colors = ["#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd"]
    markers = ["o", "s", "^", "D"]
    for (sp_name, _), col, mk in zip(part_dfs, colors, markers):
        sub = df_sw[df_sw["partition"] == sp_name]
        axes[0].plot(sub["act_bg_rf_pct"], sub["or_eff"], f"-{mk}", color=col, lw=2.0, markersize=6.5, label=f"{sp_name} (Eff)")
        axes[0].plot(sub["act_bg_rf_pct"], sub["or_sil"], f":{mk}", color=col, lw=1.2, markersize=4.5, alpha=0.65)
        axes[1].plot(sub["act_bg_rf_pct"], sub["profB_pluto_mw"], f"-{mk}", color=col, lw=2.0, markersize=6.5, label=sp_name)
    for ax in axes:
        ax.axvspan(2.5, 8.0, color="#2ca02c", alpha=0.10, label="Stable Operating Band (Tgt 1–5%)")
        ax.set_xlabel("Actual Background RF Wake-Up Rate (%)", fontsize=9.5)
        ax.grid(True, linestyle=":", alpha=0.5)
    axes[0].set_ylabel("Recall @ 1% FPR (%) [Solid=Eff, Dotted=Silent]", fontsize=9.2)
    axes[0].set_title("(a) T5-Conflict Stability: RF Wake Rate vs. Recall (4 Splits)", fontsize=10.2, fontweight="bold")
    axes[0].set_ylim(89.5, 97.5)
    axes[0].legend(fontsize=7.6, loc="lower right")
    axes[1].set_ylabel("Profile B Sensor + 50 mW MCU Power (mW)", fontsize=9.5)
    axes[1].set_title("(b) T5-Conflict Stability: RF Wake Rate vs. Power (4 Splits)", fontsize=10.2, fontweight="bold")
    axes[1].axhline(607.7, color="#d62728", linestyle="--", lw=1.1, label="T4 Reference (608 mW)")
    axes[1].legend(fontsize=7.8, loc="upper left")
    plt.tight_layout()
    p_fig = save_fig(fig, "q1_exp2_t5_threshold_stability_4splits.png")
    print(f"✅ Saved {out_csv} & {p_fig}")


def run_exp3_visual_roi_ablation(all_samples, y_all, groups_all, X_896_10s, A_all, R_all, C_all, Y_all, device):
    print("\n" + "=" * 120)
    print("👁️  EXP 3: VISUAL ROI ABLATION (Full Frame vs Centre Crop vs Multi-Region 5-Crop vs Centre+Saliency ROI)")
    print("=" * 120, flush=True)

    ckpt = joblib.load(os.path.join(current_dir, "checkpoints", "kd_896d_gbdt_5fold.joblib"))
    sgkf = StratifiedGroupKFold(n_splits=5)
    splits = list(sgkf.split(np.arange(len(all_samples)), y_all, groups_all))
    g_kd = np.zeros(len(all_samples)); pass_kd = np.zeros(len(all_samples), bool)
    for fi, (_, vai) in enumerate(splits):
        fk = ckpt["folds"][f"fold_{fi+1}"]
        sc = np.clip(fk["model"].predict(X_896_10s[vai]), 0.0, 1.0)
        g_kd[vai] = sc; pass_kd[vai] = (sc >= float(fk["thresholds"]["budget_35"]))

    # 3 seeds x 5 folds: train TWO models per fold:
    #   (i) m_center: trained on Centre-Crop [0.20, 0.80] (anti-shortcut sanitized) -> evaluates Centre, Multi-Region 5-Crop, Centre+Saliency
    #   (ii) m_full: trained on Full Frame (no masking) -> evaluates Full Frame (and reports peripheral shortcut!)
    # Evaluate at shifts 0%, 10%, 20% (clean mean-blank fill)
    shifts = [0.0, 0.10, 0.20]
    roi_modes = ["Full_Frame", "Centre_Crop", "Multi_Region_5Crop", "Centre_Plus_Saliency"]
    multi_boxes = [(0.20, 0.80, 0.20, 0.80), (0.05, 0.65, 0.05, 0.65),
                   (0.05, 0.65, 0.35, 0.95), (0.35, 0.95, 0.05, 0.65), (0.35, 0.95, 0.35, 0.95)]

    seed_rows = []
    for sd in [42, 1024, 2026]:
        print(f"  Running Visual ROI Ablation Seed {sd}...", flush=True)
        acc = {(rm, sh): {"cam": [], "cam_edge": [], "t1": [], "t5": [], "t4": []} for rm in roi_modes for sh in shifts}
        for fi, (tr_i, va_i) in enumerate(splits):
            A_tr, R_tr = A_all[tr_i].to(device), R_all[tr_i].to(device)
            C_tr_raw = C_all[tr_i].to(device)
            C_tr_ctr = mask_outer_background(C_tr_raw)
            y_tr_t = Y_all[tr_i].to(device)

            def train_m(C_in):
                torch.manual_seed(sd + fi); np.random.seed(sd + fi)
                m = UnifiedBenchmarkModel(64).to(device)
                opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=1e-4)
                crit = nn.BCEWithLogitsLoss()
                n_tr = len(tr_i)
                for _ in range(20):
                    m.train()
                    perm = torch.randperm(n_tr, device=device)
                    for i in range(0, n_tr, 16):
                        bi = perm[i:i + 16]
                        a, r, c, lbl = A_tr[bi], R_tr[bi], C_in[bi], y_tr_t[bi]
                        rf_f = r.clone(); rep_m = torch.zeros(len(lbl), dtype=torch.bool, device=device)
                        dr, bg = (lbl == 1).nonzero(as_tuple=True)[0], (lbl == 0).nonzero(as_tuple=True)[0]
                        if len(dr) > 0 and len(bg) > 0:
                            sel = dr[torch.rand(len(dr), device=device) < 0.35]
                            if len(sel) > 0:
                                rf_f[sel] = r[bg[torch.randint(len(bg), (len(sel),), device=device)]]
                                rep_m[sel] = True
                        out = m(a, r, c, rf_fusion=rf_f, replaced_mask=rep_m)
                        loss = (crit(out["lr"], lbl) + crit(out["lc"], lbl) + crit(out["lac"], lbl)
                                + crit(out["lar"], lbl) + crit(out["l_full"], lbl) + crit(out["l_gmu"], lbl))
                        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
                m.eval()
                return m

            m_ctr = train_m(C_tr_ctr)
            m_full = train_m(C_tr_raw)

            A_va, R_va, C_va_raw = A_all[va_i].to(device), R_all[va_i].to(device), C_all[va_i].to(device)
            pos_m = (y_all[va_i] == 1); neg_m = (y_all[va_i] == 0)
            bg_pool = R_va[neg_m]
            R_sil = bg_pool[torch.tensor(np.random.RandomState(sd * 10 + fi).choice(len(bg_pool), len(va_i), True), device=device)]
            pass_a = pass_kd[va_i]; g_va = g_kd[va_i]

            # Identify edge / camera-weak drone clips from Centre_Crop at shift=0
            with torch.no_grad():
                o_ctr0 = m_ctr(A_va, R_va, mask_outer_background(C_va_raw))
            edge_pos_m = pos_m & (o_ctr0["pc"].cpu().numpy() < 0.50)

            bg_tr = (y_all[tr_i] == 0)
            tau_conf = float(np.quantile(np.where(pass_kd[tr_i][bg_tr], g_kd[tr_i][bg_tr], -1.0), 0.97))

            def infer_roi(rm, C_raw_in):
                with torch.no_grad():
                    if rm == "Full_Frame":
                        on = m_full(A_va, R_va, C_raw_in)
                        os_ = m_full(A_va, R_sil, C_raw_in, rf_fusion=R_sil)
                        return on["pc"].cpu().numpy(), on["pr"].cpu().numpy(), torch.sigmoid(on["lac"]).cpu().numpy(), torch.sigmoid(os_["lac"]).cpu().numpy(), torch.sigmoid(on["l_full"]).cpu().numpy(), torch.sigmoid(os_["l_full"]).cpu().numpy()
                    elif rm == "Centre_Crop":
                        C_in = mask_outer_background(C_raw_in)
                        on = m_ctr(A_va, R_va, C_in)
                        os_ = m_ctr(A_va, R_sil, C_in, rf_fusion=R_sil)
                        return on["pc"].cpu().numpy(), on["pr"].cpu().numpy(), torch.sigmoid(on["lac"]).cpu().numpy(), torch.sigmoid(os_["lac"]).cpu().numpy(), torch.sigmoid(on["l_full"]).cpu().numpy(), torch.sigmoid(os_["l_full"]).cpu().numpy()
                    elif rm == "Multi_Region_5Crop":
                        pcs, pacns, pacss, pfns, pfss = [], [], [], [], []
                        pr = None
                        for box in multi_boxes:
                            C_in = crop_region_to_center_canvas(C_raw_in, *box)
                            on = m_ctr(A_va, R_va, C_in)
                            os_ = m_ctr(A_va, R_sil, C_in, rf_fusion=R_sil)
                            pcs.append(on["pc"].cpu().numpy())
                            if pr is None: pr = on["pr"].cpu().numpy()
                            pacns.append(torch.sigmoid(on["lac"]).cpu().numpy())
                            pacss.append(torch.sigmoid(os_["lac"]).cpu().numpy())
                            pfns.append(torch.sigmoid(on["l_full"]).cpu().numpy())
                            pfss.append(torch.sigmoid(os_["l_full"]).cpu().numpy())
                        return np.max(pcs, axis=0), pr, np.max(pacns, axis=0), np.max(pacss, axis=0), np.max(pfns, axis=0), np.max(pfss, axis=0)
                    else:  # Centre_Plus_Saliency
                        C_c = mask_outer_background(C_raw_in)
                        C_s = extract_saliency_roi_canvas(C_raw_in)
                        on_c = m_ctr(A_va, R_va, C_c); os_c = m_ctr(A_va, R_sil, C_c, rf_fusion=R_sil)
                        on_s = m_ctr(A_va, R_va, C_s); os_s = m_ctr(A_va, R_sil, C_s, rf_fusion=R_sil)
                        pc = np.maximum(on_c["pc"].cpu().numpy(), on_s["pc"].cpu().numpy())
                        pr = on_c["pr"].cpu().numpy()
                        pacn = np.maximum(torch.sigmoid(on_c["lac"]).cpu().numpy(), torch.sigmoid(on_s["lac"]).cpu().numpy())
                        pacs = np.maximum(torch.sigmoid(os_c["lac"]).cpu().numpy(), torch.sigmoid(os_s["lac"]).cpu().numpy())
                        pfn = np.maximum(torch.sigmoid(on_c["l_full"]).cpu().numpy(), torch.sigmoid(on_s["l_full"]).cpu().numpy())
                        pfs = np.maximum(torch.sigmoid(os_c["l_full"]).cpu().numpy(), torch.sigmoid(os_s["l_full"]).cpu().numpy())
                        return pc, pr, pacn, pacs, pfn, pfs

            for rm in roi_modes:
                pc0, pr0, pacn0, _, pfn0, _ = infer_roi(rm, C_va_raw)
                tau_c = max(float(np.quantile(pc0[neg_m], 0.95)), 1e-5)
                tau_t1 = max(float(np.quantile(np.where(pass_a, pacn0, 0.0)[neg_m], 0.99)), 1e-5)
                tau_t4 = max(float(np.quantile(np.where(~pass_a, 0.0, np.where(pr0 >= 0.85, pr0, pfn0))[neg_m], 0.99)), 1e-5)
                rf0 = pass_a & (pc0 < 0.50) & (g_va >= tau_conf)
                tau_t5 = max(float(np.quantile(np.where(~pass_a, 0.0, np.where(rf0, np.maximum(pacn0, pfn0), pacn0))[neg_m], 0.99)), 1e-5)

                for sh in shifts:
                    dirs = ["right"] if sh == 0.0 else ["right", "left", "down", "up"]
                    c_l, ce_l, t1_l, t5_l, t4_l = [], [], [], [], []
                    for d in dirs:
                        C_sh = translate_mean_blank(C_va_raw, sh, d)
                        pc, pr, pacn, pacs, pfn, pfs = infer_roi(rm, C_sh)
                        c_l.append((pc[pos_m] >= tau_c).mean() * 100.0)
                        if edge_pos_m.sum() > 0:
                            ce_l.append((pc[edge_pos_m] >= tau_c).mean() * 100.0)
                        t1_l.append((0.8 * (np.where(pass_a, pacn, 0.0)[pos_m] >= tau_t1).mean()
                                     + 0.2 * (np.where(pass_a, pacs, 0.0)[pos_m] >= tau_t1).mean()) * 100.0)
                        rf_c = pass_a & (pc < 0.50) & (g_va >= tau_conf)
                        t5_l.append((0.8 * (np.where(~pass_a, 0.0, np.where(rf_c, np.maximum(pacn, pfn), pacn))[pos_m] >= tau_t5).mean()
                                     + 0.2 * (np.where(~pass_a, 0.0, np.where(rf_c, np.maximum(pacs, pfs), pacs))[pos_m] >= tau_t5).mean()) * 100.0)
                        t4_l.append((0.8 * (np.where(~pass_a, 0.0, np.where(pr >= 0.85, pr, pfn))[pos_m] >= tau_t4).mean()
                                     + 0.2 * (np.where(~pass_a, 0.0, pfs)[pos_m] >= tau_t4).mean()) * 100.0)
                    acc[(rm, sh)]["cam"].append(np.mean(c_l))
                    if len(ce_l) > 0: acc[(rm, sh)]["cam_edge"].append(np.mean(ce_l))
                    acc[(rm, sh)]["t1"].append(np.mean(t1_l))
                    acc[(rm, sh)]["t5"].append(np.mean(t5_l))
                    acc[(rm, sh)]["t4"].append(np.mean(t4_l))

        for rm in roi_modes:
            for sh in shifts:
                seed_rows.append({
                    "seed": sd, "roi_mode": rm, "shift_pct": int(sh * 100),
                    "cam_rec": np.mean(acc[(rm, sh)]["cam"]),
                    "cam_edge_rec": np.mean(acc[(rm, sh)]["cam_edge"]),
                    "t1_eff": np.mean(acc[(rm, sh)]["t1"]),
                    "t5_eff": np.mean(acc[(rm, sh)]["t5"]),
                    "t4_eff": np.mean(acc[(rm, sh)]["t4"]),
                })

    df_r = pd.DataFrame(seed_rows)
    agg = df_r.groupby(["roi_mode", "shift_pct"], sort=False).agg(
        cam_mean=("cam_rec", "mean"), cam_std=("cam_rec", "std"),
        edge_mean=("cam_edge_rec", "mean"),
        t1_mean=("t1_eff", "mean"), t5_mean=("t5_eff", "mean"), t4_mean=("t4_eff", "mean"),
    ).reset_index()
    out_csv = os.path.join(RESULTS_DIR, "q1_exp3_visual_roi_ablation.csv")
    agg.to_csv(out_csv, index=False)
    print(agg.to_string(index=False))

    # Plot Exp 3: (a) Unimodal Camera Recall vs Shift (0-20%), (b) Off-Center/Edge Stratum & Downstream T1/T5/T4 at Shift=0% & 20%
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.8), dpi=300)
    styles = [("Full_Frame", "#d62728", "X", "Full Frame (incl. site shortcut)"),
              ("Centre_Crop", "#1f77b4", "o", "Centre Crop [0.20, 0.80]"),
              ("Multi_Region_5Crop", "#2ca02c", "s", "Multi-Region 5-Crop"),
              ("Centre_Plus_Saliency", "#ff7f0e", "^", "Centre + Saliency ROI")]
    for rm, col, mk, lbl in styles:
        sub = agg[agg["roi_mode"] == rm]
        axes[0].plot(sub["shift_pct"], sub["cam_mean"], f"-{mk}", color=col, lw=2.0, markersize=7.5, label=lbl)
    axes[0].set_xticks([0, 10, 20]); axes[0].set_xticklabels(["0%", "10%", "20%"])
    axes[0].set_xlabel("Off-Axis Translation Shift (Clean Mean-Blank Fill)", fontsize=9.5)
    axes[0].set_ylabel("Unimodal Camera Recall @ 5% FPR (%)", fontsize=9.5)
    axes[0].set_title("(a) Visual ROI Strategies Under Off-Axis Shift", fontsize=10.2, fontweight="bold")
    axes[0].set_ylim(55, 100); axes[0].grid(True, linestyle=":", alpha=0.5); axes[0].legend(fontsize=8.0)

    # Panel (b): At Shift=20%, compare Cam, T1, T5, T4 across the 4 ROI modes
    s20 = agg[agg["shift_pct"] == 20].set_index("roi_mode").loc[[r for r, _, _, _ in styles]].reset_index()
    x = np.arange(len(s20)); w = 0.20
    axes[1].bar(x - 1.5*w, s20["cam_mean"], w, color="#7f7f7f", label="Unimodal Cam")
    axes[1].bar(x - 0.5*w, s20["t1_mean"], w, color="#1f77b4", label="T1 (Audio→Cam)")
    axes[1].bar(x + 0.5*w, s20["t5_mean"], w, color="#2ca02c", label="T5-Conflict")
    axes[1].bar(x + 1.5*w, s20["t4_mean"], w, color="#ff7f0e", label="T4 (γ=1)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(["Full Frame*", "Centre Crop", "Multi-5Crop", "Centre+Sal."], fontsize=8.8)
    axes[1].set_ylabel("Recall at 20% Off-Axis Shift (%)", fontsize=9.5)
    axes[1].set_title("(b) Cascade Robustness Across Visual ROI Modes (20% Shift)", fontsize=10.2, fontweight="bold")
    axes[1].set_ylim(55, 100); axes[1].grid(True, axis="y", linestyle=":", alpha=0.5); axes[1].legend(fontsize=8.0, loc="lower right")
    plt.tight_layout()
    p_fig = save_fig(fig, "q1_exp3_visual_roi_ablation.png")
    print(f"✅ Saved {out_csv} & {p_fig}")


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_dir = os.environ.get("TRIDENT_DATASET_DIR", os.path.join(parent_dir, "Dataset"))
    all_samples = get_ordered_all_samples(base_dir)
    y_all = np.array([int(s["label"]) for s in all_samples], dtype=int)
    groups_all = np.array([str(s["group"]) for s in all_samples])
    X_ast_10s, X_896_10s, _, _, _ = extract_or_load_features(all_samples, torch.device("cpu"))

    ds_all = SoundfileCascadeDataset(all_samples)
    A_all = torch.stack([ds_all[i][0] for i in range(len(ds_all))])
    R_all = torch.stack([ds_all[i][1] for i in range(len(ds_all))])
    C_all = torch.stack([ds_all[i][2] for i in range(len(ds_all))])
    Y_all = torch.tensor(y_all, dtype=torch.float32)

    run_exp2_4partition_sweep(all_samples, y_all, groups_all, X_ast_10s, X_896_10s, A_all, R_all, C_all, Y_all, device)
    run_exp3_visual_roi_ablation(all_samples, y_all, groups_all, X_896_10s, A_all, R_all, C_all, Y_all, device)
    print(f"\n🎉 Completed Exp 2 & Exp 3 in {time.time()-t0:.1f}s!")


if __name__ == "__main__":
    main()
