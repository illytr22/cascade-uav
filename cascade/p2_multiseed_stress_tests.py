import os
import sys
import time
import warnings
import numpy as np
import pandas as pd
import soundfile as sf
import librosa
from PIL import Image
import torch
import torch.nn as nn
import torchvision.transforms as T
import torchaudio
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_curve

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

warnings.filterwarnings("ignore")

from cascade.step0_export_master_ledger import mask_outer_background, UnifiedBenchmarkModel
from cascade.step5_rf_interference_adaptive_fastpath import compute_rf_ambient_stats, adaptive_fast_path_threshold
from cascade.p1_improve_deployable_gate import get_ordered_all_samples, extract_or_load_features

RESULTS_DIR = os.path.join(current_dir, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


class SoundfileCascadeDataset(Dataset):
    """Cross-version safe Dataset (uses soundfile instead of torchaudio.load/torchcodec)."""
    def __init__(self, samples, target_sr=16000):
        self.samples = samples
        self.target_sr = target_sr
        self.mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=self.target_sr, n_mels=128, n_fft=1024, hop_length=512
        )
        self.db_transform = torchaudio.transforms.AmplitudeToDB(stype="power", top_db=80.0)
        self.img_transform = T.Compose([T.Resize((224, 224)), T.ToTensor()])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        w, sr = sf.read(s["audio_path"], dtype="float32")
        if w.ndim > 1:
            w = np.mean(w, axis=1)
        if sr != self.target_sr:
            w = librosa.resample(w, orig_sr=sr, target_sr=self.target_sr)
        wt = torch.from_numpy(w.astype(np.float32)).unsqueeze(0)
        mel = self.mel_transform(wt)
        db = self.db_transform(mel)
        af = (db - db.mean()) / (db.std() + 1e-6)
        if af.shape[2] > 128:
            af = af[:, :, :128]
        else:
            af = torch.nn.functional.pad(af, (0, 128 - af.shape[2]))
        rf = self.img_transform(Image.open(s["rf_paths"][0]).convert("RGB"))
        vf = self.img_transform(Image.open(s["video_paths"][0]).convert("RGB"))
        lbl = torch.tensor(s["label"], dtype=torch.float32)
        return af, rf, vf, lbl


def shift_tensor_xy(c_tensor, frac_shift):
    """Translate image tensor off-center by frac_shift * W (fill border with per-image mean)."""
    if frac_shift <= 0.0:
        return c_tensor
    B, C, H, W = c_tensor.shape
    dx = int(round(W * frac_shift))
    dy = int(round(H * frac_shift * 0.5))
    out = torch.ones_like(c_tensor) * c_tensor.mean(dim=(2, 3), keepdim=True)
    if dx < W and dy < H:
        out[:, :, dy:H, dx:W] = c_tensor[:, :, 0:H - dy, 0:W - dx]
    return out


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_dir = os.environ.get("TRIDENT_DATASET_DIR", os.path.join(parent_dir, "Dataset"))
    all_samples = get_ordered_all_samples(base_dir)
    y_all = np.array([int(s["label"]) for s in all_samples], dtype=int)
    groups_all = np.array([str(s["group"]) for s in all_samples])

    _, X_896_10s, _, _, _ = extract_or_load_features(all_samples, device)

    # Pre-cache all 277 tensors in RAM for blazing-fast 3-seed x 5-fold GPU training
    print("📦 Pre-loading 277 tri-modal tensors into memory...", flush=True)
    ds_all = SoundfileCascadeDataset(all_samples)
    A_all, R_all, C_all, Y_all = [], [], [], []
    for i in range(len(ds_all)):
        a, r, c, y = ds_all[i]
        A_all.append(a); R_all.append(r); C_all.append(c); Y_all.append(y)
    A_all = torch.stack(A_all)
    R_all = torch.stack(R_all)
    C_all = torch.stack(C_all)
    Y_all = torch.stack(Y_all)

    seeds = [42, 1024, 2026]
    sgkf = StratifiedGroupKFold(n_splits=5)
    splits = list(sgkf.split(np.arange(len(all_samples)), y_all, groups_all))

    rf_scenarios = ["Clean_Normal", "Legacy_Broadband_WiFi", "BandLimited_24GHz_Burst", "InBand_FHSS_Interference"]
    vis_shifts = [0.0, 0.10, 0.20, 0.30, 0.40]

    rf_seed_rows = []
    vis_seed_rows = []

    print("🚀 Running 3-Seed x 5-Fold Stress Tests (RF Interference + Visual Translation) on GB10 GPU...", flush=True)
    for sd in seeds:
        torch.manual_seed(sd)
        np.random.seed(sd)

        rf_accum = {sc: {"fixed_rec": [], "fixed_fpr": [], "fixed_fp_fast": [],
                         "adapt_rec": [], "adapt_fpr": [], "adapt_fp_fast": []} for sc in rf_scenarios}
        vis_accum = {sh: {"rec_norm": [], "rec_sil": [], "fpr": []} for sh in vis_shifts}

        for fold_idx, (tr_idx, va_idx) in enumerate(splits):
            # 1) 896-D gate calibration strictly on tr_idx
            inner = StratifiedGroupKFold(n_splits=4)
            oof_pa = np.zeros(len(tr_idx))
            for itr, iva in inner.split(X_896_10s[tr_idx], y_all[tr_idx], groups_all[tr_idx]):
                clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=sd))
                clf.fit(X_896_10s[tr_idx][itr], y_all[tr_idx][itr])
                oof_pa[iva] = clf.predict_proba(X_896_10s[tr_idx][iva])[:, 1]
            fpr_c, tpr_c, ths_c = roc_curve(y_all[tr_idx], oof_pa)
            valid_35 = np.where(fpr_c <= 0.35)[0]
            idx_35 = valid_35[tpr_c[valid_35] >= np.max(tpr_c[valid_35]) - 1e-6][0] if len(valid_35) > 0 else 0
            th_a_c3 = float(np.clip(ths_c[idx_35], 0.01, 0.95))

            clf_full = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=sd))
            clf_full.fit(X_896_10s[tr_idx], y_all[tr_idx])
            pa_va = clf_full.predict_proba(X_896_10s[va_idx])[:, 1]

            # 2) Train C3 UnifiedBenchmarkModel on GPU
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
            tr_q50, _, tr_pfr = compute_rf_ambient_stats(R_tr[Y_tr == 0])
            tr_floor_mean, tr_floor_std = float(np.mean(tr_q50)), float(np.std(tr_q50) + 1e-4)
            tr_pfr_mean, tr_pfr_std = float(np.mean(tr_pfr)), float(np.std(tr_pfr) + 1e-4)

            A_va = A_all[va_idx].to(device)
            R_va = R_all[va_idx].to(device)
            C_va_raw = C_all[va_idx].to(device)
            C_va = mask_outer_background(C_va_raw)
            Y_va = y_all[va_idx]
            pos_m, neg_m = (Y_va == 1), (Y_va == 0)

            # ---- A. RF Interference Stress Test ----
            rng_t = torch.Generator(device=device).manual_seed(sd * 10 + fold_idx)
            noise_broad = torch.rand(R_va.shape, generator=rng_t, device=device)
            R_wifi_broad = torch.clamp(R_va + 0.65 * noise_broad, 0.0, 1.0)

            R_wifi_burst = R_va.clone()
            H_rf = R_va.shape[2]
            b_s, b_e = int(H_rf * 0.3), int(H_rf * 0.7)
            R_wifi_burst[:, :, b_s:b_e, :] = torch.clamp(R_wifi_burst[:, :, b_s:b_e, :] + 0.60 * noise_broad[:, :, b_s:b_e, :], 0.0, 1.0)

            pos_rf_pool = R_tr[Y_tr == 1]
            idx_spoof = torch.randint(0, len(pos_rf_pool), (len(Y_va),), generator=rng_t, device=device)
            R_fhss = pos_rf_pool[idx_spoof]

            rf_inputs = {
                "Clean_Normal": R_va,
                "Legacy_Broadband_WiFi": R_wifi_broad,
                "BandLimited_24GHz_Burst": R_wifi_burst,
                "InBand_FHSS_Interference": R_fhss,
            }
            pass_a = (pa_va >= th_a_c3)
            for sc_name, R_cur in rf_inputs.items():
                with torch.no_grad():
                    out_c = model(A_va, R_cur, C_va)
                pr = out_c["pr"].cpu().numpy()
                pac = torch.sigmoid(out_c["lac"]).cpu().numpy()
                pfull = torch.sigmoid(out_c["l_full"]).cpu().numpy()

                e_floor, _, pfr = compute_rf_ambient_stats(R_cur)
                tau_adapt = adaptive_fast_path_threshold(e_floor, pfr, tr_floor_mean, tr_floor_std, tr_pfr_mean, tr_pfr_std)

                fast_f = pass_a & (pr >= 0.85)
                opt_f = pass_a & (~fast_f) & (pfull >= np.where(pr >= 0.50, 0.35, 0.65))
                pred_f = (fast_f | opt_f).astype(int)

                rf_pol = (tau_adapt > 1.0)
                fast_a = pass_a & (~rf_pol) & (pr >= tau_adapt)
                opt_sc = np.where(rf_pol, pac, pfull)
                opt_th = np.where((~rf_pol) & (pr >= 0.50), 0.35, 0.65)
                opt_a = pass_a & (~fast_a) & (opt_sc >= opt_th)
                pred_a = (fast_a | opt_a).astype(int)

                rf_accum[sc_name]["fixed_rec"].extend(pred_f[pos_m].tolist())
                rf_accum[sc_name]["fixed_fpr"].extend(pred_f[neg_m].tolist())
                rf_accum[sc_name]["fixed_fp_fast"].extend(fast_f[neg_m].tolist())
                rf_accum[sc_name]["adapt_rec"].extend(pred_a[pos_m].tolist())
                rf_accum[sc_name]["adapt_fpr"].extend(pred_a[neg_m].tolist())
                rf_accum[sc_name]["adapt_fp_fast"].extend(fast_a[neg_m].tolist())

            # ---- B. Visual Translation Stress Test (0% -> 40% off-center shift) ----
            R_zero = torch.zeros_like(R_va)
            for sh in vis_shifts:
                C_sh = mask_outer_background(shift_tensor_xy(C_va_raw, sh))
                with torch.no_grad():
                    out_n = model(A_va, R_va, C_sh)
                    out_s = model(A_va, R_zero, C_sh)
                pr_n = out_n["pr"].cpu().numpy()
                pfull_n = torch.sigmoid(out_n["l_full"]).cpu().numpy()
                pfull_s = torch.sigmoid(out_s["l_full"]).cpu().numpy()

                fast_n = pass_a & (pr_n >= 0.85)
                pred_n = (fast_n | (pass_a & (~fast_n) & (pfull_n >= np.where(pr_n >= 0.50, 0.35, 0.65)))).astype(int)
                pred_s = (pass_a & (pfull_s >= 0.65)).astype(int)

                vis_accum[sh]["rec_norm"].extend(pred_n[pos_m].tolist())
                vis_accum[sh]["rec_sil"].extend(pred_s[pos_m].tolist())
                vis_accum[sh]["fpr"].extend(pred_n[neg_m].tolist())

        for sc in rf_scenarios:
            d = rf_accum[sc]
            rf_seed_rows.append({
                "seed": sd, "scenario": sc,
                "fixed_rec_pct": np.mean(d["fixed_rec"]) * 100.0,
                "fixed_fpr_pct": np.mean(d["fixed_fpr"]) * 100.0,
                "fixed_fast_fpr_pct": np.mean(d["fixed_fp_fast"]) * 100.0,
                "adapt_rec_pct": np.mean(d["adapt_rec"]) * 100.0,
                "adapt_fpr_pct": np.mean(d["adapt_fpr"]) * 100.0,
                "adapt_fast_fpr_pct": np.mean(d["adapt_fp_fast"]) * 100.0,
            })
        for sh in vis_shifts:
            d = vis_accum[sh]
            rn = np.mean(d["rec_norm"]) * 100.0
            rs = np.mean(d["rec_sil"]) * 100.0
            vis_seed_rows.append({
                "seed": sd, "shift_pct": int(sh * 100),
                "norm_rec_pct": rn, "sil_rec_pct": rs,
                "eff_rec_pct": 0.8 * rn + 0.2 * rs,
                "fpr_pct": np.mean(d["fpr"]) * 100.0,
            })
        print(f"  Completed Seed {sd}", flush=True)

    df_rf = pd.DataFrame(rf_seed_rows)
    df_vis = pd.DataFrame(vis_seed_rows)

    rf_agg = df_rf.groupby("scenario", sort=False).agg(
        fixed_rec_mean=("fixed_rec_pct", "mean"), fixed_rec_std=("fixed_rec_pct", "std"),
        fixed_fpr_mean=("fixed_fpr_pct", "mean"), fixed_fpr_std=("fixed_fpr_pct", "std"),
        adapt_rec_mean=("adapt_rec_pct", "mean"), adapt_rec_std=("adapt_rec_pct", "std"),
        adapt_fpr_mean=("adapt_fpr_pct", "mean"), adapt_fpr_std=("adapt_fpr_pct", "std"),
    ).reset_index()

    vis_agg = df_vis.groupby("shift_pct", sort=False).agg(
        norm_rec_mean=("norm_rec_pct", "mean"), norm_rec_std=("norm_rec_pct", "std"),
        sil_rec_mean=("sil_rec_pct", "mean"), sil_rec_std=("sil_rec_pct", "std"),
        eff_rec_mean=("eff_rec_pct", "mean"), eff_rec_std=("eff_rec_pct", "std"),
        fpr_mean=("fpr_pct", "mean"), fpr_std=("fpr_pct", "std"),
    ).reset_index()

    rf_agg.to_csv(os.path.join(RESULTS_DIR, "p2_table7_rf_interference_3seeds.csv"), index=False)
    vis_agg.to_csv(os.path.join(RESULTS_DIR, "p2_table7_visual_translation_3seeds.csv"), index=False)

    print("\n" + "=" * 120)
    print("📊 P2-1a: Table VII RF Interference Stress Test (3 Seeds Mean ± Std, C3 896-D Gate)")
    print("=" * 120)
    for _, r in rf_agg.iterrows():
        print(f"{r['scenario']:<26} | Fixed: Rec={r['fixed_rec_mean']:5.1f}±{r['fixed_rec_std']:4.1f}% FPR={r['fixed_fpr_mean']:5.1f}±{r['fixed_fpr_std']:4.1f}% | "
              f"Adapt: Rec={r['adapt_rec_mean']:5.1f}±{r['adapt_rec_std']:4.1f}% FPR={r['adapt_fpr_mean']:5.1f}±{r['adapt_fpr_std']:4.1f}%")

    print("\n" + "=" * 120)
    print("📊 P2-1b: Table VII Visual Off-Center Translation Stress Test (3 Seeds Mean ± Std, C3 896-D Gate)")
    print("=" * 120)
    for _, r in vis_agg.iterrows():
        print(f"Shift {int(r['shift_pct']):2d}% | NormRec={r['norm_rec_mean']:5.1f}±{r['norm_rec_std']:4.1f}% | "
              f"SilRec={r['sil_rec_mean']:5.1f}±{r['sil_rec_std']:4.1f}% | "
              f"EffRec={r['eff_rec_mean']:5.1f}±{r['eff_rec_std']:4.1f}% | FPR={r['fpr_mean']:5.1f}±{r['fpr_std']:4.1f}%")
    print(f"\n✅ Completed P2-1 3-seed stress tests in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
