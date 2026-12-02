import os
import sys
import time
import json
import warnings
import numpy as np
import pandas as pd
import soundfile as sf
import librosa
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_curve, roc_auc_score
from transformers import AutoFeatureExtractor, AutoModel
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

warnings.filterwarnings("ignore")

from cascade.cascade_dataset import collect_aligned_samples
from cascade.step0_export_master_ledger import compute_method_outputs
from cascade.p1_duty_cycling_and_pareto import compute_method_power_new_model

RESULTS_DIR = os.path.join(current_dir, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)
CACHE_PATH = os.path.join(RESULTS_DIR, "cache_audio_features_p1.npz")

MEL_SPEC_16K = torchaudio.transforms.MelSpectrogram(
    sample_rate=16000, n_fft=1024, hop_length=256, n_mels=128
)
MEL_CNN_16K = torchaudio.transforms.MelSpectrogram(
    sample_rate=16000, n_fft=1024, hop_length=256, n_mels=64
)


def get_ordered_all_samples(base_dir):
    """Exact same sample ordering as step0/step2 ledger (sorted dir/glob for cross-OS reproducibility)."""
    import glob
    samples = []
    for split in ["Train", "Validation", "Test"]:
        for cls in ["Drone", "Background"]:
            ad = os.path.join(base_dir, "Audio", split, cls)
            if not os.path.exists(ad):
                continue
            for g in sorted(os.listdir(ad)):
                gp = os.path.join(ad, g)
                if not os.path.isdir(gp):
                    continue
                for wf in sorted(glob.glob(os.path.join(gp, "*.wav"))):
                    cid = os.path.basename(wf).split(".")[0]
                    rf_f = glob.glob(os.path.join(base_dir, "RF_Spectrograms", split, cls, g, "**", f"{cid}_frame_*.jpg"), recursive=True)
                    vf_f = glob.glob(os.path.join(base_dir, "Video", split, cls, g, "**", f"{cid}_frame_*.jpg"), recursive=True)
                    if rf_f and vf_f:
                        samples.append({
                            "clip_id": cid, "group": g, "label": 1 if cls == "Drone" else 0,
                            "audio_path": wf, "rf_paths": sorted(rf_f), "video_paths": sorted(vf_f)
                        })
    X = np.arange(len(samples))
    y = np.array([s["label"] for s in samples], dtype=int)
    groups = np.array([s["group"] for s in samples])
    sgkf = StratifiedGroupKFold(n_splits=5)
    tr_idx, va_idx = next(sgkf.split(X, y, groups))
    return [samples[i] for i in tr_idx] + [samples[i] for i in va_idx]


def load_waveform_16k_sf(audio_path, target_len=160000):
    w, sr = sf.read(audio_path, dtype="float32")
    if w.ndim > 1:
        w = np.mean(w, axis=1)
    if sr != 16000:
        w = librosa.resample(w, orig_sr=sr, target_sr=16000)
    if len(w) >= target_len:
        w = w[:target_len]
    else:
        w = np.pad(w, (0, target_len - len(w)))
    std = np.std(w)
    if std > 1e-6:
        w = (w - np.mean(w)) / std
    return torch.from_numpy(w.astype(np.float32))


def extract_896d_from_wave(w_1d):
    with torch.no_grad():
        mel = MEL_SPEC_16K(w_1d)
        log_mel = 10.0 * torch.log10(torch.clamp(mel, min=1e-10))
        log_mel = log_mel - log_mel.max()
        d1 = torchaudio.functional.compute_deltas(log_mel)
        d2 = torchaudio.functional.compute_deltas(d1)
        stat = torch.cat([
            log_mel.mean(dim=-1), log_mel.std(dim=-1), log_mel.amax(dim=-1),
            d1.mean(dim=-1), d1.std(dim=-1),
            d2.mean(dim=-1), d2.std(dim=-1)
        ], dim=0)
        return stat.numpy()


def extract_logmel_cnn(w_1d, target_t=128):
    with torch.no_grad():
        mel = MEL_CNN_16K(w_1d)
        log_mel = 10.0 * torch.log10(torch.clamp(mel, min=1e-10))
        log_mel = (log_mel - log_mel.mean()) / (log_mel.std() + 1e-6)
        log_mel = log_mel.unsqueeze(0).unsqueeze(0)  # (1, 1, 64, T)
        log_mel = F.interpolate(log_mel, size=(64, target_t), mode="bilinear", align_corners=False)
        return log_mel.squeeze(0).numpy()  # (1, 64, target_t)


def extract_or_load_features(all_samples, device):
    if os.path.exists(CACHE_PATH):
        print(f"📦 Loading cached audio features from {CACHE_PATH}", flush=True)
        d = np.load(CACHE_PATH)
        return d["X_ast_10s"], d["X_896_10s"], d["X_896_win1s"], d["X_mel_10s"], d["X_mel_win1s"]

    print("🔧 Extracting AST 10s, 896-D (10s & 10x1s), and Log-Mel (10s & 10x1s) features...", flush=True)
    repo = "MIT/ast-finetuned-audioset-10-10-0.4593"
    fe = AutoFeatureExtractor.from_pretrained(repo)
    ast_model = AutoModel.from_pretrained(repo).to(device).eval()

    X_ast_10s, X_896_10s, X_896_win1s, X_mel_10s, X_mel_win1s = [], [], [], [], []
    with torch.no_grad():
        for idx, s in enumerate(all_samples):
            w10 = load_waveform_16k_sf(s["audio_path"], target_len=160000)
            # AST embedding (10s)
            inp = fe(w10.numpy(), sampling_rate=16000, return_tensors="pt")
            inp = {k: v.to(device) for k, v in inp.items()}
            hs = ast_model(**inp).last_hidden_state.squeeze(0)
            X_ast_10s.append(torch.cat([hs.mean(0), hs.amax(0)]).cpu().numpy())

            # 896-D (10s) & Log-Mel (10s)
            X_896_10s.append(extract_896d_from_wave(w10))
            X_mel_10s.append(extract_logmel_cnn(w10, target_t=128))

            # 10 x 1s windows
            w_896_list, w_mel_list = [], []
            for k in range(10):
                wk = w10[k * 16000:(k + 1) * 16000].clone()
                std_k = wk.std()
                if std_k > 1e-6:
                    wk = (wk - wk.mean()) / std_k
                w_896_list.append(extract_896d_from_wave(wk))
                w_mel_list.append(extract_logmel_cnn(wk, target_t=64))
            X_896_win1s.append(np.stack(w_896_list, axis=0))
            X_mel_win1s.append(np.stack(w_mel_list, axis=0))

            if (idx + 1) % 50 == 0 or (idx + 1) == len(all_samples):
                print(f"  Processed {idx + 1}/{len(all_samples)} clips", flush=True)

    X_ast_10s = np.vstack(X_ast_10s).astype(np.float32)
    X_896_10s = np.vstack(X_896_10s).astype(np.float32)
    X_896_win1s = np.stack(X_896_win1s, axis=0).astype(np.float32)  # (N, 10, 896)
    X_mel_10s = np.stack(X_mel_10s, axis=0).astype(np.float32)      # (N, 1, 64, 128)
    X_mel_win1s = np.stack(X_mel_win1s, axis=0).astype(np.float32)  # (N, 10, 1, 64, 64)

    np.savez_compressed(
        CACHE_PATH,
        X_ast_10s=X_ast_10s, X_896_10s=X_896_10s,
        X_896_win1s=X_896_win1s, X_mel_10s=X_mel_10s, X_mel_win1s=X_mel_win1s
    )
    print(f"✅ Cached features to {CACHE_PATH}", flush=True)
    return X_ast_10s, X_896_10s, X_896_win1s, X_mel_10s, X_mel_win1s


# ==============================================================================
# Lightweight Deployable Gate Architectures
# ==============================================================================
class LightweightMLP(nn.Module):
    """~58K params, <0.2 ms single-thread CPU inference."""
    def __init__(self, in_dim=896, hidden_dim=64, dropout=0.35):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 16),
            nn.LayerNorm(16),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(16, 1)
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


class DepthwiseSeparableBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=2):
        super().__init__()
        self.dw = nn.Conv2d(in_ch, in_ch, 3, stride=stride, padding=1, groups=in_ch, bias=False)
        self.bn1 = nn.BatchNorm2d(in_ch)
        self.pw = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)

    def forward(self, x):
        x = F.gelu(self.bn1(self.dw(x)))
        x = F.gelu(self.bn2(self.pw(x)))
        return x


class TinyAudioCNN(nn.Module):
    """~28K params MobileNet-style Depthwise-Separable Audio CNN for edge deployment."""
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 16, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.GELU(),
        )
        self.b1 = DepthwiseSeparableBlock(16, 32, stride=2)
        self.b2 = DepthwiseSeparableBlock(32, 64, stride=2)
        self.b3 = DepthwiseSeparableBlock(64, 96, stride=2)
        self.b4 = DepthwiseSeparableBlock(96, 128, stride=2)
        self.head = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(256, 1)  # mean + max pool
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.b1(x)
        x = self.b2(x)
        x = self.b3(x)
        x = self.b4(x)
        f_mean = x.mean(dim=(2, 3))
        f_max = x.amax(dim=(2, 3))
        return self.head(torch.cat([f_mean, f_max], dim=1)).squeeze(-1)


def compute_leak_free_teacher_logits(X_ast_tr, y_tr, g_tr):
    """Inner 4-fold OOF AST teacher logits strictly inside tr_idx (zero val leakage)."""
    inner = StratifiedGroupKFold(n_splits=4)
    oof_logits = np.zeros(len(y_tr), dtype=np.float32)
    for itr, iva in inner.split(X_ast_tr, y_tr, g_tr):
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=42))
        clf.fit(X_ast_tr[itr], y_tr[itr])
        p = np.clip(clf.predict_proba(X_ast_tr[iva])[:, 1], 1e-5, 1.0 - 1e-5)
        oof_logits[iva] = np.log(p / (1.0 - p))
    return oof_logits


def train_mlp_model(X_tr, y_tr, teacher_logits=None, epochs=80, lr=2e-3, wd=1e-2,
                    kd_alpha=0.35, kd_temp=2.0, seed=42, device="cuda"):
    torch.manual_seed(seed)
    np.random.seed(seed)
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr).astype(np.float32)
    model = LightweightMLP(in_dim=X_tr.shape[1], hidden_dim=64, dropout=0.35).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    Xt = torch.from_numpy(X_tr_s).to(device)
    yt = torch.from_numpy(y_tr.astype(np.float32)).to(device)
    pos_w = torch.tensor([(len(y_tr) - y_tr.sum()) / max(y_tr.sum(), 1.0)], device=device)
    bce_hard = nn.BCEWithLogitsLoss(pos_weight=pos_w)

    zt = torch.from_numpy(teacher_logits.astype(np.float32)).to(device) if teacher_logits is not None else None

    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        # Mild feature noise regularization for small-N generalization
        noise = torch.randn_like(Xt) * 0.05
        logits = model(Xt + noise)
        loss_h = bce_hard(logits, yt)
        if zt is not None:
            soft_target = torch.sigmoid(zt / kd_temp)
            loss_kd = F.binary_cross_entropy_with_logits(logits / kd_temp, soft_target) * (kd_temp ** 2)
            loss = kd_alpha * loss_h + (1.0 - kd_alpha) * loss_kd
        else:
            loss = loss_h
        loss.backward()
        opt.step()
        sched.step()
    model.eval()
    return model, scaler


def predict_mlp(model, scaler, X_va, device="cuda"):
    X_va_s = scaler.transform(X_va).astype(np.float32)
    with torch.no_grad():
        logits = model(torch.from_numpy(X_va_s).to(device))
        return torch.sigmoid(logits).cpu().numpy()


def train_tinycnn_model(X_mel_tr, y_tr, teacher_logits=None, epochs=45, lr=1.5e-3, wd=1e-2,
                        kd_alpha=0.35, kd_temp=2.0, seed=42, device="cuda"):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = TinyAudioCNN().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    Xt = torch.from_numpy(X_mel_tr.astype(np.float32)).to(device)
    yt = torch.from_numpy(y_tr.astype(np.float32)).to(device)
    pos_w = torch.tensor([(len(y_tr) - y_tr.sum()) / max(y_tr.sum(), 1.0)], device=device)
    bce_hard = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    zt = torch.from_numpy(teacher_logits.astype(np.float32)).to(device) if teacher_logits is not None else None

    bs = 32
    n = len(y_tr)
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n, device=device)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            xb = Xt[idx]
            # SpecAugment-lite: mild time roll + Gaussian noise
            if torch.rand(1).item() < 0.5:
                shift = int(torch.randint(-8, 9, (1,)).item())
                xb = torch.roll(xb, shifts=shift, dims=-1)
            xb = xb + torch.randn_like(xb) * 0.03
            opt.zero_grad()
            logits = model(xb)
            loss_h = bce_hard(logits, yt[idx])
            if zt is not None:
                soft_target = torch.sigmoid(zt[idx] / kd_temp)
                loss_kd = F.binary_cross_entropy_with_logits(logits / kd_temp, soft_target) * (kd_temp ** 2)
                loss = kd_alpha * loss_h + (1.0 - kd_alpha) * loss_kd
            else:
                loss = loss_h
            loss.backward()
            opt.step()
        sched.step()
    model.eval()
    return model


def predict_tinycnn(model, X_mel_va, device="cuda"):
    with torch.no_grad():
        probs = []
        for i in range(0, len(X_mel_va), 64):
            xb = torch.from_numpy(X_mel_va[i:i + 64].astype(np.float32)).to(device)
            probs.append(torch.sigmoid(model(xb)).cpu().numpy())
        return np.concatenate(probs)


def session_bootstrap_ci(df_sub, metric_fn, n_boot=2000, seed=42):
    rng = np.random.RandomState(seed)
    sessions = sorted(df_sub["session"].unique())
    n_s = len(sessions)
    sess_groups = {s: df_sub[df_sub["session"] == s] for s in sessions}
    vals = []
    for _ in range(n_boot):
        chosen = rng.choice(sessions, size=n_s, replace=True)
        boot_df = pd.concat([sess_groups[s] for s in chosen], ignore_index=True)
        v = metric_fn(boot_df)
        if not np.isnan(v):
            vals.append(v)
    return float(np.mean(vals)), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def calibrate_th_from_oof(y_tr, oof_scores, budget_fpr):
    fpr_c, tpr_c, ths_c = roc_curve(y_tr, oof_scores)
    valid = np.where(fpr_c <= budget_fpr)[0]
    if len(valid) > 0:
        idx = valid[tpr_c[valid] >= np.max(tpr_c[valid]) - 1e-6][0]
    else:
        idx = 0
    return float(np.clip(ths_c[idx], 1e-4, 0.9999))


def evaluate_gate_in_c3(gate_name, oof_scores_by_seed_fold, th_by_seed_fold, base_preds,
                        p_gate_compute_mw, p_silent=0.20, prior=0.05):
    """Plug any gate's 3-seed x 5-fold OOF scores & calibrated thresholds into C3 T4 vs AO-Tri."""
    p_cpu_idle_mw, p_mic_mw, p_rf_total_mw, p_cam_total_mw = 500.0, 50.0, 1536.0, 3536.0
    p_aotri_mw = p_cpu_idle_mw + p_mic_mw + p_rf_total_mw + p_cam_total_mw

    t4_rows, ao_rows = [], []
    gate_tprs, gate_fprs, gate_aucs = [], [], []

    for (sd, fold), pa_map in oof_scores_by_seed_fold.items():
        th_a = th_by_seed_fold[(sd, fold)]
        sub_b = base_preds[(base_preds["seed"] == sd) & (base_preds["fold"] == fold)].sort_values("sample_idx").reset_index(drop=True)
        pa_va = np.array([pa_map[int(i)] for i in sub_b["sample_idx"]])
        y_va = sub_b["label"].values.astype(int)
        pos_va, neg_va = (y_va == 1), (y_va == 0)

        pass_a = (pa_va >= th_a)
        gate_tprs.append(pass_a[pos_va].mean() * 100.0)
        gate_fprs.append(pass_a[neg_va].mean() * 100.0)
        gate_aucs.append(roc_auc_score(y_va, pa_va))

        pr_n = sub_b["p_rf_norm"].values
        pc_n = sub_b["p_vis_roi"].values
        pac_n = sub_b["p_ac"].values
        par_n = sub_b["p_ar_norm"].values
        pfull_n = sub_b["p_full_norm"].values
        pfull_s = sub_b["p_full_silent"].values
        pgmu_n = sub_b["p_gmu_norm"].values
        pgmu_s = sub_b["p_gmu_silent"].values
        pr_s = np.zeros_like(pr_n)
        pc_s = pc_n.copy()
        pac_s = pac_n.copy()
        par_s = np.minimum(par_n, 0.05)

        sc_n, sc_s, path_n, path_s, _, _, _, _ = compute_method_outputs(
            "T4", pa_va, pr_n, pc_n, pac_n, par_n, pfull_n, pgmu_n,
            pr_s, pc_s, pac_s, par_s, pfull_s, pgmu_s, th_a
        )
        tau_t4 = max(float(np.quantile(sc_n[neg_va], 0.99)), 1e-5)
        tau_ao = max(float(np.quantile(pfull_n[neg_va], 0.99)), 1e-5)

        for i in range(len(sub_b)):
            t4_rows.append({
                "seed": sd, "fold": fold, "sample_idx": int(sub_b.loc[i, "sample_idx"]),
                "session": str(sub_b.loc[i, "session"]), "label": int(y_va[i]),
                "pred_n": int(sc_n[i] >= tau_t4), "pred_s": int(sc_s[i] >= tau_t4),
                "path_norm": str(path_n[i]), "path_silent": str(path_s[i]),
            })
            ao_rows.append({
                "seed": sd, "fold": fold, "sample_idx": int(sub_b.loc[i, "sample_idx"]),
                "session": str(sub_b.loc[i, "session"]), "label": int(y_va[i]),
                "pred_n": int(pfull_n[i] >= tau_ao), "pred_s": int(pfull_s[i] >= tau_ao),
                "path_norm": "AlwaysOn_Tri", "path_silent": "AlwaysOn_Tri",
            })

    df_t4 = pd.DataFrame(t4_rows)
    df_ao = pd.DataFrame(ao_rows)
    pos_t4 = df_t4[df_t4["label"] == 1]
    pos_ao = df_ao[df_ao["label"] == 1]

    rn = pos_t4["pred_n"].mean() * 100.0
    rs = pos_t4["pred_s"].mean() * 100.0
    eff_t4 = (1.0 - p_silent) * rn + p_silent * rs
    eff_ao = (1.0 - p_silent) * (pos_ao["pred_n"].mean() * 100.0) + p_silent * (pos_ao["pred_s"].mean() * 100.0)

    merged_pos = pd.merge(
        pos_ao[["seed", "session", "sample_idx", "pred_n", "pred_s"]],
        pos_t4[["seed", "sample_idx", "pred_n", "pred_s"]],
        on=["seed", "sample_idx"], suffixes=("_ao", "_t4")
    )

    def diff_fn(bdf):
        if len(bdf) == 0:
            return np.nan
        e_t4 = (1.0 - p_silent) * bdf["pred_n_t4"].mean() + p_silent * bdf["pred_s_t4"].mean()
        e_ao = (1.0 - p_silent) * bdf["pred_n_ao"].mean() + p_silent * bdf["pred_s_ao"].mean()
        return (e_t4 - e_ao) * 100.0

    pt_d = diff_fn(merged_pos)
    _, lo, hi = session_bootstrap_ci(merged_pos, diff_fn)
    ci_crosses_zero = (lo <= 0.0 <= hi)

    pw_t4 = compute_method_power_new_model(
        df_t4, p_cpu_idle_mw, p_mic_mw, p_gate_compute_mw,
        p_rf_total_mw, p_cam_total_mw, p_silent=p_silent, prior=prior
    )
    saving_pct = (1.0 - pw_t4 / p_aotri_mw) * 100.0

    return {
        "gate": gate_name,
        "gate_auroc": round(float(np.mean(gate_aucs)), 4),
        "gate_tpr_pct": round(float(np.mean(gate_tprs)), 2),
        "gate_fpr_pct": round(float(np.mean(gate_fprs)), 2),
        "norm_rec_pct": round(rn, 2),
        "sil_rec_pct": round(rs, 2),
        "eff_rec_pct": round(eff_t4, 2),
        "ao_tri_eff_rec_pct": round(eff_ao, 2),
        "delta_t4_minus_ao_pp": round(pt_d, 2),
        "ci_lo_pp": round(lo, 2),
        "ci_hi_pp": round(hi, 2),
        "ci_crosses_0": bool(ci_crosses_zero),
        "power_mw": round(pw_t4, 1),
        "saving_pct": round(saving_pct, 1),
        "p_gate_compute_mw": round(p_gate_compute_mw, 2),
    }


def benchmark_single_thread_cpu(all_samples):
    """Benchmark 1-thread CPU latency & compute power for all candidate deployable gates."""
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)

    w1 = load_waveform_16k_sf(all_samples[0]["audio_path"], target_len=160000)[:16000]
    w10 = load_waveform_16k_sf(all_samples[0]["audio_path"], target_len=160000)

    mlp = LightweightMLP(896, 64).eval()
    cnn = TinyAudioCNN().eval()
    gbdt = HistGradientBoostingClassifier(max_depth=3, max_iter=100, random_state=42)
    gbdt.fit(np.random.randn(40, 896), np.array([0, 1] * 20))
    lr_clf = make_pipeline(StandardScaler(), LogisticRegression())
    lr_clf.fit(np.random.randn(40, 896), np.array([0, 1] * 20))

    # Warmup
    _ = extract_896d_from_wave(w1)
    _ = extract_logmel_cnn(w1, target_t=64)

    def time_fn(fn, n=25):
        ts = []
        for _ in range(n):
            t0 = time.perf_counter()
            fn()
            ts.append((time.perf_counter() - t0) * 1000.0)
        return float(np.mean(ts))

    t_lr_1s = time_fn(lambda: lr_clf.predict_proba(extract_896d_from_wave(w1).reshape(1, -1)))
    t_mlp_1s = time_fn(lambda: mlp(torch.from_numpy(extract_896d_from_wave(w1)).unsqueeze(0)))
    t_gbdt_1s = time_fn(lambda: gbdt.predict_proba(extract_896d_from_wave(w1).reshape(1, -1)))
    t_cnn_1s = time_fn(lambda: cnn(torch.from_numpy(extract_logmel_cnn(w1, target_t=64)).unsqueeze(0)))
    t_cnn_10s = time_fn(lambda: cnn(torch.from_numpy(extract_logmel_cnn(w10, target_t=128)).unsqueeze(0)))

    torch.set_num_threads(prev_threads)

    p_cpu = 2400.0
    bench = {
        "896D-LogReg": {"params": 897, "lat_ms": round(t_lr_1s, 2), "p_gate_mw": round(p_cpu * t_lr_1s / 1000.0, 2)},
        "896D-MLP": {"params": sum(p.numel() for p in mlp.parameters()), "lat_ms": round(t_mlp_1s, 2), "p_gate_mw": round(p_cpu * t_mlp_1s / 1000.0, 2)},
        "896D-GBDT": {"params": 1500, "lat_ms": round(t_gbdt_1s, 2), "p_gate_mw": round(p_cpu * t_gbdt_1s / 1000.0, 2)},
        "TinyCNN-1s": {"params": sum(p.numel() for p in cnn.parameters()), "lat_ms": round(t_cnn_1s, 2), "p_gate_mw": round(p_cpu * t_cnn_1s / 1000.0, 2)},
        "TinyCNN-10s": {"params": sum(p.numel() for p in cnn.parameters()), "lat_ms": round(t_cnn_10s, 2), "p_gate_mw": round(p_cpu * t_cnn_10s / 1000.0, 2)},
    }
    return bench


def run_temporal_persistence_and_fahr(win_probs_oof, y_all):
    """
    Priority 1 Item 1 (Temporal Aggregation) + Priority 2 Item 5 (False Alarms per Hour):
    Evaluate 1s window-level persistence rules (1-of-1, 2-of-3, 3-of-5, Mean-3s, Max-3s)
    on all 277 clips (each 10 x 1s windows).
    """
    # win_probs_oof: (277, 10) out-of-fold 1s probabilities
    pos_mask = (y_all == 1)
    neg_mask = (y_all == 0)

    def eval_rule(name, score_fn, target_win_fprs=[0.35, 0.20, 0.10, 0.05, 0.01]):
        rows = []
        # Compute window-level or clip-level persistence scores
        if name.startswith("k-of-n:"):
            k_req, n_win = [int(x) for x in name.split(":")[1].split("/")]
            # Sweep base 1s threshold to hit target persistence FPR
            neg_w = win_probs_oof[neg_mask]  # (N_neg, 10)
            pos_w = win_probs_oof[pos_mask]  # (N_pos, 10)
            ths = np.quantile(neg_w.ravel(), np.linspace(0.50, 0.995, 100))
            for tfpr in target_win_fprs:
                best = None
                for th in ths:
                    # Sliding window of length n_win along the 10s clip
                    neg_hits = np.array([
                        [(row[j:j + n_win] >= th).sum() >= k_req for j in range(10 - n_win + 1)]
                        for row in neg_w
                    ])
                    pos_hits = np.array([
                        [(row[j:j + n_win] >= th).sum() >= k_req for j in range(10 - n_win + 1)]
                        for row in pos_w
                    ])
                    win_fpr = neg_hits.mean()
                    win_tpr = pos_hits.mean()
                    clip_tpr = pos_hits.any(axis=1).mean()
                    clip_fpr = neg_hits.any(axis=1).mean()
                    if win_fpr <= tfpr + 1e-6:
                        if best is None or (win_tpr * 100.0) > best["win_tpr_pct"]:
                            best = {
                                "rule": name, "target_fpr_pct": round(tfpr * 100, 1),
                                "win_tpr_pct": round(win_tpr * 100, 2),
                                "win_fpr_pct": round(win_fpr * 100, 2),
                                "clip_any_tpr_pct": round(clip_tpr * 100, 2),
                                "clip_any_fpr_pct": round(clip_fpr * 100, 2),
                                "gate_wakeups_per_hr": round(win_fpr * 3600.0, 1),
                                # With T4 backend 1% system FPR among awakened windows:
                                "sys_fa_per_hr_est": round(win_fpr * 0.01 * 3600.0, 2),
                            }
                if best is not None:
                    rows.append(best)
        else:
            neg_s = score_fn(win_probs_oof[neg_mask])
            pos_s = score_fn(win_probs_oof[pos_mask])
            for tfpr in target_win_fprs:
                th = float(np.quantile(neg_s.ravel(), 1.0 - tfpr))
                win_fpr = float((neg_s >= th).mean())
                win_tpr = float((pos_s >= th).mean())
                clip_tpr = float((pos_s >= th).any(axis=1).mean())
                clip_fpr = float((neg_s >= th).any(axis=1).mean())
                rows.append({
                    "rule": name, "target_fpr_pct": round(tfpr * 100, 1),
                    "win_tpr_pct": round(win_tpr * 100, 2),
                    "win_fpr_pct": round(win_fpr * 100, 2),
                    "clip_any_tpr_pct": round(clip_tpr * 100, 2),
                    "clip_any_fpr_pct": round(clip_fpr * 100, 2),
                    "gate_wakeups_per_hr": round(win_fpr * 3600.0, 1),
                    "sys_fa_per_hr_est": round(win_fpr * 0.01 * 3600.0, 2),
                })
        return rows

    def sliding_mean(arr, w):
        return np.stack([arr[:, j:j + w].mean(axis=1) for j in range(10 - w + 1)], axis=1)

    def sliding_max(arr, w):
        return np.stack([arr[:, j:j + w].max(axis=1) for j in range(10 - w + 1)], axis=1)

    all_rows = []
    all_rows += eval_rule("Single 1s (1/1)", lambda a: a)
    all_rows += eval_rule("Mean-3s", lambda a: sliding_mean(a, 3))
    all_rows += eval_rule("Max-3s", lambda a: sliding_max(a, 3))
    all_rows += eval_rule("Mean-5s", lambda a: sliding_mean(a, 5))
    all_rows += eval_rule("k-of-n:2/3", None)
    all_rows += eval_rule("k-of-n:3/5", None)
    return pd.DataFrame(all_rows)


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_dir = os.environ.get("TRIDENT_DATASET_DIR", os.path.join(parent_dir, "Dataset"))
    all_samples = get_ordered_all_samples(base_dir)
    y_all = np.array([int(s["label"]) for s in all_samples], dtype=int)
    groups_all = np.array([str(s["group"]) for s in all_samples])

    # Load ledger backend and assert exact alignment
    df_ast = pd.read_csv(os.path.join(RESULTS_DIR, "master_predictions_ledger.csv"))
    backend_cols = [
        "seed", "fold", "sample_idx", "session", "label",
        "p_ast", "p_rf_norm", "p_vis_roi", "p_ac", "p_ar_norm",
        "p_full_norm", "p_full_silent", "p_gmu_norm", "p_gmu_silent"
    ]
    base_preds = df_ast[df_ast["method"] == "T4"][backend_cols].copy()

    # Verify sample_idx alignment against ledger
    check_df = base_preds[base_preds["seed"] == 42].sort_values("sample_idx")
    for _, row in check_df.iterrows():
        i = int(row["sample_idx"])
        assert all_samples[i]["group"] == row["session"], f"Mismatch at {i}: {all_samples[i]['group']} vs {row['session']}"
        assert int(all_samples[i]["label"]) == int(row["label"]), f"Label mismatch at {i}"
    print("✅ Verified 100% 1-to-1 sample_idx/session/label alignment with master_predictions_ledger.csv!", flush=True)

    X_ast_10s, X_896_10s, X_896_win1s, X_mel_10s, X_mel_win1s = extract_or_load_features(all_samples, device)

    print("\n⏱️ Benchmarking single-thread CPU latency of all candidate gates...", flush=True)
    cpu_bench = benchmark_single_thread_cpu(all_samples)
    with open(os.path.join(RESULTS_DIR, "p1_improved_gates_cpu_benchmark.json"), "w") as f:
        json.dump(cpu_bench, f, indent=2)
    print(json.dumps(cpu_bench, indent=2), flush=True)

    # Run strict 3-seed x 5-fold StratifiedGroupKFold for all candidate gates
    seeds = [42, 1024, 2026]
    budget_fpr = 0.35

    gate_names = [
        "896D-LogReg (Baseline)",
        "896D-MLP (No KD)",
        "896D-GBDT",
        "KD-896D-GBDT (AST->GBDT)",
        "KD-896D-MLP (AST->MLP)",
        "TinyCNN-10s (No KD)",
        "KD-TinyCNN-10s (AST->CNN)",
        "Win1s-KD-MLP (Single 1s)",
        "Win1s-KD-MLP + Mean-3s",
        "Win1s-KD-MLP + Mean-10s",
        "Win1s-KD-MLP + 2-of-3",
        "KD-Fusion (MLP+TinyCNN)",
    ]
    oof_store = {g: {} for g in gate_names}
    th_store = {g: {} for g in gate_names}
    win1s_kd_oof_seed42 = np.zeros((len(all_samples), 10), dtype=np.float32)

    sgkf = StratifiedGroupKFold(n_splits=5)
    splits = list(sgkf.split(np.arange(len(all_samples)), y_all, groups_all))

    for sd in seeds:
        print(f"\n🚀 Training & evaluating all candidate gates for Seed {sd}...", flush=True)
        for fold_idx, (tr_idx, va_idx) in enumerate(splits):
            fold_num = fold_idx + 1
            y_tr, g_tr = y_all[tr_idx], groups_all[tr_idx]
            inner = StratifiedGroupKFold(n_splits=4)
            inner_splits = list(inner.split(tr_idx, y_tr, g_tr))

            # Leak-free AST teacher logits strictly on tr_idx
            teacher_tr = compute_leak_free_teacher_logits(X_ast_10s[tr_idx], y_tr, g_tr)

            # ---- 1. 896D-LogReg (Baseline) ----
            oof_lr = np.zeros(len(tr_idx))
            for itr, iva in inner_splits:
                clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=sd))
                clf.fit(X_896_10s[tr_idx][itr], y_tr[itr])
                oof_lr[iva] = clf.predict_proba(X_896_10s[tr_idx][iva])[:, 1]
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=sd))
            clf.fit(X_896_10s[tr_idx], y_tr)
            p_va_lr = clf.predict_proba(X_896_10s[va_idx])[:, 1]
            oof_store["896D-LogReg (Baseline)"][(sd, fold_num)] = {int(i): float(p) for i, p in zip(va_idx, p_va_lr)}
            th_store["896D-LogReg (Baseline)"][(sd, fold_num)] = calibrate_th_from_oof(y_tr, oof_lr, budget_fpr)

            # ---- 2. 896D-MLP (No KD) ----
            oof_mlp = np.zeros(len(tr_idx))
            for itr, iva in inner_splits:
                m_i, sc_i = train_mlp_model(X_896_10s[tr_idx][itr], y_tr[itr], None, seed=sd, device=device)
                oof_mlp[iva] = predict_mlp(m_i, sc_i, X_896_10s[tr_idx][iva], device=device)
            m_f, sc_f = train_mlp_model(X_896_10s[tr_idx], y_tr, None, seed=sd, device=device)
            p_va_mlp = predict_mlp(m_f, sc_f, X_896_10s[va_idx], device=device)
            oof_store["896D-MLP (No KD)"][(sd, fold_num)] = {int(i): float(p) for i, p in zip(va_idx, p_va_mlp)}
            th_store["896D-MLP (No KD)"][(sd, fold_num)] = calibrate_th_from_oof(y_tr, oof_mlp, budget_fpr)

            # ---- 3. 896D-GBDT ----
            oof_gbdt = np.zeros(len(tr_idx))
            for itr, iva in inner_splits:
                clf = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=100, l2_regularization=1.0, random_state=sd)
                clf.fit(X_896_10s[tr_idx][itr], y_tr[itr])
                oof_gbdt[iva] = clf.predict_proba(X_896_10s[tr_idx][iva])[:, 1]
            clf = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=100, l2_regularization=1.0, random_state=sd)
            clf.fit(X_896_10s[tr_idx], y_tr)
            p_va_gbdt = clf.predict_proba(X_896_10s[va_idx])[:, 1]
            oof_store["896D-GBDT"][(sd, fold_num)] = {int(i): float(p) for i, p in zip(va_idx, p_va_gbdt)}
            th_store["896D-GBDT"][(sd, fold_num)] = calibrate_th_from_oof(y_tr, oof_gbdt, budget_fpr)

            # ---- 3b. KD-896D-GBDT (AST Teacher soft logits -> GBDT Regressor) ----
            oof_kd_gbdt = np.zeros(len(tr_idx))
            soft_y_tr = 0.35 * y_tr + 0.65 * (1.0 / (1.0 + np.exp(-teacher_tr / 2.0)))
            for itr, iva in inner_splits:
                reg = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=100, l2_regularization=1.0, random_state=sd)
                reg.fit(X_896_10s[tr_idx][itr], soft_y_tr[itr])
                oof_kd_gbdt[iva] = np.clip(reg.predict(X_896_10s[tr_idx][iva]), 0.0, 1.0)
            reg = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=100, l2_regularization=1.0, random_state=sd)
            reg.fit(X_896_10s[tr_idx], soft_y_tr)
            p_va_kd_gbdt = np.clip(reg.predict(X_896_10s[va_idx]), 0.0, 1.0)
            oof_store["KD-896D-GBDT (AST->GBDT)"][(sd, fold_num)] = {int(i): float(p) for i, p in zip(va_idx, p_va_kd_gbdt)}
            th_store["KD-896D-GBDT (AST->GBDT)"][(sd, fold_num)] = calibrate_th_from_oof(y_tr, oof_kd_gbdt, budget_fpr)

            # ---- 4. KD-896D-MLP (AST -> MLP) ----
            oof_kd_mlp = np.zeros(len(tr_idx))
            for itr, iva in inner_splits:
                m_i, sc_i = train_mlp_model(X_896_10s[tr_idx][itr], y_tr[itr], teacher_tr[itr], seed=sd, device=device)
                oof_kd_mlp[iva] = predict_mlp(m_i, sc_i, X_896_10s[tr_idx][iva], device=device)
            m_f, sc_f = train_mlp_model(X_896_10s[tr_idx], y_tr, teacher_tr, seed=sd, device=device)
            p_va_kd_mlp = predict_mlp(m_f, sc_f, X_896_10s[va_idx], device=device)
            oof_store["KD-896D-MLP (AST->MLP)"][(sd, fold_num)] = {int(i): float(p) for i, p in zip(va_idx, p_va_kd_mlp)}
            th_store["KD-896D-MLP (AST->MLP)"][(sd, fold_num)] = calibrate_th_from_oof(y_tr, oof_kd_mlp, budget_fpr)

            # ---- 5. TinyCNN-10s (No KD) ----
            oof_cnn = np.zeros(len(tr_idx))
            for itr, iva in inner_splits:
                c_i = train_tinycnn_model(X_mel_10s[tr_idx][itr], y_tr[itr], None, seed=sd, device=device)
                oof_cnn[iva] = predict_tinycnn(c_i, X_mel_10s[tr_idx][iva], device=device)
            c_f = train_tinycnn_model(X_mel_10s[tr_idx], y_tr, None, seed=sd, device=device)
            p_va_cnn = predict_tinycnn(c_f, X_mel_10s[va_idx], device=device)
            oof_store["TinyCNN-10s (No KD)"][(sd, fold_num)] = {int(i): float(p) for i, p in zip(va_idx, p_va_cnn)}
            th_store["TinyCNN-10s (No KD)"][(sd, fold_num)] = calibrate_th_from_oof(y_tr, oof_cnn, budget_fpr)

            # ---- 6. KD-TinyCNN-10s (AST -> CNN) ----
            oof_kd_cnn = np.zeros(len(tr_idx))
            for itr, iva in inner_splits:
                c_i = train_tinycnn_model(X_mel_10s[tr_idx][itr], y_tr[itr], teacher_tr[itr], seed=sd, device=device)
                oof_kd_cnn[iva] = predict_tinycnn(c_i, X_mel_10s[tr_idx][iva], device=device)
            c_f = train_tinycnn_model(X_mel_10s[tr_idx], y_tr, teacher_tr, seed=sd, device=device)
            p_va_kd_cnn = predict_tinycnn(c_f, X_mel_10s[va_idx], device=device)
            oof_store["KD-TinyCNN-10s (AST->CNN)"][(sd, fold_num)] = {int(i): float(p) for i, p in zip(va_idx, p_va_kd_cnn)}
            th_store["KD-TinyCNN-10s (AST->CNN)"][(sd, fold_num)] = calibrate_th_from_oof(y_tr, oof_kd_cnn, budget_fpr)

            # ---- 7-10. Window-level (1s) KD-MLP + Temporal Aggregation ----
            oof_win_tr = np.zeros((len(tr_idx), 10), dtype=np.float32)
            for itr, iva in inner_splits:
                Xw_itr = X_896_win1s[tr_idx][itr].reshape(-1, 896)
                yw_itr = np.repeat(y_tr[itr], 10)
                tw_itr = np.repeat(teacher_tr[itr], 10)
                mw_i, scw_i = train_mlp_model(Xw_itr, yw_itr, tw_itr, epochs=60, seed=sd, device=device)
                Xw_iva = X_896_win1s[tr_idx][iva].reshape(-1, 896)
                oof_win_tr[iva] = predict_mlp(mw_i, scw_i, Xw_iva, device=device).reshape(-1, 10)

            Xw_tr = X_896_win1s[tr_idx].reshape(-1, 896)
            yw_tr = np.repeat(y_tr, 10)
            tw_tr = np.repeat(teacher_tr, 10)
            mw_f, scw_f = train_mlp_model(Xw_tr, yw_tr, tw_tr, epochs=60, seed=sd, device=device)
            p_va_win = predict_mlp(mw_f, scw_f, X_896_win1s[va_idx].reshape(-1, 896), device=device).reshape(-1, 10)
            if sd == 42:
                win1s_kd_oof_seed42[va_idx] = p_va_win

            # 7) Single 1s window (first 1s window)
            oof_store["Win1s-KD-MLP (Single 1s)"][(sd, fold_num)] = {int(i): float(p) for i, p in zip(va_idx, p_va_win[:, 0])}
            th_store["Win1s-KD-MLP (Single 1s)"][(sd, fold_num)] = calibrate_th_from_oof(y_tr, oof_win_tr[:, 0], budget_fpr)

            # 8) Mean-3s (first 3 consecutive 1s windows)
            oof_m3 = oof_win_tr[:, :3].mean(axis=1)
            va_m3 = p_va_win[:, :3].mean(axis=1)
            oof_store["Win1s-KD-MLP + Mean-3s"][(sd, fold_num)] = {int(i): float(p) for i, p in zip(va_idx, va_m3)}
            th_store["Win1s-KD-MLP + Mean-3s"][(sd, fold_num)] = calibrate_th_from_oof(y_tr, oof_m3, budget_fpr)

            # 9) Mean-10s (all 10 consecutive 1s windows)
            oof_m10 = oof_win_tr.mean(axis=1)
            va_m10 = p_va_win.mean(axis=1)
            oof_store["Win1s-KD-MLP + Mean-10s"][(sd, fold_num)] = {int(i): float(p) for i, p in zip(va_idx, va_m10)}
            th_store["Win1s-KD-MLP + Mean-10s"][(sd, fold_num)] = calibrate_th_from_oof(y_tr, oof_m10, budget_fpr)

            # 10) 2-of-3 persistence (equivalent to 2nd largest score among 3 consecutive windows >= th!)
            oof_2of3 = np.sort(oof_win_tr[:, :3], axis=1)[:, 1]
            va_2of3 = np.sort(p_va_win[:, :3], axis=1)[:, 1]
            oof_store["Win1s-KD-MLP + 2-of-3"][(sd, fold_num)] = {int(i): float(p) for i, p in zip(va_idx, va_2of3)}
            th_store["Win1s-KD-MLP + 2-of-3"][(sd, fold_num)] = calibrate_th_from_oof(y_tr, oof_2of3, budget_fpr)

            # 11) KD-Fusion (0.5 * KD-896D-MLP + 0.5 * KD-TinyCNN-10s)
            oof_fus = 0.5 * oof_kd_mlp + 0.5 * oof_kd_cnn
            va_fus = 0.5 * p_va_kd_mlp + 0.5 * p_va_kd_cnn
            oof_store["KD-Fusion (MLP+TinyCNN)"][(sd, fold_num)] = {int(i): float(p) for i, p in zip(va_idx, va_fus)}
            th_store["KD-Fusion (MLP+TinyCNN)"][(sd, fold_num)] = calibrate_th_from_oof(y_tr, oof_fus, budget_fpr)

    # Map each gate to its measured single-thread CPU compute power
    p_map = {
        "896D-LogReg (Baseline)": cpu_bench["896D-LogReg"]["p_gate_mw"],
        "896D-MLP (No KD)": cpu_bench["896D-MLP"]["p_gate_mw"],
        "896D-GBDT": cpu_bench["896D-GBDT"]["p_gate_mw"],
        "KD-896D-GBDT (AST->GBDT)": cpu_bench["896D-GBDT"]["p_gate_mw"],
        "KD-896D-MLP (AST->MLP)": cpu_bench["896D-MLP"]["p_gate_mw"],
        "TinyCNN-10s (No KD)": cpu_bench["TinyCNN-10s"]["p_gate_mw"],
        "KD-TinyCNN-10s (AST->CNN)": cpu_bench["TinyCNN-10s"]["p_gate_mw"],
        "Win1s-KD-MLP (Single 1s)": cpu_bench["896D-MLP"]["p_gate_mw"],
        "Win1s-KD-MLP + Mean-3s": cpu_bench["896D-MLP"]["p_gate_mw"],
        "Win1s-KD-MLP + Mean-10s": cpu_bench["896D-MLP"]["p_gate_mw"],
        "Win1s-KD-MLP + 2-of-3": cpu_bench["896D-MLP"]["p_gate_mw"],
        "KD-Fusion (MLP+TinyCNN)": cpu_bench["896D-MLP"]["p_gate_mw"] + cpu_bench["TinyCNN-10s"]["p_gate_mw"],
    }

    print("\n" + "=" * 145)
    print("🏆 P1-1 RESULTS: Deployable Audio Gate Comparison under C3 T4 (Budget FPR <= 35%, 3 Seeds x 5 Folds, Paired 31-Session 95% CI vs AO-Tri)")
    print("=" * 145)
    summary_rows = []
    for g in gate_names:
        res = evaluate_gate_in_c3(g, oof_store[g], th_store[g], base_preds, p_map[g])
        summary_rows.append(res)
        ci_str = f"{res['delta_t4_minus_ao_pp']:+5.2f}% [{res['ci_lo_pp']:+5.2f}, {res['ci_hi_pp']:+5.2f}] {'✅0-in-CI' if res['ci_crosses_0'] else ''}"
        print(f"{g:<28} | AUROC={res['gate_auroc']:.4f} | TPR={res['gate_tpr_pct']:5.1f}% FPR={res['gate_fpr_pct']:4.1f}% | "
              f"EffRec={res['eff_rec_pct']:5.2f}% | Δ(T4-AO)={ci_str:<28} | P={res['power_mw']:6.1f}mW (Sav {res['saving_pct']:4.1f}%)")

    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(os.path.join(RESULTS_DIR, "p1_improved_gates_summary.csv"), index=False)

    # Save best deployable gate OOF scores for updated Pareto curve & noise stress test
    best_row = df_sum.sort_values(["eff_rec_pct", "saving_pct"], ascending=[False, False]).iloc[0]
    best_gate = best_row["gate"]
    print(f"\n🌟 Best Deployable Gate: {best_gate} -> EffRec = {best_row['eff_rec_pct']:.2f}%, Δ(T4-AO) = {best_row['delta_t4_minus_ao_pp']:+.2f}% [{best_row['ci_lo_pp']:+.2f}, {best_row['ci_hi_pp']:+.2f}], Saving = {best_row['saving_pct']:.1f}%", flush=True)

    # Save per-sample OOF scores of top gates for Pareto overlay
    oof_export_rows = []
    for sd in seeds:
        for fold_num in range(1, 6):
            for idx in oof_store["896D-LogReg (Baseline)"][(sd, fold_num)].keys():
                row = {"seed": sd, "fold": fold_num, "sample_idx": idx}
                for g in ["896D-GBDT", "KD-896D-GBDT (AST->GBDT)", "KD-896D-MLP (AST->MLP)", "KD-TinyCNN-10s (AST->CNN)", "Win1s-KD-MLP + Mean-10s"]:
                    row[g] = oof_store[g][(sd, fold_num)][idx]
                oof_export_rows.append(row)
    pd.DataFrame(oof_export_rows).to_csv(os.path.join(RESULTS_DIR, "p1_improved_gates_oof.csv"), index=False)

    # Priority 2 Item 5: Temporal Persistence & False Alarms per Hour (FA/hr)
    print("\n" + "=" * 125)
    print("⏱️ P2-5: Window-Level Temporal Persistence (k-of-n / Moving Avg) & False Alarms per Hour (FA/hr)")
    print("=" * 125)
    df_fahr = run_temporal_persistence_and_fahr(win1s_kd_oof_seed42, y_all)
    df_fahr.to_csv(os.path.join(RESULTS_DIR, "p2_temporal_persistence_fahr.csv"), index=False)
    print(df_fahr.to_string(index=False))

    print(f"\n✅ Completed P1-1 & P2-5 in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
