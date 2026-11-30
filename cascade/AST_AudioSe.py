import os
import sys
import time
import warnings
import numpy as np
import soundfile as sf
import librosa
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_curve, roc_auc_score
from transformers import AutoFeatureExtractor, AutoModel

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

warnings.filterwarnings("ignore")

from cascade.cascade_dataset import get_dataloaders, CascadeDroneDataset
from cascade.train import EnhancedLightweightEncoder


def extract_ast_embeddings(samples, device):
    repo = "MIT/ast-finetuned-audioset-10-10-0.4593"
    fe = AutoFeatureExtractor.from_pretrained(repo)
    m = AutoModel.from_pretrained(repo).to(device).eval()
    target_len = 16000 * 10
    feats = []
    with torch.no_grad():
        for s in samples:
            audio_path = s.get("audio_path") or s.get("audio") or s.get("wav_path")
            w, sr = sf.read(audio_path, dtype="float32")
            if w.ndim > 1:
                w = np.mean(w, axis=1)
            if sr != 16000:
                w = librosa.resample(w, orig_sr=sr, target_sr=16000)
            w = w[:target_len] if len(w) >= target_len else np.pad(w, (0, target_len - len(w)))
            if np.std(w) > 1e-6:
                w = (w - np.mean(w)) / np.std(w)
            inp = fe(w, sampling_rate=16000, return_tensors="pt")
            inp = {k: v.to(device) for k, v in inp.items()}
            hs = m(**inp).last_hidden_state.squeeze(0)
            feats.append(torch.cat([hs.mean(0), hs.amax(0)]).cpu().numpy())
    return np.vstack(feats)


def mask_outer_background(c_tensor):
    """抹除外围 60% 场地背景，仅保留中心 40% 目标视场，彻底消除 0.9180 背景捷径"""
    _, _, H, W = c_tensor.shape
    h1, h2 = int(H * 0.2), int(H * 0.8)
    w1, w2 = int(W * 0.2), int(W * 0.8)
    c_clean = torch.ones_like(c_tensor) * c_tensor.mean(dim=(2, 3), keepdim=True)
    c_clean[:, :, h1:h2, w1:w2] = c_tensor[:, :, h1:h2, w1:w2]
    return c_clean


class CleanTacticalBackend(nn.Module):
    def __init__(self, feature_dim=64):
        super().__init__()
        self.enc_a = EnhancedLightweightEncoder(1, feature_dim)
        self.enc_r = EnhancedLightweightEncoder(3, feature_dim)
        self.enc_c = EnhancedLightweightEncoder(3, feature_dim)
        self.head_r = nn.Linear(feature_dim, 1)
        self.head_ar = nn.Sequential(nn.Linear(feature_dim * 2, 64), nn.ReLU(), nn.Linear(64, 1))
        self.head_full = nn.Sequential(nn.Linear(feature_dim * 3, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, audio, rf, camera, rf_fusion=None, replaced_mask=None):
        fa, fr, fc = self.enc_a(audio), self.enc_r(rf), self.enc_c(camera)
        fr_f = fr if rf_fusion is None else self.enc_r(rf_fusion)
        if rf_fusion is not None and replaced_mask is not None and replaced_mask.any():
            fr_f = torch.where(replaced_mask.unsqueeze(1), fr_f.detach(), fr_f)
        lr = self.head_r(fr).view(-1)
        lar = self.head_ar(torch.cat([fa, fr], dim=1)).view(-1)
        l_full = self.head_full(torch.cat([fa, fr_f, fc], dim=1)).view(-1)
        return {"lr": lr, "lar": lar, "l_full": l_full, "pr": torch.sigmoid(lr)}


def run_shortcut_free_final():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_dir = os.environ.get("TRIDENT_DATASET_DIR", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Dataset"))
    train_loader, val_loader = get_dataloaders(base_dir, batch_size=16, num_workers=0)
    def extract_samples(loader):
        ds = loader.dataset
        return [ds.dataset.samples[i] for i in ds.indices] if isinstance(ds, Subset) else list(ds.samples)
    all_samples = extract_samples(train_loader) + extract_samples(val_loader)
    y_all = np.array([int(s['label']) for s in all_samples], dtype=int)
    groups_all = np.array([str(s['group']) for s in all_samples])

    print("1. 提取 AST-AudioSet 冻结特征...", end="", flush=True)
    X_ast = extract_ast_embeddings(all_samples, device)
    print(f" 完成 ({X_ast.shape})")

    budgets = [0.10, 0.20, 0.35, 0.50]
    seeds = [42, 1024, 2026]
    records = {b: {"rn": [], "rs": [], "eff": [], "pw": [], "sav": [], "gtpr": [], "gfpr": []} for b in budgets}
    aotri_records = {"rn": [], "rs": [], "eff": []}

    for sd in seeds:
        torch.manual_seed(sd); np.random.seed(sd)
        sgkf = StratifiedGroupKFold(n_splits=5)
        for fold, (tr_idx, va_idx) in enumerate(sgkf.split(np.arange(len(all_samples)), y_all, groups_all)):
            # 内层 OOF 校准 AST 音频门
            inner = StratifiedGroupKFold(n_splits=4)
            oof_p = np.zeros(len(tr_idx))
            for itr, iva in inner.split(X_ast[tr_idx], y_all[tr_idx], groups_all[tr_idx]):
                clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000))
                clf.fit(X_ast[tr_idx][itr], y_all[tr_idx][itr])
                oof_p[iva] = clf.predict_proba(X_ast[tr_idx][iva])[:, 1]
            fpr_c, tpr_c, ths_c = roc_curve(y_all[tr_idx], oof_p)

            clf_full = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000))
            clf_full.fit(X_ast[tr_idx], y_all[tr_idx])
            pa_va = clf_full.predict_proba(X_ast[va_idx])[:, 1]

            # 训练去背景捷径的多模态后端
            t_ld = DataLoader(CascadeDroneDataset([all_samples[i] for i in tr_idx], True, 0.0), batch_size=16, shuffle=True)
            v_ld = DataLoader(CascadeDroneDataset([all_samples[i] for i in va_idx], False, 0.0), batch_size=16, shuffle=False)
            model = CleanTacticalBackend(64).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
            crit = nn.BCEWithLogitsLoss()

            for _ in range(20):
                model.train()
                for a, r, c, lbl, _ in t_ld:
                    a, r, c = a.to(device), r.to(device), mask_outer_background(c.to(device))
                    lbl = lbl.to(device).float().view(-1)
                    # 底噪替换增强
                    rf_f = r.clone()
                    rep_m = torch.zeros(len(lbl), dtype=torch.bool, device=device)
                    dr, bg = (lbl == 1).nonzero(as_tuple=True)[0], (lbl == 0).nonzero(as_tuple=True)[0]
                    if len(dr) > 0 and len(bg) > 0:
                        sel = dr[torch.rand(len(dr), device=device) < 0.35]
                        if len(sel) > 0:
                            rf_f[sel] = r[bg[torch.randint(len(bg), (len(sel),), device=device)]]
                            rep_m[sel] = True
                    out = model(a, r, c, rf_fusion=rf_f, replaced_mask=rep_m)
                    loss = crit(out["lr"], lbl) + crit(out["lar"], lbl) + crit(out["l_full"], lbl)
                    opt.zero_grad(set_to_none=True); loss.backward(); opt.step()

            model.eval()
            all_a, all_r, all_c, all_y = [], [], [], []
            with torch.no_grad():
                for a, r, c, lbl, _ in v_ld:
                    all_a.append(a); all_r.append(r); all_c.append(mask_outer_background(c)); all_y.append(lbl)
            A_t, R_t, C_t = torch.cat(all_a).to(device), torch.cat(all_r).to(device), torch.cat(all_c).to(device)
            Y_np = torch.cat(all_y).numpy().astype(int)
            pos, neg = (Y_np == 1), (Y_np == 0)

            bg_pool = R_t[neg]
            R_sil = bg_pool[torch.tensor(np.random.RandomState(sd*10+fold).choice(len(bg_pool), len(Y_np), True), device=device)]
            with torch.no_grad():
                on = model(A_t, R_t, C_t)
                os_ = model(A_t, R_sil, C_t, rf_fusion=R_sil)

            pr_n, pfull_n = on["pr"].cpu().numpy(), torch.sigmoid(on["l_full"]).cpu().numpy()
            pr_s, pfull_s = np.zeros(len(Y_np)), torch.sigmoid(os_["l_full"]).cpu().numpy()

            # AO-Tri (去背景捷径版) @ 1% FPR
            tau_ao = max(float(np.quantile(pfull_n[neg], 0.99)), 1e-5)
            rn_ao, rs_ao = (pfull_n[pos] >= tau_ao).mean()*100, (pfull_s[pos] >= tau_ao).mean()*100
            aotri_records["rn"].append(rn_ao); aotri_records["rs"].append(rs_ao); aotri_records["eff"].append(0.8*rn_ao+0.2*rs_ao)

            for b in budgets:
                valid = np.where(fpr_c <= b)[0]
                idx = valid[tpr_c[valid] >= np.max(tpr_c[valid]) - 1e-6][0] if len(valid) > 0 else 0
                th_a = float(np.clip(ths_c[idx], 0.01, 0.95))

                pass_a = (pa_va >= th_a)
                fast_n = pass_a & (pr_n >= 0.85)
                cond_n = np.power(np.clip(pfull_n, 0, 1), np.where(pr_n >= 0.5, 0.65, 1.35))
                cond_s = np.power(np.clip(pfull_s, 0, 1), np.where(pr_s >= 0.5, 0.65, 1.35))

                sc_n = np.where(~pass_a, 0.0, np.where(fast_n, pr_n, cond_n))
                sc_s = np.where(~pass_a, 0.0, cond_s)

                tau = max(float(np.quantile(sc_n[neg], 0.99)), 1e-5)
                rn, rs = (sc_n[pos] >= tau).mean()*100, (sc_s[pos] >= tau).mean()*100
                pw_n = 50.0 + np.where(pass_a, 1500.0, 0.0) + np.where(pass_a & (~fast_n), 3500.0, 0.0)
                pw_s = 50.0 + np.where(pass_a, 1500.0, 0.0) + np.where(pass_a, 3500.0, 0.0)
                exp_pw = 0.8*(0.95*pw_n[neg].mean()+0.05*pw_n[pos].mean()) + 0.2*(0.95*pw_s[neg].mean()+0.05*pw_s[pos].mean())

                records[b]["gtpr"].append(pass_a[pos].mean()*100)
                records[b]["gfpr"].append(pass_a[neg].mean()*100)
                records[b]["rn"].append(rn); records[b]["rs"].append(rs); records[b]["eff"].append(0.8*rn+0.2*rs)
                records[b]["pw"].append(exp_pw); records[b]["sav"].append((1.0 - exp_pw/5050.0)*100)
        print(f"  [Seed {sd}] 完成 ({time.time()-t0:.1f}s)")

    print("\n" + "=" * 115)
    print("🏆 最终无捷径净化版 (AST-AudioSet Sentinel + Center-ROI Vision) @ 1.0% 系统 FPR 定稿表")
    print("=" * 115)
    print(f"AO-Tri (去背景捷径全常开) | Normal Rec: {np.mean(aotri_records['rn']):5.1f}% | Silent Rec: {np.mean(aotri_records['rs']):5.1f}% | "
          f"Eff Rec: {np.mean(aotri_records['eff']):5.1f}% | Power: 5050.0 mW")
    print("-" * 115)
    for b in budgets:
        r = records[b]
        print(f"T4 (预设门 FPR<={int(b*100):2d}%)  | Gate TPR/FPR: {np.mean(r['gtpr']):4.1f}%/{np.mean(r['gfpr']):4.1f}% | "
              f"Norm/Sil: {np.mean(r['rn']):4.1f}%/{np.mean(r['rs']):4.1f}% | Eff Rec: {np.mean(r['eff']):5.1f} ± {np.std(r['eff'],ddof=1):4.1f}% | "
              f"Power: {np.mean(r['pw']):6.1f} mW (-{np.mean(r['sav']):4.1f}%)")
    print("=" * 115)


if __name__ == "__main__":
    run_shortcut_free_final()