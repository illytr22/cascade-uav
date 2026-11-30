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

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

warnings.filterwarnings("ignore")

from cascade.cascade_dataset import get_dataloaders, CascadeDroneDataset
from cascade.train import EnhancedLightweightEncoder
from cascade.topology_rules import PARAMS


# ==============================================================================
# 1. 物理声学统计特征提取 (用于超低功耗第一级音频哨兵)
# ==============================================================================
def extract_acoustic_sentinel_features(samples, target_sr=16000, max_sec=10.0):
    """提取 Log-Mel 128 + Delta + Delta2 统计量 (896维)，专为旋翼谐波设计，计算极轻"""
    target_len = int(target_sr * max_sec)
    feats = []
    for s in samples:
        audio_path = s.get("audio_path") or s.get("audio") or s.get("wav_path")
        y, sr = sf.read(audio_path, dtype="float32")
        if y.ndim > 1:
            y = np.mean(y, axis=1)
        if sr != target_sr:
            y = librosa.resample(y, orig_sr=sr, target_sr=target_sr)
        if len(y) > target_len:
            y = y[:target_len]
        elif len(y) < target_len:
            y = np.pad(y, (0, target_len - len(y)))
        std = np.std(y)
        if std > 1e-6:
            y = (y - np.mean(y)) / std

        mel = librosa.feature.melspectrogram(y=y, sr=target_sr, n_fft=1024, hop_length=256, n_mels=128)
        log_mel = librosa.power_to_db(mel, ref=np.max)
        d1 = librosa.feature.delta(log_mel)
        d2 = librosa.feature.delta(log_mel, order=2)
        stat = np.concatenate([
            log_mel.mean(axis=1), log_mel.std(axis=1), log_mel.max(axis=1),
            d1.mean(axis=1), d1.std(axis=1),
            d2.mean(axis=1), d2.std(axis=1)
        ])
        feats.append(stat)
    return np.vstack(feats)


def fit_and_calibrate_linear_sentinel(X_tr, y_tr, g_tr, X_va, max_fpr=0.35):
    """
    严格在训练折内用 4 折 StratifiedGroupKFold 生成 OOF 概率校准门限 th_a，
    随后用全量训练折拟合最终 L2 线性哨兵预测验证折概率 pa_va。
    """
    inner_sgkf = StratifiedGroupKFold(n_splits=4)
    oof_pa = np.zeros(len(y_tr))

    for itr, iva in inner_sgkf.split(X_tr, y_tr, g_tr):
        clf_in = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=42)
        )
        clf_in.fit(X_tr[itr], y_tr[itr])
        oof_pa[iva] = clf_in.predict_proba(X_tr[iva])[:, 1]

    fpr, tpr, ths = roc_curve(y_tr, oof_pa)
    budget_ok = np.where(fpr <= max_fpr)[0]
    if len(budget_ok) > 0:
        max_tpr = np.max(tpr[budget_ok])
        best_i = budget_ok[tpr[budget_ok] >= max_tpr - 1e-6][0]
    else:
        best_i = np.argmax(tpr - fpr)
    th_a = float(np.clip(ths[best_i], 0.05, 0.90))

    clf_full = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=42)
    )
    clf_full.fit(X_tr, y_tr)
    pa_va = clf_full.predict_proba(X_va)[:, 1]
    return pa_va, th_a, float(tpr[best_i]), float(fpr[best_i])


# ==============================================================================
# 2. 多模态证据融合后端 (V2 抗堆叠泄漏架构)
# ==============================================================================
class TacticalMultimodalBackend(nn.Module):
    def __init__(self, feature_dim=64):
        super().__init__()
        self.enc_a = EnhancedLightweightEncoder(1, feature_dim)
        self.enc_r = EnhancedLightweightEncoder(3, feature_dim)
        self.enc_c = EnhancedLightweightEncoder(3, feature_dim)

        self.head_r = nn.Linear(feature_dim, 1)
        self.head_ac = nn.Sequential(nn.Linear(feature_dim * 2, 64), nn.ReLU(), nn.Linear(64, 1))
        self.head_ar = nn.Sequential(nn.Linear(feature_dim * 2, 64), nn.ReLU(), nn.Linear(64, 1))
        self.head_full = nn.Sequential(nn.Linear(feature_dim * 3, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, audio, rf, camera, rf_fusion=None, replaced_mask=None):
        fa = self.enc_a(audio)
        fr = self.enc_r(rf)
        fc = self.enc_c(camera)

        if rf_fusion is None:
            fr_f = fr
        else:
            fr_f = self.enc_r(rf_fusion)
            if replaced_mask is not None and replaced_mask.any():
                fr_f = torch.where(replaced_mask.unsqueeze(1), fr_f.detach(), fr_f)

        lr = self.head_r(fr).view(-1)
        lac = self.head_ac(torch.cat([fa, fc], dim=1)).view(-1)
        lar = self.head_ar(torch.cat([fa, fr], dim=1)).view(-1)
        l_full = self.head_full(torch.cat([fa, fr_f, fc], dim=1)).view(-1)
        return {"lr": lr, "lac": lac, "lar": lar, "l_full": l_full, "pr": torch.sigmoid(lr)}


def make_rf_for_fusion(rf, labels, q=0.35):
    out = rf.clone()
    replaced_mask = torch.zeros(len(labels), dtype=torch.bool, device=rf.device)
    dr = (labels == 1).nonzero(as_tuple=True)[0]
    bg = (labels == 0).nonzero(as_tuple=True)[0]
    if len(dr) == 0 or len(bg) == 0 or q <= 0.0:
        return out, replaced_mask
    sel = dr[torch.rand(len(dr), device=rf.device) < q]
    if len(sel) > 0:
        src = bg[torch.randint(len(bg), (len(sel),), device=rf.device)]
        out[sel] = rf[src]
        replaced_mask[sel] = True
    return out, replaced_mask


def compute_method_scores_and_power(method, pa, pr_n, pac_n, par_n, pfull_n,
                                    pr_s, pac_s, par_s, pfull_s, th_a, P=PARAMS):
    n = len(pa)
    pass_a = (pa >= th_a)

    if method == "AO-AR":
        score_n, score_s = par_n, par_s
        pw_n = np.full(n, P["P_audio"] + P["P_rf"])
        pw_s = pw_n.copy()
    elif method == "AO-Tri":
        score_n, score_s = pfull_n, pfull_s
        pw_n = np.full(n, P["P_audio"] + P["P_rf"] + P["P_camera"])
        pw_s = pw_n.copy()
    elif method == "T1":
        score_n = np.where(pass_a, pac_n, 0.0)
        score_s = np.where(pass_a, pac_s, 0.0)
        pw_n = P["P_audio"] + np.where(pass_a, P["P_camera"], 0.0)
        pw_s = pw_n.copy()
    elif method == "T2":
        rf_det_n = pass_a & (pr_n >= 0.50)
        rf_det_s = pass_a & (pr_s >= 0.50)
        score_n = np.where(rf_det_n, pfull_n, 0.0)
        score_s = np.where(rf_det_s, pfull_s, 0.0)
        pw_n = P["P_audio"] + np.where(pass_a, P["P_rf"], 0.0) + np.where(rf_det_n, P["P_camera"], 0.0)
        pw_s = P["P_audio"] + np.where(pass_a, P["P_rf"], 0.0) + np.where(rf_det_s, P["P_camera"], 0.0)
    elif method == "T3":
        gamma_n = np.where(pr_n >= 0.50, 0.65, 1.35)
        gamma_s = np.where(pr_s >= 0.50, 0.65, 1.35)
        score_n = np.where(pass_a, np.power(np.clip(pfull_n, 0.0, 1.0), gamma_n), 0.0)
        score_s = np.where(pass_a, np.power(np.clip(pfull_s, 0.0, 1.0), gamma_s), 0.0)
        pw_n = P["P_audio"] + np.where(pass_a, P["P_rf"] + P["P_camera"], 0.0)
        pw_s = pw_n.copy()
    elif method == "T4":
        fast_n = pass_a & (pr_n >= 0.85)
        fast_s = pass_a & (pr_s >= 0.85)
        gamma_n = np.where(pr_n >= 0.50, 0.65, 1.35)
        gamma_s = np.where(pr_s >= 0.50, 0.65, 1.35)
        cond_n = np.power(np.clip(pfull_n, 0.0, 1.0), gamma_n)
        cond_s = np.power(np.clip(pfull_s, 0.0, 1.0), gamma_s)
        score_n = np.where(~pass_a, 0.0, np.where(fast_n, pr_n, cond_n))
        score_s = np.where(~pass_a, 0.0, np.where(fast_s, pr_s, cond_s))
        pw_n = P["P_audio"] + np.where(pass_a, P["P_rf"], 0.0) + np.where(pass_a & (~fast_n), P["P_camera"], 0.0)
        pw_s = P["P_audio"] + np.where(pass_a, P["P_rf"], 0.0) + np.where(pass_a & (~fast_s), P["P_camera"], 0.0)
    else:
        raise ValueError(method)

    return score_n, score_s, pw_n, pw_s


def eval_at_target_fpr(y, score_n, score_s, pw_n, pw_s, target_fpr, p_silent=0.20, prior=0.05):
    pos, neg = (y == 1), (y == 0)
    neg_scores = score_n[neg]
    tau = max(float(np.quantile(neg_scores, 1.0 - target_fpr)), 1e-5) if len(neg_scores) > 0 else 0.5

    rec_n = (score_n[pos] >= tau).mean()
    rec_s = (score_s[pos] >= tau).mean()
    eff_rec = (1.0 - p_silent) * rec_n + p_silent * rec_s

    exp_pw_norm = (1.0 - prior) * pw_n[neg].mean() + prior * pw_n[pos].mean()
    exp_pw_sil = (1.0 - prior) * pw_s[neg].mean() + prior * pw_s[pos].mean()
    exp_pw = (1.0 - p_silent) * exp_pw_norm + p_silent * exp_pw_sil

    return {
        "rec_n": rec_n, "rec_s": rec_s, "eff_rec": eff_rec, "power": exp_pw,
        "alarm_n": (score_n >= tau), "alarm_s": (score_s >= tau),
    }


def session_bootstrap_paired_ci(sess_dict, fn_metric, n_boot=2000, seed=42):
    rng = np.random.RandomState(seed)
    sess_keys = sorted(list(sess_dict.keys()))
    n_s = len(sess_keys)
    vals = []
    for _ in range(n_boot):
        chosen = rng.choice(n_s, size=n_s, replace=True)
        v = fn_metric([sess_dict[sess_keys[i]] for i in chosen])
        if not np.isnan(v):
            vals.append(v)
    return float(np.mean(vals)), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


# ==============================================================================
# 3. 主评估入口
# ==============================================================================
def run_linear_sentinel_cascade():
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

    print("预提取 277 个样本的物理声学统计特征...", end="", flush=True)
    X_aud_all = extract_acoustic_sentinel_features(all_samples)
    print(f" 完成 ({X_aud_all.shape})")

    seeds = [42, 1024, 2026]
    methods = ["AO-AR", "AO-Tri", "T1", "T2", "T3", "T4"]
    P_SILENT_DEFAULT = 0.20
    EPOCHS = 20

    fold_records = {sd: {f: {} for f in range(5)} for sd in seeds}
    gate_logs = []

    for sd in seeds:
        torch.manual_seed(sd)
        np.random.seed(sd)
        sgkf = StratifiedGroupKFold(n_splits=5)

        for fold, (train_idx, val_idx) in enumerate(sgkf.split(np.arange(len(all_samples)), y_all, groups_all)):
            train_sub = [all_samples[i] for i in train_idx]
            val_sub = [all_samples[i] for i in val_idx]

            # 1) 第一级物理声学线性哨兵 (内层 4 折 OOF 校准，FPR <= 35%)
            pa_va, th_a, in_tpr, in_fpr = fit_and_calibrate_linear_sentinel(
                X_aud_all[train_idx], y_all[train_idx], groups_all[train_idx],
                X_aud_all[val_idx], max_fpr=0.35
            )

            # 2) 训练后端多模态融合模型
            t_loader = DataLoader(CascadeDroneDataset(train_sub, True, 0.0), batch_size=16, shuffle=True, num_workers=0)
            v_loader = DataLoader(CascadeDroneDataset(val_sub, False, 0.0), batch_size=16, shuffle=False, num_workers=0)

            model = TacticalMultimodalBackend(64).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
            crit = nn.BCEWithLogitsLoss()

            for _ in range(EPOCHS):
                model.train()
                for a, r, c, lbl, _ in t_loader:
                    a, r, c = a.to(device), r.to(device), c.to(device)
                    lbl = lbl.to(device).float().view(-1)
                    rf_f, rep_mask = make_rf_for_fusion(r, lbl, q=0.35)
                    out = model(a, r, c, rf_fusion=rf_f, replaced_mask=rep_mask)
                    loss = crit(out["lr"], lbl) + crit(out["lac"], lbl) + crit(out["lar"], lbl) + crit(out["l_full"], lbl)
                    opt.zero_grad(set_to_none=True); loss.backward(); opt.step()

            model.eval()
            all_a, all_r, all_c, all_y = [], [], [], []
            with torch.no_grad():
                for a, r, c, lbl, _ in v_loader:
                    all_a.append(a); all_r.append(r); all_c.append(c); all_y.append(lbl)

            A_t, R_t, C_t = torch.cat(all_a).to(device), torch.cat(all_r).to(device), torch.cat(all_c).to(device)
            Y_np = torch.cat(all_y).numpy().astype(int)
            pos_m, neg_m = (Y_np == 1), (Y_np == 0)
            val_sessions = [s['group'] for s in val_sub]

            bg_pool = R_t[neg_m]
            rng_f = np.random.RandomState(sd * 10 + fold)
            R_silent = bg_pool[torch.tensor(rng_f.choice(len(bg_pool), len(Y_np), replace=True), device=device)]

            with torch.no_grad():
                out_n = model(A_t, R_t, C_t)
                out_s = model(A_t, R_silent, C_t, rf_fusion=R_silent)

            pr_n = out_n["pr"].cpu().numpy()
            pac_n = torch.sigmoid(out_n["lac"]).cpu().numpy()
            par_n = torch.sigmoid(out_n["lar"]).cpu().numpy()
            pfull_n = torch.sigmoid(out_n["l_full"]).cpu().numpy()

            pac_s = torch.sigmoid(out_s["lac"]).cpu().numpy()
            par_s = torch.sigmoid(out_s["lar"]).cpu().numpy()
            pfull_s = torch.sigmoid(out_s["l_full"]).cpu().numpy()
            pr_s = np.zeros_like(pr_n)

            pass_a = (pa_va >= th_a)
            gate_logs.append({"fold": fold + 1, "tpr": pass_a[pos_m].mean() * 100, "fpr": pass_a[neg_m].mean() * 100})

            for m in methods:
                sn, ss, pwn, pws = compute_method_scores_and_power(
                    m, pa_va, pr_n, pac_n, par_n, pfull_n, pr_s, pac_s, par_s, pfull_s, th_a
                )
                fold_records[sd][fold][m] = {
                    "y": Y_np, "sn": sn, "ss": ss, "pwn": pwn, "pws": pws,
                    "fpr1": eval_at_target_fpr(Y_np, sn, ss, pwn, pws, 0.01, P_SILENT_DEFAULT),
                    "fpr2": eval_at_target_fpr(Y_np, sn, ss, pwn, pws, 0.02, P_SILENT_DEFAULT),
                    "sessions": val_sessions
                }

        print(f"  [Seed {sd}] 完成! (累计耗时: {time.time() - t0:.1f}s)")

    print("\n" + "=" * 115)
    print(f"🎙️ 升级版第一级声学线性哨兵 (FPR<=35% 预算): 全局 TPR = {np.mean([g['tpr'] for g in gate_logs]):.1f}% "
          f"| 全局 FPR = {np.mean([g['fpr'] for g in gate_logs]):.1f}%")
    print("=" * 115)

    for target_key, fpr_label in [("fpr1", "FPR = 1.0%"), ("fpr2", "FPR = 2.0%")]:
        print("\n" + "=" * 125)
        print(f"📊 等误报率 ({fpr_label}, p_silent=20%) 最终定稿表 (3 Seeds × 5 Folds + Session Bootstrap 95% CI)")
        print("=" * 125)
        print(f"{'Method':<10} | {'Normal Rec (%)':<15} | {'Silent Rec (%)':<15} | {'Eff Rec (%)':<14} | "
              f"{'Δ Eff Rec (T4 - M) [95% CI]':<28} | {'Exp Power (mW)':<15} | {'Δ Power (T4 - M)'}")
        print("-" * 125)

        for m in methods:
            rn_list, rs_list, eff_list, pw_list = [], [], [], []
            diff_eff_folds, diff_pw_folds = [], []
            sess_data = {}

            for sd in seeds:
                for f in range(5):
                    rec_m = fold_records[sd][f][m][target_key]
                    rec_t4 = fold_records[sd][f]["T4"][target_key]
                    y_f = fold_records[sd][f][m]["y"]
                    sess_f = fold_records[sd][f][m]["sessions"]

                    rn_list.append(rec_m["rec_n"] * 100)
                    rs_list.append(rec_m["rec_s"] * 100)
                    eff_list.append(rec_m["eff_rec"] * 100)
                    pw_list.append(rec_m["power"])

                    diff_eff_folds.append((rec_t4["eff_rec"] - rec_m["eff_rec"]) * 100)
                    diff_pw_folds.append(rec_t4["power"] - rec_m["power"])

                    for idx_s, s_name in enumerate(sess_f):
                        sess_data.setdefault(s_name, []).append({
                            "y": y_f[idx_s],
                            "m_n": rec_m["alarm_n"][idx_s], "m_s": rec_m["alarm_s"][idx_s],
                            "t4_n": rec_t4["alarm_n"][idx_s], "t4_s": rec_t4["alarm_s"][idx_s],
                        })

            if m == "T4":
                diff_str, dpw_str = "Reference (0.0)", "Reference (0.0)"
            else:
                def paired_eff_diff(sampled_sess_list):
                    pos_items = [it for s in sampled_sess_list for it in s if it["y"] == 1]
                    if len(pos_items) == 0:
                        return np.nan
                    m_eff = 0.8 * np.mean([it["m_n"] for it in pos_items]) + 0.2 * np.mean([it["m_s"] for it in pos_items])
                    t4_eff = 0.8 * np.mean([it["t4_n"] for it in pos_items]) + 0.2 * np.mean([it["t4_s"] for it in pos_items])
                    return (t4_eff - m_eff) * 100.0

                _, ci_lo, ci_hi = session_bootstrap_paired_ci(sess_data, paired_eff_diff)
                diff_str = f"{np.mean(diff_eff_folds):+5.1f}% [{ci_lo:+5.1f}, {ci_hi:+5.1f}]"
                dpw_str = f"{np.mean(diff_pw_folds):+6.1f} ± {np.std(diff_pw_folds, ddof=1):5.1f}"

            print(f"{m:<10} | {np.mean(rn_list):5.1f} ± {np.std(rn_list, ddof=1):4.1f}   | "
                  f"{np.mean(rs_list):5.1f} ± {np.std(rs_list, ddof=1):4.1f}   | "
                  f"{np.mean(eff_list):5.1f} ± {np.std(eff_list, ddof=1):4.1f}  | "
                  f"{diff_str:<28} | {np.mean(pw_list):6.1f} ± {np.std(pw_list, ddof=1):5.1f}   | {dpw_str}")
        print("=" * 125)

    # 输出 Pareto 绘图数据
    print("\n" + "=" * 105)
    print("📈 扫描决策阈值生成的 [平均功耗 (mW) vs 有效召回率 (%)] Pareto 权衡数据 (p_silent=20%)")
    print("=" * 105)
    sweep_fprs = [0.005, 0.01, 0.02, 0.03, 0.05, 0.10]
    print(f"{'Target FPR':<12} | " + " | ".join([f"{m} (Rec% / mW)" for m in ["AO-AR", "AO-Tri", "T2", "T3", "T4"]]))
    print("-" * 105)
    for tf in sweep_fprs:
        row_cells = []
        for m in ["AO-AR", "AO-Tri", "T2", "T3", "T4"]:
            recs, pws = [], []
            for sd in seeds:
                for f in range(5):
                    d = fold_records[sd][f][m]
                    r_pt = eval_at_target_fpr(d["y"], d["sn"], d["ss"], d["pwn"], d["pws"], tf, P_SILENT_DEFAULT)
                    recs.append(r_pt["eff_rec"] * 100)
                    pws.append(r_pt["power"])
            row_cells.append(f"{np.mean(recs):4.1f}% / {np.mean(pws):4.0f}")
        print(f"{tf*100:5.1f}%       | " + " | ".join(row_cells))
    print("=" * 105)


if __name__ == "__main__":
    run_linear_sentinel_cascade()