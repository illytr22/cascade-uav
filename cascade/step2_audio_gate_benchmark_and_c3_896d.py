import os
import sys
import time
import json
import warnings
import numpy as np
import pandas as pd
import torch
import torchaudio
from torch.utils.data import Subset
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_curve, roc_auc_score
from transformers import AutoFeatureExtractor, AutoModel

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

warnings.filterwarnings("ignore")

from cascade.cascade_dataset import get_dataloaders
from cascade.step0_export_master_ledger import HW_CONSTANTS, compute_method_outputs

MEL_SPEC_16K = torchaudio.transforms.MelSpectrogram(
    sample_rate=16000, n_fft=1024, hop_length=256, n_mels=128
)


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


def load_waveform_16k(audio_path, target_len=160000):
    w, sr = torchaudio.load(audio_path)
    if w.shape[0] > 1:
        w = w.mean(dim=0, keepdim=True)
    if sr != 16000:
        w = torchaudio.functional.resample(w, orig_freq=sr, new_freq=16000)
    w = w.squeeze(0)
    if w.numel() >= target_len:
        w = w[:target_len]
    else:
        w = torch.nn.functional.pad(w, (0, target_len - w.numel()))
    std = w.std()
    if std > 1e-6:
        w = (w - w.mean()) / std
    return w


def extract_896d_torch(w_1d):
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


def benchmark_cpu_gates(all_samples):
    print("=" * 120, flush=True)
    print("⏱️ STEP 2.1: 单线程 CPU (num_threads=1) 音频门计算开销与能耗实测 (AST vs 896-D 物理声学哨兵)", flush=True)
    print("=" * 120, flush=True)

    cpu_device = torch.device("cpu")
    repo = "MIT/ast-finetuned-audioset-10-10-0.4593"
    try:
        fe = AutoFeatureExtractor.from_pretrained(repo, local_files_only=True)
        ast_model = AutoModel.from_pretrained(repo, local_files_only=True).to(cpu_device).eval()
    except Exception:
        os.environ.pop("HF_HUB_OFFLINE", None)
        os.environ.pop("TRANSFORMERS_OFFLINE", None)
        fe = AutoFeatureExtractor.from_pretrained(repo)
        ast_model = AutoModel.from_pretrained(repo).to(cpu_device).eval()
    ast_params = sum(p.numel() for p in ast_model.parameters())

    test_waves_10s = []
    test_waves_1s = []
    for s in all_samples[:15]:
        audio_path = s.get("audio_path") or s.get("audio") or s.get("wav_path")
        w10 = load_waveform_16k(audio_path, target_len=160000)
        w1 = w10[:16000].clone()
        test_waves_10s.append(w10)
        test_waves_1s.append(w1)

    dummy_clf_896 = make_pipeline(StandardScaler(), LogisticRegression())
    dummy_clf_896.fit(np.random.randn(30, 896), np.array([0, 1] * 15))

    dummy_clf_ast = make_pipeline(StandardScaler(), LogisticRegression())
    dummy_clf_ast.fit(np.random.randn(30, 1536), np.array([0, 1] * 15))

    # 限制 PyTorch 为单线程 CPU 测量
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)

    _ = extract_896d_torch(test_waves_1s[0])
    times_896_1s = []
    for w in test_waves_1s:
        t0 = time.perf_counter()
        feat = extract_896d_torch(w).reshape(1, -1)
        _ = dummy_clf_896.predict_proba(feat)[0, 1]
        times_896_1s.append((time.perf_counter() - t0) * 1000.0)

    times_896_10s = []
    for w in test_waves_10s:
        t0 = time.perf_counter()
        feat = extract_896d_torch(w).reshape(1, -1)
        _ = dummy_clf_896.predict_proba(feat)[0, 1]
        times_896_10s.append((time.perf_counter() - t0) * 1000.0)

    with torch.no_grad():
        inp0 = fe(test_waves_1s[0].numpy(), sampling_rate=16000, return_tensors="pt")
        _ = ast_model(**inp0)

    times_ast_cpu = []
    with torch.no_grad():
        for w in test_waves_1s[:5]:
            t0 = time.perf_counter()
            inp = fe(w.numpy(), sampling_rate=16000, return_tensors="pt")
            hs = ast_model(**inp).last_hidden_state.squeeze(0)
            emb = torch.cat([hs.mean(0), hs.amax(0)]).numpy().reshape(1, -1)
            _ = dummy_clf_ast.predict_proba(emb)[0, 1]
            times_ast_cpu.append((time.perf_counter() - t0) * 1000.0)

    torch.set_num_threads(prev_threads)

    t_896_1s_mean = float(np.mean(times_896_1s))
    t_896_1s_p50 = float(np.percentile(times_896_1s, 50))
    t_896_1s_p95 = float(np.percentile(times_896_1s, 95))

    t_896_10s_mean = float(np.mean(times_896_10s))
    t_896_10s_p50 = float(np.percentile(times_896_10s, 50))
    t_896_10s_p95 = float(np.percentile(times_896_10s, 95))

    t_ast_mean = float(np.mean(times_ast_cpu))
    t_ast_p50 = float(np.percentile(times_ast_cpu, 50))
    t_ast_p95 = float(np.percentile(times_ast_cpu, 95))

    p_cpu_active_edge_mw = 2400.0
    e_896_1s_mj = (p_cpu_active_edge_mw / 1000.0) * t_896_1s_mean
    e_896_10s_mj = (p_cpu_active_edge_mw / 1000.0) * t_896_10s_mean
    e_ast_mj = (p_cpu_active_edge_mw / 1000.0) * t_ast_mean

    p_gate_896_1s_mw = e_896_1s_mj / 1.0
    p_gate_896_10s_mw = e_896_10s_mj / 1.0
    p_gate_ast_mw = e_ast_mj / 1.0

    print(f"  [单线程 CPU 实测结果对比 (PyTorch num_threads=1)]:", flush=True)
    print(f"  1. 896-D 线性声学门 (1s 窗口)  : 参数量 = 897 (<1K)     | 耗时 Mean = {t_896_1s_mean:6.2f} ms (P50={t_896_1s_p50:6.2f} ms, P95={t_896_1s_p95:6.2f} ms)", flush=True)
    print(f"                                   单窗能耗 = {e_896_1s_mj:6.1f} mJ | 1s周期平均计算功耗 = {p_gate_896_1s_mw:6.1f} mW (占空比 {t_896_1s_mean/10.0:4.2f}%)", flush=True)
    print(f"  2. 896-D 线性声学门 (10s 窗口) : 参数量 = 897 (<1K)     | 耗时 Mean = {t_896_10s_mean:6.2f} ms (P50={t_896_10s_p50:6.2f} ms, P95={t_896_10s_p95:6.2f} ms)", flush=True)
    print(f"                                   单窗能耗 = {e_896_10s_mj:6.1f} mJ | 1s周期平均计算功耗 = {p_gate_896_10s_mw:6.1f} mW (占空比 {t_896_10s_mean/10.0:4.2f}%)", flush=True)
    print(f"  3. AST-AudioSet 门 (ViT-Base)  : 参数量 = {ast_params:,} (~86.2M) | 耗时 Mean = {t_ast_mean:6.1f} ms (P50={t_ast_p50:6.1f} ms, P95={t_ast_p95:6.1f} ms)", flush=True)
    print(f"                                   单窗能耗 = {e_ast_mj:6.1f} mJ | 1s周期平均计算功耗 = {p_gate_ast_mw:6.1f} mW (占空比 {t_ast_mean/10.0:5.1f}%)", flush=True)
    print(f"  ▶ 速度差距: AST 单线程 CPU 耗时是 896-D (1s窗) 的 {t_ast_mean / t_896_1s_mean:.1f} 倍 (是 10s窗 的 {t_ast_mean / t_896_10s_mean:.1f} 倍)！", flush=True)

    bench_summary = {
        "896d_1s": {
            "params": 897,
            "lat_mean_ms": round(t_896_1s_mean, 2),
            "lat_p50_ms": round(t_896_1s_p50, 2),
            "lat_p95_ms": round(t_896_1s_p95, 2),
            "energy_per_win_mj": round(e_896_1s_mj, 2),
            "power_compute_1s_mw": round(p_gate_896_1s_mw, 2),
        },
        "896d_10s": {
            "params": 897,
            "lat_mean_ms": round(t_896_10s_mean, 2),
            "lat_p50_ms": round(t_896_10s_p50, 2),
            "lat_p95_ms": round(t_896_10s_p95, 2),
            "energy_per_win_mj": round(e_896_10s_mj, 2),
            "power_compute_1s_mw": round(p_gate_896_10s_mw, 2),
        },
        "ast": {
            "params": int(ast_params),
            "lat_mean_ms": round(t_ast_mean, 2),
            "lat_p50_ms": round(t_ast_p50, 2),
            "lat_p95_ms": round(t_ast_p95, 2),
            "energy_per_win_mj": round(e_ast_mj, 2),
            "power_compute_1s_mw": round(p_gate_ast_mw, 2),
        },
        "p_cpu_active_edge_mw": p_cpu_active_edge_mw,
    }
    os.makedirs(os.path.join(parent_dir, "results"), exist_ok=True)
    os.makedirs(os.path.join(current_dir, "results"), exist_ok=True)
    with open(os.path.join(parent_dir, "results", "step2_cpu_gate_benchmark.json"), "w", encoding="utf-8") as f:
        json.dump(bench_summary, f, indent=2, ensure_ascii=False)
    with open(os.path.join(current_dir, "results", "step2_cpu_gate_benchmark.json"), "w", encoding="utf-8") as f:
        json.dump(bench_summary, f, indent=2, ensure_ascii=False)
    return bench_summary


def extract_all_896d_features(all_samples):
    feats = []
    for s in all_samples:
        ap = s.get("audio_path") or s.get("audio") or s.get("wav_path")
        w = load_waveform_16k(ap, target_len=160000)
        feats.append(extract_896d_torch(w))
    return np.vstack(feats)


def run_c3_with_896d_gate(all_samples, bench_summary):
    print("\n" + "=" * 120, flush=True)
    print("🚀 STEP 2.2: 用 896-D 可部署音频门在 C3 (Center-ROI 视觉) 下运行全套 3 Seeds × 5 Folds 评估", flush=True)
    print("=" * 120, flush=True)

    X_896 = extract_all_896d_features(all_samples)
    y_all = np.array([int(s["label"]) for s in all_samples], dtype=int)
    groups_all = np.array([str(s["group"]) for s in all_samples])

    _c1 = os.path.join(current_dir, "results", "master_predictions_ledger.csv")
    _c2 = os.path.join(parent_dir, "results", "master_predictions_ledger.csv")
    df_ast = pd.read_csv(_c1 if os.path.exists(_c1) else _c2)
    backend_cols = [
        "seed", "fold", "sample_idx", "session", "label", "audio_rms_dbfs",
        "p_rf_norm", "p_vis_roi", "p_ac", "p_ar_norm",
        "p_full_norm", "p_full_silent", "p_gmu_norm", "p_gmu_silent"
    ]
    base_preds = df_ast[df_ast["method"] == "T4"][backend_cols].copy()

    seeds = [42, 1024, 2026]
    methods = ["AO-AR", "AO-Tri", "TRIDENT-Late", "TRIDENT-GMU", "T1", "T2", "T3", "T4"]
    budgets = [0.35, 0.10]

    for budget_fpr in budgets:
        rows_896 = []
        gate_stats = []
        for sd in seeds:
            sgkf = StratifiedGroupKFold(n_splits=5)
            for fold_idx, (tr_idx, va_idx) in enumerate(sgkf.split(np.arange(len(all_samples)), y_all, groups_all)):
                fold_num = fold_idx + 1
                inner = StratifiedGroupKFold(n_splits=4)
                oof_pa_tr = np.zeros(len(tr_idx))
                for itr, iva in inner.split(X_896[tr_idx], y_all[tr_idx], groups_all[tr_idx]):
                    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=42))
                    clf.fit(X_896[tr_idx][itr], y_all[tr_idx][itr])
                    oof_pa_tr[iva] = clf.predict_proba(X_896[tr_idx][iva])[:, 1]

                fpr_c, tpr_c, ths_c = roc_curve(y_all[tr_idx], oof_pa_tr)
                valid = np.where(fpr_c <= budget_fpr)[0]
                if len(valid) > 0:
                    idx = valid[tpr_c[valid] >= np.max(tpr_c[valid]) - 1e-6][0]
                else:
                    idx = 0
                th_a = float(np.clip(ths_c[idx], 0.01, 0.95))

                clf_full = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=42))
                clf_full.fit(X_896[tr_idx], y_all[tr_idx])
                pa_va_map = {int(g_i): float(p_v) for g_i, p_v in zip(va_idx, clf_full.predict_proba(X_896[va_idx])[:, 1])}

                sub_b = base_preds[(base_preds["seed"] == sd) & (base_preds["fold"] == fold_num)].copy()
                sub_b = sub_b.sort_values("sample_idx").reset_index(drop=True)

                pa_va = np.array([pa_va_map[int(i)] for i in sub_b["sample_idx"]])
                y_va = sub_b["label"].values.astype(int)
                pos_va, neg_va = (y_va == 1), (y_va == 0)

                pass_a_va = (pa_va >= th_a)
                gate_stats.append({
                    "seed": sd, "fold": fold_num, "th_a": th_a,
                    "gate_tpr": pass_a_va[pos_va].mean() * 100.0,
                    "gate_fpr": pass_a_va[neg_va].mean() * 100.0
                })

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

                for m in methods:
                    sc_n, sc_s, path_n, path_s, pw_n, pw_s, lat_n, lat_s = compute_method_outputs(
                        m, pa_va, pr_n, pc_n, pac_n, par_n, pfull_n, pgmu_n,
                        pr_s, pc_s, pac_s, par_s, pfull_s, pgmu_s, th_a
                    )
                    tau_oracle_val = max(float(np.quantile(sc_n[neg_va], 0.99)), 1e-5)

                    for i_loc in range(len(sub_b)):
                        rows_896.append({
                            "seed": sd,
                            "fold": fold_num,
                            "sample_idx": int(sub_b.loc[i_loc, "sample_idx"]),
                            "session": str(sub_b.loc[i_loc, "session"]),
                            "label": int(y_va[i_loc]),
                            "method": m,
                            "p_gate_896d": round(float(pa_va[i_loc]), 6),
                            "th_a_cal_train": round(th_a, 6),
                            "p_rf_norm": float(pr_n[i_loc]),
                            "p_vis_roi": float(pc_n[i_loc]),
                            "sys_score_norm": round(float(sc_n[i_loc]), 6),
                            "sys_score_silent": round(float(sc_s[i_loc]), 6),
                            "tau_sys_oracle_val": round(tau_oracle_val, 6),
                            "pred_n_oracle": int(sc_n[i_loc] >= tau_oracle_val),
                            "pred_s_oracle": int(sc_s[i_loc] >= tau_oracle_val),
                            "path_norm": str(path_n[i_loc]),
                            "path_silent": str(path_s[i_loc]),
                            "power_norm_mw": float(pw_n[i_loc]),
                            "power_silent_mw": float(pw_s[i_loc]),
                            "latency_analytical_ms": float(lat_n[i_loc]),
                        })

        df_896 = pd.DataFrame(rows_896)
        if budget_fpr == 0.35:
            out_csv = os.path.join(parent_dir, "results", "master_predictions_ledger_896d_c3.csv")
            df_896.to_csv(out_csv, index=False, encoding="utf-8-sig")
            print(f"  ✅ 已保存 896-D 可部署版 C3 逐样本预测账本: {out_csv} ({len(df_896):,} 行)", flush=True)

        avg_gtpr = np.mean([g["gate_tpr"] for g in gate_stats])
        avg_gfpr = np.mean([g["gate_fpr"] for g in gate_stats])
        print(f"\n📊 [C3 + 896-D 可部署音频门 | 预注册门预算 FPR <= {int(budget_fpr*100)}%] (实测门 TPR = {avg_gtpr:.1f}%, 门 FPR = {avg_gfpr:.1f}%)", flush=True)
        print("-" * 125, flush=True)
        print(f"{'Method':<14} | {'OOF AUROC':<10} | {'Norm Rec@1%':<13} | {'Sil Rec@1%':<12} | {'Eff Rec@1%':<12} | {'Δ Eff (T4 - M) [95% CI]':<28} | {'Sensor Power'}", flush=True)
        print("-" * 125, flush=True)

        t4_sub = df_896[df_896["method"] == "T4"]
        for m in methods:
            sub = df_896[df_896["method"] == m]
            yp = np.concatenate([sub["label"].values, sub["label"].values])
            sp = np.concatenate([sub["sys_score_norm"].values, sub["sys_score_silent"].values])
            wp = np.concatenate([np.full(len(sub), 0.8), np.full(len(sub), 0.2)])
            auc_v = roc_auc_score(yp, sp, sample_weight=wp)

            pos = sub[sub["label"] == 1]
            neg = sub[sub["label"] == 0]
            rn = pos["pred_n_oracle"].mean() * 100.0
            rs = pos["pred_s_oracle"].mean() * 100.0
            eff = 0.8 * rn + 0.2 * rs
            pw = 0.8 * (0.95 * neg["power_norm_mw"].mean() + 0.05 * pos["power_norm_mw"].mean()) + \
                 0.2 * (0.95 * neg["power_silent_mw"].mean() + 0.05 * pos["power_silent_mw"].mean())

            if m == "T4":
                diff_str = "Reference (0.0%)"
            else:
                merged_pos = pd.merge(
                    t4_sub[t4_sub["label"] == 1][["seed", "session", "sample_idx", "pred_n_oracle", "pred_s_oracle"]],
                    pos[["seed", "sample_idx", "pred_n_oracle", "pred_s_oracle"]],
                    on=["seed", "sample_idx"], suffixes=("_t4", "_m")
                )
                def diff_fn(bdf):
                    if len(bdf) == 0:
                        return np.nan
                    e_t4 = 0.8 * bdf["pred_n_oracle_t4"].mean() + 0.2 * bdf["pred_s_oracle_t4"].mean()
                    e_m = 0.8 * bdf["pred_n_oracle_m"].mean() + 0.2 * bdf["pred_s_oracle_m"].mean()
                    return (e_t4 - e_m) * 100.0
                pt_d = diff_fn(merged_pos)
                _, lo, hi = session_bootstrap_ci(merged_pos, diff_fn)
                diff_str = f"{pt_d:+5.1f}% [{lo:+5.1f}%, {hi:+5.1f}%]"

            print(f"{m:<14} | {auc_v:8.4f}   | {rn:8.1f}%     | {rs:8.1f}%    | {eff:8.1f}%    | {diff_str:<28} | {pw:7.1f} mW", flush=True)
        print("-" * 125, flush=True)


if __name__ == "__main__":
    base_dir = os.environ.get("TRIDENT_DATASET_DIR", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Dataset"))
    train_loader, val_loader = get_dataloaders(base_dir, batch_size=16, num_workers=0)
    def extract_samples(loader):
        ds = loader.dataset
        return [ds.dataset.samples[i] for i in ds.indices] if isinstance(ds, Subset) else list(ds.samples)
    all_samples = extract_samples(train_loader) + extract_samples(val_loader)

    bench = benchmark_cpu_gates(all_samples)
    run_c3_with_896d_gate(all_samples, bench)
