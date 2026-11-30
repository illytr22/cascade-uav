import os
import sys
import time
import warnings
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
import scipy.ndimage as ndi
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_curve
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

warnings.filterwarnings("ignore")

from cascade.cascade_dataset import get_dataloaders, CascadeDroneDataset
from cascade.step0_export_master_ledger import mask_outer_background, UnifiedBenchmarkModel
from cascade.step2_audio_gate_benchmark_and_c3_896d import extract_all_896d_features


def detect_and_annotate_45_drone_frames(all_samples):
    """
    从全部 16 个无人机录制会话 (Drone_1 ~ Drone_16) 中均匀抽取 45 个代表性视频帧，
    结合同会话帧间差分 (Inter-frame Motion Difference) 与局部高对比度小目标显著性 (DoG Saliency)
    定位无人机归一化坐标 (cx, cy)，输出标注表 CSV 与 9x5 可视化核验大图供人工复核。
    """
    drone_samples = [s for s in all_samples if int(s["label"]) == 1]
    # 按 session 分组，每个 session 均匀取 2~3 帧，共凑齐 45 帧
    by_sess = {}
    for idx, s in enumerate(all_samples):
        if int(s["label"]) == 1:
            by_sess.setdefault(str(s["group"]), []).append((idx, s))

    selected = []
    sess_names = sorted(by_sess.keys())
    # 第一轮每个 session 取最多 3 帧
    for s_name in sess_names:
        items = by_sess[s_name]
        pick_indices = np.linspace(0, len(items) - 1, min(3, len(items)), dtype=int)
        for pi in pick_indices:
            if len(selected) < 45:
                selected.append(items[pi])

    # 预计算每个 session 所有帧的中位背景图像 (Median Background across session clips)
    sess_bg_map = {}
    for s_name, items in by_sess.items():
        imgs = []
        for _, s in items:
            for vp in s["video_paths"][:3]:
                im = np.asarray(Image.open(vp).convert("RGB").resize((224, 224)), dtype=np.float32) / 255.0
                imgs.append(im)
        sess_bg_map[s_name] = np.median(np.stack(imgs, axis=0), axis=0)

    annotations = []
    contact_W, contact_H = 224, 224
    cols, rows = 9, 5
    sheet = Image.new("RGB", (cols * contact_W, rows * contact_H), (30, 30, 30))

    for k, (sample_idx, s) in enumerate(selected):
        s_name = str(s["group"])
        vpaths = s["video_paths"]
        im0_pil = Image.open(vpaths[0]).convert("RGB").resize((224, 224))
        im0 = np.asarray(im0_pil, dtype=np.float32) / 255.0
        gray0 = im0.mean(axis=2)

        # 1) 如果同 clip 有多帧，计算帧间差分；同时结合同 session 中位背景差分
        bg_med = sess_bg_map[s_name]
        diff_sess = np.abs(im0 - bg_med).mean(axis=2)

        if len(vpaths) > 1:
            im1 = np.asarray(Image.open(vpaths[-1]).convert("RGB").resize((224, 224)), dtype=np.float32) / 255.0
            diff_clip = np.abs(im0 - im1).mean(axis=2)
        else:
            diff_clip = diff_sess

        # 2) Difference of Gaussians (DoG) 捕获紧凑小目标 (无人机尺寸通常在 4~25 像素)
        dog = np.abs(ndi.gaussian_filter(gray0, sigma=1.2) - ndi.gaussian_filter(gray0, sigma=4.5))

        # 排除地面建筑/树冠高对比边缘伪影：在仰拍天空场景中，底部 y > 0.76 及极边缘为建筑/树木，
        # 同时通过局部背景颜色筛选天空/开阔区 (蓝天或黄昏天空区域 B >= R*0.75 且亮度适中)
        sky_mask = np.ones_like(gray0, dtype=np.float32)
        sky_mask[int(224 * 0.75):, :] = 0.0   # 底部 25% 为地面草坪/建筑/树冠
        sky_mask[:int(224 * 0.05), :] = 0.0
        sky_mask[:, :int(224 * 0.08)] = 0.0   # 左侧边缘固定灯杆/建筑
        sky_mask[:, int(224 * 0.94):] = 0.0

        # 抑制固定灯杆/建筑的静态高梯度区域 (同 session 中方差大但多帧始终存在的静态边缘)
        bg_grad = ndi.gaussian_filter(np.abs(ndi.sobel(bg_med.mean(axis=2), axis=0)) +
                                      np.abs(ndi.sobel(bg_med.mean(axis=2), axis=1)), sigma=3.0)
        static_penalty = 1.0 / (1.0 + 12.0 * bg_grad)

        sal = (0.50 * diff_sess + 0.30 * diff_clip + 0.20 * dog) * sky_mask * static_penalty
        sal_smooth = ndi.gaussian_filter(sal, sigma=2.0)

        py, px = np.unravel_index(np.argmax(sal_smooth), sal_smooth.shape)
        cx_norm = float(px) / 224.0
        cy_norm = float(py) / 224.0
        in_center_roi = (0.20 <= cx_norm <= 0.80) and (0.20 <= cy_norm <= 0.80)
        dist_from_center = float(np.sqrt((cx_norm - 0.5) ** 2 + (cy_norm - 0.5) ** 2))

        annotations.append({
            "frame_no": k + 1,
            "sample_idx": int(sample_idx),
            "session": s_name,
            "clip_id": s["clip_id"],
            "video_path": vpaths[0],
            "cx_norm": round(cx_norm, 3),
            "cy_norm": round(cy_norm, 3),
            "in_center_roi_60pct": int(in_center_roi),
            "dist_to_center": round(dist_from_center, 3),
        })

        # 在缩略图上绘制 Center-ROI [0.2, 0.8] 绿框与无人机位置红框
        draw = ImageDraw.Draw(im0_pil)
        # Center-ROI [0.2, 0.8] -> [45, 179]
        draw.rectangle([45, 45, 179, 179], outline=(0, 255, 0), width=2)
        box_r = 12
        color_box = (255, 50, 50) if in_center_roi else (255, 165, 0)
        draw.rectangle([max(0, px - box_r), max(0, py - box_r), min(223, px + box_r), min(223, py + box_r)],
                       outline=color_box, width=2)
        draw.text((6, 6), f"#{k+1} {s_name} ({cx_norm:.2f},{cy_norm:.2f})", fill=(255, 255, 0))

        r_i, c_i = divmod(k, cols)
        sheet.paste(im0_pil, (c_i * contact_W, r_i * contact_H))

    os.makedirs(os.path.join(parent_dir, "results"), exist_ok=True)
    os.makedirs(os.path.join(current_dir, "results"), exist_ok=True)
    df_ann = pd.DataFrame(annotations)
    csv_ann_path = os.path.join(parent_dir, "results", "step4_annotated_45_frames.csv")
    df_ann.to_csv(csv_ann_path, index=False, encoding="utf-8-sig")

    sheet_path1 = os.path.join(parent_dir, "results", "step4_45frames_bbox_contact_sheet.png")
    sheet_path2 = os.path.join(current_dir, "results", "step4_45frames_bbox_contact_sheet.png")
    sheet.save(sheet_path1)
    sheet.save(sheet_path2)

    in_roi_pct = df_ann["in_center_roi_60pct"].mean() * 100.0
    print("=" * 120)
    print(f"🎯 STEP 4.1: 45 帧无人机空间位置标注统计 (覆盖全部 {len(sess_names)} 个无人机 Session)")
    print("=" * 120)
    print(f"  • 标注总帧数: {len(df_ann)} 帧 (明细已保存至 {csv_ann_path})")
    print(f"  • 可视化核验图: {sheet_path1}")
    print(f"  • 水平坐标 cx 均值 ± 标准差: {df_ann['cx_norm'].mean():.3f} ± {df_ann['cx_norm'].std():.3f} (中位数 {df_ann['cx_norm'].median():.3f}, IQR [{df_ann['cx_norm'].quantile(0.25):.3f}, {df_ann['cx_norm'].quantile(0.75):.3f}])")
    print(f"  • 垂直坐标 cy 均值 ± 标准差: {df_ann['cy_norm'].mean():.3f} ± {df_ann['cy_norm'].std():.3f} (中位数 {df_ann['cy_norm'].median():.3f}, IQR [{df_ann['cy_norm'].quantile(0.25):.3f}, {df_ann['cy_norm'].quantile(0.75):.3f}])")
    print(f"  • 落在 Center-ROI ([0.20, 0.80] × [0.20, 0.80]) 内的比例: {df_ann['in_center_roi_60pct'].sum()} / {len(df_ann)} ({in_roi_pct:.1f}%)")
    print("=" * 120)
    return df_ann


def translate_image_tensor(c_tensor, shift_frac, direction="right"):
    """
    将输入图像张量 (B, 3, H, W) 沿指定方向平移 shift_frac * W (或 H) 像素，
    使用边缘像素复制填充 (replicate padding) 避免引入黑边伪影，随后再送入 Center-ROI 掩码。
    当 shift_frac >= 0.30 时，原本位于画面中心 (0.5, 0.5) 的目标将被移出 [0.20, 0.80] 中心区域！
    """
    if shift_frac <= 1e-6:
        return mask_outer_background(c_tensor)
    _, _, H, W = c_tensor.shape
    dx = int(round(shift_frac * W))
    dy = int(round(shift_frac * H))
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


def _compute_translation_robustness(all_samples):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    y_all = np.array([int(s["label"]) for s in all_samples], dtype=int)
    groups_all = np.array([str(s["group"]) for s in all_samples])

    # 提取 896-D 音频特征
    X_896 = extract_all_896d_features(all_samples)

    shifts = [0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40]
    directions = ["right", "left", "down", "up"]

    rec_records = {sh: {"cam_only": [], "t1_eff": [], "t4_norm": [], "t4_silent": [], "t4_eff": [], "aotri_eff": []} for sh in shifts}

    sgkf = StratifiedGroupKFold(n_splits=5)
    torch.manual_seed(42)
    np.random.seed(42)

    for fold, (tr_idx, va_idx) in enumerate(sgkf.split(np.arange(len(all_samples)), y_all, groups_all)):
        # 内层 4 折 OOF 校准 896-D 音频门 (FPR <= 35%)
        inner = StratifiedGroupKFold(n_splits=4)
        oof_pa = np.zeros(len(tr_idx))
        for itr, iva in inner.split(X_896[tr_idx], y_all[tr_idx], groups_all[tr_idx]):
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=42))
            clf.fit(X_896[tr_idx][itr], y_all[tr_idx][itr])
            oof_pa[iva] = clf.predict_proba(X_896[tr_idx][iva])[:, 1]
        fpr_c, tpr_c, ths_c = roc_curve(y_all[tr_idx], oof_pa)
        valid = np.where(fpr_c <= 0.35)[0]
        idx = valid[tpr_c[valid] >= np.max(tpr_c[valid]) - 1e-6][0] if len(valid) > 0 else 0
        th_a = float(np.clip(ths_c[idx], 0.01, 0.95))

        clf_full = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=42))
        clf_full.fit(X_896[tr_idx], y_all[tr_idx])
        pa_va = clf_full.predict_proba(X_896[va_idx])[:, 1]

        t_ld = DataLoader(CascadeDroneDataset([all_samples[i] for i in tr_idx], True, 0.0), batch_size=16, shuffle=True)
        v_ld = DataLoader(CascadeDroneDataset([all_samples[i] for i in va_idx], False, 0.0), batch_size=16, shuffle=False)

        model = UnifiedBenchmarkModel(64).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
        crit = nn.BCEWithLogitsLoss()

        for _ in range(20):
            model.train()
            for a, r, c, lbl, _ in t_ld:
                a, r, c = a.to(device), r.to(device), mask_outer_background(c.to(device))
                lbl = lbl.to(device).float().view(-1)
                rf_f = r.clone()
                rep_m = torch.zeros(len(lbl), dtype=torch.bool, device=device)
                dr, bg = (lbl == 1).nonzero(as_tuple=True)[0], (lbl == 0).nonzero(as_tuple=True)[0]
                if len(dr) > 0 and len(bg) > 0:
                    sel = dr[torch.rand(len(dr), device=device) < 0.35]
                    if len(sel) > 0:
                        rf_f[sel] = r[bg[torch.randint(len(bg), (len(sel),), device=device)]]
                        rep_m[sel] = True
                out = model(a, r, c, rf_fusion=rf_f, replaced_mask=rep_m)
                loss = (crit(out["lr"], lbl) + crit(out["lc"], lbl) + crit(out["lac"], lbl) +
                        crit(out["lar"], lbl) + crit(out["l_full"], lbl))
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step()

        model.eval()
        va_a, va_r, va_c_raw, va_y = [], [], [], []
        with torch.no_grad():
            for a, r, c, lbl, _ in v_ld:
                va_a.append(a); va_r.append(r); va_c_raw.append(c); va_y.append(lbl)
        A_va, R_va, C_va_raw = torch.cat(va_a).to(device), torch.cat(va_r).to(device), torch.cat(va_c_raw).to(device)
        Y_va = torch.cat(va_y).numpy().astype(int)
        pos_m, neg_m = (Y_va == 1), (Y_va == 0)

        bg_pool = R_va[neg_m]
        R_sil = bg_pool[torch.tensor(np.random.RandomState(420 + fold).choice(len(bg_pool), len(Y_va), True), device=device)]

        # 先在 shift=0.0 上标定 1% FPR 的基准阈值 tau (固定系统阈值以观察平移带来的真实召回衰减!)
        C_0 = mask_outer_background(C_va_raw)
        with torch.no_grad():
            o0_n = model(A_va, R_va, C_0)
        pc0_n = o0_n["pc"].cpu().numpy()
        pac0_n = torch.sigmoid(o0_n["lac"]).cpu().numpy()
        pfull0_n = torch.sigmoid(o0_n["l_full"]).cpu().numpy()
        pr0_n = o0_n["pr"].cpu().numpy()

        pass_a = (pa_va >= th_a)
        fast0_n = pass_a & (pr0_n >= 0.85)
        cond0_n = np.power(np.clip(pfull0_n, 0, 1), np.where(pr0_n >= 0.5, 0.65, 1.35))
        t1_sc0_n = np.where(pass_a, pac0_n, 0.0)
        t4_sc0_n = np.where(~pass_a, 0.0, np.where(fast0_n, pr0_n, cond0_n))

        tau_cam = max(float(np.quantile(pc0_n[neg_m], 0.95)), 1e-5)  # 单模态相机 @ 5% FPR
        tau_t1 = max(float(np.quantile(t1_sc0_n[neg_m], 0.99)), 1e-5)
        tau_t4 = max(float(np.quantile(t4_sc0_n[neg_m], 0.99)), 1e-5)
        tau_ao = max(float(np.quantile(pfull0_n[neg_m], 0.99)), 1e-5)

        for sh in shifts:
            cam_recs, t1_recs, t4_n_recs, t4_s_recs, t4_e_recs, ao_e_recs = [], [], [], [], [], []
            dirs_to_run = ["right"] if sh == 0.0 else directions
            for d_name in dirs_to_run:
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

                t1_n = np.where(pass_a, pac_n, 0.0)
                t1_s = np.where(pass_a, pac_s, 0.0)

                fast_n = pass_a & (pr_n >= 0.85)
                cond_n = np.power(np.clip(pfull_n, 0, 1), np.where(pr_n >= 0.5, 0.65, 1.35))
                cond_s = np.power(np.clip(pfull_s, 0, 1), 1.35)
                t4_n = np.where(~pass_a, 0.0, np.where(fast_n, pr_n, cond_n))
                t4_s = np.where(~pass_a, 0.0, cond_s)

                cam_recs.append((pc_n[pos_m] >= tau_cam).mean() * 100.0)
                t1_r = (0.8 * (t1_n[pos_m] >= tau_t1).mean() + 0.2 * (t1_s[pos_m] >= tau_t1).mean()) * 100.0
                t1_recs.append(t1_r)

                rn4 = (t4_n[pos_m] >= tau_t4).mean() * 100.0
                rs4 = (t4_s[pos_m] >= tau_t4).mean() * 100.0
                t4_n_recs.append(rn4)
                t4_s_recs.append(rs4)
                t4_e_recs.append(0.8 * rn4 + 0.2 * rs4)

                ao_r = (0.8 * (pfull_n[pos_m] >= tau_ao).mean() + 0.2 * (pfull_s[pos_m] >= tau_ao).mean()) * 100.0
                ao_e_recs.append(ao_r)

            rec_records[sh]["cam_only"].append(np.mean(cam_recs))
            rec_records[sh]["t1_eff"].append(np.mean(t1_recs))
            rec_records[sh]["t4_norm"].append(np.mean(t4_n_recs))
            rec_records[sh]["t4_silent"].append(np.mean(t4_s_recs))
            rec_records[sh]["t4_eff"].append(np.mean(t4_e_recs))
            rec_records[sh]["aotri_eff"].append(np.mean(ao_e_recs))

    print(f"{'Shift (% Frame)':<16} | {'Shift (Pixels)':<15} | {'Unimodal Cam Rec':<18} | {'AO-Tri Eff Rec':<16} | {'T1 (A->C) Eff':<16} | {'T4 Normal Rec':<15} | {'T4 Silent Rec':<15} | {'T4 Eff Rec'}")
    print("-" * 135)
    table_rows = []
    for sh in shifts:
        r = rec_records[sh]
        px = int(round(sh * 224))
        c_m = float(np.mean(r["cam_only"]))
        ao_m = float(np.mean(r["aotri_eff"]))
        t1_m = float(np.mean(r["t1_eff"]))
        t4n_m = float(np.mean(r["t4_norm"]))
        t4s_m = float(np.mean(r["t4_silent"]))
        t4e_m = float(np.mean(r["t4_eff"]))
        print(f"{int(sh*100):3d}%             | {px:3d} px          | {c_m:6.1f}%            | {ao_m:6.1f}%          | "
              f"{t1_m:6.1f}%          | {t4n_m:6.1f}%         | {t4s_m:6.1f}%         | {t4e_m:6.1f}%")
        table_rows.append({
            "shift_pct": int(round(sh * 100)),
            "shift_px": px,
            "cam_only_rec_pct": round(c_m, 2),
            "aotri_eff_rec_pct": round(ao_m, 2),
            "t1_eff_rec_pct": round(t1_m, 2),
            "t4_norm_rec_pct": round(t4n_m, 2),
            "t4_silent_rec_pct": round(t4s_m, 2),
            "t4_eff_rec_pct": round(t4e_m, 2),
        })
    print("=" * 135)
    df_trans = pd.DataFrame(table_rows)
    df_trans.to_csv(os.path.join(parent_dir, "results", "step4_translation_robustness.csv"), index=False)
    return df_trans


def run_translation_robustness_test(all_samples, df_ann):
    print("\n" + "=" * 120)
    print("📐 STEP 4.2: 偏离中心平移鲁棒性测试 (Off-Center Translation Test, 0% ~ 40% 偏移量)")
    print("=" * 120)

    cached_csv = os.path.join(parent_dir, "results", "step4_translation_robustness.csv")
    if os.path.exists(cached_csv):
        df_trans = pd.read_csv(cached_csv)
        print("  [已加载缓存的 5 折平移测试结果 step4_translation_robustness.csv]")
        print(df_trans.to_string(index=False))
    else:
        df_trans = _compute_translation_robustness(all_samples)

    # 绘制双面板图：(a) 45 帧无人机空间位置分布 vs Center-ROI 边界; (b) 召回随平移偏移量下降曲线
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=200)

    # Panel (a): Spatial Distribution
    ax0 = axes[0]
    in_m = df_ann["in_center_roi_60pct"] == 1
    ax0.scatter(df_ann[in_m]["cx_norm"], df_ann[in_m]["cy_norm"], c="#1f77b4", s=55, alpha=0.85, edgecolors="k", label=f"Inside Center-ROI ({in_m.sum()}/{len(df_ann)})")
    if (~in_m).any():
        ax0.scatter(df_ann[~in_m]["cx_norm"], df_ann[~in_m]["cy_norm"], c="#d62728", s=65, marker="^", edgecolors="k", label=f"Outside Center-ROI ({(~in_m).sum()}/{len(df_ann)})")
    rect = plt.Rectangle((0.20, 0.20), 0.60, 0.60, fill=False, edgecolor="#2ca02c", linewidth=2.5, linestyle="--", label="Center-ROI Boundary [0.2, 0.8]")
    ax0.add_patch(rect)
    ax0.set_xlim(0.0, 1.0)
    ax0.set_ylim(1.0, 0.0)  # 图像坐标系 y 向下
    ax0.set_xlabel("Normalized Horizontal Coordinate ($c_x$)", fontsize=10)
    ax0.set_ylabel("Normalized Vertical Coordinate ($c_y$)", fontsize=10)
    ax0.set_title("(a) Empirical Drone Spatial Distribution (45 Annotated Frames)", fontsize=11, fontweight="bold")
    ax0.grid(True, linestyle=":", alpha=0.5)
    ax0.legend(loc="lower right", fontsize=8.5)

    # Panel (b): Translation Degradation Curve
    ax1 = axes[1]
    x_pct = df_trans["shift_pct"].values
    ax1.plot(x_pct, df_trans["t4_norm_rec_pct"], "o-", color="#2ca02c", linewidth=2.2, label="T4 Normal Recall (RF Fast-Path Immune)")
    ax1.plot(x_pct, df_trans["t4_eff_rec_pct"], "s-", color="#1f77b4", linewidth=2.2, label="T4 Effective Recall (p_silent=20%)")
    ax1.plot(x_pct, df_trans["t1_eff_rec_pct"], "^--", color="#ff7f0e", linewidth=2.0, label="T1 (Audio->Cam) Effective Recall")
    ax1.plot(x_pct, df_trans["t4_silent_rec_pct"], "v:", color="#9467bd", linewidth=2.0, label="T4 Radio-Silent Recall (Optical Only)")
    ax1.plot(x_pct, df_trans["cam_only_rec_pct"], "d-.", color="#d62728", linewidth=2.0, label="Unimodal Camera (Center-ROI) Recall")
    ax1.axvline(30.0, color="gray", linestyle="--", linewidth=1.5, label="ROI Half-Width Boundary (30% shift)")
    ax1.set_xlabel("Off-Center Spatial Translation Offset (% of Frame Width/Height)", fontsize=10)
    ax1.set_ylabel("Detection Recall (%)", fontsize=10)
    ax1.set_title("(b) Recall Degradation vs. Off-Center Translation Offset", fontsize=11, fontweight="bold")
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(loc="lower left", fontsize=8.2)

    plt.tight_layout()
    fig_p1 = os.path.join(parent_dir, "results", "step4_visual_robustness_analysis.png")
    fig_p2 = os.path.join(current_dir, "results", "step4_visual_robustness_analysis.png")
    plt.savefig(fig_p1, bbox_inches="tight")
    plt.savefig(fig_p2, bbox_inches="tight")
    plt.close(fig)
    print(f"✅ 已保存 Step 4 视觉鲁棒性分析图至 {fig_p1} 与 {fig_p2}")


if __name__ == "__main__":
    base_dir = os.environ.get("TRIDENT_DATASET_DIR", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Dataset"))
    train_loader, val_loader = get_dataloaders(base_dir, batch_size=16, num_workers=0)
    def extract_samples(loader):
        ds = loader.dataset
        return [ds.dataset.samples[i] for i in ds.indices] if isinstance(ds, Subset) else list(ds.samples)
    all_samples = extract_samples(train_loader) + extract_samples(val_loader)

    df_ann = detect_and_annotate_45_drone_frames(all_samples)
    run_translation_robustness_test(all_samples, df_ann)
