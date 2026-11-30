import numpy as np
from sklearn.metrics import roc_auc_score, f1_score, confusion_matrix
from sklearn.utils import resample

def diagnose_stage_auroc(all_labels, logits_a, logits_ar, logits_full):
    """计算各级出口的独立 AUROC，诊断第三级是否真的无效"""
    print("\n--- 独立出口 AUROC 诊断 ---")
    auc_a = roc_auc_score(all_labels, logits_a)
    auc_ar = roc_auc_score(all_labels, logits_ar)
    auc_full = roc_auc_score(all_labels, logits_full)
    print(f"Stage 1 (Audio Only) AUROC: {auc_a:.4f}")
    print(f"Stage 2 (Audio + RF) AUROC: {auc_ar:.4f}")
    print(f"Stage 3 (All Modalities) AUROC: {auc_full:.4f}")
    
    if auc_full <= auc_ar + 0.01:
        print("⚠️ 警告: 第三级 (Video) 几乎没有带来区分度增益，需要检查视觉特征提取器或视频数据质量！")
    if auc_a < 0.75:
        print("⚠️ 警告: 第一级 (Audio) 过滤能力太弱，会导致海量背景唤醒后续高功耗传感器。")

def calculate_bootstrap_metrics(y_true, y_pred, group_ids, n_iterations=1000, window_stride_sec=1.0):
    """
    按录音分组 (group_ids) 进行 Bootstrap 重采样，计算置信区间。
    假设模型每 window_stride_sec 秒进行一次推断，计算每小时误报次数 (FA/hour)。
    """
    unique_groups = np.unique(group_ids)
    f1_scores = []
    fa_per_hours = []
    
    # 将先验调整为 5%：这里简化处理，实际需要更复杂的按比例重采样来严格控制 5%
    # 为了快速诊断，我们在重采样后的分布上直接计算指标
    
    for _ in range(n_iterations):
        # 1. 按组重采样 (避免破坏同一段录音的时间连续性假设)
        sampled_groups = resample(unique_groups)
        
        # 2. 提取采样到的组的样本
        sample_indices = []
        for g in sampled_groups:
            sample_indices.extend(np.where(group_ids == g)[0])
            
        y_true_b = y_true[sample_indices]
        y_pred_b = y_pred[sample_indices]
        
        # 3. 计算 F1
        f1 = f1_score(y_true_b, y_pred_b)
        f1_scores.append(f1)
        
        # 4. 计算 FA/hour
        tn, fp, fn, tp = confusion_matrix(y_true_b, y_pred_b, labels=[0, 1]).ravel()
        # 总时长(小时) = 样本数 * 步长(秒) / 3600
        total_hours = len(y_true_b) * window_stride_sec / 3600.0
        fa_per_hour = fp / total_hours if total_hours > 0 else 0
        fa_per_hours.append(fa_per_hour)
        
    f1_scores = np.array(f1_scores)
    fa_per_hours = np.array(fa_per_hours)
    
    print("\n--- 95% 置信区间 (Bootstrap n=1000) ---")
    print(f"F1-Score: {np.mean(f1_scores):.4f} (95% CI: {np.percentile(f1_scores, 2.5):.4f} - {np.percentile(f1_scores, 97.5):.4f})")
    print(f"FA/hour (误报/小时): {np.mean(fa_per_hours):.1f} (95% CI: {np.percentile(fa_per_hours, 2.5):.1f} - {np.percentile(fa_per_hours, 97.5):.1f})")