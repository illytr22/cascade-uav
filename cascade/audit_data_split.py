import os
import sys
import warnings
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

# 确保项目根目录在 sys.path 中
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

warnings.filterwarnings("ignore", category=UserWarning)

from cascade.cascade_dataset import get_dataloaders, CascadeDroneDataset

def audit_dataset_splitting():
    print("="*70)
    print("🔍 数据导入与划分隔离性审计 (Data Leakage & Integrity Audit)")
    print("="*70)
    
    base_dir = os.environ.get("TRIDENT_DATASET_DIR", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Dataset"))
    
    # 调用原有的数据加载逻辑
    train_loader, val_loader = get_dataloaders(base_dir, batch_size=16)
    
    if train_loader is None or val_loader is None:
        print("❌ 错误: 数据加载器返回为空，请检查路径。")
        return

    # 提取各个 loader 中的样本唯一指纹（音频路径）与元数据
    def extract_paths_from_loader(loader):
        paths = set()
        labels = []
        groups = []
        
        dataset = loader.dataset
        if isinstance(dataset, Subset):
            indices = dataset.indices
            base_samples = dataset.dataset.samples
            sub_samples = [base_samples[i] for i in indices]
        elif hasattr(dataset, 'samples'):
            sub_samples = dataset.samples
        else:
            sub_samples = []

        for s in sub_samples:
            audio_path = s.get('audio_path', '')
            paths.add(audio_path)
            labels.append(int(s.get('label', 0)))
            
            if 'group' in s:
                groups.append(str(s['group']))
            elif 'folder' in s:
                groups.append(str(s['folder']))
            elif audio_path:
                groups.append(os.path.basename(os.path.dirname(audio_path)))
            else:
                groups.append("unknown")
                
        return paths, np.array(labels), np.array(groups)

    train_paths, train_labels, train_groups = extract_paths_from_loader(train_loader)
    val_paths, val_labels, val_groups = extract_paths_from_loader(val_loader)

    print(f"\n[基本统计]")
    print(f"  - 训练集样本数: {len(train_paths)} | 类别分布 (0背景 / 1无人机): {np.sum(train_labels==0)} / {np.sum(train_labels==1)}")
    print(f"  - 验证集样本数: {len(val_paths)} | 类别分布 (0背景 / 1无人机): {np.sum(val_labels==0)} / {np.sum(val_labels==1)}")
    
    # 1. 检查交集（数据泄露检查）
    intersection = train_paths.intersection(val_paths)
    print(f"\n[数据泄漏检查 (Data Leakage)]")
    if len(intersection) == 0:
        print("  ✅ 检查通过：训练集与验证集之间没有重叠样本，绝对无数据泄露。")
    else:
        print(f"  ❌ 严重警告：发现 {len(intersection)} 个重叠样本同时出现在训练集和验证集中！")

    # 2. 检查分组隔离性
    train_grp_set = set(train_groups)
    val_grp_set = set(val_groups)
    grp_intersection = train_grp_set.intersection(val_grp_set)
    print(f"\n[录音分组隔离检查 (Group Isolation)]")
    print(f"  - 训练集包含独立分组数: {len(train_grp_set)}")
    print(f"  - 验证集包含独立分组数: {len(val_grp_set)}")
    if len(grp_intersection) == 0:
        print("  ✅ 检查通过：训练集与验证集的分组完全隔离。")
    else:
        print(f"  ⚠️ 注意：有 {len(grp_intersection)} 个录音分组同时出现在训练和验证集中。")

    # 3. 抽样验证真实文件是否存在于磁盘
    print(f"\n[物理文件真实性验证 (Disk Integrity)]")
    sample_checked = 0
    file_errors = 0
    
    # 获取原始数据集对象
    ds_ref = train_loader.dataset.dataset if isinstance(train_loader.dataset, Subset) else train_loader.dataset
    if hasattr(ds_ref, 'samples'):
        check_samples = ds_ref.samples[:5]
    else:
        check_samples = []

    for s in check_samples:
        for modality_key in ['audio_path', 'rf_path', 'video_path']:
            if modality_key in s:
                p = s[modality_key]
                sample_checked += 1
                if not os.path.exists(p):
                    file_errors += 1
                    print(f"  ❌ 文件在磁盘上找不到: {p}")
    
    if file_errors == 0 and sample_checked > 0:
        print(f"  ✅ 检查通过：抽查的 {sample_checked} 个多模态物理文件路径全部真实存在于磁盘上。")
    elif sample_checked == 0:
        print("  ⚠️ 警告：未能定位到样本文件列表进行抽查。")
    else:
        print(f"  ❌ 发现 {file_errors} 个路径在磁盘上丢失。")

    print("="*70)

if __name__ == "__main__":
    audit_dataset_splitting()