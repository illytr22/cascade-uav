import os
import glob
import numpy as np
import torch
import torchaudio
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import StratifiedGroupKFold

import warnings
warnings.filterwarnings("ignore", category=UserWarning)

# ==========================================
# 1. 数据扫描与严格对齐 (Data Alignment)
# ==========================================
def collect_aligned_samples(base_dir):
    """
    扫描目录，提取严格对齐的三模态样本。
    返回 samples 列表，每个元素包含完整路径、标签和 group 信息。
    """
    samples = []
    splits = ['Train', 'Validation', 'Test']
    classes = ['Drone', 'Background']
    
    for split in splits:
        for cls in classes:
            audio_dir = os.path.join(base_dir, 'Audio', split, cls)
            if not os.path.exists(audio_dir):
                continue
                
            group_folders = os.listdir(audio_dir)
            for group_name in group_folders:
                group_path = os.path.join(audio_dir, group_name)
                if not os.path.isdir(group_path):
                    continue
                
                wav_files = glob.glob(os.path.join(group_path, '*.wav'))
                for wav_file in wav_files:
                    clip_id = os.path.basename(wav_file).split('.')[0]
                    
                    rf_folder = os.path.join(base_dir, 'RF_Spectrograms', split, cls, group_name)
                    video_folder = os.path.join(base_dir, 'Video', split, cls, group_name)
                    
                    rf_files = glob.glob(os.path.join(rf_folder, '**', f'{clip_id}_frame_*.jpg'), recursive=True)
                    video_files = glob.glob(os.path.join(video_folder, '**', f'{clip_id}_frame_*.jpg'), recursive=True)
                    
                    if len(rf_files) > 0 and len(video_files) > 0:
                        samples.append({
                            'clip_id': clip_id,
                            'group': group_name,
                            'label': 1 if cls == 'Drone' else 0,
                            'audio_path': wav_file,
                            'rf_paths': sorted(rf_files),
                            'video_paths': sorted(video_files)
                        })
    return samples

# ==========================================
# 2. PyTorch Dataset 与规范化特征提取
# ==========================================
class CascadeDroneDataset(Dataset):
    def __init__(self, samples, is_train=True, modality_dropout_rate=0.0, target_sr=16000):
        self.samples = samples
        self.is_train = is_train
        # 默认关闭模态丢弃，避免破坏后级 BatchNorm 运行统计
        self.modality_dropout_rate = modality_dropout_rate
        self.target_sr = target_sr
        
        # 将变换器在初始化阶段构建好，避免 __getitem__ 中反复构建的开销
        self.mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=self.target_sr,
            n_mels=128,
            n_fft=1024,
            hop_length=512
        )
        self.db_transform = torchaudio.transforms.AmplitudeToDB(stype="power", top_db=80.0)
        
        # 图像处理流水线
        self.img_transform = T.Compose([
            T.Resize((224, 224)),
            T.ToTensor()
        ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        # --- 1. 读取并规范化音频 (Log-Mel + Per-sample Standardization) ---
        waveform, sr = torchaudio.load(sample['audio_path'])
        
        # 转换为单声道
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)
            
        # 统一采样率，消除采样率捷径
        if sr != self.target_sr:
            waveform = torchaudio.functional.resample(waveform, orig_freq=sr, new_freq=self.target_sr)
            
        # 对数 Mel 频谱转换
        mel = self.mel_transform(waveform)
        db_mel = self.db_transform(mel)
        
        # 逐样本标准化，消除绝对响度与底噪偏差
        audio_feat = (db_mel - db_mel.mean()) / (db_mel.std() + 1e-6)
        
        # 统一时间轴长度至 128
        if audio_feat.shape[2] > 128:
            audio_feat = audio_feat[:, :, :128]
        else:
            pad_amount = 128 - audio_feat.shape[2]
            audio_feat = torch.nn.functional.pad(audio_feat, (0, pad_amount))
            
        # --- 2. 读取 RF 与 Video 图像 ---
        rf_img = Image.open(sample['rf_paths'][0]).convert('RGB')
        rf_feat = self.img_transform(rf_img)
        
        vid_img = Image.open(sample['video_paths'][0]).convert('RGB')
        video_feat = self.img_transform(vid_img)
        
        label = torch.tensor(sample['label'], dtype=torch.float32)
        
        # --- 3. 模态可用性掩码 ---
        audio_active, rf_active, video_active = 1.0, 1.0, 1.0
        if self.is_train and self.modality_dropout_rate > 0.0:
            rand_val = np.random.rand()
            if rand_val < self.modality_dropout_rate:
                rf_feat = torch.zeros_like(rf_feat)
                video_feat = torch.zeros_like(video_feat)
                rf_active, video_active = 0.0, 0.0
            elif rand_val < self.modality_dropout_rate * 2:
                video_feat = torch.zeros_like(video_feat)
                video_active = 0.0
                
        mask = torch.tensor([audio_active, rf_active, video_active], dtype=torch.float32)
        
        return audio_feat, rf_feat, video_feat, label, mask

# ==========================================
# 3. 基于 StratifiedGroupKFold 的严格划分
# ==========================================
def get_dataloaders(base_dir, batch_size=16, num_workers=2):
    samples = collect_aligned_samples(base_dir)
    print(f"总共对齐了 {len(samples)} 个样本。")
    
    X = np.arange(len(samples))
    y = np.array([s['label'] for s in samples], dtype=int)
    groups = np.array([s['group'] for s in samples])
    
    # 采用分层组交叉验证，在组隔离的同时平衡类别分布
    sgkf = StratifiedGroupKFold(n_splits=5)
    train_idx, val_idx = next(sgkf.split(X, y, groups))
    
    train_samples = [samples[i] for i in train_idx]
    val_samples = [samples[i] for i in val_idx]
    
    # 严格断言不存在组泄漏
    train_groups = set(s['group'] for s in train_samples)
    val_groups = set(s['group'] for s in val_samples)
    assert train_groups.isdisjoint(val_groups), "警告：存在组级别的数据泄露！"
    
    print(f"Train size: {len(train_samples)}, Validation size: {len(val_samples)}")
    
    # 默认 modality_dropout_rate=0.0，保持干净训练
    train_dataset = CascadeDroneDataset(train_samples, is_train=True, modality_dropout_rate=0.0)
    val_dataset = CascadeDroneDataset(val_samples, is_train=False, modality_dropout_rate=0.0)
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True, 
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=batch_size, 
        shuffle=False, 
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )
    
    return train_loader, val_loader

if __name__ == "__main__":
    base_directory = os.environ.get("TRIDENT_DATASET_DIR", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Dataset")) 
    train_loader, val_loader = get_dataloaders(base_directory, batch_size=4, num_workers=0)
    
    for aud, rf, vid, labels, masks in train_loader:
        print("Audio shape:", aud.shape, "| Range: [{:.2f}, {:.2f}]".format(aud.min().item(), aud.max().item()))
        print("RF shape:", rf.shape)
        print("Video shape:", vid.shape)
        print("Labels:", labels)
        print("Modality Masks:", masks[0].tolist())
        break