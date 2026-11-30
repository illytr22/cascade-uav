import torch
import torch.nn as nn
from cascade.train import EnhancedLightweightEncoder

class LateFusion3Modal(nn.Module):
    """真正的常开 Late Fusion 基线：各模态独立提取特征，最后拼接全连接"""
    def __init__(self, feature_dim=64):
        super().__init__()
        self.audio_encoder = EnhancedLightweightEncoder(1, feature_dim)
        self.rf_encoder = EnhancedLightweightEncoder(3, feature_dim)
        self.video_encoder = EnhancedLightweightEncoder(3, feature_dim)
        self.classifier = nn.Sequential(
            nn.Linear(feature_dim * 3, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 1)
        )

    def forward(self, audio, rf, video):
        f_a = self.audio_encoder(audio)
        f_r = self.rf_encoder(rf)
        f_v = self.video_encoder(video)
        features = torch.cat([f_a, f_r, f_v], dim=1)
        logits = self.classifier(features)
        return logits.view(-1)

# TODO: 之后还可以补充一个带有真实 GMU 门控权重交叉乘加的 ConstantGMU3Modal 作为更强的基线。