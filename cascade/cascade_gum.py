"""
cascade_gmu.py  --  级联 GMU 融合（与 TRIDENT 的 models/ 目录配合使用）

约定（请先核对你的数据集标签方向）：
    y = 1 表示 Drone，y = 0 表示背景。
    如果你的数据集里 0 才是 Drone，请在 DataLoader 之后用 y = 1 - y。

用法示意：
    from models.unimodel_audio import Audio_Net
    from models.unimodel_seq import Visual_ResNet

    enc = [Audio_Net(),                                  # Stage 1: 声学，feat 32 维
           Visual_ResNet('resnet10', m=3),               # Stage 2: RF 频谱，feat 2048 维
           Visual_ResNet('resnet10', m=30)]              # Stage 3: 视觉，feat 2048 维
    model = CascadeGMU(enc, feat_dims=[32, 2048, 2048])

    # 训练：每个“出口”k 都用前 k 级融合后的特征预测，做深度监督
    logits = model(inputs)                               # list，长度 N，每个 [B]
    loss = cascade_loss(logits, y)

    # 推理：逐级唤醒，只对“通过”的样本运行下一级编码器
    p, exit_stage = model.cascade_infer(inputs, taus=[0.1, 0.1])
    P = avg_power(exit_stage, powers=[0.05, 2.0, 15.0])  # 单位 W
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def _feat(out):
    """取编码器返回元组中倒数第二项作为特征，并池化成 [B, D]。
    Audio_Net 的 gp4 已是 [B, D]；GP_VGG / MobileNet 返回的是特征图，需要池化。"""
    f = out[-2]
    if f.dim() > 2:
        f = f.flatten(2).mean(2)
    return f


class CascadeGMU(nn.Module):
    def __init__(self, encoders, feat_dims, hid=128):
        super().__init__()
        assert len(encoders) == len(feat_dims)
        self.N = len(encoders)
        self.encoders = nn.ModuleList(encoders)
        # 每个模态独立的投影和门控打分：不依赖其他模态的维度，
        # 因此增加第 N+1 级传感器时不需要改动已有层（对应图里的 plug & play）
        self.proj = nn.ModuleList([nn.Sequential(nn.Linear(d, hid), nn.ReLU()) for d in feat_dims])
        self.score = nn.ModuleList([nn.Linear(d, 1) for d in feat_dims])
        # 每一级一个出口头，作用于“前 k 级融合后的特征”
        self.heads = nn.ModuleList([nn.Linear(hid, 1) for _ in feat_dims])

    @staticmethod
    def _fuse(h_list, s_list):
        """h_list: k 个 [B, hid]；s_list: k 个 [B, 1]。
        在已出现的模态上做 softmax，等价于对缺失模态做掩码后重新归一化。"""
        z = F.softmax(torch.cat(s_list, dim=1), dim=1)        # [B, k]
        H = torch.stack(h_list, dim=1)                        # [B, k, hid]
        return (z.unsqueeze(-1) * H).sum(dim=1), z

    def forward(self, inputs):
        """训练用：所有模态都给，但第 k 个出口只使用前 k 个模态。返回 N 个 logits。"""
        h_list, s_list, logits = [], [], []
        for k in range(self.N):
            f = _feat(self.encoders[k](inputs[k]))
            h_list.append(self.proj[k](f))
            s_list.append(self.score[k](f))
            fused, _ = self._fuse(h_list, s_list)
            logits.append(self.heads[k](fused).reshape(-1))   # reshape 而不是 squeeze，batch=1 也安全
        return logits

    @torch.no_grad()
    def cascade_infer(self, inputs, taus):
        """逐级推理。taus[k] 是第 k 级的“放行阈值”：P(drone) >= taus[k] 才唤醒下一级。
        返回 (最终 P(drone) [B], 退出级别 [B]，取值 1..N)。"""
        assert len(taus) == self.N - 1
        B, dev = inputs[0].size(0), inputs[0].device
        final = torch.zeros(B, device=dev)
        exit_stage = torch.full((B,), self.N, dtype=torch.long, device=dev)
        idx = torch.arange(B, device=dev)
        h_list, s_list = [], []

        for k in range(self.N):
            f = _feat(self.encoders[k](inputs[k][idx]))       # 只对仍存活的样本运行第 k 级
            h_list.append(self.proj[k](f))
            s_list.append(self.score[k](f))
            fused, _ = self._fuse(h_list, s_list)
            p = torch.sigmoid(self.heads[k](fused)).reshape(-1)

            if k == self.N - 1:
                final[idx] = p
                break
            keep = p >= taus[k]
            drop = ~keep
            final[idx[drop]] = p[drop]
            exit_stage[idx[drop]] = k + 1
            idx = idx[keep]
            if idx.numel() == 0:
                break
            h_list = [h[keep] for h in h_list]
            s_list = [s[keep] for s in s_list]
        return final, exit_stage


def cascade_loss(logits_list, y, weights=None):
    """对每个出口做 BCE 并加权求和。可以给后级更大的权重。"""
    y = y.float().reshape(-1)
    weights = weights or [1.0] * len(logits_list)
    return sum(w * F.binary_cross_entropy_with_logits(l, y) for w, l in zip(weights, logits_list))


def avg_power(exit_stage, powers):
    """平均功耗 = sum_k P_k * (第 k 级处于工作状态的时间占比)。
    第 k 级对退出级别 >= k 的样本是开着的。这里忽略了唤醒延迟和唤醒能耗，
    实测时应当把传感器的启动时间/能耗也算进去。"""
    es = exit_stage.float()
    return sum(P * (es >= (k + 1)).float().mean().item() for k, P in enumerate(powers))


if __name__ == "__main__":
    # 用假的编码器做形状检查（模拟 Audio_Net 风格的返回值：(..., feat, prob)）
    class Dummy(nn.Module):
        def __init__(self, d_in, d_feat):
            super().__init__()
            self.fe = nn.Linear(d_in, d_feat)
            self.cl = nn.Linear(d_feat, 1)

        def forward(self, x):
            f = self.fe(x)
            return f, torch.sigmoid(self.cl(f)).reshape(-1)

    enc = [Dummy(10, 32), Dummy(20, 64), Dummy(30, 64)]
    m = CascadeGMU(enc, [32, 64, 64])
    xs = [torch.randn(8, 10), torch.randn(8, 20), torch.randn(8, 30)]
    ys = torch.randint(0, 2, (8,))
    logits = m(xs)
    print("train logits:", [tuple(l.shape) for l in logits], "loss:", cascade_loss(logits, ys).item())
    m.eval()
    p, es = m.cascade_infer(xs, taus=[0.5, 0.5])
    print("p:", p.shape, "exit stage:", es.tolist(), "avg power:", avg_power(es, [0.05, 2.0, 15.0]))