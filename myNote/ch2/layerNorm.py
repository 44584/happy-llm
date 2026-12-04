import torch
import torch.nn as nn
from torch import Tensor


class LayerNorm(nn.Module):
    """层归一化"""

    def __init__(self, features, eps=1e-6):
        super().__init__()
        # 两个可学习的向量，分别用于缩放和平移
        self.a_2 = nn.Parameter(torch.ones(features))
        self.b_2 = nn.Parameter(torch.zeros(features))
        self.eps = eps

    def forward(self, x: Tensor):
        # x: (B, L, dim)
        # 为每个样本，求所有维度的均值和方差
        # mean: (B, L, 1)
        mean = x.mean(-1, keepdim=True)
        # std: (B, L, 1)
        std = x.std(-1, keepdim=True)

        # x - mean 发生了广播
        # a_2 和 b_2 通过广播应用到每个样本、每个位置
        return self.a_2 * (x - mean) / (std + self.eps) + self.b_2
