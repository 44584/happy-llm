import torch
import torch.nn as nn

from layerNorm import LayerNorm
from attention import MultiHeadAttention, ModelArgs
from fnn import FNN

"""
Encoder 只处理源序列；
"""


class EncoderLayer(nn.Module):
    """每个 Encoder Layer 包括一个注意力层和一个前馈神经网络"""

    def __init__(self, args: ModelArgs):
        super().__init__()
        # 一个 Encoder Layer 有两个LayerNorn，分别在 Attention 和 FNN 前
        self.attention_norm = LayerNorm(args.D)
        # Encoder 不需要掩码
        self.attention = MultiHeadAttention(args, is_casual=False)
        self.fnn_norm = LayerNorm(args.D)
        self.fnn = FNN(args.D_attn, args.D_attn, args.dropout)

    def forward(self, x):
        # 层归一化
        norm_x = self.attention_norm(x)
        # 自注意力 + 残差
        h = x + self.attention.forward(norm_x, norm_x, norm_x)
        # 再经过 FNN
        out = h + self.fnn.forward(self.fnn_norm(h))
        return out


class Encoder(nn.Module):
    """Encoder 块，由 n_layer 个 Encoder Layer 组成"""

    def __init__(self, args: ModelArgs):
        super().__init__()
        # n_layer 层
        self.layers = nn.ModuleList([EncoderLayer(args) for _ in range(args.n_layer)])
        self.norm = LayerNorm(args.D)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return self.norm(x)
