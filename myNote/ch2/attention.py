# 缩放点积注意力

"""
先假设有一个 batch 的输入序列：
- B：批大小，即一次处理多少条序列。
- L：当前张量的序列轴长度，即 token 数。源序列用 S，目标序列用 T。
- D：输入中每个 token 的特征维度。
- d_k：每个 Query 和 Key 的特征维度，每个 token 对应的 Query 向量和 Key 向量的维度。
- d_v：每个 Value 的特征维度，每个 token 对应的 Value 向量的维度。

注意力机制的输入是
    - query_input:(B, L_q, D),
    - key_input:(B, L_kv, D),
    - value_input:(B, L_kv, D),
然后它们分别与 W_q:(D, d_k), W_k:(D, d_k), W_v:(D, d_v) 相乘，
得到了各自的投影: Q:(B, L_q, d_k), K:(B, L_kv, d_k), V:(B, L_kv, d_v)，它们就作为这里attention的输入；

"""

import math
import torch
import torch.nn as nn
from torch import Tensor


def attention(Q: Tensor, K: Tensor, V: Tensor, dropout=None):
    """
    注意力机制简要示例
    args:
    Q: 查询值矩阵 (B, L_q, d_k)
    K: 键值矩阵 (B, L_kv, d_k)
    V: 真值矩阵 (B, L_kv, d_v)
    """

    d_k = Q.size(-1)

    # 计算 q 与 k 的内积，并且缩放；这里通过 transpose 对 k 进行转置
    # K.transpose(-2, -1) 得到 (B, d_k, L_kv)
    # score:(B, L_q, L_kv) 是注意力分数，(b, i, j) 代表了在序列 b 中，Q 的 token_i 对 K 的 token_j 的注意力分数
    score = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)  # 注意力分数

    # softmax
    p_atten = score.softmax(-1)  # 在最后一维度做softmax

    if dropout is not None:
        p_atten = dropout(p_atten)

    # output:(B, L_q, d_v)
    output = torch.matmul(p_atten, V)
    return output, p_atten

    # note
    """
    1. permute 与 transpose
    transpose(dim0, dim1) 的含义是：交换 dim0 和 dim1 这两个维度。
    permute() 按照参数指定顺序重新排列所有维度。
    
    2. 多维 matmul：最后两维相乘，前面维度要能匹配或广播
    对于两个维度都不少于 2 的张量，可以这样理解 torch.matmul(A, B)：
        1）最后两个维度当作矩阵维度，遵循矩阵乘法规则：`(m, n) @ (n, p) → (m, p)`。
        2）前面的维度当作批次维度，双方必须相等，或者能够按照广播规则匹配。
    """


# 多头注意力

from dataclasses import dataclass


@dataclass
class ModelArgs:
    """
    args:
        n_layer: Encoder 的层数
        D: 原始输入的维度，也是残差流的维度
        D_attn: 注意力投影的总宽度，也是注意力输出和 FNN 使用的特征维度
        n_head: 注意力头数
        max_seq_len: 最大输入序列长度
        vocab_size: 词表大小
    """

    n_layer: int = 6
    D: int = 512
    D_attn: int = 512
    n_head: int = 8
    dropout: float = 0.1
    max_seq_len: int = 1024
    vocab_size: int = 10000


"""
多头注意力可以理解为：同时运行 n_head 个单头注意力，每个头有自己的一组 W_q、W_k、W_v；
为了并行计算，使用 3 个组合后的 W_q, W_k, W_v，来替代 3*n_head 个 W
"""


class MultiHeadAttention(nn.Module):
    def __init__(self, args: ModelArgs, is_casual=False):
        super().__init__()

        # 注意力投影总宽度 D_attn 必须是头数量 n_head 的整数倍
        assert args.D_attn % args.n_head == 0

        self.d_h = args.D_attn // args.n_head  # 本实现中 d_k = d_v = d_h
        self.n_head = args.n_head

        # 创建 wq, wk, wv 三个投影矩阵；为了并行计算，创建的是拼接后的矩阵
        self.wq = nn.Linear(args.D, self.n_head * self.d_h, bias=False)
        self.wk = nn.Linear(args.D, self.n_head * self.d_h, bias=False)
        self.wv = nn.Linear(args.D, self.n_head * self.d_h, bias=False)

        # 输出权重矩阵，是注意力计算结束后，对各头输出做一次线性变换的可学习参数
        self.wo = nn.Linear(self.n_head * self.d_h, args.D_attn, bias=False)
        # 注意力的 dropout
        self.attn_dropout = nn.Dropout(args.dropout)
        # 残差连接的 dropout
        self.resid_dropout = nn.Dropout(args.dropout)

        # 创建上三角，作为掩码矩阵，用于遮蔽未来的分数信息
        self.is_casual = is_casual
        if is_casual:
            mask = torch.full((1, 1, args.max_seq_len, args.max_seq_len), float("-inf"))
            mask = torch.triu(mask, diagonal=1)
            # 注册为模型的缓冲区, 它告诉 PyTorch，`mask` 是模型状态的一部分，但不是需要训练的参数。
            self.register_buffer("mask", mask)

    def forward(self, query_input: Tensor, key_input: Tensor, value_input: Tensor):
        # - query_input:(B, L_q, D),
        # - key_input:(B, L_kv, D),
        # - value_input:(B, L_kv, D),

        # 获取批次大小、Query 长度和 Key/Value 共有的长度
        B, L_q, _ = query_input.shape
        L_kv = key_input.size(1)

        # 分别投影, ( , , D) -> ( , , D_attn)
        Q, K, V = self.wq(query_input), self.wk(key_input), self.wv(value_input)

        # 拆头 (B, L, D_attn) -> (B, L, n_head, d_h),
        # 然后调整 L 和 n_head 两个维度的位置，得到 (B, n_head, L, d_h)
        Q = Q.view(B, L_q, self.n_head, self.d_h)
        K = K.view(B, L_kv, self.n_head, self.d_h)
        V = V.view(B, L_kv, self.n_head, self.d_h)
        Q = Q.transpose(1, 2)
        K = K.transpose(1, 2)
        V = V.transpose(1, 2)

        # scores: (B, n_head, L_q, L_kv)
        scores = torch.matmul(Q, K.transpose(-1, -2)) / math.sqrt(self.d_h)

        # 掩码自注意力必须掩码
        if self.is_casual:
            assert hasattr(self, "mask")
            mask = self.get_buffer("mask")
            scores = scores + mask[:, :, :L_q, :L_q]

        scores = scores.softmax(dim=-1)
        # 做 dropout
        scores = self.attn_dropout(scores)

        # output: (B, n_head, L_q, d_h)
        output = torch.matmul(scores, V)
        # 把多头拼接起来
        # 先 (B, n_head, L_q, d_h) -> (B, L_q, n_head, d_h)
        # 然后拼接头
        # contiguous 函数用于重新开辟一块新内存存储，因为Pytorch设置先transpose再view会报错，
        # 因为view直接基于底层存储得到，然而transpose并不会改变底层存储，因此需要额外存储
        output = (
            output.transpose(1, 2).contiguous().view(B, L_q, self.n_head * self.d_h)
        )

        # 最终投影回残差流
        # 这个 MultiHeadAttention 类本身没有做残差相加：它只返回处理后的 output。实际的 x + output 通常由外层 Transformer 模块完成。
        output = self.wo(output)  # 线性投影
        output = self.resid_dropout(output)
        return output
