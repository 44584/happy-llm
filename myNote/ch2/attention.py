# 缩放点积注意力

"""
先假设有一个 batch 的输入序列：
- B：批大小，即一次处理多少条序列。
- L：每条序列的长度，即 token 数。
- d_model：输入中每个 token 的特征维度。
- d_k：每个 Query 和 Key 的特征维度，每个 token 对应的 Query 向量和 Key 向量的维度。
- d_v：每个 Value 的特征维度，每个 token 对应的 Value 向量的维度。

自注意力机制的输入是 X:(B, L, d_model),
然后 X 分别与 W_q:(d_model, d_k), W_k:(d_model, d_k), W_v:(d_model, d_v) 相乘，
得到了query:(B, L, d_k), key:(B, L, d_k), value:(B, L, d_v)，它们就作为这里attention的输入；

"""

import math
import torch
import torch.nn as nn
from torch import Tensor


def attention(query: Tensor, key: Tensor, value: Tensor, dropout=None):
    """
    args:
    query: 查询值矩阵 (B, L, d_k)
    key: 键值矩阵 (B, L, d_k)
    value: 真值矩阵 (B, L, d_v)
    """

    d_k = query.size(-1)

    # 计算q与k的内积，并且缩放；这里通过transpose对k进行转置
    # key.transpose(-2, -1) 得到 (B, d_k, L)
    # score:(B, L, L) 是注意力分数，(b, i,j) 代表了在序列b中，Q 的 token_i 对 K 的 token_j 的注意力分数
    score = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)  # 注意力分数

    # softmax
    p_atten = score.softmax(-1)  # 在最后一维度做softmax

    if dropout is not None:
        p_atten = dropout(p_atten)

    # output:(B, L, d_v)
    output = torch.matmul(p_atten, value)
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
