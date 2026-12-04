import torch
import torch.nn as nn
import torch.nn.functional as F


class FNN(nn.Module):
    """FNN 前馈神经网络"""

    def __init__(self, dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        # 定义第一层线性变换
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)
        # 第二层线性变换
        self.w2 = nn.Linear(hidden_dim, dim, bias=False)
        # 定义 dropout 防止过拟合
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x先通过第一层线性变换 + RELU激活函数
        # 最后通过第二层线性变换 + dropout层
        return self.dropout(self.w2(F.relu(self.w1(x))))
