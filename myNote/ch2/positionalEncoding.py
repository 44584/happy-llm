import torch
import torch.nn as nn
import math

from attention import ModelArgs

class PositionalEncoding(nn.Module):
    """位置编码模块"""
    def __init__(self, args:ModelArgs) -> None:
        super().__init__()
        
        # 先得到一个 (max_seq_len, D) 的 tensor
        pe = torch.zeros(args.max_seq_len, args.D)
        # 先按照位置，填充上 0 - max_sea_len，得到 (4, )；然后在第 1 维插入一个大小为 1 的维度，把它变成一列，得到形状 (4, 1)
        position = torch.arange(0, args.max_seq_len).unsqueeze(1)
        # 计算 theta
        div_term = torch.exp(
            torch.arange(0, args.D, 2)*-(math.log(10000.0)/args.D)
        )
        # 分别计算 sin, cos 的结果
        pe[:, 0::2] = torch.sin(position*div_term)
        pe[:, 1::2] = torch.cos(position*div_term)
        
        # pe 从 (max_seq_len, D) -> (1, max_seq_len, D) 
        pe = pe.unsqueeze(0)
        self.register_buffer("pe", pe)
        
    def forward(self, x):
        # 把 pe 加到 embedding 上
        x = x + self.pe[:, : x.size(1)].requires_grad_(False)
        return x