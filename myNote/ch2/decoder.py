import torch
import torch.nn as nn

from layerNorm import LayerNorm
from attention import MultiHeadAttention, ModelArgs
from fnn import FNN

class DecoderLayer(nn.Module):
    """每个解码层由两个注意力和一个 FNN 组成"""
    def __init__(self, args:ModelArgs):
        super().__init__()
        # 3 个 LayerNorm
        self.attention_norm1 = LayerNorm(args.D)
        self.attention_norm2 = LayerNorm(args.D)
        self.fnn_norm = LayerNorm(args.D)
        
        # 第一个注意力是掩码多头自注意力 is_casual=True
        self.mask_attention = MultiHeadAttention(args, is_casual=True)
        # 第二个注意力是多头注意力，query_input 来自上一个的输出，key_input 和 value_input 是 Encoder 的输出
        self.attention = MultiHeadAttention(args, is_casual=False)
        # FNN
        self.fnn = FNN(args.D_attn, args.D_attn, args.dropout)
    
    def forward(self, x, enc_out):
        """enc_out 是 Encoder 的输出"""
        norm_x = self.attention_norm1(x)
        # 掩码自注意力(所以 query_input、key_input、value_input 都是 norm_x)，残差
        x = x + self.mask_attention.forward(norm_x, norm_x, norm_x)
        
        norm_x = self.attention_norm2(x)
        # 交叉注意力，query_input 是上一个的输出 norm_x，形状为 (B, T, D)
        # key_input 和 value_input 都是 enc_out，形状为 (B, S, D)
        h = x + self.attention.forward(norm_x, enc_out, enc_out)
        
        out = h + self.fnn.forward(self.fnn_norm(h))
        return out
    
class Decoder(nn.Module):
    '''解码器'''
    def __init__(self, args):
        super(Decoder, self).__init__() 
        # 一个 Decoder 由 n_layer 个 Decoder Layer 组成
        self.layers = nn.ModuleList([DecoderLayer(args) for _ in range(args.n_layer)])
        self.norm = LayerNorm(args.D)

    def forward(self, x, enc_out):
        for layer in self.layers:
            x = layer(x, enc_out)
        return self.norm(x)
 