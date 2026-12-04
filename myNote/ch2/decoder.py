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
        self.attention_norm1 = LayerNorm(args.n_embd)
        self.attention_norm2 = LayerNorm(args.n_embd)
        self.fnn_norm = LayerNorm(args.n_embd)
        
        # 第一个注意力是掩码多头自注意力 is_casual=True
        self.mask_attention = MultiHeadAttention(args, is_casual=True)
        # 第二个注意力是多头注意力，q 来自上一个的输出，k 和 v 是 Encoder 的输出
        self.attention = MultiHeadAttention(args, is_casual=False)
        # FNN
        self.fnn = FNN(args.dim, args.dim, args.dropout)
    
    def forward(self, x, enc_out):
        """enc_out 是 Encoder 的输出"""
        norm_x = self.attention_norm1(x)
        # 掩码自注意力(所以 qkv 都是 norm_x)，残差
        x = x + self.mask_attention.forward(norm_x, norm_x, norm_x)
        
        norm_x = self.attention_norm2(x)
        # 多头注意力，q 是上一个的输出
        h = x + self.attention.forward(norm_x, enc_out, enc_out)
        
        out = h + self.fnn.forward(self.fnn_norm(h))
        return out
    
class Decoder(nn.Module):
    '''解码器'''
    def __init__(self, args):
        super(Decoder, self).__init__() 
        # 一个 Decoder 由 N 个 Decoder Layer 组成
        self.layers = nn.ModuleList([DecoderLayer(args) for _ in range(args.n_layer)])
        self.norm = LayerNorm(args.n_embd)

    def forward(self, x, enc_out):
        for layer in self.layers:
            x = layer(x, enc_out)
        return self.norm(x)
 