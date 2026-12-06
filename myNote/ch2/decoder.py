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
        """x 是目标侧隐藏表示 (B, T, D)，enc_out 是源序列经过 Encoder 得到的表示 (B, S, D)。

        T 是当前目标序列长度，S 是源序列长度，两者可以不同。
        """
        norm_x = self.attention_norm1(x)
        # 掩码自注意力的三个输入都是目标侧的 norm_x，分数矩阵的最后两维是 (T, T)。
        # 因果掩码让每个目标位置只能看到自己和之前的目标位置，随后加上残差。
        x = x + self.mask_attention.forward(norm_x, norm_x, norm_x)
        
        norm_x = self.attention_norm2(x)
        # 交叉注意力，query_input 是上一个的输出 norm_x，形状为 (B, T, D)
        # key_input 和 value_input 都是 enc_out，形状为 (B, S, D)。
        # 分数矩阵的最后两维是 (T, S)，每个目标位置从源序列读取信息，输出仍有 T 个位置。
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
        """x 是目标侧输入的向量表示，enc_out 是 Encoder 对源序列的输出。

        训练时，上游将正确的目标序列右移一位后转成向量。
        例如输入 [BOS, 我, 爱, 你]，监督标签是 [我, 爱, 你, EOS]。
        推理时，上游从 [BOS] 开始，把已生成的 token 接到目标前缀后面，再转成向量。
        同一个源序列只编码一次，各解码层和各生成步都复用同一份 enc_out。
        """
        for layer in self.layers:
            x = layer(x, enc_out)
        return self.norm(x)
 