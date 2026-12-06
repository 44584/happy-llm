import torch
import torch.nn as nn
import torch.nn.functional as F

from attention import ModelArgs
from positionalEncoding import PositionalEncoding
from encoder import Encoder
from decoder import Decoder


class Transformer(nn.Module):

    def __init__(self, args: ModelArgs):
        super().__init__()

        # 必须有 词表大小 和 最大输入 token 序列长度
        assert args.vocab_size is not None
        assert args.max_seq_len is not None

        self.args = args

        # wte是嵌入模型，每行就是一个token；也就是对词表中每个 token 打一个分
        self.wte = nn.Embedding(args.vocab_size, args.D)
        self.wpe = PositionalEncoding(args)
        self.drop = nn.Dropout(args.dropout)
        self.encoder = Encoder(args)
        self.decoder = Decoder(args)

        # 最后的线性层，输入是 D，输出是 vocab_size
        self.lm_head = nn.Linear(args.D, args.vocab_size)

        # 初始化所有权重
        self.apply(self._init_weights)

        # 查看所有参数的数量
        print("number of parameters: %.2fM" % (self.get_num_params() / 1e6,))

    def get_num_params(self, non_embedding=False):
        """
        统计模型的参数数量
        non_embedding: 是否统计 embedding 的参数
        """
        n_params = sum(p.numel() for p in self.parameters())
        # 如果不统计 embedding 的参数，就减去
        if non_embedding:
            n_params -= self.wte.weight.numel()
        return n_params

    def _init_weights(self, module):
        """初始化权重"""
        # 线性层和 Embedding 层初始化为正则分布
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        """
        idx: (B, L, 1) 为输入；
        targets: (B, L) 为目标序列，保存的是正确 token 的 ID，用于计算 loss
        """

        device = idx.device
        b, t = idx.size()
        assert (
            t <= self.args.max_seq_len
        ), f"不能计算该序列，该序列长度为 {t}, 最大序列长度只有 {self.args.max_seq_len}"

        # idx 先通过 Embedding 层，(B, L, 1) -> (B, L, D)
        tok_emb = self.wte(idx)
        # 再添加位置编码
        pos_emb = self.wpe(tok_emb)
        # dropout
        x = self.drop(pos_emb)

        # 然后通过encoder
        enc_out = self.encoder(x)

        # 再通过decoder
        x = self.decoder(x, enc_out)

        if targets is not None:
            # logits:(B, L, vocab_size) 是模型给词表中每个候选 token 打出的原始分数。
            logits = self.lm_head(x)
            # 训练阶段，计算 loss
            # logits：  (B, L, V) → (B × L, V)
            # targets： (B, L)    → (B × L,)
            # ignore_index=-1 的作用：如果 targets 中某个位置被标记为 -1，计算损失时就跳过这个位置
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1
            )
        else:
            # 推理阶段，只需要logits
            # 最后一个位置的 logits 是对“下一个待生成的 token”的所有候选 token 打分。
            # 通常只需要最后一个位置的 logits 来预测下一个 token
            # x[:, [-1], :]  → (B, 1, D)   x[:, -1, :]    → (B, D)
            logits = self.lm_head(x[:, [-1], :])
            loss = None
        return logits, loss
