import torch.nn as nn

from model.attention import build_attention
from model.layers import FeedForward, RMSNorm


class Block(nn.Module):
    """One transformer block: pre-norm attention + pre-norm FFN, each wrapped in
    a residual connection. Swapping config.attention_type swaps the attention
    mechanism without touching anything else here."""

    def __init__(self, config):
        super().__init__()
        self.attn_norm = RMSNorm(config.dim)
        self.attn = build_attention(config)
        self.ffn_norm = RMSNorm(config.dim)
        self.ffn = FeedForward(config)

    def forward(self, x, return_attn=False):
        attn_out, attn = self.attn(self.attn_norm(x), return_attn=return_attn)
        x = x + attn_out
        x = x + self.ffn(self.ffn_norm(x))
        return x, attn
