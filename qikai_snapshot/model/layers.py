import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    """Like LayerNorm but no mean-centering and no bias: just rescale each vector
    by its root-mean-square, then apply a learned per-channel scale."""

    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        rms = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return x * rms * self.weight


class FeedForward(nn.Module):
    """Standard transformer FFN: dim -> ffn_dim -> dim with a GELU in between."""

    def __init__(self, config):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(config.dim, config.ffn_dim),
            nn.GELU(),
            nn.Linear(config.ffn_dim, config.dim),
            nn.Dropout(config.dropout),
        )

    def forward(self, x):
        return self.net(x)
