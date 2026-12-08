import torch
import torch.nn as nn
import torch.nn.functional as F


class StandardAttention(nn.Module):
    """Vanilla causal multi-head self-attention. Used as the baseline to compare
    differential attention against -- same dim/n_heads/head_dim, so any
    difference in results comes from the attention mechanism, not model size."""

    def __init__(self, config):
        super().__init__()
        self.n_heads = config.n_heads
        self.head_dim = config.head_dim
        inner_dim = self.n_heads * self.head_dim

        self.q_proj = nn.Linear(config.dim, inner_dim)
        self.k_proj = nn.Linear(config.dim, inner_dim)
        self.v_proj = nn.Linear(config.dim, inner_dim)
        self.out_proj = nn.Linear(inner_dim, config.dim)

        self.dropout_p = config.dropout
        self.resid_dropout = nn.Dropout(config.dropout)

    def forward(self, x, return_attn=False):
        B, T, _ = x.shape
        H, D = self.n_heads, self.head_dim

        q = self.q_proj(x).view(B, T, H, D).transpose(1, 2)  # (B, H, T, D)
        k = self.k_proj(x).view(B, T, H, D).transpose(1, 2)
        v = self.v_proj(x).view(B, T, H, D).transpose(1, 2)

        if return_attn:
            # The fused SDPA kernel below never materializes attention weights,
            # so when the gate needs them for entropy, fall back to the plain
            # manual computation (slower, only used for inspection, never training).
            scale = D ** -0.5
            causal_mask = torch.triu(torch.full((T, T), float("-inf"), device=x.device), diagonal=1)
            attn = torch.softmax((q @ k.transpose(-2, -1)) * scale + causal_mask, dim=-1)
            out = attn @ v
        else:
            attn = None
            # SDPA = fused, memory-efficient causal attention (flash-attention-style kernel).
            out = F.scaled_dot_product_attention(
                q, k, v,
                is_causal=True,
                dropout_p=self.dropout_p if self.training else 0.0,
            )

        out = out.transpose(1, 2).contiguous().view(B, T, H * D)
        return self.resid_dropout(self.out_proj(out)), attn


class DifferentialAttention(nn.Module):
    """Differential attention (Ye et al. 2024, arXiv:2410.05258):

        out = (softmax(q1 k1^T / sqrt(d)) - lambda * softmax(q2 k2^T / sqrt(d))) @ v

    Two independent attention maps are computed and subtracted before weighting
    V, which cancels out attention noise common to both maps and sharpens focus
    on the signal that differs between them.

    This uses six separate full-size projections (q1, k1, q2, k2, v, out) rather
    than the paper's trick of computing q1/q2 (and k1/k2) as one double-width
    projection split in half. That's simpler to read but means this block has
    more attention parameters than both a standard block and the paper's own
    formulation -- see model.py's parameter printout for the exact numbers.

    lambda is a single learnable scalar per block (not the paper's 4-vector
    reparameterization), initialized at lambda_init.
    """

    def __init__(self, config):
        super().__init__()
        self.n_heads = config.n_heads
        self.head_dim = config.head_dim
        inner_dim = self.n_heads * self.head_dim
        self.scale = self.head_dim ** -0.5

        self.q1_proj = nn.Linear(config.dim, inner_dim)
        self.k1_proj = nn.Linear(config.dim, inner_dim)
        self.q2_proj = nn.Linear(config.dim, inner_dim)
        self.k2_proj = nn.Linear(config.dim, inner_dim)
        self.v_proj = nn.Linear(config.dim, inner_dim)
        self.out_proj = nn.Linear(inner_dim, config.dim)

        self.lambda_param = nn.Parameter(torch.tensor(float(config.lambda_init)))

        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

    def _split_heads(self, x, B, T):
        return x.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)  # (B, H, T, D)

    def forward(self, x, return_attn=False):
        B, T, _ = x.shape

        q1 = self._split_heads(self.q1_proj(x), B, T)
        k1 = self._split_heads(self.k1_proj(x), B, T)
        q2 = self._split_heads(self.q2_proj(x), B, T)
        k2 = self._split_heads(self.k2_proj(x), B, T)
        v = self._split_heads(self.v_proj(x), B, T)

        causal_mask = torch.triu(
            torch.full((T, T), float("-inf"), device=x.device), diagonal=1
        )

        scores1 = (q1 @ k1.transpose(-2, -1)) * self.scale + causal_mask
        scores2 = (q2 @ k2.transpose(-2, -1)) * self.scale + causal_mask

        attn1 = torch.softmax(scores1, dim=-1)
        attn2 = torch.softmax(scores2, dim=-1)

        attn = attn1 - self.lambda_param * attn2
        attn = self.attn_dropout(attn)

        out = attn @ v  # (B, H, T, D)
        out = out.transpose(1, 2).contiguous().view(B, T, self.n_heads * self.head_dim)

        # attn1 - attn2 isn't a valid probability distribution (can be negative,
        # doesn't sum to 1), so it has no well-defined entropy. attn1 alone (the
        # primary softmax, before the noise map attn2 is subtracted) is a real
        # distribution and is what the gate's entropy calc uses as "where this
        # head is focusing." This is this project's own gate design choice --
        # the differential attention paper doesn't define an entropy signal.
        returned_attn = attn1 if return_attn else None

        return self.resid_dropout(self.out_proj(out)), returned_attn


def build_attention(config):
    if config.attention_type == "standard":
        return StandardAttention(config)
    if config.attention_type == "differential":
        return DifferentialAttention(config)
    raise ValueError(f"Unknown attention_type: {config.attention_type!r}")
