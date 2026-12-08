import torch
import torch.nn as nn
import torch.nn.functional as F

from model.block import Block
from model.layers import RMSNorm


class QikGPT(nn.Module):
    """Decoder-only transformer: learned positional embeddings, pre-norm RMSNorm
    blocks, GELU FFN, weight-tied output head. Attention mechanism (standard vs.
    differential) is picked by config.attention_type -- see model/attention.py."""

    def __init__(self, config):
        super().__init__()
        self.config = config

        self.token_emb = nn.Embedding(config.vocab_size, config.dim)
        self.pos_emb = nn.Embedding(config.max_seq_len, config.dim)
        self.dropout = nn.Dropout(config.dropout)

        self.blocks = nn.ModuleList(Block(config) for _ in range(config.n_layers))
        self.final_norm = RMSNorm(config.dim)

        # Weight-tied output head: reuse the token embedding matrix for logits
        # instead of learning a separate dim x vocab_size projection.
        self.lm_head = nn.Linear(config.dim, config.vocab_size, bias=False)
        self.lm_head.weight = self.token_emb.weight

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None, return_attn=False):
        B, T = idx.shape
        assert T <= self.config.max_seq_len, (
            f"sequence length {T} exceeds max_seq_len {self.config.max_seq_len}"
        )

        positions = torch.arange(T, device=idx.device)
        x = self.dropout(self.token_emb(idx) + self.pos_emb(positions))

        attn_maps = [] if return_attn else None
        for block in self.blocks:
            x, attn = block(x, return_attn=return_attn)
            if return_attn:
                attn_maps.append(attn)

        x = self.final_norm(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))

        return logits, loss, attn_maps

    def num_params(self, non_embedding=True):
        """Total parameter count. non_embedding=True excludes the positional
        embedding (not "real" capacity, and the token embedding is tied to the
        output head anyway so it's already counted once)."""
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.pos_emb.weight.numel()
        return n

    def attention_params(self):
        return sum(p.numel() for block in self.blocks for p in block.attn.parameters())


if __name__ == "__main__":
    # Parameter-count comparison: standard vs. differential attention at the same
    # demo config. Everything else (dim, layers, heads, ffn) is held fixed, so
    # the difference below is purely from the attention mechanism.
    from model.config import ModelConfig

    VOCAB_SIZE = 8002  # tokenizer/tokenizer.json total_vocab_size

    for attention_type in ["standard", "differential"]:
        config = ModelConfig(vocab_size=VOCAB_SIZE, attention_type=attention_type)
        model = QikGPT(config)

        total = model.num_params()
        attn = model.attention_params()

        print(f"--- attention_type={attention_type} ---")
        print(f"  total params (excl. pos emb): {total:,}")
        print(f"  attention params (all {config.n_layers} blocks): {attn:,}")
        print(f"  attention params per block: {attn // config.n_layers:,}")
        print()
