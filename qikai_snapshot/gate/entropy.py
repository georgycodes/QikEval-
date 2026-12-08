"""
Attention-entropy -> confidence scoring.

This is this project's own gate design, not something defined in the
differential attention paper -- the paper doesn't propose a confidence gate
at all. The idea: if the model's attention at the last token position is
sharply peaked on a few keys, it "knows where to look" and we trust its
answer. If attention is spread out near-uniformly, that's a sign the model
isn't confidently grounded in anything in particular -- a reasonable trigger
to fall back to retrieval instead of trusting raw generation.

For standard attention, entropy is computed on the one softmax attention map.
For differential attention, model.py's attn_maps contain attn1 (the primary
softmax map, before subtracting the noise map attn2) -- see the comment in
model/attention.py's DifferentialAttention.forward for why attn2 isn't used.
"""

import torch


def attention_entropy(attn, position=-1, eps=1e-9):
    """attn: (B, H, T, T) causal softmax attention weights.
    Returns entropy at `position` (default: last query position), shape (B, H)."""
    p = attn[:, :, position, :]  # (B, H, T): this query's distribution over all keys
    return -(p * torch.log(p.clamp_min(eps))).sum(dim=-1)


def entropy_to_confidence(entropy, num_valid_keys):
    """Normalize by the max possible entropy (uniform over num_valid_keys keys)
    and flip it: 1.0 = fully peaked attention (confident), 0.0 = uniform (unsure)."""
    max_entropy = torch.log(torch.tensor(float(max(num_valid_keys, 1))))
    normalized = entropy / max_entropy.clamp_min(1e-9)
    return (1.0 - normalized).clamp(0.0, 1.0)


def model_confidence(attn_maps, position=-1):
    """attn_maps: list of (B, H, T, T) tensors, one per transformer block (from
    QikGPT.forward(..., return_attn=True)). Returns one confidence score per
    batch element, averaged over every head and every layer."""
    _, H, T, _ = attn_maps[0].shape
    num_valid_keys = position + 1 if position >= 0 else T + position + 1

    per_layer_confidence = []
    for attn in attn_maps:
        entropy = attention_entropy(attn, position=position)          # (B, H)
        confidence = entropy_to_confidence(entropy, num_valid_keys)    # (B, H)
        per_layer_confidence.append(confidence.mean(dim=1))            # (B,) over heads

    return torch.stack(per_layer_confidence, dim=1).mean(dim=1)        # (B,) over layers
