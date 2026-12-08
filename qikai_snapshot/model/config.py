from dataclasses import dataclass


@dataclass
class ModelConfig:
    """Everything the model architecture needs. Scaling from demo -> full size
    is just changing these numbers, nothing in model/ should hardcode shapes."""

    vocab_size: int

    dim: int = 256
    n_layers: int = 6
    n_heads: int = 4
    head_dim: int = 64
    ffn_mult: int = 4          # ffn_dim = dim * ffn_mult
    max_seq_len: int = 512
    dropout: float = 0.1

    attention_type: str = "differential"  # "standard" or "differential"
    lambda_init: float = 0.8              # differential attention's starting lambda

    @property
    def ffn_dim(self):
        return self.dim * self.ffn_mult

    def __post_init__(self):
        assert self.n_heads * self.head_dim == self.dim, (
            f"n_heads * head_dim ({self.n_heads * self.head_dim}) must equal dim ({self.dim})"
        )
