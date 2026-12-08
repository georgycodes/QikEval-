"""Demo-scale config: small enough to iterate on an RTX 3050 laptop GPU.
Same architecture as the full design (model/config.py), just smaller numbers.
Pass attention_type="standard" or "differential" to compare the two."""

from dataclasses import dataclass

from model.config import ModelConfig

VOCAB_SIZE = 8002  # tokenizer/tokenizer.json: 8000 learned + 2 special tokens


def demo_model_config(attention_type="differential"):
    return ModelConfig(
        vocab_size=VOCAB_SIZE,
        dim=256,
        n_layers=6,
        n_heads=4,
        head_dim=64,
        ffn_mult=4,
        max_seq_len=512,
        dropout=0.1,
        attention_type=attention_type,
        lambda_init=0.8,
    )


@dataclass
class TrainConfig:
    batch_size: int = 32
    grad_accum_steps: int = 4          # effective batch size = batch_size * grad_accum_steps
    max_steps: int = 5000
    warmup_steps: int = 200

    lr: float = 3e-4
    betas: tuple = (0.9, 0.95)
    weight_decay: float = 0.1
    grad_clip: float = 1.0

    checkpoint_every: int = 500
    eval_every: int = 200

    data_dir: str = "data"
    checkpoint_dir: str = "checkpoints"
