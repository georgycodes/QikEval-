"""Full target design (~200M params) from the project roadmap. Not run this
semester -- exists to show that scaling up from the demo config is purely a
config change, nothing in model/ needs to be touched.

Needs a tokenizer retrained at the target vocab size (8-12K is a range; demo
used 8000) and real GPU time (Kaggle 2xT4), not a laptop GPU.
"""

from model.config import ModelConfig


def full_model_config(attention_type="differential", vocab_size=8002):
    return ModelConfig(
        vocab_size=vocab_size,
        dim=896,
        n_layers=16,
        n_heads=14,
        head_dim=64,
        ffn_mult=4,  # 896 * 4 = 3584, matches the roadmap's FFN 3584
        max_seq_len=512,
        dropout=0.1,
        attention_type=attention_type,
        lambda_init=0.8,
    )


if __name__ == "__main__":
    from model.model import QikGPT

    for attention_type in ["standard", "differential"]:
        config = full_model_config(attention_type=attention_type)
        model = QikGPT(config)
        print(f"{attention_type}: {model.num_params():,} params")
