"""
Sanity-check the attention-entropy confidence signal on the trained
differential_demo checkpoint: run a few prompts through the model, compute
confidence at the last token position, and just look at the real numbers
before building the gate's retrieval threshold on top of it.

Run: python gate/test_entropy.py
"""

import sys

import torch

sys.path.insert(0, "tokenizer")
from tokenizer import BPETokenizer  # noqa: E402

from configs.demo import demo_model_config  # noqa: E402
from gate.entropy import model_confidence  # noqa: E402
from model.model import QikGPT  # noqa: E402

CHECKPOINT = "checkpoints/differential_demo_final.pt"
TOKENIZER_PATH = "tokenizer/tokenizer.json"

PROMPTS = [
    "The cell is",
    "Mesophiles grow best in",
    "What type of organism is",
    "asdkj qwpoe zxcv mno",          # gibberish -- expect lower confidence
    "The",                            # single common word -- very little to go on
]


@torch.no_grad()
def confidence_for(model, tokenizer, prompt, device):
    ids = tokenizer.encode(prompt)
    ids = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)
    _, _, attn_maps = model(ids, return_attn=True)
    return model_confidence(attn_maps).item()


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = BPETokenizer.load(TOKENIZER_PATH)

    ckpt = torch.load(CHECKPOINT, map_location=device)
    config = demo_model_config(attention_type=ckpt["attention_type"])
    model = QikGPT(config).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    print(f"checkpoint: {CHECKPOINT} (step {ckpt['step']}, {config.attention_type} attention)\n")

    for prompt in PROMPTS:
        confidence = confidence_for(model, tokenizer, prompt, device)
        print(f"  confidence={confidence:.4f}   prompt={prompt!r}")


if __name__ == "__main__":
    main()
