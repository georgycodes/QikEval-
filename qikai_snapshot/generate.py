"""
Sample text from a trained QikGPT checkpoint.

Run: python generate.py --checkpoint checkpoints/differential_demo_final.pt --prompt "The cell"
"""

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, "tokenizer")
from tokenizer import BPETokenizer  # noqa: E402

from configs.demo import demo_model_config  # noqa: E402
from model.model import QikGPT  # noqa: E402

TOKENIZER_PATH = "tokenizer/tokenizer.json"


def load_model(checkpoint_path, device):
    ckpt = torch.load(checkpoint_path, map_location=device)
    config = demo_model_config(attention_type=ckpt["attention_type"])
    model = QikGPT(config).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, config, ckpt


@torch.no_grad()
def generate(model, tokenizer, config, prompt, device, max_new_tokens=100, temperature=0.8, top_k=40):
    ids = tokenizer.encode(prompt)
    ids = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)  # (1, T)

    for _ in range(max_new_tokens):
        context = ids[:, -config.max_seq_len :]  # keep last max_seq_len tokens
        logits, _, _ = model(context)
        logits = logits[:, -1, :] / temperature  # last position's logits

        if top_k is not None:
            top_values, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < top_values[:, [-1]]] = float("-inf")

        probs = torch.softmax(logits, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1)  # (1, 1)

        if next_id.item() == tokenizer.eos_id:
            break

        ids = torch.cat([ids, next_id], dim=1)

    return tokenizer.decode(ids[0].tolist())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--prompt", default="The")
    parser.add_argument("--max-new-tokens", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--num-samples", type=int, default=3)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = BPETokenizer.load(TOKENIZER_PATH)
    model, config, ckpt = load_model(args.checkpoint, device)

    print(f"checkpoint: {args.checkpoint}  attention: {config.attention_type}  step: {ckpt['step']}")
    print(f"prompt: {args.prompt!r}\n")

    samples = []
    for i in range(args.num_samples):
        text = generate(
            model, tokenizer, config, args.prompt, device,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
        )
        print(f"--- sample {i + 1} ---")
        print(text)
        print()
        samples.append(text)

    out_path = Path("results") / f"{ckpt['run_name']}_samples.txt"
    out_path.parent.mkdir(exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(f"checkpoint: {args.checkpoint}\n")
        f.write(f"attention: {config.attention_type}  step: {ckpt['step']}\n")
        f.write(f"prompt: {args.prompt!r}\n\n")
        for i, text in enumerate(samples):
            f.write(f"--- sample {i + 1} ---\n{text}\n\n")

    print(f"saved to {out_path}")


if __name__ == "__main__":
    main()
