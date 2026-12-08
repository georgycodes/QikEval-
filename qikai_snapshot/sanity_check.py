"""
Overfit-one-batch sanity test: if the model can't drive loss to ~0 on a single
repeated batch, something is broken (gradients, shapes, loss) before we even
get to real training. Run: python sanity_check.py
"""

import sys

import torch

sys.path.insert(0, "tokenizer")
from tokenizer import BPETokenizer  # noqa: E402

from configs.demo import demo_model_config  # noqa: E402
from model.model import QikGPT  # noqa: E402

TOKENIZER_PATH = "tokenizer/tokenizer.json"


def make_batch(tokenizer, seq_len=64, batch_size=4, device="cpu"):
    text = "QikGPT is a small decoder-only language model with differential attention. " * 20
    ids = tokenizer.encode(text)

    needed = seq_len * batch_size + 1
    while len(ids) < needed:
        ids = ids + ids
    ids = ids[:needed]

    ids = torch.tensor(ids, dtype=torch.long, device=device)
    x = ids[:-1].view(batch_size, seq_len)
    y = ids[1:].view(batch_size, seq_len)
    return x, y


def overfit(attention_type, tokenizer, device, steps=400):
    config = demo_model_config(attention_type=attention_type)
    model = QikGPT(config).to(device)

    # Deliberately higher lr than real training (3e-4) -- this is just testing
    # that the model *can* memorize a tiny batch, as fast as possible.
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)

    x, y = make_batch(tokenizer, device=device)

    print(f"--- overfitting one batch, attention_type={attention_type} ---")
    initial_loss = None
    loss = None
    for step in range(steps):
        _, loss, _ = model(x, y)
        if step == 0:
            initial_loss = loss.item()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if step % 40 == 0 or step == steps - 1:
            print(f"  step {step:4d}  loss {loss.item():.4f}")

    final_loss = loss.item()
    # Pass = big relative drop from the random-init loss (~ln(vocab_size)), not an
    # arbitrary absolute number -- how fast it gets there depends on lr/steps/batch,
    # what matters here is confirming the model *can* learn at all.
    passed = final_loss < initial_loss * 0.3
    print(
        f"  initial loss: {initial_loss:.4f}  final loss: {final_loss:.4f}  ->  "
        f"{'PASS' if passed else 'FAIL'} (needs < 30% of initial)"
    )
    return passed


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}\n")

    tokenizer = BPETokenizer.load(TOKENIZER_PATH)

    results = {}
    for attention_type in ["standard", "differential"]:
        results[attention_type] = overfit(attention_type, tokenizer, device)
        print()

    print("=== summary ===")
    for name, passed in results.items():
        print(f"  {name}: {'PASS' if passed else 'FAIL'}")
