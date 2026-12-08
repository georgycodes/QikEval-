"""
Small, presentation-friendly demo of the QikGPT BPE tokenizer.
Run: python demo.py
Or pass your own sentence: python demo.py "some text to tokenize"
"""

import sys

sys.stdout.reconfigure(encoding="utf-8")  # Windows console defaults to cp1252, breaks on unicode

from tokenizer import BPETokenizer

TOKENIZER_PATH = "tokenizer.json"

DEMO_SENTENCES = [
    "QikGPT is a small decoder-only language model.",
    "Mesophiles grow best in moderate temperature.",
    "Differential attention subtracts two softmax attention maps.",
    "1234567890 + unicode: café, naïve, 日本語",
]


def show(tokenizer, text):
    encoded = tokenizer.encode(text)
    decoded = tokenizer.decode(encoded)
    ratio = len(text) / len(encoded) if encoded else 0.0

    print("-" * 70)
    print(f"Text    : {text}")
    print(f"Tokens  : {encoded}")
    print(f"Count   : {len(encoded)} tokens  ({ratio:.2f} chars/token)")
    print(f"Decoded : {decoded}")
    print(f"Match   : {decoded == text}")


def main():
    tokenizer = BPETokenizer.load(TOKENIZER_PATH)

    print("=" * 70)
    print("QikGPT BPE Tokenizer Demo")
    print(f"Learned vocab: {tokenizer.vocab_size}  |  Total vocab (+special): {tokenizer.total_vocab_size}")
    print(f"Merges learned: {len(tokenizer.merges)}")
    print("=" * 70)

    if len(sys.argv) > 1:
        show(tokenizer, " ".join(sys.argv[1:]))
        return

    for sentence in DEMO_SENTENCES:
        show(tokenizer, sentence)


if __name__ == "__main__":
    main()
