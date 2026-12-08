"""
Dump the full trained vocabulary as a human-readable text file -- every
token ID next to the actual text it decodes to, instead of raw byte lists.

Run: python dump_vocab.py
"""

from tokenizer import BPETokenizer

TOKENIZER_PATH = "tokenizer.json"
OUT_PATH = "vocab_dump.txt"


def main():
    tokenizer = BPETokenizer.load(TOKENIZER_PATH)

    lines = []
    for token_id in range(tokenizer.vocab_size):
        token_bytes = tokenizer.vocab[token_id]
        # Not every single token is a complete, valid UTF-8 sequence on its own
        # (multi-byte characters get built up over several merges) -- replace
        # anything that can't decode cleanly rather than crash the dump.
        text = token_bytes.decode("utf-8", errors="replace")
        lines.append(f"{token_id}\t{text!r}")

    for name, token_id in tokenizer.special_tokens.items():
        lines.append(f"{token_id}\t{name} (special token)")

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"wrote {len(lines)} tokens to {OUT_PATH}")


if __name__ == "__main__":
    main()
