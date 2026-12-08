import json
import re


# Special tokens get ids appended AFTER the learned vocab (ids vocab_size, vocab_size+1, ...).
# <|endoftext|> marks document boundaries and doubles as EOS; <|pad|> is for batching.
SPECIAL_TOKENS = ["<|endoftext|>", "<|pad|>"]

# Split text into words, numbers, punctuation runs, and whitespace runs before BPE.
SPLIT_PATTERN = r"[A-Za-z]+|\d+|[^A-Za-z0-9\s]+|\s+"


class BPETokenizer:
    """Byte-level BPE tokenizer.

    vocab_size is the size of the LEARNED vocab (256 raw bytes + merges).
    Special tokens sit on top of that, so total_vocab_size = vocab_size + len(special_tokens).
    """

    def __init__(self, vocab_size=8000):
        self.vocab_size = vocab_size
        self.vocab = {i: bytes([i]) for i in range(256)}
        self.merges = {}  # (id1, id2) -> new_id

        self.special_tokens = {
            name: vocab_size + i for i, name in enumerate(SPECIAL_TOKENS)
        }
        self.special_tokens_inverse = {v: k for k, v in self.special_tokens.items()}

    @property
    def eos_id(self):
        return self.special_tokens["<|endoftext|>"]

    @property
    def pad_id(self):
        return self.special_tokens["<|pad|>"]

    @property
    def total_vocab_size(self):
        return self.vocab_size + len(self.special_tokens)

    def prepare_corpus(self, text):
        """Turn raw text into a {word_as_byte_tuple: frequency} dict. BPE then only
        ever has to look at this small set of distinct words, not the full text."""
        corpus = {}

        for chunk in re.findall(SPLIT_PATTERN, text):
            byte_ids = tuple(chunk.encode("utf-8"))
            corpus[byte_ids] = corpus.get(byte_ids, 0) + 1

        return corpus

    def train_from_file(self, filepath, vocab_size=None, verbose=True):
        with open(filepath, "r", encoding="utf-8") as f:
            text = f.read()

        corpus = self.prepare_corpus(text)

        return self.train(corpus, vocab_size=vocab_size, verbose=verbose)

    def train(self, corpus, vocab_size=None, verbose=False):
        """Learn BPE merges.

        Naive BPE recomputes pair counts over the whole corpus after every single
        merge, which is O(vocab_size * corpus_size) -- too slow once vocab_size is
        in the thousands and the corpus is tens of MB.

        Instead we keep running pair counts and, for each pair, the set of words
        that currently contain it (`pair_to_words`). A merge then only touches the
        words it actually affects instead of rescanning everything.
        """
        if vocab_size is not None:
            self.vocab_size = vocab_size

        corpus = dict(corpus)  # word (byte-id tuple) -> frequency, mutated as we merge

        pair_counts = {}
        pair_to_words = {}

        def add_word(word, freq):
            for i in range(len(word) - 1):
                pair = (word[i], word[i + 1])
                pair_counts[pair] = pair_counts.get(pair, 0) + freq
                pair_to_words.setdefault(pair, set()).add(word)

        def remove_word(word, freq):
            for i in range(len(word) - 1):
                pair = (word[i], word[i + 1])
                pair_counts[pair] -= freq
                if pair_counts[pair] <= 0:
                    del pair_counts[pair]
                words = pair_to_words.get(pair)
                if words is not None:
                    words.discard(word)
                    if not words:
                        del pair_to_words[pair]

        for word, freq in corpus.items():
            add_word(word, freq)

        while len(self.vocab) < self.vocab_size:
            if not pair_counts:
                break

            best_pair = max(pair_counts, key=pair_counts.get)
            new_id = len(self.vocab)
            self.vocab[new_id] = self.vocab[best_pair[0]] + self.vocab[best_pair[1]]
            self.merges[best_pair] = new_id

            # Only re-merge the words that actually contain best_pair.
            for word in list(pair_to_words.get(best_pair, ())):
                freq = corpus.pop(word)
                remove_word(word, freq)

                new_word = []
                i = 0
                while i < len(word):
                    if (
                        i < len(word) - 1
                        and word[i] == best_pair[0]
                        and word[i + 1] == best_pair[1]
                    ):
                        new_word.append(new_id)
                        i += 2
                    else:
                        new_word.append(word[i])
                        i += 1
                new_word = tuple(new_word)

                corpus[new_word] = corpus.get(new_word, 0) + freq
                add_word(new_word, freq)

            if verbose and len(self.vocab) % 500 == 0:
                print(f"  vocab {len(self.vocab)}/{self.vocab_size}")

        return corpus

    def _encode_chunk(self, token_ids):
        """Repeatedly merge the adjacent pair with the lowest merge id (= earliest
        learned = highest priority) until nothing left can be merged."""
        token_ids = list(token_ids)

        while len(token_ids) > 1:
            best_pair = None
            best_rank = None

            for i in range(len(token_ids) - 1):
                pair = (token_ids[i], token_ids[i + 1])
                rank = self.merges.get(pair)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_pair = pair

            if best_pair is None:
                break

            new_id = self.merges[best_pair]
            merged = []
            i = 0
            while i < len(token_ids):
                if (
                    i < len(token_ids) - 1
                    and token_ids[i] == best_pair[0]
                    and token_ids[i + 1] == best_pair[1]
                ):
                    merged.append(new_id)
                    i += 2
                else:
                    merged.append(token_ids[i])
                    i += 1
            token_ids = merged

        return token_ids

    def encode(self, text):
        all_token_ids = []

        for chunk in re.findall(SPLIT_PATTERN, text):
            byte_ids = list(chunk.encode("utf-8"))
            all_token_ids.extend(self._encode_chunk(byte_ids))

        return all_token_ids

    def decode(self, token_ids):
        parts = []
        byte_buffer = []

        def flush():
            if byte_buffer:
                parts.append(b"".join(byte_buffer).decode("utf-8", errors="replace"))
                byte_buffer.clear()

        for token_id in token_ids:
            if token_id in self.special_tokens_inverse:
                flush()
                parts.append(self.special_tokens_inverse[token_id])
            else:
                byte_buffer.append(self.vocab[token_id])

        flush()
        return "".join(parts)

    def save(self, filepath):
        data = {
            "vocab_size": self.vocab_size,
            "vocab": {
                str(token_id): list(token_bytes)
                for token_id, token_bytes in self.vocab.items()
            },
            "merges": [
                [list(pair), new_id] for pair, new_id in self.merges.items()
            ],
            "special_tokens": self.special_tokens,
        }

        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f)

        print(f"Tokenizer saved to {filepath} (total vocab = {self.total_vocab_size})")

    @classmethod
    def load(cls, filepath):
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)

        tokenizer = cls(vocab_size=data["vocab_size"])

        tokenizer.vocab = {
            int(token_id): bytes(token_bytes)
            for token_id, token_bytes in data["vocab"].items()
        }

        tokenizer.merges = {
            tuple(pair): new_id for pair, new_id in data["merges"]
        }

        tokenizer.special_tokens = {
            name: int(token_id) for name, token_id in data["special_tokens"].items()
        }
        tokenizer.special_tokens_inverse = {
            v: k for k, v in tokenizer.special_tokens.items()
        }

        return tokenizer


if __name__ == "__main__":
    # Quick self-test on the tiny toy corpus: train small, check round trip, check save/load.
    tokenizer = BPETokenizer(vocab_size=300)
    tokenizer.train_from_file("corpus.txt", vocab_size=300, verbose=False)

    print("Vocabulary size:", len(tokenizer.vocab))
    print("Number of merges:", len(tokenizer.merges))

    text = "Artificial intelligence is amazing!"
    encoded = tokenizer.encode(text)
    decoded = tokenizer.decode(encoded)

    print("Original:", text)
    print("Encoded:", encoded)
    print("Decoded:", decoded)
    print("Round trip:", decoded == text)

    tokenizer.save("tokenizer.json")
    loaded_tokenizer = BPETokenizer.load("tokenizer.json")

    loaded_encoded = loaded_tokenizer.encode(text)
    loaded_decoded = loaded_tokenizer.decode(loaded_encoded)

    print("Loaded round trip:", loaded_decoded == text)
