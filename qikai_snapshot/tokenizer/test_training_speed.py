import time

from tokenizer import BPETokenizer


def benchmark():

    tokenizer = BPETokenizer(vocab_size=1000)

    with open("corpus.txt", "r", encoding="utf-8") as f:
        text = f.read()

    corpus = tokenizer.prepare_corpus(text)

    start = time.perf_counter()

    tokenizer.train(
        corpus,
        vocab_size=1000
    )

    elapsed = time.perf_counter() - start

    print("Training benchmark")
    print("------------------")
    print(f"Vocabulary size: {len(tokenizer.vocab)}")
    print(f"Number of merges: {len(tokenizer.merges)}")
    print(f"Training time: {elapsed:.4f} seconds")


if __name__ == "__main__":
    benchmark()