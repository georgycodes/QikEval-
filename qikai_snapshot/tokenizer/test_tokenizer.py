from tokenizer import BPETokenizer


# Load our trained tokenizer
tokenizer = BPETokenizer.load("tokenizer.json")


test_texts = [
    "Hello world!",
    "The quick brown fox jumps over the lazy dog.",
    "Artificial intelligence is changing the world.",
    "H2O is the chemical formula for water.",
    "E = mc^2",
    "What is machine learning?",
    "1234567890",
    "Hello, world!!!",
    "This is a test with numbers 123 and symbols @#$%.",
]


print("=" * 60)
print("QikGPT BPE TOKENIZER TEST")
print("=" * 60)


total_chars = 0
total_tokens = 0
successful_round_trips = 0


for text in test_texts:

    encoded = tokenizer.encode(text)
    decoded = tokenizer.decode(encoded)

    round_trip = decoded == text

    total_chars += len(text)
    total_tokens += len(encoded)

    if round_trip:
        successful_round_trips += 1

    print("\nText:", text)
    print("Tokens:", encoded)
    print("Decoded:", decoded)
    print("Round trip:", round_trip)


print("\n" + "=" * 60)
print("SUMMARY")
print("=" * 60)

print("Tests:", len(test_texts))
print("Successful round trips:", successful_round_trips)

if total_tokens > 0:
    print(
        "Average characters per token:",
        round(total_chars / total_tokens, 3)
    )

print(
    "Average tokens per text:",
    round(total_tokens / len(test_texts), 3)
)