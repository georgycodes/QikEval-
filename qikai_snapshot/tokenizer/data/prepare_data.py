from datasets import load_dataset
from pathlib import Path
import re
from ftfy import fix_text


PROCESSED_DIR = Path("data/processed")

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


BIOLOGY_KEYWORDS = {
    "cell",
    "cells",
    "dna",
    "rna",
    "gene",
    "genes",
    "genetic",
    "genetics",
    "protein",
    "proteins",
    "enzyme",
    "enzymes",
    "organism",
    "organisms",
    "bacteria",
    "bacterial",
    "virus",
    "viruses",
    "mitochondria",
    "mitochondrion",
    "chromosome",
    "chromosomes",
    "photosynthesis",
    "respiration",
    "evolution",
    "evolutionary",
    "species",
    "ecology",
    "ecosystem",
    "ecosystems",
    "population",
    "populations",
    "animal",
    "animals",
    "plant",
    "plants",
    "plant",
    "human",
    "humans",
    "body",
    "tissue",
    "tissues",
    "organ",
    "organs",
    "endosperm",
    "mesophile",
    "mesophiles",
    "metabolism",
    "metabolic",
    "reproduction",
    "reproductive",
    "mutation",
    "mutations",
    "allele",
    "alleles",
    "heredity",
    "genome",
    "genomes",
}


def clean_text(text):
    """
    Clean and repair text before adding it to the corpus.
    """

    if not text:
        return ""

    # Fix encoding problems / mojibake
    text = fix_text(text)

    # Normalize whitespace
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def is_biology(example):
    """
    Determine whether a SciQ example is related to biology.
    """

    support = clean_text(example.get("support", ""))
    question = clean_text(example.get("question", ""))
    answer = clean_text(example.get("correct_answer", ""))

    combined_text = (
        support + " " +
        question + " " +
        answer
    ).lower()

    words = set(re.findall(r"\b[a-zA-Z]+\b", combined_text))

    return bool(words.intersection(BIOLOGY_KEYWORDS))


def prepare_sciq():
    print("Loading SciQ dataset...")

    dataset = load_dataset("allenai/sciq")

    all_output = PROCESSED_DIR / "sciq.txt"
    biology_output = PROCESSED_DIR / "biology.txt"

    total_count = 0
    biology_count = 0

    with open(
        all_output,
        "w",
        encoding="utf-8"
    ) as all_file, open(
        biology_output,
        "w",
        encoding="utf-8"
    ) as biology_file:

        for split_name, split in dataset.items():

            print(f"Processing split: {split_name}")

            for example in split:

                support = clean_text(
                    example.get("support", "")
                )

                question = clean_text(
                    example.get("question", "")
                )

                answer = clean_text(
                    example.get("correct_answer", "")
                )

                parts = [
                    support,
                    question,
                    answer
                ]

                text = "\n".join(
                    part for part in parts if part
                )

                if not text:
                    continue

                # Save all SciQ data
                all_file.write(text + "\n")
                total_count += 1

                # Save biology-related data
                if is_biology(example):
                    biology_file.write(text + "\n")
                    biology_count += 1

    print()
    print("========== COMPLETE ==========")
    print(f"Total SciQ examples: {total_count}")
    print(f"Biology examples:    {biology_count}")
    print()
    print(f"All SciQ:  {all_output}")
    print(f"Biology:   {biology_output}")


def prepare_fineweb():
    print("Loading FineWeb-Edu in streaming mode...")

    dataset = load_dataset(
        "HuggingFaceFW/fineweb-edu",
        name="sample-10BT",
        split="train",
        streaming=True
    )

    output_file = PROCESSED_DIR / "general.txt"

    target_size_mb = 100
    target_size_bytes = target_size_mb * 1024 * 1024

    total_bytes = 0
    document_count = 0

    with open(output_file, "w", encoding="utf-8") as f:

        for example in dataset:

            text = clean_text(
                example.get("text", "")
            )

            if not text:
                continue

            f.write(text + "\n")

            total_bytes += len(
                (text + "\n").encode("utf-8")
            )

            document_count += 1

            if document_count % 1000 == 0:
                print(
                    f"Documents: {document_count:,} | "
                    f"Collected: {total_bytes / (1024 * 1024):.2f} MB"
                )

            if total_bytes >= target_size_bytes:
                break

    print()
    print("========== FINEWEB COMPLETE ==========")
    print(f"Documents collected: {document_count:,}")
    print(
        f"Text collected: "
        f"{total_bytes / (1024 * 1024):.2f} MB"
    )
    print(f"Output: {output_file}")

if __name__ == "__main__":
    prepare_fineweb()