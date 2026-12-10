import random, sys
from array import array
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SNAP = ROOT / "qikai_snapshot"
sys.path.insert(0, str(SNAP / "tokenizer"))
from tokenizer import BPETokenizer

SEED = 1234
VAL_FRACTION = 0.01
SOURCES = {
    "general": SNAP / "tokenizer/data/processed/general.txt",
    "sciq": SNAP / "tokenizer/data/processed/sciq.txt",
}

tok = BPETokenizer.load(str(SNAP / "tokenizer/tokenizer.json"))
rng = random.Random(SEED)
seen = set()
train_docs, val_docs = [], {}

for name, path in SOURCES.items():
    docs = []
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if line and line not in seen:
            seen.add(line)
            docs.append(line)
    rng.shuffle(docs)
    n_val = max(1, int(len(docs) * VAL_FRACTION))
    val_docs[name] = docs[:n_val]
    train_docs += docs[n_val:]
    print(f"{name}: {len(docs)} docs, {n_val} held out")

rng.shuffle(train_docs)

def write(docs, out):
    ids = array("H")
    for d in docs:
        ids.extend(tok.encode(d))
        ids.append(tok.eos_id)
    with open(out, "wb") as f:
        ids.tofile(f)
    print(f"{out.name}: {len(docs)} docs, {len(ids):,} tokens")

out_dir = ROOT / "data"
write(train_docs, out_dir / "train.bin")
for name, docs in val_docs.items():
    write(docs, out_dir / f"val_{name}.bin")