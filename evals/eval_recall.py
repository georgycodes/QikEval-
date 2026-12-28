import json, random
import numpy as np
from common import *

WORDS = ["maple", "tiger", "copper", "river", "silver", "orange", "garden", "planet", "window", "bridge"]
LENGTHS = [0, 50, 150, 300, 440]   # filler tokens between the fact and the question
TRIALS = 30

tok = load_tokenizer()
filler = np.memmap(ROOT / "data" / "val_general.bin", dtype=np.uint16, mode="r")
question = tok.encode("The secret word is")

def trial_ids(rng, word, L, with_fact):
    start = rng.randrange(0, len(filler) - L - 1)
    fill = [int(t) for t in filler[start:start + L]]
    fact = tok.encode(f"The secret word is {word}. ") if with_fact else []
    return fact + fill + question

print(f"{'run':22} " + " ".join(f"L={L:<4}" for L in LENGTHS) + "  no-fact control")
for rd in run_dirs():
    model = load_model(rd)
    row, res = [], {}
    for L in LENGTHS + ["control"]:
        rng = random.Random(7)    # same trials for every model
        hits = 0
        for t in range(TRIALS):
            w = WORDS[t % len(WORDS)]
            n = 150 if L == "control" else L
            ids = trial_ids(rng, w, n, with_fact=(L != "control"))
            out = generate(model, ids, 6, greedy=True)
            hits += w in tok.decode(out[len(ids):]).lower()
        res[str(L)] = hits / TRIALS
        row.append(hits / TRIALS)
    json.dump(res, open(rd / "eval_recall.json", "w"), indent=1)
    print(f"{rd.name:22} " + " ".join(f"{r:6.2f}" for r in row[:-1]) + f"  {row[-1]:6.2f}")
    del model