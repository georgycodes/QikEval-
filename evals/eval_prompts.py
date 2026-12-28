import json
import torch
from common import *

PROMPTS = [
    "The water cycle begins when", "Plants make their food by", "The main job of the heart is",
    "In the history of the world,", "Scientists discovered that", "A cell is made of",
    "The sun is important because", "When two chemicals react,", "The human body needs",
    "Many years ago, people", "The earth moves around", "Energy can be changed from",
    "An animal that lives in water", "The first step of the experiment was", "Sound travels through",
    "In a large city,", "The teacher explained that", "Light from the sun",
    "Rocks are formed when", "The brain controls", "Over time, the climate",
    "A good way to learn is", "The government decided to", "Birds can fly because",
    "The most common gas in the air is", "People use machines to", "During the night,",
    "The result of the study showed", "Food is broken down in", "Once upon a time",
]

def scores(ids):
    n = len(ids)
    d1 = len(set(ids)) / n
    bi = list(zip(ids, ids[1:]))
    d2 = len(set(bi)) / len(bi)
    tri = list(zip(ids, ids[1:], ids[2:]))
    seen, rep = set(), 0
    for t in tri:
        rep += t in seen
        seen.add(t)
    return d1, d2, rep / len(tri)

tok = load_tokenizer()
print(f"{'run':22} {'distinct-1':>11} {'distinct-2':>11} {'repeat-3gram':>13}")
for rd in run_dirs():
    model = load_model(rd)
    samples, sc = [], []
    for i, p in enumerate(PROMPTS):
        gen = torch.Generator(device=DEVICE).manual_seed(1000 + i)   # same seed for every model
        p_ids = tok.encode(p)
        out = generate(model, p_ids, 100, gen=gen)
        new = out[len(p_ids):]
        samples.append({"prompt": p, "output": tok.decode(out)})
        sc.append(scores(new))
    avg = [sum(c) / len(c) for c in zip(*sc)]
    json.dump(samples, open(rd / "samples.json", "w"), indent=1)
    json.dump({"distinct1": avg[0], "distinct2": avg[1], "repeat3": avg[2]},
              open(rd / "eval_prompts.json", "w"), indent=1)
    print(f"{rd.name:22} {avg[0]:11.3f} {avg[1]:11.3f} {avg[2]:13.3f}")
    del model