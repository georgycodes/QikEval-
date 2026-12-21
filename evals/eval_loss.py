import json, math, sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "qikai_snapshot"))
from configs.demo import demo_model_config
from model.model import QikGPT

device = "cuda" if torch.cuda.is_available() else "cpu"
SEQ = 512
VAL_FILES = {"general": ROOT / "data" / "val_general.bin",
             "sciq": ROOT / "data" / "val_sciq.bin"}

@torch.no_grad()
def eval_file(model, path, batch=8):
    data = np.memmap(path, dtype=np.uint16, mode="r")
    starts = list(range(0, len(data) - SEQ - 1, SEQ))   # every window, no gaps, no overlap
    total, count = 0.0, 0
    for i in range(0, len(starts), batch):
        chunk = starts[i:i + batch]
        x = np.stack([data[s:s + SEQ] for s in chunk]).astype(np.int64)
        y = np.stack([data[s + 1:s + 1 + SEQ] for s in chunk]).astype(np.int64)
        x, y = torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=(device == "cuda")):
            _, loss, _ = model(x, y)
        total += loss.item() * len(chunk)
        count += len(chunk)
    return total / count

results = {}
for run_dir in sorted((ROOT / "runs").iterdir()):
    ckpt_path = run_dir / "final.pt"
    if not ckpt_path.exists():
        continue
    ckpt = torch.load(ckpt_path, map_location=device)
    model = QikGPT(demo_model_config(attention_type=ckpt["attention_type"])).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    out = {}
    for name, path in VAL_FILES.items():
        loss = eval_file(model, path)
        out[name] = {"loss": round(loss, 4), "perplexity": round(math.exp(loss), 2)}
    json.dump(out, open(run_dir / "eval_loss.json", "w"), indent=2)
    results[run_dir.name] = out

print(f"{'run':24} {'general loss':>13} {'general ppl':>12} {'sciq loss':>10} {'sciq ppl':>9}")
for run, o in results.items():
    print(f"{run:24} {o['general']['loss']:13.4f} {o['general']['perplexity']:12.2f} "
          f"{o['sciq']['loss']:10.4f} {o['sciq']['perplexity']:9.2f}")