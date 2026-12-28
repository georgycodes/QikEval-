import json, statistics, sys, time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "qikai_snapshot"))
from train import build_optimizer
from configs.demo import TrainConfig, demo_model_config
from model.model import QikGPT

assert torch.cuda.is_available(), "needs the GPU"
device = "cuda"
BATCH, SEQ, WARMUP, STEPS, REPEATS = 8, 512, 5, 30, 3
data = np.memmap(ROOT / "data" / "train.bin", dtype=np.uint16, mode="r")

def batch():
    s = np.random.randint(0, len(data) - SEQ - 1, size=BATCH)
    x = np.stack([data[i:i + SEQ] for i in s]).astype(np.int64)
    y = np.stack([data[i + 1:i + 1 + SEQ] for i in s]).astype(np.int64)
    return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)

def one_step(model, opt):
    x, y = batch()
    opt.zero_grad(set_to_none=True)
    with torch.autocast(device_type=device, dtype=torch.float16):
        _, loss, _ = model(x, y)
    loss.backward()
    opt.step()

results = {}
for attn in ["standard", "differential"]:
    torch.manual_seed(1); np.random.seed(1)
    model = QikGPT(demo_model_config(attention_type=attn)).to(device)
    opt = build_optimizer(model, TrainConfig())
    for _ in range(WARMUP):
        one_step(model, opt)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    speeds = []
    for _ in range(REPEATS):
        t0 = time.time()
        for _ in range(STEPS):
            one_step(model, opt)
        torch.cuda.synchronize()
        speeds.append(STEPS * BATCH * SEQ / (time.time() - t0))
    results[attn] = {
        "params": model.num_params(),
        "train_tokens_per_sec": round(statistics.median(speeds)),
        "peak_memory_mb": round(torch.cuda.max_memory_allocated() / 1e6),
    }
    del model, opt
    torch.cuda.empty_cache()

json.dump(results, open(ROOT / "runs" / "speed_mem.json", "w"), indent=2)
print(f"{'attention':14} {'params':>11} {'tokens/sec':>11} {'peak MB':>9}")
for k, v in results.items():
    print(f"{k:14} {v['params']:11,} {v['train_tokens_per_sec']:11,} {v['peak_memory_mb']:9,}")
s, d = results["standard"], results["differential"]
print(f"\ndifferential is {100 * (1 - d['train_tokens_per_sec'] / s['train_tokens_per_sec']):.1f}% slower "
      f"and uses {100 * (d['peak_memory_mb'] / s['peak_memory_mb'] - 1):.1f}% more memory")