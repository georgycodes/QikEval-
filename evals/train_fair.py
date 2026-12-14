import argparse, csv, json, sys, time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
SNAP = ROOT / "qikai_snapshot"
sys.path.insert(0, str(SNAP))

from train import load_data, get_batch, get_lr, build_optimizer  # snapshot code
from configs.demo import TrainConfig, demo_model_config
from model.model import QikGPT

p = argparse.ArgumentParser()
p.add_argument("--attention", choices=["standard", "differential"], required=True)
p.add_argument("--seed", type=int, required=True)
p.add_argument("--max-steps", type=int, default=None, help="quick test only")
args = p.parse_args()

settings = json.load(open(ROOT / "settings.json"))
cfg = TrainConfig()
cfg.max_steps = args.max_steps or settings["max_steps"]
cfg.batch_size = 8
cfg.grad_accum_steps = 16   # same effective batch as 32 x 4

# same seed -> same starting weights and same training batches for both models
torch.manual_seed(args.seed)
np.random.seed(args.seed)

device = "cuda" if torch.cuda.is_available() else "cpu"
model_cfg = demo_model_config(attention_type=args.attention)
model = QikGPT(model_cfg).to(device)
optimizer = build_optimizer(model, cfg)
scaler = torch.amp.GradScaler(device=device, enabled=(device == "cuda"))
train_data = load_data(ROOT / "data" / "train.bin")

name = "smoke" if args.max_steps else f"{args.attention}_seed{args.seed}"
run_dir = ROOT / "runs" / name
run_dir.mkdir(parents=True, exist_ok=True)
log = csv.writer(open(run_dir / "loss.csv", "w", newline=""))
log.writerow(["step", "loss", "lr"])

print(f"{name} | params={model.num_params():,} | device={device}")
for step in range(cfg.max_steps):
    lr = get_lr(step, cfg)
    for g in optimizer.param_groups:
        g["lr"] = lr
    optimizer.zero_grad(set_to_none=True)
    step_loss = 0.0
    for _ in range(cfg.grad_accum_steps):
        x, y = get_batch(train_data, cfg.batch_size, model_cfg.max_seq_len, device)
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=(device == "cuda")):
            _, loss, _ = model(x, y)
            loss = loss / cfg.grad_accum_steps
        scaler.scale(loss).backward()
        step_loss += loss.item()
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
    scaler.step(optimizer)
    scaler.update()
    if step % 20 == 0 or step == cfg.max_steps - 1:
        log.writerow([step, f"{step_loss:.4f}", f"{lr:.2e}"])
        print(f"step {step:5d} | loss {step_loss:.4f}")

torch.save({"model": model.state_dict(), "attention_type": args.attention,
            "seed": args.seed, "step": cfg.max_steps}, run_dir / "final.pt")
print("saved", run_dir / "final.pt")