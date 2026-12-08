"""
Config-driven training loop for QikGPT.

Run: python train.py --attention standard|differential [--run-name NAME]
     python train.py --resume checkpoints/some_run_step500.pt

Logs one CSV row to results/<run_name>_loss.csv every log interval, and saves
a checkpoint (model + optimizer + scaler state, so resume is exact) every
checkpoint_every steps plus one final checkpoint at the end.
"""

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch

from configs.demo import TrainConfig, demo_model_config
from model.model import QikGPT


def load_data(path):
    # memmap: the .bin file is read from disk on demand, never loaded fully into RAM
    return np.memmap(path, dtype=np.uint16, mode="r")


def get_batch(data, batch_size, seq_len, device):
    max_start = len(data) - seq_len - 1
    starts = np.random.randint(0, max_start, size=batch_size)
    x = np.stack([data[s : s + seq_len] for s in starts]).astype(np.int64)
    y = np.stack([data[s + 1 : s + 1 + seq_len] for s in starts]).astype(np.int64)
    return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)


def get_lr(step, cfg):
    """Linear warmup, then cosine decay to 10% of peak lr."""
    min_lr = cfg.lr * 0.1
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    if step >= cfg.max_steps:
        return min_lr
    progress = (step - cfg.warmup_steps) / max(1, cfg.max_steps - cfg.warmup_steps)
    coeff = 0.5 * (1 + math.cos(math.pi * progress))
    return min_lr + coeff * (cfg.lr - min_lr)


def build_optimizer(model, cfg):
    """Weight decay on weight matrices only -- not on norms, embeddings, or
    scalars (biases, RMSNorm weight, differential attention's lambda)."""
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if p.ndim < 2 or "norm" in name or "emb" in name:
            no_decay.append(p)
        else:
            decay.append(p)

    groups = [
        {"params": decay, "weight_decay": cfg.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=cfg.lr, betas=cfg.betas)


@torch.no_grad()
def evaluate(model, val_data, seq_len, device, batches=5, batch_size=8):
    model.eval()
    losses = []
    for _ in range(batches):
        x, y = get_batch(val_data, batch_size, seq_len, device)
        _, loss, _ = model(x, y)
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)


def save_checkpoint(path, model, optimizer, scaler, step, run_name, model_cfg):
    torch.save(
        {
            "step": step,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "run_name": run_name,
            "attention_type": model_cfg.attention_type,
        },
        path,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--attention", choices=["standard", "differential"], default="differential")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--max-steps", type=int, default=None, help="override TrainConfig.max_steps")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_cfg = TrainConfig()
    if args.max_steps is not None:
        train_cfg.max_steps = args.max_steps

    # A checkpoint's architecture is fixed at save time -- on resume, the
    # checkpoint's attention_type always wins over the --attention default,
    # otherwise we'd silently build the wrong model and get a state_dict
    # mismatch (or worse, load bad weights into a differently-shaped model).
    ckpt = None
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        attention_type = ckpt["attention_type"]
        run_name = ckpt["run_name"]
    else:
        attention_type = args.attention
        run_name = args.run_name or f"{attention_type}_{int(time.time())}"

    model_cfg = demo_model_config(attention_type=attention_type)

    Path(train_cfg.checkpoint_dir).mkdir(exist_ok=True)
    Path("results").mkdir(exist_ok=True)

    train_data = load_data(Path(train_cfg.data_dir) / "train.bin")
    val_data = load_data(Path(train_cfg.data_dir) / "val.bin")

    model = QikGPT(model_cfg).to(device)
    optimizer = build_optimizer(model, train_cfg)
    scaler = torch.amp.GradScaler(device=device, enabled=(device == "cuda"))

    start_step = 0
    if ckpt is not None:
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scaler.load_state_dict(ckpt["scaler"])
        start_step = ckpt["step"] + 1
        print(f"resumed '{run_name}' ({attention_type}) from {args.resume} at step {start_step}")

    log_path = Path("results") / f"{run_name}_loss.csv"
    log_file = open(log_path, "a" if args.resume else "w")
    if not args.resume:
        log_file.write("step,loss,val_loss,lr,tokens_per_sec\n")

    print(f"run={run_name} attention={attention_type} device={device}")
    print(f"params={model.num_params():,} (attention={model.attention_params():,})")
    print(f"max_steps={train_cfg.max_steps} batch_size={train_cfg.batch_size} "
          f"grad_accum={train_cfg.grad_accum_steps} seq_len={model_cfg.max_seq_len}")

    t0 = time.time()
    tokens_seen = 0

    for step in range(start_step, train_cfg.max_steps):
        lr = get_lr(step, train_cfg)
        for group in optimizer.param_groups:
            group["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0

        for _ in range(train_cfg.grad_accum_steps):
            x, y = get_batch(train_data, train_cfg.batch_size, model_cfg.max_seq_len, device)
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=(device == "cuda")):
                _, loss, _ = model(x, y)
                loss = loss / train_cfg.grad_accum_steps
            scaler.scale(loss).backward()
            step_loss += loss.item()
            tokens_seen += x.numel()

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
        scaler.step(optimizer)
        scaler.update()

        is_last = step == train_cfg.max_steps - 1
        if step % 20 == 0 or is_last:
            elapsed = time.time() - t0
            tok_per_sec = tokens_seen / elapsed if elapsed > 0 else 0.0

            val_loss = ""
            if step % train_cfg.eval_every == 0 or is_last:
                val_loss = evaluate(model, val_data, model_cfg.max_seq_len, device)

            msg = f"step {step:6d} | loss {step_loss:.4f} | lr {lr:.2e} | tok/s {tok_per_sec:,.0f}"
            if val_loss != "":
                msg += f" | val {val_loss:.4f}"
            print(msg)

            log_file.write(f"{step},{step_loss},{val_loss},{lr},{tok_per_sec:.0f}\n")
            log_file.flush()

        if (step > 0 and step % train_cfg.checkpoint_every == 0) or is_last:
            tag = "final" if is_last else f"step{step}"
            ckpt_path = Path(train_cfg.checkpoint_dir) / f"{run_name}_{tag}.pt"
            save_checkpoint(ckpt_path, model, optimizer, scaler, step, run_name, model_cfg)
            print(f"  checkpoint saved: {ckpt_path}")

    log_file.close()
    print("done.")


if __name__ == "__main__":
    main()
