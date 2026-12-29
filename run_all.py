import json, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
S = json.load(open(ROOT / "settings.json"))
py = sys.executable

for seed in S["seeds"]:
    for attn in S["attention_types"]:
        if not (ROOT / "runs" / f"{attn}_seed{seed}" / "final.pt").exists():
            subprocess.run([py, "evals/train_fair.py", "--attention", attn, "--seed", str(seed)],
                           check=True, cwd=ROOT)

for script in ["eval_loss", "speed_mem", "eval_prompts", "eval_recall", "make_report"]:
    if (ROOT / "evals" / f"{script}.py").exists():
        subprocess.run([py, f"evals/{script}.py"], check=True, cwd=ROOT)