import json, statistics as st
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "report"
OUT.mkdir(exist_ok=True)
ATT = ["standard", "differential"]
COL = {"standard": "#4C78A8", "differential": "#E45756"}
LENS = ["0", "50", "150", "300", "440"]

def load(attn, fname):
    res = []
    for d in sorted((ROOT / "runs").glob(f"{attn}_seed*")):
        f = d / fname
        if f.exists():
            res.append(json.load(open(f)))
    return res

def ms(vals):
    return st.mean(vals), (st.stdev(vals) if len(vals) > 1 else 0.0)

METRICS = [
    ("Loss, general text (lower better)", "eval_loss.json", lambda r: r["general"]["loss"]),
    ("Perplexity, general text (lower better)", "eval_loss.json", lambda r: r["general"]["perplexity"]),
    ("Loss, science Q&A (lower better)", "eval_loss.json", lambda r: r["sciq"]["loss"]),
    ("Perplexity, science Q&A (lower better)", "eval_loss.json", lambda r: r["sciq"]["perplexity"]),
    ("Distinct words, 1-gram (higher = more varied)", "eval_prompts.json", lambda r: r["distinct1"]),
    ("Distinct words, 2-gram (higher = more varied)", "eval_prompts.json", lambda r: r["distinct2"]),
    ("Repeated 3-grams (lower = less repetitive)", "eval_prompts.json", lambda r: r["repeat3"]),
    ("Recall, shortest filler (0 tokens)", "eval_recall.json", lambda r: r["0"]),
    ("Recall, longest filler (440 tokens)", "eval_recall.json", lambda r: r["440"]),
    ("Recall, no-fact control (luck level)", "eval_recall.json", lambda r: r["control"]),
]

stats, n_seeds = {}, {}
for a in ATT:
    n_seeds[a] = len(load(a, "eval_loss.json"))
    for label, fname, get in METRICS:
        vals = [get(r) for r in load(a, fname)]
        stats[(a, label)] = ms(vals) if vals else (float("nan"), 0.0)

lines = ["# QikEval results", "",
         f"Seeds used: standard = {n_seeds['standard']}, differential = {n_seeds['differential']}. "
         "Values are mean ± spread (standard deviation across seeds).", "",
         "| Metric | standard | differential | gap | read |", "|---|---|---|---|---|"]
for label, _, _ in METRICS:
    (m_s, s_s), (m_d, s_d) = stats[("standard", label)], stats[("differential", label)]
    gap = m_d - m_s
    spread = max(s_s, s_d)
    if min(n_seeds.values()) < 2:
        read = "only 1 seed, cannot tell yet"
    elif abs(gap) <= spread:
        read = "gap is within the spread, may be luck"
    else:
        read = "gap is bigger than the spread"
    lines.append(f"| {label} | {m_s:.3f} ± {s_s:.3f} | {m_d:.3f} ± {s_d:.3f} | {gap:+.3f} | {read} |")

sp = ROOT / "runs" / "speed_mem.json"
if sp.exists():
    s = json.load(open(sp))
    a, b = s["standard"], s["differential"]
    lines += ["", "## Cost (one measurement, same batch size)", "",
              "| | params | tokens/sec | peak memory MB |", "|---|---|---|---|",
              f"| standard | {a['params']:,} | {a['train_tokens_per_sec']:,} | {a['peak_memory_mb']:,} |",
              f"| differential | {b['params']:,} | {b['train_tokens_per_sec']:,} | {b['peak_memory_mb']:,} |",
              "", f"Differential is {100 * (1 - b['train_tokens_per_sec'] / a['train_tokens_per_sec']):.1f}% slower "
              f"and uses {100 * (b['peak_memory_mb'] / a['peak_memory_mb'] - 1):.1f}% more memory."]
open(OUT / "results.md", "w", encoding="utf-8").write("\n".join(lines) + "\n")

# chart 1: quality
fig, ax = plt.subplots(figsize=(6, 4))
for i, a in enumerate(ATT):
    ys, es = [], []
    for label in ["Loss, general text (lower better)", "Loss, science Q&A (lower better)"]:
        m, e = stats[(a, label)]
        ys.append(m); es.append(e)
    ax.bar([x + i * 0.35 for x in range(2)], ys, 0.35, yerr=es, capsize=4, label=a, color=COL[a])
ax.set_xticks([0.175, 1.175]); ax.set_xticklabels(["general text", "science Q&A"])
ax.set_ylabel("validation loss (lower is better)")
ax.set_title("Quality on text the models never trained on")
ax.legend(); fig.tight_layout(); fig.savefig(OUT / "chart_quality.png", dpi=150); plt.close(fig)

# chart 2: cost
if sp.exists():
    fig, axs = plt.subplots(1, 2, figsize=(7, 3.5))
    for ax, key, title in [(axs[0], "train_tokens_per_sec", "tokens per second (higher better)"),
                           (axs[1], "peak_memory_mb", "peak memory MB (lower better)")]:
        ax.bar(ATT, [s[a][key] for a in ATT], color=[COL[a] for a in ATT])
        ax.set_title(title, fontsize=9)
    fig.tight_layout(); fig.savefig(OUT / "chart_cost.png", dpi=150); plt.close(fig)

# chart 3: recall
fig, ax = plt.subplots(figsize=(6, 4))
for a in ATT:
    runs = load(a, "eval_recall.json")
    if not runs:
        continue
    ax.plot([int(L) for L in LENS], [st.mean(r[L] for r in runs) for L in LENS], marker="o", label=a, color=COL[a])
    ax.axhline(st.mean(r["control"] for r in runs), color=COL[a], linestyle="--", alpha=0.5)
ax.set_xlabel("filler tokens between the fact and the question")
ax.set_ylabel("share of correct answers")
ax.set_title("Recall of a hidden word (dashed = guessing level)")
ax.legend(); fig.tight_layout(); fig.savefig(OUT / "chart_recall.png", dpi=150); plt.close(fig)

print("\n".join(lines))
print("\ncharts saved in", OUT)