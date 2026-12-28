import sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parent.parent
SNAP = ROOT / "qikai_snapshot"
sys.path.insert(0, str(SNAP))
sys.path.insert(0, str(SNAP / "tokenizer"))
from configs.demo import demo_model_config
from model.model import QikGPT
from tokenizer import BPETokenizer

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEQ = 512

def load_tokenizer():
    return BPETokenizer.load(str(SNAP / "tokenizer" / "tokenizer.json"))

def load_model(run_dir):
    ckpt = torch.load(Path(run_dir) / "final.pt", map_location=DEVICE)
    m = QikGPT(demo_model_config(attention_type=ckpt["attention_type"])).to(DEVICE)
    m.load_state_dict(ckpt["model"])
    m.eval()
    return m

def run_dirs():
    return [d for d in sorted((ROOT / "runs").iterdir()) if (d / "final.pt").exists()]

@torch.no_grad()
def generate(model, ids, n_new, gen=None, temperature=0.8, top_k=40, greedy=False):
    ids = list(ids)
    for _ in range(n_new):
        x = torch.tensor([ids[-SEQ:]], device=DEVICE)
        out = model(x)
        logits = (out[0] if isinstance(out, tuple) else out)[0, -1, :].float()
        if greedy:
            nxt = int(logits.argmax())
        else:
            logits = logits / temperature
            v, _ = torch.topk(logits, top_k)
            logits[logits < v[-1]] = -float("inf")
            nxt = int(torch.multinomial(torch.softmax(logits, -1), 1, generator=gen))
        ids.append(nxt)
    return ids