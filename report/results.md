# QikEval results

Seeds used: standard = 3, differential = 3. Values are mean ± spread (standard deviation across seeds).

| Metric | standard | differential | gap | read |
|---|---|---|---|---|
| Loss, general text (lower better) | 3.404 ± 0.010 | 3.429 ± 0.011 | +0.025 | gap is bigger than the spread |
| Perplexity, general text (lower better) | 30.087 ± 0.310 | 30.843 ± 0.335 | +0.757 | gap is bigger than the spread |
| Loss, science Q&A (lower better) | 3.221 ± 0.012 | 3.245 ± 0.016 | +0.024 | gap is bigger than the spread |
| Perplexity, science Q&A (lower better) | 25.057 ± 0.299 | 25.673 ± 0.401 | +0.617 | gap is bigger than the spread |
| Distinct words, 1-gram (higher = more varied) | 0.321 ± 0.003 | 0.323 ± 0.005 | +0.002 | gap is within the spread, may be luck |
| Distinct words, 2-gram (higher = more varied) | 0.607 ± 0.005 | 0.612 ± 0.010 | +0.005 | gap is within the spread, may be luck |
| Repeated 3-grams (lower = less repetitive) | 0.242 ± 0.004 | 0.241 ± 0.010 | -0.001 | gap is within the spread, may be luck |
| Recall, shortest filler (0 tokens) | 0.000 ± 0.000 | 0.000 ± 0.000 | +0.000 | gap is within the spread, may be luck |
| Recall, longest filler (440 tokens) | 0.000 ± 0.000 | 0.000 ± 0.000 | +0.000 | gap is within the spread, may be luck |
| Recall, no-fact control (luck level) | 0.000 ± 0.000 | 0.000 ± 0.000 | +0.000 | gap is within the spread, may be luck |

## Cost (one measurement, same batch size)

| | params | tokens/sec | peak memory MB |
|---|---|---|---|
| standard | 6,784,256 | 82,032 | 771 |
| differential | 7,573,766 | 33,894 | 1,385 |

Differential is 58.7% slower and uses 79.6% more memory.
