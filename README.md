# QikEval

A fair test setup for comparing standard and differential attention in my own
language model, QikAI (7M parameters, custom BPE tokenizer, trained from scratch).

## What is fair about it
- Same data, tokenizer, model size, training steps (1500) and seeds for both models. Only the attention type changes.
- Validation text is held out by document, shuffled with a fixed seed and de-duplicated. Both models are tested on text neither trained on.
- Every result uses 3 seeds, reported as mean ± spread.
- The original QikAI code is a snapshot (git tag working-v1) and was never edited.

## Results (3 seeds each)
| Metric | standard | differential |
|---|---|---|
| Validation loss, general text | 3.404 | 3.429 |
| Validation loss, science Q&A | 3.221 | 3.245 |
| Perplexity, general text | 30.1 | 30.8 |
| Distinct-2 (variety, 100-token samples) | 0.607 | 0.612 |
| Repeated 3-grams | 0.242 | 0.241 |
| Training speed (tokens/sec) | ~82,000 | ~34,000 |
| Peak memory (MB) | 771 | 1,385 |
| Parameters | 6.78M | 7.57M |

Full table with spreads: `report/results.md`. Charts: `report/`.

## What I found
- Standard attention was slightly better on quality (about 0.025 lower loss). The gap is about twice the spread between seeds, so it is probably real but very small.
- Variety and repetition were the same within the spread.
- Differential attention cost a lot in my implementation: about 59% slower and 80% more memory, with 12% more parameters. It does not use fused kernels, so an optimized version could be cheaper.
- The recall test scored 0.00 for both models, including the no-fact control. At this size and training length neither model can do it, so it could not tell them apart.

## What did not work
- The recall test was too hard for a 7M model trained for 1500 steps.
- Speed numbers move by about 10% between runs on a laptop GPU, so treat them as approximate.

## What to test next
- An easier recall test: score the model's probability of the hidden word against other words instead of asking it to generate the word.
- Longer training and a larger model, where the claimed benefit of differential attention is more likely to show.
- A fused attention kernel to see how much of the cost is the implementation.

## Run it
    python data/make_split.py
    python run_all.py
