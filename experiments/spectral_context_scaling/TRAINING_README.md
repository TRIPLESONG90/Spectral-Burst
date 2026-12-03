# Spectral Burst vs Transformer: trained long-context experiment (2026-12-03)

## Reproduction
From the directory containing `spectral_burst_language`, `spectral_burst_benchmark`, and `spectral_context_scaling`:

```bash
pip install torch
python spectral_context_scaling/train_long_context.py --contexts 128 512 --steps 200 --batch 4 --threads 2
```

The implementation compares **conditional next-eight-character block prediction** from a full context, *not* general autoregressive language modeling. Synthetic Korean sentence streams are independently sampled for training and validation (different seeds) but share a finite template vocabulary. Each method sees identical generated streams and training sample indices.

## Matched results: 200 steps, batch 4, CPU, seed 42

| Context | Method | Parameters | Validation PPL | Token accuracy | Full-block accuracy | Forward median | Training wall time |
|---:|---|---:|---:|---:|---:|---:|---:|
| 128 | Spectral | 28,101 | 25.0872 | 22.46% | 0% | 0.532 ms | 0.95 s |
| 128 | Transformer | 38,821 | 35.2837 | 18.95% | 0% | 0.642 ms | 1.69 s |
| 512 | Spectral | 64,965 | 26.8009 | 19.24% | 0% | 0.621 ms | 1.25 s |
| 512 | Transformer | 51,109 | 40.1733 | 16.31% | 0% | 3.207 ms | 10.02 s |
| 1024 | Spectral only | 114,117 | 25.0198 | 20.90% | 0% | 0.746 ms | 2.00 s |

The Transformer 1024 case was interrupted by the CPU execution limit; no direct pair exists at that length. These results are *not* evidence of superior general LM performance.

An additional 800-step experiment successfully completed 128-token training for both models, reaching spectral 51.37% vs transformer 37.60% validation character accuracy; at 512 tokens, spectral reached 52.05%, but the transformer run did not finish. These partial data are included in `trained_800.json` if the file is present, and should **not** be represented as matched comparisons at 512.

## Limitations
- The Transformer baseline has full self-attention and a cross-attention decoder; neither implementation is a standard autoregressive LLM with KV caching.
- The Spectral architecture is substantially different and uses a context-length-specific learned frequency response, while the baseline uses learned positional embeddings. Context length also changes parameter counts.
- This is a tiny, synthetic, character-level prediction benchmark. Complete eight-character blocks remain at **0% accuracy** after 200 steps.
- No real-language generalization study, GPU result, peak VRAM result, or long-context generation benchmark has been completed.
- Comparisons are fixed-context forward passes, not incremental generation with caching.
