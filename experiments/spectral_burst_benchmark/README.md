# Spectral Burst vs Transformer block decoder — reproducible CPU benchmark

This is a **small, synthetic, character-level comparison** of the previously created `Spectral Burst Language Model` against a Transformer encoder + parallel block decoder. This is NOT evidence of production LLM capability or superior efficiency at long context.

## Run

Requires Python 3.10+ and `torch`. Only `torch` is used.

```bash
python benchmark.py --steps 300 --seed 42
python benchmark.py --steps 300 --seed 43 --output seed_43
python benchmark.py --steps 300 --seed 44 --output seed_44
python summarize.py
```

The `benchmark.py` script loads the baseline spectral model from `../spectral_burst_language/model.py`. The zip includes that sibling directory (including its original v0.1 demo and scripts).

## Controlled settings

- Same synthetic Korean sentence generator, disjoint sentence samples for train/val; **templates and word vocab overlap**.
- 8-character observed context, 8-character future block predicted in parallel.
- 300 AdamW steps, batch size 48, same loss and initial seed convention, CPU 4 threads.
- Similar number of parameters (31,846 spectral vs 32,686 Transformer, ~2.6% difference).
- The Transformer is a one-layer parallel `TransformerDecoder` with a 1–3-layer encoder, **not** a regular autoregressive causal GPT. This makes the output interface comparable, but architecture, FLOPs, and training compute are not exactly matched.
- Each run measured on the CPU; no GPU visible in this environment. Inference measurements exclude tokenization and checkpoint loading. All 8 characters are predicted simultaneously, *not* fully autoregressively.
- The spectral model uses rFFT/iFFT inside its layers. It does **not** preserve a native frequency-domain state or implement biological spikes; the 'fire' heuristic is not included in the main timing measurement.

## Results (3 runs, seeds 42/43/44)

| Metric | Spectral Burst (mean) | Transformer block (mean) |
| --- | ---: | ---: |
| Parameters | 31,846 | 32,686 |
| Validation perplexity | 2.744 | 2.918 |
| Validation token accuracy | 59.08% | 58.56% |
| Validation exact 8-character block accuracy | 0.80% | 1.22% |
| Inference latency batch 1 | 0.547 ms | 0.386 ms |
| Inference latency batch 16 | 0.814 ms | 0.756 ms |

These are the averages of the separately recorded per-seed measurements; run `summarize.py` for unrounded values. The practical lesson is that FFT mixing **does not automatically improve latency**, even when sequence mixing has better big-O at long lengths. These contexts are far too short to reach an FFT advantage.

## About memory

We report parameters and FP32 parameter bytes (spectral: 127,384 bytes; Transformer: 130,744 bytes). They are NOT measured total RAM/VRAM. The OS CPU PyTorch allocator makes comparable peak RSS noisy, and no CUDA is available. **No claim of lower VRAM use is justified from these numbers.**

## Limits and next valid experiment

- 8-character context is not a meaningful long-context benchmark.
- Training and validation generated from the same small sentence templates, so any 'generalization' is only to new combinations of known tokens.
- Evaluate cross-seed variance and exact-block accuracy; differences are fragile.
- For a serious comparison: use a tokenizer, at least millions of real tokens with document-disjoint validation, matched compute/quality targets, and compare 1K/8K/32K context on the same GPU, with warm-up and peak allocated/reserved VRAM measured via torch.cuda.max_memory_allocated/reserved.
- The current FFT layers rely on fixed token lengths and circular convolution. Scaling to long causal autoregressive generation needs additional architecture work.
