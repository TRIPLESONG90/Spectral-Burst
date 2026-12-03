# Spectral Burst vs Transformer — context scaling (CPU)

## Result

Model inputs are **random tokens and weights are untrained**. Measures one forward pass on a batch of 1 with an input context of N tokens, producing 8 output logits in parallel. This is **not** a measure of valid language generation, autoregressive decode TPS, or a fair end-to-end LLM comparison. The two architectures differ. Both use dim=32 and 2 main layers; Spectral Burst additionally has 2 output refinement layers; Transformer uses a 2-layer encoder + 1-layer decoder with ordinary full self-attention.

Main run:

| Context | Spectral median (ms) | Transformer median (ms) | Transformer/Spectral |
|---:|---:|---:|---:|
|128|0.5007|0.6482|1.29x|
|512|0.6489|2.5900|3.99x|
|1024|0.8082|6.6424|8.22x|
|4096|1.8068|213.5031|118.2x|
|8192|3.8728|682.5530|176.3x|

Short-length auxiliary run (same setup, measured in separate executions):

| Context | Spectral median (ms) | Transformer median (ms) |
|---:|---:|---:|
|8|0.4612|0.5904|
|16|0.4560|0.4382|
|32|0.5223|0.5823|
|64|0.5964|0.7354|
|96|0.8818|0.6511|
|128|0.5709|0.8227|
|256|0.6373|1.1100|

Very short timings can fluctuate, so an exact crossover cannot be inferred. The key finding is that quadratic self-attention scales worse than the implemented FFT token mixing on this CPU for large N.

Peak reported max RSS of process at N=8192: spectral 268.2 MiB vs transformer 1292.8 MiB. This includes the Python interpreter and Torch runtime and is **not** isolated model activation memory. PyTorch model weights are untrained and initialized afresh for each length; learned input position embeddings and frequency filters also vary in length.

## Reproduce

Requirements: Python 3.10+, torch (tested PyTorch 2.10.0+cpu). Keep project folders beside each other:

```
parent/
  spectral_burst_language/model.py
  spectral_burst_benchmark/benchmark.py
  spectral_context_scaling/benchmark_context.py
```

Run from `parent`:

```
python spectral_context_scaling/benchmark_context.py
python spectral_context_scaling/benchmark_context.py --lengths 8 16 32 64 96 128 256 --output spectral_context_scaling/results_short.json
```

Each model and sequence length executes in a fresh subprocess, with a configurable timeout. Each forward pass uses PyTorch inference_mode(), 4 CPU threads and batch size 1. Results are saved in results.json and results_short.json including individual timings.

## What remains to test

* Actually train both models on sufficiently long, held-out natural language sequences and compare perplexity and long-range recall.
* Compare quality-aligned models with parameter count and training FLOPs controlled.
* Compare against modern causal FlashAttention/SDPA with KV cache and real decoding; the transformer here re-encodes the full prefix for each forward pass.
* Measure prefill separately from autoregressive or burst generation TPS.
* Benchmark on the user's RTX 5090 GPU, as this CPU sandbox has no CUDA GPU.
* Compare peak **incremental** activation memory under controlled conditions, not process RSS.
