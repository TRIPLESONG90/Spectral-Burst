# Position-preserving Spectral Burst vs Transformer — 2026-12-03

## Core change

The previous FFT-based block predictor used the **last hidden token plus the mean of all hidden tokens** to create a single vector for predicting 8 output positions. That discards position-specific details. This package keeps **all prefix hidden states** and lets a short 8-slot output decoder read them through cross-attention. It also includes a residual shortcut from the last 8 *observed prefix* tokens to the output slots; **no ground-truth output tokens are passed to the model**.

This is a **hybrid** FFT + short cross-attention model, **not** attention-free or a fully Fourier-native model. The FFT mixer still executes FFT/IFFT in each encoder layer, not once at model input and output. No external HRR memory, Memory Writer, learned memory router, or KV cache is used. Each model predicts 8 future character/token positions in parallel, not via a GPT-style autoregressive decoder.

Attention shape in the hybrid: `B output slots × N observed tokens`, rather than the Transformer's `N × N` self-attention. Thus the context mixing component has roughly `O(N d log N)` FFT cost plus `O(B N d)` slot reading, besides projections and FFNs. There is no guarantee this is a better language model or that throughput advantages transfer to GPU.

## Models

- `vanilla_spectral`: original FFT encoder and last-plus-mean pooled decoder; has separate FFT refinement layers.
- `spectral_token_read`: FFT encoder with token-preserving short cross-readout and observed-suffix skip.
- `transformer_token_read`: PyTorch transformer encoder, **identical short cross-readout and suffix skip**, width adjusted to approximately match spectral model parameter count when `--match-params` is used.
- `local_token_read`: independent MLP at each token, with same short readout and suffix skip. **Important control to isolate the contribution of FFT**; parameter count is not matched.

Every task has disjoint pseudo-random training and validation instances; the text benchmark comes from the same simple synthetic grammar for both splits and is NOT a real-world corpus.

## Measured trained-model results (CPU only)

PyTorch 2.10.0 CPU, 4 threads, batch=1 forward latency median, **no RTX 3090 GPU measurements**. Accuracy is over held-out instances. Training steps and data are equal *within* each experiment, though model parameter counts and FLOPs are not exactly equal. Copy is intentionally easy because the input's final 8 tokens are visible; this is an architectural skip and **not proof of general retrieval or reasoning**.

### Copy the last 8 observed tokens — 128 context, 350 train steps, seed 42

| Model | Parameters | Validation token accuracy | Exact 8-token blocks | Median latency |
|---|---:|---:|---:|---:|
| Original Vanilla Spectral | 73,920 | 13.79% | 0.00% | 0.619 ms |
| Spectral Token Readout | 79,936 | **100.00%** | **100.00%** | **0.380 ms** |
| Transformer Token Readout | 121,664 | **100.00%** | **100.00%** | 0.925 ms |

This first pilot used the **same embedding width**, not matched parameter count. Subsequent studies use `--match-params` for Transformer.

### Synthetic Korean next-character block — 512 context, 400 steps, seed 42

| Model | Parameters | Validation perplexity ↓ | Char accuracy ↑ | Exact 8-char block ↑ | Median forward ms ↓ |
|---|---:|---:|---:|---:|---:|
| Original Vanilla Spectral | 145,713 | 3.173 | **57.20%** | **2.15%** | 1.112 |
| Spectral Token Readout | 151,729 | **3.136** | 55.54% | 0.98% | 0.886 |
| Transformer Token Readout | 144,305 | 3.381 | 54.03% | 0.00% | 1.856 |
| No-FFT Local MLP Token Readout | 85,937 | 3.373 | 54.86% | 0.39% | **0.596** |

The PPL advantage of the hybrid vs Transformer is **one seed on a templated synthetic grammar**, not statistical proof. Exact-block correctness is low for all models. **MLP runs faster than the FFT hybrid**, showing that not all speed gains are caused by FFT.

### Random Key-Value lookup — 128 context, 500 steps, 2 seeds, 512 validation cases per seed

| Model | Average token lookup accuracy |
|---|---:|
| Original Vanilla Spectral | 1.95% |
| Spectral Token Readout | 2.06% |
| Transformer Token Readout | 1.04% |
| No-FFT Local MLP Token Readout | 1.95% |

Chance is approximately `1 / 62 = 1.61%`. **All models failed at accurate associative memory retrieval** under these small training conditions.

### Copy the 8-token span *after an arbitrarily placed unique marker* — 128 context, 600 steps, seed 42

| Model | Validation token accuracy | Exact 8-token block |
|---|---:|---:|
| Original Vanilla Spectral | 2.08% | 0% |
| Spectral Token Readout | 2.83% | 0% |
| Transformer Token Readout | 2.39% | 0% |
| No-FFT Local MLP Token Readout | 2.56% | 0% |

When the answer is at an arbitrary location rather than the immediately visible suffix, the shortcut cannot solve it. **None of these small models learned the task adequately**.

## Forward-only context scaling (CPU; untrained models)

| Context | Spectral Token Read | Transformer Token Read | Ratio Transformer / Spectral | No-FFT Local MLP |
|---|---:|---:|---:|---:|
| 128 | 0.498 ms | 0.904 ms | 1.8× | 0.356 ms |
| 512 | 0.742 ms | 1.759 ms | 2.4× | 0.510 ms |
| 1,024 | 1.080 ms | 6.727 ms | 6.2× | 0.643 ms |
| 2,048 | 1.612 ms | 47.288 ms | 29.3× | 1.081 ms |

These timings do **not** compare streaming GPT decoding with KV caching, and cannot establish equal-quality LLM performance. FFT models in this code have learned **context-specific frequency weights**, causing parameter count to increase with context length; this is a practical scale-up limitation to fix.

## Install and replay

```bash
pip install -r requirements.txt
python test_smoke.py
python run_experiment.py --device cpu --task repeat --contexts 128 --steps 350 --seeds 42 --out replay_copy
python run_experiment.py --device cpu --task text --contexts 512 --steps 400 --seeds 42 --match-params --out replay_text
python run_experiment.py --device cpu --task retrieve --contexts 128 --steps 500 --seeds 42 43 --match-params --out replay_retrieval
python run_experiment.py --device cpu --task marker_copy --contexts 128 --steps 600 --seeds 42 --match-params --out replay_marker
python speed_sweep.py --device cpu --contexts 128 512 1024 2048 --output my_speed.json
python demo_text.py --checkpoint runs_text/spectral_token_read_text_c512_s42.pt
```

On **Windows with RTX 3090 24 GB**, install an NVIDIA CUDA-enabled PyTorch build from the official PyTorch install instructions and run `./run_3090_quick.ps1`. `./run_3090.ps1` runs a longer 3-seed, more comprehensive test suite and saves checkpoints; note that it trains multiple configurations and is compute-intensive. CUDA peak allocation is written to the result JSON. Run the same configs and seed lists if comparing different devices; CPU performance should not be extrapolated to an RTX 3090.

## Research interpretation and next step

1. Position-specific retrieval **fixes the trivial recent-suffix copy bottleneck** but does NOT solve arbitrary-position copy or exact KV recall.
2. On one small structured-text corpus, the hybrid gives lower PPL and lower CPU latency than the approximately parameter-matched Transformer. **No open-domain language ability was established.**
3. The non-FFT control is even faster, so FFT must prove a **quality-per-compute advantage on long-range tasks**, rather than an artificial speed advantage against quadratic full self-attention.
4. The key next experiment is **generalizable content-addressed retrieval** without a hardcoded suffix shortcut. Compare a learned local shift-and-retrieve readout, a short sparse cross-attention readout, and FFT token mixing vs local MLP under a fixed parameter and FLOP budget. Then test actual text, 3+ seeds, RTX 3090 prefill/decode, and CUDA peak VRAM.

The outputs are exploratory engineering measurements, not evidence that the design surpasses state-of-the-art Transformers. Raw JSON, train scripts, and example checkpoints are included.
