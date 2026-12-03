# Multi-Head Spectral Memory — 2026-12-03 experiment

## Hypothesis

Split associative Fourier memory into independent heads, retrieve with a query, and use the retrieved spectrum to **correct the persistent spectral state** of a Spectral Burst decoder. This combines the user's multi-head spectral memory idea with the prior HRR frequency correction experiment.

1. **Write**: each key is routed into a head and bound to its value in the complex frequency domain: `M_h += FFT(key_h) * FFT(value_h)`.
2. **Read**: `R_h = conj(FFT(query_h)) * M_h` (approximate retrieval, subject to interference).
3. **Correct**: a learned query-dependent head router computes `gate_h`. A complex trainable gain transforms each `R_h`, and `Z_next = Z + eta * pack(sum/head-gated R_h)`.
4. **Fire**: a learned fire probability is predicted from spectral state change. A downstream decoder could IFFT and emit a token block. **This demo does not train that decoder.**

`MultiHeadSpectralRefiner` is an untrained architectural block with a verified differentiable forward/backward pass, not a trained model.

## Tests completed

- Episodic synthetic Key-Value lookup, values randomly reassigned each episode; **not natural language evaluation**.
- 64, 128 and 256 unique keys, value vocabulary 64, 3 seeds × 768 episodes each = **2,304 held-out random queries per condition**.
- Baseline and multi-head implementations are **untrained**. They use random spectral codebooks and an oracle key-to-head assignment.
- Head 0 only is corrupted in the *localized noise* stress setting. The "oracle notch" removes the known noisy band and is not learned.
- Tested on CPU using PyTorch 2.10; no GPU benchmark.

| 256 pairs | State memory | Clean accuracy | Localized-noise accuracy |
| --- | ---: | ---: | ---: |
| 1 head × 512 real dims | 2,056 B | 18.88% | 13.93% |
| 2 heads × 256 dims (fixed total) | 2,064 B | 20.83% | 16.58% |
| 4 heads × 128 dims (fixed total) | 2,080 B | 20.57% | 18.75% |
| 8 heads × 64 dims (fixed total) | 2,112 B | 18.71% | 17.58% |
| 8 heads × 512 dims EACH (8× budget) | 16,448 B | 93.36% | 86.81% |

**Interpretation**: partitioning does not automatically increase capacity under a fixed budget. The very large benefit from wide heads costs ~8× the dynamic memory and larger codebooks. Localized corruption appears less damaging because queries routed to other heads avoid the damaged head. This is an engineered stress test, not general proof of noise-robust recall.

The memory number is **dynamic complex64 spectral state only**; excludes the static key/value codebooks, routing maps, program allocations, and training/activation memory. The fixed-head state size differs slightly due to redundant rFFT endpoint bins. The key router is an oracle mapping derived from key IDs; an actual language model would need to learn query-dependent routing and storage jointly.

## Run

```bash
pip install torch numpy
python test_smoke.py
python multihead_experiment.py --device cpu --examples 768 --batch 64 --output results_new.json
```

CUDA test on RTX 3090 (if PyTorch CUDA is installed):

```bash
python multihead_experiment.py --device cuda --examples 768 --batch 64 --output results_gpu.json
```

The benchmark uses no mixed precision and is intended for correctness/comparison, not peak GPU inference throughput.

## Important next steps

1. Train the head router and spectral correction module end-to-end on synthetic **held-out query-key/value** tasks.
2. Replace oracle key sharding with learned routing, and show generalization to unseen keys/queries.
3. Compare against a standard Transformer with equal **parameter and state memory** budgets.
4. Integrate the corrected spectral state into a block-generating language model and benchmark perplexity, exact retrieval, token throughput and peak VRAM.

This work is a prototype, not evidence that attention-free spectral LLMs outperform Transformers.
