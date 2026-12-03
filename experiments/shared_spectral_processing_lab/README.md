# Shared Spectral Memory + Multi-Head Processing — CPU Research Lab (2026-12-03)

This experiment extends the Spectral Burst proof-of-concept. **It is a synthetic episodic Key-Value retrieval test, not a trained language model and not a Transformer-versus-spectral demonstration.**

## Research question

If we **preserve one spectral associative memory** of fixed width D=512 and divide only the **neural readout / correction layer into 8 heads**, does retrieval improve compared with using one neural head? Does it beat the raw Fourier/Holographic associative readout?

## Three trainable conditions

1. `single`: one complex spectral memory, one MLP for correction/readout (`~74,177` learned parameters).
2. `split`: the same real-dimensional spectral state is sharded into 8 memories (head width 64), a known deterministic key-to-head mapping, and a single MLP readout (`~75,969` learned parameters).
3. `shared8`: one full-width spectral memory; *all eight processing heads read the same recovered spectrum*, each processes its own 16 hidden features, and query-dependent gating fuses their outputs (`~78,745` learned parameters).

All methods store random key/value associations using Fourier binding `M = sum(FFT(key)*FFT(value))`, query retrieval `R = conj(FFT(query))*M`. The models receive the same training protocol, 160 or 1000 steps, batch 32, and fixed spectral codebooks. Every episode reshuffles the values associated with sampled keys. Evaluation uses new episode pairings, with seeds fixed across before/after evaluation. No natural language is involved.

Raw baselines (`raw_shared`, `raw_split`) score the uncorrected spectral recall against the fixed value codebook and **do not train a neural readout**. Raw shared is a particularly important quality control: the correction mechanism should exceed it, not merely exceed a weak learned single-head reader.

## Memory accounting

- Dynamic shared spectral state: rFFT of 512 real dimensions = 257 `complex64` = **2,056 bytes**.
- Sharded 8 × 64: 8 × 33 `complex64` = **2,112 bytes**, 56 B of replicated DC/Nyquist endpoints.
- Extra learned parameters: 74,177 vs 75,969 vs 78,745, *not exactly identical*. Static key/value codebooks and deterministic head route map are not counted as dynamic state; full process memory is far larger.

## Accuracy: averages of 3 seeds, 160 steps

| Stored pairs | Single (shared) | Shared-8 processing | Split-8 memory | Raw shared | Raw split |
|---|---:|---:|---:|---:|---:|
| 64 | 54.9% | 65.8% | 66.7% | **68.5%** | 68.2% |
| 128 | 29.0% | 34.1% | 39.1% | 37.6% | **39.6%** |
| 256 | 15.5% | 19.1% | 20.0% | 19.1% | **20.3%** |

## Accuracy: averages of 2 completed seeds, 1000 steps

| Stored pairs | Single (shared) | Shared-8 processing | Split-8 memory | Raw shared | Raw split |
|---|---:|---:|---:|---:|---:|
| 64 | 49.3% | 55.3% | 56.3% | **67.7%** | **67.7%** |
| 128 | 27.1% | 30.1% | 28.9% | 38.8% | **39.6%** |
| 256 | 13.6% | 15.2% | 16.6% | 19.1% | **19.9%** |

A third long-run attempt was interrupted by an execution timeout. Its results are excluded rather than fabricated.

### Interpretation

- **Yes**: splitting only *processing* into eight heads with a shared Fourier memory improved accuracy versus the trained one-head readout in all measured settings.
- **No**: it did **not** improve on the simple non-learned Fourier memory lookup in this experiment. A larger network did not recover information that the shared spectral memory had already lost, and in this particular training setup the learned residual degraded reliable readout.
- More training did not cure this; 1,000-step runs generally performed worse than raw readout. This can be poor architecture/optimization rather than a fundamental limitation, and must be diagnosed before drawing general conclusions.
- These are tiny synthetic tests. They provide **no evidence of LLM superiority, Transformer parity, GPU speed advantage or reliable long-range language understanding**.
- CPU forward-only readout timings on one short run (batch=32, *excludes associative memory construction*): single ~0.052ms median, shared8 ~0.365ms, split ~0.073ms. GPU results are not measured and may differ substantially.

## Reproduce

```bash
pip install torch
python test_smoke.py
python experiment.py --seed 71 --steps 160 --eval 768 --output results_test.json
python experiment.py --seed 71 --steps 1000 --eval 2048 --output results_long_test.json
python build_summary.py
```

To run on RTX 3090, install a CUDA-enabled PyTorch build. This version of the script intentionally runs on CPU by default; it is not a validated GPU performance benchmark.

## More meaningful next steps

1. Train **a correction term that is regularized to zero**, so it cannot easily destroy the raw Fourier lookup.
2. Compare quality *at equal parameter count, compute, and actual bytes including all static codebooks and routing*.
3. Evaluate unseen key identities, not just unseen key→value assignments.
4. Use a language model data task with learned embeddings and a **FlashAttention-backed Transformer** as baseline.
5. Test GPU memory, latency and throughput with real generated token blocks and enough training to reach matched language-model loss.
