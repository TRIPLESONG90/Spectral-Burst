# Shared Spectral Memory — Learned Writer & Feedback Consolidation

2026-12-03 · CPU research prototype · reproducible PyTorch code.

## Key finding

**Changing the memory writer is more useful than adding an 8-head readout in this particular synthetic task.**
A learned, frequency-band write gate by itself did **not** improve retrieval accuracy.
A different technique—iteratively re-reading stored key/value pairs and correcting their spectral representation—did improve recall strongly at 64–128 associations, but used more compute and required retaining the whole input block during the write.

**This is NOT a language model**, not a benchmark against an optimized Transformer, and not evidence of lower total memory usage. Both baseline and new methods use one 257-coefficient `complex64` dynamic memory state (**2,056 bytes**). Additional codebooks, trainable parameters and transient activations exist outside it.

## Setup

- Fixed key codebook: 768 possible keys; 512 used for training/evaluation and 256 unseen key identities reserved for additional validation.
- Fixed value codebook: 64 possible discrete values.
- Each *episode* reassigns 64 / 128 / 256 **random key-value associations**; query is one key that was stored in that episode. Test episodes are independently generated.
- All three methods within each experiment are scored on the **same episodes**, not separate samples.
- Dynamic memory: HRR-style frequency binding `M = sum(FFT(key_i) * FFT(value_i))`, then query-conditioned retrieval via conjugation.
- Training: 3 seeds (61, 62, 63); frequency-gated writer with/without 8-head residual reader: 250 steps at batch size 12; feedback-rate learner: 180 steps with batch size 12.
- Evaluation: 768 independent queries per seed and condition for Experiment A, 1,024 independent queries per seed and condition for Experiment B.
- Metrics: exact choice among 64 values (random guess 1.5625%).
- CPU / PyTorch 2.10.0+cpu; CUDA device **not available** in the tested runtime.

## Experiment A — Learned frequency-selective write and multihead read

The key-value binding is written with a learned per-frequency band gain:

```text
M = sum_i (K_i * V_i) * WriteGain_theta(K_i, V_i)
read = conjugate(Q) * M
out = score(read, values) + MultiHeadResidual(read)  # only third model
```

Both trainable variants are initialized to give *exactly identical logits* to raw HRR before training.

| Associations | Raw HRR | Learned Writer | Learned Writer + 8-head Reader |
|---:|---:|---:|---:|
| 64 | 68.14% | 67.97% | 67.62% |
| 128 | 37.98% | 37.37% | 37.72% |
| 256 | 18.79% | 18.66% | 18.97% |

**Result:** No consistent accuracy improvement. A trainable frequency gate has **3,632** parameters. Gate+8-head Reader has **82,376** parameters. These are **in addition to** the 2,056-byte dynamic spectral memory and fixed codebook.

## Experiment B — Feedback-based memory consolidation

The memory initially holds the same HRR binding. While the original input key-value block is still available, the writer makes **four correction passes**:

```text
M = sum(K_i * V_i)
for pass in range(4):
    retrieved_values = retrieve_all_keys(M, K)
    predicted_code = sum_v softmax(scores)[v] * V[v]
    error = true_value_codes - predicted_code
    M = M + eta(pass, sequence_length) * sum_i(K_i * error_i)
```

Here `eta` is either (1) fixed, untrained, input-length-dependent schedule, or (2) **eight trained scalar parameters** (4 biases + 4 slopes). No new memory heads are created and the final dynamic state remains 2,056 bytes.

| Associations | Raw HRR | Fixed Feedback (no training) | Learned Feedback |
|---:|---:|---:|---:|
| 64 | 68.52% | 99.84% | 95.02% |
| 128 | 38.51% | 51.89% | 51.86% |
| 256 | 19.14% | 20.44% | 20.02% |

### Unseen key identities

These key identities were not included in the learner's optimization examples. They still have a deterministic code in the shared fixed codebook.

| Associations | Raw HRR | Fixed Feedback (no training) | Learned Feedback |
|---:|---:|---:|---:|
| 64 | 67.32% | 99.77% | 94.99% |
| 128 | 38.64% | 51.07% | 51.50% |
| 256 | 20.35% | 22.40% | 22.66% |

**Interpretation:** The big gains arise from **error-correcting spectral writeback**, not from learning the step rates. At 64 associations, fixed-rate feedback even outperformed trained feedback. The learner has not demonstrated an advantage over the untrained feedback controller on held-out episodes.

## Speed and memory trade-offs

CPU batch 1, write 128 associations + answer one query, median of 120 repetitions:

| Implementation | End-to-end episodic memory write + one lookup | Relative time |
|---|---:|---:|
| Raw HRR | 0.0911 ms | 1.0× |
| Fixed Feedback, 4 passes | 1.7719 ms | 19.5× slower |
| Learned Feedback, 4 passes | 2.0256 ms | 22.2× slower |

These microbenchmarks are CPU-only and are *not* LM decoding TPS.

Memory accounting:

- Final episodic spectral state: **257 complex64 coefficients = 2,056 bytes** for every spectral method.
- **Fixed shared codebooks:** (768 keys + 64 values) × 257 × 8 bytes = **1,710,592 bytes ≈ 1.63 MiB**. These are not included in the 2,056-byte state.
- Learned frequency-gated Writer: 3,632 trainable FP32 parameters, approx. 14 KB, besides codebooks.
- Writer + 8-head Reader: 82,376 trainable FP32 parameters, approx. 322 KB, besides codebooks.
- Feedback learner: 8 trainable FP32 scalars, besides codebooks. Note however that **the entire batch of input key-value pairs and intermediate arrays must remain available throughout the 4 correction passes**. This is NOT an online constant-working-memory algorithm.
- Strong trivial control: because keys range 0–767 and values 0–63, each pair can fit in **2 bytes** (10-bit key + 6-bit value). An exact compact dictionary of 256 pairs would occupy approximately 512 bytes of packed records and provide 100% retrieval, although lookup and indexing add implementation overhead. Therefore this experiment does **not** demonstrate a practical memory advantage over exact storage.

## What this says / does not say

**Supported:** Spectral error-correction writeback can improve associative recall from a fixed-size frequency-state representation on this narrow, synthetic task. Simple learned write gating and a learned 8-head Reader did not help.

**Not supported:** Better language understanding, reduced total LLM VRAM, faster tokens-per-second, or superiority to an optimized Transformer. The effect is strongest at 64 associations; at 256 the memory capacity/interference limit remains.

**Next architecture hypothesis:** Make a *genuinely online*, query-adaptive write update without revisiting stored pairs, then integrate this state as a memory module in an autoregressive / block-decoding language model. Compare against exact lookup, linear attention, Mamba/SSM and KV-cached Transformer at matched quality.

## Files

- `experiment.py`: identity-initialized learned frequency-gated Writer and Writer+8-head Reader.
- `iterative_writer.py`: four-pass spectral feedback writer with eight learnable step parameters.
- `eval_fixed_control.py`: matches test episodes and separates learning from fixed feedback.
- `benchmark_full.py`: same-device episodic write-and-read timing.
- `test_smoke.py`: shapes, gradient checks, identity-at-initialization.
- `results_cpu.json`: Experiment A raw per-seed results.
- `feedback_results_cpu.json`: Experiment B learned feedback per-seed results.
- `fixed_feedback_control.json`: main controlled comparison: raw vs fixed vs learned feedback on identical episodes.
- `latency_cpu.json`: CPU timing details.
- `checkpoint_*.pt`, `feedback_checkpoint_*.pt`: trained PyTorch checkpoints.
- `run_3090.ps1`: RTX 3090 CUDA experiment entrypoint; CUDA runtime not available here, so no GPU timings are claimed.

## Reproduction

```bash
pip install -r requirements.txt
python test_smoke.py
python experiment.py --seeds 61 62 63 --steps 250 --batch 12 --eval-samples 768 --save-models --out results_cpu.json
python iterative_writer.py --seeds 61 62 63 --steps 180 --batch 12 --eval-samples 1024 --out feedback_results_cpu.json
python eval_fixed_control.py --samples 1024
python benchmark_full.py --device cpu --out latency_cpu.json
```

Windows + RTX 3090 requires a CUDA-enabled version of PyTorch; then run `./run_3090.ps1` from PowerShell.
