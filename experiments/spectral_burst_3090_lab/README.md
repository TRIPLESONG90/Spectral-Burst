# Spectral Burst 3090 Lab — 2026-12-03

## What this is
Reproducible **research test harness** comparing a frequency-domain FFT token-mixing **conditional block predictor** against a Transformer encoder + cross-attention block decoder. Both read a prefix and predict the next 8 tokens simultaneously. They are **not** general-purpose GPT language models. Existing Spectral Burst layers execute FFT **and IFFT each layer**, not the previously discussed spectral-native spiking model; the "fire" is a confidence-based inference heuristic, NOT a trained neuron spike. This is a controlled test of the currently available code, not a proof of the speculative new architecture.

## What has actually been run
`python test_smoke.py` passed. CPU results are stored in `runs/repeat/results.json` and `runs/retrieve/results.json`.

Repeat task: tokens in the last 8 prefix positions should be reproduced in the next 8 output positions. This is deliberately an easy task for an appropriate architecture. It is harder than predicting memorized training strings but not a full language test. For context 128, 180 training steps: spectral 14.16% token accuracy vs Transformer 2.44%. For context 512: spectral 13.87%, Transformer 1.51%. Both **failed** by a reasonable standard and 0% fully correct blocks. The copy-last oracle would achieve 100%. Faster latency therefore does not prove any useful language quality.

Retrieve task: a set of random key-value pairs inside the prefix followed by a query key; output the associated value 8 times. At context 128 and 300 steps, both models scored **1.367%** token accuracy, indistinguishable from the chance-level 1/62 ≈ 1.61%, and thus failed to learn key-value retrieval. This is the most serious architecture weakness exposed by this test.

CPU timings (median, batch 1, full-prefix forward):

| Task | Context | Spectral | Transformer | Ratio |
|---|---:|---:|---:|---:|
| repeat | 128 | 0.609 ms | 0.950 ms | 1.56x |
| repeat | 512 | 0.706 ms | 3.325 ms | 4.71x |
| retrieve | 128 | 0.600 ms | 0.814 ms | 1.36x |

All timings are from this CPU host (PyTorch 2.10.0+cpu). There is **no available NVIDIA GPU**. No RTX 3090 performance claims are made. These are architecture/implementation benchmarks, not claims about usable LLM inference.

## Run from project directory

```sh
python -m pip install -r requirements.txt
python test_smoke.py
python bench.py --device cpu --task repeat --contexts 128 512 --steps 200 --output runs/example
python bench.py --device cpu --task retrieve --contexts 128 --steps 300 --output runs/retrieval
python gpu_sweep.py --device cpu --contexts 128 512 1024 --output runs/cpu_sweep.json
```

### Windows / RTX 3090 24GB

Install CUDA-enabled PyTorch from its official selector at https://pytorch.org/get-started/locally/ (the correct wheel depends on installed drivers). Verify `python -c "import torch;print(torch.cuda.is_available())"` returns `True`. Then from PowerShell:

```powershell
.\run_3090.ps1
```

The GPU sweep may run out of memory for long Transformer contexts (8K); the script records errors and continues. The script reports GPU allocated-memory peaks, but excludes the CUDA context and cached allocator overhead. CPU benchmark results must **not** be compared directly with another host's GPU results.

### Real text

Prepare a UTF-8 document containing substantially more than 10× `context+block` characters. Avoid duplicate documents across train/validation splits. Run:

```sh
python text_train.py --device cuda --text ./my_korean_corpus.txt --context 512 --block 8 --steps 5000 --batch 16 --output runs/real_text
```

It trains a *character-level parallel next-block predictor*. Random splitting of identical documents can lead to high misleading accuracy. This script uses a contiguous 90/10 split but cannot automatically detect duplicate text. Context-wide FFT layers use O(N log N); the Transformer baseline computes O(N²) full attention per forward but has no autoregressive incremental KV cache. Don't extrapolate to full multi-token generation throughput.

## Interpretation and next research milestones

1. Fix **content-addressable retrieval**; e.g. add a small cross-attention retrieval branch and run ablation against the purely spectral model.
2. Train on genuinely diverse real text and match parameter count, training token budget and (ideally) optimizer FLOPs.
3. Compare against a **causal autoregressive Transformer with FlashAttention/SDPA and KV caching**, not just parallel-block encoder/decoder.
4. Test real sequential generation throughput (tokens/s), prompt processing (tokens/s), peak VRAM, and 5 simultaneous sessions separately.
5. Only then implement spectral-state accumulation + differentiable learned firing decision + parallel block refinement. The current architecture has NOT implemented those features.
6. Use a true held-out benchmark with confidence intervals over multiple seeds.

Current finding: FFT mixing is computationally attractive for long contexts **but neither language quality nor spectral-spiking burst decoding superiority is established**.
