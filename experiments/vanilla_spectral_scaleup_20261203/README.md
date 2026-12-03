# Vanilla Spectral Burst: Scale-up vs Transformer (2026-12-03)

## What was done

The user requested removal of HRR, spectral memory writer/read correction, and learned routing from the research prototype. This package scales the **original** FFT-based conditional block predictor. The model uses FFT-based `SpectralFilter` layers and a learned decoder for 8 simultaneous character positions. There is **no persistent spectral memory module, no correction writer and no memory-head routing**. A transient context summary (`last + mean`) remains part of the architecture to condition the decoder; this is not an external memory store.

The baseline is a Transformer encoder + cross-attention block decoder. Its input and target are the same. Model parameter counts were matched approximately by adjusting baseline width; the measured comparison uses PyTorch 2.10.0 CPU, 4 threads, no NVIDIA GPU.

**Critical limitation:** This is an 8-character conditional parallel block prediction experiment. It is NOT an autoregressive GPT-style language model, and speedups must not be generalized to real LLMs or streaming text generation.

## Measured trained-text comparison (Korean templated text, disjoint generators)

| Context | Model | Parameters | Steps/seeds | Validation PPL ↓ | Val char accuracy ↑ | Train seconds ↓ | Single-request CPU forward ms ↓ |
|---|---|---:|---|---:|---:|---:|---:|
| 128 | spectral | 261,594 | 250 / 2 | 36.13 | 22.88% | 2.88 | 0.958 |
| 128 | transformer | 266,410 | 250 / 2 | 43.74 | 19.54% | 4.94 | 1.333 |
| 512 | spectral | 458,202 | 250 / 2 | 35.99 | 22.49% | 10.82 | 1.425 |
| 512 | transformer | 478,594 | 250 / 2 | 43.77 | 19.76% | 37.58 | 5.290 |
| 512 | spectral (larger) | 1,441,882 | 200 / 1 | 40.74 | 19.09% | 18.60 | 3.306 |
| 512 | transformer (larger) | 1,398,522 | 200 / 1 | 45.54 | 19.58% | 51.51 | 9.912 |

All text runs achieved **0% exact 8-character-block validation accuracy**. The generated continuation tended to collapse into spaces after several blocks for both models. Consequently model quality is inadequate for usable text generation.

## Untrained forward-only speed scaling (do not treat as model-quality evidence)

| Context | Spectral medium ms | Transformer medium ms | Speed ratio (Transformer / Spectral) |
|---:|---:|---:|---:|
| 128 | 0.851 | 1.341 | 1.58× |
| 512 | 1.739 | 5.260 | 3.02× |
| 1,024 | 2.370 | 17.008 | 7.18× |
| 2,048 | 3.473 | 77.255 | 22.24× |

### Copy and associative retrieval stress tests

Both compare approximately matched parameter counts after separate training on disjoint random instances. These do not measure natural-language semantics.

| Task | Context | Spectral accuracy | Transformer accuracy | Chance rate |
|---|---:|---:|---:|---:|
| Copy last 8 random tokens (800 steps) | 128 | 14.05% | 15.11% | 1.61% |
| Retrieve value by key (300 steps) | 128 | 1.05% | 0.59% | 0.79% |
| Retrieve value by key (300 steps) | 512 | 1.56% | 0.59% | 0.79% |

The trained 128-token **copy** probe shows a stronger Transformer probability model (PPL ~12.4 vs ~37.9) despite similar low top-1 accuracy. Exact associative retrieval is close to chance for *both* models. Hence an attention-based retrieval module or architectural redesign may be necessary; we cannot conclude that Spectral is a better language model.

## Memory measurements

CUDA was not available; `peak_train_cuda_bytes` is null. Separate fresh-process tests of a **2048-context, approx. 1.2M parameter, batch=1 untrained forward** recorded peak resident process RSS of about **281.2 MiB for Spectral** and **280.4 MiB for Transformer**. These near-equal whole-process RSS values are dominated by the Python/PyTorch runtime and do **not** establish a model memory advantage.

Spectral weights grow with fixed context length because the original SpectralFilter learns a frequency response per `N/2+1` frequency bin per channel. This is an important scaling limitation despite the FFT's favorable compute complexity.

## Run on Windows RTX 3090 24GB

1. Install compatible NVIDIA driver and CUDA-enabled PyTorch using https://pytorch.org/get-started/locally/
2. Extract package to a folder and open PowerShell there.
3. Run `./run_3090.ps1` (or execute the command below directly if PowerShell restricts scripts).

```powershell
python scaleup.py --device cuda --threads 4 --contexts 128 512 1024 --width 256 --depth 4 --steps 750 --batch 8 --eval-iters 24 --eval-batch 16 --seeds 42 43 44 --sweep 128 512 1024 2048 4096 8192 --reps 30 --retrieval --retrieve-steps 500 --output runs_3090 --save
```

Outputs go to `runs_3090/results.json`. The code records GPU peak allocated memory for training and forward, CUDA-synchronized inference latency and training loss. Depending on VRAM fragmentation, 8192 Transformer inference may OOM; record failure rather than extrapolating. No 3090 GPU results were measured here.

Small CPU replay:

```bash
pip install -r requirements.txt
python test_smoke.py
python scaleup.py --device cpu --contexts 128 512 --width 128 --depth 3 --steps 250 --seeds 42 43 --batch 8 --output my_runs
```

## Research interpretation

- Spectral was 1.4–3.7× faster on short trained-text CPU experiments and 3.0× faster in a larger (~1.4M parameter) trial.
- Short-run synthetic text perplexity often favored Spectral, but exact block prediction failed for both and larger Spectral char accuracy was slightly lower than Transformer.
- At fixed width the FFT implementation accelerates full-context processing, but lacks a content-addressable memory and cannot be marketed as a general-purpose LLM.
- This is **not** evidence of a new state-of-the-art architecture or an actual RTX 3090 performance improvement.
