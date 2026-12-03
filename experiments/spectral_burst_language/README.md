# Spectral Burst Language Model v0.1

**A real, trainable character-level conditional language-model prototype** based on FFT token mixing and parallel block prediction, written in PyTorch. It is **not** a pretrained, general-purpose LLM.

## Architecture

`observed prefix (C chars) -> Embedding -> FFT-based context spectral mixer x depth -> context summary -> B parallel output positions -> recurrent FFT-based spectral refinement x rounds -> B vocabulary logits -> burst B characters together`

* Prefix-only conditioning: the ground-truth future block is **never** provided as input. This avoids future-token leakage in the predictor.
* SpectralFilter: trainable frequency response `rfft(x) * (real + j*imag)`, `irfft`, gated nonlinear mixing via GELU + residual path.
* Burst: predicts all B positions **simultaneously**, not autoregressively within the block. Repeated internal refinement is allowed. The confidence threshold is a heuristic, not a correctness guarantee.
* After each burst, the newly generated block is appended to context for the next burst. It is therefore **block-autoregressive**, not fully parallel over an unlimited response.
* A block contains character tokens; UTF-8 / Unicode characters are the training units, not BPE tokens.
* The model processes a fixed-length context; model weights are tiny, and it cannot reliably solve long-term memory, general language understanding, or out-of-distribution prompts.
* Frequency domain processing occurs inside FFT filtering layers. **This implementation does not keep all activations permanently in the frequency domain.** That would require a separate model architecture and training investigation.

## Install

```bash
pip install torch
python test_model.py
```

## Included demo checkpoint

`demo_checkpoint.pt` was trained on `sample_corpus.txt`, a **364-character**, repetitive, tiny Korean example text. It is intentionally an overfitting demonstration: training-sample next-block token accuracy 100%, **not** held-out generalization. It reproduces portions of its training text but often fails on novel/short prompts.

Exact training-context test:

```bash
python generate.py --checkpoint demo_checkpoint.pt --prompt "인공지능은 데이터를 분석하고 새로운 문장을 생성한다." --blocks 2
```

Short prompts are left-padded and often produce poor outputs. For a faithful reproduction test, supply at least 32 context characters occurring contiguously in the training text.

## Train on your own text

Create a UTF-8 plain text file (ideally millions of characters or more, from data you have rights to use). The sample is only for sanity testing.

```bash
python train.py --text my_corpus.txt --out my_model.pt --steps 10000 --context 128 --block 16 --dim 256 --depth 4 --refine 4 --batch 32
python generate.py --checkpoint my_model.pt --prompt "Your prompt with only characters occurring in the training corpus" --blocks 5
```

CUDA is used automatically if available. For Windows: `py -m pip install torch` (use official PyTorch CUDA instructions for GPU), then `py train.py ...`.

For larger runs, you will need a bigger and diverse corpus, proper training/evaluation separation, improved tokenizer, a more expressive conditioning network, and performance profiling. 32GB RTX 5090 should fit substantially larger runs than the toy checkpoint, but there is **no measured TPS or quality claim** for that GPU.

## What is / isn't proven

**Verified in this session:**
- Forward and backward pass, trainable FFT parameters, B simultaneous output positions, repeatable checkpoint load.
- 2500 optimizer steps on CPU with 73,748 parameters and 100% accuracy on sampled windows from the same tiny repetitive training corpus.
- Exact continuation on multiple observed prefixes from the training data; poor novel/short prompt continuation also observed.

**Not proven:** competitive language modeling, real generalization, useful Korean prose, speedups over a Transformer, memory savings, a biologically plausible spiking mechanism, or quality-preserving early fire. Current "spike/burst" is a confidence-based stop rule applied to parallel block estimates.

## Included files

- `model.py`: spectral block-prediction neural network
- `data.py`: character-level tokenizer and random prefix/next-block sampler
- `train.py`: next-block training script
- `generate.py`: parallel burst text generation
- `test_model.py`: unit/smoke tests
- `sample_corpus.txt`: tiny repetitive Korean training text
- `demo_checkpoint.pt`: CPU-trained demonstration weights

License: experiment/example code, provided as-is. Evaluate licensing of your own text data independently.
