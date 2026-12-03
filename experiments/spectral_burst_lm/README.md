# Spectral Burst LM — minimal PyTorch research prototype

This is a **small, trainable proof of concept**, not a pretrained/chat-capable LLM. It treats embedded input tokens as a multichannel time signal, transforms them **once** via FFT, repeatedly updates a **complex spectral state** without intermediate FFT/IFFT, then uses an IFFT + token head to **predict an entire output block in parallel**. A minimum token-confidence threshold triggers an early *burst*, otherwise the model emits at the final step.

## Architecture

`token IDs → Embedding → FFT → [Complex spectral recurrent update] × depth → IFFT → Parallel token logits`.

- Frequency-domain operation uses complex gains, conjugate phase mixing, and magnitude-dependent nonlinear gating.
- Each step is decoded during training (deep supervision) so an early exit is possible.
- The toy supervised task is reversing 8 random digits `12345678 → 87654321`; all 8 output positions are predicted in **one parallel decoding pass**, not autoregressively.
- Note: the model does **not** automatically implement general language understanding. Fixed block lengths, positional embedding, small token vocab, and no semantic dataset are deliberate toy simplifications.

## Run

```bash
python -m pip install torch
cd spectral_burst_lm
python train.py --steps 300 --out spectral_burst.pt
python demo.py --checkpoint spectral_burst.pt --digits 12345678
```

CUDA is used automatically when available. For CPU smoke test: `python train.py --steps 50 --dim 24 --batch 32 --out test.pt`.

## Actual limitations

1. A trainable spectral model does not imply a fast model. FFT, complex arithmetic, and multiple internal updates may cost more than ordinary layers on a GPU.
2. This toy task is **sequence-to-sequence**, and does not demonstrate open-ended text generation or correct sentence-level generation.
3. Confidence is **not calibrated**: the threshold can cause early incorrect bursts.
4. The model uses an IFFT for each step's training loss and confidence evaluation. Unlike the inner recurrent spectral state, the output probes are not spectral-only. At inference, each tested step is decoded to check whether it should fire.
5. Frequency mixing is per FFT bin and channels: exact content-based retrieval needs additional mechanisms.
6. A true text generation system needs a tokenizer, large-scale training, variable length blocks, stopping and length prediction, semantic evaluation, block refinement, and a much stronger decoder.
7. This is not an exact FFT implementation of a spiking neural net; "spiking" is represented by a **confidence-gated burst event**, not neuron-level membrane physics.

## Next experiments

- Add one-pass `length` predictor with EOS, then train on variable-length text continuations.
- Compare against equal-sized causal Transformer, FFT+IFFT convolution and non-FFT MLP baselines.
- Measure token accuracy, full sequence exact match, time per output block, peak VRAM, and failure under distribution shift.
- Try iterative parallel refinement of emitted candidates, with learned readiness rather than simple confidence.
- Replace global FFT input processing with causal streaming state when transitioning from prompt-to-block to continuous online text.

## Verified smoke run (CPU, PyTorch 2.10)

Using `--steps 250 --batch 64 --dim 32 --depth 3`, training on random digit reversal reached 100% token and 100% full-sequence accuracy on the final 512 random held-out samples. This is a trivial toy task, not evidence of language-model capability. The bundled checkpoint uses these exact parameters.
