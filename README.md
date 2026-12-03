> **GitHub import status (2026-12-03):** All 204 source/document/log files and the original architecture diagram are uploaded, along with 55 model checkpoints and 11 experiment ZIP snapshots. Four large binary files remain to be transferred; see [upload status and recovery instructions](docs/UPLOAD_STATUS.md). This repository is **public**.

# Spectral Burst LM Research Archive

**Research snapshot · 2026-12-03 · experimental / not production-ready**

This repository-format archive collects the available code, model checkpoints, experiment logs, reproducibility notes, and the generated network architecture diagram from a sequence of Spectral Burst LM investigations. It is **not** a validated production LLM or an established improvement over Transformers.

![Spectral Burst architecture](assets/spectral_burst_token_readout_architecture.png)

## Repository map

- `experiments/` — **15 original experiment directories**, retaining source, README documents, available results, logs and checkpoints.
- `releases/` — **original ZIP snapshots** as produced during the research session (duplicated here for provenance).
- `docs/RESEARCH_HISTORY_KO.md` — chronological Korean research notes and observed results.
- `docs/ARCHITECTURE.md` — exact implementation boundaries and editable Mermaid graph.
- `docs/REPRODUCIBILITY.md` — methods, known biases, recommended next experiments.
- `docs/FILES_SHA256.json` — SHA-256 file inventory generated for integrity checks.
- `push_to_github.ps1` / `push_to_github.sh` — commands for pushing once a new private repository exists.

## Key takeaway

The experiments show that simple FFT-based spectral mixing can reduce CPU forward-pass cost for longer sequences compared with the tested full-attention baseline. However, the models still fail key–value lookup and arbitrary-location copying on several tests; the latest token-readout improves *last-position copy* by explicitly making relevant positions accessible, a benefit that also works for non-spectral baselines. At 2,048 input tokens, an untrained MLP baseline was **faster** than the spectral model in the documented speed sweep.

**Do not extrapolate reported millisecond CPU timings to GPU, autoregressive LLM decoding, a Transformer with KV cache, or equal-quality token generation.** The benchmarks are small synthetic tasks. See the original `README.md` and JSON metrics in each experiment.

## Latest runnable experiment

### Chat with a Causal Spectral checkpoint

From the repository root, with PyTorch and the local benchmark checkpoints available:

```bash
python3 -m pip install tokenizers==0.21.4
python3 spectral_chat.py
```

The chat opens the most recently saved Causal Spectral `*.best.pt` in `results/` with its sibling `settings.json` and `tokenizer.json`. It displays the selected checkpoint and training step at startup and uses CUDA when available. Try an English prompt. The WikiText-2 checkpoint generates text continuations and can produce off-topic replies.

Use `/reset` to clear the conversation and `/exit` to close it. Use `--prompt "What do you know about Mars?"` for a single reply or `--checkpoint PATH` to open a specific snapshot with its original settings and tokenizer.

### Token readout experiment

```bash
cd experiments/spectral_token_readout_lab
python -m pip install -r requirements.txt
python test_smoke.py
python run_experiment.py --help
```

For RTX 3090 Windows users, `experiments/spectral_token_readout_lab/run_3090_quick.ps1` is provided; CUDA results were **not** measured in the original CPU experiments.

## History and provenance

The research narrative is **a compiled summary of the conversation**, not a verbatim export of ChatGPT messages. No full raw chat transcript file was available to export. Per-experiment artifacts were copied from the conversation working directory as found; files that were not present are not fabricated. Prior experiments were recorded before this packaging and their original timestamped histories have not been backfilled as Git commits.

## Publishing

No license is asserted here because the owner has not chosen one. Please inspect original model/data licenses before distribution. Repository visibility should default to **private**, especially until experimental claims and licensing are reviewed.
