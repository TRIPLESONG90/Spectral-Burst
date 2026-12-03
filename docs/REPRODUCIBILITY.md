# Reproducibility & Known Limitations

1. Use Python 3.10+ and the individual requirements listed under each experiment.
2. Run each experiment's `test_smoke.py` or `test_model.py` where provided. Do not run every experiment in one GPU environment before testing package versions.
3. CPU timing results were collected on the original execution environment; differences are expected from PyTorch, BLAS, thread count and machine setup.
4. The speed sweep includes **untrained forward passes**, not a completed model's end-to-end streaming tokens/sec.
5. Compare equal **quality**, effective batch, tokens trained, parameter budget, and wall time. Transformers need appropriate causal SDPA/FlashAttention and KV cache for incremental decode.
6. Retrieval results and random copy accuracy often remain near chance. Last-token copy benefits from direct-readout access; an MLP control can be faster than FFT.
7. RTX 3090 PowerShell scripts exist but the GPU trials were not run in the original reports.
8. The experiment data are synthetic/templated; no meaningful general-domain perplexity or downstream task benchmark has been established.
9. Code is research-grade, and some experiments intentionally employ different objectives. Do not aggregate measurements across incompatible tasks.
10. Binary checkpoints preserve weights that were available; no attempt was made to rerun all training during archive packaging.

## Recommended next controls

- Dataset: real natural text with disjoint train/validation corpora, several random seeds.
- Model: causal next-token objective and true block generation with measured quality.
- Baselines: causal Transformer with FlashAttention+KV cache, linear SSM/Hyena, token MLP, matched sizes.
- Hardware: RTX 3090 24GB, CUDA-synchronized latency, peak allocated/reserved VRAM, tokens/s per active request.
- Tasks: associative lookup, random access, long-context perplexity, copy and induction, evidence of faithful retrieval.
- Ablation: spectral filter vs identity; readout on/off; fixed vs learned filters; number of burst refinement steps.
