import json,statistics,platform,torch,sys
from pathlib import Path
p=Path(__file__).parent
mid=json.loads((p/'runs_mid/results.json').read_text())
large=json.loads((p/'runs_large/results.json').read_text())
retr=json.loads((p/'runs_retrieval/results.json').read_text())
copy=json.loads((p/'runs_copy/results.json').read_text())

def av(c,model,field):
 a=[x[field] for x in mid['text'] if x['context']==c and x['model']==model]
 return statistics.mean(a)

summary={
 'method':'Conditional 8-character-block prediction on procedurally-generated Korean text; independent train/validation generators. Not an autoregressive language model.',
 'cpu_environment':{'torch':torch.__version__,'cpu_visible':5,'cuda_available':torch.cuda.is_available()},
 'medium_2_seeds':{str(c):{name:{k:round(av(c,name,k),4) for k in ('params','val_ppl','val_char_accuracy','training_sec','median_ms','val_block_exact')} for name in ('spectral','transformer')} for c in (128,512)},
 'large_1_seed':large['text'],
 'untrained_forward_sweep_medium':mid['sweep'],
 'untrained_forward_sweep_large':large['sweep'],
 'retrieval_probe':retr['retrieval'],
 'copy_probe':copy['retrieval'],
 'limitations':['No GPU in this session; GPU throughput and peak VRAM are not measured.', 'Training data is templated and synthetic, not real-world held-out text; text training runs are short.', 'Comparisons match parameter count within about 5%, not training FLOPs.','Both models generate 8 character positions concurrently conditioned on a fixed known prefix. It is not standard autoregressive LLM pretraining.', 'Transformer benchmark does not use KV-cache incremental decoding.', 'Untrained forward sweeps reflect computational cost only and MUST NOT be interpreted as trained language generation speed.', 'Spectral layers in this original model perform FFT and IFFT each time, not persistent in-frequency state.', 'For these probes key/value precise retrieval remains near chance for both, copy benchmark Transformer has lower PPL.']}
(p/'results_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')

s=f'''# Vanilla Spectral Burst: Scale-up vs Transformer (2026-12-03)

## What was done

The user requested removal of HRR, spectral memory writer/read correction, and learned routing from the research prototype. This package scales the **original** FFT-based conditional block predictor. The model uses FFT-based `SpectralFilter` layers and a learned decoder for 8 simultaneous character positions. There is **no persistent spectral memory module, no correction writer and no memory-head routing**. A transient context summary (`last + mean`) remains part of the architecture to condition the decoder; this is not an external memory store.

The baseline is a Transformer encoder + cross-attention block decoder. Its input and target are the same. Model parameter counts were matched approximately by adjusting baseline width; the measured comparison uses PyTorch 2.10.0 CPU, 4 threads, no NVIDIA GPU.

**Critical limitation:** This is an 8-character conditional parallel block prediction experiment. It is NOT an autoregressive GPT-style language model, and speedups must not be generalized to real LLMs or streaming text generation.

## Measured trained-text comparison (Korean templated text, disjoint generators)

| Context | Model | Parameters | Steps/seeds | Validation PPL ↓ | Val char accuracy ↑ | Train seconds ↓ | Single-request CPU forward ms ↓ |
|---|---|---:|---|---:|---:|---:|---:|
'''
for c in (128,512):
 for m in ('spectral','transformer'):
  s+=f'| {c} | {m} | {int(av(c,m,"params")):,} | 250 / 2 | {av(c,m,"val_ppl"):.2f} | {av(c,m,"val_char_accuracy")*100:.2f}% | {av(c,m,"training_sec"):.2f} | {av(c,m,"median_ms"):.3f} |\n'
for m in ('spectral','transformer'):
 row=[r for r in large['text'] if r['model']==m][0]
 s+=f'| 512 | {m} (larger) | {row["params"]:,} | 200 / 1 | {row["val_ppl"]:.2f} | {row["val_char_accuracy"]*100:.2f}% | {row["training_sec"]:.2f} | {row["median_ms"]:.3f} |\n'
s+='''
All text runs achieved **0% exact 8-character-block validation accuracy**. The generated continuation tended to collapse into spaces after several blocks for both models. Consequently model quality is inadequate for usable text generation.

## Untrained forward-only speed scaling (do not treat as model-quality evidence)

| Context | Spectral medium ms | Transformer medium ms | Speed ratio (Transformer / Spectral) |
|---:|---:|---:|---:|
'''
for c in (128,512,1024,2048):
 rows={r['model']:r for r in mid['sweep'] if r['context']==c}
 a=rows['spectral']['median_ms'];b=rows['transformer']['median_ms'];s+=f'| {c:,} | {a:.3f} | {b:.3f} | {b/a:.2f}× |\n'
s+='''
### Copy and associative retrieval stress tests

Both compare approximately matched parameter counts after separate training on disjoint random instances. These do not measure natural-language semantics.

| Task | Context | Spectral accuracy | Transformer accuracy | Chance rate |
|---|---:|---:|---:|---:|
'''
for rows in (copy['retrieval'],retr['retrieval']):
 for c in sorted({r['context'] for r in rows}):
  rs={r['model']:r for r in rows if r['context']==c}
  label='Copy last 8 random tokens (800 steps)' if rows is copy['retrieval'] else 'Retrieve value by key (300 steps)'
  s+=f'| {label} | {c} | {rs["spectral"]["val_token_accuracy"]*100:.2f}% | {rs["transformer"]["val_token_accuracy"]*100:.2f}% | {rs["spectral"]["chance_accuracy"]*100:.2f}% |\n'
s+='''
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
'''
(p/'README.md').write_text(s,encoding='utf-8')
print('wrote report',p/'README.md')
