$ErrorActionPreference = "Stop"
python -m pip install -r requirements.txt
python test_smoke.py
# Real CUDA benchmark; no GPU on the authoring host, run this on your 3090 PC.
python bench.py --device cuda --task repeat --contexts 128 512 1024 --steps 1500 --batch 16 --dim 64 --depth 2 --seeds 42 43 44 --save-checkpoints --output runs/repeat_cuda
python bench.py --device cuda --task retrieve --contexts 128 512 --steps 2000 --batch 16 --dim 64 --depth 2 --seeds 42 43 44 --save-checkpoints --output runs/retrieve_cuda
python gpu_sweep.py --device cuda --contexts 128 512 1024 2048 4096 8192 --reps 50 --output runs/3090_sweep.json
# For real text, supply a LARGE locally saved UTF-8 file:
# python text_train.py --device cuda --text your_corpus.txt --context 512 --steps 5000 --output runs/text_cuda
