$ErrorActionPreference = 'Stop'
python -c "import torch; assert torch.cuda.is_available(), 'CUDA-enabled PyTorch is required'; print(torch.cuda.get_device_name(0))"
python test_smoke.py
python run_experiment.py --device cuda --task repeat --contexts 128 512 --seeds 42 --steps 400 --dim 64 --depth 2 --train 4096 --val 512 --batch 32 --out quick_repeat --match-params
python run_experiment.py --device cuda --task text --contexts 512 --seeds 42 --steps 400 --dim 64 --depth 2 --train 4096 --val 512 --batch 16 --out quick_text --match-params
python speed_sweep.py --device cuda --contexts 128 512 1024 2048 4096 8192 --dim 64 --depth 2 --reps 25 --output quick_gpu_sweep.json
