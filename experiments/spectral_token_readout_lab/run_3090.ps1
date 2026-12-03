$ErrorActionPreference = 'Stop'
python -c "import torch; print('CUDA',torch.cuda.is_available(),torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
python test_smoke.py
python run_experiment.py --device cuda --task repeat --contexts 128 512 1024 --seeds 42 43 44 --steps 2000 --dim 128 --depth 3 --train 16000 --val 1024 --batch 32 --out runs_3090_repeat --save
python run_experiment.py --device cuda --task retrieve --contexts 128 512 --seeds 42 43 44 --steps 2000 --dim 128 --depth 3 --train 16000 --val 1024 --batch 32 --out runs_3090_retrieve --save
python run_experiment.py --device cuda --task text --contexts 128 512 1024 --seeds 42 43 44 --steps 2000 --dim 128 --depth 3 --train 16000 --val 1024 --batch 32 --out runs_3090_text --save
python speed_sweep.py --device cuda --contexts 128 512 1024 2048 4096 8192 --dim 128 --depth 3 --reps 25 --output gpu_speed_sweep.json
