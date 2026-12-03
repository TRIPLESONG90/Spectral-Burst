# Run from the unzipped project directory after installing CUDA-enabled PyTorch.
# See https://pytorch.org/get-started/locally/ for installation suited to your CUDA driver.
$ErrorActionPreference = 'Stop'
python -c "import torch; assert torch.cuda.is_available(), 'Install CUDA-enabled PyTorch'; print(torch.cuda.get_device_name(0))"
python test_smoke.py
python scaleup.py --device cuda --threads 4 --contexts 128 512 1024 --width 256 --depth 4 --steps 750 --batch 8 --eval-iters 24 --eval-batch 16 --seeds 42 43 44 --sweep 128 512 1024 2048 4096 8192 --reps 30 --retrieval --retrieve-steps 500 --output runs_3090 --save
