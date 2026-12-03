$ErrorActionPreference = 'Stop'
python -c "import torch; assert torch.cuda.is_available(), 'CUDA-enabled PyTorch is required'; print(torch.cuda.get_device_name(0))"
python test_smoke.py
python test_spectral.py
python gpu_benchmark.py --device cuda --output gpu_bench_3090.json
Write-Host 'For reproducible CPU training, run: python experiment.py --seeds 71 72 73 --steps 450 --output results.json'
Write-Host 'To rerun direct spectral correction, run: python spectral_correction.py --seeds 71 72 73 --steps 450 --output spectral_results.json'
