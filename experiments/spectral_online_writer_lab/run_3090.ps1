$ErrorActionPreference = 'Stop'
python -c "import torch; assert torch.cuda.is_available(), 'CUDA PyTorch not installed or GPU unavailable'; print(torch.cuda.get_device_name(0))"
if ($LASTEXITCODE -ne 0) { throw 'CUDA check failed' }
python test_smoke.py
if ($LASTEXITCODE -ne 0) { throw 'Smoke test failed' }
python experiment.py --device cuda --seeds 61 62 63 --lengths 64 128 256 --samples 512 --calib-samples 128 --bench-runs 30 --out results_3090.json
if ($LASTEXITCODE -ne 0) { throw 'Online experiment failed' }
python train_adaptive.py --device cuda --seeds 61 62 63 --steps 70 --batch 8 --eval-samples 384 --out learned_3090.json
if ($LASTEXITCODE -ne 0) { throw 'Learned experiment failed' }
Write-Host 'Finished: results_3090.json learned_3090.json'
