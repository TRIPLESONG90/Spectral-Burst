$ErrorActionPreference = 'Stop'
python -c "import torch; assert torch.cuda.is_available(), 'CUDA enabled PyTorch is required'; print('GPU:',torch.cuda.get_device_name())"
python test_smoke.py
python experiment.py --device cuda --seeds 61 62 63 --steps 250 --batch 12 --eval-samples 768 --save-models --out results_gpu.json
python iterative_writer.py --device cuda --seeds 61 62 63 --steps 180 --batch 12 --eval-samples 1024 --out feedback_results_gpu.json
python benchmark_full.py --device cuda --out latency_gpu.json
