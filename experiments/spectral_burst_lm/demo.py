"""Run one-shot, whole-block decoding on a trained checkpoint."""
import argparse
import torch
from model import BurstConfig,SpectralBurstLM
p=argparse.ArgumentParser()
p.add_argument('--checkpoint',default='spectral_burst.pt')
p.add_argument('--digits',default='12345678')
p.add_argument('--threshold',type=float,default=0.90)
a=p.parse_args()
try:
    checkpoint=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
except FileNotFoundError:
    raise SystemExit('Checkpoint missing. Run train.py first.')
cfg=BurstConfig(**checkpoint['config'])
if len(a.digits)!=cfg.seq_len or any(ch not in '123456789' for ch in a.digits):
    raise SystemExit(f'Provide exactly {cfg.seq_len} digits, each between 1 and 9.')
model=SpectralBurstLM(cfg);model.load_state_dict(checkpoint['model']);model.eval()
x=torch.tensor([[int(ch) for ch in a.digits]])
pred,steps,history=model.burst(x,threshold=a.threshold)
print('input:   ',a.digits)
print('expected:',a.digits[::-1])
print('burst:   ',''.join(str(v) for v in pred[0].tolist()))
print('internal spectral update steps:',steps)
print('minimum output confidence by step:',[round(v['minimum_confidence'][0].item(),3) for v in history])
