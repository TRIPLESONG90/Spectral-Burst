import torch
from model import BurstConfig,SpectralBurstLM

def test_forward():
    cfg=BurstConfig(seq_len=8,dim=16,steps=3)
    m=SpectralBurstLM(cfg)
    x=torch.randint(1,10,(2,8))
    spectral=m.encode(x)
    assert spectral.is_complex()
    assert spectral.shape==(2,5,16)
    y=m(x,return_all=True)
    assert len(y)==3 and y[-1].shape==(2,8,12)
    pred,steps,history=m.burst(x,threshold=1.0)
    assert pred.shape==(2,8) and steps==3 and len(history)==3

def test_checkpoint():
    d=torch.load('spectral_burst.pt',map_location='cpu',weights_only=True)
    m=SpectralBurstLM(BurstConfig(**d['config']))
    m.load_state_dict(d['model']);m.eval()
    x=torch.tensor([[1,2,3,4,5,6,7,8]])
    pred,step,history=m.burst(x,threshold=0.9)
    assert pred.tolist()==[[8,7,6,5,4,3,2,1]],(pred,step)

if __name__=='__main__':
    test_forward();test_checkpoint();print('OK: forward/FFT/spectral state/burst/checkpoint')
