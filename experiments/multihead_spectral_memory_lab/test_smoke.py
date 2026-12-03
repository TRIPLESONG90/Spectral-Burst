from pathlib import Path
import torch
from spectral_refiner import MultiHeadSpectralRefiner
from multihead_experiment import MultiHeadHRR,build_episode
import numpy as np

def test_refiner():
    model=MultiHeadSpectralRefiner(heads=4,head_freq=65)
    batch=3
    state=torch.randn(batch,model.global_freq,dtype=torch.cfloat)
    query=torch.randn(batch,4,65,dtype=torch.cfloat)
    memory=torch.randn(batch,4,65,dtype=torch.cfloat)
    out,fire,gate=model(state,query,memory)
    assert out.shape==state.shape and fire.shape==(batch,) and gate.shape==(batch,4)
    assert torch.allclose(gate.sum(-1),torch.ones(batch))
    assert out[:,0].imag.abs().max().item()==0
    assert out[:,-1].imag.abs().max().item()==0
    loss=out.abs().mean()+fire.mean()
    loss.backward()
    assert model.freq_gain_real.grad is not None
    assert model.router.weight.grad is not None
    print('Refiner: forward/backward/shape passed')

def test_memory():
    rng=np.random.default_rng(123)
    k,v,q,y=build_episode(rng,16,64)
    for heads,width in ((1,'fixed'),(4,'fixed'),(4,'wide')):
        model=MultiHeadHRR(512,heads,'shard',width,seed=99)
        predictions=model.predict_three(k,v,q)
        assert all(p.shape==(16,) for p in predictions)
        print(f'HRR: H={heads} width={width} statebytes={model.bytes_per_state}, passed')

if __name__=='__main__':
    torch.set_num_threads(2)
    test_refiner();test_memory()
