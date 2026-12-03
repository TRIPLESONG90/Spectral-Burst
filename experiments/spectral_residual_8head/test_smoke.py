import torch
from experiment import EpisodeSource,ResidualSingle,ResidualShared8,metrics,calibrate

def main():
    src=EpisodeSource(seed=0)
    a,q,r,y=src.batch(8,128)
    assert a.shape==(8,514) and q.shape==(8,514) and r.shape==(8,64)
    assert y.shape==(8,)
    for cls in (ResidualSingle,ResidualShared8):
        m=cls();delta=m(a,q)
        assert delta.shape==(8,64)
        assert torch.count_nonzero(delta)==0
        assert metrics(r,y,delta,0)==metrics(r,y)
        loss=torch.nn.functional.cross_entropy(20*r+delta,y)
        loss.backward()
        assert sum(p.grad is not None for p in m.parameters())>=2
    alpha=calibrate(r,torch.zeros_like(r),y)
    assert alpha==0
    print('PASS: both residual modules preserve the exact baseline before training; shapes and gradients OK')
if __name__=='__main__':main()
