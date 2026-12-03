import torch
from experiment import EpisodeSource, metrics
from spectral_correction import spectral_projection, SpectralSingle,SpectralShared8,assert_identity

def main():
    src=EpisodeSource(25)
    P=spectral_projection(src)
    m={'single':SpectralSingle(),'shared8':SpectralShared8()}
    assert_identity(src,m,P)
    x,q,r,y=src.batch(8,64)
    for model in m.values():
        delta=model(x,q)
        assert delta.shape==(8,514)
        loss=torch.nn.functional.cross_entropy(20*(r+delta@P),y)
        loss.backward()
        assert sum(p.grad is not None for p in model.parameters())>0
    print('PASS: one shared complex-spectrum memory, direct spectral correction, exact baseline equivalence, gradients')
if __name__=='__main__':main()
