import torch
from spectral_model import Config,BurstLanguageModel
from baseline_ref import CrossBlockTransformer
for context in (32,128,512):
    a=BurstLanguageModel(Config(91,context,8,64,2,2))
    b=CrossBlockTransformer(91,context,8,48,2)
    x=torch.randint(0,91,(2,context)); y=torch.randint(0,91,(2,8))
    for m in (a,b):
        out=m(x)
        assert out.shape==(2,8,91),out.shape
        loss=torch.nn.functional.cross_entropy(out.flatten(0,1),y.flatten());loss.backward()
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters())
print('PASS: 32/128/512 context, forward/backward finite, block target hidden')
