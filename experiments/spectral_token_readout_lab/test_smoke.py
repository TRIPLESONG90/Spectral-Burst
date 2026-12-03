import torch
from models import make_models
for ctx in (32,128):
    for name,model in make_models(32,ctx,8,32,2).items():
        x=torch.randint(2,32,(3,ctx))
        y=model(x)
        assert y.shape==(3,8,32),(name,y.shape)
        y.square().mean().backward()
        assert all(p.grad is not None for p in model.parameters()),name
        print('PASS',name,ctx,sum(p.numel() for p in model.parameters()))
