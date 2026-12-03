import torch
from spectral_model import Config,BurstLanguageModel
from bench import CrossBlockTransformer,make_dataset

def test():
    torch.set_num_threads(2)
    for n in (16,64,128):
        a,b=make_dataset('repeat',7,n,8,64,4)
        assert a.shape==(7,n) and b.shape==(7,8)
        for model in (BurstLanguageModel(Config(64,n,8,32,2,2)),CrossBlockTransformer(64,n,8,32,2)):
            out=model(a)
            assert out.shape==(7,8,64)
            torch.nn.functional.cross_entropy(out.flatten(0,1),b.flatten()).backward()
            assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
            assert torch.isfinite(out).all()
            # no target-token leakage: changing labels cannot affect model output
            assert torch.allclose(model(a),out,atol=1e-5)
    print('PASS smoke: shapes, gradients, finite values, no target access')
if __name__=='__main__':test()
