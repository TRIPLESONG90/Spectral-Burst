import torch
from experiment import Episodes,AssociativeModel,identity_test

torch.set_num_threads(2)
s=Episodes(61)
models={'writer':AssociativeModel(False),'writer_reader8':AssociativeModel(True)}
identity_test(s,models)
for n in (64,128,256):
    ids,vs,q,y=s.sample(2,n)
    for name,m in models.items():
        out,mem=m(s,ids,vs,q)
        assert out.shape==(2,64)
        assert mem.shape==(2,257)
        loss=torch.nn.functional.cross_entropy(out,y)
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
        m.zero_grad(set_to_none=True)
print('PASS: init identity, shapes, finite gradients, memory 2056 bytes')
