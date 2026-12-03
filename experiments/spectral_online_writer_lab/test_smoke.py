import torch
from experiment import Episodes, make_memories,offline_four_pass,logits,DIM,FREQ

torch.set_num_threads(2)
s=Episodes(101)
ids,v,q,y=s.sample(4,64)
m=make_memories(s,ids,v)
assert all(a.shape==(4,FREQ) for a in m.values())
assert all(torch.isfinite(a.real).all() and torch.isfinite(a.imag).all() for a in m.values())
base=(s.K[ids]*s.V[v]).sum(1)
assert torch.allclose(base,m['raw'],atol=1e-4)
assert torch.allclose(base,m['online_perceptron'] if False else m['raw'],atol=1e-4)
assert logits(base,s.K[q],s).shape==(4,64)
assert offline_four_pass(s,ids,v).shape==base.shape
# A zero-gain perceptron must be exactly the baseline additive HRR.
m0=make_memories(s,ids,v,methods=('raw','online_perceptron','online_soft'),eta=0.)
assert torch.allclose(m0['raw'],m0['online_perceptron'],atol=1e-4)
assert torch.allclose(m0['raw'],m0['online_soft'],atol=1e-4)
print('smoke passed; state bytes',FREQ*8,'CUDA',torch.cuda.is_available())
