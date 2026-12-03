import torch
from experiment import Episodes,read_logits,FREQ
from iterative_writer import SpectralFeedbackWriter

torch.set_num_threads(2)
source=Episodes(61)
module=SpectralFeedbackWriter(passes=4)
for n in (64,128,256):
    ids,vals,q,y=source.sample(3,n)
    mem,rates=module(source,ids,vals)
    logits,_=read_logits(mem,source.K,source.V,source.w,q,n)
    assert mem.shape==(3,FREQ) and mem.dtype==torch.complex64
    assert logits.shape==(3,64)
    assert torch.isfinite(logits).all()
    assert (rates>0).all() and (rates<1).all()
    loss=torch.nn.functional.cross_entropy(20*logits,y)
    loss.backward()
    assert module.bias.grad is not None and module.slope.grad is not None
    assert torch.isfinite(module.bias.grad).all()
    module.zero_grad(set_to_none=True)
print('PASS: feedback memory output shape, finite gradients, rate bounds')
