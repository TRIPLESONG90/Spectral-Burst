import torch,math,time
T=time.perf_counter();torch.set_num_threads(4)
dev='cpu'; d=256; keyN=512; valN=64; rng=torch.Generator().manual_seed(234)
K=torch.polar(torch.ones(keyN,d),torch.rand(keyN,d,generator=rng)*2*math.pi).to(torch.complex64)
V=torch.polar(torch.ones(valN,d),torch.rand(valN,d,generator=rng)*2*math.pi).to(torch.complex64)
def batch(b,n,noise=0):
  ks=torch.rand(b,keyN,generator=rng).argsort(-1)[:,:n]
  vs=torch.randint(valN,(b,n),generator=rng)
  qi=torch.randint(n,(b,),generator=rng); inds=torch.arange(b)
  m=(K[ks]*V[vs]).sum(1)
  if noise:
    # random noise with strong freq in first quarter
    nois=(torch.randn(b,d,generator=rng)+1j*torch.randn(b,d,generator=rng)) / 2**.5
    sigma=torch.ones(d);sigma[:d//4]=noise
    m=m+nois*sigma
  q=K[ks[inds,qi]]; v=vs[inds,qi]
  return m*q.conj(),v
for n in [64,128,256]:
 for noise in [0,24]:
  cor=total=0; corf=0
  for _ in range(10):
   r,y=batch(128,n,noise)
   logits=(r[:,None,:]*V.conj()[None,:,:]).real.mean(-1)
   filt=torch.ones(d);filt[:d//4]=0.0
   logitsf=((r*filt)[...,None,:]*V.conj()[None,:,:]).real.sum(-1)/filt.sum()
   cor+=(logits.argmax(1)==y).sum().item();corf+=(logitsf.argmax(1)==y).sum().item();total+=y.numel()
  print('n',n,'noise',noise,'raw',round(cor/total,3),'filtered',round(corf/total,3),flush=True)
print('elapsed',time.perf_counter()-T)
