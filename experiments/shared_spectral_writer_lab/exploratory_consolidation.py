import torch,math
from experiment import Episodes,read_logits
from torch.nn import functional as F
torch.set_num_threads(4)
s=Episodes(17)
for n in (64,128,256):
    ids,vals,q,y=s.sample(128,n)
    k=s.K[ids];v=s.V[vals]
    base=(k*v).sum(1)
    wv=(s.V.conj()*s.w[None,:]).T
    print('n',n,flush=True)
    for beta in (0.1,0.3,0.7,1.0):
        mem=base.clone()
        outs=[]
        for t in range(5):
            score,_=read_logits(mem,s.K,s.V,s.w,q,n)
            outs.append((score.argmax(-1)==y).float().mean().item())
            allr=(mem[:,None,:]*k.conj())/math.sqrt(n)
            score_all=(allr@wv).real/s.w.sum()
            probs=F.softmax(60*score_all,dim=-1)
            pred=probs.to(torch.complex64)@s.V
            # Correct codes in normalized unbinding space
            err=(v-pred)
            delta=(k*err).sum(1)
            mem=mem+beta*delta
        print(beta,[round(x,3) for x in outs],flush=True)
