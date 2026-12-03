"""Conservative shared-memory multihead residual readout on synthetic Fourier HRR recall.

Only the *processing network* is split into multiple heads. One identical
512-real-coordinate HRR memory and the same nonlearned score are supplied
for both models. See README for limits.
"""
from __future__ import annotations
import argparse, json, math, statistics, time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F


def codebook(n, d, g):
    x=torch.randn(n,d,generator=g)
    z=torch.fft.rfft(x,dim=-1)
    return z/z.abs().clamp_min(1e-7)


class EpisodeSource:
    def __init__(self,seed=1,d=512,keys=768,values=64,train_keys=512):
        self.d,self.keys,self.values,self.train_keys=d,keys,values,train_keys
        gen=torch.Generator().manual_seed(seed)
        self.K=codebook(keys,d,gen)
        self.V=codebook(values,d,gen)
        w=torch.ones(d//2+1);w[1:-1]=2
        self.w=w
        self.rng=torch.Generator().manual_seed(seed+55555)

    @torch.no_grad()
    def batch(self,b,n,split='train'):
        # Split 'unseen': keys absent from training; value dictionary unchanged.
        if split=='unseen': lo,hi=self.train_keys,self.keys
        else: lo,hi=0,self.train_keys
        assert n <= hi-lo
        ks=torch.rand(b,hi-lo,generator=self.rng).topk(n,dim=-1).indices+lo
        vs=torch.randint(self.values,(b,n),generator=self.rng)
        index=torch.randint(n,(b,),generator=self.rng)
        query=ks.gather(1,index[:,None]).squeeze(1)
        labels=vs.gather(1,index[:,None]).squeeze(1)
        memory=(self.K[ks]*self.V[vs]).sum(1)
        recalled=memory*self.K[query].conj()/math.sqrt(n)
        feat=torch.cat([recalled.real,recalled.imag],-1).float()
        q=torch.cat([self.K[query].real,self.K[query].imag],-1).float()
        # shared memory, same raw HRR matched-filter score for every model
        raw=((recalled[:,None,:]*self.V.conj()[None,:,:]*self.w[None,None,:]).real.sum(-1)/self.w.sum()).float()
        return feat,q,raw,labels

class ResidualSingle(nn.Module):
    def __init__(self,features=514,classes=64,hidden=136):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(features,hidden),nn.GELU(),nn.Linear(hidden,classes))
        # A true identity-preserving zero residual at initialization
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
    def forward(self,x,q): return self.net(x)

class ResidualShared8(nn.Module):
    def __init__(self,features=514,classes=64,heads=8,hidden=16):
        super().__init__()
        self.heads,self.hidden,self.classes=heads,hidden,classes
        self.w1=nn.Parameter(torch.empty(heads,features,hidden))
        self.b1=nn.Parameter(torch.zeros(heads,hidden))
        self.w2=nn.Parameter(torch.zeros(heads,hidden,classes))
        self.b2=nn.Parameter(torch.zeros(heads,classes))
        nn.init.xavier_uniform_(self.w1)
        self.gate=nn.Linear(features,heads)
    def forward(self,x,q):
        h=F.gelu(torch.einsum('bf,hfp->bhp',x,self.w1)+self.b1)
        a=torch.einsum('bhp,hpc->bhc',h,self.w2)+self.b2
        w=F.softmax(self.gate(q),dim=-1)
        return (a*w[:,:,None]).sum(1)


def nparams(m): return sum(p.numel() for p in m.parameters())

@torch.no_grad()
def build_set(src,n,batches=16,batch=64,split='eval'):
    xs,qs,rs,ys=[],[],[],[]
    for _ in range(batches):
        x,q,r,y=src.batch(batch,n,split)
        xs.append(x);qs.append(q);rs.append(r);ys.append(y)
    return torch.cat(xs),torch.cat(qs),torch.cat(rs),torch.cat(ys)

@torch.no_grad()
def metrics(raw, labels, delta=None, alpha=0., temperature=20.):
    logit=temperature*raw if delta is None else temperature*raw+alpha*delta
    return {'accuracy':float((logit.argmax(-1)==labels).float().mean()),
            'nll':float(F.cross_entropy(logit,labels)),
            'changed_predictions':int((logit.argmax(-1)!=raw.argmax(-1)).sum())}

@torch.no_grad()
def calibrate(base,delta,y,alphas=(0.,0.05,0.1,0.2,0.4,0.6,0.8,1.0),temperature=20.):
    # Gate selection is done on a validation split, not on final test samples.
    # Select by NLL, with tolerance on accuracy; default to the zero correction.
    original=metrics(base,y,temperature=temperature)
    options=[]
    for a in alphas:
        m=metrics(base,y,delta,a,temperature)
        if m['accuracy'] >= original['accuracy']-0.001:
            options.append((m['nll'],a))
    if not options: return 0.
    best=min(options)
    # A tiny NLL-only gain on validation is not enough justification to enable
    # a correction that might harm held-out test accuracy.
    if best[0] >= original['nll'] - 0.0005: return 0.
    return float(best[1])

@torch.no_grad()
def model_latency(model,x,q,repeat=80):
    model.eval()
    for _ in range(10): model(x,q)
    t=[]
    for _ in range(repeat):
        a=time.perf_counter();model(x,q);t.append((time.perf_counter()-a)*1000)
    return round(statistics.median(t),4)

def run(seed=71,steps=350,batch=32,eval_samples=768,threads=4,lr=0.0015):
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    src=EpisodeSource(seed)
    models={'single':ResidualSingle(), 'shared8':ResidualShared8()}
    ps={k:nparams(m) for k,m in models.items()}
    opts={k:torch.optim.AdamW(m.parameters(),lr=lr,weight_decay=0.002) for k,m in models.items()}
    assert ps['shared8']-ps['single']<1000,ps
    # Strict mathematical guarantee of identical raw baseline at initialization.
    x,q,r,y=src.batch(8,128)
    for m in models.values():
        assert torch.count_nonzero(m(x,q))==0, 'not zero at init'
    t0=time.perf_counter()
    for step in range(steps):
        n=(64,128,256)[step%3]
        x,q,r,y=src.batch(batch,n)
        for name,m in models.items():
            m.train(); opts[name].zero_grad(set_to_none=True)
            delta=m(x,q)
            # regularization discourages destructive logit corrections
            loss=F.cross_entropy(20*r+delta,y)+0.005*delta.square().mean()
            loss.backward();opts[name].step()
        if (step+1)%max(1,steps//5)==0:
            print(f'seed={seed} step={step+1}/{steps} train_pairs={n}',flush=True)
    train_time=time.perf_counter()-t0
    # Evaluation episodes are disjoint across calibration and test.
    cal=EpisodeSource(seed);cal.rng=torch.Generator().manual_seed(seed+888100)
    test=EpisodeSource(seed);test.rng=torch.Generator().manual_seed(seed+999200)
    records={}
    batches=max(1,math.ceil(eval_samples/64))
    for split in ('eval','unseen'):
      for n in (64,128,256):
        if split=='unseen' and n>256: continue
        x_v,q_v,r_v,y_v=build_set(cal,n,batches=batches,split=split)
        x_t,q_t,r_t,y_t=build_set(test,n,batches=batches,split=split)
        raw=metrics(r_t,y_t)
        rec={'raw':raw,'calibrated_alpha':{},'test':{},'forced_alpha_1':{}}
        for name,m in models.items():
            m.eval()
            with torch.no_grad():
                d_v=m(x_v,q_v);d_t=m(x_t,q_t)
            alpha=calibrate(r_v,d_v,y_v)
            rec['calibrated_alpha'][name]=alpha
            rec['test'][name]=metrics(r_t,y_t,d_t,alpha)
            rec['forced_alpha_1'][name]=metrics(r_t,y_t,d_t,1.0)
        records[f'{split}_{n}']=rec
    benchx,benchq,_,_=test.batch(32,128)
    latencies={k:model_latency(m,benchx,benchq) for k,m in models.items()}
    # Dynamic memory is identical for both models: 257 complex64 coefficients.
    return {'seed':seed,'steps':steps,'batch':batch,'params':ps,
            'dynamic_memory_bytes':257*8,'train_sec':round(train_time,2),
            'inference_ms_b32':latencies,'records':records}

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--seeds',nargs='+',type=int,default=[71,72,73])
    p.add_argument('--steps',type=int,default=350)
    p.add_argument('--batch',type=int,default=32)
    p.add_argument('--eval',type=int,default=768)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--output',default='results.json')
    a=p.parse_args()
    experiments=[]
    for seed in a.seeds:
        exp=run(seed,a.steps,a.batch,a.eval,a.threads)
        experiments.append(exp)
        for tag in ('eval_64','eval_128','eval_256','unseen_128'):
            r=exp['records'][tag]
            print(f"{seed} {tag}: raw={r['raw']['accuracy']:.3f} 1head={r['test']['single']['accuracy']:.3f} 8head={r['test']['shared8']['accuracy']:.3f} alpha={r['calibrated_alpha']}",flush=True)
    out={'definition':{'synthetic_kv':True,'no_language_model':True,'no_gpu_test':not torch.cuda.is_available(),'same_dynamic_memory':True,'training_memory_and_codebooks_excluded_from_dynamic_bytes':True,'tuning_split_independent_of_test':True},
         'config':vars(a),'experiments':experiments}
    Path(a.output).write_text(json.dumps(out,ensure_ascii=False,indent=2))
    print('wrote',a.output,flush=True)

if __name__=='__main__':main()
