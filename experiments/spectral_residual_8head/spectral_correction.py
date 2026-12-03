"""True frequency-state residual correction, preserving the one shared HRR memory.

No memory sharding: each head processes the full retrieved complex vector and
produces a disjoint part of one corrected frequency vector. An independent
validation set selects correction strength, including no correction at all.
"""
import argparse, json, math, statistics, time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from experiment import EpisodeSource, build_set, metrics, calibrate, model_latency, nparams

FREQ_FEATURES = 514

class SpectralSingle(nn.Module):
    def __init__(self,features=FREQ_FEATURES,hidden=76):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(features,hidden),nn.GELU(),nn.Linear(hidden,features))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
    def forward(self,x,q):return self.net(x)

class SpectralShared8(nn.Module):
    def __init__(self,features=FREQ_FEATURES,heads=8,hidden=16):
        super().__init__()
        self.features,self.heads=features,heads
        self.out_per_head=math.ceil(features/heads)
        self.w1=nn.Parameter(torch.empty(heads,features,hidden))
        self.b1=nn.Parameter(torch.zeros(heads,hidden))
        self.w2=nn.Parameter(torch.zeros(heads,hidden,self.out_per_head))
        self.b2=nn.Parameter(torch.zeros(heads,self.out_per_head))
        nn.init.xavier_uniform_(self.w1)
        self.gate=nn.Linear(features,heads)
    def forward(self,x,q):
        # All heads can read the *same full spectral state*; different heads
        # predict disjoint frequency-state correction coordinates.
        h=F.gelu(torch.einsum('bf,hfp->bhp',x,self.w1)+self.b1)
        corrections=torch.einsum('bhp,hpc->bhc',h,self.w2)+self.b2
        gate=F.softmax(self.gate(q),dim=-1)*self.heads
        return (corrections*gate[:,:,None]).flatten(1)[:,:self.features]


def spectral_projection(source):
    # A linear matched filter in rFFT space, with real-signal conjugate weights.
    weighted=source.V*source.w[None,:]
    proj=torch.cat([weighted.real,weighted.imag],dim=-1).T/source.w.sum()
    return proj.float().contiguous()

@torch.no_grad()
def assert_identity(src, models, proj):
    x,q,raw,y=src.batch(12,128)
    assert (x@proj-raw).abs().max().item()<1e-6, 'Projection must match raw Fourier HRR'
    for m in models.values():
        delta=m(x,q)
        assert delta.shape==x.shape
        assert torch.count_nonzero(delta)==0
        assert metrics(raw,y,delta@proj,0)==metrics(raw,y)

def run(seed=71, steps=450, batch=32, samples=1024, threads=4):
    torch.set_num_threads(threads)
    torch.manual_seed(seed+350000)
    src=EpisodeSource(seed)
    P=spectral_projection(src)
    models={'spectral_single':SpectralSingle(),'spectral_shared8':SpectralShared8()}
    assert_identity(src,models,P)
    optim={name:torch.optim.AdamW(m.parameters(),lr=0.0015,weight_decay=0.002) for name,m in models.items()}
    start=time.perf_counter()
    for i in range(steps):
        n=(64,128,256)[i%3]
        x,q,raw,y=src.batch(batch,n)
        for name,m in models.items():
            m.train();optim[name].zero_grad(set_to_none=True)
            delta=m(x,q)
            # True complex frequency correction, evaluated via fixed Fourier projection.
            logits=20*(raw+delta@P)
            loss=F.cross_entropy(logits,y)+0.01*delta.square().mean()
            loss.backward();optim[name].step()
        if (i+1)%max(1,steps//5)==0:print(f'spectral seed={seed}: {i+1}/{steps}',flush=True)
    train_seconds=round(time.perf_counter()-start,2)
    val=EpisodeSource(seed);val.rng=torch.Generator().manual_seed(seed+777731)
    test=EpisodeSource(seed);test.rng=torch.Generator().manual_seed(seed+777733)
    results={}
    bcount=math.ceil(samples/64)
    for split in ('eval','unseen'):
      for n in (64,128,256):
        x,q,base,y=build_set(val,n,batches=bcount,split=split)
        xt,qt,baset,yt=build_set(test,n,batches=bcount,split=split)
        raw=metrics(baset,yt)
        outcome={'raw':raw,'alpha':{},'test':{},'forced_alpha_1':{}}
        for name,m in models.items():
            m.eval()
            with torch.no_grad():
                dv=m(x,q)@P;dt=m(xt,qt)@P
            # Shared metrics function expects pre-scaled logit delta
            a=calibrate(base,20*dv,y)
            outcome['alpha'][name]=a
            outcome['test'][name]=metrics(baset,yt,20*dt,a)
            outcome['forced_alpha_1'][name]=metrics(baset,yt,20*dt,1.)
        results[f'{split}_{n}']=outcome
    x,q,r,y=test.batch(32,128)
    latency={name:model_latency(m,x,q,repeat=60) for name,m in models.items()}
    return {'seed':seed,'steps':steps,'train_sec':train_seconds,'params':{k:nparams(m) for k,m in models.items()},'memory_state_bytes':257*8,
            'readout_latency_ms_b32_excludes_frequency_projection':latency,'results':results}

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--seeds',type=int,nargs='+',default=[71,72,73]);p.add_argument('--steps',type=int,default=450)
    p.add_argument('--batch',type=int,default=32);p.add_argument('--eval',type=int,default=1024)
    p.add_argument('--threads',type=int,default=4);p.add_argument('--output',default='spectral_results.json')
    a=p.parse_args()
    allr=[]
    for seed in a.seeds:
        r=run(seed,a.steps,a.batch,a.eval,a.threads)
        allr.append(r)
        for n in (64,128,256):
            v=r['results'][f'eval_{n}']
            print(f"seed={seed} pairs={n} raw={v['raw']['accuracy']:.3f} single={v['test']['spectral_single']['accuracy']:.3f} shared8={v['test']['spectral_shared8']['accuracy']:.3f} alpha={v['alpha']}",flush=True)
    Path(a.output).write_text(json.dumps({'experiment':'direct frequency-coordinate correction','config':vars(a),'runs':allr},indent=2,ensure_ascii=False))
    print('saved',a.output)
if __name__=='__main__':main()
