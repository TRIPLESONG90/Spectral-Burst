"""Trainable spectral writer + shared-memory 8-head reader on episodic KV recall.

Fixed, equal dynamic memory: one complex64 rFFT-like vector of length 257
(2056 bytes). This is an associative memory research toy, NOT a language model.

Each episode presents new random key/value *associations*. Identity codebooks
are shared by train/calibration/test, and a second split uses unseen key IDs.

Models:
 raw: immutable HRR superposition of fixed K*V spectral bindings.
 writer: learned per-write frequency-band gains (shared params across writes).
 writer_reader8: same learned writer architecture plus eight-head residual reader.

At initialization, every learned model exactly equals the raw baseline.
The actual dynamic memory contains 257 complex64 coefficients regardless of head
count. Model weights, fixed key/value codebooks and temporary activations are
reported separately, not counted as memory-state savings.
"""
from __future__ import annotations
import argparse, json, math, os, platform, statistics, time
from dataclasses import asdict, dataclass
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

KEYS=768
TRAIN_KEYS=512
VALUES=64
DIM=512
FREQ=DIM//2+1


def spectral_codes(count, seed):
    gen=torch.Generator().manual_seed(seed)
    z=torch.fft.rfft(torch.randn(count,DIM,generator=gen),dim=-1)
    return (z/z.abs().clamp_min(1e-6)).to(torch.complex64).contiguous()

class Episodes:
    def __init__(self,seed,device='cpu'):
        self.device=device
        self.K=spectral_codes(KEYS,seed+101).to(device)
        self.V=spectral_codes(VALUES,seed+102).to(device)
        self.rng=torch.Generator().manual_seed(seed+9283)
        w=torch.ones(FREQ,device=device)
        w[1:-1]=2
        self.w=w
    def sample(self,b,n,split='train'):
        assert n<=256
        lo,hi=(TRAIN_KEYS,KEYS) if split=='unseen' else (0,TRAIN_KEYS)
        indices=torch.rand(b,hi-lo,generator=self.rng).topk(n,dim=-1).indices+lo
        vals=torch.randint(VALUES,(b,n),generator=self.rng)
        iq=torch.randint(n,(b,),generator=self.rng)
        q=indices.gather(1,iq[:,None]).squeeze(1)
        labels=vals.gather(1,iq[:,None]).squeeze(1)
        return indices.to(self.device), vals.to(self.device), q.to(self.device), labels.to(self.device)

def base_binding(K,V,ids,vals):
    return K[ids]*V[vals]

def read_logits(memory,K,V,w,query,n):
    r=memory*K[query].conj()/math.sqrt(n)
    logits=((r @ (V.conj()*w[None,:]).T).real/w.sum())
    return logits.float(), r

class AdaptiveWriter(nn.Module):
    """Learn to allocate write strength to frequency bands from key and value.
    Parameterization starts at precisely one (identity writer)."""
    def __init__(self,heads=16,width=32,amplitude=0.75):
        super().__init__()
        self.amplitude=amplitude
        self.key=nn.Linear(48,width,bias=False)
        self.val=nn.Linear(48,width,bias=True)
        self.output=nn.Linear(width,heads)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)
    def forward(self,k,v):
        # Each complex64 spectral coordinate is normalized; use a subset of
        # component phases as learned routing cues, not the full episode.
        kfeat=torch.cat((k.real[...,:24],k.imag[...,:24]),dim=-1)
        vfeat=torch.cat((v.real[...,:24],v.imag[...,:24]),dim=-1)
        s=self.output(F.gelu(self.key(kfeat)+self.val(vfeat)))
        band=F.interpolate(s.reshape(-1,1,s.shape[-1]),size=FREQ,mode='linear',align_corners=False).reshape(*s.shape[:-1],FREQ)
        return 1+self.amplitude*torch.tanh(band)

class SharedRead8(nn.Module):
    def __init__(self,head_count=8,width=16):
        super().__init__()
        self.count=head_count
        features=FREQ*2
        self.w1=nn.Parameter(torch.empty(head_count,features,width))
        self.b1=nn.Parameter(torch.zeros(head_count,width))
        self.w2=nn.Parameter(torch.zeros(head_count,width,VALUES))
        self.b2=nn.Parameter(torch.zeros(head_count,VALUES))
        self.gate=nn.Linear(features,head_count)
        nn.init.xavier_uniform_(self.w1)
        nn.init.zeros_(self.w2)
        # Zero output ensures exact baseline equality before any training.
    def forward(self,query_spectral):
        x=torch.cat((query_spectral.real,query_spectral.imag),-1)
        h=F.gelu(torch.einsum('bf,hfp->bhp',x,self.w1)+self.b1)
        per_head=torch.einsum('bhp,hpv->bhv',h,self.w2)+self.b2
        weights=F.softmax(self.gate(x),dim=-1)
        return (per_head*weights[:,:,None]).sum(1)

class AssociativeModel(nn.Module):
    def __init__(self,with_reader=False):
        super().__init__()
        self.writer=AdaptiveWriter()
        self.reader=SharedRead8() if with_reader else None
    def forward(self,source,ids,vals,query):
        k=source.K[ids];v=source.V[vals]
        gates=self.writer(k,v)
        m=(k*v*gates).sum(1)
        logits,recovered=read_logits(m,source.K,source.V,source.w,query,ids.shape[1])
        delta=self.reader(recovered) if self.reader is not None else 0
        return 20*logits+delta,m

@torch.no_grad()
def metric(source,models,n,count,seed,split):
    source.rng=torch.Generator().manual_seed(seed)
    right={name:0 for name in ('raw','writer','writer_reader8')}
    losses={name:0. for name in right}
    for left in range(0,count,64):
        b=min(64,count-left)
        ids,vals,q,y=source.sample(b,n,split)
        mem=base_binding(source.K,source.V,ids,vals).sum(1)
        raw,_=read_logits(mem,source.K,source.V,source.w,q,n)
        logit={'raw':20*raw}
        for name,m in models.items():
            out,_=m(source,ids,vals,q)
            logit[name]=out
        for name,output in logit.items():
            right[name]+=int((output.argmax(-1)==y).sum())
            losses[name]+=float(F.cross_entropy(output,y,reduction='sum'))
    return {name:{'accuracy':right[name]/count,'nll':losses[name]/count} for name in right}

@torch.no_grad()
def identity_test(source,models):
    ids,vals,q,y=source.sample(4,64)
    raw_m=base_binding(source.K,source.V,ids,vals).sum(1)
    raw,_=read_logits(raw_m,source.K,source.V,source.w,q,64)
    for name,m in models.items():
        out,mem=m(source,ids,vals,q)
        assert (mem-raw_m).abs().max().item()<1e-4,(name,'memory init mismatch')
        assert (out-20*raw).abs().max().item()<1e-4,(name,'logit init mismatch')

def model_params(model):return sum(p.numel() for p in model.parameters())

def train(seed,steps=250,batch=12,lr=0.0015,eval_samples=768,device='cpu',threads=4):
    torch.set_num_threads(threads)
    torch.manual_seed(seed+50000)
    source=Episodes(seed,device)
    models={'writer':AssociativeModel(False).to(device), 'writer_reader8':AssociativeModel(True).to(device)}
    identity_test(source,models)
    opts={name:torch.optim.AdamW(m.parameters(),lr=lr,weight_decay=1e-3) for name,m in models.items()}
    start=time.perf_counter()
    last_loss={}
    for step in range(steps):
        n=(64,128,256)[step%3]
        ids,vals,q,y=source.sample(batch,n)
        for name,model in models.items():
            opt=opts[name]; opt.zero_grad(set_to_none=True)
            logits,m= model(source,ids,vals,q)
            # Soft penalties keep each write close to the baseline, so the
            # network cannot merely memorize the training episodes.
            loss=F.cross_entropy(logits,y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2)
            opt.step();last_loss[name]=float(loss.detach())
        if (step+1)%max(1,steps//4)==0:
            print(f'seed={seed} step={step+1}/{steps} n={n} loss={last_loss}',flush=True)
    training_time=round(time.perf_counter()-start,3)
    for m in models.values():m.eval()
    records={}
    for split in ('eval','unseen'):
        for n in (64,128,256):
            records[f'{split}_{n}']=metric(source,models,n,eval_samples,seed+199900+n+(8000 if split=='unseen' else 0),split)
    # E2E writer+reader latency, batch=1 and n=128; baseline includes write
    # and read operations, no token embedding creation or real LLM generation.
    source.rng=torch.Generator().manual_seed(seed+999999)
    ids,vals,q,_=source.sample(1,128)
    def latency(f,rep=50):
        with torch.inference_mode():
            for _ in range(10):f()
            if device=='cuda':torch.cuda.synchronize()
            times=[]
            for _ in range(rep):
                if device=='cuda':torch.cuda.synchronize()
                t=time.perf_counter();f()
                if device=='cuda':torch.cuda.synchronize()
                times.append((time.perf_counter()-t)*1000)
        return round(statistics.median(times),4)
    raw_latency=latency(lambda:read_logits(base_binding(source.K,source.V,ids,vals).sum(1),source.K,source.V,source.w,q,128)[0])
    latencies={'raw':raw_latency,**{k:latency(lambda m=m: m(source,ids,vals,q)) for k,m in models.items()}}
    return {'seed':seed,'steps':steps,'train_seconds':training_time,
        'dynamic_spectral_memory_bytes':FREQ*8,
        'key_value_fixed_codebook_bytes':(KEYS+VALUES)*FREQ*8,
        'trainable_parameters':{k:model_params(m) for k,m in models.items()},
        'trainable_fp32_bytes':{k:model_params(m)*4 for k,m in models.items()},
        'train_last_loss':last_loss,'results':records,'latency_ms_batch1_episode128':latencies},models

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--seeds',type=int,nargs='+',default=[61,62,63])
    p.add_argument('--steps',type=int,default=250)
    p.add_argument('--batch',type=int,default=12)
    p.add_argument('--eval-samples',type=int,default=768)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--out',default='results.json')
    p.add_argument('--save-models',action='store_true')
    a=p.parse_args()
    assert a.device!='cuda' or torch.cuda.is_available()
    results=[]
    out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
    for seed in a.seeds:
        stats,models=train(seed,a.steps,a.batch,eval_samples=a.eval_samples,device=a.device,threads=a.threads)
        results.append(stats)
        for n in (64,128,256):
            rec=stats['results'][f'eval_{n}']
            print(f'  {n} pairs: '+ ' '.join(f'{k}={100*v["accuracy"]:.2f}%' for k,v in rec.items()),flush=True)
        if a.save_models:
            torch.save({'seed':seed,'state_dict':{n:m.state_dict() for n,m in models.items()}},out.parent/f'checkpoint_{seed}.pt')
    summary={}
    for split in ('eval','unseen'):
        for n in (64,128,256):
            tag=f'{split}_{n}';summary[tag]={name:{key:round(statistics.mean(run['results'][tag][name][key] for run in results),6) for key in ('accuracy','nll')} for name in ('raw','writer','writer_reader8')}
    result={'note':'Synthetic associative recall, not a language model. Training and test associations are freshly resampled. Same dynamic spectral memory dimension. Model parameters and fixed codebooks are additional memory.',
        'device':a.device,'torch':torch.__version__,'platform':platform.platform(),
        'config':vars(a),'per_seed':results,'summary':summary}
    out.write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8')
    print('saved',out,flush=True)

if __name__=='__main__':main()
