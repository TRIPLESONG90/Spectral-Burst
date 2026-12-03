"""Shared spectral associative memory with multi-head *processing*, not memory sharding.
Small CPU-friendly synthetic experiment; not a language-model benchmark.
Run: python experiment.py --steps 100 --eval 512
"""
import argparse, json, math, os, time
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F


def codebook(vocab, dim, generator):
    x=torch.randn(vocab, dim, generator=generator)
    f=torch.fft.rfft(x,dim=-1)
    return f/f.abs().clamp_min(1e-6)


class EpisodeGenerator:
    def __init__(self, seed=71, D=512, keys=512, values=64, H=8):
        self.D=D;self.K=keys;self.V=values;self.H=H
        g=torch.Generator().manual_seed(seed)
        self.key=codebook(keys,D,g)
        self.value=codebook(values,D,g)
        self.sk=torch.stack([codebook(keys,D//H,g) for _ in range(H)])
        self.sv=torch.stack([codebook(values,D//H,g) for _ in range(H)])
        self.route=torch.arange(keys)%H
        w=torch.ones(D//2+1);w[1:-1]=2
        self.fullw=w
        w2=torch.ones(D//H//2+1);w2[1:-1]=2
        self.shardw=w2
        self.rng=torch.Generator().manual_seed(seed+5000)

    @torch.no_grad()
    def batch(self,b,n):
        # Sample unique key identities; key->value associations are regenerated each episode.
        kk=torch.rand(b,self.K,generator=self.rng).topk(n,dim=1).indices
        vv=torch.randint(self.V,(b,n),generator=self.rng)
        qi=torch.randint(n,(b,),generator=self.rng)
        q=kk.gather(1,qi[:,None]).squeeze(1)
        target=vv.gather(1,qi[:,None]).squeeze(1)
        bound=self.key[kk]*self.value[vv]
        M=bound.sum(dim=1)
        retrieval=M*self.key[q].conj()
        # white noise variance grows with number of stored pairs, so scale consistently.
        retrieval=retrieval/math.sqrt(n)
        feat=torch.cat([retrieval.real,retrieval.imag],dim=1).float()
        # Template scores for raw HRR retrieval; fixed known value codes.
        template=((retrieval*self.fullw).matmul(self.value.conj().T)).real/self.fullw.sum()
        route=self.route[kk]
        qroute=self.route[q]
        # Same 512 *real dimensions* of dynamic memory, split into 8 independent HRR slots.
        fr=self.D//self.H//2+1
        spec=torch.zeros((self.H,b,fr),dtype=torch.complex64)
        for h in range(self.H):
            row,col=(route==h).nonzero(as_tuple=True)
            if row.numel():
                item=self.sk[h,kk[row,col]]*self.sv[h,vv[row,col]]
                spec[h].index_add_(0,row,item)
        shmem=spec[qroute,torch.arange(b)]
        shr=(shmem*self.sk[qroute,q].conj())/math.sqrt(n)
        # raw score with the value dictionary matching the routed head.
        svq=self.sv[qroute]
        shardtemp=((shr[:,None,:]*svq.conj()*self.shardw).real.sum(-1)/self.shardw.sum())
        # Pad sharded retrieved feature at selected head's frequency slots.
        out=torch.zeros((b,self.H,fr),dtype=torch.complex64)
        out[torch.arange(b),qroute]=shr
        flat=out.reshape(b,-1)
        shardfeat=torch.cat([flat.real,flat.imag],dim=1).float()
        query_codes=torch.cat([self.key[q].real,self.key[q].imag],dim=1).float()
        return feat,template.float(),shardfeat,shardtemp.float(),query_codes,target

class SingleProcess(nn.Module):
    def __init__(self,d_in=514,classes=64,hidden=128):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(d_in,hidden),nn.GELU(),nn.Linear(hidden,classes))
        self.temperature=nn.Parameter(torch.tensor(10.0))
    def forward(self,x,template,q):
        return self.temperature*template + self.net(x)

class SharedMultiHeadProcess(nn.Module):
    """Each head sees SAME full retrieval; heads specialize via query-conditioned gates.
    Total hidden units=8*16=128, comparable to single hidden size 128.
    """
    def __init__(self,d_in=514,classes=64,heads=8,hidden_per_head=16):
        super().__init__()
        self.heads=nn.ModuleList([
            nn.Sequential(nn.Linear(d_in,hidden_per_head),nn.GELU(),nn.Linear(hidden_per_head,classes))
            for _ in range(heads)])
        self.gate=nn.Linear(d_in,heads)
        self.temperature=nn.Parameter(torch.tensor(10.0))
    def forward(self,x,template,q):
        scores=torch.stack([m(x) for m in self.heads],dim=1)
        gates=F.softmax(self.gate(q),dim=-1)
        # weighted averaging normalized to match single head residual scale.
        return self.temperature*template+(scores*gates[:,:,None]).sum(1)

class SplitMemoryProcess(SingleProcess):
    def __init__(self,d_in=528,classes=64,hidden=128):
        super().__init__(d_in,classes,hidden)

def param_count(model):
    return sum(p.numel() for p in model.parameters())

@torch.no_grad()
def evaluate(source,models,counts=(64,128,256),samples=512,batch=32):
    for model in models.values(): model.eval()
    result={}
    for n in counts:
        correct={name:0 for name in (*models.keys(),'raw_shared','raw_split')}
        loss={name:0. for name in models}
        start=time.perf_counter()
        for i in range(0,samples,batch):
            b=min(batch,samples-i)
            x,t,s,ts,q,y=source.batch(b,n)
            correct['raw_shared']+=(t.argmax(-1)==y).sum().item()
            correct['raw_split']+=(ts.argmax(-1)==y).sum().item()
            for name,model in models.items():
                logits=model(s,ts,q) if name=='split' else model(x,t,q)
                correct[name]+=(logits.argmax(-1)==y).sum().item()
                loss[name]+=F.cross_entropy(logits,y,reduction='sum').item()
        result[n]={'accuracy':{k:v/samples for k,v in correct.items()},'nll':{k:v/samples for k,v in loss.items()},'elapsed_sec':round(time.perf_counter()-start,2)}
    return result

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--steps',type=int,default=150)
    ap.add_argument('--train-pairs',type=int,default=128)
    ap.add_argument('--eval',type=int,default=512)
    ap.add_argument('--batch',type=int,default=32)
    ap.add_argument('--seed',type=int,default=71)
    ap.add_argument('--threads',type=int,default=4)
    ap.add_argument('--output',type=str,default='results.json')
    args=ap.parse_args();torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    source=EpisodeGenerator(args.seed)
    models={'single':SingleProcess(),'split':SplitMemoryProcess(),'shared8':SharedMultiHeadProcess()}
    optim={name:torch.optim.AdamW(model.parameters(),lr=0.002,weight_decay=0.0001) for name,model in models.items()}
    torch.manual_seed(args.seed+201)
    eval_before=EpisodeGenerator(args.seed)
    eval_before.rng=torch.Generator().manual_seed(args.seed+20261203)
    before=evaluate(eval_before,models,samples=args.eval)
    t0=time.perf_counter()
    for step in range(args.steps):
        x,t,s,ts,q,y=source.batch(args.batch,args.train_pairs)
        for name,model in models.items():
            model.train(); optim[name].zero_grad(set_to_none=True)
            logits=model(s,ts,q) if name=='split' else model(x,t,q)
            loss=F.cross_entropy(logits,y)
            loss.backward();optim[name].step()
        if (step+1)%max(1,args.steps//4)==0:
            print(f'train step {step+1}/{args.steps}; last CE single={F.cross_entropy(models["single"](x,t,q),y).item():.3f}',flush=True)
    eval_after=EpisodeGenerator(args.seed)
    eval_after.rng=torch.Generator().manual_seed(args.seed+20261203)
    after=evaluate(eval_after,models,samples=args.eval)
    elapsed=time.perf_counter()-t0
    data={'config':vars(args),'torch_version':torch.__version__,'cuda':torch.cuda.is_available(),
      'notes':['Synthetic episodic key-value retrieval, NOT a language model or Transformer comparison.',
               'Same 512 real-dimensional spectral memory budget across all three architectures (rFFT endpoint overhead differs by 56 bytes).',
               'Shared8 and single receive identical recovered spectrum and value score; shared8 uses query-dependent head processing.',
               'Additional learned parameters are counted. Static key/value codebooks and routing not included in state bytes.',
               'A split-memory model uses a known deterministic key-to-head assignment. New value assignments each episode.',
               'No generalization to unseen key identities: static key identities, new key/value pairings.',
               'Pre- and post-training evaluations reuse the same held-out episode stream for paired comparison.',
               'Single seed demonstration; rerun with multiple seeds for uncertainty.'],
      'params':{name:param_count(m) for name,m in models.items()},
      'state_bytes':{'single':2056,'split8':2112,'shared8':2056},
      'train_seconds':round(elapsed,2),'before':before,'after':after}
    Path(args.output).write_text(json.dumps(data,ensure_ascii=False,indent=2))
    print('saved',args.output,flush=True)
    for n,v in after.items():print('pairs',n,v['accuracy'],flush=True)

if __name__=='__main__':main()
