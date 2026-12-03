"""Fixed-dimension multi-head frequency-domain associative memory: learnable head routing.

The episodic KV mapping is redrawn every step, so it cannot be memorized by the router.
Total dynamic complex-valued memory is D real dimensions (up to rFFT endpoint padding).
All experiments use the same frozen phase codebooks; router params counted separately.
This measures only associative lookup, not language modeling.
"""
from __future__ import annotations
import argparse, json, math, time, os, platform, random
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

# Fixed frequency codes: H x vocabulary x D_head//2+1.
def spectral_codes(H,V,dim,seed):
    gen=torch.Generator().manual_seed(seed)
    x=torch.randn(H,V,dim,generator=gen)
    spec=torch.fft.rfft(x,dim=-1)
    spec=spec/spec.abs().clamp_min(1e-8)
    spec[...,0]=torch.sign(spec[...,0].real).to(torch.complex64)
    spec[...,-1]=torch.sign(spec[...,-1].real).to(torch.complex64)
    return spec.to(torch.complex64)

class Lookup(nn.Module):
    def __init__(self,heads=8,total_dim=512,key_vocab=512,value_vocab=64,seed=101):
        super().__init__()
        assert total_dim%heads==0 and total_dim//heads>=4 and total_dim//heads%2==0
        d=total_dim//heads
        self.H=heads;self.D=total_dim;self.K=key_vocab;self.V=value_vocab;self.F=d//2+1
        self.register_buffer('key_codes',spectral_codes(heads,key_vocab,d,seed+1))
        self.register_buffer('val_codes',spectral_codes(heads,value_vocab,d,seed+2))
        # Static features are obtained from the existing codebook, no extra lookup table.
        f0=self.key_codes[0,:,1:9]
        self.register_buffer('key_features',torch.cat([f0.real,f0.imag],dim=-1).float())
        self.router=nn.Linear(16,heads) if heads>1 else None
        if self.router is not None:
            torch.manual_seed(seed+3)
            nn.init.normal_(self.router.weight,std=0.08)
            nn.init.zeros_(self.router.bias)
        weights=torch.ones(self.F)
        if d>2:weights[1:-1]=2
        self.register_buffer('freq_weight',weights)
        self.dyn_bytes=heads*self.F*8

    def hard_route(self,keys,mode='learned',route=None,temp=1.0):
        if self.H==1:return torch.ones((*keys.shape,1),device=keys.device)
        if mode=='learned':
            logits=self.router(self.key_features[keys])/temp
            p=torch.softmax(logits,-1)
            hard=F.one_hot(logits.argmax(-1),self.H).to(p.dtype)
            if self.training:return hard-p.detach()+p
            return hard
        assert route is not None
        return F.one_hot(route[keys],self.H).float()

    def forward(self,keys,values,query,mode='learned',route=None,temperature=1.0):
        # B,N, and B
        b,n=keys.shape
        assignments=self.hard_route(keys,mode,route,temperature) # B,N,H
        # H,B,N,F -> B,H,F
        bound=self.key_codes[:,keys]*self.val_codes[:,values]
        memory=(bound*assignments.permute(2,0,1)[...,None]).sum(dim=2).permute(1,0,2)
        # B,H,F
        qhead=self.hard_route(query,mode,route,temperature)
        recovered=memory * self.key_codes[:,query].conj().permute(1,0,2)
        # B,H,V via bmm: normalized weighted correlation
        val_conj=self.val_codes.conj().permute(0,2,1)
        scores=torch.bmm(recovered.permute(1,0,2)*self.freq_weight[None,None,:],val_conj).real
        scores=scores.permute(1,0,2) / self.freq_weight.sum()
        scores=(scores*qhead[...,None]).sum(dim=1)
        return scores,assignments,qhead


def fixed_routes(model,weights,seed):
    rng=np.random.default_rng(seed)
    perm=rng.permutation(model.K)
    r=np.zeros(model.K,dtype=np.int64)
    r[perm]=np.arange(model.K)%model.H
    # Greedy popularity-balanced assignment, hot keys distributed across heads.
    bins=np.zeros(model.H,dtype=np.float64)
    rb=np.empty(model.K,dtype=np.int64)
    for idx in np.argsort(-weights):
        h=int(np.argmin(bins)); rb[idx]=h; bins[h]+=weights[idx]
    return torch.tensor(r,device=model.key_features.device),torch.tensor(rb,device=model.key_features.device)


def generate(model,batch,n_pairs,weights=None,gen=None):
    # Stateless random episodes: no persistent mapping between keys and values.
    weights=weights if weights is not None else torch.ones(model.K)
    # Weighted Gumbel top-k for unique keys. Workload skew can be varied.
    u=torch.rand((batch,model.K),generator=gen).clamp_(1e-6,1-1e-6)
    z=-torch.log(-torch.log(u))+weights.log()[None,:]
    keys=z.topk(n_pairs,dim=-1).indices
    vals=torch.randint(0,model.V,(batch,n_pairs),generator=gen)
    qi=torch.randint(n_pairs,(batch,),generator=gen)
    q=keys[torch.arange(batch),qi]
    y=vals[torch.arange(batch),qi]
    return keys,vals,q,y


def quality(model,mode,route,weights,n_pairs,seed,episodes=2048,batch=64):
    model.eval();count=0;right=0;ce=0
    gen=torch.Generator().manual_seed(seed)
    with torch.inference_mode():
      while count<episodes:
        num=min(batch,episodes-count)
        k,v,q,y=generate(model,num,n_pairs,weights,gen)
        scores,_,_=model(k,v,q,mode,route)
        pred=scores.argmax(-1)
        right+=(pred==y).sum().item()
        ce+=F.cross_entropy(scores*4,y,reduction='sum').item()
        count+=num
    return {'accuracy':right/count,'cross_entropy':ce/count,'samples':count}


def train(model,weights,n_pairs,steps,seed,lr=0.025,batch=24,alpha=0.1):
    if model.router is None: return []
    model.train()
    opt=torch.optim.Adam(model.router.parameters(),lr=lr)
    gen=torch.Generator().manual_seed(seed)
    history=[]
    for step in range(steps):
        k,v,q,y=generate(model,batch,n_pairs,weights,gen)
        opt.zero_grad(set_to_none=True)
        scores,assignment,qassign=model(k,v,q,'learned',temperature=max(0.35,1-step/steps*0.55))
        loss=F.cross_entropy(scores*4,y)
        # Regularize loads of the actual training episodes. Helps skewed workloads.
        load=assignment.float().mean(dim=(0,1))
        balance=((load-1/model.H)**2).sum()
        total=loss+alpha*balance
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.router.parameters(),5)
        opt.step()
        if step in (0,steps//2,steps-1):
            with torch.no_grad():
                h=model.router(model.key_features).argmax(-1)
                counts=torch.bincount(h,minlength=model.H).tolist()
            history.append({'step':step+1,'loss':round(loss.item(),4),'head_key_counts':counts})
    return history


def run(args):
    torch.set_num_threads(min(args.threads,torch.get_num_threads()))
    allrows=[]
    for condition in ['uniform','skew']:
      weights=torch.ones(args.keys)
      if condition=='skew':weights[:max(1,args.keys//8)]=12.
      for h in args.heads:
        m=Lookup(h,args.dim,args.keys,args.values,seed=args.seed)
        rand,balanced=fixed_routes(m,weights.numpy(),args.seed+100)
        # benchmark before training with fixed frozen baselines
        baselines={}
        for n in args.pairs:
          baselines[n]={}
          for label,route in [('random_balanced',rand),('popularity_balanced',balanced)]:
            baselines[n][label]=quality(m,'fixed',route,weights,n,args.seed+700+n,args.eval_episodes,args.eval_batch)
        train_n=min(args.train_pairs,max(args.pairs))
        history=train(m,weights,train_n,args.steps,args.seed+66,lr=args.lr,batch=args.batch,alpha=args.balance)
        # learned routing snapshot after training
        if m.router:
          with torch.no_grad():
             hids=m.router(m.key_features).argmax(-1)
             param_bytes=sum(p.numel()*p.element_size() for p in m.router.parameters())
             loads=torch.bincount(hids,minlength=h).tolist()
        else:
          param_bytes=0;loads=[args.keys]
        for n in args.pairs:
          baseline=baselines[n]
          learned=quality(m,'learned',None,weights,n,args.seed+700+n,args.eval_episodes,args.eval_batch)
          for method,result in list(baseline.items())+[('learned',learned)]:
            r={'condition':condition,'pairs':n,'heads':h,'method':method,
               'accuracy':round(result['accuracy'],5),'cross_entropy':round(result['cross_entropy'],5),
               'samples':result['samples'],'dynamic_bytes':m.dyn_bytes,
               'router_param_bytes':param_bytes,'head_key_loads':loads if method=='learned' else None}
            allrows.append(r)
            print(f'{condition:7s} H={h} N={n:3d} {method:19s}: {100*r["accuracy"]:6.2f}% | dynamic={r["dynamic_bytes"]}B',flush=True)
        print('history',history,flush=True)
    result={'config':vars(args),'environment':{'torch':torch.__version__,'cuda':torch.cuda.is_available(),'platform':platform.platform()},
            'results':allrows,'notes':['Synthetic episodic lookup only; not language modeling.',
            'Codes are fixed across episodes; key-value assignments resampled for every episode.',
            'Learned routes are trained for known key identities; unseen keys have not been tested.',
            'Dynamic state bytes fixed across methods at same head count (plus rFFT endpoints).',
            'Router weights are counted separately, static FFT codebooks excluded but identical across methods.',
            'Same held-out episode seed for all route methods; no exact match route oracle used.']}
    out=Path(args.output);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--dim',type=int,default=512)
    p.add_argument('--keys',type=int,default=512)
    p.add_argument('--values',type=int,default=64)
    p.add_argument('--heads',type=int,nargs='+',default=[1,2,4,8])
    p.add_argument('--pairs',type=int,nargs='+',default=[64,128,256])
    p.add_argument('--train-pairs',type=int,default=128)
    p.add_argument('--steps',type=int,default=120)
    p.add_argument('--batch',type=int,default=16)
    p.add_argument('--eval-episodes',type=int,default=768)
    p.add_argument('--eval-batch',type=int,default=64)
    p.add_argument('--balance',type=float,default=0.1)
    p.add_argument('--lr',type=float,default=0.025)
    p.add_argument('--seed',type=int,default=71)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--output',default='results.json')
    args=p.parse_args()
    run(args)
