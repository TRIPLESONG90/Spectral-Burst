"""Spectral Burst vs fair-ish parallel-block Transformer baseline.

Task: conditional next-block prediction. Not an autoregressive LLM.
No full text of target block is visible to either predictor.
Synthetic tasks provide actual held-out unseen instances.
GPU peak memory: torch.cuda.max_memory_allocated; speed uses cuda synchronize.
"""
from __future__ import annotations
import argparse, json, math, random, statistics, time, platform, gc
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from spectral_model import Config, BurstLanguageModel

class CrossBlockTransformer(nn.Module):
    def __init__(self, vocab:int, context:int, block:int, dim:int=48, depth:int=2, heads:int=4):
        super().__init__()
        assert dim%heads==0
        self.emb=nn.Embedding(vocab,dim)
        self.pos=nn.Parameter(torch.randn(context,dim)*0.02)
        self.enc=nn.TransformerEncoder(nn.TransformerEncoderLayer(dim, heads, dim*2, 0.,batch_first=True,norm_first=True),depth,enable_nested_tensor=False)
        self.slots=nn.Parameter(torch.randn(block,dim)*0.02)
        self.ctx=nn.Linear(dim,dim)
        self.dec=nn.TransformerDecoder(nn.TransformerDecoderLayer(dim, heads, dim*2, 0.,batch_first=True,norm_first=True),1)
        self.head=nn.Sequential(nn.LayerNorm(dim),nn.Linear(dim,vocab))
    def forward(self,x):
        h=self.enc(self.emb(x)+self.pos)
        slots=self.slots[None].expand(x.size(0),-1,-1)+self.ctx(h.mean(1))[:,None]
        return self.head(self.dec(slots,h))

def make_dataset(task:str, count:int, context:int, block:int, vocab:int, seed:int):
    """No train/test item overlap by construction from distinct RNG seeds.
    repeat: predict repeated short motif that is present at prefix tail;
    checksum: predict simple deterministic function of short ending prefix;
    retrieval: key-value pairs from prefix, query held out from target, requires key-based retrieval.
    """
    rng=random.Random(seed)
    x=torch.empty((count,context),dtype=torch.long)
    y=torch.empty((count,block),dtype=torch.long)
    if task=='repeat':
        for i in range(count):
            motif=[rng.randrange(2,vocab) for _ in range(block)]
            vals=[rng.randrange(2,vocab) for _ in range(context)]
            vals[-block:]=motif
            x[i]=torch.tensor(vals);y[i]=torch.tensor(motif)
    elif task=='checksum':
        for i in range(count):
            vals=[rng.randrange(2,vocab) for _ in range(context)]
            target=[(vals[-1-k]+vals[-2-k])%(vocab-2)+2 for k in range(block)]
            x[i]=torch.tensor(vals);y[i]=torch.tensor(target)
    elif task=='retrieve':
        # key-value pairs in prefix, target = value associated with a queried key.
        # vocab 2..(vocab-1) ; keys and values overlap allowed; prefix query final token.
        for i in range(count):
            vals=[rng.randrange(2,vocab) for _ in range(context)]
            n=max(1,(context-1)//2)
            keys=rng.sample(range(2,vocab), min(n,vocab-2))
            if not keys: raise ValueError('need vocab>2')
            pairs={}
            for j,k in enumerate(keys):
                v=rng.randrange(2,vocab)
                vals[2*j]=k; vals[2*j+1]=v; pairs[k]=v
            query=rng.choice(keys)
            vals[-1]=query
            target=[pairs[query]]*block
            x[i]=torch.tensor(vals);y[i]=torch.tensor(target)
    else: raise ValueError(task)
    return x,y

def eval_model(model, xs, ys, batch, device):
    model.eval();n=0;total_loss=0.;correct=0;exact=0
    with torch.inference_mode():
        for start in range(0,len(xs),batch):
            x=xs[start:start+batch].to(device); y=ys[start:start+batch].to(device)
            logits=model(x);loss=F.cross_entropy(logits.reshape(-1,logits.shape[-1]),y.reshape(-1),reduction='sum')
            pred=logits.argmax(-1)
            total_loss+=float(loss);correct+=(pred==y).sum().item();exact+=(pred==y).all(dim=-1).sum().item();n+=y.numel()
    return {'loss':total_loss/n,'ppl':math.exp(min(25,total_loss/n)),'token_acc':correct/n,'block_acc':exact/len(xs)}

def measure(model, device, x, reps):
    model.eval()
    with torch.inference_mode():
        for _ in range(5):model(x)
        if device.type=='cuda':torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
        times=[]
        for _ in range(reps):
            if device.type=='cuda':torch.cuda.synchronize()
            t=time.perf_counter();model(x)
            if device.type=='cuda':torch.cuda.synchronize()
            times.append((time.perf_counter()-t)*1000)
        peak=torch.cuda.max_memory_allocated() if device.type=='cuda' else None
    return {'latency_median_ms':statistics.median(times),'latency_p10_ms':sorted(times)[int((reps-1)*0.1)],'latency_p90_ms':sorted(times)[int((reps-1)*0.9)],'peak_allocated_bytes':peak}

def run(args):
    torch.set_num_threads(args.threads)
    if args.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA is not available on this host')
    device=torch.device('cuda' if args.device=='auto' and torch.cuda.is_available() else ('cpu' if args.device=='auto' else args.device))
    rows=[]
    for context in args.contexts:
        for seed in args.seeds:
            xtr,ytr=make_dataset(args.task,args.train_samples,context,args.block,args.vocab,seed*31+17)
            xva,yva=make_dataset(args.task,args.val_samples,context,args.block,args.vocab,seed*31+99091)
            torch.manual_seed(seed)
            spectral=BurstLanguageModel(Config(args.vocab,context,args.block,args.dim,args.depth,args.refine))
            # Find closest transformer size for each context; positional weights grow with context in both models
            dims=range(16,129,4)
            target=sum(p.numel() for p in spectral.parameters())
            tr_dim=min(dims,key=lambda d:abs(sum(p.numel() for p in CrossBlockTransformer(args.vocab,context,args.block,d,args.depth).parameters())-target))
            models=[('spectral',spectral),('transformer',CrossBlockTransformer(args.vocab,context,args.block,tr_dim,args.depth))]
            for name,model in models:
                model=model.to(device)
                nparams=sum(p.numel() for p in model.parameters())
                opt=torch.optim.AdamW(model.parameters(),lr=args.lr)
                gen=torch.Generator().manual_seed(seed+432)
                model.train();t=time.perf_counter()
                if device.type=='cuda':torch.cuda.reset_peak_memory_stats()
                losses=[]
                for s in range(args.steps):
                    idx=torch.randint(len(xtr),(args.batch,),generator=gen)
                    xx=xtr[idx].to(device); yy=ytr[idx].to(device)
                    pred=model(xx)
                    loss=F.cross_entropy(pred.reshape(-1,args.vocab),yy.reshape(-1))
                    opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
                    losses.append(float(loss.detach()))
                if device.type=='cuda':torch.cuda.synchronize()
                training_time=time.perf_counter()-t
                peak_train=torch.cuda.max_memory_allocated() if device.type=='cuda' else None
                metrics=eval_model(model,xva,yva,args.eval_batch,device)
                xb=xva[:args.bench_batch].to(device)
                m=measure(model,device,xb,args.reps)
                row={'task':args.task,'context':context,'seed':seed,'model':name,'model_dim':args.dim if name=='spectral' else tr_dim,'params':nparams,'steps':args.steps,'train_seconds':training_time,'train_loss_final_20':statistics.mean(losses[-20:]),'train_peak_cuda_bytes':peak_train,**metrics,**m}
                rows.append(row)
                print(json.dumps(row,ensure_ascii=False),flush=True)
                if args.save_checkpoints:
                    torch.save({'task':args.task,'context':context,'seed':seed,'config':vars(args),'state':model.state_dict()},args.output/f'{name}_{args.task}_{context}_seed{seed}.pt')
                del opt,model
                gc.collect()
                if device.type=='cuda':torch.cuda.empty_cache()
    report={'environment':{'torch':torch.__version__,'cuda_available':torch.cuda.is_available(),'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,'device':str(device),'python_platform':platform.platform()},'settings':vars(args),'results':rows,'limitations':['Synthetic tasks; not an open-domain language benchmark','Both predictors are conditional parallel block models, not production autoregressive LLMs','Training steps and parameter count approximately matched, not compute-equivalent','The spectral implementation uses context-wide FFT and IFFT at each layer; it does not implement persistent spectral-native state','Speed includes full prefix processing; no KV cache in transformer','Each model may have differing optimization opportunities','CUDA peak allocated excludes some CUDA reserved memory and external process allocations']}
    (args.output/'results.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,default=str))
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto');p.add_argument('--task',choices=['repeat','checksum','retrieve'],default='repeat');p.add_argument('--contexts',nargs='+',type=int,default=[128,512]);p.add_argument('--seeds',nargs='+',type=int,default=[42]);p.add_argument('--vocab',type=int,default=64);p.add_argument('--block',type=int,default=8);p.add_argument('--dim',type=int,default=48);p.add_argument('--depth',type=int,default=2);p.add_argument('--refine',type=int,default=2);p.add_argument('--batch',type=int,default=16);p.add_argument('--eval-batch',type=int,default=64);p.add_argument('--bench-batch',type=int,default=1);p.add_argument('--steps',type=int,default=200);p.add_argument('--lr',type=float,default=0.003);p.add_argument('--train-samples',type=int,default=2048);p.add_argument('--val-samples',type=int,default=512);p.add_argument('--threads',type=int,default=4);p.add_argument('--reps',type=int,default=30);p.add_argument('--save-checkpoints',action='store_true');p.add_argument('--output',type=Path,default=Path('runs'))
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True);run(a)
