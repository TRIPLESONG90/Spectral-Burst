"""Single-pass spectral memory writer: fair same-episode comparisons.

Each episode is an ordered stream of n random (key, value) pairs. The dynamic
memory is one complex64 rFFT-length-257 vector (2056 bytes). At each item, the
online writers may inspect ONLY the current pair and the current memory.
They never revisit previous pairs. Fixed key/value codebooks are separate.
"""
from __future__ import annotations
import argparse, json, math, statistics, time, platform
from pathlib import Path
import torch
from torch.nn import functional as F

DIM=512; FREQ=DIM//2+1; KEYS=768; TRAIN_KEYS=512; VALUES=64

def spectral_codes(count, seed, device):
    gen=torch.Generator().manual_seed(seed)
    v=torch.fft.rfft(torch.randn(count,DIM,generator=gen),dim=-1)
    return (v/v.abs().clamp_min(1e-6)).to(torch.complex64).to(device)

class Episodes:
    def __init__(self, seed, device='cpu'):
        self.K=spectral_codes(KEYS,seed+101,device)
        self.V=spectral_codes(VALUES,seed+102,device)
        self.device=device
        self.generator=torch.Generator().manual_seed(seed+9283)
        w=torch.ones(FREQ,device=device);w[1:-1]=2;self.w=w
        self.value_proj=(self.V.conj()*w[None,:]).T.contiguous()
    def sample(self,b,n,split='eval'):
        lo,hi=(TRAIN_KEYS,KEYS) if split=='unseen' else (0,TRAIN_KEYS)
        ids=torch.rand(b,hi-lo,generator=self.generator).topk(n,dim=-1).indices+lo
        vals=torch.randint(VALUES,(b,n),generator=self.generator)
        qi=torch.randint(n,(b,),generator=self.generator)
        q=ids.gather(1,qi[:,None]).squeeze(1)
        y=vals.gather(1,qi[:,None]).squeeze(1)
        return [x.to(self.device) for x in (ids,vals,q,y)]

def logits(mem, query_key, src):
    # Same weighting/normalization as the prior experiment, argmax-invariant.
    read=mem*query_key.conj()
    return ((read@src.value_proj).real/src.w.sum()).float()

@torch.no_grad()
def make_memories(src, ids, vals, methods=('raw','online_perceptron','online_soft','online_delta'),eta=.5,soft_temp=20.0, margin=0.0):
    b,n=ids.shape
    mem={method:torch.zeros((b,FREQ),device=src.device,dtype=torch.complex64) for method in methods}
    for t in range(n):
        key=src.K[ids[:,t]]
        val=src.V[vals[:,t]]
        binding=key*val
        if 'raw' in mem: mem['raw']+=binding
        if 'online_delta' in mem:
            # The 'obvious' HRR delta rule is a leaky accumulator for unit-phase keys.
            m=mem['online_delta']
            mem['online_delta']=m+float(eta)*(binding-m)
        if 'online_perceptron' in mem:
            m=mem['online_perceptron']+binding
            score=logits(m,key,src)
            correct=score.gather(1,vals[:,t,None]).squeeze(1)
            other=score.clone();other.scatter_(1,vals[:,t,None],float('-inf'))
            best,bad=other.max(dim=1)
            flag=(correct-best)<margin
            m=m+float(eta)*flag[:,None]*(key*(val-src.V[bad]))
            mem['online_perceptron']=m
        if 'online_soft' in mem:
            m=mem['online_soft']+binding
            score=logits(m,key,src)
            guess=F.softmax(score*soft_temp,dim=-1).to(torch.complex64)@src.V
            mem['online_soft']=m+float(eta)*key*(val-guess)
    return mem

@torch.no_grad()
def offline_four_pass(src,ids,vals):
    n=ids.shape[1];k=src.K[ids];v=src.V[vals]
    m=(k*v).sum(dim=1)
    # The exact fixed (untrained) controller from the previous experiment.
    # Initial bias -0.4 and slope -0.75, with a sigmoid transform.
    rate=torch.sigmoid(torch.tensor(-0.4-0.75*math.log2(n/64))).item()
    for _ in range(4):
        read=m[:,None,:]*k.conj()/math.sqrt(n)
        score=((read@src.value_proj).real/src.w.sum())
        estimated=F.softmax(60.0*score,dim=-1).to(torch.complex64)@src.V
        correction=(k*(v-estimated)).sum(dim=1)
        m=m+rate*correction
    return m

@torch.no_grad()
def evaluate(src,n,samples,seed,eta=.5,split='eval',methods=None,batch=32,offline=True):
    src.generator=torch.Generator().manual_seed(seed)
    methods=methods or ('raw','online_perceptron','online_soft','online_delta')
    labels=list(methods)+(['offline_4pass'] if offline else [])
    good={k:0 for k in labels};loss={k:0. for k in labels}
    for start in range(0,samples,batch):
        ids,vals,q,y=src.sample(min(batch,samples-start),n,split)
        mem=make_memories(src,ids,vals,methods,eta)
        if offline:mem['offline_4pass']=offline_four_pass(src,ids,vals)
        for name,m in mem.items():
            score=logits(m,src.K[q],src)
            good[name]+=int((score.argmax(dim=-1)==y).sum().item())
            # Scale normalized logits so NLL is interpretable on this toy problem.
            score=score/math.sqrt(n)*20
            loss[name]+=float(F.cross_entropy(score,y,reduction='sum').item())
    return {k:{'accuracy':good[k]/samples,'nll':loss[k]/samples} for k in labels}

@torch.no_grad()
def benchmark(src,n,eta,device='cpu',runs=50):
    src.generator=torch.Generator().manual_seed(99871)
    ids,vals,q,y=src.sample(1,n)
    measures={}
    for kind in ('raw','online_perceptron','online_soft','online_delta','offline_4pass'):
        def f():
            m=offline_four_pass(src,ids,vals) if kind=='offline_4pass' else make_memories(src,ids,vals,methods=(kind,),eta=eta)[kind]
            return logits(m,src.K[q],src).argmax(dim=-1)
        for _ in range(4):f()
        if device=='cuda':torch.cuda.synchronize()
        times=[]
        for _ in range(runs):
            if device=='cuda':torch.cuda.synchronize()
            t=time.perf_counter();f()
            if device=='cuda':torch.cuda.synchronize()
            times.append(1000*(time.perf_counter()-t))
        measures[kind]=round(statistics.median(times),4)
    return measures

def run(args):
    torch.set_num_threads(args.threads)
    if args.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable: install CUDA-enabled PyTorch')
    print('device',args.device,'threads',args.threads,'torch',torch.__version__,flush=True)
    # Search gain on training episodes only; independent seeds/cases for final evaluation.
    tuning={}
    for eta in args.gains:
        result=[]
        for seed in args.seeds:
            src=Episodes(seed,args.device)
            r=evaluate(src,128,args.calib_samples,1000+seed,eta,offline=False,methods=('raw','online_perceptron','online_soft'))
            result.append(r)
        tuning[str(eta)]={model:round(statistics.mean(r[model]['accuracy'] for r in result),5) for model in ('raw','online_perceptron','online_soft')}
        print('calibration',eta,tuning[str(eta)],flush=True)
    # Use same gain for both online methods to avoid tuning post-hoc per test case.
    # Select based on the 128-pair calibration score ONLY for perceptron writer.
    eta=max(args.gains,key=lambda e:(tuning[str(e)]['online_perceptron'],-abs(e-.5)))
    print('selected eta',eta,flush=True)
    runs={}
    for seed in args.seeds:
        src=Episodes(seed,args.device)
        runs[str(seed)]={}
        for split in ('eval','unseen'):
            for n in args.lengths:
                result=evaluate(src,n,args.samples,200000+seed+n+(100000 if split=='unseen' else 0),eta,split,batch=args.batch)
                runs[str(seed)][f'{split}_{n}']=result
                print('test',seed,split,n,' '.join(f'{k}={v["accuracy"]*100:.2f}%' for k,v in result.items()),flush=True)
    summary={}
    for split in ('eval','unseen'):
        for n in args.lengths:
            case=f'{split}_{n}';labels=runs[str(args.seeds[0])][case].keys()
            summary[case]={method:{metric:round(statistics.mean(runs[str(s)][case][method][metric] for s in args.seeds),6) for metric in ('accuracy','nll')} for method in labels}
    src=Episodes(args.seeds[0],args.device)
    timings={str(n):benchmark(src,n,eta,args.device,args.bench_runs) for n in args.lengths}
    result={'description':'true one-pass spectral-state writing vs raw HRR and offline 4-pass feedback; independent episodes; not LLM','hardware':{'torch':torch.__version__,'device':args.device,'cuda_available':torch.cuda.is_available(),'platform':platform.platform()},'memory':{'state_bytes':FREQ*8,'state_complex64_coefficients':FREQ,'codebook_bytes':(KEYS+VALUES)*FREQ*8,'online_previous_pair_storage_bytes':0,'offline_requires_revisiting_input':True},'config':vars(args)|{'out':str(args.out)},'calibration':tuning,'eta_selected':eta,'summary':summary,'runs':runs,'timing_ms_batch1_write_plus_query':timings}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--seeds',type=int,nargs='+',default=[61,62,63])
    p.add_argument('--lengths',type=int,nargs='+',default=[64,128,256])
    p.add_argument('--gains',type=float,nargs='+',default=[0.0,0.25,0.5,1.0,2.0])
    p.add_argument('--samples',type=int,default=512)
    p.add_argument('--calib-samples',type=int,default=128)
    p.add_argument('--batch',type=int,default=32)
    p.add_argument('--bench-runs',type=int,default=30)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--out',type=Path,default=Path('results.json'))
    a=p.parse_args();run(a)
