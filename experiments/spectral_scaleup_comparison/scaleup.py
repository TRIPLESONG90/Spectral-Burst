"""Scaled associative memory comparison: online spectral writer vs exact dot-product attention.
Both methods use IDENTICAL fixed random Fourier key/value codebooks and unseen episodes.
Attention stores N raw K and V feature vectors, HRR stores ONE fixed-size complex memory.
This is an attention primitive / key-value recall benchmark, NOT an end-to-end Transformer LM.
"""
from __future__ import annotations
import argparse, json, math, statistics, sys, time, os, platform, tracemalloc
from pathlib import Path
import torch
from torch.nn import functional as F

KEYS = 8192
VALUES = 64

def codes(n, dim, seed, device):
    gen = torch.Generator(device='cpu').manual_seed(seed)
    a = torch.randn(n,dim,generator=gen)
    z = torch.fft.rfft(a,dim=-1)
    return (z/z.abs().clamp_min(1e-6)).to(torch.complex64).to(device)

class Source:
    def __init__(self,seed,dim,device):
        self.device=device;self.dim=dim;self.f=dim//2+1
        self.K=codes(KEYS,dim,seed+101,device)
        self.V=codes(VALUES,dim,seed+102,device)
        w=torch.ones(self.f,device=device);w[1:-1]=2
        self.value_proj=(self.V.conj()*w[None,:]).T.contiguous()
        self.w=w
        self.val_real=torch.view_as_real(self.V).reshape(VALUES,-1)
    def episode(self,b,n,seed):
        gen=torch.Generator(device='cpu').manual_seed(seed)
        ids=torch.rand(b,KEYS,generator=gen).topk(n,dim=-1).indices
        vals=torch.randint(VALUES,(b,n),generator=gen)
        qi=torch.randint(n,(b,),generator=gen)
        q=ids.gather(1,qi[:,None]).squeeze(1)
        y=vals.gather(1,qi[:,None]).squeeze(1)
        return [x.to(self.device) for x in (ids,vals,q,y)]
    def logits(self,mem,q):
        return ((mem*self.K[q].conj())@self.value_proj).real.float()/self.dim

def raw_writer(src,ids,vals):
    return (src.K[ids]*src.V[vals]).sum(dim=1)

def online_writer(src,ids,vals, gains=.5, n_bands=8):
    b,n=ids.shape
    mem=torch.zeros(b,src.f,device=src.device,dtype=torch.complex64)
    if isinstance(gains, torch.Tensor):
        idx=torch.div(torch.arange(src.f,device=src.device)*n_bands,src.f,rounding_mode='floor').clamp(max=n_bands-1)
        gain=gains.to(src.device)[idx][None,:]
    else: gain=float(gains)
    for t in range(n):
        k=src.K[ids[:,t]];v=src.V[vals[:,t]]
        mem=mem+k*v
        score=src.logits(mem,ids[:,t])
        estimated=F.softmax(score*20,dim=-1).to(torch.complex64)@src.V
        mem=mem+gain*k*(v-estimated)
    return mem

def attention_read(src,ids,vals,q):
    # This is *scaled dot-product attention* with one head, same fixed codes,
    # not an ideal hash/dictionary oracle. Explicit K/V cache scales with n.
    kr=torch.view_as_real(src.K[ids]).flatten(-2)
    vr=torch.view_as_real(src.V[vals]).flatten(-2)
    qr=torch.view_as_real(src.K[q]).flatten(-2)[:,None,:]
    # baseline uses PyTorch's SDPA, which can use optimized fused kernels on GPUs.
    out=F.scaled_dot_product_attention(qr[:,None,:,:],kr[:,None,:,:],vr[:,None,:,:],dropout_p=0.0)
    out=out[:,0,0,:]
    return out@src.val_real.T

@torch.inference_mode()
def eval_case(src,n,samples,seed,batch,gains):
    totals={x:0 for x in ('spectral_raw','spectral_online_fixed','spectral_online_learned','attention_sdpa')}
    for off in range(0,samples,batch):
        ids,vals,q,y=src.episode(min(batch,samples-off),n,seed+off*173)
        outputs={
            'spectral_raw':src.logits(raw_writer(src,ids,vals),q),
            'spectral_online_fixed':src.logits(online_writer(src,ids,vals,.5),q),
            'spectral_online_learned':src.logits(online_writer(src,ids,vals,gains),q),
            'attention_sdpa':attention_read(src,ids,vals,q),
        }
        for name,logits in outputs.items():totals[name]+=int((logits.argmax(-1)==y).sum().item())
    return {k:totals[k]/samples for k in totals}

@torch.inference_mode()
def bench_case(src,n,seed,gains,reps):
    ids,vals,q,_=src.episode(1,n,seed)
    funcs={
      'spectral_raw':lambda:src.logits(raw_writer(src,ids,vals),q),
      'spectral_online_fixed':lambda:src.logits(online_writer(src,ids,vals,.5),q),
      'spectral_online_learned':lambda:src.logits(online_writer(src,ids,vals,gains),q),
      'attention_sdpa':lambda:attention_read(src,ids,vals,q),
    }
    warmup=2
    latency={}
    for name,fn in funcs.items():
        for _ in range(warmup):fn()
        if src.device.type=='cuda':torch.cuda.synchronize()
        times=[]
        for _ in range(reps):
            if src.device.type=='cuda':torch.cuda.synchronize()
            start=time.perf_counter();fn()
            if src.device.type=='cuda':torch.cuda.synchronize()
            times.append((time.perf_counter()-start)*1000)
        latency[name]=round(statistics.median(times),4)
    # Separate query-only latency once memory has been built; no writer loop.
    mem=online_writer(src,ids,vals,gains)
    k=torch.view_as_real(src.K[ids]).flatten(-2)
    v=torch.view_as_real(src.V[vals]).flatten(-2)
    qq=torch.view_as_real(src.K[q]).flatten(-2)[:,None,:]
    frozen={
      'spectral_query_only':lambda:src.logits(mem,q),
      'attention_query_only':lambda:F.scaled_dot_product_attention(qq[:,None],k[:,None],v[:,None],dropout_p=0.)
    }
    for name,fn in frozen.items():
        for _ in range(warmup):fn()
        if src.device.type=='cuda':torch.cuda.synchronize()
        times=[]
        for _ in range(reps):
            if src.device.type=='cuda':torch.cuda.synchronize()
            start=time.perf_counter();fn()
            if src.device.type=='cuda':torch.cuda.synchronize()
            times.append(1000*(time.perf_counter()-start))
        latency[name]=round(statistics.median(times),4)
    return latency

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    ap.add_argument('--dims',type=int,nargs='+',default=[512,2048])
    ap.add_argument('--lengths',type=int,nargs='+',default=[64,128,256,512,1024])
    ap.add_argument('--seeds',type=int,nargs='+',default=[61,62,63])
    ap.add_argument('--samples',type=int,default=192)
    ap.add_argument('--batch',type=int,default=32)
    ap.add_argument('--reps',type=int,default=9)
    ap.add_argument('--threads',type=int,default=4)
    ap.add_argument('--out',type=Path,default=Path('results.json'))
    a=ap.parse_args()
    torch.set_num_threads(a.threads)
    device=torch.device('cuda' if (a.device=='auto' and torch.cuda.is_available()) else ('cpu' if a.device=='auto' else a.device))
    if device.type=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    result={'environment':{'platform':platform.platform(),'torch':torch.__version__,'device':str(device),'cuda_available':torch.cuda.is_available(),'threads':a.threads},
      'description':'Scale-up associative recall with the current frequency-band online Writer versus standard scaled dot-product attention over identical fixed random codes. Not an end-to-end Transformer/LLM comparison.',
      'methodology':{'value_candidates':VALUES,'key_codebook_size':KEYS,'key_uniqueness_per_episode':True,'all_test_episodes_unseen':True,'attention_uses_full_kv':True,'spectral_memory_is_shared':True,'learned_writer_checkpoint':'earlier 70-step 8-band gain model for dim 512 only; for larger dims gains copied to proportional frequency bands'},
      'settings':{**vars(a),'out':str(a.out)},'results':[], 'latencies':[]}
    for dim in a.dims:
        for seed in a.seeds:
            src=Source(seed,dim,device)
            checkpoint=Path(__file__).parent/'writer_checkpoints'/f'learned_{seed}.pt'
            if checkpoint.exists():
                state=torch.load(checkpoint,map_location='cpu',weights_only=True)['model']
                gains=2*torch.sigmoid(state['gain_logits'])
            else:
                gains=torch.full((8,),.5)
            for n in a.lengths:
                acc=eval_case(src,n,a.samples,seed*200000+n*7,a.batch,gains)
                row={'dim':dim,'seed':seed,'pairs':n,'dynamic_spectral_bytes':(dim//2+1)*8,
                     'dynamic_attention_kv_bytes':n*2*(dim//2+1)*2*4,
                     'learned_gain_parameter_bytes':32, **acc}
                result['results'].append(row)
                print('EVAL',dim,seed,n,' '.join(f'{k}:{v:.3f}' for k,v in acc.items()),flush=True)
                if seed==a.seeds[0]:
                    lat=bench_case(src,n,seed*300000+n*3,gains,a.reps)
                    result['latencies'].append({'dim':dim,'pairs':n,'seed':seed,**lat})
                    print('BENCH',dim,n,lat,flush=True)
        a.out.parent.mkdir(parents=True,exist_ok=True)
        a.out.write_text(json.dumps(result,ensure_ascii=False,indent=2,default=str),encoding='utf8')
    # Aggregate means across independent seeds, and append for convenient plotting.
    agg=[]
    for dim in a.dims:
      for n in a.lengths:
        case=[r for r in result['results'] if r['dim']==dim and r['pairs']==n]
        if not case:continue
        row={'dim':dim,'pairs':n,'seeds':len(case),'spectral_state_bytes':case[0]['dynamic_spectral_bytes'],'attention_kv_bytes':case[0]['dynamic_attention_kv_bytes']}
        for kind in ('spectral_raw','spectral_online_fixed','spectral_online_learned','attention_sdpa'):
            row[kind]=round(statistics.mean(r[kind] for r in case),5)
        agg.append(row)
    result['summary']=agg
    a.out.write_text(json.dumps(result,ensure_ascii=False,indent=2,default=str),encoding='utf8')
    print('SAVED',a.out,flush=True)
if __name__=='__main__':main()
