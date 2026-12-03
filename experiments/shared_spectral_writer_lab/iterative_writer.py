"""Adaptive frequency-domain memory writer with *feedback consolidation*.

This method can revisits the stored (key,value) pairs 4 times while the input
block is available. The final dynamic spectral memory remains 257 complex64
numbers (2056 bytes), but the input pairs and intermediate activations consume
additional transient memory. NOT an O(1)-memory streaming online writer.

Learned correction strength is a function of the number of stored pairs.
The fixed HRR baseline is evaluated on the same test episodes.
"""
from __future__ import annotations
import argparse, json, math, platform, statistics, time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from experiment import Episodes,read_logits,base_binding,FREQ

class SpectralFeedbackWriter(nn.Module):
    def __init__(self,passes=4,temp=60.):
        super().__init__()
        self.passes=passes
        self.temp=temp
        self.bias=nn.Parameter(torch.full((passes,),-0.4))
        self.slope=nn.Parameter(torch.full((passes,),-0.75))
    def forward(self,source,ids,vals):
        b,n=ids.shape
        keys=source.K[ids]
        v=source.V[vals]
        mem=(keys*v).sum(1)
        value_proj=(source.V.conj()*source.w[None,:]).T
        strength=torch.sigmoid(self.bias+self.slope*math.log2(n/64))
        for i in range(self.passes):
            read=(mem[:,None,:]*keys.conj())/math.sqrt(n)
            scores=(read@value_proj).real/source.w.sum()
            choices=F.softmax(self.temp*scores,dim=-1)
            estimated=choices.to(torch.complex64)@source.V
            # A query-conditioned write correction computed from memory readout.
            # Output remains same shape as original spectral memory.
            correction=(keys*(v-estimated)).sum(1)
            mem=mem+strength[i]*correction
        return mem, strength

@torch.no_grad()
def evaluate(source,model,n,samples,seed,split):
    source.rng=torch.Generator().manual_seed(seed)
    counts={'raw':0,'feedback':0}
    losses={'raw':0.,'feedback':0.}
    for offset in range(0,samples,32):
        b=min(32,samples-offset)
        ids,vals,q,y=source.sample(b,n,split)
        raw_mem=base_binding(source.K,source.V,ids,vals).sum(1)
        mem,_=model(source,ids,vals)
        logit={}
        for name,m in (('raw',raw_mem),('feedback',mem)):
            score,_=read_logits(m,source.K,source.V,source.w,q,n)
            logit[name]=20*score
        for name,t in logit.items():
            counts[name]+=int((t.argmax(-1)==y).sum())
            losses[name]+=float(F.cross_entropy(t,y,reduction='sum'))
    return {k:{'accuracy':counts[k]/samples,'nll':losses[k]/samples} for k in counts}


def run(seed,steps=180,batch=12,eval_samples=768,threads=4,device='cpu'):
    torch.set_num_threads(threads)
    torch.manual_seed(seed+993)
    src=Episodes(seed,device=device)
    model=SpectralFeedbackWriter().to(device)
    opt=torch.optim.Adam(model.parameters(),lr=.055)
    initial_rates={n:[round(float(x),4) for x in model(src, *src.sample(2,n)[:2])[1].detach()] for n in (64,128,256)}
    t0=time.perf_counter()
    for step in range(steps):
        n=(64,128,256)[step%3]
        ids,vals,q,y=src.sample(batch,n)
        opt.zero_grad(set_to_none=True)
        mem,_=model(src,ids,vals)
        logits,_=read_logits(mem,src.K,src.V,src.w,q,n)
        loss=F.cross_entropy(25*logits,y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),4)
        opt.step()
        if (step+1)%max(1,steps//4)==0:
            print(f'feedback seed={seed} step={step+1}/{steps} loss={float(loss):.3f}',flush=True)
    duration=round(time.perf_counter()-t0,3)
    model.eval()
    results={}
    for split in ('eval','unseen'):
        for n in (64,128,256):
            results[f'{split}_{n}']=evaluate(src,model,n,eval_samples,seed+500004+n+(9000 if split=='unseen' else 0),split)
    final_rates={n:[round(float(x),4) for x in torch.sigmoid(model.bias+model.slope*math.log2(n/64)).detach()] for n in (64,128,256)}
    ids,vals,q,y=src.sample(1,128)
    with torch.inference_mode():
        for i in range(6):model(src,ids,vals)
        t=[]
        for i in range(32):
            if device=='cuda':torch.cuda.synchronize()
            a=time.perf_counter();model(src,ids,vals)
            if device=='cuda':torch.cuda.synchronize()
            t.append((time.perf_counter()-a)*1000)
    return {'seed':seed,'train_time_seconds':duration,'steps':steps,'initial_rates':initial_rates,'trained_rates':final_rates,
            'dynamic_state_bytes':FREQ*8,'additional_trainable_parameters':sum(p.numel() for p in model.parameters()),
            'write_time_ms_batch1_128pairs':round(statistics.median(t),3),'results':results},model

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--seeds',type=int,nargs='+',default=[61,62,63])
    p.add_argument('--steps',type=int,default=180)
    p.add_argument('--batch',type=int,default=12)
    p.add_argument('--eval-samples',type=int,default=768)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    p.add_argument('--out',type=Path,default=Path('feedback_results.json'))
    a=p.parse_args()
    assert a.device!='cuda' or torch.cuda.is_available()
    runs=[]
    for seed in a.seeds:
        s,m=run(seed,a.steps,a.batch,a.eval_samples,a.threads,a.device)
        runs.append(s)
        for n in (64,128,256):
            r=s['results'][f'eval_{n}'];print(f'  {n} pairs: HRR={r["raw"]["accuracy"]*100:.2f}% feedback={r["feedback"]["accuracy"]*100:.2f}%',flush=True)
        if a.out.parent.exists():torch.save({'seed':seed,'model':m.cpu().state_dict()},a.out.parent/f'feedback_checkpoint_{seed}.pt')
    summary={}
    for split in ('eval','unseen'):
        for n in (64,128,256):
            tag=f'{split}_{n}';summary[tag]={k:{metric:round(statistics.mean(r['results'][tag][k][metric] for r in runs),6) for metric in ('accuracy','nll')} for k in ('raw','feedback')}
    result={'note':'Episodic offline consolidation. Input pairs must be kept for four passes, so overall working memory is NOT 2056 bytes. Test episodes contain newly randomized associations. Not a language model.',
            'config':vars(a)|{'out':str(a.out)},'device':a.device,'torch':torch.__version__,'runs':runs,'summary':summary}
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8')
    print('saved',a.out,flush=True)

if __name__=='__main__':main()
