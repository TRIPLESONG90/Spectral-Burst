"""Train eight spectral-band write-correction gains with full BPTT.

This is a genuinely sequential one-pass writer (only the current pair and one
shared 257-complex-number state) with 8 learnable scalar gains. The gains are
shared across time and episodes; at inference no previous samples are revisited.
The 8 float32 parameters are counted separately from the dynamic memory.
"""
import argparse,json, math, statistics,time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from experiment import Episodes, FREQ, logits, make_memories

class OnlineBandWriter(nn.Module):
    def __init__(self, heads=8):
        super().__init__()
        self.gain_logits=nn.Parameter(torch.full((heads,),math.log(1/3)))
        band=torch.div(torch.arange(FREQ)*heads,FREQ,rounding_mode='floor').clamp(max=heads-1)
        self.register_buffer('band',band,persistent=False)
    def gains(self):return 2*torch.sigmoid(self.gain_logits)[self.band]
    def forward(self,src,ids,vals):
        batch,n=ids.shape
        m=torch.zeros((batch,FREQ),dtype=torch.complex64,device=ids.device)
        gains=self.gains()[None,:]
        for t in range(n):
            k=src.K[ids[:,t]]
            v=src.V[vals[:,t]]
            m=m+k*v
            scores=logits(m,k,src)
            guess=F.softmax(scores*20,dim=-1).to(torch.complex64)@src.V
            m=m+gains*k*(v-guess)
        return m

@torch.no_grad()
def evaluate(src,model,n,samples,seed,split,batch=32):
    src.generator=torch.Generator().manual_seed(seed)
    correct={'baseline':0,'fixed_soft':0,'learned_8band':0}
    for offset in range(0,samples,batch):
        ids,vals,q,y=src.sample(min(batch,samples-offset),n,split)
        mm=make_memories(src,ids,vals,methods=('raw','online_soft'),eta=.5)
        mm['learned_8band']=model(src,ids,vals)
        mm['baseline']=mm.pop('raw');mm['fixed_soft']=mm.pop('online_soft')
        for name,m in mm.items():
            pred=logits(m,src.K[q],src).argmax(-1)
            correct[name]+=int((pred==y).sum().item())
    return {k:round(v/samples,6) for k,v in correct.items()}

def train(seed,steps,batch,device='cpu',lr=.035):
    torch.manual_seed(seed+12345)
    src=Episodes(seed,device)
    model=OnlineBandWriter().to(device)
    optimizer=torch.optim.Adam(model.parameters(),lr=lr)
    t0=time.perf_counter()
    for step in range(steps):
        n=64 if step%2==0 else 128
        # Independent episodes on every step; no fixed examples to memorize.
        ids,vals,q,y=src.sample(batch,n,'train')
        optimizer.zero_grad(set_to_none=True)
        m=model(src,ids,vals)
        score=logits(m,src.K[q],src)*20/math.sqrt(n)
        loss=F.cross_entropy(score,y)+0.015*((model.gains()-.5)**2).mean()
        loss.backward()
        optimizer.step()
        if (step+1)%max(1,steps//4)==0:
            print('seed',seed,'step',step+1,'loss',round(loss.item(),4),'gains', [round(x,3) for x in (2*torch.sigmoid(model.gain_logits)).detach().tolist()],flush=True)
    return src,model,round(time.perf_counter()-t0,2)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--seeds',nargs='+',type=int,default=[61,62,63])
    p.add_argument('--steps',type=int,default=60)
    p.add_argument('--batch',type=int,default=8)
    p.add_argument('--eval-samples',type=int,default=384)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--out',type=Path,default=Path('learned.json'))
    a=p.parse_args()
    torch.set_num_threads(a.threads)
    runs=[]
    for seed in a.seeds:
        src,model,duration=train(seed,a.steps,a.batch,a.device)
        model.eval()
        results={}
        for split in ['eval','unseen']:
            for n in [64,128,256]:
                results[f'{split}_{n}']=evaluate(src,model,n,a.eval_samples,900001+seed+n+(10000 if split=='unseen' else 0),split)
                print('eval',seed,split,n,results[f'{split}_{n}'],flush=True)
        weights=[round(float(x),5) for x in (2*torch.sigmoid(model.gain_logits)).detach().cpu()]
        runs.append({'seed':seed,'seconds':duration,'learned_band_gains':weights,'results':results})
        torch.save({'seed':seed,'model':model.cpu().state_dict()},a.out.parent/f'learned_{seed}.pt')
    summary={}
    for split in ['eval','unseen']:
        for n in [64,128,256]:
            tag=f'{split}_{n}'
            summary[tag]={name:round(statistics.mean(r['results'][tag][name] for r in runs),6) for name in ['baseline','fixed_soft','learned_8band']}
    o={'description':'8 learnable spectral-band gain parameters in online single-pass writer; toy associative memory, not LLM','config':vars(a)|{'out':str(a.out)},'learned_params':8,'learned_extra_bytes_fp32':32,'shared_memory_bytes':FREQ*8,'runs':runs,'summary':summary}
    a.out.write_text(json.dumps(o,indent=2,ensure_ascii=False),encoding='utf-8')
    print('saved',a.out,flush=True)

if __name__=='__main__':main()
