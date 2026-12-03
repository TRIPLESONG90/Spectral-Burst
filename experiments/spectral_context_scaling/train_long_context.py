"""Trained context-length study of SpectralBurst vs full-attention TransformerBlock.
Synthetic Korean templated text. Data are disjoint generated streams and the task is
conditional parallel 8-character block prediction, NOT standard autoregressive LM.
"""
import argparse, json, math, random, sys, time, statistics, gc, platform
from pathlib import Path
import torch
from torch.nn import functional as F
BASE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE/'spectral_burst_language'))
sys.path.insert(0,str(BASE/'spectral_burst_benchmark'))
from model import Config,BurstLanguageModel
from benchmark import TransformerBlock

def textstream(seed, num=2200):
    rng=random.Random(seed)
    actors=['연구원','기술자','학생','교사','개발자','관리자','분석가','로봇']
    objects=['모델','데이터','센서','문서','코드','영상','설비','신호']
    actions=['분석한다','검토한다','학습한다','기록한다','확인한다','개선한다','처리한다','전송한다']
    places=['실험실','공장','교실','연구소','사무실']
    mods=['오늘','내일','매일','가끔','지금','먼저']
    return ''.join(f'{rng.choice(actors)}은 {rng.choice(places)}에서 {rng.choice(objects)}을 {rng.choice(mods)} {rng.choice(actions)}.\n' for _ in range(num))

def sample(ids, context, block, batch, rng):
    positions=torch.randint(0,len(ids)-context-block,(batch,),generator=rng)
    idx=positions[:,None]+torch.arange(context+block)[None,:]
    arr=ids[idx]
    return arr[:,:context],arr[:,context:]

def run(n,method,steps,batch,dim,depth,refine,train,val,vocab,seed,threads):
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    if method=='spectral':
        model=BurstLanguageModel(Config(vocab,n,8,dim,depth,refine))
    else: model=TransformerBlock(vocab,n,8,dim,depth)
    opt=torch.optim.AdamW(model.parameters(),lr=0.002)
    generator=torch.Generator().manual_seed(seed+123)
    t0=time.perf_counter();losses=[]
    model.train()
    for i in range(steps):
        x,y=sample(train,n,8,batch,generator)
        logits=model(x)
        loss=F.cross_entropy(logits.reshape(-1,vocab),y.reshape(-1))
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step()
        losses.append(loss.item())
    train_sec=time.perf_counter()-t0
    model.eval();v_loss=0;v_correct=0;v_exact=0;v_count=0;predictions=[]
    with torch.inference_mode():
        for i in range(0,128,8):
            x,y=sample(val,n,8,8,generator)
            logits=model(x); v_loss+=F.cross_entropy(logits.flatten(0,1),y.flatten(),reduction='sum').item()
            p=logits.argmax(-1)
            v_correct+=(p==y).sum().item();v_exact+=(p==y).all(-1).sum().item();v_count+=y.numel()
            if i==0: predictions=[{'target':y[j].tolist(),'pred':p[j].tolist()} for j in range(2)]
        x,_=sample(val,n,8,1,generator)
        for _ in range(3):model(x)
        times=[]
        for _ in range(12 if n<=1024 else 4):
            t=time.perf_counter();model(x);times.append((time.perf_counter()-t)*1000)
    return {'context':n,'model':method,'parameters':sum(p.numel() for p in model.parameters()),'steps':steps,'batch':batch,'train_seconds':round(train_sec,2),'last_train_loss':round(statistics.mean(losses[-min(10,len(losses)):]),4),'val_ppl':round(math.exp(v_loss/v_count),4),'val_token_acc':round(v_correct/v_count,4),'val_block_acc':round(v_exact/128,4),'inference_median_ms':round(statistics.median(times),3),'predictions':predictions}

def main():
    p=argparse.ArgumentParser();p.add_argument('--contexts',type=int,nargs='+',default=[128,512,1024]);p.add_argument('--steps',type=int,default=60);p.add_argument('--threads',type=int,default=4);p.add_argument('--dim',type=int,default=32);p.add_argument('--depth',type=int,default=2);p.add_argument('--refine',type=int,default=2);p.add_argument('--batch',type=int,default=8);p.add_argument('--output',type=Path,default=Path(__file__).parent/'trained_results.json');args=p.parse_args()
    a,b=textstream(17),textstream(733)
    chars=sorted(set(a+b));stoi={ch:i for i,ch in enumerate(chars)}
    train=torch.tensor([stoi[ch] for ch in a]);val=torch.tensor([stoi[ch] for ch in b]);results=[]
    for n in args.contexts:
        for model in ('spectral','transformer'):
            try:
                result=run(n,model,args.steps,args.batch,args.dim,args.depth,args.refine,train,val,len(chars),42,args.threads)
                print(json.dumps(result,ensure_ascii=False),flush=True)
            except Exception as e:
                result={'context':n,'model':model,'error':str(e)};print(result,flush=True)
            results.append(result)
            args.output.write_text(json.dumps({'environment':{'torch':torch.__version__,'device':'cpu','threads':args.threads,'platform':platform.platform()},'dataset':'Synthetic disjoint seeded Korean sentence streams; same templates, NOT open-domain natural language','notes':['Full context is visible, but target next block hidden for both models','TransformerBlock has no causal encoder mask; this is valid for conditional future block prediction, not causal LM training','Latency includes trained-model full-context forward only','Small model; test of architecture not competitive LLM'],'results':results},ensure_ascii=False,indent=2))
            gc.collect()
if __name__=='__main__': main()
