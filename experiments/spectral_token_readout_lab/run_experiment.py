"""Controlled CPU/CUDA study of position-aware spectral block models.
Train/val use disjoint seed datasets; no target tokens in inputs. Fixed steps,
NOT equal parameter count or FLOPs. All 3 predict B tokens in parallel.
"""
import os,sys,json,argparse,random,time,math,statistics,platform
from pathlib import Path
import torch
from torch.nn import functional as F
from models import make_models, TransformerTokenRead

# Import baseline only for synthetic task construction. No pretrained weights.
sys.path.insert(0,str(Path(__file__).resolve().parent))
from old_baseline import make_dataset

def text_corpus(seed,lines):
    r=random.Random(seed)
    subj=['연구원','작업자','로봇','기사','개발자','학생','관리자']
    obj=['센서','카메라','모터','설비','모델','장비','서버','밸브']
    verb=['확인했다','수리했다','분석했다','설치했다','점검했다']
    place=['공장','연구소','실험실','작업장']
    return ''.join(f'{r.choice(subj)}가 {r.choice(place)}에서 {r.choice(obj)}를 {r.choice(verb)}. ' for _ in range(lines))

def get_task_data(task,context,block,vocab,ntrain,nval,seed):
    if task == 'marker_copy':
        def construct(count, sub_seed):
            g=torch.Generator().manual_seed(sub_seed)
            xx=torch.randint(2,vocab,(count,context),generator=g)
            yy=torch.empty(count,block,dtype=torch.long)
            for i in range(count):
                start=int(torch.randint(4,context-block-2,(1,),generator=g).item())
                xx[i,start]=1  # unique start marker, no other marker is present
                yy[i]=xx[i,start+1:start+block+1]
            return xx,yy
        return construct(ntrain,seed*77+13),construct(nval,seed*77+7913),vocab
    if task in ('repeat','retrieve'):
        tr=make_dataset(task,ntrain,context,block,vocab,seed*77+13)
        va=make_dataset(task,nval,context,block,vocab,seed*77+7913)
        return tr,va,vocab
    trtext=text_corpus(seed*77+13,6000);vatext=text_corpus(seed*77+7913,1500)
    chars=sorted(set(trtext+vatext)); ix={c:i for i,c in enumerate(chars)}
    xtr=torch.tensor([ix[c] for c in trtext]);xva=torch.tensor([ix[c] for c in vatext])
    def samples(a,count,s):
        g=torch.Generator().manual_seed(s)
        ids=torch.randint(len(a)-context-block,(count,),generator=g)
        z=a[ids[:,None]+torch.arange(context+block)[None]]
        return z[:,:context],z[:,context:]
    return samples(xtr,ntrain,seed+88),samples(xva,nval,seed+889),len(chars)

def eval_model(model,xs,ys,dev,batch=64):
    model.eval();loss=0.;hits=0;exact=0;count=0
    with torch.inference_mode():
        for start in range(0,len(xs),batch):
            x=xs[start:start+batch].to(dev);y=ys[start:start+batch].to(dev)
            p=model(x)
            loss+=F.cross_entropy(p.reshape(-1,p.size(-1)),y.reshape(-1),reduction='sum').item()
            hits+=(p.argmax(-1)==y).sum().item()
            exact+=(p.argmax(-1)==y).all(-1).sum().item()
            count+=y.numel()
    return {'val_nll':round(loss/count,4),'val_ppl':round(math.exp(min(loss/count,25)),3),'val_acc':round(hits/count,4),'val_block_exact':round(exact/len(xs),4)}

def bench(model,context,dev,batch,reps,vocab):
    model.eval();x=torch.randint(vocab,(batch,context),device=dev)
    with torch.inference_mode():
        for _ in range(4):model(x)
        if dev.type=='cuda':torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
        t=[]
        for _ in range(reps):
            if dev.type=='cuda':torch.cuda.synchronize()
            s=time.perf_counter();model(x)
            if dev.type=='cuda':torch.cuda.synchronize()
            t.append((time.perf_counter()-s)*1000)
        mem=torch.cuda.max_memory_allocated() if dev.type=='cuda' else None
    return {'inference_ms_median':round(statistics.median(t),3),'infer_cuda_peak_bytes':mem,'inference_batch':batch}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--task',choices=['repeat','retrieve','marker_copy','text'],default='repeat')
    ap.add_argument('--contexts',type=int,nargs='+',default=[128,512])
    ap.add_argument('--seeds',type=int,nargs='+',default=[42,43])
    ap.add_argument('--steps',type=int,default=400)
    ap.add_argument('--dim',type=int,default=64)
    ap.add_argument('--depth',type=int,default=2)
    ap.add_argument('--block',type=int,default=8)
    ap.add_argument('--vocab',type=int,default=64)
    ap.add_argument('--train',type=int,default=4096)
    ap.add_argument('--val',type=int,default=512)
    ap.add_argument('--batch',type=int,default=32)
    ap.add_argument('--lr',type=float,default=0.002)
    ap.add_argument('--threads',type=int,default=4)
    ap.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    ap.add_argument('--reps',type=int,default=12)
    ap.add_argument('--models',nargs='+',default=['vanilla_spectral','spectral_token_read','transformer_token_read','local_token_read'])
    ap.add_argument('--match-params',action='store_true',help='choose transformer width closest to spectral_token_read parameter count')
    ap.add_argument('--out',type=Path,default=Path('results'))
    ap.add_argument('--save',action='store_true')
    ap.add_argument('--bench-only',action='store_true')
    args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(args.threads)
    if args.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    dev=torch.device('cuda' if args.device=='auto' and torch.cuda.is_available() else ('cpu' if args.device=='auto' else args.device))
    rows=[]
    for ctx in args.contexts:
        for seed in args.seeds:
            torch.manual_seed(seed)
            (xtr,ytr),(xva,yva),vocab=get_task_data(args.task,ctx,args.block,args.vocab,args.train,args.val,seed)
            candidates=make_models(vocab,ctx,args.block,args.dim,args.depth)
            if args.match_params:
                target=sum(p.numel() for p in candidates['spectral_token_read'].parameters())
                d=min(range(24,257,4),key=lambda d:abs(sum(p.numel() for p in TransformerTokenRead(vocab,ctx,args.block,d,args.depth).parameters())-target))
                candidates['transformer_token_read']=TransformerTokenRead(vocab,ctx,args.block,d,args.depth)
            for name in args.models:
                torch.manual_seed(seed)
                model=candidates[name].to(dev)
                params=sum(p.numel() for p in model.parameters())
                peak=None;step_sec=0.;last_loss=None
                if not args.bench_only:
                    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=0.0)
                    gen=torch.Generator().manual_seed(seed+999)
                    t0=time.perf_counter()
                    if dev.type=='cuda':torch.cuda.reset_peak_memory_stats()
                    for i in range(args.steps):
                        idx=torch.randint(len(xtr),(args.batch,),generator=gen)
                        x=xtr[idx].to(dev); y=ytr[idx].to(dev)
                        model.train();p=model(x)
                        loss=F.cross_entropy(p.reshape(-1,p.size(-1)),y.reshape(-1))
                        opt.zero_grad(set_to_none=True);loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step()
                        last_loss=loss.item()
                    if dev.type=='cuda':torch.cuda.synchronize();peak=torch.cuda.max_memory_allocated()
                    step_sec=round(time.perf_counter()-t0,3)
                metrics={} if args.bench_only else eval_model(model,xva,yva,dev)
                metrics.update(bench(model,ctx,dev,1,args.reps,vocab))
                row={'task':args.task,'context':ctx,'seed':seed,'model':name,'params':params,'model_dim':candidates[name].emb.embedding_dim,'last_train_loss':round(last_loss,4) if last_loss is not None else None,'train_sec':step_sec,'peak_train_cuda_bytes':peak,**metrics}
                rows.append(row);print('RESULT '+json.dumps(row,ensure_ascii=False),flush=True)
                (args.out/f'{args.task}_results.json').write_text(json.dumps({'date':'2026-12-03','device':str(dev),'torch':torch.__version__,'args':{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},'rows':rows},ensure_ascii=False,indent=2))
                if args.save:torch.save({'state_dict':model.state_dict(),'config':vars(args),'model':name,'context':ctx,'seed':seed,'vocab':vocab},args.out/f'{name}_{args.task}_c{ctx}_s{seed}.pt')
    print('COMPLETE',len(rows),flush=True)

if __name__=='__main__':main()
