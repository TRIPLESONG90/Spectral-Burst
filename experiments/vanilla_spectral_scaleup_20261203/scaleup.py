"""Scales the ORIGINAL vanilla Spectral Burst block predictor vs SDPA Transformer.
NO memory writer / HRR / spectral memory cache / read correction / head routing.
Trains on disjoint procedurally generated Korean structured text and retrieval task.
The block decoder predicts all positions at once; this is NOT an autoregressive LLM benchmark.
"""
import argparse, json, math, os, random, statistics, time, platform, gc
from pathlib import Path
import torch
from torch.nn import functional as F
from spectral_model import Config, BurstLanguageModel
from baseline_ref import CrossBlockTransformer, make_dataset

def corpus(seed, lines=10000):
    rng=random.Random(seed)
    who=['로봇','기술자','연구원','기사','관리자','분석가','학생','운전자','개발자','교수','검사원','작업자']
    where=['실험실','창고','연구소','용인공장','작업장','데이터센터','자동화라인','사무실','학습실','검사실']
    obj=['압력센서','로봇암','온도센서','서버','영상데이터','예측모델','모터','설비','기계','카메라','보고서','측정장치']
    act=['확인했다','분석했다','교체했다','검토했다','측정했다','수리했다','학습했다','점검했다','모니터링했다']
    tm=['오늘','어제','내일','오전에','오후에','다음주에','먼저','이후에']
    patterns=[
       lambda a,b,c,d,e:f'{a}는 {b}에서 {c}를 {e} {d}. ',
       lambda a,b,c,d,e:f'{e} {b}에서 {a}가 {c}를 {d}. ',
       lambda a,b,c,d,e:f'{c}를 {d} {a}는 {b}로 이동했다. ',
       lambda a,b,c,d,e:f'{b}의 {c}를 {a}가 {e} {d}. ',
    ]
    s=[]
    for i in range(lines):
        a,b,c,d,e = rng.choice(who),rng.choice(where),rng.choice(obj),rng.choice(act),rng.choice(tm)
        s.append(rng.choice(patterns)(a,b,c,d,e))
        if i%11==0:s.append('\n')
    return ''.join(s)

def get_text(train,val):
    chars=sorted(set(train+val))
    stoi={c:i for i,c in enumerate(chars)}
    return torch.tensor([stoi[c] for c in train],dtype=torch.long),torch.tensor([stoi[c] for c in val],dtype=torch.long),chars

def samp_text(ids,ctx,block,batch,generator,dev):
    ix=torch.randint(len(ids)-ctx-block-1,(batch,),generator=generator)
    z=ids[ix[:,None]+torch.arange(ctx+block)[None,:]]
    return z[:,:ctx].to(dev),z[:,ctx:].to(dev)

def get_models(vocab,ctx,block,dim,depth,refine):
    spectral=BurstLanguageModel(Config(vocab,ctx,block,dim,depth,refine))
    target=sum(p.numel() for p in spectral.parameters())
    candidates=range(32,321,8)
    # match parameter count, allow different width. All widths divisible by 4.
    best=min(candidates,key=lambda d:abs(sum(p.numel() for p in CrossBlockTransformer(vocab,ctx,block,d,depth).parameters())-target))
    transformer=CrossBlockTransformer(vocab,ctx,block,best,depth)
    return spectral, transformer, best

def perf(model,ctx,block,vocab,dev,repeats=12,batch=1):
    x=torch.randint(vocab,(batch,ctx),device=dev)
    model.eval()
    with torch.inference_mode():
        for _ in range(3):model(x)
        if dev.type=='cuda':torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
        times=[]
        for _ in range(repeats):
            if dev.type=='cuda':torch.cuda.synchronize()
            t0=time.perf_counter();model(x)
            if dev.type=='cuda':torch.cuda.synchronize()
            times.append((time.perf_counter()-t0)*1000)
        mem=torch.cuda.max_memory_allocated() if dev.type=='cuda' else None
    return {'median_ms':round(statistics.median(times),3),'min_ms':round(min(times),3),'max_ms':round(max(times),3),'cuda_peak_alloc_bytes':mem}

def run_text(args,ctx,dim,seed,steps):
    dev=torch.device(args.device)
    raw_train=corpus(seed+100,lines=args.lines)
    raw_val=corpus(seed+733,lines=max(2000,args.lines//5))
    tr,va,vocab=get_text(raw_train,raw_val)
    torch.manual_seed(seed)
    spec,trans,trdim=get_models(len(vocab),ctx,args.block,dim,args.depth,args.refine)
    models=[('spectral',spec),('transformer',trans)]
    results=[]
    valgen=torch.Generator().manual_seed(seed+999)
    val_batches=[samp_text(va,ctx,args.block,args.eval_batch,valgen,dev) for _ in range(args.eval_iters)]
    for name,model in models:
        torch.manual_seed(seed+20)
        model=model.to(dev)
        opt=torch.optim.AdamW(model.parameters(),lr=args.lr)
        gen=torch.Generator().manual_seed(seed+1234)
        losses=[]; t0=time.perf_counter();model.train()
        if dev.type=='cuda':torch.cuda.reset_peak_memory_stats()
        for it in range(steps):
            x,y=samp_text(tr,ctx,args.block,args.batch,gen,dev)
            logits=model(x)
            loss=F.cross_entropy(logits.flatten(0,1),y.flatten())
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step()
            losses.append(loss.item())
        if dev.type=='cuda':torch.cuda.synchronize()
        train_sec=time.perf_counter()-t0
        training_memory=torch.cuda.max_memory_allocated() if dev.type=='cuda' else None
        model.eval();vloss=0;count=0;correct=0;full=0
        with torch.inference_mode():
            for x,y in val_batches:
                logits=model(x); vl=F.cross_entropy(logits.flatten(0,1),y.flatten(),reduction='sum')
                vl_loss=float(vl.item());vloss+=vl_loss
                pred=logits.argmax(-1);correct+=(pred==y).sum().item();full+=(pred==y).all(-1).sum().item();count+=y.numel()
        benchmark=perf(model,ctx,args.block,len(vocab),dev,batch=1,repeats=args.reps)
        entry={'task':'text','context':ctx,'seed':seed,'model':name,'model_dim':dim if name=='spectral' else trdim,'params':sum(p.numel() for p in model.parameters()),'training_sec':round(train_sec,3),'train_loss_last20':round(statistics.mean(losses[-20:]),4),'val_nll':round(vloss/count,4),'val_ppl':round(math.exp(min(vloss/count,25)),4),'val_char_accuracy':round(correct/count,4),'val_block_exact':round(full/(args.eval_iters*args.eval_batch),4),'peak_train_cuda_bytes':training_memory,**benchmark}
        results.append(entry)
        if args.save:
            torch.save({'model':name,'state_dict':model.state_dict(),'vocab':vocab,'context':ctx,'dim':entry['model_dim'],'block':args.block,'depth':args.depth,'refine':args.refine},args.output/f'{name}_text_c{ctx}_d{dim}_seed{seed}.pt')
        print('TEXT',json.dumps(entry,ensure_ascii=False),flush=True)
        del opt,model;gc.collect()
        if dev.type=='cuda':torch.cuda.empty_cache()
    return results

def run_retrieval(args,ctx,dim,seed,steps):
    # Synthetic copy/retrieval probes; NOT a natural language benchmark.
    dev=torch.device(args.device);vocab=args.retrieve_vocab
    xtr,ytr=make_dataset(args.probe_task,args.retrieve_train,ctx,args.block,vocab,seed+60)
    xval,yval=make_dataset(args.probe_task,args.retrieve_val,ctx,args.block,vocab,seed+2060)
    torch.manual_seed(seed)
    spec,trans,trdim=get_models(vocab,ctx,args.block,dim,args.depth,args.refine)
    results=[]
    for name,model in [('spectral',spec),('transformer',trans)]:
        model=model.to(dev);opt=torch.optim.AdamW(model.parameters(),lr=args.lr)
        gen=torch.Generator().manual_seed(seed+333)
        start=time.perf_counter()
        for step in range(steps):
            model.train();idx=torch.randint(len(xtr),(args.batch,),generator=gen)
            x=xtr[idx].to(dev);y=ytr[idx].to(dev)
            logits=model(x);loss=F.cross_entropy(logits.flatten(0,1),y.flatten())
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step()
        if dev.type=='cuda':torch.cuda.synchronize()
        sec=time.perf_counter()-start
        model.eval();hits=0;count=0;vloss=0
        with torch.inference_mode():
            for a in range(0,len(xval),args.eval_batch):
                x=xval[a:a+args.eval_batch].to(dev);y=yval[a:a+args.eval_batch].to(dev)
                p=model(x);hits+=(p.argmax(-1)==y).sum().item();count+=y.numel()
                vloss+=float(F.cross_entropy(p.flatten(0,1),y.flatten(),reduction='sum'))
        entry={'task':args.probe_task,'context':ctx,'seed':seed,'model':name,'params':sum(p.numel() for p in model.parameters()),'training_sec':round(sec,2),'val_token_accuracy':round(hits/count,4),'val_ppl':round(math.exp(min(vloss/count,25)),3),'chance_accuracy':round(1/(vocab-2),4)}
        print('RETRIEVE',json.dumps(entry),flush=True);results.append(entry)
        del opt,model;gc.collect()
        if dev.type=='cuda':torch.cuda.empty_cache()
    return results

def sweep_inference(args,dim):
    device=torch.device(args.device);rows=[]
    for ctx in args.sweep:
        torch.manual_seed(90)
        sp,tr,trdim=get_models(args.bench_vocab,ctx,args.block,dim,args.depth,args.refine)
        for name,model in [('spectral',sp),('transformer',tr)]:
            try:
                model=model.to(device)
                r=perf(model,ctx,args.block,args.bench_vocab,device,repeats=6 if ctx>=2048 else args.reps)
                row={'context':ctx,'model':name,'params':sum(p.numel() for p in model.parameters()),'model_dim':dim if name=='spectral' else trdim,**r}
            except (RuntimeError,MemoryError) as e:row={'context':ctx,'model':name,'error':str(e)[:200]}
            print('SWEEP',json.dumps(row),flush=True);rows.append(row)
            del model;gc.collect()
            if device.type=='cuda':torch.cuda.empty_cache()
    return rows

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--contexts',type=int,nargs='+',default=[128,512])
    p.add_argument('--sweep',type=int,nargs='+',default=[128,512,1024,2048])
    p.add_argument('--width',type=int,default=128)
    p.add_argument('--depth',type=int,default=3)
    p.add_argument('--refine',type=int,default=2)
    p.add_argument('--block',type=int,default=8)
    p.add_argument('--lines',type=int,default=10000)
    p.add_argument('--batch',type=int,default=8)
    p.add_argument('--steps',type=int,default=200)
    p.add_argument('--lr',type=float,default=0.001)
    p.add_argument('--eval-iters',type=int,default=16)
    p.add_argument('--eval-batch',type=int,default=16)
    p.add_argument('--reps',type=int,default=12)
    p.add_argument('--seeds',type=int,nargs='+',default=[42])
    p.add_argument('--retrieval',action='store_true')
    p.add_argument('--skip-text',action='store_true',help='Run retrieval or speed sweep without retraining language model')
    p.add_argument('--probe-task',choices=['retrieve','repeat'],default='retrieve')
    p.add_argument('--retrieve-steps',type=int,default=150)
    p.add_argument('--retrieve-train',type=int,default=3000)
    p.add_argument('--retrieve-val',type=int,default=256)
    p.add_argument('--retrieve-vocab',type=int,default=128)
    p.add_argument('--bench-vocab',type=int,default=90)
    p.add_argument('--save',action='store_true')
    p.add_argument('--output',type=Path,default=Path('runs'))
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    if args.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    torch.set_num_threads(args.threads)
    allresults={'device':args.device,'torch':torch.__version__,'platform':platform.platform(),'args':{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},'text':[],'retrieval':[],'sweep':[],'notes':['Both models predict a fixed 8-character block in parallel given the full preceding context. No target leakage.','Transformer has encoder and decoder attention, uses PyTorch SDPA backend when supported. No KV cache.','A separate baseline with cached autoregressive token-by-token decoding is NOT measured.','Both train/validation streams sample from the same grammar but have different seeds. This is templated text, not real open-domain natural language.','Model parameters are approximately matched by varying Transformer width. Training steps matched, not FLOPs.','The original spectral implementation uses an FFT and IFFT per context layer. There is no persistent frequency-domain state.','CUDA peak memory is only reported when CUDA is available.']}
    def write(): (args.output/'results.json').write_text(json.dumps(allresults,ensure_ascii=False,indent=2),encoding='utf-8')
    for ctx in args.contexts:
        for seed in args.seeds:
            if not args.skip_text:
                allresults['text']+=run_text(args,ctx,args.width,seed,args.steps);write()
            if args.retrieval:
                allresults['retrieval']+=run_retrieval(args,ctx,args.width,seed,args.retrieve_steps);write()
    allresults['sweep']=sweep_inference(args,args.width);write()
    print('Done. Results:',args.output/'results.json',flush=True)
if __name__=='__main__':main()
