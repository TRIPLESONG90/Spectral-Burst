"""Inference-only context scaling: existing SpectralBurst vs TransformerBlock.
Random, UNTRAINED weights: measures execution latency, NOT language ability.
Each case runs in a separate child process to constrain memory and isolate crashes.
"""
import argparse, json, math, os, statistics, subprocess, sys, time, platform, resource
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'spectral_burst_benchmark'))
sys.path.insert(0,str(ROOT/'spectral_burst_language'))
import torch
from model import Config,BurstLanguageModel
from benchmark import TransformerBlock

def child(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(42)
    if args.model=='spectral':
        model=BurstLanguageModel(Config(vocab_size=args.vocab,context=args.context,block=args.block,dim=args.dim,depth=args.depth,refine=args.refine))
    else:
        model=TransformerBlock(args.vocab,args.context,args.block,dim=args.dim,depth=args.depth)
    model.eval()
    x=torch.randint(0,args.vocab,(args.batch,args.context),dtype=torch.long)
    times=[]
    with torch.inference_mode():
        for _ in range(args.warmup):model(x)
        for _ in range(args.reps):
            start=time.perf_counter()
            output=model(x)
            times.append((time.perf_counter()-start)*1000)
    result={'model':args.model,'context':args.context,'batch':args.batch,'median_ms':statistics.median(times),'mean_ms':statistics.mean(times),'min_ms':min(times),'max_ms':max(times),'params':sum(p.numel() for p in model.parameters()),'rss_mb':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,'output_shape':list(output.shape),'samples_ms':times}
    print(json.dumps(result))

def parent(args):
    report={'environment':{'torch':torch.__version__,'platform':platform.platform(),'device':'cpu','threads':args.threads,'ram_cap_cgroup_bytes':Path('/sys/fs/cgroup/memory.max').read_text().strip() if Path('/sys/fs/cgroup/memory.max').exists() else None},'methodology':{'model_source':'spectral_burst_language/model.py; spectral_burst_benchmark/benchmark.py','weights':'random initialized, untrained; no quality conclusion','comparison':'forward of given fixed input context -> 8 outputs; NOT autoregressive decode','same_dim':args.dim,'depth':args.depth,'refine':args.refine,'vocab':args.vocab,'batch':args.batch,'warmup':args.warmup,'reps':args.reps,'timeout_sec_per_case':args.timeout},'results':[]}
    for n in args.lengths:
        for model in ['spectral','transformer']:
            cmd=[sys.executable,str(Path(__file__).resolve()),'--child','--model',model,'--context',str(n),'--block',str(args.block),'--dim',str(args.dim),'--depth',str(args.depth),'--refine',str(args.refine),'--vocab',str(args.vocab),'--threads',str(args.threads),'--reps',str(args.reps if n<=1024 else 4),'--warmup',str(args.warmup if n<=1024 else 1),'--batch',str(args.batch)]
            t=time.perf_counter()
            try:
                proc=subprocess.run(cmd,capture_output=True,text=True,timeout=args.timeout)
                if proc.returncode==0:
                    row=json.loads(proc.stdout.strip().splitlines()[-1]);row['status']='ok'
                else:
                    row={'context':n,'model':model,'status':'failed','returncode':proc.returncode,'error':proc.stderr[-1200:]}
            except subprocess.TimeoutExpired:
                row={'context':n,'model':model,'status':'timeout'}
            row['wall_seconds']=round(time.perf_counter()-t,2)
            report['results'].append(row)
            print(f"{model:12} N={n:5} {row.get('median_ms','NA')} ms | {row['status']} | maxRSS={row.get('rss_mb','NA')}",flush=True)
            Path(args.output).write_text(json.dumps(report,indent=2),encoding='utf-8')
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--child',action='store_true')
    p.add_argument('--model',choices=['spectral','transformer'])
    p.add_argument('--context',type=int,default=128)
    p.add_argument('--lengths',type=int,nargs='+',default=[128,512,1024,4096,8192])
    p.add_argument('--block',type=int,default=8)
    p.add_argument('--dim',type=int,default=32)
    p.add_argument('--depth',type=int,default=2)
    p.add_argument('--refine',type=int,default=2)
    p.add_argument('--vocab',type=int,default=128)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--batch',type=int,default=1)
    p.add_argument('--reps',type=int,default=12)
    p.add_argument('--warmup',type=int,default=3)
    p.add_argument('--timeout',type=int,default=90)
    p.add_argument('--output',type=Path,default=Path(__file__).parent/'results.json')
    a=p.parse_args()
    child(a) if a.child else parent(a)
