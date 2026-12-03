"""Forward-only timing; NOT end-to-end LLM autoregressive throughput."""
import argparse,json,platform,statistics,torch
from pathlib import Path
from models import make_models,TransformerTokenRead
from run_experiment import bench

def main():
    a=argparse.ArgumentParser()
    a.add_argument('--contexts',type=int,nargs='+',default=[128,512,1024,2048])
    a.add_argument('--dim',type=int,default=64)
    a.add_argument('--depth',type=int,default=2)
    a.add_argument('--vocab',type=int,default=64)
    a.add_argument('--block',type=int,default=8)
    a.add_argument('--device',choices=['cpu','cuda','auto'],default='auto')
    a.add_argument('--threads',type=int,default=4)
    a.add_argument('--reps',type=int,default=9)
    a.add_argument('--output',default='sweep_results.json')
    args=a.parse_args();torch.set_num_threads(args.threads)
    dev=torch.device('cuda' if args.device=='auto' and torch.cuda.is_available() else ('cpu' if args.device=='auto' else args.device))
    if dev.type=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA not available')
    rows=[]
    for n in args.contexts:
        torch.manual_seed(42)
        models=make_models(args.vocab,n,args.block,args.dim,args.depth)
        target=sum(p.numel() for p in models['spectral_token_read'].parameters())
        d=min(range(24,257,4),key=lambda dim:abs(sum(p.numel() for p in TransformerTokenRead(args.vocab,n,args.block,dim,args.depth).parameters())-target))
        models['transformer_token_read']=TransformerTokenRead(args.vocab,n,args.block,d,args.depth)
        for name, model in models.items():
            try:
                model=model.to(dev)
                stats=bench(model,n,dev,1,args.reps,args.vocab)
                row={'context':n,'model':name,'params':sum(p.numel() for p in model.parameters()),**stats}
            except (RuntimeError,MemoryError) as e:
                row={'context':n,'model':name,'error':str(e)[:250]}
            print(json.dumps(row),flush=True)
            rows.append(row)
    Path(args.output).write_text(json.dumps({'torch':torch.__version__,'device':str(dev),'platform':platform.platform(),'rows':rows},indent=2),encoding='utf-8')

if __name__=='__main__':main()
