"""GPU/CPU forward inference scaling and memory; no claim of language quality.
Run after training or independently; this is a random-weight runtime microbenchmark.
"""
import argparse,json,time,statistics,gc
from pathlib import Path
import torch
from spectral_model import Config,BurstLanguageModel
from bench import CrossBlockTransformer,measure

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--device',choices=['auto','cuda','cpu'],default='auto')
    p.add_argument('--contexts',type=int,nargs='+',default=[128,512,1024,2048,4096,8192]);p.add_argument('--batch',type=int,default=1)
    p.add_argument('--dim',type=int,default=48);p.add_argument('--depth',type=int,default=2)
    p.add_argument('--block',type=int,default=8);p.add_argument('--vocab',type=int,default=64)
    p.add_argument('--reps',type=int,default=20);p.add_argument('--threads',type=int,default=4)
    p.add_argument('--output',type=Path,default=Path('runs/gpu_sweep.json'))
    args=p.parse_args();torch.set_num_threads(args.threads)
    dev=torch.device('cuda' if (args.device=='auto' and torch.cuda.is_available()) else ('cpu' if args.device=='auto' else args.device))
    if dev.type=='cuda' and not torch.cuda.is_available():raise RuntimeError('No CUDA GPU detected')
    rows=[]
    for n in args.contexts:
        for name,model in [('spectral',BurstLanguageModel(Config(args.vocab,n,args.block,args.dim,args.depth,2))),('transformer',CrossBlockTransformer(args.vocab,n,args.block,args.dim,args.depth))]:
            try:
                model.to(dev);x=torch.randint(0,args.vocab,(args.batch,n),device=dev)
                rec=measure(model,dev,x,args.reps)
                rec.update({'model':name,'context':n,'batch':args.batch,'params':sum(p.numel() for p in model.parameters()),'status':'ok'})
            except (RuntimeError,MemoryError) as e:
                rec={'model':name,'context':n,'status':'error','error':str(e)[:450]}
            rows.append(rec);print(json.dumps(rec),flush=True)
            del model
            if dev.type=='cuda':torch.cuda.empty_cache()
            gc.collect()
    output={'device':str(dev),'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,'torch':torch.__version__,'notes':['Forward-only random model, no training or quality comparison','Full-prefix reprocessing, not autoregressive incremental decode','CUDA peak allocated bytes exclude CUDA context and allocator reserved bytes','Autoregressive causal SDPA with KV cache is a separate required reference'],'rows':rows}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(output,indent=2),encoding='utf-8')
if __name__=='__main__':main()
