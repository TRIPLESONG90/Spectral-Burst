"""Conservative budget comparison: router parameters + dynamic spectral state <= 1-head state."""
from __future__ import annotations
import argparse,json,platform
from pathlib import Path
import torch
from experiment import Lookup,quality,train,fixed_routes

def run(args):
 torch.set_num_threads(min(args.threads,torch.get_num_threads()))
 rows=[]
 for condition in args.conditions:
  weights=torch.ones(args.keys)
  if condition=='skew':weights[:args.keys//8]=12.
  for h,dim in [(1,512),(4,432),(8,352)]:
   if h not in args.heads:continue
   for seed in args.seeds:
    model=Lookup(h,dim,args.keys,args.values,seed=seed)
    params=sum(p.numel()*p.element_size() for p in model.router.parameters()) if model.router else 0
    total=model.dyn_bytes+params
    assert total<=Lookup(1,512,args.keys,args.values,seed=seed).dyn_bytes
    rand,balance=fixed_routes(model,weights.numpy(),seed+100)
    history=train(model,weights,128,args.steps,seed+66,lr=args.lr,batch=args.batch,alpha=args.balance)
    for n in args.pairs:
     for name,mode,route in [('random','fixed',rand),('freq_balance','fixed',balance),('learned','learned',None)]:
      q=quality(model,mode,route,weights,n,seed+700+n,args.eval_episodes,args.eval_batch)
      row={'condition':condition,'heads':h,'spectral_real_dims':dim,'pairs':n,'seed':seed,'method':name,
           'accuracy':round(q['accuracy'],6),'dynamic_spectral_bytes':model.dyn_bytes,
           'router_parameter_bytes':params,'combined_bytes':total}
      rows.append(row)
      print(f'{condition} H{h} D{dim} N{n} {name:12s}: {100*q["accuracy"]:.2f}% budget={total} B',flush=True)
 result={'config':vars(args),'rows':rows,'environment':{'torch':torch.__version__,'platform':platform.platform()},
         'notes':['Conservative budget includes router learnable weights, plus spectral dynamic memory, but not static codebooks; codebook sizes differ with dimensions.',
                  'All models use a fixed memory footprint independent of episode pair count.',
                  'Synthetic associative memory task; same key identifiers are in training and evaluation but key-value assignments are randomly resampled.',
                  'No guarantee of performance on text and no CUDA benchmark.']}
 Path(args.output).write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8')
 return result
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('--keys',type=int,default=512);p.add_argument('--values',type=int,default=64)
 p.add_argument('--conditions',nargs='+',default=['uniform','skew'])
 p.add_argument('--heads',type=int,nargs='+',default=[1,4,8])
 p.add_argument('--seeds',type=int,nargs='+',default=[71,72,73])
 p.add_argument('--pairs',type=int,nargs='+',default=[128,256])
 p.add_argument('--steps',type=int,default=300)
 p.add_argument('--batch',type=int,default=24);p.add_argument('--eval-episodes',type=int,default=2048)
 p.add_argument('--eval-batch',type=int,default=64);p.add_argument('--threads',type=int,default=4)
 p.add_argument('--lr',type=float,default=.025);p.add_argument('--balance',type=float,default=.1)
 p.add_argument('--output',default='strict_budget_results.json')
 run(p.parse_args())
