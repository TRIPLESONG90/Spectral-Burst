"""Readout-only CPU/CUDA latency benchmark; NOT a language model benchmark.
Usage: python gpu_benchmark.py --device cuda  # on the user's RTX 3090
"""
import argparse, json, statistics, time
from pathlib import Path
import torch
from experiment import EpisodeSource, ResidualSingle, ResidualShared8
from spectral_correction import SpectralSingle, SpectralShared8,spectral_projection

@torch.inference_mode()
def bench(f,device,warmup=40,repeat=120):
    for _ in range(warmup):f()
    if device.type=='cuda':
        torch.cuda.synchronize()
        starts=[torch.cuda.Event(enable_timing=True) for _ in range(repeat)]
        ends=[torch.cuda.Event(enable_timing=True) for _ in range(repeat)]
        for st,en in zip(starts,ends):
            st.record(); f();en.record()
        torch.cuda.synchronize()
        vals=[a.elapsed_time(b) for a,b in zip(starts,ends)]
    else:
        vals=[]
        for _ in range(repeat):
            t=time.perf_counter();f();vals.append((time.perf_counter()-t)*1000)
    return round(statistics.median(vals),5)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    p.add_argument('--repeat',type=int,default=120)
    p.add_argument('--output',default='gpu_bench_results.json')
    a=p.parse_args()
    device=torch.device('cuda' if (a.device=='auto' and torch.cuda.is_available()) or a.device=='cuda' else 'cpu')
    if device.type=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but not available. Install CUDA-enabled PyTorch on RTX 3090.')
    src=EpisodeSource(seed=71)
    P=spectral_projection(src).to(device)
    models={
       'original_hrr':None,
       'logit_single':ResidualSingle().to(device).eval(),
       'logit_shared8':ResidualShared8().to(device).eval(),
       'spectral_single':SpectralSingle().to(device).eval(),
       'spectral_shared8':SpectralShared8().to(device).eval(),
    }
    results={}
    for b in (1,32,128):
        x,q,_,_=src.batch(b,128)
        x=x.to(device);q=q.to(device)
        def run(model_name):
            if model_name=='original_hrr':return x@P
            m=models[model_name]
            if model_name.startswith('logit_'):return 20*(x@P)+m(x,q)
            return 20*((x+m(x,q))@P)
        results[b]={name:bench(lambda name=name:run(name),device,repeat=a.repeat) for name in models}
        print(f'batch={b}',results[b],flush=True)
    out={'device':str(device),'torch':torch.__version__,'gpu_name':torch.cuda.get_device_name() if device.type=='cuda' else None,
         'units':'milliseconds per readout forward (not full LLM or memory build)',
         'random_initialized_models':True,'batch_latencies':results}
    Path(a.output).write_text(json.dumps(out,indent=2))
    print('wrote',a.output)
if __name__=='__main__':main()
