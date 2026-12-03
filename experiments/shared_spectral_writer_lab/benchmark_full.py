"""CPU/GPU end-to-end episodic write + one lookup latency, batch 1.
This measures episodic associative memory, NOT text generation TPS.
"""
import argparse,json,statistics,time
from pathlib import Path
import torch
from experiment import Episodes,read_logits,base_binding
from iterative_writer import SpectralFeedbackWriter

def benchmark(device='cpu',seed=61,n=128,rep=120):
    torch.set_num_threads(4)
    src=Episodes(seed,device)
    src.rng=torch.Generator().manual_seed(seed+192)
    ids,vs,q,_=src.sample(1,n)
    init=SpectralFeedbackWriter().to(device).eval()
    trained=SpectralFeedbackWriter().to(device).eval()
    saved=torch.load(Path(__file__).parent/f'feedback_checkpoint_{seed}.pt',map_location=device,weights_only=True)
    trained.load_state_dict(saved['model'])
    def base():return read_logits(base_binding(src.K,src.V,ids,vs).sum(1),src.K,src.V,src.w,q,n)[0]
    def calc(model):return read_logits(model(src,ids,vs)[0],src.K,src.V,src.w,q,n)[0]
    names={'raw':base,'fixed_feedback':lambda:calc(init),'learned_feedback':lambda:calc(trained)}
    ret={}
    with torch.inference_mode():
        for name,f in names.items():
            for _ in range(20):f()
            timing=[]
            for _ in range(rep):
                if device=='cuda':torch.cuda.synchronize()
                t=time.perf_counter();f()
                if device=='cuda':torch.cuda.synchronize()
                timing.append((time.perf_counter()-t)*1000)
            ret[name]={'median_ms':round(statistics.median(timing),4),'mean_ms':round(statistics.mean(timing),4)}
    return {'hardware':torch.cuda.get_device_name(0) if device=='cuda' else 'CPU','device':device,'batch':1,'pairs':n,'num_repeats':rep,'timing':ret}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--device',choices=['cpu','cuda'],default='cpu');p.add_argument('--out',default='latency_cpu.json');a=p.parse_args()
    v=benchmark(a.device)
    Path(a.out).write_text(json.dumps(v,indent=2,ensure_ascii=False))
    print(json.dumps(v,indent=2,ensure_ascii=False))
