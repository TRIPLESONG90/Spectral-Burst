from __future__ import annotations
import argparse, json, math, os, platform, statistics, time
from pathlib import Path
import torch
from torch.nn import functional as F
from spectral_memory import EpisodicSpectralMemory, SpectralCorrector


def configure(threads=4):torch.set_num_threads(threads)

def train(memory,device,steps,batch,lr,seed):
    model=SpectralCorrector(memory).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=0)
    rng=torch.Generator().manual_seed(seed)
    t0=time.perf_counter();losses=[]
    for step in range(steps):
        n=[64,128,256][step%3]
        stress=(step%2==0)
        inp,y=memory.make_episode(batch,n,rng,stress=stress)
        stages,_=model(inp,return_stages=True)
        # Compare filtered and recurrent stages; penalize uncalibrated certainty.
        loss=F.cross_entropy(stages[1],y)+0.35*F.cross_entropy(stages[-1],y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),2)
        optimizer.step()
        losses.append(float(loss.detach()))
        if (step+1)%max(1,steps//5)==0:
            print(f'train {step+1}/{steps} loss={statistics.mean(losses[-max(1,steps//5):]):.3f}',flush=True)
    print(f'train completed {time.perf_counter()-t0:.1f}s',flush=True)
    return model,{'train_seconds':time.perf_counter()-t0,'initial_loss':statistics.mean(losses[:min(20,len(losses))]),'final_loss':statistics.mean(losses[-min(20,len(losses)):])}

@torch.inference_mode()
def evaluate(memory,model,counts=(64,128,256),episodes=2048,seed=999,batch=128,noise_sigma=20.0):
    rng=torch.Generator().manual_seed(seed)
    model.eval();rows=[]
    untrained=SpectralCorrector(memory).to(memory.device).eval()
    for noise in [False,True]:
      for n in counts:
        totals=[0]*9;hits=[0]*9;time_model=[];time_plain=[];time_attention=[]
        for start in range(0,episodes,batch):
            r,y,pairs=memory.make_episode(min(batch,episodes-start),n,rng,stress=noise,noise_sigma=noise_sigma,return_pairs=True)
            startt=time.perf_counter();baseline=memory.score(r);time_plain.append(time.perf_counter()-startt)
            # Oracle notch filter knows noisy band but not per-episode assignments.
            notch=(~memory.noisy_bins).float()[None,:]*memory.parseval_weights[None,:]
            if noise:
                oracle=memory.score(r,weight=notch.expand(r.shape[0],-1))
            else:
                oracle=baseline
            startt=time.perf_counter();stages,_=model(r,return_stages=True);time_model.append(time.perf_counter()-startt)
            aonly=model(r,use_phase=False)
            ponly=model(r,use_amplitude=False)
            init=untrained(r)
            startt=time.perf_counter();attn=memory.attention_retrieve(pairs);time_attention.append(time.perf_counter()-startt)
            predictions=[baseline.argmax(-1),stages[1].argmax(-1),stages[2].argmax(-1),stages[3].argmax(-1),oracle.argmax(-1),attn,init.argmax(-1),aonly.argmax(-1),ponly.argmax(-1)]
            for j,p in enumerate(predictions):
                hits[j]+=int((p==y).sum().item());totals[j]+=y.numel()
        row={'pairs':n,'stress':noise,'episodes':episodes,'chance':1/memory.value_vocab,'raw_accuracy':hits[0]/totals[0],
             'corrected_accuracy':hits[1]/totals[1],'cleanup1_accuracy':hits[2]/totals[2],
             'cleanup2_accuracy':hits[3]/totals[3],'notch_oracle_accuracy':hits[4]/totals[4],
             'uncompressed_attention_accuracy':hits[5]/totals[5],
             'untrained_correction_accuracy':hits[6]/totals[6],
             'amplitude_only_accuracy':hits[7]/totals[7],
             'phase_only_accuracy':hits[8]/totals[8],
             'raw_time_ms_per_batch':1000*statistics.median(time_plain),
             'corrected_time_ms_per_batch':1000*statistics.median(time_model),
             'uncompressed_attention_time_ms_per_batch':1000*statistics.median(time_attention)}
        print('eval',json.dumps(row,ensure_ascii=False),flush=True);rows.append(row)
    return rows

@torch.inference_mode()
def generalization_vs_noise(memory,model,noiselevels=(0,10,20,30,40),n=128,episodes=512,seed=988):
    rng=torch.Generator().manual_seed(seed)
    out=[]
    for noise in noiselevels:
        corr=plain=0
        for i in range(0,episodes,128):
            r,y=memory.make_episode(min(128,episodes-i),n,rng,stress=noise>0,noise_sigma=noise)
            plain+=int((memory.score(r).argmax(-1)==y).sum())
            corr+=int((model(r).argmax(-1)==y).sum())
        out.append({'noise_sigma':noise,'raw_acc':plain/episodes,'corrected_acc':corr/episodes})
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--device',default='auto',choices=['auto','cpu','cuda'])
    p.add_argument('--steps',type=int,default=300);p.add_argument('--batch',type=int,default=96)
    p.add_argument('--eval-episodes',type=int,default=2048)
    p.add_argument('--dim',type=int,default=512);p.add_argument('--threads',type=int,default=4)
    p.add_argument('--memory-seed',type=int,default=19);p.add_argument('--train-seed',type=int,default=123);p.add_argument('--eval-seed',type=int,default=999)
    p.add_argument('--output',type=Path,default=Path('results'))
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    configure(args.threads)
    device='cuda' if args.device=='auto' and torch.cuda.is_available() else ('cpu' if args.device=='auto' else args.device)
    torch.manual_seed(100)
    memory=EpisodicSpectralMemory(time_dim=args.dim,device=device,seed=args.memory_seed)
    model,stats=train(memory,device,args.steps,args.batch,0.025,seed=args.train_seed)
    results=evaluate(memory,model,episodes=args.eval_episodes,seed=args.eval_seed)
    curve=generalization_vs_noise(memory,model)
    payload={'environment':{'torch':torch.__version__,'device':device,'platform':platform.platform()},'params':vars(args),
             'train':stats,'model_parameters':sum(p.numel() for p in model.parameters()),
             'memory':{'complex_spectral_bins':memory.freq_dim,'bytes_complex64_state':memory.freq_dim*8,
                       'key_vocab':memory.key_vocab,'value_vocab':memory.value_vocab,'note':'Raw keys/values are not stored inside spectral state; codebooks are shared static model buffers. Attention oracle assumes retained exact IDs and is not an equal-memory trained Transformer.'},
             'results':results,'noise_curve':curve}
    (args.output/'results.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
    torch.save({'state_dict':model.state_dict(),'config':{'dim':args.dim,'keys':memory.key_vocab,'values':memory.value_vocab}},args.output/'corrector.pt')
    print('saved',args.output/'results.json',flush=True)
