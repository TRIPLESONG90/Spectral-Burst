"""Multi-head spectral associative memory: sharding and replicated heads.

Tests what happens when HRR memory is split across H spectral heads.
All query/value assignments are regenerated per episode, not a fixed mapping.
This is NOT a pretrained language model. CPU / CUDA runnable.

Comparisons:
- single: one head of width D, all items
- fixed_shard: H heads of width D/H, each key assigned to one head
- wide_shard: H heads of width D, each key assigned to one head (Hx bytes)
- fixed_replicate: H heads of width D/H, each item encoded in all heads (same total bytes)
- wide_replicate: H heads of width D, each item encoded in all heads (Hx bytes)

A multi-head retrieval read can be written into a frequency-domain state:
 R_h = conj(FFT(key_h)) * M_h;
 Z_new = Z_old + sum_h gate_h(query) * project_h(R_h).
Here we test raw associative retrieval before learning the project/gates.
"""
from __future__ import annotations
import argparse, json, math, platform, time
from pathlib import Path
import numpy as np
import torch


def codes(vocab: int, real_dim: int, seed: int, device='cpu'):
    generator = torch.Generator(device='cpu').manual_seed(seed)
    data = torch.randn((vocab, real_dim), generator=generator)
    z = torch.fft.rfft(data, dim=-1)
    z = z / z.abs().clamp_min(1e-8)
    return z.to(device)


def build_episode(rng: np.random.Generator, num_queries: int, num_pairs: int,
                  key_vocab: int = 512, val_vocab: int = 64):
    # Independent random assignments; each episode unique (key,value) table.
    keys = np.stack([rng.choice(key_vocab, num_pairs, replace=False) for _ in range(num_queries)])
    values = rng.integers(0, val_vocab, (num_queries, num_pairs))
    idx = rng.integers(0, num_pairs, (num_queries,))
    queries = keys[np.arange(num_queries), idx]
    targets = values[np.arange(num_queries), idx]
    return keys, values, queries, targets


class MultiHeadHRR:
    def __init__(self, real_dim=512, heads=1, mode='shard', width='fixed',
                 key_vocab=512, value_vocab=64, seed=71, device='cpu'):
        assert real_dim % heads == 0 and (real_dim // heads) % 2 == 0
        self.heads, self.mode, self.width = heads, mode, width
        self.key_vocab, self.value_vocab = key_vocab, value_vocab
        self.device = device
        self.head_dim = real_dim // heads if width == 'fixed' else real_dim
        self.key_codes = torch.stack([codes(key_vocab,self.head_dim,seed+1009*h,device) for h in range(heads)])
        self.value_codes = torch.stack([codes(value_vocab,self.head_dim,seed+1009*h+1,device) for h in range(heads)])
        # Balance shuffled key identities over heads, independent from episode assignments.
        g = np.random.default_rng(seed+55)
        perm = g.permutation(key_vocab)
        routing = np.empty(key_vocab,dtype=np.int64)
        routing[perm] = np.arange(key_vocab)%heads
        self.route = torch.tensor(routing,device=device)
        self.freq = self.head_dim // 2 + 1
        self.bytes_per_state = self.heads * self.freq * 8
        w=torch.ones(self.freq,device=device); w[1:-1]=2
        self.parseval = w
        self.band_mask = torch.zeros(self.freq,device=device,dtype=torch.bool)
        self.band_mask[self.freq//4:self.freq//2] = True

    @torch.inference_mode()
    def predict_three(self, keys, values, queries, noise_sigma=20.0, noisy_head=0):
        """Compute clean, noisy and oracle band-notched predictions without rebuilding memory."""
        device=self.device
        keys=torch.as_tensor(keys,device=device,dtype=torch.long)
        values=torch.as_tensor(values,device=device,dtype=torch.long)
        queries=torch.as_tensor(queries,device=device,dtype=torch.long)
        b,n=keys.shape; h=self.heads
        # Streaming head-by-head avoids materializing H x B x pairs x F.
        # For sharded memory, only gather the pairs routed to each head.
        memory=torch.zeros((h,b,self.freq),dtype=torch.complex64,device=device)
        if self.mode=='shard':
            head_ids=self.route[keys]
            for hi in range(h):
                rows,cols=(head_ids==hi).nonzero(as_tuple=True)
                if rows.numel():
                    bound=self.key_codes[hi,keys[rows,cols]]*self.value_codes[hi,values[rows,cols]]
                    memory[hi].index_add_(0,rows,bound)
        else:
            for hi in range(h):
                memory[hi]=(self.key_codes[hi,keys]*self.value_codes[hi,values]).sum(dim=1)
        recovered = memory*self.key_codes[:,queries].conj()
        code_conj=self.value_codes.conj().transpose(1,2).contiguous() # H F V
        def score(r,head_weight=None):
            weights=self.parseval if head_weight is None else head_weight
            # Weighted real part of dot product, BLAS efficient (not B*V*F tensor).
            z=torch.bmm(r*weights[None,None,:],code_conj).real/weights.sum()
            if self.mode=='shard':
                return z.permute(1,0,2)[torch.arange(b,device=device),self.route[queries]]
            return z.mean(dim=0)
        clean=score(recovered)
        g=torch.Generator(device='cpu').manual_seed(int(queries.sum().item())+7919)
        a=torch.randn((b,self.freq),generator=g).to(device)
        v=torch.randn((b,self.freq),generator=g).to(device)
        v[:,0]=0;v[:,-1]=0
        noise=torch.complex(a,v)*(noise_sigma/math.sqrt(2))
        corrupted=recovered.clone()
        corrupted[noisy_head]+=noise*self.band_mask[None,:]*self.key_codes[noisy_head,queries].conj()
        noisy=score(corrupted)
        notch=self.parseval.clone();notch[self.band_mask]=0
        # Recompute score for corrupted head, replacing only its own values
        notched = torch.bmm(corrupted[noisy_head:noisy_head+1]*notch[None,None,:],
                             code_conj[noisy_head:noisy_head+1]).real[0]/notch.sum()
        all_head_scores=torch.bmm(corrupted*self.parseval[None,None,:],code_conj).real/self.parseval.sum()
        all_head_scores[noisy_head]=notched
        if self.mode=='shard':
            oracle=all_head_scores.permute(1,0,2)[torch.arange(b,device=device),self.route[queries]]
        else:
            oracle=all_head_scores.mean(dim=0)
        return tuple(p.argmax(-1).cpu().numpy() for p in (clean,noisy,oracle))


def run(examples=1024, batch=64, dims=512, heads=(1,2,4,8),
        counts=(64,128,256), seeds=(11,21,31), noise_sigma=20., device='cpu'):
    torch.set_num_threads(min(4,torch.get_num_threads()))
    rows=[]; t0=time.perf_counter()
    for n in counts:
      for h in heads:
       for mode in ('shard','replicate'):
        for width in ('fixed','wide'):
         if h==1 and (mode!='shard' or width!='fixed'):continue
         correct=0;clean=0;noisy=0;oracle=0;used=0
         for seed in seeds:
          model=MultiHeadHRR(dims,h,mode,width,seed=seed,device=device)
          rng=np.random.default_rng(seed+100_009+n)
          for _ in range(math.ceil(examples/batch)):
           b=min(batch,examples-used%examples)
           ks,vs,qs,ys=build_episode(rng,b,n)
           p,pc,po=model.predict_three(ks,vs,qs,noise_sigma=noise_sigma)
           clean+=int((p==ys).sum());noisy+=int((pc==ys).sum());oracle+=int((po==ys).sum());used+=b
         row={'pairs':n,'heads':h,'mode':mode,'width':width,
              'total_state_bytes':model.bytes_per_state,'examples':used,
              'clean_accuracy':round(clean/used,5),
              'localized_noise_accuracy':round(noisy/used,5),
              'notch_oracle_accuracy':round(oracle/used,5)}
         rows.append(row)
         print(f"{n:3d} pairs / {h:2d} heads / {mode:9s} / {width:5s}: "
               f"clean={100*row['clean_accuracy']:.1f}% noisy={100*row['localized_noise_accuracy']:.1f}% "
               f"oracle={100*row['notch_oracle_accuracy']:.1f}% "
               f"state={model.bytes_per_state/1024:.1f}KiB",flush=True)
    return {'parameters':{'dim':dims,'heads':list(heads),'counts':list(counts),'seeds':list(seeds),
                          'examples_per_seed':examples,'stress':'single head corrupted with fixed spectral band noise',
                          'sigma':noise_sigma,'device':device},
            'environment':{'torch':torch.__version__,'platform':platform.platform()},
            'elapsed_seconds':round(time.perf_counter()-t0,3),'results':rows}

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--examples',type=int,default=1024)
    p.add_argument('--batch',type=int,default=64)
    p.add_argument('--dim',type=int,default=512)
    p.add_argument('--noise-sigma',type=float,default=20)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--output',type=Path,default=Path('multihead_results.json'))
    args=p.parse_args()
    out=run(args.examples,args.batch,args.dim,noise_sigma=args.noise_sigma,device=args.device)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(out,indent=2,ensure_ascii=False),encoding='utf-8')
    print('saved',args.output,flush=True)
