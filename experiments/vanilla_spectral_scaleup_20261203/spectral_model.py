"""Experimental conditional *block* language model, with FFT token mixing.

This model learns P(next block | preceding characters). During decoding it
predicts all block positions in parallel, optionally iterating with learned
spectral refinement. There is no ground-truth target-token leakage.
It is NOT an autoregressive Transformer, and not a general-purpose LLM.
"""
from dataclasses import dataclass, asdict
import torch
from torch import nn
from torch.nn import functional as F

@dataclass
class Config:
    vocab_size:int
    context:int=48
    block:int=12
    dim:int=64
    depth:int=3
    refine:int=3
    pad_id:int=0

class SpectralFilter(nn.Module):
    """Trainable frequency response for token-axis circular mixing."""
    def __init__(self, length:int,dim:int):
        super().__init__()
        self.re=nn.Parameter(torch.ones(length//2+1,dim))
        self.im=nn.Parameter(torch.zeros(length//2+1,dim))
        self.mix=nn.Linear(dim,dim)
        self.norm=nn.LayerNorm(dim)
    def forward(self,x):
        z=torch.fft.rfft(self.norm(x).float(),dim=1)
        filt=torch.complex(self.re,self.im)[None]
        result=torch.fft.irfft(z*filt,n=x.size(1),dim=1)
        return x+0.3*self.mix(F.gelu(result)).to(x.dtype)

class BurstLanguageModel(nn.Module):
    def __init__(self,cfg:Config):
        super().__init__()
        self.cfg=cfg
        self.emb=nn.Embedding(cfg.vocab_size,cfg.dim)
        self.context_pos=nn.Parameter(torch.randn(cfg.context,cfg.dim)*0.02)
        self.context_layers=nn.ModuleList([SpectralFilter(cfg.context,cfg.dim) for _ in range(cfg.depth)])
        self.ctx_proj=nn.Sequential(nn.LayerNorm(cfg.dim*2),nn.Linear(cfg.dim*2,cfg.dim),nn.GELU(),nn.Linear(cfg.dim,cfg.dim))
        self.out_pos=nn.Parameter(torch.randn(cfg.block,cfg.dim)*0.02)
        self.slot_embeddings=nn.Parameter(torch.randn(cfg.block,cfg.dim)*0.02)
        self.refine_layers=nn.ModuleList([SpectralFilter(cfg.block,cfg.dim) for _ in range(cfg.refine)])
        self.fuse=nn.ModuleList([nn.Sequential(nn.LayerNorm(cfg.dim),nn.Linear(cfg.dim,cfg.dim),nn.GELU()) for _ in range(cfg.refine)])
        self.head=nn.Sequential(nn.LayerNorm(cfg.dim),nn.Linear(cfg.dim,cfg.vocab_size))
    def forward(self,prefix,return_all=False):
        assert prefix.shape[1]==self.cfg.context
        x=self.emb(prefix)+self.context_pos
        for layer in self.context_layers:
            x=layer(x)
        # All prefix positions are observed; no target-block tokens are visible.
        # This summary is a transient activation, NOT a persistent spectral memory store.
        summary=torch.cat((x[:,-1],x.mean(1)),dim=-1)
        c=self.ctx_proj(summary)
        slots=self.out_pos[None]+self.slot_embeddings[None]+c[:,None,:]
        logits=[]
        for layer,mlp in zip(self.refine_layers,self.fuse):
            slots=layer(slots)
            slots=slots+0.2*mlp(slots)
            logits.append(self.head(slots))
        return logits if return_all else logits[-1]
    @torch.inference_mode()
    def burst(self,prefix,threshold=0.8):
        """All positions are predicted in parallel per refinement stage.
        confidence threshold is a heuristic, NOT calibrated correctness.
        """
        rounds=self(prefix,return_all=True)
        for i,logits in enumerate(rounds,1):
            p=logits.softmax(-1)
            conf,ids=p.max(-1)
            if (conf.min(-1).values>=threshold).all():
                return ids,i,conf
        p=rounds[-1].softmax(-1)
        conf,ids=p.max(-1)
        return ids,len(rounds),conf
