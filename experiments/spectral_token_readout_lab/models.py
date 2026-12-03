"""Position-preserving FFT token mixer plus short cross-readout.

All input tokens are observed. Output block targets NEVER enter the encoder.
The readout uses O(B*N*d) cross-attention; NO N*N self-attention in spectral model.
This is a *hybrid* architecture, not an all-spectral/attention-free LM.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from vanilla_model import Config, BurstLanguageModel, SpectralFilter

class TokenReadout(nn.Module):
    def __init__(self,dim, block, heads=4):
        super().__init__()
        assert dim%heads==0
        self.heads=heads; self.d=dim//heads; self.block=block
        self.norm=nn.LayerNorm(dim)
        self.queries=nn.Parameter(torch.randn(block,dim)*.02)
        self.qproj=nn.Linear(dim,dim)
        self.kproj=nn.Linear(dim,dim)
        self.vproj=nn.Linear(dim,dim)
        self.outproj=nn.Linear(dim,dim)
        self.tail_proj=nn.Linear(dim,dim)
        self.ffn=nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim,2*dim),nn.GELU(),nn.Linear(2*dim,dim))
    def forward(self,x):
        # Preserve output-position-specific evidence from visible suffix.
        b,n,d=x.shape; k=self.block
        if n<k:raise ValueError('context should be >= block')
        slots=self.queries[None,:,:]+self.tail_proj(x[:,-k:])
        # The last observed token can act as a content-dependent query.
        slots=slots+0.2*x[:,-1:, :]
        context=self.norm(x)
        q=self.qproj(slots).reshape(b,k,self.heads,self.d).transpose(1,2)
        kk=self.kproj(context).reshape(b,n,self.heads,self.d).transpose(1,2)
        v=self.vproj(context).reshape(b,n,self.heads,self.d).transpose(1,2)
        a=F.scaled_dot_product_attention(q,kk,v,dropout_p=0.)
        a=a.transpose(1,2).reshape(b,k,d)
        s=slots+self.outproj(a)
        return s+self.ffn(s)

class SpectralTokenRead(nn.Module):
    def __init__(self,vocab,context,block=8,dim=64,depth=2,heads=4):
        super().__init__()
        self.emb=nn.Embedding(vocab,dim)
        self.pos=nn.Parameter(torch.randn(context,dim)*0.02)
        self.layers=nn.ModuleList([SpectralFilter(context,dim) for _ in range(depth)])
        self.readout=TokenReadout(dim,block,heads)
        self.head=nn.Sequential(nn.LayerNorm(dim),nn.Linear(dim,vocab))
    def forward(self,ids):
        x=self.emb(ids)+self.pos
        for layer in self.layers:x=layer(x)
        return self.head(self.readout(x))

class TransformerTokenRead(nn.Module):
    def __init__(self,vocab,context,block=8,dim=64,depth=2,heads=4):
        super().__init__()
        self.emb=nn.Embedding(vocab,dim)
        self.pos=nn.Parameter(torch.randn(context,dim)*0.02)
        self.layers=nn.ModuleList([nn.TransformerEncoderLayer(dim,heads,2*dim,dropout=0.,batch_first=True,norm_first=True) for _ in range(depth)])
        self.readout=TokenReadout(dim,block,heads)
        self.head=nn.Sequential(nn.LayerNorm(dim),nn.Linear(dim,vocab))
    def forward(self,ids):
        x=self.emb(ids)+self.pos
        for layer in self.layers:x=layer(x)
        return self.head(self.readout(x))

class LocalTokenRead(nn.Module):
    """Control: no FFT, no global self-attention, same token readout/skip."""
    def __init__(self,vocab,context,block=8,dim=64,depth=2,heads=4):
        super().__init__()
        self.emb=nn.Embedding(vocab,dim)
        self.pos=nn.Parameter(torch.randn(context,dim)*0.02)
        self.layers=nn.ModuleList([nn.Sequential(nn.LayerNorm(dim),nn.Linear(dim,dim),nn.GELU()) for _ in range(depth)])
        self.readout=TokenReadout(dim,block,heads)
        self.head=nn.Sequential(nn.LayerNorm(dim),nn.Linear(dim,vocab))
    def forward(self,ids):
        x=self.emb(ids)+self.pos
        for layer in self.layers:x=x+0.3*layer(x)
        return self.head(self.readout(x))

def make_models(vocab,context,block,dim,depth):
    return {
       'vanilla_spectral':BurstLanguageModel(Config(vocab,context,block,dim,depth,2)),
       'spectral_token_read':SpectralTokenRead(vocab,context,block,dim,depth),
       'transformer_token_read':TransformerTokenRead(vocab,context,block,dim,depth),
       'local_token_read':LocalTokenRead(vocab,context,block,dim,depth),
    }
