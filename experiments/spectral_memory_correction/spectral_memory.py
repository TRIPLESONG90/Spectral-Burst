"""Spectral associative key/value memory and a learned phase/amplitude corrector.

Research demonstrator, NOT a pretrained language model. All train/val episodes
use independently sampled *assignments* between fixed key/value symbol codes.
"""
from __future__ import annotations
import math
import torch
from torch import nn
from torch.nn import functional as F


class EpisodicSpectralMemory:
    """Fixed unit-phase Fourier codebook; circular convolution binding (HRR).

    Values are chosen independently for every episode; there is no fixed key->value mapping.
    The tensor `memory` holds only the superposed spectral state, not the pair list.
    """
    def __init__(self, key_vocab=512, value_vocab=64, time_dim=512, seed=19, device='cpu'):
        assert time_dim % 2 == 0
        self.device=torch.device(device)
        self.key_vocab=key_vocab
        self.value_vocab=value_vocab
        self.time_dim=time_dim
        self.freq_dim=time_dim//2+1
        generator=torch.Generator(device='cpu').manual_seed(seed)
        real_keys=torch.randn(key_vocab,time_dim,generator=generator)
        real_values=torch.randn(value_vocab,time_dim,generator=generator)
        k=torch.fft.rfft(real_keys,dim=-1)
        v=torch.fft.rfft(real_values,dim=-1)
        # Unitary spectral codes; this is the Fourier counterpart of circular binding.
        self.key_codes=(k/(k.abs()+1e-7)).to(self.device)
        self.value_codes=(v/(v.abs()+1e-7)).to(self.device)
        w=torch.ones(self.freq_dim)
        w[1:-1]=2.0    # Parseval weighting for half-spectrum of real signals
        self.parseval_weights=w.to(self.device)
        idx=torch.linspace(0,1,self.freq_dim)
        distortion=0.65*torch.sin(2*math.pi*idx)+0.2*torch.sin(6*math.pi*idx)
        distortion[[0,-1]]=0
        self.phase_distortion=distortion.to(self.device)
        # Noise is deliberately nonuniform by frequency band for an identifiable
        # spectral correction experiment. This is *synthetic*, not real-world LLM noise.
        self.noisy_bins=(torch.arange(self.freq_dim)>=self.freq_dim//4)&(torch.arange(self.freq_dim)<self.freq_dim//2)
        self.noisy_bins=self.noisy_bins.to(self.device)

    def make_episode(self, batch:int, pairs:int, generator:torch.Generator,
                     stress:bool=False, noise_sigma:float=20.0, return_pairs:bool=False):
        if pairs>self.key_vocab:raise ValueError('too many unique keys')
        # Generate distinct keys per episode; CPU generator gives deterministic results.
        keys=torch.rand((batch,self.key_vocab),generator=generator).argsort(-1)[:,:pairs].to(self.device)
        vals=torch.randint(self.value_vocab,(batch,pairs),generator=generator).to(self.device)
        ix=torch.randint(pairs,(batch,),generator=generator).to(self.device)
        rows=torch.arange(batch,device=self.device)
        target=vals[rows,ix]
        query=self.key_codes[keys[rows,ix]]
        memory=(self.key_codes[keys]*self.value_codes[vals]).sum(dim=1)
        if stress:
            memory=memory*torch.polar(torch.ones_like(self.phase_distortion),self.phase_distortion)[None,:]
            # Complex circular Gaussian noise, strong in a fixed band. End bins real.
            a=torch.randn((batch,self.freq_dim),generator=generator).to(self.device)
            b=torch.randn((batch,self.freq_dim),generator=generator).to(self.device)
            b[:,0]=0; b[:,-1]=0
            perturb=torch.complex(a,b)/math.sqrt(2)
            memory=memory+noise_sigma*perturb*self.noisy_bins[None,:]
        # phase-unbinding: retrieve a complex frequency-domain estimate of V
        retrieved=memory*query.conj()
        if return_pairs:
            return retrieved,target,(keys,vals,keys[rows,ix])
        return retrieved,target

    def attention_retrieve(self,pair_info):
        """Measured uncompressed dot-product attention; keeps exact K/V IDs.

        This is an information-rich upper-bound baseline, not equal-memory.
        """
        keys,values,queried_keys=pair_info
        q=self.key_codes[queried_keys]
        sim=(self.key_codes[keys]*q.conj()[:,None,:]).real
        sim=(sim*self.parseval_weights[None,None,:]).sum(-1)/self.parseval_weights.sum()
        best=sim.argmax(dim=-1)
        return values[torch.arange(len(values),device=values.device),best]

    def score(self,retrieved:torch.Tensor,weight:torch.Tensor|None=None):
        if weight is None:
            weight=self.parseval_weights
        score=(retrieved[:,None,:]*self.value_codes.conj()[None,:,:]).real
        score=(score*weight[:,None,:] if weight.ndim==2 else score*weight[None,None,:]).sum(-1)
        denom=weight.sum(dim=-1,keepdim=True) if weight.ndim==2 else weight.sum()
        return score/denom


class SpectralCorrector(nn.Module):
    """Trainable query-conditioned amplitude gate and spectral phase correction.

    Corrects a retrieved *spectral state*, rather than performing attention
    over the original list of K/V pairs. 2 optional cleanup iterations use
    the shared value codebook as an attractor (not an external pair store).
    """
    def __init__(self, memory:EpisodicSpectralMemory, bands=8):
        super().__init__()
        self.register_buffer('codes',memory.value_codes.clone())
        self.register_buffer('parseval',memory.parseval_weights.clone())
        self.freq_dim=memory.freq_dim
        self.bands=bands
        # Shared amplitude correction across bands. Learnable threshold/steepness.
        self.t_raw=nn.Parameter(torch.tensor(0.8))
        self.s_raw=nn.Parameter(torch.tensor(1.0))
        # Global compensating phase: learns spectral distortion, not labels.
        self.phase=nn.Parameter(torch.zeros(memory.freq_dim))
        self.phase_gate_raw=nn.Parameter(torch.tensor(1.5))
        self.temperature_raw=nn.Parameter(torch.tensor(1.0))
        self.cleanup_raw=nn.Parameter(torch.tensor(-0.1))

    def correct(self,r:torch.Tensor, use_amplitude=True, use_phase=True):
        b,m=r.shape
        energy=r.abs().square()
        pad=(-m)%self.bands
        if pad:energy=F.pad(energy,(0,pad),mode='constant',value=float('nan'))
        band_energy=energy.reshape(b,self.bands,-1).nanmean(dim=-1)
        baseline=band_energy.median(dim=-1,keepdim=True).values.clamp_min(1.e-5)
        relative=band_energy/baseline
        threshold=1+F.softplus(self.t_raw)
        sharp=F.softplus(self.s_raw)*2
        band_gate=torch.sigmoid((threshold-relative)*sharp)
        weight=band_gate.repeat_interleave((m+pad)//self.bands,dim=1)[:,:m]
        weight=weight.clamp_min(0.005)
        if not use_amplitude:
            weight=torch.ones_like(weight)
        # If energy across bands is uneven, phase drift may be present.
        stress_indicator=(relative.max(dim=-1).values-1).clamp_min(0)
        p_gate=torch.sigmoid(3*(stress_indicator-F.softplus(self.phase_gate_raw)))
        phase=self.phase.clone()
        # DC and Nyquist bins must remain real to preserve valid real IFFT.
        phase=torch.cat((phase[:1]*0,phase[1:-1],phase[-1:]*0))
        phase_undo=torch.polar(torch.ones_like(phase)[None,:],(p_gate[:,None]*phase[None,:]) if use_phase else torch.zeros_like(r.real))
        corrected=r*phase_undo*weight
        return corrected,weight,{'band_gate':band_gate,'phase_gate':p_gate}

    def logits(self,r,weight=None):
        scores=(r[:,None,:]*self.codes.conj()[None,:,:]).real
        scores=(scores*self.parseval[None,None,:]).sum(-1)/self.parseval.sum()
        return scores * (1+F.softplus(self.temperature_raw)*5)

    def forward(self,r,return_stages=False,use_amplitude=True,use_phase=True):
        initial=self.logits(r)
        filtered,weight,stats=self.correct(r,use_amplitude=use_amplitude,use_phase=use_phase)
        # Apply same denominator after filtering. Keeping the residual makes
        # explicit that stronger changes aren't magically higher confidence.
        corrected=self.logits(filtered)
        eta=0.7*torch.sigmoid(self.cleanup_raw)
        stages=[initial,corrected]
        current=filtered
        for _ in range(2):
            probabilities=F.softmax(self.logits(current),dim=-1)
            prototype=probabilities.to(self.codes.dtype)@self.codes
            current=(1-eta)*current+eta*prototype
            stages.append(self.logits(current))
        if return_stages:return stages,stats
        return stages[-1]
