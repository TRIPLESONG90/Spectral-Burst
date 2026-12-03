"""Experimental multi-head associative spectral memory correction block.

Trains weights with standard PyTorch autograd. No claim of LLM performance.
Each memory head is a complex spectrum; query unbinds it, a learned router
weights corrections, and the result is added to persistent spectral state.
The output is a frequency-domain state, NOT decoded language tokens.
"""
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F


class MultiHeadSpectralRefiner(nn.Module):
    def __init__(self, heads: int = 4, head_freq: int = 65):
        super().__init__()
        assert heads > 0 and head_freq >= 3
        self.heads = heads
        self.head_freq = head_freq
        self.global_freq = heads * (head_freq - 1) + 1
        # Router sees current spectral query and selects heads (soft during training).
        self.router = nn.Linear(2*self.global_freq, heads)
        self.freq_gain_real = nn.Parameter(torch.ones(heads,head_freq))
        self.freq_gain_imag = nn.Parameter(torch.zeros(heads,head_freq))
        self.update_raw = nn.Parameter(torch.tensor(-1.0))
        self.fire_head = nn.Sequential(
            nn.Linear(2,16),nn.SiLU(),nn.Linear(16,1)
        )

    def forward(self, state, query, memory, temperature: float = 1.0):
        """All complex inputs use complex64/complex128.
        state: [B, global_freq] (current spectral state)
        query: [B, heads, head_freq] (frequency-domain query codes)
        memory: [B, heads, head_freq] (spectral associative memories)
        Returns: corrected_state, fire_probability, head_gate
        """
        b = state.shape[0]
        if state.shape != (b,self.global_freq):
            raise ValueError(f'state expected [B,{self.global_freq}]')
        if query.shape != (b,self.heads,self.head_freq) or memory.shape != query.shape:
            raise ValueError(f'query/memory expected [B,{self.heads},{self.head_freq}]')
        if not (torch.is_complex(state) and torch.is_complex(query) and torch.is_complex(memory)):
            raise TypeError('state/query/memory must be complex tensors')
        logits=self.router(torch.cat([state.real,state.imag],dim=-1))
        gate=F.softmax(logits/temperature,dim=-1)
        # Frequency-domain unbinding: R_h = conj(query_h) * memory_h.
        retrieved=memory*query.conj()
        complex_gain=torch.complex(self.freq_gain_real,self.freq_gain_imag)
        corrected=retrieved*complex_gain[None,:,:]*gate[:,:,None]
        # Pack H heads into one frequency-domain state, discarding redundant
        # per-head Nyquist bins. This is a learned memory interface, not an
        # exact inverse FFT representation of the original token sequence.
        packed=torch.cat([corrected[:,:,:-1].reshape(b,-1),corrected[:,-1,-1:]],dim=-1)
        eta=torch.sigmoid(self.update_raw)
        out=state+eta*packed
        # DC/Nyquist rFFT bins must be real for a real-valued IFFT output.
        out=torch.cat([torch.complex(out[:,:1].real,torch.zeros_like(out[:,:1].real)),
                       out[:,1:-1],
                       torch.complex(out[:,-1:].real,torch.zeros_like(out[:,-1:].real))],dim=-1)
        magnitude_delta=(out-state).abs().mean(dim=-1)
        residual=out.abs().mean(dim=-1)
        fire_probability=torch.sigmoid(self.fire_head(torch.stack([magnitude_delta,residual],dim=-1)).squeeze(-1))
        return out,fire_probability,gate
