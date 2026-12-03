"""Research prototype: FFT-native recurrent latent + parallel token burst decoder.

Not a pretrained general-purpose language model. This is a sequence-to-sequence
experimental architecture for controlled tests. Spectral state is complex-valued,
and no FFT/IFFT occurs inside iterative latent steps.
"""
from __future__ import annotations
from dataclasses import dataclass
import torch
from torch import nn
import torch.nn.functional as F

@dataclass
class BurstConfig:
    vocab_size: int = 12
    seq_len: int = 8
    dim: int = 48
    steps: int = 4
    threshold: float = 0.98

class SpectralStep(nn.Module):
    """Nonlinear, frequency-local complex-valued state transition.

    The conjugate branch allows phase reversal (useful for sequence reversal).
    This is spectral signal processing, not self-attention.
    """
    def __init__(self, dim: int):
        super().__init__()
        self.gain_re = nn.Parameter(0.02 * torch.randn(dim))
        self.gain_im = nn.Parameter(0.02 * torch.randn(dim))
        self.conj_re = nn.Parameter(0.02 * torch.randn(dim))
        self.conj_im = nn.Parameter(0.02 * torch.randn(dim))
        self.channel_gate = nn.Linear(dim, dim)
        self.mix = nn.Linear(dim, dim, bias=False)
        self.rate = nn.Parameter(torch.tensor(-0.5))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        w = torch.complex(self.gain_re, self.gain_im).unsqueeze(0).unsqueeze(0)
        c = torch.complex(self.conj_re, self.conj_im).unsqueeze(0).unsqueeze(0)
        mag = z.abs()
        gate = torch.sigmoid(self.channel_gate(torch.log1p(mag)))
        # Nonlinearity acts on spectral magnitude; z stays complex.
        delta = gate * (w * z + c * z.conj())
        delta = delta + 0.05 * self.mix(mag).to(z.dtype) * torch.tanh(z.abs())
        return z + torch.sigmoid(self.rate) * delta

class SpectralBurstLM(nn.Module):
    def __init__(self, config: BurstConfig):
        super().__init__()
        self.cfg = config
        self.emb = nn.Embedding(config.vocab_size, config.dim)
        self.pos = nn.Parameter(torch.randn(config.seq_len, config.dim) * 0.01)
        self.frequency_gain_re = nn.Parameter(torch.ones(config.seq_len // 2 + 1, config.dim))
        self.frequency_gain_im = nn.Parameter(torch.zeros(config.seq_len // 2 + 1, config.dim))
        self.steps = nn.ModuleList([SpectralStep(config.dim) for _ in range(config.steps)])
        self.norm = nn.LayerNorm(config.dim)
        self.head = nn.Linear(config.dim, config.vocab_size)

    def encode(self, tokens: torch.Tensor) -> torch.Tensor:
        # Token index -> 1D time signal with dim feature channels -> FFT once.
        signal = self.emb(tokens) + self.pos.unsqueeze(0)
        z = torch.fft.rfft(signal, dim=1, norm="ortho")
        gain = torch.complex(self.frequency_gain_re, self.frequency_gain_im)
        return z * gain.unsqueeze(0)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        signal = torch.fft.irfft(z, n=self.cfg.seq_len, dim=1, norm="ortho")
        return self.head(self.norm(signal))

    def forward(self, tokens: torch.Tensor, return_all: bool = False):
        z = self.encode(tokens)
        logits_list = []
        for step in self.steps:
            z = step(z)
            logits_list.append(self.decode(z))
        return logits_list if return_all else logits_list[-1]

    @torch.inference_mode()
    def burst(self, tokens: torch.Tensor, threshold: float | None = None):
        """Emit whole sequence at once when mean minimum-position confidence is high.

        The stop heuristic is not calibrated and does not ensure correctness.
        """
        target = self.cfg.threshold if threshold is None else threshold
        z = self.encode(tokens)
        decisions = []
        for index, step in enumerate(self.steps, 1):
            z = step(z)
            logits = self.decode(z)
            confidences, predictions = logits.softmax(-1).max(-1)
            min_confidence = confidences.min(dim=1).values
            decisions.append({"step": index, "minimum_confidence": min_confidence.clone()})
            if torch.all(min_confidence >= target):
                return predictions, index, decisions
        return predictions, len(self.steps), decisions
