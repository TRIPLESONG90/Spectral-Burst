"""A decoder-only language model with learned causal FFT convolutions."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


class CausalSpectralLayer(nn.Module):
    def __init__(self, width, kernel_length, dropout=0.0):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.kernel = nn.Parameter(torch.zeros(width, kernel_length))
        with torch.no_grad():
            self.kernel[:, 0].fill_(1)
        self.project = nn.Linear(width, width)
        self.mlp = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, 4 * width),
            nn.GELU(approximate="tanh"), nn.Linear(4 * width, width),
        )
        self.dropout = nn.Dropout(dropout) if dropout else nn.Identity()

    def forward(self, x, history=None, offset=0):
        length = x.size(1)
        signal = self.norm(x).transpose(1, 2).contiguous().float()
        if offset:
            start = history.size(-1) - offset - 1
            history[..., start:start + 1].copy_(signal)
            taps = min(offset + 1, self.kernel.size(-1))
            recent = history[..., start:start + taps]
            mixed = (recent * self.kernel[:, :taps]).sum(-1, keepdim=True)
        else:
            if history is not None:
                # Store newest to oldest so the most recent state lines up with lag zero.
                history[..., -length:].copy_(signal.flip(-1))
            kernel = self.kernel[:, :length]
            # Pad to the full linear convolution length to prevent circular wraparound.
            fft_length = 1 << (length + kernel.size(-1) - 2).bit_length()
            spectrum = torch.fft.rfft(signal, n=fft_length)
            response = torch.fft.rfft(kernel.float(), n=fft_length)
            mixed = torch.fft.irfft(spectrum * response, n=fft_length)[..., :length]
        projected = self.project(F.gelu(mixed.transpose(1, 2), approximate="tanh"))
        x = x + self.dropout(projected)
        return x + self.dropout(self.mlp(x))


class CausalSpectralLM(nn.Module):
    def __init__(self, vocab, width, depth, kernel_length, dropout=0.0):
        super().__init__()
        self.gradient_checkpointing = False
        self.token = nn.Embedding(vocab, width)
        self.layers = nn.ModuleList(CausalSpectralLayer(width, kernel_length, dropout) for _ in range(depth))
        self.norm = nn.LayerNorm(width)
        for layer in self.modules():
            if isinstance(layer, (nn.Linear, nn.Embedding)):
                nn.init.normal_(layer.weight, std=0.02)
            if isinstance(layer, nn.Linear):
                nn.init.zeros_(layer.bias)
        for layer in self.layers:
            for residual in (layer.project, layer.mlp[-1]):
                nn.init.normal_(residual.weight, std=0.02 / math.sqrt(2 * depth))

    def allocate_cache(self, prompt, length):
        shape = (prompt.size(0), self.token.embedding_dim, length)
        return [torch.empty(shape, device=prompt.device, dtype=torch.float32) for _ in self.layers]

    def forward(self, ids, output=None, cache=None, offset=0, *, return_hidden=False):
        if offset and (cache is None or ids.size(1) != 1):
            raise ValueError("Cached continuation accepts one token at a time")
        x = self.token(ids)
        for index, layer in enumerate(self.layers):
            if self.training and self.gradient_checkpointing and cache is None:
                x = checkpoint(layer, x, use_reentrant=False)
            else:
                x = layer(x, None if cache is None else cache[index], offset)
        if output is not None:
            x = x[:, output]
        x = self.norm(x)
        return x if return_hidden else F.linear(x, self.token.weight)
