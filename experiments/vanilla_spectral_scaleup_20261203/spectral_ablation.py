"""Factorial variants for prefix readout and within-block causality."""

import torch
from torch import nn
from torch.nn import functional as F

from spectral_model import BurstLanguageModel


class PrefixReadout(nn.Module):
    """Let each decoder slot attend to the encoded prefix with four small heads."""

    def __init__(self, width):
        super().__init__()
        self.query = nn.Linear(width, 128, bias=False)
        self.key_value = nn.Linear(width, 256, bias=False)
        self.output = nn.Linear(128, width, bias=False)

    def prepare(self, prefix):
        batch, length, _ = prefix.shape
        return self.key_value(prefix).view(batch, length, 2, 4, 32).permute(
            2, 0, 3, 1, 4
        ).unbind()

    def forward(self, slots, memory):
        batch, length, _ = slots.shape
        query = self.query(slots).view(batch, length, 4, 32).transpose(1, 2)
        attended = F.scaled_dot_product_attention(query, *memory)
        return self.output(attended.transpose(1, 2).reshape(batch, length, 128))


class SpectralAblation(BurstLanguageModel):
    def __init__(self, config, readout, autoregressive):
        super().__init__(config)
        self.autoregressive = autoregressive
        self.readout = PrefixReadout(config.dim) if readout else None
        if autoregressive:
            positions = torch.arange(config.block)
            lags = positions[:, None] - positions[None, :]
            self.register_buffer("lag_indices", lags.clamp_min(0), persistent=False)
            self.register_buffer("future_mask", lags < 0, persistent=False)

    def encode(self, prefix):
        assert prefix.size(1) == self.cfg.context
        x = self.emb(prefix) + self.context_pos
        for layer in self.context_layers:
            x = layer(x)
        summary = self.ctx_proj(torch.cat((x[:, -1], x.mean(1)), dim=-1))
        memory = None if self.readout is None else self.readout.prepare(x)
        return summary, memory

    def causal_weights(self):
        weights = []
        for layer in self.refine_layers:
            impulse = torch.fft.irfft(torch.complex(layer.re, layer.im), n=self.cfg.block, dim=0)
            weights.append(impulse[self.lag_indices].masked_fill(self.future_mask[..., None], 0))
        return weights

    def decode(self, encoded, previous=None, weights=None, position=None):
        summary, memory = encoded
        slots = self.out_pos[None] + self.slot_embeddings[None] + summary[:, None]
        if previous is not None:
            previous_embeddings = self.emb(previous)
            slots = slots + F.pad(previous_embeddings, (0, 0, 1, self.cfg.block - previous.size(1) - 1))
        if self.readout is not None:
            slots = slots + self.readout(slots, memory)
        for index, (layer, mlp) in enumerate(zip(self.refine_layers, self.fuse)):
            if weights is None:
                slots = layer(slots)
            else:
                # Truncate the circular convolution to past and current slots.
                mixed = torch.einsum("bjd,ijd->bid", layer.norm(slots), weights[index])
                slots = slots + 0.3 * layer.mix(F.gelu(mixed)).to(slots.dtype)
            slots = slots + 0.2 * mlp(slots)
        return self.head(slots if position is None else slots[:, position])

    def forward(self, prefix, previous=None):
        weights = self.causal_weights() if self.autoregressive else None
        return self.decode(self.encode(prefix), previous, weights)

    def first_output(self, prefix):
        weights = self.causal_weights() if self.autoregressive else None
        return self.decode(self.encode(prefix), weights=weights, position=0).argmax(-1)

    def generate_block(self, prefix, weights):
        encoded = self.encode(prefix)
        if weights is None:
            return self.decode(encoded).argmax(-1)
        generated = None
        for position in range(self.cfg.block):
            logits = self.decode(encoded, generated, weights, position)
            token = logits.argmax(-1, keepdim=True)
            generated = token if generated is None else torch.cat((generated, token), dim=1)
        return generated
