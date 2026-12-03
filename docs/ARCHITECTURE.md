# Spectral Burst (Token Readout) — Architecture

The rendered image is available at [`../assets/spectral_burst_token_readout_architecture.png`](../assets/spectral_burst_token_readout_architecture.png). The diagram below is editable Mermaid, but is **conceptual**: consult the code for the actual module dimensions and operators.

```mermaid
flowchart LR
  X[Input tokens] --> E[Embedding + position encoding]
  E --> B[Repeated spectral blocks]
  subgraph B[Repeated spectral blocks]
    LN[LayerNorm] --> FFT[FFT over token axis]
    FFT --> HF[Learned frequency filter]
    HF --> IFFT[IFFT]
    IFFT --> R[Residual + gated FFN]
  end
  B --> H[Per-token representations]
  H --> Q[Short output-slot query/readout]
  Q --> Y[Parallel K-token output]
```

## Representative computations

Token axis frequency filter:

`H = LN(X); F = FFT(H, dim=time); F' = F * W_f; X' = X + IFFT(F');` followed by gated feed-forward processing.

The token readout uses a small set of output queries to select from context representations. It is **not** a fully attention-free model when the cross-attention readout is enabled. The model may apply FFT/IFFT inside multiple blocks; it **does not** implement an always-frequency-domain spectral-native network.

## Implementation vs picture

- Diagram values (PPL, latency, parameter count) are examples from a specific CPU experiment; not model-independent hardware promises.
- The initial 'burst' concept—an internal state accumulating until firing—has not yet been validated as a general-purpose decoder with reliable blockwise text generation.
- No correct, scalable exact long-range content retrieval has been demonstrated.
