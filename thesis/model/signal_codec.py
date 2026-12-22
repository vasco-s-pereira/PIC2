"""Tokens to a continuous-time signal, and a signal back to tokens at any length.

Encode: embedding + time encoding, optional continuous-attention layers, ridge fit to
N_b basis coefficients. Decode: evaluate the basis expansion at t_i = i / K' and read
a vocabulary distribution at each of those times. K' is an argument of decode, not part
of the latent, so one signal can be rendered at several lengths.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from .attn_continuous import ContinuousBasis, ContinuousSelfAttention
from .blocks import Block, LayerNorm
from .positional import TimeEncoding, time_grid


def resample_states(states: torch.Tensor, n_times: int) -> torch.Tensor:
    """Linearly resample (B, K, d) states from t_i = i/K onto t_m = m/n_times.

    The ridge fit otherwise uses the token grid, so the same latent rendered at two
    lengths becomes two different coefficient tensors. A fixed fit grid removes that
    dependence from the last encoding step.
    """
    B, K, d = states.shape
    if K == n_times:
        return states
    t_src = torch.arange(K, device=states.device, dtype=states.dtype) / K
    t_dst = torch.arange(n_times, device=states.device, dtype=states.dtype) / n_times
    idx = torch.searchsorted(t_src, t_dst).clamp(1, K - 1)
    t0 = t_src[idx - 1]
    t1 = t_src[idx]
    weight = ((t_dst - t0) / (t1 - t0).clamp_min(1e-8)).clamp(0, 1)
    left = states[:, idx - 1]
    right = states[:, idx]
    return left + (right - left) * weight.view(1, -1, 1)


class SignalCodec(nn.Module):
    def __init__(self, vocab_size: int, n_embd: int = 64, n_basis: int = 16,
                 n_layer: int = 2, n_head: int = 4, ridge: float = 1e-3,
                 dropout: float = 0.0, fit_grid: int | None = None,
                 density: str = "query"):
        super().__init__()
        self.vocab_size = vocab_size
        self.n_embd = n_embd
        self.n_basis = n_basis
        self.fit_grid = None if fit_grid in (None, 0) else int(fit_grid)
        self.tok_emb = nn.Embedding(vocab_size, n_embd)
        self.pos = TimeEncoding(n_embd, n_freqs=16, max_freq=32.0)
        self.basis = ContinuousBasis(n_basis, ridge=ridge)
        cfg = _AttnCfg(n_embd, n_head, dropout, density)
        self.blocks = nn.ModuleList([
            Block(cfg, ContinuousSelfAttention(cfg, self.basis)) for _ in range(n_layer)
        ])
        self.ln = LayerNorm(n_embd, bias=True)
        self.readout = nn.Sequential(
            nn.Linear(n_embd, n_embd),
            nn.GELU(),
            nn.Linear(n_embd, vocab_size),
        )
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def embed(self, tokens: torch.Tensor) -> torch.Tensor:
        K = tokens.shape[1]
        t = time_grid(K, device=tokens.device)
        return self.tok_emb(tokens) + self.pos(t)[None]

    def encode_states(self, tokens: torch.Tensor) -> torch.Tensor:
        x = self.embed(tokens)
        for blk in self.blocks:
            x = blk(x)
        return self.ln(x)

    def encode(self, tokens: torch.Tensor) -> torch.Tensor:
        """(B, K) -> coefficients (B, N_b, d)."""
        states = self.encode_states(tokens)
        if self.fit_grid is not None:
            states = resample_states(states, self.fit_grid)
        return self.basis.fit(states)

    def signal_at(self, coef: torch.Tensor, K: int) -> torch.Tensor:
        """(B, N_b, d), length K -> (B, K, d) signal samples."""
        t = time_grid(K, device=coef.device, dtype=coef.dtype)
        return self.basis.evaluate(coef, t)

    def decode_logits(self, coef: torch.Tensor, K: int) -> torch.Tensor:
        """(B, N_b, d) -> (B, K, vocab). Length K is chosen here."""
        return self.readout(self.signal_at(coef, K))

    def decode(self, coef: torch.Tensor, K: int) -> torch.Tensor:
        return self.decode_logits(coef, K).argmax(dim=-1)

    def reconstruct_logits(self, tokens: torch.Tensor, K_out: int | None = None) -> torch.Tensor:
        K_out = tokens.shape[1] if K_out is None else K_out
        return self.decode_logits(self.encode(tokens), K_out)


class _AttnCfg:
    def __init__(self, n_embd, n_head, dropout, density="query"):
        self.n_embd = n_embd
        self.n_head = n_head
        self.dropout = dropout
        self.density = density
        self.bias = True
        self.init_var = 0.01
        # Block / MLP read these
        self.n_layer = 1
