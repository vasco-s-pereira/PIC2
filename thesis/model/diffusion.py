"""DDPM utilities and a conditional denoiser over basis coefficients.

The diffused state is B in R^{N_b x d}, not a length-K token grid. N_b is the basis
size chosen for the signal representation. Sequence length is not an input here.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .attn_continuous import ContinuousBasis, ContinuousCoeffAttention
from .positional import TimeEncoding
from .signal_codec import _AttnCfg


def cosine_alpha_bar(steps: int, s: float = 0.008) -> torch.Tensor:
    t = torch.linspace(0, steps, steps + 1)
    f = torch.cos(((t / steps) + s) / (1 + s) * math.pi * 0.5) ** 2
    abar = f / f[0]
    return abar[1:].clamp(1e-5, 1 - 1e-5)


class GaussianDiffusion(nn.Module):
    def __init__(self, steps: int = 50):
        super().__init__()
        self.steps = steps
        abar = cosine_alpha_bar(steps)
        self.register_buffer("alpha_bar", abar)
        self.register_buffer("sqrt_ab", abar.sqrt())
        self.register_buffer("sqrt_1mab", (1 - abar).sqrt())

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        """t: (B,) long in [0, steps)."""
        a = self.sqrt_ab[t].view(-1, *([1] * (x0.ndim - 1)))
        s = self.sqrt_1mab[t].view(-1, *([1] * (x0.ndim - 1)))
        return a * x0 + s * noise

    def predict_x0(self, xt: torch.Tensor, t: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
        a = self.sqrt_ab[t].view(-1, *([1] * (xt.ndim - 1)))
        s = self.sqrt_1mab[t].view(-1, *([1] * (xt.ndim - 1)))
        return (xt - s * eps) / a.clamp_min(1e-4)


class ContinuousDecoderLayer(nn.Module):
    """nn.TransformerDecoderLayer (post-norm) with continuous attention in both places."""

    def __init__(self, n_embd: int, n_head: int, basis: ContinuousBasis, density: str = "keys"):
        super().__init__()
        cfg = _AttnCfg(n_embd, n_head, 0.0, density)
        self.self_attn = ContinuousCoeffAttention(cfg, basis)
        self.cross_attn = ContinuousCoeffAttention(cfg, basis)
        self.mlp = nn.Sequential(nn.Linear(n_embd, 4 * n_embd), nn.GELU(), nn.Linear(4 * n_embd, n_embd))
        self.ln1, self.ln2, self.ln3 = (nn.LayerNorm(n_embd) for _ in range(3))

    def forward(self, x: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        x = self.ln1(x + self.self_attn(x, x))
        x = self.ln2(x + self.cross_attn(x, memory))
        return self.ln3(x + self.mlp(x))


class CoeffDenoiser(nn.Module):
    """Predict clean target coefficients from a noisy copy, conditioned on the source.

    The network is trained to output x0, not the noise. At the last diffusion steps
    alpha_bar is tiny, and turning an epsilon error into x0 divides by sqrt(alpha_bar),
    which blew the sampled coefficients up by orders of magnitude in the first run.
    Predicting x0 avoids that division.

    Each basis coefficient is one position, placed at its basis center. Self-attention
    runs over those N_b positions. Cross-attention reads the source coefficients.
    Neither length is the token-sequence length.
    """

    def __init__(self, n_basis: int, n_embd: int, n_layer: int = 3, n_head: int = 4,
                 attention: str = "discrete", density: str = "keys"):
        super().__init__()
        if attention not in ("discrete", "continuous"):
            raise ValueError(f"attention must be discrete or continuous, got {attention!r}")
        self.attention = attention
        self.n_basis = n_basis
        self.n_embd = n_embd
        self.time_emb = nn.Sequential(
            nn.Linear(n_embd, n_embd), nn.SiLU(), nn.Linear(n_embd, n_embd)
        )
        self.pos = TimeEncoding(n_embd, n_freqs=8, max_freq=16.0)
        self.src_in = nn.Linear(n_embd, n_embd)
        self.tgt_in = nn.Linear(n_embd, n_embd)
        # Source coefficients are added onto the noisy target stream as well as being
        # the cross-attention memory. Without this, the first reverse run ignored the source.
        self.fuse = nn.Linear(2 * n_embd, n_embd)
        if attention == "continuous":
            basis = ContinuousBasis(n_basis)
            self.dec = nn.ModuleList(
                [ContinuousDecoderLayer(n_embd, n_head, basis, density) for _ in range(n_layer)]
            )
        else:
            layer = nn.TransformerDecoderLayer(
                d_model=n_embd, nhead=n_head, dim_feedforward=4 * n_embd,
                dropout=0.0, batch_first=True, activation="gelu",
            )
            self.dec = nn.TransformerDecoder(layer, num_layers=n_layer)
        self.out = nn.Linear(n_embd, n_embd)
        self.register_buffer("centers", torch.linspace(0, 1, n_basis), persistent=False)

    def _time(self, t: torch.Tensor) -> torch.Tensor:
        # sinusoidal embedding of the diffusion step, then a small MLP
        half = self.n_embd // 2
        freq = torch.exp(
            -math.log(10000) * torch.arange(half, device=t.device, dtype=torch.float32) / max(half - 1, 1)
        )
        ang = t.float()[:, None] * freq[None]
        emb = torch.cat([ang.sin(), ang.cos()], dim=-1)
        if emb.shape[-1] < self.n_embd:
            emb = F.pad(emb, (0, self.n_embd - emb.shape[-1]))
        return self.time_emb(emb)

    def forward(self, noisy: torch.Tensor, t: torch.Tensor, source: torch.Tensor) -> torch.Tensor:
        """noisy, source: (B, N_b, d); t: (B,) -> predicted clean coefficients (B, N_b, d)."""
        pos = self.pos(self.centers.to(dtype=noisy.dtype))[None]
        src = self.src_in(source) + pos
        tgt = self.fuse(torch.cat([self.tgt_in(noisy), src], dim=-1)) + pos + self._time(t)[:, None]
        if self.attention == "discrete":
            return self.out(self.dec(tgt, src))
        for layer in self.dec:
            tgt = layer(tgt, src)
        return self.out(tgt)


@torch.no_grad()
def sample_coefficients(diffusion: GaussianDiffusion, denoiser: CoeffDenoiser,
                        source: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
    """Ancestral sampling. Returns predicted clean coefficients (B, N_b, d)."""
    B, Nb, d = source.shape
    x = torch.randn(B, Nb, d, device=source.device)
    for step in reversed(range(diffusion.steps)):
        t = torch.full((B,), step, device=source.device, dtype=torch.long)
        x0 = denoiser(x, t, source).clamp(-8, 8)
        if step == 0:
            x = x0
            break
        abar_t = diffusion.alpha_bar[step]
        abar_prev = diffusion.alpha_bar[step - 1]
        alpha = abar_t / abar_prev
        beta = 1 - alpha
        # posterior mean of q(x_{t-1} | x_t, x0)
        mean = (abar_prev.sqrt() * beta / (1 - abar_t)) * x0 + (alpha.sqrt() * (1 - abar_prev) / (1 - abar_t)) * x
        var = (1 - abar_prev) / (1 - abar_t) * beta
        noise = torch.randn(x.shape, device=x.device)
        x = mean + var.clamp_min(0).sqrt() * noise
    return x
