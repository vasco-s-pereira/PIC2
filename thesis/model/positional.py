import math

import torch
import torch.nn as nn


# Where tokens and basis functions sit on [0, 1]. "left" (the default): t_i = i/K and
# centres from 0 to 1 inclusive, so no token sits at t = 1. "centred": t_i = (i + 1/2)/K
# and c_j = (j + 1/2)/N_b, symmetric at both ends. One setting per process, set once.
LAYOUT = {"centred": False}


def set_layout(name: str) -> None:
    if name not in ("left", "centred"):
        raise ValueError(f"grid must be left or centred, got {name!r}")
    LAYOUT["centred"] = name == "centred"


def time_grid(K: int, device=None, dtype=torch.float32) -> torch.Tensor:
    """Token times; the same grid the data generator uses."""
    i = torch.arange(K, device=device, dtype=dtype)
    return (i + 0.5) / K if LAYOUT["centred"] else i / K


def basis_centers(n: int, device=None, dtype=torch.float32) -> torch.Tensor:
    if LAYOUT["centred"]:
        return (torch.arange(n, device=device, dtype=dtype) + 0.5) / n
    return torch.linspace(0, 1, n, device=device, dtype=dtype)


class TimeEncoding(nn.Module):
    """pos(t) = Linear([sin(w_k t), cos(w_k t)]_k), w_k geometric in [pi, pi * max_freq].

    Depends only on t in [0, 1], never on the absolute index, so it is defined for any K.
    """

    def __init__(self, n_embd: int, n_freqs: int = 16, max_freq: float = 32.0):
        super().__init__()
        freqs = math.pi * torch.logspace(0, math.log2(max_freq), n_freqs, base=2.0)
        self.register_buffer("freqs", freqs, persistent=False)
        self.proj = nn.Linear(2 * n_freqs, n_embd)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        ang = t[:, None] * self.freqs[None, :]
        return self.proj(torch.cat([ang.sin(), ang.cos()], dim=-1))
