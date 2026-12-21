"""Predict the readout length from a source signal.

The length is a property of the content only on the length-cued tasks, where the first
event label selects one of a fixed list of lengths. The head reads the source
coefficients and returns a distribution over that list. The chosen length is then an
argument to the readout, the same way a caller-chosen length is.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class LengthHead(nn.Module):
    def __init__(self, n_embd: int, n_choices: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, n_embd),
            nn.GELU(),
            nn.Linear(n_embd, n_choices),
        )

    def forward(self, coef: torch.Tensor) -> torch.Tensor:
        # coef: (B, N_b, d). Mean over basis coefficients is a length-free summary.
        return self.net(coef.mean(dim=1))
