"""Continuous attention (Martins et al. 2020; infinity-former, Martins et al. 2022, Sec. 3).

The K hidden states are turned into a continuous signal X_bar(t) = B^T psi(t) by ridge
regression on N_b Gaussian basis functions; each query attends with a Gaussian density
p_i = N(mu_i, sigma_i^2) over t in [0, 1] and reads out z_i = V^T E_{p_i}[psi(t)], which has
a closed form. Cost is O(K N_b d) instead of O(K^2 d).

How (mu_i, sigma_i^2) are obtained is set by `density`:

- "keys": the infinity-former. The query is compared with keys computed from the signal,
  s_i = K_h q_i / sqrt(d_h) in R^{N_b} with K_h = B W^K, and mu and sigma^2 are affine
  maps of s_i. The attended position therefore depends on the content of the signal.
- "query": mu and sigma^2 are affine maps of the query alone, close to the text
  classifier of Martins et al. 2020, which maps one document vector to (mu, sigma^2).
  A query cannot search the signal for content. Runs before this option existed use it.
- "none": no attention (the block keeps its MLP). Ablation only.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .positional import LAYOUT, basis_centers, time_grid


def gaussian_pdf(x: torch.Tensor, mean: torch.Tensor, var) -> torch.Tensor:
    return torch.exp(-0.5 * (x - mean) ** 2 / var) / (2 * math.pi * var) ** 0.5


def inverse_softplus(y: float) -> float:
    return y + math.log(-math.expm1(-y))


class ContinuousBasis(nn.Module):
    """psi_j(t) = N(t; c_j, s^2), c_j equispaced in [0, 1]. Shared by all layers and heads."""

    def __init__(self, n_basis: int = 32, sigma: float | None = None, ridge: float = 1e-3):
        super().__init__()
        self.n_basis = n_basis
        self.sigma = float(sigma) if sigma is not None else 1.0 / n_basis
        self.ridge = float(ridge)
        self.register_buffer("centers", basis_centers(n_basis), persistent=False)
        self._G_cache: dict = {}

    def psi(self, t: torch.Tensor) -> torch.Tensor:
        """(...,) -> (..., N_b)."""
        return gaussian_pdf(t[..., None], self.centers.to(t.dtype), self.sigma ** 2)

    def G(self, K: int, device, dtype) -> torch.Tensor:
        """G_K = (F F^T + lambda I)^{-1} F, (N_b, K); depends only on K."""
        key = (K, str(device), dtype, LAYOUT["centred"])
        if key not in self._G_cache:
            t = time_grid(K, device=device, dtype=torch.float64)
            Fm = self.psi(t).T                                            # (N_b, K)
            A = Fm @ Fm.T + self.ridge * torch.eye(self.n_basis, device=device, dtype=torch.float64)
            self._G_cache[key] = torch.linalg.solve(A, Fm).to(dtype)
        return self._G_cache[key]

    def fit(self, X: torch.Tensor) -> torch.Tensor:
        """Ridge coefficients B for X on the grid t_i = i/K: (Bsz, K, d) -> (Bsz, N_b, d)."""
        return torch.einsum("nk,bkd->bnd", self.G(X.shape[1], X.device, X.dtype), X)

    def evaluate(self, Bcoef: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """X_bar(t) = B^T psi(t): (Bsz, N_b, d), (T,) -> (Bsz, T, d)."""
        return torch.einsum("tn,bnd->btd", self.psi(t.to(Bcoef.dtype)), Bcoef)

    def expected_psi(self, mu: torch.Tensor, var: torch.Tensor) -> torch.Tensor:
        """E_{N(t; mu, var)}[psi_j(t)] = N(mu; c_j, var + s^2), ignoring truncation to [0, 1]."""
        return gaussian_pdf(mu[..., None], self.centers.to(mu.dtype), var[..., None] + self.sigma ** 2)


DENSITIES = ("keys", "query", "none")


class ContinuousSelfAttention(nn.Module):
    def __init__(self, cfg, basis: ContinuousBasis):
        super().__init__()
        # A config without the field is an earlier run, which used the query-only density.
        self.density = getattr(cfg, "density", "query")
        if self.density not in DENSITIES:
            raise ValueError(f"density must be one of {DENSITIES}, got {self.density!r}")
        assert cfg.n_embd % cfg.n_head == 0
        self.n_head = cfg.n_head
        dh = cfg.n_embd // cfg.n_head
        self.basis = basis
        self.q = nn.Linear(cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        self.v = nn.Linear(cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        self.c_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        self.resid_dropout = nn.Dropout(cfg.dropout)
        # Per-head affine maps to (mu, sigma^2). Their input is the vector of N_b key scores
        # for "keys", and the query itself (d_h) for "query".
        n_in = basis.n_basis if self.density == "keys" else dh
        if self.density == "keys":
            # No bias: fitting the projected states then equals projecting the coefficients.
            self.k = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.w_mu = nn.Parameter(torch.randn(cfg.n_head, n_in) / math.sqrt(n_in))
        self.b_mu = nn.Parameter(torch.zeros(cfg.n_head))
        self.w_var = nn.Parameter(torch.randn(cfg.n_head, n_in) / math.sqrt(n_in))
        self.b_var = nn.Parameter(torch.full((cfg.n_head,), inverse_softplus(cfg.init_var)))
        self.record = False
        self.last_mu = self.last_var = None

    def density_params(self, a: torch.Tensor):
        """a: (Bsz, H, T, n_in), key scores or queries -> mu, sigma^2 each (Bsz, H, T)."""
        mu = torch.sigmoid(torch.einsum("bhtd,hd->bht", a, self.w_mu) + self.b_mu[:, None])
        var = F.softplus(torch.einsum("bhtd,hd->bht", a, self.w_var) + self.b_var[:, None])
        return mu, var

    def _heads(self, x: torch.Tensor) -> torch.Tensor:
        """(Bsz, L, d) -> (Bsz, H, L, d_h)."""
        return x.view(x.shape[0], x.shape[1], self.n_head, -1).transpose(1, 2)

    def attend(self, x: torch.Tensor, v_coef: torch.Tensor, k_coef: torch.Tensor | None):
        """Queries from x: (Bsz, T, d); value and key signals as coefficients (Bsz, N_b, d)."""
        q = self._heads(self.q(x))                                        # (Bsz, H, T, dh)
        if self.density == "keys":
            q = q @ self._heads(k_coef).transpose(-1, -2) / math.sqrt(q.shape[-1])  # (.., T, N_b)
        mu, var = self.density_params(q)
        if self.record:
            self.last_mu, self.last_var = mu.detach(), var.detach()
        w = self.basis.expected_psi(mu, var)                              # (Bsz, H, T, N_b)
        z = w @ self._heads(v_coef)                                       # (Bsz, H, T, dh)
        return self.resid_dropout(self.c_proj(z.transpose(1, 2).reshape(x.shape)))

    def forward(self, x: torch.Tensor, n_prefix: int = 0) -> torch.Tensor:
        """x: (Bsz, n_prefix + K, d). Prefix tokens (e.g. [CLS]) query but are not part of the signal."""
        if self.density == "none":
            return torch.zeros_like(x)
        states = x[:, n_prefix:]
        k_coef = self.basis.fit(self.k(states)) if self.density == "keys" else None
        return self.attend(x, self.basis.fit(self.v(states)), k_coef)


class ContinuousCoeffAttention(ContinuousSelfAttention):
    """The same attention when the memory is already a signal, given by its coefficients.

    Used inside the denoiser: no ridge fit is needed. Values are divided by N_b because
    sum_j psi_j(t) is about N_b, a factor the ridge fit would otherwise absorb.
    """

    def forward(self, x: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        k_coef = self.k(memory) if self.density == "keys" else None
        return self.attend(x, self.v(memory) / self.basis.n_basis, k_coef)
