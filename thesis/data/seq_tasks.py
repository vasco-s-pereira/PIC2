"""Synthetic sequence-to-sequence tasks whose content lives in continuous time.

A latent example is a function of t in [0, 1]. Rendering that function at length K
places token i at t_i = i / K. The same latent can therefore be rendered at a source
length and at a different target length. Token indices move when the length changes;
the underlying times do not. That is the distinction the signal model is meant to use.

By default, length is not stored in the latent. A caller that wants tokens chooses K at
render time, which is the readout protocol: denoise the signal first, then ask for a length.
When `length_choices` is set on motif or reverse, the first event label selects the target
length, so a model can predict length from the content instead of being told.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch


def time_grid(K: int) -> torch.Tensor:
    return torch.arange(K, dtype=torch.float32) / K


@dataclass
class SeqBatch:
    src: torch.Tensor          # (B, K_src) long
    tgt: torch.Tensor          # (B, K_tgt) long
    k_src: int
    k_tgt: int
    task: str


class SeqTask:
    name: str
    vocab_size: int

    def sample_latent(self, batch: int, generator: torch.Generator | None = None) -> dict:
        raise NotImplementedError

    def render_src(self, latent: dict, K: int) -> torch.Tensor:
        raise NotImplementedError

    def render_tgt(self, latent: dict, K: int) -> torch.Tensor:
        raise NotImplementedError

    def sample(self, batch: int, k_src: int, k_tgt: int,
               generator: torch.Generator | None = None) -> SeqBatch:
        latent = self.sample_latent(batch, generator)
        return SeqBatch(self.render_src(latent, k_src), self.render_tgt(latent, k_tgt),
                        k_src, k_tgt, self.name)


class StretchTask(SeqTask):
    """Target is the source ramp, re-read at a possibly different length.

    token(t) = 1 + floor(t * (V - 1)), clipped. Index i holds a different token when K changes.
    """

    def __init__(self, vocab_size: int = 8):
        if vocab_size < 3:
            raise ValueError("stretch needs vocab_size >= 3")
        self.vocab_size = vocab_size
        self.name = "stretch"

    def sample_latent(self, batch, generator=None):
        # The ramp is deterministic. The latent only records the batch size.
        return {"batch": batch}

    def _render(self, K: int, batch: int) -> torch.Tensor:
        t = time_grid(K)
        tok = 1 + torch.floor(t * (self.vocab_size - 1)).long().clamp(max=self.vocab_size - 2)
        return tok.unsqueeze(0).expand(batch, -1).contiguous()

    def render_src(self, latent, K):
        return self._render(K, latent["batch"])

    def render_tgt(self, latent, K):
        return self._render(K, latent["batch"])


class MotifTask(SeqTask):
    """A few labelled events at continuous times, painted onto the token grid.

    Token 0 is background. Event tokens are 1 .. vocab_size-1. `reverse` mirrors event
    times, so the target is not a time-aligned copy of the source.
    """

    def __init__(self, vocab_size: int = 6, n_events: int = 3, width: float = 0.045,
                 reverse: bool = False, seed_sep: float = 0.12,
                 length_choices: list[int] | None = None):
        if vocab_size < 3:
            raise ValueError("motif needs vocab_size >= 3")
        self.vocab_size = vocab_size
        self.n_events = n_events
        self.width = width
        self.reverse = reverse
        self.seed_sep = seed_sep
        self.name = "reverse" if reverse else "motif"
        # When set, the first event label selects the target length. Length is then
        # a property of the content, so a model can predict it instead of being told.
        self.length_choices = list(length_choices) if length_choices else None
        if self.length_choices and vocab_size - 1 < len(self.length_choices):
            raise ValueError("need one non-background token per length choice")

    def sample_latent(self, batch, generator=None):
        # Rejection-free separated times: start from sorted uniforms, then push apart.
        raw = torch.rand(batch, self.n_events, generator=generator)
        times = 0.08 + 0.84 * raw.sort(dim=-1).values
        for _ in range(8):
            gap = times[:, 1:] - times[:, :-1]
            push = (self.seed_sep - gap).clamp_min(0) * 0.5
            times[:, 1:] = times[:, 1:] + push
            times[:, :-1] = times[:, :-1] - push
            times.clamp_(0.06, 0.94)
        labels = torch.randint(1, self.vocab_size, (batch, self.n_events), generator=generator)
        latent = {"times": times, "labels": labels}
        if self.length_choices:
            choice = torch.randint(0, len(self.length_choices), (batch,), generator=generator)
            labels[:, 0] = choice + 1
            latent["k_tgt"] = torch.tensor(self.length_choices)[choice]
        return latent

    def target_length(self, latent: dict) -> torch.Tensor:
        if "k_tgt" not in latent:
            raise ValueError("this task does not encode a target length in the latent")
        return latent["k_tgt"]

    def sample_latent_for_length(self, batch: int, k_tgt: int,
                                 generator: torch.Generator | None = None) -> dict:
        """Latent whose first label encodes `k_tgt`. Other events stay random."""
        if not self.length_choices or k_tgt not in self.length_choices:
            raise ValueError(f"length {k_tgt} is not one of {self.length_choices}")
        latent = self.sample_latent(batch, generator)
        choice = self.length_choices.index(k_tgt)
        latent["labels"][:, 0] = choice + 1
        latent["k_tgt"] = torch.full((batch,), k_tgt, dtype=torch.long)
        return latent

    def _paint(self, times: torch.Tensor, labels: torch.Tensor, K: int) -> torch.Tensor:
        t = time_grid(K)                                   # (K,)
        # (B, K, E) distance from each position to each event
        dist = (t[None, :, None] - times[:, None, :]).abs()
        nearest = dist.argmin(dim=-1)                      # (B, K)
        dmin = dist.gather(-1, nearest.unsqueeze(-1)).squeeze(-1)
        lab = labels.gather(1, nearest)
        return torch.where(dmin <= self.width, lab, torch.zeros_like(lab))

    def render_src(self, latent, K):
        return self._paint(latent["times"], latent["labels"], K)

    def render_tgt(self, latent, K):
        times = (1.0 - latent["times"]) if self.reverse else latent["times"]
        return self._paint(times, latent["labels"], K)


def make_task(name: str, vocab_size: int = 6, n_events: int = 3,
              length_choices: list[int] | None = None) -> SeqTask:
    if name == "stretch":
        return StretchTask(vocab_size=max(vocab_size, 8))
    if name == "motif":
        return MotifTask(vocab_size=vocab_size, n_events=n_events, reverse=False,
                         length_choices=length_choices)
    if name == "reverse":
        return MotifTask(vocab_size=vocab_size, n_events=n_events, reverse=True,
                         length_choices=length_choices)
    raise ValueError(f"unknown seq task {name!r}")


def token_accuracy(pred: torch.Tensor, tgt: torch.Tensor) -> float:
    return (pred == tgt).float().mean().item()


def exact_match(pred: torch.Tensor, tgt: torch.Tensor) -> float:
    return (pred == tgt).all(dim=-1).float().mean().item()


def content_accuracy(pred: torch.Tensor, tgt: torch.Tensor) -> float:
    """Accuracy on positions where the target is not background (token 0).

    Stretch has no background, so this equals token accuracy there.
    """
    mask = tgt != 0
    if mask.sum() == 0:
        return token_accuracy(pred, tgt)
    return (pred[mask] == tgt[mask]).float().mean().item()
