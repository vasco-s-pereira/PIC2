"""Can a query find an event by its content, when its position changes in every example?

    python experiments/content_lookup.py --seeds 0 1 2

A signal holds 4 events at random, separated times. Each event has a name (a random
permutation of 4 names) and a value (one of 5). A prefix token asks for one name, and the
answer is that event's value. One attention layer has to do the lookup, so the attended
position must depend on the signal. Chance is 0.2. Lengths 32 (trained) and 64 (unseen).

Run with 1 and 4 heads. With as many heads as events, a query-only density has a way
around the search: each head reads a fixed region and the MLP picks the right event.
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from model.attn_continuous import ContinuousBasis, ContinuousSelfAttention  # noqa: E402
from model.attn_discrete import DiscreteSelfAttention  # noqa: E402
from model.blocks import Block  # noqa: E402
from model.positional import TimeEncoding, time_grid  # noqa: E402

N_EVENTS, N_VALUES, WIDTH = 4, 5, 0.06


def sample(batch, K, g):
    # Sorted times at least 0.2 apart: uniform slack, plus fixed gaps.
    slack = torch.rand(batch, N_EVENTS, generator=g).sort(-1).values * 0.28
    times = 0.06 + slack + 0.2 * torch.arange(N_EVENTS)
    names = torch.rand(batch, N_EVENTS, generator=g).argsort(-1)
    values = torch.randint(0, N_VALUES, (batch, N_EVENTS), generator=g)
    ask = torch.randint(0, N_EVENTS, (batch,), generator=g)
    dist = (time_grid(K)[None, :, None] - times[:, None]).abs()
    dmin, near = dist.min(-1)
    on = dmin <= WIDTH
    name = torch.where(on, names.gather(1, near), N_EVENTS)      # last index is background
    value = torch.where(on, values.gather(1, near), N_VALUES)
    answer = values.gather(1, (names == ask[:, None]).int().argmax(-1, keepdim=True)).squeeze(1)
    return name, value, ask, answer


class Lookup(nn.Module):
    def __init__(self, attention: str, d: int = 64, n_head: int = 4, n_basis: int = 32):
        super().__init__()
        cfg = SimpleNamespace(n_embd=d, n_head=n_head, bias=True, dropout=0.0, init_var=0.01,
                              density=attention)
        attn = (DiscreteSelfAttention(cfg) if attention == "discrete"
                else ContinuousSelfAttention(cfg, ContinuousBasis(n_basis)))
        self.name = nn.Embedding(N_EVENTS + 1, d)
        self.value = nn.Embedding(N_VALUES + 1, d)
        self.ask = nn.Embedding(N_EVENTS, d)
        self.pos = TimeEncoding(d)
        self.block = Block(cfg, attn)
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, N_VALUES))

    def forward(self, name, value, ask):
        x = self.name(name) + self.value(value) + self.pos(time_grid(name.shape[1]))[None]
        x = torch.cat([self.ask(ask)[:, None], x], dim=1)
        return self.out(self.block(x, n_prefix=1)[:, 0])


def run(attention, n_head, seed, steps):
    torch.manual_seed(seed)
    model = Lookup(attention, n_head=n_head)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    g = torch.Generator().manual_seed(seed + 1)
    for _ in range(steps):
        *inp, y = sample(128, 32, g)
        loss = F.cross_entropy(model(*inp), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    g = torch.Generator().manual_seed(seed + 1000)
    acc = {}
    with torch.no_grad():
        for K in (32, 64):
            *inp, y = sample(4096, K, g)
            acc[f"acc_k{K}"] = (model(*inp).argmax(-1) == y).float().mean().item()
    return acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--steps", type=int, default=3000)
    args = ap.parse_args()
    table = {}
    for n_head in (1, 4):
        for attention in ("discrete", "query", "keys"):
            runs = [run(attention, n_head, s, args.steps) for s in args.seeds]
            row = {k: [r[k] for r in runs] for k in runs[0]}
            table[f"{attention}/heads{n_head}"] = row
            print(f"{attention:9s}heads={n_head}", {
                k: f"{st.mean(v):.3f}±{st.stdev(v) if len(v) > 1 else 0:.3f}" for k, v in row.items()}, flush=True)
    (ROOT / "experiments/out/content_lookup.json").write_text(
        json.dumps({"steps": args.steps, "seeds": args.seeds, "results": table}, indent=1))


if __name__ == "__main__":
    main()
