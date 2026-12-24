"""Baselines that still commit to a token canvas.

MaskedCanvas: discrete masked diffusion on a fixed length K_canvas. The canvas length
is chosen at construction. Asking for a different output length is outside this model.

IndexSeq2Seq: encoder-decoder whose positions are token indices. It can be trained on
several lengths with padding, but a position is an index, not a time in [0, 1].
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class MaskedCanvas(nn.Module):
    def __init__(self, vocab_size: int, k_canvas: int, n_embd: int = 64,
                 n_layer: int = 2, n_head: int = 4):
        super().__init__()
        self.vocab_size = vocab_size
        self.mask_id = vocab_size          # extra mask token
        self.k_canvas = k_canvas
        self.src_emb = nn.Embedding(vocab_size, n_embd)
        self.tgt_emb = nn.Embedding(vocab_size + 1, n_embd)
        self.src_pos = nn.Embedding(512, n_embd)
        self.tgt_pos = nn.Embedding(k_canvas, n_embd)
        layer = nn.TransformerDecoderLayer(
            d_model=n_embd, nhead=n_head, dim_feedforward=4 * n_embd,
            dropout=0.0, batch_first=True, activation="gelu",
        )
        self.dec = nn.TransformerDecoder(layer, num_layers=n_layer)
        self.out = nn.Linear(n_embd, vocab_size)

    def logits(self, src: torch.Tensor, canvas: torch.Tensor) -> torch.Tensor:
        if canvas.shape[1] != self.k_canvas:
            raise ValueError(
                f"masked canvas length is fixed at {self.k_canvas}, got {canvas.shape[1]}"
            )
        b, ks = src.shape
        src_h = self.src_emb(src) + self.src_pos(torch.arange(ks, device=src.device))[None]
        tgt_h = self.tgt_emb(canvas) + self.tgt_pos(torch.arange(self.k_canvas, device=src.device))[None]
        h = self.dec(tgt_h, src_h)
        return self.out(h)

    def loss(self, src: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
        if tgt.shape[1] != self.k_canvas:
            raise ValueError("training targets must match the canvas length")
        b, k = tgt.shape
        # mask ratio uniform in (0, 1], at least one position
        u = torch.rand(b, 1, device=tgt.device)
        mask = torch.rand(b, k, device=tgt.device) < u.clamp_min(1.0 / k)
        empty = ~mask.any(dim=1)
        if empty.any():
            mask[empty, 0] = True
        canvas = torch.where(mask, torch.full_like(tgt, self.mask_id), tgt)
        logits = self.logits(src, canvas)
        return F.cross_entropy(logits[mask], tgt[mask])

    @torch.no_grad()
    def generate(self, src: torch.Tensor, steps: int = 8) -> torch.Tensor:
        canvas = torch.full((src.shape[0], self.k_canvas), self.mask_id,
                            device=src.device, dtype=torch.long)
        for s in range(steps):
            logits = self.logits(src, canvas)
            prob = logits.softmax(-1)
            conf, pred = prob.max(-1)
            canvas_new = torch.where(canvas == self.mask_id, pred, canvas)
            # remask the least confident fraction, leaving fewer masks each step
            still = (steps - s - 1) / steps
            n_mask = int(round(still * self.k_canvas))
            if n_mask > 0:
                conf = torch.where(canvas == self.mask_id, conf, torch.ones_like(conf))
                thresh = conf.kthvalue(n_mask, dim=1).values
                remask = (canvas == self.mask_id) & (conf <= thresh[:, None])
                canvas_new = torch.where(remask, torch.full_like(canvas_new, self.mask_id), canvas_new)
            canvas = canvas_new
        # fill any leftover masks
        if (canvas == self.mask_id).any():
            pred = self.logits(src, canvas).argmax(-1)
            canvas = torch.where(canvas == self.mask_id, pred, canvas)
        return canvas


class IndexSeq2Seq(nn.Module):
    def __init__(self, vocab_size: int, max_len: int, n_embd: int = 64,
                 n_layer: int = 2, n_head: int = 4):
        super().__init__()
        self.vocab_size = vocab_size
        self.max_len = max_len
        self.bos = vocab_size
        self.src_emb = nn.Embedding(vocab_size, n_embd)
        self.tgt_emb = nn.Embedding(vocab_size + 1, n_embd)
        self.pos = nn.Embedding(max_len + 1, n_embd)
        # The requested output length is an input. Index i is a different time at
        # each length, and the caller already knows K before generation starts.
        self.len_emb = nn.Embedding(max_len + 1, n_embd)
        self.enc = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(n_embd, n_head, 4 * n_embd, dropout=0.0,
                                       batch_first=True, activation="gelu"),
            num_layers=n_layer,
        )
        self.dec = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(n_embd, n_head, 4 * n_embd, dropout=0.0,
                                       batch_first=True, activation="gelu"),
            num_layers=n_layer,
        )
        self.out = nn.Linear(n_embd, vocab_size)

    def _src(self, src):
        idx = torch.arange(src.shape[1], device=src.device)
        return self.enc(self.src_emb(src) + self.pos(idx)[None])

    def logits(self, src: torch.Tensor, tgt_in: torch.Tensor, k_tgt: int) -> torch.Tensor:
        if k_tgt > self.max_len:
            raise ValueError(f"index decoder max length is {self.max_len}, got {k_tgt}")
        mem = self._src(src)
        idx = torch.arange(tgt_in.shape[1], device=src.device)
        length = torch.full((src.shape[0],), k_tgt, device=src.device, dtype=torch.long)
        h = self.tgt_emb(tgt_in) + self.pos(idx)[None] + self.len_emb(length)[:, None]
        causal = nn.Transformer.generate_square_subsequent_mask(tgt_in.shape[1], device=src.device)
        out = self.dec(h, mem, tgt_mask=causal)
        return self.out(out)

    def teacher_forced_logits(self, src: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
        bos = torch.full((tgt.shape[0], 1), self.bos, device=tgt.device, dtype=torch.long)
        return self.logits(src, torch.cat([bos, tgt[:, :-1]], dim=1), tgt.shape[1])

    def loss(self, src: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
        logits = self.teacher_forced_logits(src, tgt)
        return F.cross_entropy(logits.reshape(-1, self.vocab_size), tgt.reshape(-1))

    @torch.no_grad()
    def generate(self, src: torch.Tensor, K: int) -> torch.Tensor:
        if K > self.max_len:
            raise ValueError(f"index decoder max length is {self.max_len}, got {K}")
        ys = torch.full((src.shape[0], 1), self.bos, device=src.device, dtype=torch.long)
        for _ in range(K):
            nxt = self.logits(src, ys, K)[:, -1].argmax(-1, keepdim=True)
            ys = torch.cat([ys, nxt], dim=1)
        return ys[:, 1:]
