"""Train the signal codec, the conditional coefficient diffusion, and the canvas baselines.

    python train_signal.py --config configs/signal_small.yaml
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml

from data.seq_tasks import content_accuracy, exact_match, make_task, token_accuracy
from model.baselines import IndexSeq2Seq, MaskedCanvas
from model.diffusion import CoeffDenoiser, GaussianDiffusion, sample_coefficients
from model.signal_codec import SignalCodec


def load_cfg(path: str, overrides: list[str]) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for item in overrides:
        key, val = item.split("=", 1)
        cfg[key] = yaml.safe_load(val)
    return cfg


def cycle_lengths(lengths, step):
    return lengths[step % len(lengths)]


@torch.no_grad()
def eval_codec(codec, task, lengths, n, seed, device):
    codec.eval()
    rows = []
    g = torch.Generator().manual_seed(seed)
    for k_src in lengths:
        for k_tgt in lengths:
            batch = task.sample(n, k_src, k_tgt, generator=g)
            src = batch.src.to(device)
            tgt = batch.tgt.to(device)
            # Read the source signal out at the target length. No target tokens are given.
            pred = codec.decode(codec.encode(src), k_tgt)
            # For stretch and motif the target is aligned with the source in time, so this
            # source-only readout is the right check. Reverse needs the diffusion/transform,
            # so this metric is reported only as "source resampled", not as task accuracy.
            rows.append({
                "k_src": k_src, "k_tgt": k_tgt,
                "src_readout_acc": token_accuracy(pred, tgt),
                "src_readout_content": content_accuracy(pred, tgt),
            })
    codec.train()
    return rows


def train_codec(codec, task, cfg, device):
    opt = torch.optim.AdamW(codec.parameters(), lr=cfg["lr"])
    g = torch.Generator().manual_seed(cfg["seed"])
    lengths = list(cfg["lengths"])
    t0 = time.perf_counter()
    last = 0.0
    for step in range(cfg["codec_steps"]):
        k_src = cycle_lengths(lengths, step)
        k_tgt = cycle_lengths(lengths, step // len(lengths))
        batch = task.sample(cfg["batch_size"], k_src, k_tgt, generator=g)
        src, tgt = batch.src.to(device), batch.tgt.to(device)
        # Codec learns to represent a token sequence as a signal and to read that same
        # sequence back at its own length, and at another training length when the task
        # is time-aligned (stretch, motif). Reverse is not trained as a copy.
        loss_src = F.cross_entropy(
            codec.reconstruct_logits(src, k_src).reshape(-1, task.vocab_size), src.reshape(-1)
        )
        if task.name == "reverse":
            loss = loss_src + F.cross_entropy(
                codec.reconstruct_logits(tgt, k_tgt).reshape(-1, task.vocab_size), tgt.reshape(-1)
            )
        else:
            loss_cross = F.cross_entropy(
                codec.decode_logits(codec.encode(src), k_tgt).reshape(-1, task.vocab_size),
                tgt.reshape(-1),
            )
            loss = loss_src + loss_cross
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        last = loss.item()
        if step % 200 == 0:
            print(f"  codec {step:4d}  loss {last:.4f}  K {k_src}->{k_tgt}")
    return {"codec_loss": last, "codec_seconds": time.perf_counter() - t0}


def train_diffusion(codec, denoiser, diffusion, task, cfg, device):
    # Codec stays trainable so the readout can adapt, but the encoder of the source is shared.
    params = list(denoiser.parameters()) + list(codec.parameters())
    opt = torch.optim.AdamW(params, lr=cfg["lr"])
    g = torch.Generator().manual_seed(cfg["seed"] + 1)
    lengths = list(cfg["lengths"])
    t0 = time.perf_counter()
    last = 0.0
    for step in range(cfg["diffusion_steps_train"]):
        k_src = cycle_lengths(lengths, step)
        k_tgt = cycle_lengths(lengths, step + 1)
        batch = task.sample(cfg["batch_size"], k_src, k_tgt, generator=g)
        src, tgt = batch.src.to(device), batch.tgt.to(device)
        src_coef = codec.encode(src)
        with torch.no_grad():
            tgt_coef = codec.encode(tgt)
        noise = torch.randn_like(tgt_coef)
        t = torch.randint(0, diffusion.steps, (src.shape[0],), device=device)
        xt = diffusion.q_sample(tgt_coef, t, noise)
        x0_hat = denoiser(xt, t, src_coef)
        loss_diff = F.mse_loss(x0_hat, tgt_coef)
        # Token loss on the denoised signal. Coefficient MSE alone left the events
        # blurred into the background, because most positions are background.
        loss_tok = F.cross_entropy(
            codec.decode_logits(x0_hat, k_tgt).reshape(-1, task.vocab_size), tgt.reshape(-1)
        )
        loss = loss_diff + loss_tok
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        last = loss.item()
        if step % 200 == 0:
            print(f"  diff  {step:4d}  loss {last:.4f}  x0_mse {loss_diff.item():.4f}  K {k_src}->{k_tgt}")
    return {"diffusion_loss": last, "diffusion_seconds": time.perf_counter() - t0}


@torch.no_grad()
def eval_diffusion(codec, denoiser, diffusion, task, cfg, device):
    codec.eval(); denoiser.eval()
    rows = []
    g = torch.Generator().manual_seed(cfg["seed"] + 99)
    n = cfg["eval_size"]
    train_lengths = set(cfg["lengths"])
    for k_src in cfg["lengths"]:
        # One latent, one source rendering, one denoised signal. Length is chosen afterwards.
        latent = task.sample_latent(n, generator=g)
        src = task.render_src(latent, k_src).to(device)
        coef = sample_coefficients(diffusion, denoiser, codec.encode(src))
        for k_tgt in cfg["eval_lengths"]:
            tgt = task.render_tgt(latent, k_tgt).to(device)
            pred = codec.decode(coef, k_tgt)
            rows.append({
                "model": "signal_diffusion",
                "k_src": k_src, "k_tgt": k_tgt,
                "seen_length": k_tgt in train_lengths,
                "same_signal": True,
                "token_acc": token_accuracy(pred, tgt),
                "content_acc": content_accuracy(pred, tgt),
                "exact": exact_match(pred, tgt),
            })
    codec.train(); denoiser.train()
    return rows


def train_masked(task, cfg, device, k_canvas):
    model = MaskedCanvas(task.vocab_size, k_canvas, cfg["n_embd"], cfg["n_layer"], cfg["n_head"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"])
    g = torch.Generator().manual_seed(cfg["seed"] + 3)
    t0 = time.perf_counter()
    last = 0.0
    for step in range(cfg["baseline_steps"]):
        k_src = cycle_lengths(cfg["lengths"], step)
        batch = task.sample(cfg["batch_size"], k_src, k_canvas, generator=g)
        loss = model.loss(batch.src.to(device), batch.tgt.to(device))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        last = loss.item()
        if step % 200 == 0:
            print(f"  mask  {step:4d}  loss {last:.4f}  canvas {k_canvas}")
    return model, {"masked_loss": last, "masked_seconds": time.perf_counter() - t0}


@torch.no_grad()
def eval_masked(model, task, cfg, device):
    model.eval()
    rows = []
    g = torch.Generator().manual_seed(cfg["seed"] + 7)
    for k_src in cfg["lengths"]:
        for k_tgt in cfg["eval_lengths"]:
            batch = task.sample(cfg["eval_size"], k_src, k_tgt, generator=g)
            src = batch.src.to(device)
            if k_tgt != model.k_canvas:
                rows.append({
                    "model": "masked_canvas",
                    "k_src": k_src, "k_tgt": k_tgt,
                    "token_acc": None, "content_acc": None, "exact": None,
                    "note": f"canvas fixed at {model.k_canvas}; length {k_tgt} was not generated",
                })
                continue
            pred = model.generate(src)
            tgt = batch.tgt.to(device)
            rows.append({
                "model": "masked_canvas",
                "k_src": k_src, "k_tgt": k_tgt,
                "token_acc": token_accuracy(pred, tgt),
                "content_acc": content_accuracy(pred, tgt),
                "exact": exact_match(pred, tgt),
                "note": "",
            })
    return rows


def train_index(task, cfg, device):
    max_len = max(cfg["eval_lengths"])
    model = IndexSeq2Seq(task.vocab_size, max_len, cfg["n_embd"], cfg["n_layer"], cfg["n_head"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"])
    g = torch.Generator().manual_seed(cfg["seed"] + 5)
    t0 = time.perf_counter()
    last = 0.0
    for step in range(cfg["baseline_steps"]):
        k_src = cycle_lengths(cfg["lengths"], step)
        k_tgt = cycle_lengths(cfg["lengths"], step + 2)
        batch = task.sample(cfg["batch_size"], k_src, k_tgt, generator=g)
        loss = model.loss(batch.src.to(device), batch.tgt.to(device))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        last = loss.item()
        if step % 200 == 0:
            print(f"  index {step:4d}  loss {last:.4f}")
    return model, {"index_loss": last, "index_seconds": time.perf_counter() - t0}


@torch.no_grad()
def eval_index(model, task, cfg, device):
    model.eval()
    rows = []
    g = torch.Generator().manual_seed(cfg["seed"] + 11)
    train_lengths = set(cfg["lengths"])
    for k_src in cfg["lengths"]:
        for k_tgt in cfg["eval_lengths"]:
            batch = task.sample(cfg["eval_size"], k_src, k_tgt, generator=g)
            pred = model.generate(batch.src.to(device), k_tgt)
            tgt = batch.tgt.to(device)
            rows.append({
                "model": "index_seq2seq",
                "k_src": k_src, "k_tgt": k_tgt,
                "seen_length": k_tgt in train_lengths,
                "token_acc": token_accuracy(pred, tgt),
                "content_acc": content_accuracy(pred, tgt),
                "exact": exact_match(pred, tgt),
            })
    return rows


def run(cfg: dict) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg["seed"])
    task = make_task(cfg["task"], cfg["vocab_size"], cfg["n_events"])
    out = Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    print(f"task {task.name}  device {device}  vocab {task.vocab_size}")

    codec = SignalCodec(task.vocab_size, cfg["n_embd"], cfg["n_basis"],
                        cfg["n_layer"], cfg["n_head"]).to(device)
    diffusion = GaussianDiffusion(cfg["diffusion_steps"]).to(device)
    denoiser = CoeffDenoiser(cfg["n_basis"], cfg["n_embd"], n_layer=3, n_head=cfg["n_head"]).to(device)

    stats = {}
    stats.update(train_codec(codec, task, cfg, device))
    codec_rows = eval_codec(codec, task, cfg["lengths"], min(256, cfg["eval_size"]), cfg["seed"], device)
    stats.update(train_diffusion(codec, denoiser, diffusion, task, cfg, device))
    diff_rows = eval_diffusion(codec, denoiser, diffusion, task, cfg, device)

    canvas = max(cfg["lengths"])
    masked, st = train_masked(task, cfg, device, canvas)
    stats.update(st)
    mask_rows = eval_masked(masked, task, cfg, device)

    index, st = train_index(task, cfg, device)
    stats.update(st)
    index_rows = eval_index(index, task, cfg, device)

    result = {
        "config": cfg,
        "device": str(device),
        "stats": stats,
        "codec_source_readout": codec_rows,
        "diffusion": diff_rows,
        "masked_canvas": mask_rows,
        "index_seq2seq": index_rows,
        "params": {
            "codec": sum(p.numel() for p in codec.parameters()),
            "denoiser": sum(p.numel() for p in denoiser.parameters()),
            "masked": sum(p.numel() for p in masked.parameters()),
            "index": sum(p.numel() for p in index.parameters()),
        },
    }
    with open(out / "results.json", "w") as f:
        json.dump(result, f, indent=1)
    torch.save({
        "codec": codec.state_dict(),
        "denoiser": denoiser.state_dict(),
        "config": cfg,
    }, out / "model.pt")
    print(f"wrote {out / 'results.json'}")
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/signal_small.yaml")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    run(load_cfg(args.config, args.overrides))


if __name__ == "__main__":
    main()
