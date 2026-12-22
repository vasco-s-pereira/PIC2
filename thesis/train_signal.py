"""Train the signal codec, the conditional coefficient diffusion, and the canvas baselines.

    python train_signal.py --config configs/signal_small.yaml
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml

from data.seq_tasks import content_accuracy, exact_match, make_task, token_accuracy
from model.baselines import IndexSeq2Seq, MaskedCanvas
from model.diffusion import CoeffDenoiser, GaussianDiffusion, sample_coefficients
from model.length_head import LengthHead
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


def length_choices(cfg) -> list[int] | None:
    if cfg.get("length_from_content"):
        return list(cfg["eval_lengths"])
    return None


def make_cfg_task(cfg):
    return make_task(cfg["task"], cfg["vocab_size"], cfg["n_events"], length_choices(cfg))


def draw_pair(task, batch, k_src, k_tgt, generator):
    """Source and target tokens. Length-cued tasks force the latent to encode k_tgt."""
    if getattr(task, "length_choices", None):
        latent = task.sample_latent_for_length(batch, k_tgt, generator)
    else:
        latent = task.sample_latent(batch, generator)
    return task.render_src(latent, k_src), task.render_tgt(latent, k_tgt), latent


def center_loss(logits, times, labels):
    """Penalize the predicted time of each labelled event.

    Event centers are a probability-weighted average of the readout grid. A half-token
    shift can leave content accuracy high and still break an exact match.
    """
    K = logits.shape[1]
    t = torch.arange(K, device=logits.device, dtype=logits.dtype) / K
    prob = logits.softmax(-1)
    total = logits.new_zeros(())
    for e in range(labels.shape[1]):
        lab = labels[:, e]
        p = prob.gather(-1, lab[:, None, None].expand(-1, K, 1)).squeeze(-1)
        center = (p * t).sum(-1) / p.sum(-1).clamp_min(1e-6)
        total = total + (center - times[:, e]).abs().mean()
    return total / labels.shape[1]


def token_loss(logits, tgt, boundary_weight: float):
    """Cross-entropy, optionally upweighting positions where the target token changes."""
    per = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1), reduction="none"
    ).view_as(tgt)
    if boundary_weight == 1.0:
        return per.mean()
    edge = torch.zeros_like(tgt, dtype=torch.bool)
    edge[:, 1:] |= tgt[:, 1:] != tgt[:, :-1]
    edge[:, :-1] |= tgt[:, :-1] != tgt[:, 1:]
    weight = torch.where(edge, torch.full_like(per, boundary_weight), torch.ones_like(per))
    return (per * weight).sum() / weight.sum()


def error_breakdown(pred: torch.Tensor, tgt: torch.Tensor) -> dict:
    """Why a sequence misses an exact match: how many tokens, and whether they sit on a boundary."""
    err = pred != tgt
    edge = torch.zeros_like(tgt, dtype=torch.bool)
    if tgt.shape[1] > 1:
        edge[:, 1:] |= tgt[:, 1:] != tgt[:, :-1]
        edge[:, :-1] |= tgt[:, :-1] != tgt[:, 1:]
    n_err = int(err.sum().item())
    boundary_err = int((err & edge).sum().item())
    hamming = err.float().sum(dim=-1)
    missed = hamming > 0
    return {
        "mean_errors": hamming.mean().item(),
        "mean_hamming_if_wrong": hamming[missed].mean().item() if missed.any() else 0.0,
        "boundary_error_frac": (boundary_err / n_err) if n_err else 0.0,
        "frac_exact": (~missed).float().mean().item(),
    }


@torch.no_grad()
def eval_codec(codec, task, lengths, n, seed, device):
    codec.eval()
    rows = []
    g = torch.Generator().manual_seed(seed)
    for k_src in lengths:
        for k_tgt in lengths:
            src, tgt, _ = draw_pair(task, n, k_src, k_tgt, g)
            src, tgt = src.to(device), tgt.to(device)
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
        src, tgt, _ = draw_pair(task, cfg["batch_size"], k_src, k_tgt, g)
        src, tgt = src.to(device), tgt.to(device)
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


def train_diffusion(codec, denoiser, diffusion, task, cfg, device, length_head=None):
    # By default the codec stays trainable so the readout can adapt. Freezing it keeps
    # the coefficient target fixed, which is the check for the reverse seed collapse.
    if cfg.get("freeze_codec"):
        codec.eval()
        for p in codec.parameters():
            p.requires_grad_(False)
        params = list(denoiser.parameters())
    else:
        params = list(denoiser.parameters()) + list(codec.parameters())
    if length_head is not None:
        params += list(length_head.parameters())
    opt = torch.optim.AdamW(params, lr=cfg["lr"])
    g = torch.Generator().manual_seed(cfg["seed"] + 1)
    lengths = list(cfg["lengths"])
    # Length-cued runs must also see the lengths the head is asked to predict.
    tgt_lengths = list(cfg["eval_lengths"]) if length_head is not None else lengths
    boundary_weight = float(cfg.get("boundary_weight", 1.0))
    t0 = time.perf_counter()
    last = 0.0
    for step in range(cfg["diffusion_steps_train"]):
        k_src = cycle_lengths(lengths, step)
        k_tgt = cycle_lengths(tgt_lengths, step + 1)
        src, tgt, latent = draw_pair(task, cfg["batch_size"], k_src, k_tgt, g)
        src, tgt = src.to(device), tgt.to(device)
        # The coefficient target is otherwise encode(render at k_tgt), so the same
        # latent becomes a different tensor when the training length changes.
        # A fixed render length keeps that target still. Length 40 stays unseen.
        coef_render = cfg.get("coef_render")
        if coef_render is not None and int(coef_render) == 40:
            raise ValueError("length 40 must stay unseen during training")
        tgt_for_coef = tgt if coef_render is None else task.render_tgt(latent, int(coef_render)).to(device)
        if cfg.get("freeze_codec"):
            with torch.no_grad():
                src_coef = codec.encode(src)
                tgt_coef = codec.encode(tgt_for_coef)
        else:
            src_coef = codec.encode(src)
            with torch.no_grad():
                tgt_coef = codec.encode(tgt_for_coef)
        noise = torch.randn_like(tgt_coef)
        t = torch.randint(0, diffusion.steps, (src.shape[0],), device=device)
        xt = diffusion.q_sample(tgt_coef, t, noise)
        x0_hat = denoiser(xt, t, src_coef)
        loss_diff = F.mse_loss(x0_hat, tgt_coef)
        # Token loss on the denoised signal. Coefficient MSE alone left the events
        # blurred into the background, because most positions are background.
        # If the codec is frozen, gradients still flow from this loss into x0_hat.
        loss_tok = token_loss(codec.decode_logits(x0_hat, k_tgt), tgt, boundary_weight)
        mse_weight = float(cfg.get("mse_weight", 1.0))
        loss = mse_weight * loss_diff + loss_tok
        # Training lengths 16, 24 and 32 supervise only 8 of the 40 length-40 times.
        # Extra readout lengths, still excluding 40, constrain the signal between those grids.
        for k_aux in cfg.get("aux_readout") or []:
            if int(k_aux) == 40:
                raise ValueError("length 40 must stay unseen during training")
            tgt_aux = task.render_tgt(latent, int(k_aux)).to(device)
            loss = loss + token_loss(codec.decode_logits(x0_hat, int(k_aux)), tgt_aux, boundary_weight)
        identity_weight = float(cfg.get("identity_weight", 0.0))
        if identity_weight:
            # A clean coefficient tensor should survive one denoiser pass. Without this,
            # t=0 already moves a true length-40 code off its event centers.
            t_clean = torch.zeros(src.shape[0], device=device, dtype=torch.long)
            x0_id = denoiser(tgt_coef, t_clean, src_coef)
            loss = loss + identity_weight * F.mse_loss(x0_id, tgt_coef)
            loss = loss + identity_weight * token_loss(
                codec.decode_logits(x0_id, k_tgt), tgt, boundary_weight
            )
        # Diffusion training otherwise lets the codec forget how to reconstruct tokens.
        # On reverse that collapse coincided with the failed seeds; on motif the same
        # codec, after training, could no longer read an event boundary back exactly.
        recon_weight = float(cfg.get("recon_weight", 0.0))
        if recon_weight and not cfg.get("freeze_codec"):
            loss_recon = F.cross_entropy(
                codec.reconstruct_logits(src, k_src).reshape(-1, task.vocab_size), src.reshape(-1)
            ) + F.cross_entropy(
                codec.reconstruct_logits(tgt, k_tgt).reshape(-1, task.vocab_size), tgt.reshape(-1)
            )
            loss = loss + recon_weight * loss_recon
        center_weight = float(cfg.get("center_weight", 0.0))
        if center_weight and "times" in latent:
            times = latent["times"].to(device)
            if getattr(task, "reverse", False):
                times = 1.0 - times
            loss = loss + center_weight * center_loss(
                codec.decode_logits(x0_hat, k_tgt), times, latent["labels"].to(device)
            )
        if length_head is not None:
            choice = task.length_choices.index(k_tgt)
            target = torch.full((src.shape[0],), choice, device=device, dtype=torch.long)
            loss = loss + F.cross_entropy(length_head(src_coef), target)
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
        # On a length-cued task the latent already names one target length, so that
        # source is only scored at the length the content asks for.
        if getattr(task, "length_choices", None):
            for k_tgt in cfg["eval_lengths"]:
                latent = task.sample_latent_for_length(n, k_tgt, g)
                src = task.render_src(latent, k_src).to(device)
                coef = sample_coefficients(diffusion, denoiser, codec.encode(src))
                tgt = task.render_tgt(latent, k_tgt).to(device)
                pred = codec.decode(coef, k_tgt)
                row = {
                    "model": "signal_diffusion",
                    "k_src": k_src, "k_tgt": k_tgt,
                    "seen_length": k_tgt in train_lengths,
                    "same_signal": False,
                    "token_acc": token_accuracy(pred, tgt),
                    "content_acc": content_accuracy(pred, tgt),
                    "exact": exact_match(pred, tgt),
                }
                row.update(error_breakdown(pred, tgt))
                rows.append(row)
            continue
        latent = task.sample_latent(n, generator=g)
        src = task.render_src(latent, k_src).to(device)
        coef = sample_coefficients(diffusion, denoiser, codec.encode(src))
        for k_tgt in cfg["eval_lengths"]:
            tgt = task.render_tgt(latent, k_tgt).to(device)
            pred = codec.decode(coef, k_tgt)
            row = {
                "model": "signal_diffusion",
                "k_src": k_src, "k_tgt": k_tgt,
                "seen_length": k_tgt in train_lengths,
                "same_signal": True,
                "token_acc": token_accuracy(pred, tgt),
                "content_acc": content_accuracy(pred, tgt),
                "exact": exact_match(pred, tgt),
            }
            row.update(error_breakdown(pred, tgt))
            rows.append(row)
    if not cfg.get("freeze_codec"):
        codec.train()
    denoiser.train()
    return rows


@torch.no_grad()
def eval_length(codec, denoiser, diffusion, length_head, task, cfg, device):
    """Given length versus length predicted from the source signal."""
    codec.eval(); denoiser.eval(); length_head.eval()
    rows = []
    g = torch.Generator().manual_seed(cfg["seed"] + 123)
    n = cfg["eval_size"]
    choices = list(task.length_choices)
    for k_src in cfg["lengths"]:
        for k_true in choices:
            latent = task.sample_latent_for_length(n, k_true, g)
            src = task.render_src(latent, k_src).to(device)
            src_coef = codec.encode(src)
            coef = sample_coefficients(diffusion, denoiser, src_coef)
            pred_choice = length_head(src_coef).argmax(-1)
            pred_k = torch.tensor(choices, device=device)[pred_choice]
            length_acc = (pred_k == k_true).float().mean().item()
            tgt = task.render_tgt(latent, k_true).to(device)
            given = codec.decode(coef, k_true)
            # Predicted-length readout: a wrong length cannot match the true sequence,
            # so those examples score 0 on exact match and on content accuracy.
            content_ok = 0.0
            exact_ok = 0.0
            token_ok = 0.0
            correct = pred_k == k_true
            if correct.any():
                idx = correct.nonzero(as_tuple=False).squeeze(-1)
                # All correct examples share k_true, so one readout length is enough.
                pred = codec.decode(coef[idx], k_true)
                content_ok = content_accuracy(pred, tgt[idx]) * (idx.numel() / n)
                exact_ok = exact_match(pred, tgt[idx]) * (idx.numel() / n)
                token_ok = token_accuracy(pred, tgt[idx]) * (idx.numel() / n)
            rows.append({
                "k_src": k_src,
                "k_tgt": k_true,
                "length_acc": length_acc,
                "given_content": content_accuracy(given, tgt),
                "given_exact": exact_match(given, tgt),
                "given_token": token_accuracy(given, tgt),
                "pred_content": content_ok,
                "pred_exact": exact_ok,
                "pred_token": token_ok,
            })
    codec.train(); denoiser.train(); length_head.train()
    return rows


def train_masked(task, cfg, device, k_canvas):
    model = MaskedCanvas(task.vocab_size, k_canvas, cfg["n_embd"], cfg["n_layer"], cfg["n_head"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"])
    g = torch.Generator().manual_seed(cfg["seed"] + 3 + k_canvas)
    t0 = time.perf_counter()
    last = 0.0
    for step in range(cfg["baseline_steps"]):
        k_src = cycle_lengths(cfg["lengths"], step)
        src, tgt, _ = draw_pair(task, cfg["batch_size"], k_src, k_canvas, g)
        loss = model.loss(src.to(device), tgt.to(device))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        last = loss.item()
        if step % 200 == 0:
            print(f"  mask  {step:4d}  loss {last:.4f}  canvas {k_canvas}")
    return model, {"masked_loss": last, "masked_seconds": time.perf_counter() - t0, "k_canvas": k_canvas}


@torch.no_grad()
def eval_masked(model, task, cfg, device):
    model.eval()
    rows = []
    g = torch.Generator().manual_seed(cfg["seed"] + 7 + model.k_canvas)
    k_tgt = model.k_canvas
    for k_src in cfg["lengths"]:
        src, tgt, _ = draw_pair(task, cfg["eval_size"], k_src, k_tgt, g)
        src, tgt = src.to(device), tgt.to(device)
        pred = model.generate(src)
        row = {
            "model": "masked_canvas",
            "k_src": k_src, "k_tgt": k_tgt,
            "token_acc": token_accuracy(pred, tgt),
            "content_acc": content_accuracy(pred, tgt),
            "exact": exact_match(pred, tgt),
            "note": f"trained on canvas length {k_tgt}",
        }
        row.update(error_breakdown(pred, tgt))
        rows.append(row)
    return rows


def train_index(task, cfg, device):
    max_len = max(cfg["eval_lengths"])
    model = IndexSeq2Seq(task.vocab_size, max_len, cfg["n_embd"], cfg["n_layer"], cfg["n_head"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"])
    g = torch.Generator().manual_seed(cfg["seed"] + 5)
    # Same number of updates as the diffusion model, and every training length pair.
    steps = int(cfg.get("index_steps", cfg["diffusion_steps_train"]))
    lengths = list(cfg["lengths"])
    pairs = [(a, b) for a in lengths for b in lengths]
    t0 = time.perf_counter()
    last = 0.0
    for step in range(steps):
        k_src, k_tgt = pairs[step % len(pairs)]
        src, tgt, _ = draw_pair(task, cfg["batch_size"], k_src, k_tgt, g)
        loss = model.loss(src.to(device), tgt.to(device))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        last = loss.item()
        if step % 400 == 0:
            print(f"  index {step:4d}  loss {last:.4f}  K {k_src}->{k_tgt}")
    return model, {"index_loss": last, "index_seconds": time.perf_counter() - t0, "index_steps": steps}


@torch.no_grad()
def eval_index(model, task, cfg, device):
    model.eval()
    rows = []
    g = torch.Generator().manual_seed(cfg["seed"] + 11)
    train_lengths = set(cfg["lengths"])
    for k_src in cfg["lengths"]:
        for k_tgt in cfg["eval_lengths"]:
            src, tgt, _ = draw_pair(task, cfg["eval_size"], k_src, k_tgt, g)
            src, tgt = src.to(device), tgt.to(device)
            pred = model.generate(src, k_tgt)
            bos = torch.full((tgt.shape[0], 1), model.bos, device=device, dtype=torch.long)
            forced = model.logits(src, torch.cat([bos, tgt[:, :-1]], dim=1), k_tgt).argmax(-1)
            row = {
                "model": "index_seq2seq",
                "k_src": k_src, "k_tgt": k_tgt,
                "seen_length": k_tgt in train_lengths,
                "token_acc": token_accuracy(pred, tgt),
                "content_acc": content_accuracy(pred, tgt),
                "exact": exact_match(pred, tgt),
                "teacher_forced_token": token_accuracy(forced, tgt),
                "teacher_forced_content": content_accuracy(forced, tgt),
                "teacher_forced_exact": exact_match(forced, tgt),
            }
            row.update(error_breakdown(pred, tgt))
            rows.append(row)
    return rows


def run(cfg: dict) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg["seed"])
    task = make_cfg_task(cfg)
    out = Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    print(f"task {task.name}  device {device}  vocab {task.vocab_size}  seed {cfg['seed']}")

    codec = SignalCodec(task.vocab_size, cfg["n_embd"], cfg["n_basis"],
                        cfg["n_layer"], cfg["n_head"],
                        fit_grid=cfg.get("fit_grid"),
                        density=cfg.get("codec_density", "query")).to(device)
    diffusion = GaussianDiffusion(cfg["diffusion_steps"]).to(device)
    denoiser = CoeffDenoiser(cfg["n_basis"], cfg["n_embd"], n_layer=3, n_head=cfg["n_head"],
                             attention=cfg.get("denoiser_attention", "discrete")).to(device)
    length_head = None
    if getattr(task, "length_choices", None):
        length_head = LengthHead(cfg["n_embd"], len(task.length_choices)).to(device)

    stats = {}
    stats.update(train_codec(codec, task, cfg, device))
    codec_rows = eval_codec(codec, task, cfg["lengths"], min(256, cfg["eval_size"]), cfg["seed"], device)
    stats.update(train_diffusion(codec, denoiser, diffusion, task, cfg, device, length_head))
    diff_rows = eval_diffusion(codec, denoiser, diffusion, task, cfg, device)
    length_rows = []
    if length_head is not None:
        length_rows = eval_length(codec, denoiser, diffusion, length_head, task, cfg, device)

    mask_rows = []
    mask_stats = []
    index_rows = []
    # One masked model per evaluated length. A canvas cannot emit another length, and
    # padding a shorter target onto a long canvas would score the pad, not the task.
    if not cfg.get("skip_baselines"):
        for k_canvas in cfg["eval_lengths"]:
            masked, st = train_masked(task, cfg, device, k_canvas)
            mask_stats.append(st)
            mask_rows.extend(eval_masked(masked, task, cfg, device))
        stats["masked"] = mask_stats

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
        "length": length_rows,
        "params": {
            "codec": sum(p.numel() for p in codec.parameters()),
            "denoiser": sum(p.numel() for p in denoiser.parameters()),
            "index": None if cfg.get("skip_baselines") else sum(p.numel() for p in index.parameters()),
        },
    }
    with open(out / "results.json", "w") as f:
        json.dump(result, f, indent=1)
    payload = {
        "codec": codec.state_dict(),
        "denoiser": denoiser.state_dict(),
        "config": cfg,
    }
    if length_head is not None:
        payload["length_head"] = length_head.state_dict()
    torch.save(payload, out / "model.pt")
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
