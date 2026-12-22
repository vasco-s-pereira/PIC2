"""Locate where motif length-40 sampling loses event alignment.

    python experiments/diagnose_sampling.py --ckpt runs/signal_motif_recon_s0/model.pt
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.seq_tasks import content_accuracy, exact_match, make_task  # noqa: E402
from model.diffusion import CoeffDenoiser, GaussianDiffusion, sample_coefficients  # noqa: E402
from model.signal_codec import SignalCodec  # noqa: E402


def center_stats(pred: torch.Tensor, tgt: torch.Tensor) -> dict:
    """Mean absolute and signed error of each labelled event center, in time units."""
    K = tgt.shape[1]
    t = torch.arange(K, device=tgt.device, dtype=torch.float32) / K
    abs_err = []
    signed = []
    missing = 0
    present = 0
    for lab in range(1, int(tgt.max().item()) + 1):
        mt = tgt == lab
        mp = pred == lab
        has_t = mt.any(dim=1)
        has_p = mp.any(dim=1)
        present += int(has_t.sum().item())
        missing += int((has_t & ~has_p).sum().item())
        both = has_t & has_p
        if not both.any():
            continue
        ct = (mt.float() * t).sum(dim=1) / mt.float().sum(dim=1).clamp_min(1)
        cp = (mp.float() * t).sum(dim=1) / mp.float().sum(dim=1).clamp_min(1)
        abs_err.append((cp - ct)[both].abs())
        signed.append((cp - ct)[both])
    if not abs_err:
        return {"center_abs": None, "center_signed": None, "missing_frac": 1.0}
    return {
        "center_abs": torch.cat(abs_err).mean().item(),
        "center_signed": torch.cat(signed).mean().item(),
        "missing_frac": missing / max(present, 1),
    }


def score(pred, tgt) -> dict:
    row = {
        "exact": exact_match(pred, tgt),
        "content": content_accuracy(pred, tgt),
    }
    row.update(center_stats(pred, tgt))
    return row


def load(ckpt_path: str, device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    codec_kw = {}
    if cfg.get("fit_grid"):
        codec_kw["fit_grid"] = cfg.get("fit_grid")
    codec = SignalCodec(cfg["vocab_size"], cfg["n_embd"], cfg["n_basis"],
                        cfg["n_layer"], cfg["n_head"],
                        density=cfg.get("codec_density", "query"), **codec_kw).to(device)
    codec.load_state_dict(ckpt["codec"])
    denoiser = CoeffDenoiser(cfg["n_basis"], cfg["n_embd"], n_layer=3, n_head=cfg["n_head"],
                             attention=cfg.get("denoiser_attention", "discrete")).to(device)
    denoiser.load_state_dict(ckpt["denoiser"])
    diffusion = GaussianDiffusion(cfg["diffusion_steps"]).to(device)
    codec.eval(); denoiser.eval()
    return codec, denoiser, diffusion, cfg


@torch.no_grad()
def one_step(codec, denoiser, diffusion, src_coef, tgt_coef, k_tgt, t_index, tgt, noise):
    t = torch.full((src_coef.shape[0],), t_index, device=src_coef.device, dtype=torch.long)
    xt = diffusion.q_sample(tgt_coef, t, noise)
    x0 = denoiser(xt, t, src_coef).clamp(-8, 8)
    pred = codec.decode(x0, k_tgt)
    row = score(pred, tgt)
    row["t"] = t_index
    row["alpha_bar"] = float(diffusion.alpha_bar[t_index])
    row["mse"] = torch.mean((x0 - tgt_coef) ** 2).item()
    row["k_tgt"] = k_tgt
    return row, x0


@torch.no_grad()
def sample_with_trace(diffusion, denoiser, source, trace_steps):
    """Ancestral sampling that also decodes the current x0 prediction at selected steps."""
    B, Nb, d = source.shape
    x = torch.randn(B, Nb, d, device=source.device)
    traced = {}
    for step in reversed(range(diffusion.steps)):
        t = torch.full((B,), step, device=source.device, dtype=torch.long)
        x0 = denoiser(x, t, source).clamp(-8, 8)
        if step in trace_steps:
            traced[step] = x0
        if step == 0:
            x = x0
            break
        abar_t = diffusion.alpha_bar[step]
        abar_prev = diffusion.alpha_bar[step - 1]
        alpha = abar_t / abar_prev
        beta = 1 - alpha
        mean = (abar_prev.sqrt() * beta / (1 - abar_t)) * x0 + (alpha.sqrt() * (1 - abar_prev) / (1 - abar_t)) * x
        var = (1 - abar_prev) / (1 - abar_t) * beta
        noise = torch.randn(x.shape, device=x.device)
        x = mean + var.clamp_min(0).sqrt() * noise
    traced[0] = x
    return x, traced


def per_basis_mse(a, b):
    return ((a - b) ** 2).mean(dim=(0, 2)).tolist()


def nearest_train_time(k_tgt: int, train_lengths: list[int]) -> dict:
    """How far each length-k_tgt readout time sits from the nearest training-grid time."""
    t = torch.arange(k_tgt).float() / k_tgt
    train_t = torch.cat([torch.arange(k).float() / k for k in train_lengths])
    dist = (t[:, None] - train_t[None]).abs().min(dim=1).values
    on_grid = dist < 1e-6
    return {
        "n_times": k_tgt,
        "n_on_a_training_grid": int(on_grid.sum().item()),
        "mean_distance_off_grid": dist[~on_grid].mean().item() if (~on_grid).any() else 0.0,
        "max_distance": dist.max().item(),
    }


def run(ckpt: str, n: int, seed: int, k_src: int) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    codec, denoiser, diffusion, cfg = load(ckpt, device)
    task = make_task(cfg["task"], cfg["vocab_size"], cfg["n_events"])
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    latent = task.sample_latent(n, g)
    src = task.render_src(latent, k_src).to(device)
    src_coef = codec.encode(src)
    train_lengths = list(cfg["lengths"])
    eval_lengths = list(cfg["eval_lengths"])

    report = {
        "ckpt": ckpt,
        "n": n,
        "seed": seed,
        "k_src": k_src,
        "train_lengths": train_lengths,
        "grid_vs_training": nearest_train_time(40, train_lengths),
        "oracle": [],
        "cross_length": [],
        "one_step": [],
        "chain": [],
        "pairs": [],
        "basis": {},
    }

    codes = {}
    for k in sorted(set(eval_lengths + train_lengths)):
        tokens = task.render_tgt(latent, k).to(device)
        codes[k] = codec.encode(tokens)
        pred = codec.decode(codes[k], k)
        row = score(pred, tokens)
        row["k"] = k
        report["oracle"].append(row)

    for k_fit in sorted(codes):
        for k_read in eval_lengths:
            tgt = task.render_tgt(latent, k_read).to(device)
            pred = codec.decode(codes[k_fit], k_read)
            row = score(pred, tgt)
            row["k_fit"] = k_fit
            row["k_read"] = k_read
            report["cross_length"].append(row)

    noise = torch.randn_like(codes[40] if 40 in codes else codes[train_lengths[-1]])
    for k in eval_lengths:
        tgt = task.render_tgt(latent, k).to(device)
        tgt_coef = codes[k]
        use_noise = noise if noise.shape == tgt_coef.shape else torch.randn_like(tgt_coef)
        for t_index in (0, 5, 10, 20, 30, diffusion.steps - 1):
            row, _ = one_step(codec, denoiser, diffusion, src_coef, tgt_coef, k, t_index, tgt, use_noise)
            report["one_step"].append(row)

    # Second pass at t=0: does the denoiser leave a clean code alone?
    tgt40 = task.render_tgt(latent, 40).to(device)
    t0 = torch.zeros(n, device=device, dtype=torch.long)
    x0 = denoiser(codes[40], t0, src_coef).clamp(-8, 8)
    x0b = denoiser(x0, t0, src_coef).clamp(-8, 8)
    report["identity"] = {
        "first_pass": score(codec.decode(x0, 40), tgt40),
        "second_pass": score(codec.decode(x0b, 40), tgt40),
        "mse_first_to_true": torch.mean((x0 - codes[40]) ** 2).item(),
        "mse_second_to_true": torch.mean((x0b - codes[40]) ** 2).item(),
        "mse_second_to_first": torch.mean((x0b - x0) ** 2).item(),
    }
    report["identity"]["first_pass"]["mse_to_true"] = report["identity"]["mse_first_to_true"]

    sample, traced = sample_with_trace(diffusion, denoiser, src_coef, {39, 30, 20, 10, 5, 0})
    for step, x0 in traced.items():
        for k in (16, 32, 40):
            tgt = task.render_tgt(latent, k).to(device)
            row = score(codec.decode(x0, k), tgt)
            row["step"] = step
            row["k_tgt"] = k
            row["mse_to_true_k"] = torch.mean((x0 - codes[k]) ** 2).item()
            report["chain"].append(row)

    for k in eval_lengths:
        report["pairs"].append({
            "k": k,
            "sample_mse_to_encode_k": torch.mean((sample - codes[k]) ** 2).item(),
        })

    # Which coefficients carry the error: replace one basis of the sample with the true
    # length-40 coefficient and remeasure center error. A large drop means that basis
    # was carrying the misalignment.
    true40 = codes[40]
    base_pred = codec.decode(sample, 40)
    base = score(base_pred, tgt40)
    swaps = []
    for j in range(true40.shape[1]):
        mixed = sample.clone()
        mixed[:, j] = true40[:, j]
        row = score(codec.decode(mixed, 40), tgt40)
        row["basis"] = j
        row["center_drop"] = None if base["center_abs"] is None or row["center_abs"] is None else base["center_abs"] - row["center_abs"]
        swaps.append(row)
    # Also drop the later half of the bases back to the true code.
    mixed = sample.clone()
    mixed[:, 8:] = true40[:, 8:]
    late = score(codec.decode(mixed, 40), tgt40)
    mixed = sample.clone()
    mixed[:, :8] = true40[:, :8]
    early = score(codec.decode(mixed, 40), tgt40)
    report["basis"] = {
        "sample": base,
        "per_basis_mse_sample_vs_true40": per_basis_mse(sample, true40),
        "per_basis_mse_onestep_t0_vs_true40": per_basis_mse(x0, true40),
        "swap_one_basis_from_true40": swaps,
        "replace_late_half": late,
        "replace_early_half": early,
    }

    # Source length and the source-to-target pair.
    ratio_rows = []
    for ks in train_lengths:
        src_k = task.render_src(latent, ks).to(device)
        coef = sample_coefficients(diffusion, denoiser, codec.encode(src_k))
        for kt in eval_lengths:
            tgt = task.render_tgt(latent, kt).to(device)
            row = score(codec.decode(coef, kt), tgt)
            row["k_src"] = ks
            row["k_tgt"] = kt
            row["ratio"] = kt / ks
            ratio_rows.append(row)
    report["source_target"] = ratio_rows
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--k-src", type=int, default=32)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    report = run(args.ckpt, args.n, args.seed, args.k_src)
    text = json.dumps(report, indent=1)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text)
        print(f"wrote {args.out}")
    # Compact console summary.
    print("oracle")
    for row in report["oracle"]:
        print(f"  K{row['k']} exact {row['exact']:.3f} content {row['content']:.3f} center {row['center_abs']:.4f}")
    print("one-step K40")
    for row in report["one_step"]:
        if row["k_tgt"] == 40:
            print(f"  t{row['t']} exact {row['exact']:.3f} center {row['center_abs']:.4f} mse {row['mse']:.3f}")
    print("chain K40")
    for row in report["chain"]:
        if row["k_tgt"] == 40:
            print(f"  step {row['step']} exact {row['exact']:.3f} center {row['center_abs']:.4f} mse {row['mse_to_true_k']:.3f}")
    print("identity", json.dumps(report["identity"]))
    print("grid", report["grid_vs_training"])
    print("sample mse", report["pairs"])
    print("basis late", report["basis"]["replace_late_half"])
    print("basis early", report["basis"]["replace_early_half"])
    print("per-basis mse sample", [round(v, 3) for v in report["basis"]["per_basis_mse_sample_vs_true40"]])


if __name__ == "__main__":
    main()
