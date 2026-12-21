"""Train the signal pipeline for several seeds and write mean and spread.

    python experiments/run_signal_seeds.py
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from train_signal import load_cfg, run  # noqa: E402

CONFIGS = [
    "configs/signal_small.yaml",
    "configs/signal_stretch.yaml",
    "configs/signal_motif.yaml",
]
LENGTH_CONFIGS = [
    "configs/signal_reverse_length.yaml",
    "configs/signal_motif_length.yaml",
]


def mean_key(rows, key, pred=None):
    vals = [r[key] for r in rows if r.get(key) is not None and (pred is None or pred(r))]
    return sum(vals) / len(vals) if vals else None


def seed_summary(result: dict) -> dict:
    diff = result["diffusion"]
    masked = result["masked_canvas"]
    index = result["index_seq2seq"]
    out = {
        "seed": result["config"]["seed"],
        "task": result["config"]["task"],
        "signal_content": mean_key(diff, "content_acc"),
        "signal_exact": mean_key(diff, "exact"),
        "signal_token": mean_key(diff, "token_acc"),
        "signal_content_k40": mean_key(diff, "content_acc", lambda r: r["k_tgt"] == 40),
        "signal_exact_k40": mean_key(diff, "exact", lambda r: r["k_tgt"] == 40),
        "signal_boundary_frac_k40": mean_key(diff, "boundary_error_frac", lambda r: r["k_tgt"] == 40),
        "signal_mean_errors_k40": mean_key(diff, "mean_errors", lambda r: r["k_tgt"] == 40),
        "masked_content": mean_key(masked, "content_acc"),
        "masked_exact": mean_key(masked, "exact"),
        "index_content": mean_key(index, "content_acc"),
        "index_exact": mean_key(index, "exact"),
        "index_content_seen": mean_key(index, "content_acc", lambda r: r["seen_length"]),
        "index_teacher_forced_content": mean_key(index, "teacher_forced_content"),
        "index_teacher_forced_exact": mean_key(index, "teacher_forced_exact"),
        "index_teacher_forced_content_seen": mean_key(
            index, "teacher_forced_content", lambda r: r["seen_length"]
        ),
        "index_loss": result["stats"].get("index_loss"),
        "index_steps": result["stats"].get("index_steps"),
    }
    for k in (16, 24, 32, 40):
        out[f"signal_content_k{k}"] = mean_key(diff, "content_acc", lambda r, k=k: r["k_tgt"] == k)
        out[f"signal_exact_k{k}"] = mean_key(diff, "exact", lambda r, k=k: r["k_tgt"] == k)
        out[f"masked_content_k{k}"] = mean_key(masked, "content_acc", lambda r, k=k: r["k_tgt"] == k)
        out[f"masked_exact_k{k}"] = mean_key(masked, "exact", lambda r, k=k: r["k_tgt"] == k)
        out[f"index_content_k{k}"] = mean_key(index, "content_acc", lambda r, k=k: r["k_tgt"] == k)
        out[f"index_exact_k{k}"] = mean_key(index, "exact", lambda r, k=k: r["k_tgt"] == k)
        out[f"index_teacher_forced_content_k{k}"] = mean_key(
            index, "teacher_forced_content", lambda r, k=k: r["k_tgt"] == k
        )
        out[f"index_teacher_forced_exact_k{k}"] = mean_key(
            index, "teacher_forced_exact", lambda r, k=k: r["k_tgt"] == k
        )
    if result.get("length"):
        rows = result["length"]
        out["length_acc"] = mean_key(rows, "length_acc")
        out["given_content"] = mean_key(rows, "given_content")
        out["pred_content"] = mean_key(rows, "pred_content")
        out["given_exact"] = mean_key(rows, "given_exact")
        out["pred_exact"] = mean_key(rows, "pred_exact")
        for k in (16, 24, 32, 40):
            out[f"length_acc_k{k}"] = mean_key(rows, "length_acc", lambda r, k=k: r["k_tgt"] == k)
            out[f"given_content_k{k}"] = mean_key(rows, "given_content", lambda r, k=k: r["k_tgt"] == k)
            out[f"given_exact_k{k}"] = mean_key(rows, "given_exact", lambda r, k=k: r["k_tgt"] == k)
            out[f"pred_content_k{k}"] = mean_key(rows, "pred_content", lambda r, k=k: r["k_tgt"] == k)
            out[f"pred_exact_k{k}"] = mean_key(rows, "pred_exact", lambda r, k=k: r["k_tgt"] == k)
    return out


def spread(values):
    vals = [v for v in values if v is not None]
    if not vals:
        return None
    return {
        "mean": sum(vals) / len(vals),
        "std": statistics.stdev(vals) if len(vals) > 1 else 0.0,
        "n": len(vals),
        "values": vals,
    }


def aggregate(summaries: list[dict]) -> dict:
    keys = [k for k in summaries[0] if k not in ("seed", "task")]
    return {k: spread([s[k] for s in summaries]) for k in keys}


def run_group(configs, seeds, tag):
    grouped = {}
    for config in configs:
        summaries = []
        base = load_cfg(str(ROOT / config), [])
        task = base["task"]
        suffix = "_length" if base.get("length_from_content") else ""
        for seed in seeds:
            out_dir = f"runs/signal_{task}{suffix}_s{seed}{tag}"
            cfg = load_cfg(str(ROOT / config), [f"seed={seed}", f"out_dir={out_dir}"])
            print(f"=== {config} seed {seed} -> {out_dir}")
            result = run(cfg)
            summaries.append(seed_summary(result))
        grouped[task + suffix] = {"seeds": summaries, "aggregate": aggregate(summaries)}
    return grouped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--length", action="store_true")
    ap.add_argument("--boundary", action="store_true",
                    help="also train reverse seed 0 with boundary_weight=4")
    args = ap.parse_args()
    report = {"seeds": args.seeds}
    if args.boundary:
        cfg = load_cfg(str(ROOT / "configs/signal_small.yaml"),
                       ["seed=0", "boundary_weight=4.0", "out_dir=runs/signal_reverse_boundary_s0"])
        result = run(cfg)
        report["boundary_fix"] = seed_summary(result)
    else:
        report["main"] = run_group(CONFIGS, args.seeds, "")
        if args.length:
            report["length"] = run_group(LENGTH_CONFIGS, args.seeds, "")
    out = ROOT / "experiments" / "out" / "signal_seeds.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    # Merge with an existing report so the boundary run does not erase the main table.
    if out.exists() and args.boundary:
        prev = json.loads(out.read_text())
        prev["boundary_fix"] = report["boundary_fix"]
        report = prev
    out.write_text(json.dumps(report, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
