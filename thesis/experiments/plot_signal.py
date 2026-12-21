"""Figures and a compact CSV from the multi-seed signal-pipeline runs.

    python experiments/plot_signal.py
"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments" / "out"
TASKS = ("reverse", "stretch", "motif")
SEEDS = (0, 1, 2)


def mean(vals):
    vals = [v for v in vals if v is not None]
    return sum(vals) / len(vals) if vals else None


def load_seed(task, seed):
    return json.loads((ROOT / "runs" / f"signal_{task}_s{seed}" / "results.json").read_text())


def by_length(rows, key):
    lengths = sorted({r["k_tgt"] for r in rows})
    return lengths, [mean([r[key] for r in rows if r["k_tgt"] == k]) for k in lengths]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    summary = []
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.8), sharey=True)
    for ax, task in zip(axes, TASKS):
        runs = [load_seed(task, seed) for seed in SEEDS]
        lengths = [16, 24, 32, 40]
        for model, color, style in (
            ("diffusion", "#ff7f0e", "o-"),
            ("masked_canvas", "#1f77b4", "s-"),
            ("index_seq2seq", "#7f7f7f", "o--"),
        ):
            series = []
            for k in lengths:
                seed_means = []
                for run in runs:
                    rows = [r for r in run[model] if r["k_tgt"] == k and r.get("content_acc") is not None]
                    seed_means.append(mean([r["content_acc"] for r in rows]))
                series.append(mean(seed_means))
            label = {"diffusion": "signal diffusion", "masked_canvas": "masked canvas",
                     "index_seq2seq": "index seq2seq"}[model]
            ax.plot(lengths, series, style, color=color, label=label)
            all_rows = [r for run in runs for r in run[model]]
            summary.append({
                "task": task,
                "model": model,
                "n_seeds": len(runs),
                "mean_content_acc": round(mean([
                    mean([r["content_acc"] for r in run[model]]) for run in runs
                ]), 4),
                "mean_token_acc": round(mean([
                    mean([r["token_acc"] for r in run[model]]) for run in runs
                ]), 4),
                "mean_exact": round(mean([
                    mean([r["exact"] for r in run[model]]) for run in runs
                ]), 4),
            })
        unseen = []
        for run in runs:
            rows = [r for r in run["diffusion"] if r["k_tgt"] == 40]
            unseen.append(mean([r["content_acc"] for r in rows]))
        summary.append({
            "task": task,
            "model": "signal_diffusion_k40",
            "n_seeds": len(runs),
            "mean_content_acc": round(mean(unseen), 4),
            "mean_token_acc": round(mean([
                mean([r["token_acc"] for r in run["diffusion"] if r["k_tgt"] == 40]) for run in runs
            ]), 4),
            "mean_exact": round(mean([
                mean([r["exact"] for r in run["diffusion"] if r["k_tgt"] == 40]) for run in runs
            ]), 4),
        })
        ax.axvline(32, color="#bbbbbb", ls=":", lw=1)
        ax.set_title(task)
        ax.set_xlabel("target length K'")
        ax.set_ylim(0, 1.05)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("content accuracy")
    axes[0].legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(OUT / "signal_pipeline.png", dpi=140)
    with open(OUT / "signal_pipeline.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    print(f"wrote {OUT / 'signal_pipeline.png'}")
    for row in summary:
        print(row)


if __name__ == "__main__":
    main()
