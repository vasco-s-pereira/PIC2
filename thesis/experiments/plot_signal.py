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
LENGTHS = (16, 24, 32, 40)


def mean(vals):
    vals = [v for v in vals if v is not None]
    return sum(vals) / len(vals) if vals else None


def load_seed(task, seed):
    return json.loads((ROOT / "runs" / f"signal_{task}_s{seed}" / "results.json").read_text())


def seed_mean_at(run, model, key, k):
    rows = [r for r in run[model] if r["k_tgt"] == k and r.get(key) is not None]
    return mean([r[key] for r in rows])


def length_series(runs, model, key):
    series = []
    for k in LENGTHS:
        series.append(mean([seed_mean_at(run, model, key, k) for run in runs]))
    return series


def overall(runs, model, key):
    return mean([mean([r[key] for r in run[model] if r.get(key) is not None]) for run in runs])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    summary = []
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 7.2), sharex=True, sharey="row")
    series_spec = (
        ("diffusion", "content_acc", "signal diffusion", "#ff7f0e", "o-"),
        ("masked_canvas", "content_acc", "masked canvas", "#1f77b4", "s-"),
        ("index_seq2seq", "content_acc", "index, free generation", "#7f7f7f", "o--"),
        ("index_seq2seq", "teacher_forced_content", "index, teacher forced", "#2ca02c", "^--"),
    )
    exact_spec = (
        ("diffusion", "exact", "signal diffusion", "#ff7f0e", "o-"),
        ("masked_canvas", "exact", "masked canvas", "#1f77b4", "s-"),
        ("index_seq2seq", "exact", "index, free generation", "#7f7f7f", "o--"),
        ("index_seq2seq", "teacher_forced_exact", "index, teacher forced", "#2ca02c", "^--"),
    )
    for col, task in enumerate(TASKS):
        runs = [load_seed(task, seed) for seed in SEEDS]
        for model, key, label, color, style in series_spec:
            axes[0, col].plot(LENGTHS, length_series(runs, model, key), style, color=color, label=label)
        for model, key, label, color, style in exact_spec:
            axes[1, col].plot(LENGTHS, length_series(runs, model, key), style, color=color, label=label)
        for ax in (axes[0, col], axes[1, col]):
            ax.axvline(32, color="#bbbbbb", ls=":", lw=1)
            ax.set_ylim(0, 1.05)
            ax.grid(alpha=0.3)
        axes[0, col].set_title(task)
        axes[1, col].set_xlabel("target length K'")
        for model, label in (
            ("diffusion", "signal_diffusion"),
            ("masked_canvas", "masked_canvas"),
            ("index_seq2seq", "index_seq2seq"),
        ):
            row = {
                "task": task,
                "model": label,
                "decode": "free" if model != "index_seq2seq" else "generate",
                "n_seeds": len(runs),
                "mean_content_acc": round(overall(runs, model, "content_acc"), 4),
                "mean_token_acc": round(overall(runs, model, "token_acc"), 4),
                "mean_exact": round(overall(runs, model, "exact"), 4),
            }
            for k in LENGTHS:
                row[f"content_k{k}"] = round(mean([seed_mean_at(run, model, "content_acc", k) for run in runs]), 4)
                row[f"exact_k{k}"] = round(mean([seed_mean_at(run, model, "exact", k) for run in runs]), 4)
            summary.append(row)
        teacher = {
            "task": task,
            "model": "index_seq2seq",
            "decode": "teacher_forced",
            "n_seeds": len(runs),
            "mean_content_acc": round(overall(runs, "index_seq2seq", "teacher_forced_content"), 4),
            "mean_token_acc": round(overall(runs, "index_seq2seq", "teacher_forced_token"), 4),
            "mean_exact": round(overall(runs, "index_seq2seq", "teacher_forced_exact"), 4),
        }
        for k in LENGTHS:
            teacher[f"content_k{k}"] = round(mean([
                seed_mean_at(run, "index_seq2seq", "teacher_forced_content", k) for run in runs
            ]), 4)
            teacher[f"exact_k{k}"] = round(mean([
                seed_mean_at(run, "index_seq2seq", "teacher_forced_exact", k) for run in runs
            ]), 4)
        summary.append(teacher)
    axes[0, 0].set_ylabel("content accuracy")
    axes[1, 0].set_ylabel("exact match")
    axes[0, 0].legend(fontsize=8, loc="lower left")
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
