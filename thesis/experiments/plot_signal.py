"""Figures and a compact CSV from the signal-pipeline runs.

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
RUNS = {
    "reverse": ROOT / "runs" / "signal_reverse" / "results.json",
    "stretch": ROOT / "runs" / "signal_stretch" / "results.json",
    "motif": ROOT / "runs" / "signal_motif" / "results.json",
}


def mean(rows, key):
    vals = [r[key] for r in rows if r.get(key) is not None]
    return sum(vals) / len(vals) if vals else None


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    summary = []
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.8), sharey=True)
    for ax, (name, path) in zip(axes, RUNS.items()):
        data = json.loads(path.read_text())
        diff = data["diffusion"]
        # content accuracy vs target length, averaged over source lengths
        lengths = sorted({r["k_tgt"] for r in diff})
        ys = [mean([r for r in diff if r["k_tgt"] == k], "content_acc") for k in lengths]
        ax.plot(lengths, ys, "o-", color="#ff7f0e", label="signal diffusion")
        masked = [r for r in data["masked_canvas"] if r.get("content_acc") is not None]
        if masked:
            ax.scatter([32] * len(masked), [r["content_acc"] for r in masked],
                       marker="s", color="#1f77b4", label="masked canvas 32", zorder=3)
        idx = data["index_seq2seq"]
        iy = [mean([r for r in idx if r["k_tgt"] == k], "content_acc") for k in lengths]
        ax.plot(lengths, iy, "o--", color="#7f7f7f", label="index seq2seq")
        ax.axvline(32, color="#bbbbbb", ls=":", lw=1)
        ax.set_title(name)
        ax.set_xlabel("target length K'")
        ax.set_ylim(0, 1.05)
        ax.grid(alpha=0.3)
        for model, rows, metric in (
            ("signal_diffusion", diff, "content_acc"),
            ("masked_canvas", masked, "content_acc"),
            ("index_seq2seq", idx, "content_acc"),
        ):
            summary.append({
                "task": name,
                "model": model,
                "n": len(rows),
                "mean_content_acc": None if not rows else round(mean(rows, metric), 4),
                "mean_token_acc": None if not rows else round(mean(rows, "token_acc"), 4),
                "mean_exact": None if not rows else round(mean(rows, "exact"), 4),
            })
        unseen = [r for r in diff if not r["seen_length"]]
        summary.append({
            "task": name,
            "model": "signal_diffusion_unseen_K40",
            "n": len(unseen),
            "mean_content_acc": round(mean(unseen, "content_acc"), 4),
            "mean_token_acc": round(mean(unseen, "token_acc"), 4),
            "mean_exact": round(mean(unseen, "exact"), 4),
        })
    axes[0].set_ylabel("content accuracy")
    axes[0].legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(OUT / "signal_pipeline.png", dpi=140)
    with open(OUT / "signal_pipeline.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    # keep the raw result files next to the other experiment outputs
    for name, path in RUNS.items():
        (OUT / f"signal_{name}.json").write_text(path.read_text())
    print(f"wrote {OUT / 'signal_pipeline.png'}")
    for row in summary:
        print(row)


if __name__ == "__main__":
    main()
