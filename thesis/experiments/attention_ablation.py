"""Does the form of the continuous attention, or the layout of the basis, matter in the signal pipeline?

    python experiments/attention_ablation.py --seeds 0 1 2 --workers 2
    python experiments/attention_ablation.py --summary

Four variants of the current recipe, trained and scored identically (baselines skipped):

- query:     codec density from the query alone (the runs reported before this option);
- keys:      codec density from query-key scores, as in the infinity-former;
- none:      codec without attention, only embedding, MLP blocks and ridge fit;
- keys_cont: "keys" codec, and a denoiser with continuous instead of softmax attention;
- query_cont: "query" codec and the continuous denoiser, so that the denoiser alone changes;
- centred:   "query", with tokens at (i + 1/2)/K and basis centres at (j + 1/2)/N_b;
- no_layers: codec without any layers, only embedding, time encoding and ridge fit.
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/out/attention_ablation.json"
CONFIGS = {"motif": "configs/signal_motif.yaml", "reverse": "configs/signal_small.yaml"}
VARIANTS = {
    "query": ["codec_density=query", "denoiser_attention=discrete"],
    "keys": ["codec_density=keys", "denoiser_attention=discrete"],
    "none": ["codec_density=none", "denoiser_attention=discrete"],
    "keys_cont": ["codec_density=keys", "denoiser_attention=continuous"],
    "query_cont": ["codec_density=query", "denoiser_attention=continuous"],
    "centred": ["codec_density=query", "denoiser_attention=discrete", "grid=centred"],
    "no_layers": ["codec_layers=0", "denoiser_attention=discrete"],
}


def run_dir(task, variant, seed):
    return ROOT / f"runs/attn_{task}_{variant}_s{seed}"


def train(job):
    task, variant, seed = job
    out = run_dir(task, variant, seed)
    if (out / "results.json").exists():
        return
    out.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "train_signal.py", "--config", CONFIGS[task], f"seed={seed}",
           f"out_dir={out.relative_to(ROOT)}", "skip_baselines=true", *VARIANTS[variant]]
    with open(out / "train.log", "w") as log:
        subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
    print("done", *job, flush=True)


def summarise(seeds):
    table = {}
    for task in CONFIGS:
        for variant in VARIANTS:
            files = [run_dir(task, variant, s) / "results.json" for s in seeds]
            runs = [json.loads(f.read_text()) for f in files if f.exists()]
            if not runs:
                continue
            row = {"seeds": [r["config"]["seed"] for r in runs], "device": runs[0]["device"]}
            for name, key, ks in (
                ("content", "content_acc", (16, 24, 32, 40)), ("exact", "exact", (16, 24, 32, 40)),
                ("content_k40", "content_acc", (40,)), ("exact_k40", "exact", (40,)),
            ):
                vals = [st.mean(x[key] for x in r["diffusion"] if x["k_tgt"] in ks) for r in runs]
                row[name] = {"mean": st.mean(vals), "std": st.stdev(vals) if len(vals) > 1 else None,
                             "by_seed": vals}
            row["params"] = runs[0]["params"]
            table[f"{task}/{variant}"] = row
            print(f"{task:8s}{variant:10s} n={len(runs)} " + "  ".join(
                f"{m} {row[m]['mean']:.3f}±{row[m]['std'] or 0:.3f}"
                for m in ("content", "exact", "content_k40", "exact_k40")))
    OUT.write_text(json.dumps(table, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--summary", action="store_true", help="only read existing results")
    args = ap.parse_args()
    if not args.summary:
        jobs = [(t, v, s) for s in args.seeds for t in CONFIGS for v in VARIANTS]
        with ThreadPoolExecutor(args.workers) as pool:
            list(pool.map(train, jobs))
    summarise(args.seeds)


if __name__ == "__main__":
    main()
