"""English->German on Multi30k with the codec density as query-only and as infinity-former keys.

    python experiments/run_text_density.py                 # downloads Multi30k, trains both, prints a table
    python experiments/run_text_density.py --steps 2000    # quick check that everything runs

Each density gets the best setup of the CPU pilot: frozen codec with standardised coefficients
(--norm 1), training skewed to high noise (--tskew 0.5) and the source tokens in the denoiser's
memory (--srcmem 1). After training, the saved model is sampled again with token snapping.
Needs: pip install "tokenizers<1.0" sacrebleu
"""
import argparse, gzip, json, subprocess, sys, time, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = "https://raw.githubusercontent.com/multi30k/dataset/master/data/task1/raw/"
FILES = [f"{s}.{l}" for s in ("train", "val", "test_2016_flickr") for l in ("en", "de")]


def fetch(data: Path):
    data.mkdir(parents=True, exist_ok=True)
    for f in FILES:
        if not (data / f).exists():
            print("downloading", f, flush=True)
            (data / f).write_bytes(gzip.decompress(urllib.request.urlopen(RAW + f + ".gz", timeout=120).read()))


def run(args):
    print(">", " ".join(args), flush=True); t0 = time.time()
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True)
    print(f"  done in {(time.time() - t0) / 60:.1f} min", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=str(ROOT / "data" / "multi30k"))
    p.add_argument("--steps", type=int, default=60000)
    p.add_argument("--codec_steps", type=int, default=4000)
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--densities", nargs="+", default=["query", "keys"])
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--out", default="runs/text_density")
    a = p.parse_args()
    fetch(Path(a.data))
    common = ["experiments/text_pilot.py", "--data", a.data, "--task", "de", "--nb", "32", "--norm", "1",
              "--tskew", "0.5", "--srcmem", "1", "--codec_steps", str(a.codec_steps), "--dropout", str(a.dropout), "--out", a.out]
    rows = []
    for seed in a.seeds:
        for d in a.densities:
            tag = f"_{a.steps}"; do = f"_do{a.dropout}" if a.dropout else ""
            run(common + ["--density", d, "--seed", str(seed), "--steps", str(a.steps), "--tag", tag])
            model = ROOT / a.out / f"model_de_{d}_nb32_norm1_sc0_shift1.0_T40{tag}{do}.pt"
            run(common + ["--density", d, "--seed", str(seed), "--load", str(model)])
            g = json.load(open(ROOT / a.out / f"gen_de_signal_{d}_nb32_norm1_sc0_shift1.0_T40{tag}{do}_s{seed}.json"))
            s = json.load(open(ROOT / a.out / f"samplers_{model.stem}.json"))
            rows.append((d, seed, g["codec"]["bleu"], g["sampled"]["bleu"], s["samplers"]["snap_eta0"]["bleu"],
                         s["source_ablation"][-1]["right"], s["source_ablation"][-1]["shuffled"]))
    head = ("density", "seed", "codec BLEU", "sampled BLEU", "snap BLEU", "1-step BLEU, right src", "wrong src")
    print("\n" + " | ".join(head)); [print(" | ".join(f"{x:.1f}" if isinstance(x, float) else str(x) for x in r)) for r in rows]
    json.dump([dict(zip(head, r)) for r in rows], open(ROOT / a.out / "summary.json", "w"), indent=1)
    print("\nBaselines at 60000 GPU steps, no dropout: masked canvas 21.0, index model 27.5 BLEU.")


main()
