"""Check whether the index baseline is limited by training or by free generation.

    python experiments/diagnose_index.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.seq_tasks import content_accuracy, exact_match, make_task, token_accuracy  # noqa: E402
from train_signal import draw_pair, load_cfg, train_index  # noqa: E402


@torch.no_grad()
def teacher_forced_accuracy(model, src, tgt):
    bos = torch.full((tgt.shape[0], 1), model.bos, device=tgt.device, dtype=torch.long)
    tgt_in = torch.cat([bos, tgt[:, :-1]], dim=1)
    pred = model.logits(src, tgt_in, tgt.shape[1]).argmax(-1)
    return token_accuracy(pred, tgt), content_accuracy(pred, tgt), exact_match(pred, tgt)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    for config in ("configs/signal_small.yaml", "configs/signal_stretch.yaml", "configs/signal_motif.yaml"):
        cfg = load_cfg(str(ROOT / config), ["seed=0"])
        torch.manual_seed(cfg["seed"])
        task = make_task(cfg["task"], cfg["vocab_size"], cfg["n_events"])
        model, stats = train_index(task, cfg, device)
        model.eval()
        g = torch.Generator().manual_seed(cfg["seed"] + 11)
        for k_src in cfg["lengths"]:
            for k_tgt in cfg["eval_lengths"]:
                src, tgt, _ = draw_pair(task, cfg["eval_size"], k_src, k_tgt, g)
                src, tgt = src.to(device), tgt.to(device)
                tf_tok, tf_content, tf_exact = teacher_forced_accuracy(model, src, tgt)
                gen = model.generate(src, k_tgt)
                rows.append({
                    "task": task.name,
                    "k_src": k_src,
                    "k_tgt": k_tgt,
                    "index_steps": stats["index_steps"],
                    "final_loss": stats["index_loss"],
                    "teacher_forced_token": tf_tok,
                    "teacher_forced_content": tf_content,
                    "teacher_forced_exact": tf_exact,
                    "generate_token": token_accuracy(gen, tgt),
                    "generate_content": content_accuracy(gen, tgt),
                    "generate_exact": exact_match(gen, tgt),
                })
                print(rows[-1])
        g2 = torch.Generator().manual_seed(11)
        latent = task.sample_latent(1, g2)
        src = task.render_src(latent, 32).to(device)
        prefixes = [tuple(model.generate(src, k)[0, :16].tolist()) for k in (16, 24, 32, 40)]
        print(task.name, "first 16 tokens identical across requested lengths", len(set(prefixes)) == 1)
        for k in (16, 24, 32, 40):
            tgt = task.render_tgt(latent, k)[0].tolist()
            gen = model.generate(src, k)[0].tolist()
            print(task.name, "K", k, "gold", tgt)
            print(task.name, "K", k, "gen ", gen)
    out = ROOT / "experiments" / "out" / "index_diagnose.json"
    out.write_text(json.dumps(rows, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
