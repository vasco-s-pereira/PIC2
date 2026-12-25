# PIC2

Research code and report materials for an MSc thesis on continuous-time sequence representations and variable-length text generation.

The project investigates whether token sequences can be represented as continuous signals, diffused in coefficient space, and read out at lengths and alignments chosen after denoising. Experiments compare this signal-diffusion pipeline against discrete and continuous-attention baselines on synthetic sequence tasks.

## Repository layout

| Path | Description |
| --- | --- |
| `thesis/data/` | Synthetic task definitions and the known-Bayes classifier task |
| `thesis/model/` | Continuous/discrete attention, signal codec, diffusion, baselines, and length head |
| `thesis/train.py` | Phase 1 classifier training |
| `thesis/train_signal.py` | End-to-end signal codec and diffusion training |
| `thesis/experiments/` | Comparisons, sweeps, diagnostics, and result plotting |
| `thesis/tests/` | PyTorch and synthetic-pipeline tests |
| `thesis/configs/` | Training and experiment configurations |
| `thesis/report/` | LaTeX thesis progress report |
| `thesis/explainer/` | Illustrated HTML and figure-generation code |

## Setup

Python 3.10 or newer is recommended. The project uses PyTorch and CUDA when available.

```bash
cd thesis
python -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -r requirements.txt
```

## Run the tests

```bash
cd thesis
python -m pytest tests -q
```

## Train a Phase 1 classifier

```bash
cd thesis
python train.py --config configs/base.yaml model.attention=continuous train.steps=2000
```

Override configuration values with dotted `section.option=value` arguments. Training outputs configuration, task data, logs, results, and a saved model under `runs/<out_dir>`.

## Run the signal-diffusion pipeline

```bash
cd thesis
python train_signal.py --config configs/signal_small.yaml
```

Available signal tasks:

- `configs/signal_stretch.yaml`
- `configs/signal_motif.yaml`
- `configs/signal_small.yaml`
- `configs/signal_motif_aux.yaml`
- `configs/signal_motif_length.yaml`
- `configs/signal_reverse_length.yaml`

The pipeline uses on-the-fly synthetic data and can run on CPU or use CUDA automatically when a GPU is available.

## Reproduce experiments

```bash
cd thesis
python experiments/run_signal_seeds.py --seeds 0 1 2 --length
python experiments/diagnose_index.py
python experiments/diagnose_sampling.py --ckpt runs/signal_motif_s0/model.pt
python experiments/plot_signal.py
python experiments/attention_ablation.py --seeds 0 1 2 --workers 2
```

Real-text pilot on Multi30k (needs `pip install "tokenizers<1.0" sacrebleu`):

```bash
cd thesis
python experiments/run_text_density.py --densities query
python experiments/text_pilot.py --data data/multi30k --task de --model masked --steps 60000
```

Additional results are retained under `thesis/runs/` and `thesis/experiments/out/`.

## Thesis report

The current progress report is on Overleaf; `thesis/report/` holds an older copy of its source. The project also includes an illustrated explainer at [`thesis/explainer/index.html`](thesis/explainer/index.html).

Detailed experimental notes and measurements are documented in [`thesis/README.md`](thesis/README.md).
