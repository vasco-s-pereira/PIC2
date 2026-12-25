# CLAUDE.md

MEIC master's thesis at IST (Vasco Pereira, 103368). Advisors: André F. T. Martins and Matthias Lindemann.
Topic: diffusion over continuous-attention signals, so that the output length of a sequence model is chosen after denoising.

All code lives in `thesis/`. Run every command from there.

## The idea in one paragraph

A token sequence of length K is placed on a time grid t_i = i/K and fitted to N_b Gaussian basis functions (continuous attention, Martins et al. 2020; ∞-former, Martins et al. 2022). This gives a fixed-size coefficient matrix B ∈ R^{N_b × d} whatever the length. A DDPM denoises target coefficients conditioned on source coefficients. Only then is a length K' chosen, by the user or by a length head, and the signal is read out at t_i = i/K'. The claim being tested is narrow: continuous text diffusion and variable-length generation already exist; the open combination is a continuous-attention signal, diffusion on it, and a readout whose length is fixed after denoising.

## Layout

| Path | What it is |
| --- | --- |
| `data/seq_tasks.py` | Synthetic tasks `stretch`, `motif`, `reverse`, defined in continuous time, plus `token_accuracy`, `exact_match`, `content_accuracy` |
| `model/signal_codec.py` | Tokens → coefficients (ridge fit) and coefficients → tokens at any length |
| `model/attn_continuous.py` | Gaussian basis and continuous attention; density from the query alone (`query`), ∞-former keys (`keys`), or none |
| `model/positional.py` | Token time grid and basis centres; `grid: centred` switches both to the symmetric layout |
| `model/diffusion.py` | Cosine DDPM, `CoeffDenoiser` (predicts x0; softmax attention by default, `denoiser_attention: continuous` optional), `sample_coefficients` |
| `model/length_head.py` | Predicts K' from source coefficients on the length-cued tasks |
| `model/baselines.py` | `MaskedCanvas` (fixed length, one model per length) and `IndexSeq2Seq` (receives the requested length) |
| `train_signal.py` | Trains codec, diffusion and baselines from a YAML config, writes `runs/<out_dir>/results.json` and `model.pt` |
| `configs/signal_*.yaml` | One config per task; `signal_small.yaml` is reverse |
| `experiments/` | Seed runs, diagnostics, ablations, plots (see below) |
| `explainer/index.html` | Illustrated write-up of the thesis; figures from `explainer/make_figures.py` |
| `report/` | An older copy of the PIC2 report LaTeX. **Overleaf is the source of truth** |
| `data/synthetic.py`, `model/classifier.py`, `train.py`, `experiments/compare.py` etc. | Phase 1: classifier comparing discrete and continuous attention. Unchanged, keep working |

## Commands

```bash
python -m pytest tests -q                                   # 41 tests, ~20 s on CPU
python train_signal.py --config configs/signal_motif_aux.yaml seed=1 out_dir=runs/x   # key=value overrides
python experiments/run_signal_seeds.py --seeds 0 1 2 --length
python experiments/diagnose_sampling.py                     # where length-40 alignment is lost
python experiments/attention_ablation.py --workers 2         # codec attention, denoiser attention, grid layout
python experiments/plot_signal.py
python experiments/run_text_density.py --densities query    # real-text pilot, English→German on Multi30k
```

The author uses `.venv/bin/python` locally and an RTX 5060 laptop GPU. A reverse seed with all baselines takes about 5 minutes on that GPU. CPU works for tests and tiny runs only.

## Default configuration (keep unless the task is to change it)

N_b = 16, d = 64, basis width σ = 1/N_b, ridge penalty 1e-3, 40 diffusion steps, cosine schedule, x0-prediction, sampled coefficients clamped to ±8. Training lengths 16, 24, 32; evaluation lengths 16, 24, 32, 40. Current recipe: reconstruction loss (`recon_weight` 1) plus auxiliary readout at 48 and 64 (`aux_readout`). Other config switches: `codec_density` (query | keys | none), `codec_layers`, `grid` (left | centred), `denoiser_attention` (discrete | continuous), `freeze_codec`, `mse_weight`, `boundary_weight`, `center_weight`, `fit_grid`, `skip_baselines`, `length_from_content`.

## Rules for experiments

- **Length 40 must stay unseen** in the main comparison. Never add it to `lengths` there. The length-cued configs do train on 40 (the head must see every length it predicts); keep those results separate and say so.
- Report results as mean ± sample standard deviation over seeds 0, 1, 2, and give per-seed values when a seed behaves differently. Headline results will move to at least 5 seeds.
- Every number written in the README, the explainer or the report must come from a `results.json` or a script output in this repo. Recompute rather than copy.
- Content accuracy ignores background tokens on motif and reverse; exact match is the strict metric. Report both.
- Baselines get the same training budget as the signal model unless stated otherwise (the masked canvas currently gets fewer steps; this is a known issue to fix).
- Training has no warmup and no gradient clipping yet; one GPU run (reverse, keys, seed 0) collapsed. Adding both is planned.

## Current state (December 2026)

- Content accuracy stays above 0.9 at the unseen length 40; exact match at 40 is low (motif 0.073, reverse 0.080). The codec reads true coefficients well (0.81), a single denoiser step already drops to 0.13, and coefficients depend on the length they were encoded at.
- Ablations (`thesis/README.md`, 3 seeds): ∞-former keys in the codec, a continuous-attention denoiser and a centred grid all fail to close the length-40 gap. The continuous denoiser and the centred grid make reverse worse. Removing the codec layers breaks reverse on 2 of 3 seeds.
- Real text (Multi30k English→German): the codec reconstructs every test sentence; generation reaches 12.4 BLEU after 60k GPU steps against 21.0 (masked canvas) and 27.5 (index model). The sampling chain adds little to the first prediction. At 6k CPU steps, a codec without layers plus guidance and a re-noising sampler reach 11.4 (vs 7.8 before); not yet run at 60k.
- The denoiser uses softmax attention; continuous attention is in the codec and in the representation/readout only. Say so precisely.
- PIC2 report due 15 January 2027 (MEICapp); public presentation by 5 February 2027; dissertation by October 2027.

## Git

- Work on a branch and open a PR to `main`; do not commit to `main` directly.
- `runs/` is tracked, including `model.pt` files (~300 MB). Do not add new `model.pt` files unless asked; commit `results.json` and small outputs.
- No new dependencies without a reason; current ones are in `requirements.txt` (the text pilot also needs `tokenizers<1.0` and `sacrebleu`).

## Writing style for docs and the report

Plain, direct English. Numbers with their source. No claims beyond what was measured; say what is one seed or one run. Cite the papers the idea builds on (Martins et al. 2020, 2022; DDPM; DiffuSeq; LD4LG) rather than implying novelty for parts that are published.
