# CLAUDE.md

Standing guide for work in this repository. The default branch is `main`. Thesis code lives under `thesis/`. Commands below are run from `thesis/` unless noted.

## What this project is

Vasco Pereira's master's thesis (PIC2, Master in Computer Science and Engineering, Instituto Superior Técnico). Student number 103368.

The pipeline treats a token sequence as a continuous-time vector-valued signal:

1. A codec turns tokens into Gaussian-basis coefficients of that signal.
2. A diffusion model denoises the target coefficients, conditioned on the source coefficients.
3. A readout evaluates the denoised signal at times \(t_i = i/K'\) chosen after denoising, so the output length is not part of the diffused state.

The claim the code is built to test is narrow. Continuous diffusion for text, continuous-time noising clocks, function-space diffusion, variable-length generation by blocks or edits, continuous attention, and the \(\infty\)-former memory are already published. What this repository studies is the combination: continuous-attention signals, diffusion of those signals, and a readout whose length and alignment are chosen after denoising.

Phase 1, still in the tree, is a separate classifier comparison of discrete softmax attention and continuous-time attention. Keep those scores separate from the signal-diffusion comparison.

Real text has not been run.

## Layout

| Path | Role |
| --- | --- |
| `README.md` | Repository overview and setup |
| `thesis/README.md` | Signal pipeline, configs, and recorded measurements |
| `thesis/data/seq_tasks.py` | Stretch, motif, and reverse. Content is a function of time |
| `thesis/data/synthetic.py`, `thesis/train.py`, `thesis/model/attn_continuous.py` | Phase 1 classifier |
| `thesis/model/signal_codec.py` | Tokens to coefficients, and coefficients back to tokens at a chosen length |
| `thesis/model/diffusion.py` | Cosine diffusion on the coefficient tensor. The denoiser predicts clean coefficients |
| `thesis/model/baselines.py` | Masked canvas, and an index encoder-decoder that receives the requested length |
| `thesis/model/length_head.py` | Predicts readout length from source coefficients on the length-cued tasks |
| `thesis/train_signal.py` | Trains codec, diffusion, baselines, and optional length head, then evaluates |
| `thesis/configs/` | Phase 1 and signal configs |
| `thesis/experiments/` | Seed sweeps, diagnostics, attention checks, and plots |
| `thesis/experiments/out/` | Committed measurement files |
| `thesis/runs/` | Per-run `results.json` and `model.pt` |
| `thesis/tests/` | Unit tests |
| `thesis/explainer/index.html` | Illustrated write-up |
| `thesis/report/` | Progress report on the IST template |

## Install, test, train, evaluate

Python 3.10 or newer. PyTorch uses CUDA when it is available.

```bash
cd thesis
python -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -r requirements.txt
python -m pytest tests -q
```

Dependencies are `torch`, `numpy`, `scikit-learn`, `matplotlib`, `pyyaml`, and `pytest`.

Phase 1 uses dotted overrides (`section.option=value`):

```bash
python train.py --config configs/base.yaml model.attention=continuous train.steps=2000
python experiments/compare.py --config configs/position_only.yaml
```

The signal trainer uses flat `key=value` overrides after `--config`:

```bash
python train_signal.py --config configs/signal_small.yaml
python train_signal.py --config configs/signal_motif.yaml seed=1 out_dir=runs/signal_motif_check_s1
python experiments/run_signal_seeds.py --seeds 0 1 2 --length
python experiments/diagnose_index.py
python experiments/diagnose_sampling.py --ckpt runs/signal_motif_s0/model.pt --out experiments/out/sampling_diag_check.json
python experiments/plot_signal.py
python experiments/content_lookup.py --seeds 0 1 2
python experiments/attention_ablation.py --seeds 0 1 2 --workers 2
```

`train_signal.py` writes `runs/<out_dir>/results.json` and `model.pt`. `run_signal_seeds.py` trains reverse, stretch, and motif. `--length` also trains the two length-cued configs. Without a new `out_dir`, a seed sweep writes `runs/signal_<task>_s<seed>` and `experiments/out/signal_seeds.json`.

`diagnose_sampling.py` requires `--ckpt`. Defaults are 256 examples, generator seed 11, and source length 32. If `--out` is omitted, the script prints a summary and does not write a file.

Report build, from `thesis/report/`, if a TeX installation is available:

```bash
pdflatex report.tex
bibtex report
pdflatex report.tex
pdflatex report.tex
```

## Default recipe

`configs/signal_small.yaml` is reverse. `configs/signal_stretch.yaml` and `configs/signal_motif.yaml` are the other two tasks. `configs/signal_motif_aux.yaml` is an auxiliary-readout check without the reconstruction weight. Length-cued configs are `configs/signal_reverse_length.yaml` and `configs/signal_motif_length.yaml`.

Shared settings on the default configs: `n_basis: 16`, `n_embd: 64`, `n_layer: 2`, `n_head: 4`, `diffusion_steps: 40`, `batch_size: 64`, `lr: 0.001`, `eval_size: 512`, training lengths 16/24/32, evaluation lengths 16/24/32/40, `recon_weight: 1.0`, `aux_readout: [48, 64]`. Length 40 is rejected if it is passed as an auxiliary length or as `coef_render`.

| Task | Codec steps | Diffusion steps | Masked baseline steps | Index steps |
| --- | ---: | ---: | ---: | ---: |
| reverse | 800 | 4000 | 800 | 4000 |
| stretch | 600 | 3000 | 600 | 3000 |
| motif | 600 | 3000 | 600 | 3000 |

The denoiser has 3 layers. It predicts clean coefficients \(x_0\). Sampled coefficients are clamped to \([-8, 8]\). Training adds a token cross-entropy on the readout of the predicted clean signal, a reconstruction loss so the codec stays readable, and an extra token loss at lengths 48 and 64. The coefficient fit uses the rendered token grid unless `fit_grid` is set. The denoiser is not given the output length.

The masked canvas trains one model per scored length, including 40. The index decoder receives the requested length and has positions up to 40. Positions 32 through 39 are unused when length 40 is not a training length.

On the length-cued configs, `length_from_content: true` and `skip_baselines: true`. Those runs train the codec, the denoiser, and the length head on `eval_lengths`, so length 40 is seen. The comment that length 40 stays unseen refers only to the auxiliary readout lengths.

Phase 1 configs are `configs/base.yaml`, `configs/easy.yaml`, and `configs/position_only.yaml`.

## Opt-in attention flags

These flags exist on `main`. The default configs omit them, so a run without overrides keeps the reported recipe.

- `codec_density`: `query` (default), `keys`, or `none`. `query` maps the query alone to the Gaussian density \((\mu, \sigma^2)\). `keys` is the \(\infty\)-former form: the query is compared with keys built from the signal, and the density is an affine map of those scores. `none` drops the attention for an ablation.
- `denoiser_attention`: `discrete` (default) or `continuous`. `discrete` is softmax self-attention and cross-attention over the \(N_b\) coefficient positions. `continuous` replaces that with continuous attention over the coefficient signals. The continuous denoiser uses `keys` density.

Phase 1 uses `model.density=query` or `model.density=keys` on the classifier.

Example:

```bash
python train_signal.py --config configs/signal_motif.yaml codec_density=keys denoiser_attention=continuous out_dir=runs/signal_motif_keys_cont_s0
```

`claude/faithful-continuous-attention` was merged into `main` and is absent from the remote. `main` is the default branch. The opt-in path is the flags above.

## Tasks and metrics

Content is a function of \(t \in [0, 1]\). Token \(i\) of a length-\(K\) rendering sits at \(t_i = i/K\).

- **stretch.** `token(t) = 1 + floor(t * (V - 1))`, vocabulary size 8. Source and target are the same ramp. There is no background token, so content accuracy equals token accuracy.
- **motif.** Three labelled events, half-width 0.045, vocabulary size 6. Token 0 is background. Target length may differ from source length.
- **reverse.** The same events with times mirrored. Resampling the source in time order fails this task.

On the length-cued variants, the first event label is 1, 2, 3, or 4 and selects target length 16, 24, 32, or 40. Stretch has no such cue.

Metrics in `data/seq_tasks.py`:

- **token accuracy.** Fraction of positions that match.
- **content accuracy.** Accuracy on positions where the target is not background. On stretch this equals token accuracy.
- **exact match.** Fraction of sequences whose every token is correct.

Evaluation of the signal model renders a source, denoises once, and reads the same signal at 16, 24, 32, and 40, except on length-cued tasks, where the latent already names one target length. Reported spreads are the sample standard deviation across seeds of the mean over source lengths. Evaluation size is 512 unless a diagnostic says 256.

The current three-seed comparison is `experiments/out/signal_seeds.json`, with the matching per-seed files under `runs/signal_*_s*/results.json` and the compact table in `experiments/out/signal_pipeline.csv`. Quote those files. Earlier tables in `thesis/README.md` are historical. `experiments/out/attention_ablation.json` is a CPU comparison of the attention variants; compare its rows with each other. `experiments/out/signal_seeds_keys_gpu.json` and `experiments/out/signal_seeds_c2f9626.json` are later GPU checks of `codec_density=keys` and of the default flags. Keep each of those files with its own protocol.

Do not treat a README sentence as a measured score unless a committed result file still supports it. Several diagnostic figures in `thesis/README.md` have no surviving measurement file.

Known remaining limits on the current unseen-length protocol: length-40 exact match stays well below content accuracy on reverse and motif; index exact match at length 40 is zero because those positions were not trained; motif index seed 2 stayed below the other two seeds.

## What must not be overwritten

- Default configs, unless the task is to change the recipe. They reproduce the reported runs.
- Committed files under `thesis/runs/` and `thesis/experiments/out/`. A new experiment needs a new `out_dir` and, for diagnostics, a new `--out` path.
- `experiments/out/signal_seeds.json`. `run_signal_seeds.py` rewrites that path. `plot_signal.py` rewrites `signal_pipeline.png` and `signal_pipeline.csv`. `diagnose_index.py` rewrites `index_diagnose.json`. `attention_ablation.py` rewrites `attention_ablation.json`. `content_lookup.py` rewrites `content_lookup.json`.
- Current `runs/signal_reverse_s*` and `runs/signal_motif_s*` hold the current rerun. Older collapsed or pre-fix scores live in git history, not in those directories.
- `sampling_diag_motif_s0.json` is the original pre-reconstruction diagnostic. Its stored checkpoint path `runs/signal_motif_s0/model.pt` was later overwritten by the current rerun. `sampling_diag_recon_s0.json` is the reconstruction checkpoint. `sampling_diag_recon_aux_s0.json` is the current motif seed-0 diagnostic.
- IST template files copied into `thesis/report/`: `Preamble_commands.tex`, `Bibliography.bib`, and `IEEEtran.bst`.
- Training code, when the task is documentation only.

## Report placeholders

The student fills these himself in `thesis/report/report.tex`. Leave the template wording in place:

- title: `This is the Title of the Thesis and it can be a very Big Title covering More than One Line`
- email: `username@tecnico.ulisboa.pt`
- advisors: `John Doe, Jane Doa`

Author Vasco Pereira and student number 103368 are already filled in. The draft is a progress report.

## Limits of continuous attention and the \(\infty\)-former

The codec uses a Gaussian radial basis. Default size is \(N_b = 16\), width \(d = 64\). Centres lie on \([0, 1]\). Unless a width is set, the Gaussian standard deviation is \(1/N_b\). The ridge penalty is \(10^{-3}\). Attention reads an expectation under one Gaussian density per head. `expected_psi` ignores truncation of that density to \([0, 1]\).

Default codec attention is the query-only density. That form is close to the text classifier of Martins et al. 2020, where one document vector gives \((\mu, \sigma^2)\). With a query-only density, the attended position depends on the query and stays independent of the signal content. `codec_density=keys` implements the query-key scores of Martins, Marinho, and Martins, which is the \(\infty\)-former form. The continuous denoiser is optional. The default denoiser mixes the \(N_b\) coefficients with ordinary attention.

Still not implemented from the \(\infty\)-former: convolutional smoothing before the fit, the KL penalty on \(\sigma^2\), unbounded memory, and sticky memories. Those serve long streams. The tasks here are whole short sequences. A mixture of Gaussians or the truncated-parabola density is also unimplemented. Each head still has one unimodal density.

The stored state is a finite coefficient tensor. Encoding the same latent at two lengths produces two coefficient tensors unless `fit_grid` is set. A fixed fit grid was tried and is not the default.
