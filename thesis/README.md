# Signal-to-signal diffusion for language

This directory holds the thesis code. The Phase 1 classifier is unchanged: it compares discrete softmax attention with continuous-time attention on a synthetic task that has a known Bayes-optimal accuracy. On top of that, the repository now has a first end-to-end version of the thesis pipeline:

1. A token sequence is encoded as a continuous-time signal, stored as basis coefficients \(B \in \mathbb{R}^{N_b \times d}\).
2. A diffusion model denoises those coefficients, conditioned on a source signal.
3. A readout turns the denoised signal into tokens at a length \(K'\) that is chosen after denoising.

The claim this code is built to test is narrow. Continuous diffusion for text, continuous-time noising clocks, function-space diffusion, and variable-length generation by blocks or edits are already published. What is implemented here is the stack that was still open: continuous-attention signals, diffusion of that signal, and a readout whose length is not fixed before denoising. Nearest published neighbors, which this code does not claim to replace, are LD4LG, Diffusion-LM, DiffuSeq, masked diffusion (MDLM, LLaDA, BD3-LM), and edit models (DiffusER, Edit Flows).

The illustrated write-up is [`explainer/index.html`](explainer/index.html).

## What each new part does

| Path | Role |
| --- | --- |
| `data/seq_tasks.py` | Three deterministic tasks defined in continuous time: `stretch`, `motif`, and `reverse`. The same latent can be rendered at any length. |
| `model/signal_codec.py` | Tokens to coefficients, and coefficients back to tokens at a caller-chosen length. |
| `model/diffusion.py` | Cosine DDPM on the coefficient tensor, and a denoiser that predicts clean coefficients. |
| `model/baselines.py` | Masked diffusion on a fixed canvas, and an index-position encoder-decoder. |
| `train_signal.py` | Trains the codec, the diffusion model, and both baselines, then evaluates them. |
| `configs/signal_small.yaml` | Reverse task, the default small run. |
| `configs/signal_stretch.yaml`, `configs/signal_motif.yaml` | The other two tasks. |
| `model/length_head.py` | Predicts the readout length from the source coefficients, on the length-cued tasks. |
| `experiments/run_signal_seeds.py` | Trains seeds 0, 1, and 2 and writes mean and spread. |
| `experiments/diagnose_index.py` | Compares index teacher forcing with free generation. |
| `experiments/plot_signal.py` | Writes `experiments/out/signal_pipeline.png` and `signal_pipeline.csv`. |
| `tests/test_signal_pipeline.py` | Length change, readout shape, diffusion shapes, and the fixed canvas. |

The earlier classifier remains in `data/synthetic.py`, `model/attn_continuous.py`, `train.py`, and `experiments/`.

### Tasks

Content is a function of \(t \in [0, 1]\). Token \(i\) of a length-\(K\) rendering sits at \(t_i = i/K\).

- **stretch.** `token(t) = 1 + floor(t * (V - 1))`. Source and target are the same ramp. Changing the length changes which token sits at a given index.
- **motif.** Three labelled events at continuous times, painted onto the grid. Token 0 is background. Target length may differ from source length.
- **reverse.** The same events, with times mirrored. A model that only resamples the source in time gets this task wrong.

Length is not an input to the denoiser. Evaluation renders one source, denoises once, and reads the same signal out at lengths 16, 24, 32, and 40. Length 40 is not in the training set of the main runs.

On the length-cued variants, the first event label is 1, 2, 3, or 4 and selects target length 16, 24, 32, or 40. A length head reads the source coefficients and predicts that choice. Stretch has no such cue: the ramp does not say which length to emit.

### Why the readout exists

The thing we need at the end is still a token sequence. Diffusion happens on the signal so that the latent is not a row of \(K\) slots. Decoding is how that latent becomes tokens, and choosing \(K'\) at decode time is how the output length stays free.

### Diffusion details that mattered

The first implementation predicted the noise \(\epsilon\) and recovered \(x_0\) by dividing by \(\sqrt{\bar\alpha_t}\). At the last diffusion step that division amplified a small error until the coefficients were orders of magnitude too large, and token accuracy collapsed to chance. The denoiser now predicts \(x_0\) directly, and sampled coefficients are clipped to \([-8, 8]\).

A second failure was quieter. Coefficient mean-squared error fell, but most motif positions are background, so the model predicted background and missed the events. Training now adds a token cross-entropy on the readout of the predicted clean signal, and the source coefficients are fused into the denoiser input as well as being the cross-attention memory.

## How to run

From `thesis/`, using the existing virtual environment:

```bash
.venv/bin/python -m pytest tests -q
.venv/bin/python experiments/run_signal_seeds.py --seeds 0 1 2 --length
.venv/bin/python experiments/diagnose_index.py
.venv/bin/python experiments/plot_signal.py
```

Each training command writes `runs/<out_dir>/results.json` and `model.pt`. The runs reported below used an RTX 5060 laptop GPU. One reverse seed, including four masked canvases and 4000 index steps, took about 3 minutes.

Phase 1 commands are unchanged, for example `python experiments/compare.py --config configs/position_only.yaml`.

## Measured results

Three seeds (0, 1, 2), small models, training lengths 16, 24, and 32. Content accuracy ignores background tokens on the motif tasks; on stretch it equals token accuracy. Each cell is the mean over seeds of the mean over evaluated length pairs, plus or minus the sample standard deviation across seeds. Source files: `runs/signal_*_s*/results.json` and `experiments/out/signal_seeds.json`.

Mean content accuracy:

| Task | Signal diffusion | Signal diffusion at length 40 | Masked canvas, one model per length | Index seq2seq, free generation |
| --- | ---: | ---: | ---: | ---: |
| reverse | 0.398 ± 0.413 | 0.380 ± 0.399 | 0.944 ± 0.007 | 0.366 ± 0.016 |
| stretch | 0.959 ± 0.027 | 0.942 ± 0.036 | 1.000 ± 0.000 | 0.461 ± 0.000 |
| motif | 0.903 ± 0.041 | 0.864 ± 0.047 | 0.940 ± 0.005 | 0.367 ± 0.003 |

Reverse is not stable. Content accuracy was 0.875, 0.169, and 0.149 on seeds 0, 1, and 2. The earlier one-seed reverse result, 0.875, is seed 0 only. Motif and stretch stayed in a narrower range. On motif, length 40 content accuracy was 0.864 ± 0.047, and exact match at length 40 was 0.028 ± 0.007.

The masked canvas cannot emit a length other than the canvas it was built with. The comparison trains one masked model per evaluated length, including 16, 24, and 40, each for the same number of steps. Padding a short target onto a longer canvas would score the padding, and cutting a length-32 canvas would misplace tokens whose index depends on length. Each masked model is trained at the length it is scored on, including length 40. The signal model is not trained at length 40. On that protocol the masked models are more accurate than the signal model at every length measured here. Masked content accuracy at lengths 16, 24, 32, and 40 was 0.966, 0.934, 0.960, and 0.914 on reverse; 1.000 at every length on stretch; and 0.967, 0.931, 0.947, and 0.915 on motif.

### Length from the model

The length head was trained on the length-cued reverse and motif tasks, seeds 0, 1, and 2. A wrong predicted length scores 0 for that example.

| Task | Length accuracy | Content, given length | Content, predicted length | Exact, given length | Exact, predicted length |
| --- | ---: | ---: | ---: | ---: | ---: |
| reverse, length cue | 0.998 ± 0.002 | 0.734 ± 0.137 | 0.733 ± 0.138 | 0.079 ± 0.094 | 0.079 ± 0.094 |
| motif, length cue | 0.988 ± 0.011 | 0.913 ± 0.014 | 0.902 ± 0.016 | 0.396 ± 0.017 | 0.393 ± 0.020 |

The head recovers the length. On motif, predicted-length content accuracy is close to given-length content accuracy. On reverse, the length cue does not remove the seed instability: given-length content accuracy was 0.617, 0.699, and 0.885.

### Why exact match is lower than content accuracy

On motif, a sequence can miss an exact match by a few tokens while most event positions stay correct. Mean token errors per sequence were 0.383 ± 0.104 at length 16 and 2.726 ± 0.132 at length 40. Among sequences that were not exact, the mean Hamming distance was 1.286 ± 0.103 at length 16 and 2.801 ± 0.118 at length 40. The fraction of errors that sat on an event boundary was 0.925 ± 0.019 at length 16 and 0.965 ± 0.017 at length 40. Exact match falls faster than content accuracy because the number of boundaries grows with length, and one boundary token is enough to spoil the whole sequence. Content accuracy ignores background and averages over event positions, so a shifted edge can leave most of the event correct.

On reverse seed 0, the same pattern holds: at length 40, content accuracy was 0.840, exact match was 0.018, mean errors were 3.201, and 0.908 of those errors were on a boundary. Seeds 1 and 2 are a different failure: mean errors at length 40 were about 10, and exact match was 0.

One training fix was tried on motif seed 0: weight the token loss by 4 at positions where the target token changes. Content accuracy fell from 0.927 to 0.891, and exact match fell from 0.360 to 0.337. A separate post-process on the same checkpoint, replacing a token that disagrees with two agreeing neighbours, dropped length-16 exact match from 0.998 to 0.188 on a 512-example check at source length 32, because a one-token event looks like the spike that rule removes. Neither attempt is used in the table above.

### Index baseline budget

The index model was trained for the same number of updates as the diffusion model: 4000 steps on reverse and 3000 on stretch and motif. Every training length pair was visited in turn. Length 40 was not a training length.

That budget is enough for teacher forcing and not enough for free generation. On seed 0, mean content accuracy was:

| Task | Teacher-forced content | Free-generation content |
| --- | ---: | ---: |
| reverse | 0.777 | 0.364 |
| stretch | 0.908 | 0.461 |
| motif | 0.753 | 0.345 |

The table at the top reports free generation, which is the generation setting used for the other models. The gap says the index baseline is not failing only because it never saw the next token. It is still weaker at length 40, where teacher-forced content on seed 0 was 0.424 on reverse, 0.725 on stretch, and 0.439 on motif. Stretch free generation was 1.000 at length 24 and 0.250, 0.344, and 0.250 at lengths 16, 32, and 40, on every seed.

Two earlier reverse runs are not the reported result. Noise prediction produced content accuracy near 0.16. Clean-coefficient prediction without the token loss reached token accuracy near 0.69, which is close to the background rate, and content accuracy near 0.05.

A later check froze the codec during reverse training on seed 1. Content accuracy rose from 0.169 to 0.597. That is one seed, and it is still well below the seed-0 result, so the reported reverse numbers stay the unfrozen three-seed runs.

## What is still open

- Reverse training that works on more than one seed. The length head does not fix that.
- Exact match, especially at length 40. Boundary reweighting and neighbour smoothing did not fix it.
- Index free generation. Teacher forcing is higher than the free-running score under the matched step budget.
- Real text. A later experiment would train the same coefficient diffusion on a small subword corpus, read the denoised signal out at the gold length and at a predicted length, and compare token accuracy, exact match, and length error with a masked canvas and an autoregressive baseline. That experiment has not been run.
- The Phase 1 items already listed on the explainer: constant-difficulty length sweeps, the short-length conditioning failure, and truncated readouts at the edges of \([0, 1]\).
- The denoiser uses ordinary cross-attention over basis coefficients. Continuous attention is used in the codec, not yet as the denoiser's only mixing step.

## New ideas

Implemented:

- Render one latent at several lengths, so the task itself separates time from token index.
- Diffuse basis coefficients rather than a length-\(K\) grid.
- Denoise once, then read out several lengths from the same signal.
- Predict clean coefficients instead of noise, after the noise-prediction sampler diverged.
- Add a token loss on the denoised signal, after coefficient error alone ignored the events.
- Predict the readout length from the source signal when the first event label names that length.
- Train one masked canvas per evaluated length, so the fixed-canvas baseline is scored at 16, 24, 32, and 40.

Did not work, and is not part of the reported model:

- Upweighting boundary tokens in the motif loss.
- Smoothing isolated token disagreements after readout.
- Freezing the codec as a full repair of the reverse seed failure. Seed 1 rose from 0.169 to 0.597.

Proposed, not implemented:

- Use a mixture of Gaussians, or the truncated-parabola density from Martins et al. 2020, so one head can mark several events.
- Train the codec and the diffusion model on real subword sequences, with the same arbitrary-length readout.
- Compare against a block diffusion baseline that can grow length by appending a fixed canvas.
- Score alignment in continuous time (event time error) in addition to token accuracy, so a correct event at a slightly different index is not counted only as a token error.
- A readout that predicts event edges, rather than an independent token at each grid point, aimed at the exact-match gap.
