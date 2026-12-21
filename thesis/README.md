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
| `experiments/plot_signal.py` | Writes `experiments/out/signal_pipeline.png` and `signal_pipeline.csv`. |
| `tests/test_signal_pipeline.py` | Length change, readout shape, diffusion shapes, and the fixed canvas. |

The earlier classifier remains in `data/synthetic.py`, `model/attn_continuous.py`, `train.py`, and `experiments/`.

### Tasks

Content is a function of \(t \in [0, 1]\). Token \(i\) of a length-\(K\) rendering sits at \(t_i = i/K\).

- **stretch.** `token(t) = 1 + floor(t * (V - 1))`. Source and target are the same ramp. Changing the length changes which token sits at a given index.
- **motif.** Three labelled events at continuous times, painted onto the grid. Token 0 is background. Target length may differ from source length.
- **reverse.** The same events, with times mirrored. A model that only resamples the source in time gets this task wrong.

Length is not an input to the denoiser. Evaluation renders one source, denoises once, and reads the same signal out at lengths 16, 24, 32, and 40. Length 40 is not in the training set.

### Why the readout exists

The thing we need at the end is still a token sequence. Diffusion happens on the signal so that the latent is not a row of \(K\) slots. Decoding is how that latent becomes tokens, and choosing \(K'\) at decode time is how the output length stays free.

### Diffusion details that mattered

The first implementation predicted the noise \(\epsilon\) and recovered \(x_0\) by dividing by \(\sqrt{\bar\alpha_t}\). At the last diffusion step that division amplified a small error until the coefficients were orders of magnitude too large, and token accuracy collapsed to chance. The denoiser now predicts \(x_0\) directly, and sampled coefficients are clipped to \([-8, 8]\).

A second failure was quieter. Coefficient mean-squared error fell, but most motif positions are background, so the model predicted background and missed the events. Training now adds a token cross-entropy on the readout of the predicted clean signal, and the source coefficients are fused into the denoiser input as well as being the cross-attention memory.

## How to run

From `thesis/`, using the existing virtual environment:

```bash
.venv/bin/python -m pytest tests -q
.venv/bin/python train_signal.py --config configs/signal_small.yaml
.venv/bin/python train_signal.py --config configs/signal_stretch.yaml
.venv/bin/python train_signal.py --config configs/signal_motif.yaml
.venv/bin/python experiments/plot_signal.py
```

Each training command writes `runs/<out_dir>/results.json` and `model.pt`. The runs reported below used an RTX 5060 laptop GPU. The reverse run took about 113 seconds; stretch and motif together took about 166 seconds.

Phase 1 commands are unchanged, for example `python experiments/compare.py --config configs/position_only.yaml`.

## Measured results

One seed, small models (about 0.1M codec parameters and 0.22M denoiser parameters), training lengths 16, 24, and 32. Content accuracy ignores background tokens on the motif tasks; on stretch it equals token accuracy. These numbers are a pipeline check, not a multi-seed result.

Mean content accuracy over the evaluated length pairs:

| Task | Signal diffusion | Signal diffusion at unseen length 40 | Masked canvas, length 32 only | Index seq2seq |
| --- | ---: | ---: | ---: | ---: |
| reverse | 0.875 | 0.840 | 0.950 | 0.326 |
| stretch | 0.977 | 0.957 | 1.000 | 0.455 |
| motif | 0.927 | 0.888 | 0.949 | 0.333 |

The masked canvas was trained to emit length 32. Asking it for length 16, 24, or 40 is refused by the code; those lengths were not generated. On its own canvas it is slightly more accurate than the signal model. The signal model is the one that can be asked for a length after denoising, including length 40.

Exact-match rates are much lower than content accuracy, especially at length 40 (about 0.02 on reverse and motif). A one-token shift of a painted event breaks an exact match even when the event is otherwise recovered. That metric should not be read as sequence-level success.

The index encoder-decoder, trained for 600 to 800 steps, solved only some length pairs and averaged well below the signal model. It was not tuned. It is a weak baseline under this budget, not a claim that index models cannot learn these tasks.

Two earlier reverse runs are not the reported result. Noise prediction produced content accuracy near 0.16. Clean-coefficient prediction without the token loss reached token accuracy near 0.69, which is close to the background rate, and content accuracy near 0.05.

## What is still open

- More than one seed, and longer training.
- A length head for cases where the output length is determined by the content. In the current tasks, length is a readout choice, and the content does not fix it.
- Real text. The tasks above are synthetic on purpose.
- The Phase 1 items already listed on the explainer: constant-difficulty length sweeps, the short-length conditioning failure, and truncated readouts at the edges of \([0, 1]\).
- The denoiser uses ordinary cross-attention over basis coefficients. Continuous attention is used in the codec, not yet as the denoiser's only mixing step.

## New ideas

Implemented in this pass:

- Render one latent at several lengths, so the task itself separates time from token index.
- Diffuse basis coefficients rather than a length-\(K\) grid.
- Denoise once, then read out several lengths from the same signal.
- Predict clean coefficients instead of noise, after the noise-prediction sampler diverged.
- Add a token loss on the denoised signal, after coefficient error alone ignored the events.

Proposed, not implemented:

- Predict output length from the denoised signal when the task makes length identifiable, and compare that with choosing \(K'\) by hand.
- Use a mixture of Gaussians, or the truncated-parabola density from Martins et al. 2020, so one head can mark several events.
- Train the codec and the diffusion model on real subword sequences, with the same arbitrary-length readout.
- Compare against a block diffusion baseline that can grow length by appending a fixed canvas, which is the discrete workaround this thesis is trying to avoid.
- Score alignment in continuous time (event time error) in addition to token accuracy, so a correct event at a slightly different index is not counted only as a token error.
