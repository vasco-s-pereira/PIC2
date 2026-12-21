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
| `experiments/diagnose_sampling.py` | Locates where length-40 sampling loses event alignment. |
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

The baseline comparison below is the earlier three-seed run, before the reverse fix. Content accuracy ignores background tokens on the motif tasks; on stretch it equals token accuracy. Each cell is the mean over seeds of the mean over evaluated length pairs, plus or minus the sample standard deviation across seeds. Source files: `runs/signal_*_s*/results.json` and `experiments/out/signal_seeds.json`.

Mean content accuracy, before the reverse fix:

| Task | Signal diffusion | Signal diffusion at length 40 | Masked canvas, one model per length | Index seq2seq, free generation |
| --- | ---: | ---: | ---: | ---: |
| reverse | 0.398 ± 0.413 | 0.380 ± 0.399 | 0.944 ± 0.007 | 0.366 ± 0.016 |
| stretch | 0.959 ± 0.027 | 0.942 ± 0.036 | 1.000 ± 0.000 | 0.461 ± 0.000 |
| motif | 0.903 ± 0.041 | 0.864 ± 0.047 | 0.940 ± 0.005 | 0.367 ± 0.003 |

Reverse content accuracy was 0.875, 0.169, and 0.149 on seeds 0, 1, and 2. On motif, length 40 content accuracy was 0.864 ± 0.047, and exact match at length 40 was 0.028 ± 0.007.

### Why reverse seeds 1 and 2 collapsed

Codec pretraining itself was not the failure. After the same 800 reconstruction steps, seeds 0, 1, and 2 all reconstructed the reverse target at content accuracy about 1.000, and the coefficient standard deviation was about 0.53 on each seed.

The collapse happened during diffusion training. After that training, reading the codec's own encoding of the target back to tokens gave content accuracy 0.126, 0.023, and 0.002. Coefficient standard deviation rose to 0.661, 0.884, and 0.875. Seed 0 still used the source: swapping in another source gave content accuracy 0.896 against that source's reverse, and a zero source gave 0.045. Seeds 1 and 2 also changed their output when the source changed, but content accuracy stayed at 0.171 and 0.154. Giving those denoisers the true target coefficients at diffusion step 0 produced content accuracy 0.180 and 0.161. Seed 1 almost never emitted token 3. Seed 2 over-emitted token 5. The failed seeds did not ignore the source and did not explode. The codec stopped being a readable token code, and the denoiser did not learn the reverse map in that code.

Keeping a reconstruction loss during diffusion fixed that. On seeds 0 through 4, reverse content accuracy was 0.912, 0.931, 0.904, 0.924, and 0.915, mean 0.917 ± 0.010. Length 40 content accuracy was 0.886 ± 0.011. Exact match was 0.299 ± 0.019, and 0.027 ± 0.005 at length 40. After this training, reverse seed 1 reconstructed its target at content accuracy 0.999. These reverse runs did not retrain the baselines. The baseline columns above are the earlier measurements.

The same reconstruction loss was then tried on stretch and motif, seeds 0, 1, and 2. Stretch content accuracy was 0.952 ± 0.014, against 0.959 ± 0.027 before. Stretch exact match fell from 0.481 ± 0.177 to 0.349 ± 0.035, and length 16 exact match fell from 0.925 ± 0.130 to 0.667 ± 0.000. Motif content accuracy was 0.900 ± 0.017, against 0.903 ± 0.041 before. Motif exact match was 0.339 ± 0.021, against 0.354 ± 0.031. The reverse recipe therefore uses the reconstruction loss. Stretch and motif keep the earlier recipe.

### Boundary errors, before and after

Motif exact match, mean ± sample standard deviation over seeds 0, 1, and 2:

| Length | Content before | Exact before | Content after training at length 40 | Exact after training at length 40 |
| --- | ---: | ---: | ---: | ---: |
| 16 | 0.943 ± 0.038 | 0.737 ± 0.051 | 0.950 ± 0.010 | 0.650 ± 0.031 |
| 24 | 0.899 ± 0.040 | 0.408 ± 0.055 | 0.927 ± 0.015 | 0.385 ± 0.040 |
| 32 | 0.905 ± 0.041 | 0.242 ± 0.015 | 0.930 ± 0.017 | 0.307 ± 0.051 |
| 40 | 0.864 ± 0.047 | 0.028 ± 0.007 | 0.905 ± 0.021 | 0.102 ± 0.023 |

The after columns trained with lengths 16, 24, 32, and 40, and with the reconstruction loss. Length 40 was therefore seen during training. Length 40 exact match rose, and length 16 exact match fell.

The cause has two parts. First, the codec after the original diffusion training could still recover motif events, content accuracy 1.000, but it could not read the same target back exactly: oracle exact match on motif seed 0 was 0.781, 0.277, 0.016, and 0.002 at lengths 16, 24, 32, and 40. A codec trained only to reconstruct, with the same 16 basis functions, reached oracle exact match 0.885 at length 40. Narrowing the basis width from 0.0625 to 0.03 lowered that fresh-codec exact match to 0.574. Raising the basis count to 32 raised it to 0.998. The original training had spoiled a readout that the basis can otherwise do.

Second, repairing the codec did not repair the samples. With the reconstruction loss, motif seed 0 oracle exact match at length 40 was 0.830, but sample exact match stayed at 0.024. On the original motif seed 0 model, every labelled event was still present at length 40, and the mean absolute error of the event center was 0.0116. The length-40 grid step is 0.025. The signed center error averaged -0.0003, so the shift is scatter rather than a constant bias. 0.350 of events were off by more than half a grid step.

Other attempts, motif seed 0 unless noted:

| Attempt | Content | Exact | Length 40 exact |
| --- | ---: | ---: | ---: |
| Original motif seed 0 | 0.927 | 0.360 | 0.027 |
| Reconstruction loss | 0.881 | 0.325 | 0.024 |
| 32 basis functions, with reconstruction loss | 0.935 | 0.246 | 0.012 |
| Train for 6000 diffusion steps | 0.932 | 0.311 | 0.022 |
| Event-center loss | 0.933 | 0.337 | 0.031 |
| Train at length 40 | 0.914 | 0.355 | 0.097 |

The 32-basis model reconstructed its own targets at oracle exact match 0.996 at length 40, and its samples were worse. A sharper readout turned the remaining denoising error into more token errors. Reverse seed 0, with the reconstruction loss and length 40 in training, reached length 40 exact match 0.070, against 0.029 with the reconstruction loss alone. That reverse check is one seed.

### Where length-40 sampling loses alignment

The earlier full evaluation of the reconstruction checkpoint, motif seed 0, measured oracle exact match 0.830 and sample exact match 0.024 at length 40. The diagnostic below uses 256 examples, generator seed 11, and source length 32, so its absolute scores differ from that full evaluation. The same checkpoint is the one whose readout of the true signal was already repaired.

On that diagnostic, decoding the true length-40 coefficients gave exact match 0.812 and mean event-center error 0.0004. The length-40 grid step is 0.025. One denoiser pass on lightly noised true coefficients, at diffusion step 0, already dropped exact match to 0.129 and raised the center error to 0.0114. The same pass at length 16 stayed at exact match 0.996. At lengths 24 and 32, step-0 exact match was 0.629 and 0.555. The first ancestral sampling step, from noise, had length-40 exact match 0.031 and center error 0.0122. The final sample had exact match 0.016 and center error 0.0159, with no labelled event missing. Accumulation over the chain made the center error a little worse. It did not create the shift. A second pass at step 0 dropped exact match from 0.132 to 0.059, so the denoiser does not leave a clean length-40 code unchanged.

The coefficient code depends on the length used to render the sequence. Encoding the true target at length 32 and decoding that code at length 40 gave exact match 0.105. Encoding at length 40 and decoding at length 40 gave 0.812. The sampled coefficients were closer to the length-16 code, mean squared error 0.316, than to the length-40 code, mean squared error 0.831. Of the 40 length-40 readout times, 8 lie on a training grid from lengths 16, 24, and 32. Later basis coefficients carried the largest coefficient error: on the final sample, mean squared error rose from 0.030 on the first basis to 4.000 on the last. Replacing one sampled basis with the true length-40 basis did not reduce the center error.

Length-40 sample exact match stayed low for every source length on that diagnostic: 0.016, 0.027, and 0.016 from source lengths 16, 24, and 32. The loss follows the readout length. The original motif seed 0 checkpoint, without the reconstruction loss, showed the same one-step pattern: oracle exact match at length 40 was 0.004, and the step-0 prediction had exact match 0.070 and center error 0.0084.

The alignment is lost in the denoiser's clean-coefficient prediction, including from lightly noised true coefficients. The final readout of the true length-40 signal is not the main loss, and the sampling chain does not create the shift.

### Sampling-gap checks, length 40 unseen

Training lengths stayed 16, 24, and 32. Auxiliary readout lengths 48 and 64 were added only as extra token losses on the denoised signal. Means are over seeds 0, 1, and 2, with the sample standard deviation.

Motif, before and after reconstruction loss plus auxiliary readout:

| Length | Content before | Exact before | Content after | Exact after |
| --- | ---: | ---: | ---: | ---: |
| 16 | 0.943 ± 0.038 | 0.737 ± 0.051 | 0.975 ± 0.004 | 0.780 ± 0.033 |
| 24 | 0.899 ± 0.040 | 0.408 ± 0.055 | 0.942 ± 0.012 | 0.472 ± 0.048 |
| 32 | 0.905 ± 0.041 | 0.242 ± 0.015 | 0.962 ± 0.002 | 0.494 ± 0.080 |
| 40 | 0.864 ± 0.047 | 0.028 ± 0.007 | 0.920 ± 0.008 | 0.073 ± 0.017 |

Length-40 exact match after this recipe was 0.092, 0.064, and 0.063. On the same diagnostic as above, seed 0 oracle exact match at length 40 was 0.805, and the step-0 prediction had exact match 0.234 and center error 0.0064. The sample gap is smaller than 0.024 against 0.830, and it is still large.

Reverse already used the reconstruction loss. Adding the same auxiliary readout, seeds 0, 1, and 2, changed content accuracy from 0.916 ± 0.014 to 0.940 ± 0.010 and exact match from 0.293 ± 0.014 to 0.451 ± 0.027. Length-40 exact match changed from 0.026 ± 0.003 to 0.080 ± 0.021.

Stretch with auxiliary readout, and without the reconstruction loss, reached content accuracy 1.000 ± 0.000 and exact match 1.000 ± 0.000, against 0.959 ± 0.027 and 0.481 ± 0.177 before. Stretch with both the reconstruction loss and auxiliary readout reached content accuracy 1.000 ± 0.000 and exact match 1.000 ± 0.000. Length-40 exact match on that second stretch recipe was 1.000, 1.000, and 0.998.

Seed-0 motif checks that did not beat reconstruction plus auxiliary readout at length 40:

| Attempt | Content | Exact | Length 40 exact |
| --- | ---: | ---: | ---: |
| Auxiliary readout alone | 0.954 | 0.456 | 0.072 |
| Fixed fit grid of 64 | 0.889 | 0.333 | 0.031 |
| Identity loss at diffusion step 0 | 0.882 | 0.154 | 0.012 |
| Frozen codec, auxiliary readout | 0.876 | 0.352 | 0.042 |
| Length-64 coefficient target, reconstruction, auxiliary readout | 0.938 | 0.493 | 0.072 |
| Auxiliary readout at 44, 48, 52, 56, 60, and 64, with reconstruction | 0.936 | 0.471 | 0.072 |
| Fixed fit grid of 64, reconstruction, auxiliary readout | 0.921 | 0.471 | 0.079 |
| Coefficient MSE weight 0.25, reconstruction, auxiliary readout | 0.922 | 0.445 | 0.067 |
| Reconstruction and auxiliary readout | 0.944 | 0.491 | 0.092 |

Auxiliary readout alone raised seed-0 length-40 exact match from 0.027 to 0.072, and the same diagnostic then measured oracle exact match 0.000 at length 40. The reconstruction loss kept that oracle readout in place.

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

- Exact match at length 40. With length 40 unseen, reconstruction loss plus auxiliary readout raised motif length-40 exact match from 0.028 ± 0.007 to 0.073 ± 0.017. The diagnostic still finds the shift in the denoiser's one-step prediction. Training at length 40 had raised that exact match to 0.102 ± 0.023, and length 40 was then a training length.
- The reconstruction loss is the reverse recipe. On stretch it lowered exact match. It is not the stretch or motif default.
- The length-head numbers above are from the run before the reverse fix. They were not rerun.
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

Tried after the boundary diagnosis, and not adopted as the default:

- Reconstruction loss on motif. It restored oracle exact match at length 40 from 0.002 to 0.830 on seed 0, and sample exact match stayed at 0.024.
- 32 basis functions. Oracle exact match at length 40 was 0.996, and sample exact match fell to 0.012.
- Twice as many diffusion steps. Length 40 exact match was 0.022.
- An event-center loss. Length 40 exact match was 0.031, and the mean event-time error was 0.0182.
- Training at length 40. Length 40 exact match rose to 0.102 ± 0.023 over three seeds, and length 16 exact match fell to 0.650 ± 0.031.

Tried after the sampling diagnosis, with length 40 still unseen:

- Auxiliary readout at lengths 48 and 64, alone. Motif seed 0 length-40 exact match was 0.072, and oracle exact match on the diagnostic fell to 0.000.
- A fixed fit grid of 64. Length-40 exact match was 0.031.
- An identity loss that asks the denoiser to leave a clean code unchanged. Length-40 exact match was 0.012, and length-16 exact match fell to 0.402.
- Freezing the codec while using auxiliary readout. Length-40 exact match was 0.042.
- A length-64 coefficient target, with reconstruction and auxiliary readout. Length-40 exact match was 0.072.
- Auxiliary readout on six lengths from 44 to 64, with reconstruction. Length-40 exact match was 0.072.
- A fixed fit grid together with reconstruction and auxiliary readout. Length-40 exact match was 0.079.
- Coefficient MSE weight 0.25, with reconstruction and auxiliary readout. Length-40 exact match was 0.067.
- Reconstruction loss plus auxiliary readout at lengths 48 and 64. Over three seeds, motif length-40 exact match was 0.073 ± 0.017. Reverse and stretch were not hurt on the checks above. This is the measured recipe for that comparison. It is not written into the default motif config, and length-40 exact match remains well below content accuracy.
