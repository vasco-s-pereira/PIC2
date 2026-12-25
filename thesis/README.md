# Signal-to-signal diffusion for language

This directory holds the thesis code. The Phase 1 classifier is unchanged: it compares discrete softmax attention with continuous-time attention on a synthetic task that has a known Bayes-optimal accuracy. On top of that, the repository now has a first end-to-end version of the thesis pipeline:

1. A token sequence is encoded as a continuous-time signal, stored as basis coefficients \(B \in \mathbb{R}^{N_b \times d}\).
2. A diffusion model denoises those coefficients, conditioned on a source signal.
3. A readout turns the denoised signal into tokens at a length \(K'\) that is chosen after denoising.

The claim this code is built to test is narrow. Continuous diffusion for text, continuous-time noising clocks, function-space diffusion, and variable-length generation by blocks or edits are already published. What is implemented here is the stack that was still open: continuous-attention signals, diffusion of that signal, and a readout whose length is not fixed before denoising. Nearest published neighbors, which this code does not claim to replace, are LD4LG, Diffusion-LM, DiffuSeq, masked diffusion (MDLM, LLaDA, BD3-LM), and edit models (DiffusER, Edit Flows).

The illustrated write-up is [`explainer/index.html`](explainer/index.html). The LaTeX in `report/` is an older copy: the current report is on Overleaf.

## What each new part does

| Path | Role |
| --- | --- |
| `data/seq_tasks.py` | Three deterministic tasks defined in continuous time: `stretch`, `motif`, and `reverse`. The same latent can be rendered at any length. |
| `model/signal_codec.py` | Tokens to coefficients, and coefficients back to tokens at a caller-chosen length. |
| `model/diffusion.py` | Cosine DDPM on the coefficient tensor, and a denoiser that predicts clean coefficients. |
| `model/baselines.py` | Masked diffusion on a fixed canvas, and an index-position encoder-decoder that receives the requested output length. |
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

Each training command writes `runs/<out_dir>/results.json` and `model.pt`. The runs reported below used an RTX 5060 laptop GPU. One reverse seed on the current setup, including four masked canvases and 4000 index steps, took about 5 minutes.

Phase 1 commands are unchanged, for example `python experiments/compare.py --config configs/position_only.yaml`.

## Ablations of the signal pipeline (December 2026)

`experiments/attention_ablation.py` trains each variant on motif and reverse, seeds 0, 1 and 2, on CPU, with the current recipe (reconstruction loss and auxiliary readout) and without baselines. Scores are means over lengths 16, 24, 32 and 40, and at length 40 alone, plus or minus the sample standard deviation over seeds. Source: `experiments/out/attention_ablation.json`.

| Task | Variant | Content | Exact | Content at 40 | Exact at 40 |
| --- | --- | ---: | ---: | ---: | ---: |
| motif | query (default) | 0.933 ± 0.013 | 0.422 ± 0.078 | 0.899 ± 0.016 | 0.065 ± 0.025 |
| motif | keys | 0.948 ± 0.008 | 0.468 ± 0.014 | 0.916 ± 0.011 | 0.076 ± 0.013 |
| motif | codec attention off (`none`) | 0.935 ± 0.021 | 0.427 ± 0.037 | 0.901 ± 0.023 | 0.064 ± 0.009 |
| motif | no codec layers | 0.919 ± 0.009 | 0.433 ± 0.016 | 0.884 ± 0.010 | 0.064 ± 0.011 |
| motif | continuous denoiser | 0.943 ± 0.018 | 0.456 ± 0.010 | 0.912 ± 0.022 | 0.078 ± 0.013 |
| motif | keys and continuous denoiser | 0.937 ± 0.006 | 0.471 ± 0.022 | 0.904 ± 0.010 | 0.078 ± 0.010 |
| motif | centred grid and basis | 0.921 ± 0.008 | 0.326 ± 0.011 | 0.915 ± 0.010 | 0.061 ± 0.007 |
| reverse | query (default) | 0.934 ± 0.014 | 0.446 ± 0.029 | 0.903 ± 0.015 | 0.082 ± 0.013 |
| reverse | keys | 0.933 ± 0.021 | 0.437 ± 0.019 | 0.900 ± 0.019 | 0.074 ± 0.008 |
| reverse | codec attention off (`none`) | 0.923 ± 0.014 | 0.367 ± 0.048 | 0.892 ± 0.014 | 0.054 ± 0.003 |
| reverse | no codec layers | 0.726 ± 0.173 | 0.341 ± 0.072 | 0.700 ± 0.169 | 0.051 ± 0.014 |
| reverse | continuous denoiser | 0.932 ± 0.018 | 0.352 ± 0.070 | 0.904 ± 0.016 | 0.055 ± 0.015 |
| reverse | keys and continuous denoiser | 0.939 ± 0.014 | 0.385 ± 0.026 | 0.911 ± 0.014 | 0.063 ± 0.006 |
| reverse | centred grid and basis | 0.908 ± 0.018 | 0.314 ± 0.025 | 0.902 ± 0.018 | 0.062 ± 0.003 |

- **Continuous attention in the denoiser** (`denoiser_attention=continuous`) does not help. On motif it is within seed noise of the softmax denoiser; on reverse, exact match falls from 0.446 to 0.352 and length-40 exact match from 0.082 to 0.055.
- **Codec layers matter on reverse.** Without any codec layers (`codec_layers=0`), two of the three reverse seeds train poorly (content 0.626, 0.926 and 0.626). On motif the effect is small. The real-text pilot points the other way (below), so the effect depends on the task.
- **The centred layout** (`grid=centred`: tokens at (i + 1/2)/K, centres at (j + 1/2)/N_b) makes the first and last coefficients equally well determined, but it does not close the length-40 gap and lowers exact match at the training lengths (motif 0.326 against 0.422). The centred grid also moves where motif events land on the token grid, so the task is not identical to the default.

## Real-text pilot (Multi30k)

`experiments/text_pilot.py` trains the signal model and the two baselines on Multi30k: copy, reverse, or English→German (`--task de`). It reports codec reconstruction, a noise sweep, a source ablation and several samplers, scored with BLEU. `experiments/run_text_density.py` downloads the data and compares query-only and key-based codec attention. Both need `pip install "tokenizers<1.0" sacrebleu`. `--task` is copy, rev or a target language: `de` reads Multi30k, and `pt` with `--splits train,dev,test` reads the TED English–Portuguese corpus that `experiments/get_ted.py` downloads.

English→German, 830 test sentences, one seed, every model given the reference length:

| Setup | Steps | BLEU |
| --- | ---: | ---: |
| Codec on the true target coefficients | 4000 | 100.0 |
| Signal model, token snapping (`--norm 1 --tskew 0.5 --srcmem 1`), GPU | 60000 | 12.4 |
| Same, keys in the codec, GPU | 60000 | 12.3 |
| Signal model, no codec layers, token loss weight 0.1, guidance 2.0 (`--codec_layers 0 --ce_weight 0.1 --cfg_drop 0.1`), re-noising sampler with snapping, CPU | 6000 | 11.4 |
| Masked canvas, GPU | 60000 | 21.0 |
| Index model, GPU | 60000 | 27.5 |

The denoiser's single prediction from pure noise reaches about the same BLEU as the whole 40-step chain. Its predictions shrink towards the mean at high noise, and each posterior step builds on them, so the chain drifts from the inputs seen in training. Token snapping (re-encoding the argmax tokens of each prediction) and a re-noising sampler (noising each prediction afresh to the next level) both counter this. A noise-scaled skip connection and self-conditioning were tried and gave no gain; they were removed.

## Measured results

The current comparison uses reconstruction loss and auxiliary readout at lengths 48 and 64. Seeds are 0, 1, and 2. Training lengths are 16, 24, and 32. Length 40 is unseen for the signal model and for the index model. Each masked canvas is one model trained at the length it is scored on, including length 40. Content accuracy ignores background tokens on reverse and motif; on stretch it equals token accuracy. Each cell is the mean over seeds of the mean over source lengths, plus or minus the sample standard deviation across seeds. Source files: `runs/signal_*_s*/results.json`, `experiments/out/signal_seeds.json`, and `experiments/out/signal_pipeline.csv`.

Mean over lengths 16, 24, 32, and 40:

| Task | Signal content | Signal exact | Masked content | Masked exact | Index free content | Index free exact | Index teacher-forced content | Index teacher-forced exact |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| reverse | 0.940 ± 0.010 | 0.451 ± 0.027 | 0.944 ± 0.007 | 0.469 ± 0.002 | 0.740 ± 0.022 | 0.475 ± 0.101 | 0.785 ± 0.020 | 0.475 ± 0.101 |
| stretch | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.811 ± 0.005 | 0.750 ± 0.000 | 0.915 ± 0.012 | 0.750 ± 0.000 |
| motif | 0.950 ± 0.005 | 0.455 ± 0.043 | 0.940 ± 0.005 | 0.445 ± 0.007 | 0.659 ± 0.156 | 0.365 ± 0.263 | 0.719 ± 0.125 | 0.365 ± 0.263 |

The overall index means include length 40. On the training lengths, index free-generation content was 0.949 ± 0.024 on reverse, 1.000 ± 0.000 on stretch, and 0.843 ± 0.200 on motif. Teacher-forced content on those lengths was 0.962 ± 0.022, 1.000 ± 0.000, and 0.881 ± 0.155.

Reverse, content accuracy and exact match:

| Length | Signal content | Signal exact | Masked content | Masked exact | Index free content | Index free exact | Index teacher-forced content | Index teacher-forced exact |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 0.966 ± 0.008 | 0.761 ± 0.030 | 0.966 ± 0.011 | 0.783 ± 0.011 | 0.973 ± 0.012 | 0.788 ± 0.059 | 0.974 ± 0.012 | 0.788 ± 0.059 |
| 24 | 0.933 ± 0.010 | 0.474 ± 0.005 | 0.934 ± 0.012 | 0.517 ± 0.010 | 0.925 ± 0.023 | 0.567 ± 0.121 | 0.943 ± 0.027 | 0.567 ± 0.121 |
| 32 | 0.954 ± 0.008 | 0.490 ± 0.059 | 0.960 ± 0.006 | 0.523 ± 0.006 | 0.949 ± 0.037 | 0.543 ± 0.226 | 0.969 ± 0.027 | 0.543 ± 0.226 |
| 40 | 0.907 ± 0.013 | 0.080 ± 0.021 | 0.914 ± 0.011 | 0.052 ± 0.009 | 0.112 ± 0.048 | 0.000 ± 0.000 | 0.254 ± 0.091 | 0.000 ± 0.000 |

Stretch, content accuracy and exact match:

| Length | Signal content | Signal exact | Masked content | Masked exact | Index free content | Index free exact | Index teacher-forced content | Index teacher-forced exact |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| 24 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| 32 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| 40 | 1.000 ± 0.000 | 0.999 ± 0.001 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.244 ± 0.021 | 0.000 ± 0.000 | 0.661 ± 0.048 | 0.000 ± 0.000 |

Stretch length-40 signal exact match was 1.000, 1.000, and 0.998.

Motif, content accuracy and exact match:

| Length | Signal content | Signal exact | Masked content | Masked exact | Index free content | Index free exact | Index teacher-forced content | Index teacher-forced exact |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 0.975 ± 0.004 | 0.780 ± 0.033 | 0.967 ± 0.013 | 0.786 ± 0.010 | 0.830 ± 0.259 | 0.573 ± 0.413 | 0.835 ± 0.251 | 0.573 ± 0.413 |
| 24 | 0.942 ± 0.012 | 0.472 ± 0.048 | 0.931 ± 0.009 | 0.482 ± 0.028 | 0.815 ± 0.195 | 0.418 ± 0.325 | 0.878 ± 0.123 | 0.418 ± 0.325 |
| 32 | 0.962 ± 0.002 | 0.494 ± 0.080 | 0.947 ± 0.008 | 0.467 ± 0.018 | 0.883 ± 0.146 | 0.469 ± 0.312 | 0.928 ± 0.091 | 0.469 ± 0.312 |
| 40 | 0.920 ± 0.008 | 0.073 ± 0.017 | 0.915 ± 0.003 | 0.046 ± 0.003 | 0.109 ± 0.030 | 0.000 ± 0.000 | 0.233 ± 0.034 | 0.000 ± 0.000 |

Motif index seed 2 did not reach the other two seeds. At length 16, free-generation content was 0.970, 0.989, and 0.532, and teacher-forced content was 0.973, 0.987, and 0.546. The final index training loss was 0.048, 0.053, and 0.211. The step budget stayed at 3000.

Signal content and exact match on this rerun match the earlier reconstruction-plus-auxiliary measurement. The baseline columns are from the same rerun.

### Earlier baseline comparison

The table below is the earlier three-seed run, before the reverse fix and before the index length input. Those baseline numbers are not the current comparison.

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

The same reconstruction loss was then tried on stretch and motif, seeds 0, 1, and 2. Stretch content accuracy was 0.952 ± 0.014, against 0.959 ± 0.027 before. Stretch exact match fell from 0.481 ± 0.177 to 0.349 ± 0.035, and length 16 exact match fell from 0.925 ± 0.130 to 0.667 ± 0.000. Motif content accuracy was 0.900 ± 0.017, against 0.903 ± 0.041 before. Motif exact match was 0.339 ± 0.021, against 0.354 ± 0.031. The reverse recipe therefore uses the reconstruction loss. Stretch and motif kept the earlier recipe in that check. The current comparison adds both the reconstruction loss and auxiliary readout on all three tasks.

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

The masked canvas cannot emit a length other than the canvas it was built with. The comparison trains one masked model per evaluated length, including 16, 24, 32, and 40, each for the same number of steps. Padding a short target onto a longer canvas would score the padding, and cutting a length-32 canvas would misplace tokens whose index depends on length. Each masked model is trained at the length it is scored on, including length 40. The signal model is not trained at length 40. The current per-length masked scores are in the tables at the top of this section. The sentence that follows is from the earlier comparison, before the reverse fix: masked content accuracy at lengths 16, 24, 32, and 40 was 0.966, 0.934, 0.960, and 0.914 on reverse; 1.000 at every length on stretch; and 0.967, 0.931, 0.947, and 0.915 on motif.

### Length from the model

The length head was retrained on the length-cued reverse and motif tasks with the current signal setup: reconstruction loss and auxiliary readout at lengths 48 and 64. Seeds are 0, 1, and 2. A wrong predicted length scores 0 for that example. These runs are not unseen-length runs. To train the head on every length it must predict, `train_diffusion` draws target lengths from `eval_lengths`, so the codec, the denoiser and the head all see length 40 during training. The comment "Length 40 stays unseen" in the length-cued configs refers only to the auxiliary readout lengths.

| Task | Length accuracy | Content, given length | Content, predicted length | Exact, given length | Exact, predicted length |
| --- | ---: | ---: | ---: | ---: | ---: |
| reverse, length cue | 0.999 ± 0.002 | 0.893 ± 0.048 | 0.892 ± 0.049 | 0.317 ± 0.111 | 0.317 ± 0.111 |
| motif, length cue | 1.000 ± 0.000 | 0.934 ± 0.017 | 0.933 ± 0.017 | 0.443 ± 0.003 | 0.443 ± 0.003 |

Given-length content on reverse was 0.945, 0.851, and 0.882. Motif given-length content was 0.940, 0.914, and 0.946. Predicted-length scores stay close to given-length scores because the head recovers the length.

| Task | Length | Length accuracy | Content, given length | Exact, given length | Content, predicted length | Exact, predicted length |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| reverse | 16 | 1.000 ± 0.000 | 0.921 ± 0.060 | 0.591 ± 0.154 | 0.921 ± 0.060 | 0.591 ± 0.154 |
| reverse | 24 | 0.998 ± 0.003 | 0.896 ± 0.046 | 0.317 ± 0.116 | 0.895 ± 0.047 | 0.317 ± 0.116 |
| reverse | 32 | 1.000 ± 0.000 | 0.908 ± 0.041 | 0.315 ± 0.156 | 0.908 ± 0.041 | 0.315 ± 0.156 |
| reverse | 40 | 0.996 ± 0.006 | 0.847 ± 0.058 | 0.043 ± 0.024 | 0.844 ± 0.061 | 0.043 ± 0.024 |
| motif | 16 | 0.999 ± 0.001 | 0.951 ± 0.020 | 0.733 ± 0.026 | 0.950 ± 0.019 | 0.732 ± 0.025 |
| motif | 24 | 1.000 ± 0.000 | 0.930 ± 0.032 | 0.476 ± 0.008 | 0.930 ± 0.032 | 0.476 ± 0.008 |
| motif | 32 | 1.000 ± 0.000 | 0.944 ± 0.012 | 0.489 ± 0.033 | 0.944 ± 0.012 | 0.489 ± 0.033 |
| motif | 40 | 1.000 ± 0.000 | 0.909 ± 0.018 | 0.075 ± 0.004 | 0.909 ± 0.018 | 0.075 ± 0.004 |

The earlier length-head table, from the run before the reverse fix, was length accuracy 0.998 ± 0.002 on reverse and 0.988 ± 0.011 on motif, with given-length content 0.734 ± 0.137 and 0.913 ± 0.014. Those reverse seeds were 0.617, 0.699, and 0.885. That table is not the current measurement.

### Why exact match is lower than content accuracy

On the current motif rerun, a sequence can miss an exact match by a few tokens while most event positions stay correct. Mean token errors per sequence were 0.297 ± 0.046 at length 16 and 2.167 ± 0.149 at length 40. Among sequences that were not exact, the mean Hamming distance was 1.226 ± 0.059 at length 16 and 2.335 ± 0.123 at length 40. The fraction of errors that sat on an event boundary was 0.937 ± 0.012 at length 16 and 0.983 ± 0.007 at length 40. Exact match falls faster than content accuracy because the number of boundaries grows with length, and one boundary token is enough to spoil the whole sequence. Content accuracy ignores background and averages over event positions, so a shifted edge can leave most of the event correct.

On reverse seed 0 of the current rerun, at length 40, content accuracy was 0.920, exact match was 0.104, mean errors were 1.974, and 0.983 of those errors were on a boundary.

The earlier motif run, before reconstruction loss and auxiliary readout, had mean errors 0.383 ± 0.104 at length 16 and 2.726 ± 0.132 at length 40, and reverse seed 0 length-40 content accuracy 0.840 with exact match 0.018. Those figures are the earlier measurement.

One training fix was tried on motif seed 0: weight the token loss by 4 at positions where the target token changes. Content accuracy fell from 0.927 to 0.891, and exact match fell from 0.360 to 0.337. A separate post-process on the same checkpoint, replacing a token that disagrees with two agreeing neighbours, dropped length-16 exact match from 0.998 to 0.188 on a 512-example check at source length 32, because a one-token event looks like the spike that rule removes. Neither attempt is used in the table above.

### Index baseline

The index model is trained for the same number of updates as the diffusion model: 4000 steps on reverse and 3000 on stretch and motif. Every training length pair is visited in turn. Length 40 is not a training length. The decoder positions exist up to length 40, and positions 32 through 39 are never used in training.

The earlier free-generation gap was a missing length input. Token \(i\) of a length-\(K\) rendering sits at \(t_i = i/K\), so the correct token depends on the requested length. The old decoder stopped after \(K\) tokens and never received \(K\). Teacher forcing stayed higher because the gold prefix reveals the pace of that length. On seed 0 before the fix, free-generation content was 0.364 on reverse, 0.461 on stretch, and 0.345 on motif, against teacher-forced content 0.777, 0.908, and 0.753. The first 16 generated tokens were the same for requested lengths 16, 24, 32, and 40. Stretch free generation was 1.000 at length 24 and 0.250, 0.344, and 0.250 at lengths 16, 32, and 40. Changing a future token did not change earlier logits, so the causal mask was intact.

The decoder now receives the requested length as an embedding. The tables at the top are the three-seed measurement after that change. On the training lengths, free generation is close to teacher forcing. Length 40 remains a separate limit: index free-generation content at length 40 was 0.112 ± 0.048 on reverse, 0.244 ± 0.021 on stretch, and 0.109 ± 0.030 on motif, and exact match was 0.000 ± 0.000 on each task. Teacher-forced content at length 40 was 0.254 ± 0.091, 0.661 ± 0.048, and 0.233 ± 0.034. A seed-0 stretch check after the length input matched the ramp at lengths 16, 24, and 32. At length 40 the same check emitted the length-24 prefix and then token 7. Length 40 was not added to training.

Two earlier reverse runs are not the reported result. Noise prediction produced content accuracy near 0.16. Clean-coefficient prediction without the token loss reached token accuracy near 0.69, which is close to the background rate, and content accuracy near 0.05.

A later check froze the codec during reverse training on seed 1. Content accuracy rose from 0.169 to 0.597. That is one seed, and it is still well below the seed-0 result, so the reported reverse numbers stay the unfrozen three-seed runs.

## Continuous attention: query-only density against the infinity-former

`ContinuousSelfAttention` used to compute each head's density from the query alone:
\(\mu_i = \mathrm{sigmoid}(w_\mu^\top q_i + b_\mu)\) and \(\sigma_i^2 = \mathrm{softplus}(w_\sigma^\top q_i + b_\sigma)\).
The \(\infty\)-former (Martins et al., 2022, Eqs. 8 to 10) first compares the query with keys built from the signal,
\(s_i = K_h q_i / \sqrt{d_h}\) with \(K_h = B W^K_h \in \mathbb{R}^{N_b \times d_h}\), and applies the two affine maps to \(s_i\).
Without keys, where a head looks cannot depend on what the signal contains, only on the querying token.
Martins et al. (2020) also have no keys in their text classifier, where one document vector gives \((\mu, \sigma^2)\),
so the old version is a legitimate variant, but it is not the attention the thesis cites as its backbone.

Both are now available. `density: keys` is the \(\infty\)-former form, `query` is the earlier form and stays the
default, so the configs reproduce the reported runs, and `none` removes the attention for an ablation. The codec takes
`codec_density`. The denoiser takes `denoiser_attention: continuous`, which replaces softmax self- and cross-attention
over the \(N_b\) coefficient positions with continuous attention over the coefficient signals, using the same keys.
Still not implemented: the \(\infty\)-former's convolutional smoothing before the fit, its KL penalty on \(\sigma^2\),
the unbounded memory and sticky memories, which serve long streams and are not needed for whole short sequences,
and truncation of the densities to \([0, 1]\).

### What changes

`experiments/content_lookup.py` isolates the difference. Four events with random names and values sit at random times,
a prefix token names one of them, and one attention layer must return its value. Chance is 0.2. Trained at length 32,
also scored at 64. Seeds 0, 1 and 2, 3000 steps, `experiments/out/content_lookup.json`:

| Attention | Heads | Accuracy, length 32 | Accuracy, length 64 |
| --- | ---: | ---: | ---: |
| softmax | 1 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| continuous, query only | 1 | 0.735 ± 0.079 | 0.639 ± 0.025 |
| continuous, keys | 1 | 0.865 ± 0.175 | 0.710 ± 0.158 |
| softmax | 4 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| continuous, query only | 4 | 0.922 ± 0.025 | 0.791 ± 0.034 |
| continuous, keys | 4 | 0.994 ± 0.004 | 0.791 ± 0.015 |

Keys help the lookup at the training length. Neither continuous form matches softmax, and neither transfers to length 64.
With a single unimodal density per head, a search over the signal is still harder than a softmax over positions.

`experiments/attention_ablation.py` runs the current recipe (reconstruction loss, auxiliary readout at 48 and 64,
length 40 unseen, baselines skipped) with each variant. Seeds 0, 1 and 2. These runs are on CPU, so the `query` rows
differ from the GPU runs reported above, for example motif exact match 0.422 ± 0.078 here against 0.455 ± 0.043.
Compare the rows of this table with each other only. `experiments/out/attention_ablation.json`:

| Task | Codec density | Denoiser | Content | Exact | Length-40 content | Length-40 exact |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| motif | query | softmax | 0.933 ± 0.013 | 0.422 ± 0.078 | 0.899 ± 0.016 | 0.065 ± 0.025 |
| motif | keys | softmax | 0.948 ± 0.008 | 0.468 ± 0.014 | 0.916 ± 0.011 | 0.076 ± 0.013 |
| motif | none | softmax | 0.935 ± 0.021 | 0.427 ± 0.037 | 0.901 ± 0.023 | 0.064 ± 0.009 |
| motif | keys | continuous | 0.937 ± 0.006 | 0.471 ± 0.022 | 0.904 ± 0.010 | 0.078 ± 0.010 |
| reverse | query | softmax | 0.934 ± 0.014 | 0.446 ± 0.029 | 0.903 ± 0.015 | 0.082 ± 0.013 |
| reverse | keys | softmax | 0.933 ± 0.021 | 0.437 ± 0.019 | 0.900 ± 0.019 | 0.074 ± 0.008 |
| reverse | none | softmax | 0.923 ± 0.014 | 0.367 ± 0.048 | 0.892 ± 0.014 | 0.054 ± 0.003 |
| reverse | keys | continuous | 0.939 ± 0.014 | 0.385 ± 0.026 | 0.911 ± 0.014 | 0.063 ± 0.006 |

With three seeds, keys and query are within noise on both tasks. On motif, keys gave the higher means and a much smaller
spread across seeds, and query was no better than a codec without attention. On reverse, removing the attention lowered
exact match from 0.446 to 0.367, so the codec attention matters there. A continuous-attention denoiser did not help:
it matched the softmax denoiser on motif and lowered reverse exact match from 0.437 to 0.385. The length-40 exact-match
gap is unchanged by every variant, which agrees with the diagnosis that places it in the denoiser's coefficient
prediction rather than in the codec.

## What is still open

- Exact match at length 40. On the current rerun, motif length-40 exact match is 0.073 ± 0.017 and reverse length-40 exact match is 0.080 ± 0.021, with length 40 unseen. The earlier diagnostic still finds the shift in the denoiser's one-step prediction. Training at length 40 had raised motif length-40 exact match to 0.102 ± 0.023, and length 40 was then a training length.
- Index length 40. After the length input, free generation matches teacher forcing on the training lengths, and length 40 stays near zero exact match because those index positions were not trained. Motif index seed 2 also stayed below seeds 0 and 1 on the training lengths.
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
- Reconstruction loss plus auxiliary readout at lengths 48 and 64. Over three seeds, motif length-40 exact match was 0.073 ± 0.017. The current default configs use this recipe, including stretch and motif. Length-40 exact match remains well below content accuracy.
- A length embedding on the index decoder. On the training lengths, free generation is close to teacher forcing. Length 40, still unseen, stays at exact match 0.000 ± 0.000.
