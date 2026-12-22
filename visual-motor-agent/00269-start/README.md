# vm-00269 · Learning a starting state or retrieving one

**Complete · 2026-12-21.** Source `exp/vm-00269` · [Plan](../tasks/00284-start.md) · [Previous experiment](../00268-reset/README.md) · [Makefile](Makefile)

**The model learned a useful starting state alongside the new rule from prediction errors alone.** Starting from zero, the learned state reached 99.98% joint accuracy after 3,000 new windows and 100% at 6,000, 12,000 and 24,000. Holding the state at zero reached 66.00% at 24k. All 4,864 old test histories kept every scored pixel unchanged.

**Automatic retrieval worked faster at first.** It reached 45.93% at 500 windows versus 1.20% for learning the state, then the scores tied at every later checkpoint. Retrieval selected exactly the familiar state chosen by hand in [vm-00268](../00268-reset/README.md). That opening was also the only one that repeated in the bank. This test cannot tell whether similarity beats a simple frequency count.

[Watch the forecasts](/home/user/data/research/visual-motor-agent/exp_00269/videos/forecast.mp4) · [Chart](/home/user/data/research/visual-motor-agent/exp_00269/images/accuracy.png) · [Exact scores](/home/user/data/research/visual-motor-agent/exp_00269/summary.json) · [Memory probes](/home/user/data/research/visual-motor-agent/exp_00269/probe.json)

![Four starting states, both rules over time, accuracy by delay and earlier tasks](images/accuracy.png)

## One decision at the opening

In the familiar rule R, an opening page of e precedes two cue pages. At each of 16 positions the second letter is one step forward or backward around a, b, c, d. Unrelated distractors follow. The correct answer is m for a forward step and n for a backward step. Novel rule N opens with f and reverses the answers. The two tests share cues and distractors. A second history in each pair swaps the two cues. A cell earns joint credit only when the rendered +7 glyph is correct in **both orders under both rules**, four answers in total.

The model learns a key for recognizing the new context and keeps the branch choice outside recurrent memory. On an opening match the GRU receives a replacement state, once, immediately after the first four frames. It then processes the actual cues and distractors. The original Transformer sees the last 24 frames. All new arms start from the calibrated seed 1 [vm-00266 Budget](../00266-loop/README.md) checkpoint with the same spare branch and inherited optimizer state.

| Method | State supplied on a new opening |
| --- | --- |
| Familiar | Original hand-picked state from one R training opening. We re-evaluated the saved vm-00268 checkpoints. |
| Zero | A fixed array of zeros at every new opening. |
| Learned | One trainable array shared by all new histories, initialized at zero. The branch and array learn from the same prediction error. |
| Retrieved | A fixed state selected once at recruitment by matching subsequent visual context against earlier calibration histories. |

We used the same 24,000 new windows in the same order, in batches of four. Branch 0 updated its 25,792 parameters with Adam at 0.0002. Learned also updated 512 new parameters with a separate Adam at 0.003. A tanh keeps the starting values within the GRU range. Gradients pass through the frozen GRU from the loss on eight future frames, which adds the mean squared code and pixel errors. No starting-state target or old episode supplied a gradient. Outside branch 0, all existing parameters, optimizer moments and clocks stayed fixed.

The selector has a known recruitment opportunity at the first batch, before any branch update. The old model's error triggers a search for a recurring visual key in those four histories. The pre-recruitment checkpoint sends everything through the original predictor. Once recruited, the selector matched every one of the 24,000 new training windows, all 1,536 new test histories and no old test history. The task has constant markers and known episode boundaries.

## Which methods passed?

Joint accuracy in percent across 12,288 paired cells. R remained at 100%, so the joint score also equals N accuracy.

| N training windows | Familiar | Zero | Learned | Retrieved |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0.00 | 0.00 | 0.00 | 0.00 |
| 500 | 45.93 | 1.50 | 1.20 | 45.93 |
| 3,000 | 99.98 | 4.16 | 99.98 | 99.98 |
| 6,000 | 100.00 | 5.39 | 100.00 | 100.00 |
| 12,000 | 100.00 | 47.13 | 100.00 | 100.00 |
| 24,000 | 100.00 | 66.00 | 100.00 | 100.00 |

The planned requirement was at least 95% overall and 90% at both unseen delays, plus exact retention and correct routing. Familiar, Learned and Retrieved first passed at the 3k check, with just two misses each at the shortest delay. All three passed at every later check. Zero never passed.

### Does the trained branch still depend on its starting state?

Scores at 24k. Column headings give distractor frames. Training covered 12 to 32 frames. The last two delays were unseen. At 24 frames or longer, neither cue is in the Transformer's window. Each delay has 2,048 paired cells.

| Method | Joint hits | Joint % | 12 | 16 | 24 | 32 | 48 | 64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Familiar | 12,288 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| Zero | 8,110 | 66.00 | 73.10 | 74.27 | 73.44 | 68.36 | 60.74 | 46.09 |
| Learned | 12,288 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| Retrieved | 12,288 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| Learned → 0 | 3,859 | 31.40 | 37.45 | 37.06 | 34.81 | 30.22 | 24.12 | 24.76 |
| Retrieved → 0 | 3,210 | 26.12 | 23.88 | 24.02 | 25.39 | 27.34 | 27.10 | 29.00 |

For the last two rows we cleared the starting state only at evaluation, keeping the trained branch. Learned fell to 31.40% and Retrieved to 26.12%. The branches still relied on their starting states. Zero trained with a cleared state throughout and did better than either of these mismatched evaluations. Zero improved from 47.13% at 12k to 66.00% at 24k. Its eventual ceiling is unknown.

All methods preserved the scored forecasts for A and D letter transformations, earlier first-page recall and Discs. A and D remained at 88.56% and 88.27%, joint A/D at 86.10%, earlier order recall at 99.56% and food localization within two pixels at +8 at 47.07%.

## Which state did retrieval choose?

We reconstructed the first 128 histories of the original calibration shuffle using the frozen calibrated model. The sample contained 28 A, 35 D, 25 first-page recall and 40 R histories. We grouped identical opening pixels and retained the post-opening state and a signature for each group. The signature averages the 64 visual channels over locations and all observed clips after the opening, then over histories with equal weight.

At recruitment the query used the same signature averaged over the first four N histories, excluding their markers. The selection used no targets or task identities. We chose the smallest root mean square distance and kept that state fixed. Later histories could use the selected state immediately after their opening. This one-time choice uses observations from the full initial group, so it does not demonstrate selection from the first frame of an entirely new task.

The chosen entry was the R opening, distance 0.01876. The runner-up came from first-page recall, distance 0.03154. The R entry occurred 40 times and each of the other 88 entries occurred once. Its saved state matched the hand-picked state byte for byte. The two resulting branches were trained separately. Familiar precomputed frozen features in batches of 128, while the new arms computed them in batches of four. Their pooled scores agree even though their N images can differ slightly.

## Did learning reconstruct the familiar state?

We fitted binary linear classifiers to the normalized state after the cues and after all distractors, using only N training windows with the final starting state. The classifiers share coefficients across positions and delays and use a ridge penalty of 1. The probe columns below report paired N accuracy on held-out data. The next two columns measure mean distances between final 32-value states at one position, first for opposite cue orders on N, then for matching orders under different markers. The last column measures the Euclidean distance of the entire 512-value starting array from Familiar.

| Method | After cues % | After gap % | Opposite orders | Different markers | Start vs Familiar |
| --- | ---: | ---: | ---: | ---: | ---: |
| Familiar | 100.00 | 100.00 | 2.738 | 0.00021 | 0.00 |
| Zero | 100.00 | 37.85 | 2.996 | 3.42429 | 14.54 |
| Learned | 100.00 | 100.00 | 2.808 | 0.85794 | 12.61 |
| Retrieved | 100.00 | 100.00 | 2.738 | 0.00021 | 0.00 |

Learned found a different state that supported equally accurate predictions. Zero also left a large distance between opposite orders, yet its simple classifier recovered only 37.85% of paired answers after the gap. A large distance alone does not say how consistently the same answer can be read across examples. The binary probes bypass image generation and serve as diagnostics. The joint scores above use the actual predicted images.

## Decision and limits

**Use Learned as the next baseline.** It adds 2 KiB of float32 state at inference, plus the optimizer state during training. It requires no bank of earlier starting states or manual choice. Retrieved has a clear early advantage here. Its bank of 89 states and signatures required revisiting calibration inputs in this reconstruction. The decision would need testing with equally frequent prior contexts before attributing that advantage to similarity.

This single seed uses two rules with identical cue dynamics, a clear opening marker and a free branch. The experiment does not test autonomous discovery of repeated switches, reuse when all branches are busy or acquisition of an unrelated memory skill. The established open tests were reused. The closed exam stayed unopened.

## Reproduction

[Inputs](../dev/reserve_cache.py) · [Context bank](../dev/start_bank.py) · [State and optimizer](../dev/start_model.py) · [Training](../dev/start_train.py) · [Evaluation](../dev/start_eval.py) · [Scores](../dev/start_scores.py) · [Probes](../dev/start_probe.py) · [Audit](../dev/start_audit.py) · [Checks](../dev/start_checks.py) · [Media](../dev/start_media.py)

Use the project's Python environments, RTX 3090 and archived vm-00222, vm-00263, vm-00266 and vm-00268 data. Allow 3.4 GiB for temporary features and about 0.6 GiB for results. The video shows the first open pair with 24 distracting frames under each marker. Run from this directory.

```sh
export OUT="$(mktemp -d)"
export CACHE="$OUT/features"
make test run
```

A clean export of `exp/vm-00269` passed 17 tests. The cached inputs, every model and optimizer checkpoint, training traces, 26 forecast archives, scores, routing statistics, diagnostic probes, chart and video reproduced byte for byte. The CPU audit also passed.

## Next

Take a longer stream containing repeated switches between familiar and novel contexts without announcing when the rule changes. Keep episode boundaries for this first test. Compare Learned with the same learner initialized by retrieval using equally frequent prior openings. Measure false recruitment, recovery time, branch reuse, joint accuracy and changes to old forecasts.
