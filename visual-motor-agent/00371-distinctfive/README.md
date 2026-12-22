# vm-00371 · Five different starting checkpoints still produce a D specialist

**Complete · 2026-12-22.** Source `exp/vm-00371` · [Plan](../tasks/00386-distinctfive.md) · [Training](../dev/distinctfive.py) · [Scoring](../dev/five_eval.py) · [Audit](../dev/distinctfive_check.py) · [Movie](../dev/five_media.py) · [Makefile](Makefile)

Exact ties between identical pretrained copies were unnecessary on this stream. Both policies chose T5 for every D episode and retained D at 88.30% through 36,000 ticks without practice. Greedy kept the most-used A model. With the 25% margin, the only initial A writer became the D specialist and lost A.

[Watch the forecasts](/home/user/data/research/visual-motor-agent/exp_00371/videos/forecast.mp4) · [Detailed results](/home/user/data/research/visual-motor-agent/exp_00371/summary.json)

![Five checkpoints with different pretraining histories compete for 192 episodes](images/accuracy.png)

## Remove identical starting weights

We repeated [vm-00367](../00367-five/README.md) with the same 192 episodes and training rules. Only the initial bank changed. T1 kept the original 960k checkpoint. T2–T5 changed. The table gives fresh open readings on this device. Each 2,699,200-parameter Transformer started from a different checkpoint along the same vm-00241 A and Discs trajectory, with that checkpoint's optimizer moments and clock. None had trained on D. Vision from vm-00222 stayed frozen. All five parent hashes and clocks were checked, including the extra A boards up to episode 1,943 in the latest parent when checking overlap.

| Model | Parent tick | Updates | A | D | Food |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 960,000 | 900,480 | 88.09 | 6.80 | 55.91 |
| 2 | 959,500 | 900,011 | 87.72 | 6.80 | 54.35 |
| 3 | 720,000 | 675,360 | 87.21 | 6.76 | 47.41 |
| 4 | 963,000 | 903,294 | 87.21 | 6.73 | 56.84 |
| 5 | 972,000 | 911,736 | 87.11 | 6.74 | 56.84 |

Each 500-tick episode has a known start. The router receives neither the world ID nor the visit boundaries. Each predictor uses the first 16 frames to forecast the next eight. At frame 24 we can measure the sum of latent and pixel mean squared errors. Greedy selects the smallest total every time. Quarter keeps the previous writer unless another reduces its error by more than 25%. When seeking the best candidate, ties go to the lowest index. The margin rule still favors the incumbent. Only the selected Transformer learns, once per completed 24-to-8 window, 469 updates per episode at learning rate 0.00003. There is no training replay. Both policies see the same seed-1 episodes on an RTX 4090.

For each separate open test history, both policies select the minimum-error predictor afresh using the observed suffix. This evaluates access with 24 frames of context. The training writer can differ. No future target enters that choice. The test then asks for eight new frames. A shifts letters and D substitutes letters on boards with the same final view. Each letter score counts 14,336 cells at +7. Joint requires both forecasts correct on the 13,349 cells where the answers differ. Food and poison count 2,048 objects each within two pixels at +8. All scores below are percentages. Informed joint uses the best individual model for each letter rule selected with the test answers, for diagnosis only.

## Where the updates went

| Policy | Visit | T1 | T2 | T3 | T4 | T5 | Within-visit switches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | A to 24,000 | 0 | 19 | 3 | 12 | 14 | 21 |
|  | D to 48,000 | 0 | 0 | 0 | 0 | 48 | 0 |
|  | Discs to 72,000 | 23 | 2 | 1 | 22 | 0 | 28 |
|  | A to 84,000 | 0 | 24 | 0 | 0 | 0 | 0 |
|  | D to 96,000 | 0 | 0 | 0 | 0 | 24 | 0 |
| Quarter | A to 24,000 | 0 | 0 | 0 | 0 | 48 | 0 |
|  | D to 48,000 | 0 | 0 | 0 | 0 | 48 | 0 |
|  | Discs to 72,000 | 48 | 0 | 0 | 0 | 0 | 0 |
|  | A to 84,000 | 0 | 0 | 0 | 24 | 0 | 0 |
|  | D to 96,000 | 0 | 0 | 0 | 0 | 24 | 0 |

No opening had a tie for the lowest error in either policy. Greedy switched 53 times, 49 within visits. All five models received updates. T2 took 19 of the first 48 A episodes, more than any other model. Its forced A never fell below 87.01% from the end of A practice through the end of Discs. T5, which took 14 A episodes, had the lowest opening error on D and traded 86.96% A for 6.44% A in 469 updates.

Quarter switched only three times, all between visits. T5 took every initial A episode. The best challenger at D entry was T3, with error lower by just 0.90%. T5 therefore stayed and fell from 87.13% A to 6.32%. During the first D visit, unused models T1–T4 covered every A history. T2 and T3 never received new training. At 84,000 they still accounted for 445 of 896 A and 178 of 1,024 Discs histories.

## Retrieval and loss

| Policy | Tick | A | D | Joint | Food | Poison | Informed joint |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | 0 | 87.65 | 6.84 | 0.12 | 55.57 | 61.28 | 0.20 |
|  | 24,000 | 87.74 | 6.77 | 0.13 | 55.62 | 62.74 | 0.20 |
|  | 24,500 | 87.75 | 88.31 | 86.19 | 55.71 | 62.21 | 86.31 |
|  | 48,000 | 87.75 | 88.30 | 86.24 | 55.71 | 62.21 | 86.40 |
|  | 72,000 | 88.16 | 88.30 | 86.16 | 56.54 | 63.28 | 86.44 |
|  | 84,000 | 86.91 | 88.30 | 86.01 | 56.30 | 63.33 | 86.44 |
|  | 96,000 | 86.91 | 88.32 | 85.95 | 56.30 | 63.33 | 86.31 |
| Quarter | 0 | 87.65 | 6.84 | 0.12 | 55.57 | 61.28 | 0.20 |
|  | 24,000 | 87.58 | 6.80 | 0.09 | 55.86 | 61.04 | 0.20 |
|  | 24,500 | 87.70 | 88.11 | 86.06 | 55.91 | 60.84 | 86.13 |
|  | 48,000 | 87.70 | 88.30 | 86.31 | 55.86 | 60.84 | 86.40 |
|  | 72,000 | 87.67 | 88.30 | 86.28 | 56.84 | 62.89 | 85.28 |
|  | 84,000 | 87.28 | 88.30 | 86.19 | 56.59 | 62.99 | 85.28 |
|  | 96,000 | 87.28 | 88.29 | 86.11 | 56.59 | 62.99 | 85.21 |

Each policy used 90,048 updates and first passed all four thresholds at 24,500. Minimum values below use all 24 readings for A, food and poison, and the readings starting at 48,000 for D and joint. The scheduled readings show no breaches of 80% A, 45% food, 80% D and 60% joint in those intervals.

| Policy | A | D | Joint | Food | Poison |
| --- | ---: | ---: | ---: | ---: | ---: |
| Greedy | 86.91 | 88.15 | 85.95 | 51.86 | 58.98 |
| Quarter | 87.28 | 88.25 | 86.11 | 54.54 | 60.74 |

Before D returned, forced scores and actual choices were as follows. The denominator for each letter rule is 896 histories and for Discs it is 1,024.

| Policy | Model | Episodes | A | D | Food | A reads | D reads | Discs reads |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | 1 | 23 | 89.04 | 6.93 | 55.03 | 1 | 0 | 459 |
|  | 2 | 45 | 86.87 | 6.67 | 51.86 | 610 | 0 | 94 |
|  | 3 | 4 | 87.00 | 6.75 | 46.92 | 157 | 0 | 61 |
|  | 4 | 34 | 87.90 | 6.80 | 56.64 | 128 | 0 | 410 |
|  | 5 | 62 | 6.58 | 88.30 | 47.02 | 0 | 896 | 0 |
| Quarter | 1 | 48 | 87.81 | 6.82 | 56.45 | 113 | 0 | 641 |
|  | 2 | 0 | 87.72 | 6.80 | 54.35 | 253 | 0 | 117 |
|  | 3 | 0 | 87.21 | 6.76 | 47.41 | 192 | 0 | 61 |
|  | 4 | 24 | 86.92 | 6.68 | 56.59 | 338 | 0 | 205 |
|  | 5 | 96 | 6.55 | 88.30 | 45.02 | 0 | 896 | 0 |

T5 always took all 896 D histories and zero A histories after learning D. Its weights were unchanged through the absence. Its own food score eventually fell below threshold, ending at 42.92% for Greedy and 41.16% for Quarter. No single model exceeded 0.55% joint after D arrived. At every late check, Greedy T2/T5/T1 and Quarter T4/T5/T1 could separately cover A, D and food, including joint for each A/D pair. This test of available skills is retrospective.

[vm-00367](../00367-five/README.md) with identical starting copies had 55 and three switches and late joint minima of 86.08% and 86.13%. Here the reader could distinguish all five models immediately, yet the division between one D model and several old-rule alternatives persisted. The five checkpoints share much of their history. This comparison says little about independently initialized networks or the number required.

## Verification and reproduction

All 162 tests passed. The audit reconstructed the training observations and every choice from the logged errors. It recomputed the errors directly from pixels at 46 episode openings, independently replayed 4,690 gradient updates across visit openings, verified the checkpoint clocks and regenerated all 73 sets of model forecasts across both policies. Independent scoring checked the deployed and forced predictions. The audit used the saved states between sampled episodes. The closed exam stayed sealed.

From this directory with the project environments and archives vm-00222, vm-00241 and vm-00243, run

```sh
export OUT="$(mktemp -d)"
make test run CARD=1
```

Use an empty output directory. Training, open scoring, an independent audit and the video run in order. The audit's --replay checks saved updates without training the evaluated predictors. All five source checkpoints come from the same Run directory.

A clean export of `exp/vm-00371` matched the source manifest and passed 162 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Remove episode boundaries and compare actual forecasts made before the outcomes arrive on two uninterrupted recordings.
