# vm-00368 · Starting with the unknown rule leaves its specialist intact for 60,000 ticks

**Complete · 2026-12-22.** Source `exp/vm-00368` · [Plan](../tasks/00383-dstart.md) · [Order](../dev/dstart.py) · [Training](../dev/five_train.py) · [Scoring](../dev/five_eval.py) · [Audit](../dev/five_check.py) · [Movie](../dev/five_media.py) · [Makefile](Makefile)

With D first, both policies learned it in the first 500 ticks and kept it accessible for 60,000 ticks without practice. At the end of that gap both scored 88.32% D. The first Transformer lost A immediately. An untouched second copy covered A until A training began.

[Watch the forecasts](/home/user/data/research/visual-motor-agent/exp_00368/videos/forecast.mp4) · [Detailed results](/home/user/data/research/visual-motor-agent/exp_00368/summary.json)

![Deployed accuracy and training choices with D first](images/accuracy.png)

## Does the starting world matter?

We swapped the first two visits of [vm-00367](../00367-five/README.md). All 192 input episode hashes match in the new order. This moves D ahead of the first A practice and lengthens D's absence from 36,000 to 60,000 ticks. Those effects cannot be separated here.

Each policy started with five independent 2,699,200-parameter Transformers, all copied from the same vm-00241 checkpoint at 960,000 ticks. Each inherited 900,480 AdamW updates, including moments. The predictors knew A and moving Discs. They had never trained on D. Vision from vm-00222 stayed frozen. Together the five sets of weights and moments take about 162 MB in float32 before vision and working memory.

Each 500-tick episode has a known start. The router receives neither the world ID nor the visit boundaries. Each predictor uses the first 16 frames to forecast the next eight. At frame 24 we can measure the sum of latent and pixel mean squared errors. Greedy selects the smallest total every time. Quarter keeps the previous writer unless another reduces its error by more than 25%. When seeking the best candidate, ties go to the lowest index. The margin rule still favors the incumbent. Only the selected Transformer learns, once per completed 24-to-8 window, 469 updates per episode at learning rate 0.00003. There is no training replay. Both policies see the same seed-1 episodes on an RTX 4090.

For each separate open test history, both policies select the minimum-error predictor afresh using the observed suffix. This evaluates access with 24 frames of context. The training writer can differ. No future target enters that choice. The test then asks for eight new frames. A shifts letters and D substitutes letters on boards with the same final view. Each letter score counts 14,336 cells at +7. Joint requires both forecasts correct on the 13,349 cells where the answers differ. Food and poison count 2,048 objects each within two pixels at +8. All scores below are percentages. Informed joint uses the best individual model for each letter rule selected with the test answers, for diagnosis only.

## How the five divided the work

| Policy | Visit | T1 | T2 | T3 | T4 | T5 | Within-visit switches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | D to 24,000 | 48 | 0 | 0 | 0 | 0 | 0 |
|  | A to 48,000 | 0 | 16 | 15 | 17 | 0 | 23 |
|  | Discs to 72,000 | 0 | 4 | 15 | 10 | 19 | 33 |
|  | A to 84,000 | 0 | 24 | 0 | 0 | 0 | 0 |
|  | D to 96,000 | 24 | 0 | 0 | 0 | 0 | 0 |
| Quarter | D to 24,000 | 48 | 0 | 0 | 0 | 0 | 0 |
|  | A to 48,000 | 0 | 48 | 0 | 0 | 0 | 0 |
|  | Discs to 72,000 | 0 | 48 | 0 | 0 | 0 | 0 |
|  | A to 84,000 | 0 | 0 | 24 | 0 | 0 | 0 |
|  | D to 96,000 | 24 | 0 | 0 | 0 | 0 | 0 |

Counts are training episodes. Each policy performed 90,048 updates. Greedy changed the writer 59 times, including 56 changes within visits. Quarter changed three times, all between visits. The first episode started with identical predictions. Index order gave T1 the first D exposure in both policies. T1's forced A fell from 88.09% to 6.37% in 469 updates while D rose from 6.80% to 88.30%. T2 was the first unused copy and supplied every A forecast from 500 through 24,000 ticks.

During the first A visit, both policies chose exactly the same writers as in their A-first runs, shifted by one index. All 22,512 A training losses per policy and the corresponding four models' weight and moment hashes matched those runs at each episode boundary. D had effectively taken one copy out of contention for A.

## Deployed scores

| Policy | Tick | A | D | Joint | Food | Poison | Informed joint |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | 0 | 88.09 | 6.80 | 0.20 | 55.91 | 61.62 | 0.20 |
|  | 500 | 88.09 | 88.30 | 86.24 | 55.96 | 61.67 | 86.24 |
|  | 24,000 | 88.09 | 88.32 | 86.40 | 55.86 | 61.67 | 86.40 |
|  | 48,000 | 87.65 | 88.32 | 86.22 | 56.54 | 63.38 | 86.40 |
|  | 72,000 | 87.70 | 88.32 | 86.20 | 55.13 | 63.09 | 86.40 |
|  | 84,000 | 86.98 | 88.32 | 86.16 | 55.71 | 63.33 | 86.40 |
|  | 96,000 | 86.98 | 88.04 | 86.08 | 55.71 | 63.33 | 86.29 |
| Quarter | 0 | 88.09 | 6.80 | 0.20 | 55.91 | 61.62 | 0.20 |
|  | 500 | 88.09 | 88.30 | 86.24 | 55.96 | 61.67 | 86.24 |
|  | 24,000 | 88.09 | 88.32 | 86.40 | 55.86 | 61.67 | 86.40 |
|  | 48,000 | 87.67 | 88.32 | 86.16 | 55.71 | 61.23 | 86.40 |
|  | 72,000 | 88.06 | 88.32 | 86.37 | 56.79 | 64.50 | 86.40 |
|  | 84,000 | 87.52 | 88.32 | 86.27 | 56.59 | 64.36 | 86.40 |
|  | 96,000 | 87.52 | 88.04 | 86.15 | 56.59 | 64.36 | 86.28 |

Minimum scores across 24 scheduled checks for A, food and poison, and from 24,000 for D and joint. Both policies passed the 80% A and 45% food floors throughout and met 80% D and 60% joint at every reading from tick 500. No intervening dip can be excluded.

| Policy | A | D | Joint | Food | Poison |
| --- | ---: | ---: | ---: | ---: | ---: |
| Greedy | 86.98 | 88.04 | 86.06 | 51.95 | 59.96 |
| Quarter | 87.51 | 88.04 | 86.15 | 54.74 | 60.11 |

## Before D returned

Forced scores and actual selections at 84,000 follow. There were 896 histories per letter rule and 1,024 for Discs.

| Policy | Model | Episodes | A | D | Food | A reads | D reads | Discs reads |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | 1 | 48 | 6.42 | 88.32 | 52.00 | 0 | 896 | 0 |
|  | 2 | 44 | 86.95 | 6.70 | 52.05 | 661 | 0 | 157 |
|  | 3 | 30 | 88.44 | 6.81 | 55.32 | 89 | 0 | 290 |
|  | 4 | 27 | 87.65 | 6.88 | 55.03 | 103 | 0 | 196 |
|  | 5 | 19 | 89.01 | 6.93 | 56.15 | 43 | 0 | 381 |
| Quarter | 1 | 48 | 6.42 | 88.32 | 52.00 | 0 | 896 | 0 |
|  | 2 | 96 | 87.47 | 6.69 | 55.86 | 124 | 0 | 654 |
|  | 3 | 24 | 86.98 | 6.71 | 56.10 | 493 | 0 | 179 |
|  | 4 | 0 | 88.09 | 6.80 | 55.91 | 279 | 0 | 191 |
|  | 5 | 0 | 88.09 | 6.80 | 55.91 | 0 | 0 | 0 |

At every check from 500 onward, both policies chose T1 on every D history. After pretraining, T1 received only D updates. Its saved weights and moments at the visit endpoints from 24,000 through 84,000 were identical. Its D score before return was close to the 88.39% and 88.29% in vm-00367.

All five Greedy models trained by tick 48,500. Quarter gave both the first A and the Discs visits to T2, then sent A to T3. T4 and T5 received no new training. The identical T4 won ties and contributed 279 A and 191 Discs reads at 84,000. T2/T1/T3 could satisfy the A/D/food requirements throughout the late checks in both policies, including the joint threshold for T2/T1. That retrospective grouping includes idle copies early on. At 24,000, five model IDs still represented only two distinct sets of weights. No single model scored above 0.48% joint after D training started.

## Limits and reproduction

This is a reordered stream on one seed. Identical initialization creates a reserve of equivalent old models. The test uses known episode starts, without testing how to find a change in an uninterrupted stream. Stable D here follows directly from assigning its writer no other training.

All 157 tests passed. The audit reconstructed the training observations and every choice from the logged errors. It recomputed the errors directly from pixels at 46 episode openings, independently replayed 4,690 gradient updates across visit openings, verified the checkpoint clocks and regenerated all 62 sets of model forecasts across both policies. Independent scoring checked the deployed and forced predictions. The audit used the saved states between sampled episodes. The closed exam stayed sealed.

From this directory with the project environments and archives vm-00222, vm-00241 and vm-00243, run

```sh
export OUT="$(mktemp -d)"
make test run CARD=1
```

Use an empty output directory. Training, open scoring, an independent audit and the video run in order. The audit's --replay checks saved updates without training the evaluated predictors. To check the cross-order comparison, compare the first 48 A episodes in the two policies against their corresponding vm-00367 logs. The row hashes use indices 2–5 here and 1–4 there, numbered from one.

A clean export of `exp/vm-00368` matched the source manifest and passed 157 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Test whether a high-error alarm can protect the specific A writer when A comes first, then remove exact ties by initializing the five from different points in pretraining.
