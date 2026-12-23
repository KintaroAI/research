# vm-00386 · A lower hurdle for unused challengers preserved both original letter specialists

**Complete · 2026-12-22.** Source `exp/vm-00386` · [Plan](../tasks/00401-sparegap.md) · [Policy](../dev/sparegap.py) · [Training](../dev/alarmgap.py) · [Schedule](../dev/fivegap.py) · [Scoring](../dev/five_eval.py) · [Audit](../dev/five_check.py) · [Movie](../dev/five_media.py) · [Makefile](Makefile)

All 480 Discs episodes went to T3, T4 and T5. After 240,000 motion ticks T1 still scored 87.06% on A and T2 scored 88.32% on D. Both returned to their original roles. Both settings passed every group and individual requirement on this recording.

[Watch the assignments and forecasts](/home/user/data/research/visual-motor-agent/exp_00386/videos/forecast.mp4) · [Detailed results](/home/user/data/research/visual-motor-agent/exp_00386/summary.json)

![Five predictors across the long absence and the accuracy of the original specialists](images/accuracy.png)

## Protect the two models that already learned

In [vm-00374](../00374-alarmgap/README.md), requiring a 25% improvement to switch cost T2 its D skill. At 10% the bank kept D but T1 lost A. This time we lowered the hurdle specifically for a challenger with no prior assignments. Being unused is a proxy for having less newly acquired knowledge at risk. Even an unused model still contains pretrained skills.

Each policy started with five independent 2,699,200-parameter Transformers, all copied from the same vm-00241 checkpoint at 960,000 ticks. Each inherited 900,480 AdamW updates, including moments. The predictors knew A and moving Discs. They had never trained on D. Vision from vm-00222 stayed frozen. Together the five sets of weights and moments take about 162 MB in float32 before vision and working memory.

Each 500-tick episode has a known start. The router receives neither the world ID nor the visit boundaries. Each predictor uses the first 16 frames to forecast the next eight. At frame 24 we can measure the sum of latent and pixel mean squared errors. Both settings switch for a new lowest-error candidate with no assignments when it beats the incumbent by over 10%. If the best challenger has trained here, Fresh requires over 25% and Half requires over 50%. When seeking the best candidate, ties go to the lowest index. The margin rule still favors the incumbent. Only the selected Transformer learns, once per completed 24-to-8 window, 469 updates per episode at learning rate 0.00003. There is no training replay. Both policies see the same seed-1 episodes on an RTX 3090.

For each separate open test history, both policies select the minimum-error predictor afresh using the observed suffix. This evaluates access with 24 frames of context. The training writer can differ. No future target enters that choice. The test then asks for eight new frames. A shifts letters and D substitutes letters on boards with the same final view. Each letter score counts 14,336 cells at +7. Joint requires both forecasts correct on the 13,349 cells where the answers differ. Food and poison count 2,048 objects each within two pixels at +8. All scores below are percentages. Informed joint uses the best individual model for each letter rule selected with the test answers, for diagnosis only.

Both keep the earlier alarm. When the proposed writer has had at least 32 assignments and its error exceeds three times its prior mean, use the best alternative with at least 32 assignments within its own range. Otherwise try an unused predictor if available. Only assigned episodes enter each predictor's error history.

The original A writer must hold 80% A from 24k through 288k. Another D-trained writer must reach 80% D by 48k and hold it through 300k. The bank needs 80% A and 45% food throughout, plus 80% D and 60% joint from 48k. Check all 30 saved points.

## How the writers changed

| Policy | Visit | T1 | T2 | T3 | T4 | T5 | Within-visit switches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fresh | A to 24,000 | 48 | 0 | 0 | 0 | 0 | 0 |
|  | D to 48,000 | 0 | 48 | 0 | 0 | 0 | 0 |
|  | Discs to 288,000 | 0 | 0 | 31 | 406 | 43 | 7 |
|  | A to 300,000 | 24 | 0 | 0 | 0 | 0 | 0 |
|  | D to 312,000 | 0 | 24 | 0 | 0 | 0 | 0 |
| Half | A to 24,000 | 48 | 0 | 0 | 0 | 0 | 0 |
|  | D to 48,000 | 0 | 48 | 0 | 0 | 0 | 0 |
|  | Discs to 288,000 | 0 | 0 | 28 | 62 | 390 | 2 |
|  | A to 300,000 | 24 | 0 | 0 | 0 | 0 | 0 |
|  | D to 312,000 | 0 | 24 | 0 | 0 | 0 | 0 |

Both arms had one alarm. At tick 24,024 the alarm routed the new letter rule to T2, which reached 88.30% D at 24,500 after 469 updates. At tick 48,024 unused T3 cut error by 23.76% compared with T2. Both policies accepted it. We compared the first 97 episodes with the earlier 10% control. All assignments, errors, losses and logged hashes matched. The two new policies agreed for the first 228 episodes.

Fresh switched writers 11 times, seven inside Discs. Half switched six times, twice inside Discs. All five predictors learned. Every returning A episode went to T1 and every returning D episode to T2. Neither received any gradients during the motion interval. The mechanism protected them by choosing where to write.

## Open retrieval

| Policy | Tick | A | D | Joint | Food | Poison | Informed joint |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fresh | 0 | 88.09 | 6.80 | 0.20 | 55.91 | 61.62 | 0.20 |
|  | 24,000 | 87.67 | 6.79 | 0.14 | 55.66 | 61.28 | 0.20 |
|  | 24,500 | 87.67 | 88.30 | 86.07 | 55.86 | 61.38 | 86.24 |
|  | 48,000 | 87.67 | 88.32 | 86.16 | 55.66 | 61.28 | 86.40 |
|  | 72,000 | 87.67 | 88.32 | 86.16 | 56.88 | 63.48 | 86.37 |
|  | 96,000 | 87.40 | 88.32 | 86.09 | 56.54 | 63.92 | 86.20 |
|  | 144,000 | 87.06 | 88.32 | 86.01 | 57.32 | 64.60 | 86.20 |
|  | 168,000 | 87.06 | 88.32 | 86.01 | 56.64 | 64.60 | 86.20 |
|  | 240,000 | 87.06 | 88.32 | 86.01 | 59.33 | 65.33 | 86.20 |
|  | 264,000 | 87.06 | 88.32 | 86.01 | 56.25 | 64.70 | 86.04 |
|  | 288,000 | 87.06 | 88.32 | 86.01 | 56.01 | 64.84 | 86.04 |
|  | 300,000 | 86.93 | 88.32 | 86.16 | 56.40 | 65.14 | 86.04 |
|  | 300,500 | 86.93 | 88.23 | 86.14 | 56.40 | 65.14 | 85.98 |
|  | 312,000 | 86.93 | 88.02 | 86.07 | 56.40 | 65.14 | 85.94 |
| Half | 0 | 88.09 | 6.80 | 0.20 | 55.91 | 61.62 | 0.20 |
|  | 24,000 | 87.67 | 6.79 | 0.14 | 55.66 | 61.28 | 0.20 |
|  | 24,500 | 87.67 | 88.30 | 86.07 | 55.86 | 61.38 | 86.24 |
|  | 48,000 | 87.67 | 88.32 | 86.16 | 55.66 | 61.28 | 86.40 |
|  | 72,000 | 87.67 | 88.32 | 86.16 | 56.88 | 63.48 | 86.37 |
|  | 96,000 | 87.40 | 88.32 | 86.09 | 56.54 | 63.92 | 86.20 |
|  | 144,000 | 87.06 | 88.32 | 86.01 | 56.05 | 64.16 | 86.20 |
|  | 168,000 | 87.06 | 88.32 | 86.01 | 57.67 | 64.55 | 86.20 |
|  | 240,000 | 87.06 | 88.32 | 86.01 | 59.13 | 64.36 | 86.20 |
|  | 264,000 | 87.06 | 88.32 | 86.01 | 57.37 | 66.16 | 86.20 |
|  | 288,000 | 87.06 | 88.32 | 86.01 | 58.94 | 66.46 | 86.20 |
|  | 300,000 | 86.93 | 88.32 | 86.16 | 58.84 | 66.94 | 86.20 |
|  | 300,500 | 86.93 | 88.23 | 86.14 | 58.84 | 66.94 | 86.12 |
|  | 312,000 | 86.93 | 88.02 | 86.07 | 58.84 | 66.94 | 86.05 |

The minima cover all readings for A, food and poison. D and joint start at 48k.

| Policy | A | D | Joint | Food | Poison |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fresh | 86.93 | 88.02 | 86.01 | 54.15 | 61.18 |
| Half | 86.93 | 88.02 | 86.01 | 54.15 | 61.18 |

## Immediately before A came back at 288k

The first three scores give each model's performance alone. The last three columns count which model the reader selected for each history.

| Policy | Model | Episodes | A | D | Food | A reads | D reads | Discs reads |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fresh | 1 | 48 | 87.06 | 6.69 | 55.13 | 768 | 0 | 69 |
|  | 2 | 48 | 6.42 | 88.32 | 52.00 | 0 | 896 | 0 |
|  | 3 | 31 | 88.40 | 6.84 | 54.30 | 0 | 0 | 283 |
|  | 4 | 406 | 3.12 | 1.13 | 58.35 | 0 | 0 | 570 |
|  | 5 | 43 | 87.77 | 6.84 | 52.39 | 128 | 0 | 102 |
| Half | 1 | 48 | 87.06 | 6.69 | 55.13 | 768 | 0 | 52 |
|  | 2 | 48 | 6.42 | 88.32 | 52.00 | 0 | 896 | 0 |
|  | 3 | 28 | 88.65 | 6.83 | 56.98 | 128 | 0 | 222 |
|  | 4 | 62 | 85.52 | 6.70 | 56.93 | 0 | 0 | 214 |
|  | 5 | 390 | 3.75 | 1.19 | 59.91 | 0 | 0 | 536 |

The reader took all 896 D histories from T2 and 768 of 896 A histories from T1. In each policy nine fixed trios, including T1 for A, T2 for D and T3 for food, met all four score thresholds at every check from 48k. These trios are diagnostics identified after scoring.

Forgetting still happened inside the bank. The busiest motion model dropped to 3.12% A in Fresh and 3.75% in Half. Both were pretrained on A. All five had assignments by the end, so the special margin for unused challengers can no longer help. These are two settings on one familiar schedule with known episode starts. We selected the thresholds after studying a failure on this recording.

## Verification

All 174 tests passed. The audit reconstructed the training observations and every choice from the logged errors. It recomputed the errors directly from pixels at 58 episode openings, independently replayed 4,690 gradient updates across visit openings, verified the checkpoint clocks and regenerated all 67 sets of model forecasts across both policies. Independent scoring checked the deployed and forced predictions. The audit used the saved states between sampled episodes. The closed exam stayed sealed.

From this directory with the project environments and archives vm-00222, vm-00241, vm-00243 and vm-00374, run

```sh
export OUT="$(mktemp -d)"
make test run CARD=0
```

Use an empty output directory. Training, open scoring, an independent audit and the video run in order. The audit's --replay checks saved updates without training the evaluated predictors. The comparison step needs the earlier Ten training log. The alarm log counts models from zero and episodes from one. Tables start at T1.

A clean export of `exp/vm-00386` matched the source manifest and passed 174 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Test the same idea without episode markers. Compare against updating the winner once every 16 ticks on an unseen ordering, with model scores recorded before any old world returns.
