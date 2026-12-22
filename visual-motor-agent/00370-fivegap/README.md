# vm-00370 · D survives 252,000 ticks away while motion erodes the A backups

**Complete · 2026-12-22.** Source `exp/vm-00370` · [Plan](../tasks/00385-fivegap.md) · [Schedule](../dev/fivegap.py) · [Training](../dev/five_train.py) · [Scoring](../dev/five_eval.py) · [Audit](../dev/five_check.py) · [Movie](../dev/five_media.py) · [Makefile](Makefile)

Both policies kept A, D and moving Discs accessible. D was still above 88% before returning after 252,000 ticks. Under Greedy, four models could handle A after the first 24,000 Discs ticks. Only one still cleared 80% after 240,000. With a 25% margin, the two busiest motion models both fell below 80% A. The two least-used copies answered every A question before A returned.

[Watch all training assignments and example readouts](/home/user/data/research/visual-motor-agent/exp_00370/videos/forecast.mp4) · [Detailed results](/home/user/data/research/visual-motor-agent/exp_00370/summary.json)

![Open retention and training assignments across 480 consecutive Discs episodes](images/accuracy.png)

## How much protection survives a long absence?

We lengthened the Discs visit in [vm-00367](../00367-five/README.md) from 24,000 to 240,000 ticks. There were 624 episodes and 292,656 updates per policy. The order was A, novel D, Discs, A, D. The short and long experiments ran on different GPUs. The first 144 assignments of each policy matched, but training losses differed even in the first episode. We measure the change during Discs within the long experiment.

Each policy started with five independent 2,699,200-parameter Transformers, all copied from the same vm-00241 checkpoint at 960,000 ticks. Each inherited 900,480 AdamW updates, including moments. The predictors knew A and moving Discs. They had never trained on D. Vision from vm-00222 stayed frozen. Together the five sets of weights and moments take about 162 MB in float32 before vision and working memory.

Each 500-tick episode has a known start. The router receives neither the world ID nor the visit boundaries. Each predictor uses the first 16 frames to forecast the next eight. At frame 24 we can measure the sum of latent and pixel mean squared errors. Greedy selects the smallest total every time. Quarter keeps the previous writer unless another reduces its error by more than 25%. When seeking the best candidate, ties go to the lowest index. The margin rule still favors the incumbent. Only the selected Transformer learns, once per completed 24-to-8 window, 469 updates per episode at learning rate 0.00003. There is no training replay. Both policies see the same seed-1 episodes on an RTX 3090.

For each separate open test history, both policies select the minimum-error predictor afresh using the observed suffix. This evaluates access with 24 frames of context. The training writer can differ. No future target enters that choice. The test then asks for eight new frames. A shifts letters and D substitutes letters on boards with the same final view. Each letter score counts 14,336 cells at +7. Joint requires both forecasts correct on the 13,349 cells where the answers differ. Food and poison count 2,048 objects each within two pixels at +8. All scores below are percentages. Informed joint uses the best individual model for each letter rule selected with the test answers, for diagnosis only.

## Where the updates went

| Policy | Visit | T1 | T2 | T3 | T4 | T5 | Within-visit switches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | A to 24,000 | 16 | 15 | 17 | 0 | 0 | 23 |
|  | D to 48,000 | 0 | 48 | 0 | 0 | 0 | 0 |
|  | Discs to 288,000 | 74 | 0 | 116 | 164 | 126 | 319 |
|  | A to 300,000 | 24 | 0 | 0 | 0 | 0 | 0 |
|  | D to 312,000 | 0 | 24 | 0 | 0 | 0 | 0 |
| Quarter | A to 24,000 | 48 | 0 | 0 | 0 | 0 | 0 |
|  | D to 48,000 | 48 | 0 | 0 | 0 | 0 | 0 |
|  | Discs to 288,000 | 0 | 314 | 165 | 1 | 0 | 8 |
|  | A to 300,000 | 0 | 0 | 0 | 0 | 24 | 0 |
|  | D to 312,000 | 24 | 0 | 0 | 0 | 0 | 0 |

Greedy changed writer 346 times. It switched 23 times within the first A visit and 319 times within Discs, starting on the third motion episode. Quarter switched 11 times. Three changes were between visits. The other eight occurred during Discs. The first 177 Discs episodes went to T2. The switches took effect at ticks 136,524 to T3, 146,524 to T2, 158,524 to T3, 171,024 to T2, 189,024 to T4, 189,524 to T2, 198,024 to T3 and 258,024 to T2. The movie shows every assignment.

Both learned D by the first 500-tick check on that rule. Greedy T2 fell from 87.37% A to 6.34%. Quarter T1 fell from 87.06% to 6.29%. After that, each served all 896 D histories at every reading. Neither trained on motion or the second visit to A. Their own weights and moments stayed unchanged from 48,000 through 300,000.

## Test before returning

| Policy | Tick | A | D | Joint | Food | Poison | Informed joint |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | 0 | 88.09 | 6.80 | 0.20 | 55.91 | 61.62 | 0.20 |
|  | 24,000 | 87.65 | 6.68 | 0.14 | 56.49 | 63.43 | 0.20 |
|  | 24,500 | 87.78 | 88.24 | 86.14 | 56.69 | 63.43 | 86.24 |
|  | 48,000 | 87.78 | 88.39 | 86.28 | 56.69 | 63.43 | 86.43 |
|  | 72,000 | 87.27 | 88.39 | 86.13 | 56.15 | 64.55 | 86.40 |
|  | 144,000 | 87.13 | 88.39 | 85.93 | 57.42 | 64.50 | 85.65 |
|  | 168,000 | 87.26 | 88.39 | 85.74 | 56.45 | 64.21 | 85.78 |
|  | 240,000 | 84.83 | 88.39 | 83.08 | 57.86 | 64.40 | 83.08 |
|  | 264,000 | 84.86 | 88.39 | 83.29 | 58.59 | 64.06 | 83.29 |
|  | 288,000 | 84.26 | 88.39 | 82.54 | 56.74 | 66.70 | 82.54 |
|  | 300,000 | 86.89 | 88.39 | 86.12 | 56.45 | 66.70 | 86.12 |
|  | 312,000 | 86.89 | 88.20 | 86.02 | 56.45 | 66.70 | 86.02 |
| Quarter | 0 | 88.09 | 6.80 | 0.20 | 55.91 | 61.62 | 0.20 |
|  | 24,000 | 87.67 | 6.79 | 0.14 | 55.66 | 61.28 | 0.20 |
|  | 24,500 | 88.09 | 88.05 | 86.16 | 55.86 | 61.57 | 86.16 |
|  | 48,000 | 88.09 | 88.29 | 86.40 | 55.81 | 61.67 | 86.40 |
|  | 72,000 | 88.06 | 88.29 | 86.37 | 57.13 | 63.96 | 86.40 |
|  | 144,000 | 88.09 | 88.29 | 86.40 | 56.84 | 65.09 | 86.37 |
|  | 168,000 | 88.09 | 88.29 | 86.40 | 58.06 | 64.70 | 86.28 |
|  | 240,000 | 88.10 | 88.29 | 86.42 | 57.91 | 64.65 | 86.41 |
|  | 264,000 | 88.10 | 88.29 | 86.42 | 58.64 | 66.31 | 86.41 |
|  | 288,000 | 88.10 | 88.29 | 86.42 | 59.08 | 66.80 | 86.41 |
|  | 300,000 | 87.44 | 88.29 | 86.26 | 58.54 | 67.04 | 86.41 |
|  | 312,000 | 87.44 | 88.18 | 86.16 | 58.54 | 67.04 | 86.28 |

Minimum deployed A, food and poison across 30 readings, with D and joint from 48,000 onward. Both policies met 80% A and 45% food throughout and met 80% D and 60% joint throughout the required interval. The scheduled checks cannot exclude shorter losses.

| Policy | A | D | Joint | Food | Poison |
| --- | ---: | ---: | ---: | ---: | ---: |
| Greedy | 84.26 | 88.06 | 82.54 | 51.81 | 59.86 |
| Quarter | 87.44 | 88.04 | 86.16 | 54.30 | 61.28 |

## Who still knew A after 240,000 motion ticks?

At 288,000, before A returned, we forced each model to answer alone and counted actual selections over 896 A, 896 D and 1,024 Discs histories.

| Policy | Model | Episodes | A | D | Food | A reads | D reads | Discs reads |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | 1 | 90 | 84.26 | 6.47 | 55.47 | 896 | 0 | 182 |
|  | 2 | 63 | 6.47 | 88.39 | 49.76 | 0 | 896 | 0 |
|  | 3 | 133 | 70.78 | 6.02 | 57.67 | 0 | 0 | 305 |
|  | 4 | 164 | 58.52 | 5.51 | 57.23 | 0 | 0 | 325 |
|  | 5 | 126 | 70.78 | 5.98 | 56.01 | 0 | 0 | 212 |
| Quarter | 1 | 96 | 6.49 | 88.29 | 46.53 | 0 | 896 | 0 |
|  | 2 | 314 | 6.89 | 2.13 | 58.98 | 0 | 0 | 473 |
|  | 3 | 165 | 53.46 | 5.26 | 59.42 | 0 | 0 | 411 |
|  | 4 | 1 | 88.26 | 6.84 | 51.76 | 287 | 0 | 35 |
|  | 5 | 0 | 88.09 | 6.80 | 55.91 | 609 | 0 | 105 |

* **Greedy.** From 72,000 to 288,000 joint fell from 86.13% to 82.54%. T1 answered all A questions at the end of the gap. It had received 74 Discs episodes. T3, T4 and T5 had received 116, 164 and 126, and their A scores had all fallen below 71%. These counts describe different trajectories. They cannot identify a causal number of updates.
* **Quarter.** Joint moved from 86.37% to 86.42%. The 314-episode motion writer T2 had fallen to 6.89% A and T3 to 53.46%. T4 had received one Discs episode and T5 was still untouched. Together they supplied all A forecasts. T5 then took all 24 episodes of the A return. The D specialist T1 finished at 43.26% food, below the threshold when tested alone.

At every late check, Greedy T1/T2/T4 and Quarter T5/T1/T2 could separately cover A, D and food, including joint for each A/D pair. These fixed groups were identified after scoring. No single Transformer exceeded 0.51% joint after acquiring D.

## Limits and reproduction

We used one seed and known episode starts. A slowly shrinking reserve of A-capable models limits what the current scores establish about longer exposure. The D result demonstrates isolation of its writer. It does not show that D would survive if the same model kept training on motion.

All 157 tests passed. The audit reconstructed the training observations and every choice from the logged errors. It recomputed the errors directly from pixels at 58 episode openings, independently replayed 4,690 gradient updates across visit openings, verified the checkpoint clocks and regenerated all 97 sets of model forecasts across both policies. Independent scoring checked the deployed and forced predictions. The audit used the saved states between sampled episodes. The closed exam stayed sealed.

From this directory with the project environments and archives vm-00222, vm-00241 and vm-00243, run

```sh
export OUT="$(mktemp -d)"
make test run CARD=0
```

Use an empty output directory. Training, open scoring, an independent audit and the video run in order. The audit's --replay checks saved updates without training the evaluated predictors. Use the same device for each arm of the comparison.

A clean export of `exp/vm-00370` matched the source manifest and passed 157 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Give D and motion a chance to compete for the same writer after the original A writer has been protected by an alarm. Check sensitivity to the switching margin.
