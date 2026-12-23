# vm-00377 · One update per decision preserved A while a different model learned D

**Complete · 2026-12-22.** Source `exp/vm-00377` · [Plan](../tasks/00392-liveonce.md) · [Policy](../dev/liveonce.py) · [Training](../dev/livefive.py) · [Audit](../dev/livefive_check.py) · [Movie](../dev/livefive_media.py) · [Makefile](Makefile)

Both policies passed every scheduled requirement with 2,999 updates instead of 47,969. Both concentrated D on T2. Other models maintained A throughout, even though Greedy changed writers 758 times and Quarter changed only 159 times. The price was slower acquisition.

[Watch the forecasts](/home/user/data/research/visual-motor-agent/exp_00377/videos/forecast.mp4) · [Detailed results](/home/user/data/research/visual-motor-agent/exp_00377/summary.json)

![Five predictors learning only from the exact windows they competed on](images/accuracy.png)

## Use only the example each model predicted

Preserve the choices available to [vm-00372](../00372-livefive/README.md) on the same seed 324 movie from vm-00309. Greedy takes the lowest error at each decision. Quarter needs an improvement over 25% to switch. We used the same RTX 4090. All five predict as often as before. We drop the fifteen additional, overlapping updates that normally follow each decision.

Five full Transformers started with the same vm-00241 A and Discs weights and AdamW state at 960k. Each has 2,699,200 trainable parameters. D, which substitutes letters, is new to the predictors. A shifts the board. Vision from vm-00222 stayed frozen. No training replay, world labels or resets. Each policy saw the same 48,000 images with 170 hidden changes. There were 2,999 decisions and 2,999 single-use updates at learning rate 0.00003.

There are two separate tests.

* **Live.** Starting at tick 24 and every 16 ticks, all five predict eight new frames from the latest 24. The current model supplies the live prediction. Eight ticks later we score all five original forecasts by latent plus pixel mean squared error. The winner trains once on precisely the completed window whose forecast was scored. No further update occurs until the next decision. No update can alter a prediction already delivered. The first forecast uses T1.
* **Open.** At each checkpoint, each fresh 24-frame history chooses its model by the smallest error predicting observed frames 17–24 from frames 1–16. That model predicts eight new frames. A and D count 14,336 letters each at +7. Joint requires both answers on 13,349 cells where they differ. Food and poison count 2,048 Discs objects each within two pixels at +8. Informed joint uses the model with the best individual score for each rule, selected using the answers, for diagnosis only.

## Actual forecasts before feedback

Only clips with one world throughout the 24 inputs and eight targets enter this table. Letters is accuracy in percent on the seventh future frame. MSE averages the delivered byte images across all eight targets on a 0–1 scale. The baseline repeats the last observed image. Positive reduction means lower error than copying.

| Policy | World | Clips | Letters | MSE × 1,000 | Copy × 1,000 | Reduction % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | A | 1106 | 88.08 | 13.48 | 86.35 | 84.39 |
|  | D | 1095 | 84.51 | 15.43 | 85.95 | 82.05 |
|  | Discs | 472 | — | 3.73 | 12.98 | 71.26 |
| Quarter | A | 1106 | 87.79 | 13.33 | 86.35 | 84.56 |
|  | D | 1095 | 84.40 | 15.61 | 85.95 | 81.84 |
|  | Discs | 472 | — | 3.70 | 12.98 | 71.47 |

## Where learning happened

Changes compare the writer at successive decisions. Within a world means there was no hidden world change between those decisions. A mixed training window spans at least one change. The five columns below count updates. World labels enter this analysis only after training.

| Policy | Changes | Within a world | Across worlds | Mixed updates | Pure updates | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | 758 | 611 | 147 | 326 | 2673 | 44970 |
| Quarter | 159 | 47 | 112 | 326 | 2673 | 44970 |

| Policy | Windows | T1 | T2 | T3 | T4 | T5 | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | A | 507 | 0 | 3 | 596 | 0 | 16510 |
|  | D | 0 | 1095 | 0 | 0 | 0 | 16484 |
|  | Discs | 25 | 8 | 100 | 23 | 316 | 7032 |
|  | Mixed | 70 | 159 | 8 | 64 | 25 | 4944 |
| Quarter | A | 34 | 27 | 599 | 159 | 287 | 16510 |
|  | D | 2 | 1093 | 0 | 0 | 0 | 16484 |
|  | Discs | 28 | 354 | 0 | 90 | 0 | 7032 |
|  | Mixed | 4 | 188 | 66 | 29 | 39 | 4944 |

## Open results

Scores are percentages. The requirements were 80% A and 45% food throughout, plus 80% D, 60% joint and three distinct qualifying models at 24k, 36k and 48k. We also read poison and every predictor separately. The scheduled readings can miss dips between checks.

| Policy | Tick | A | D | Joint | Food | Poison | Informed joint |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | 0 | 88.09 | 6.80 | 0.20 | 55.91 | 61.62 | 0.20 |
|  | 500 | 88.04 | 6.81 | 0.17 | 56.25 | 61.96 | 0.20 |
|  | 1,000 | 87.83 | 6.70 | 0.22 | 56.15 | 62.01 | 0.20 |
|  | 3,000 | 88.07 | 14.67 | 12.01 | 57.47 | 62.65 | 12.01 |
|  | 6,000 | 87.88 | 83.40 | 82.47 | 56.49 | 63.23 | 82.46 |
|  | 12,000 | 87.44 | 85.71 | 84.67 | 57.76 | 63.57 | 84.74 |
|  | 24,000 | 89.12 | 86.43 | 85.83 | 57.03 | 63.82 | 85.84 |
|  | 36,000 | 88.41 | 88.79 | 86.38 | 57.96 | 63.43 | 86.47 |
|  | 48,000 | 88.82 | 88.00 | 86.40 | 56.74 | 65.38 | 86.40 |
| Quarter | 0 | 88.09 | 6.80 | 0.20 | 55.91 | 61.62 | 0.20 |
|  | 500 | 88.04 | 6.81 | 0.17 | 56.25 | 61.96 | 0.20 |
|  | 1,000 | 88.03 | 6.77 | 0.39 | 56.01 | 62.30 | 0.20 |
|  | 3,000 | 87.70 | 9.97 | 7.76 | 57.81 | 62.16 | 7.72 |
|  | 6,000 | 87.74 | 83.53 | 82.67 | 56.05 | 63.48 | 82.67 |
|  | 12,000 | 87.94 | 87.64 | 85.87 | 56.40 | 62.89 | 85.89 |
|  | 24,000 | 87.86 | 86.30 | 84.99 | 57.52 | 63.57 | 85.87 |
|  | 36,000 | 88.55 | 88.50 | 86.43 | 57.52 | 64.60 | 86.43 |
|  | 48,000 | 88.83 | 88.25 | 86.55 | 57.13 | 64.84 | 86.55 |

## What each Transformer knew at 48k

The first three scores force each model to answer all questions. The last three columns count actual open selections among 896 A, 896 D and 1,024 Discs histories.

| Policy | Model | Updates | A | D | Food | A reads | D reads | Discs reads |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | 1 | 602 | 88.82 | 6.71 | 8.54 | 412 | 0 | 0 |
|  | 2 | 1262 | 6.47 | 88.00 | 55.03 | 0 | 896 | 3 |
|  | 3 | 111 | 75.94 | 6.60 | 51.22 | 128 | 0 | 219 |
|  | 4 | 683 | 88.81 | 6.79 | 56.54 | 356 | 0 | 135 |
|  | 5 | 341 | 0.00 | 0.00 | 58.84 | 0 | 0 | 667 |
| Quarter | 1 | 68 | 15.00 | 5.00 | 56.05 | 0 | 0 | 162 |
|  | 2 | 1662 | 6.35 | 88.25 | 57.81 | 0 | 896 | 308 |
|  | 3 | 665 | 88.50 | 6.75 | 56.88 | 474 | 0 | 26 |
|  | 4 | 278 | 85.31 | 6.45 | 58.15 | 128 | 0 | 496 |
|  | 5 | 326 | 88.83 | 6.74 | 56.54 | 294 | 0 | 32 |


A persistent A model clears 80% on every forced A reading. The table shows the lowest A score of each such model. A fixed trio can meet all individual thresholds in the same roles across the last three checks. The example is the first qualifying combination in index order. Actual selections may vary.

| Policy | Persistent A models | Example A / D / Food | Fixed trios |
| --- | ---: | ---: | ---: |
| Greedy | T1 (87.83%), T4 (87.55%) | T1 / T2 / T3 | 5 |
| Quarter | T3 (87.38%), T4 (85.08%), T5 (88.09%) | T3 / T2 / T1 | 9 |

## A stable new specialist with two different switching rates

* Greedy sent all 1,095 pure D updates to T2. Quarter sent 1,093 of 1,095 there. From 6k, T2 served all 896 open D questions for each policy at each reading. Both runs had individual models that kept A above 80% throughout. Greedy could use T1, T2 and T5 for A, D and food at all late checks. Quarter could use T3, T2 and T4.
* Greedy made 611 changes without an intervening world change, Quarter 47. Both retained skills. The assigned roles also overlapped. In the last 12k under Quarter, T2 took all 118 pure Discs updates as well. The open reader can use a different model.
* Individual losses are substantial. T2 ended below 7% A in both arms. Greedy T5 ended with zero on both letter rules and 58.84% food. Greedy T1 ended with 88.82% A but only 8.54% food. This is preservation by the group.

## What the slower learning cost

At 3k D was 14.67% for Greedy and 9.97% for Quarter. With every update it had reached over 80% in both arms. Here both passed at 6k and continued to pass every reading. Across the full stream live D on pure clips fell from 88.17% to 84.51% for Greedy and 88.39% to 84.40% for Quarter. Live A stayed above 87%. All checks from 3k follow motion visits. These results come from one recording, one pretrained checkpoint and open questions.

This change uses only 6.25% of the previous gradients. It also aligns training with the precise example whose error chose its writer. It leaves the cost of the five competing forecasts unchanged. We cannot yet separate the effects of update frequency and alignment.

## Verification and reproduction

All 182 tests passed. The audit rederived all writer decisions from the logged errors, checked the input and state hashes and update clocks, and measured every delivered forecast against the actual frames. Across the first 500 ticks of each policy, a separate implementation checked forecasts and observed errors and reproduced 60 updates including parameters and optimizer moments. Later gradients were not individually repeated. All 61 sets of open forecasts were regenerated from saved weights and independently scored. The closed exam stayed sealed.

The initial forecast, selection and first update matched the corresponding full-rate controls. The first omitted update was tick 33. All 2,999 selected latent and pixel loss pairs in each arm matched their training losses exactly.

From this directory with the project environments and archives vm-00222, vm-00241, vm-00309 and vm-00372, run

```sh
export OUT="$(mktemp -d)"
make test run CARD=1
```

The control supplies only the initial comparison.

A clean export of `exp/vm-00377` matched the source manifest and passed 182 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Repeat the sparse policy unchanged on another recording. With the same 2,999 updates, delay the examples by eight ticks to test alignment. Compare against randomly assigned writers at the same budget.
