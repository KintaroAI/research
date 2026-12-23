# vm-00384 · The same sparse examples failed with random assignment

**Complete · 2026-12-22.** Source `exp/vm-00384` · [Plan](../tasks/00399-blindonce.md) · [Policy](../dev/blindonce.py) · [Random sequence](../dev/blindfive.py) · [Training](../dev/livefive.py) · [Audit](../dev/livefive_check.py) · [Movie](../dev/livefive_media.py) · [Makefile](Makefile)

Who receives the updates mattered. With 2,999 gradients and the same examples, both competing groups in vm-00377 reached over 86% joint accuracy at 48k. Random assignment reached 10.30% or 37.85%. Even the best individual model on D under either random policy never reached 73% at a scheduled check.

[Watch the forecasts](/home/user/data/research/visual-motor-agent/exp_00384/videos/forecast.mp4) · [Detailed results](/home/user/data/research/visual-motor-agent/exp_00384/summary.json)

![Random routing on the same sparse training windows as the successful error-based run](images/accuracy.png)

## Change only who learns

Use the seed 324 movie of vm-00309, the same RTX 4090 and all 2,999 training opportunities from [vm-00377](../00377-liveonce/README.md). Replace the decision based on prediction error with the assignments from [vm-00378](../00378-blindfive/README.md). This also changes who supplies the next live forecast. The open reader still uses errors.

Shuffle draws a uniform model index at each decision. Hold takes the first of every group of 16 draws and uses it throughout that group, usually for 256 ticks. Both use NumPy PCG64 seed 393. Draws can repeat. All five models still generate and score forecasts. Neither random schedule consults the scores.

Five full Transformers started with the same vm-00241 A and Discs weights and AdamW state at 960k. Each has 2,699,200 trainable parameters. D, which substitutes letters, is new to the predictors. A shifts the board. Vision from vm-00222 stayed frozen. No training replay, world labels or resets. Each policy saw the same 48,000 images with 170 hidden changes. There were 2,999 decisions and 2,999 single-use updates at learning rate 0.00003.

There are two separate tests.

* **Live.** Starting at tick 24 and every 16 ticks, all five predict eight new frames from the latest 24. The current model supplies the live prediction. Eight ticks later we score all five original forecasts by latent plus pixel mean squared error. The selected writer trains once on the completed window that all five predicted. No further update occurs until the next decision. No update can alter a prediction already delivered. The first forecast uses T1.
* **Open.** At each checkpoint, each fresh 24-frame history chooses its model by the smallest error predicting observed frames 17–24 from frames 1–16. That model predicts eight new frames. A and D count 14,336 letters each at +7. Joint requires both answers on 13,349 cells where they differ. Food and poison count 2,048 Discs objects each within two pixels at +8. Informed joint uses the model with the best individual score for each rule, selected using the answers, for diagnosis only.

## Actual forecasts before feedback

Only clips with one world throughout the 24 inputs and eight targets enter this table. Letters is accuracy in percent on the seventh future frame. MSE averages the delivered byte images across all eight targets on a 0–1 scale. The baseline repeats the last observed image. Positive reduction means lower error than copying.

| Policy | World | Clips | Letters | MSE × 1,000 | Copy × 1,000 | Reduction % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Shuffle | A | 1106 | 53.07 | 33.28 | 86.35 | 61.46 |
|  | D | 1095 | 31.22 | 47.23 | 85.95 | 45.05 |
|  | Discs | 472 | — | 3.78 | 12.98 | 70.90 |
| Hold | A | 1106 | 56.64 | 31.67 | 86.35 | 63.32 |
|  | D | 1095 | 37.31 | 44.22 | 85.95 | 48.55 |
|  | Discs | 472 | — | 3.77 | 12.98 | 70.93 |

## Where learning happened

Changes compare the writer at successive decisions. Within a world means there was no hidden world change between those decisions. A mixed training window spans at least one change. The five columns below count updates. World labels enter this analysis only after training.

| Policy | Changes | Within a world | Across worlds | Mixed updates | Pure updates | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Shuffle | 2376 | 2241 | 135 | 326 | 2673 | 44970 |
| Hold | 155 | 146 | 9 | 326 | 2673 | 44970 |

| Policy | Windows | T1 | T2 | T3 | T4 | T5 | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Shuffle | A | 211 | 240 | 218 | 203 | 234 | 16510 |
|  | D | 214 | 226 | 220 | 220 | 215 | 16484 |
|  | Discs | 90 | 97 | 98 | 105 | 82 | 7032 |
|  | Mixed | 64 | 71 | 74 | 59 | 58 | 4944 |
| Hold | A | 141 | 283 | 224 | 180 | 278 | 16510 |
|  | D | 167 | 225 | 109 | 243 | 351 | 16484 |
|  | Discs | 88 | 99 | 121 | 61 | 103 | 7032 |
|  | Mixed | 36 | 72 | 58 | 76 | 84 | 4944 |

## Open results

Scores are percentages. The requirements were 80% A and 45% food throughout, plus 80% D, 60% joint and three distinct qualifying models at 24k, 36k and 48k. We also read poison and every predictor separately. The scheduled readings can miss dips between checks.

| Policy | Tick | A | D | Joint | Food | Poison | Informed joint |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Shuffle | 0 | 88.09 | 6.80 | 0.20 | 55.91 | 61.62 | 0.20 |
|  | 500 | 87.77 | 6.80 | 0.16 | 56.10 | 61.62 | 0.18 |
|  | 1,000 | 87.74 | 6.77 | 0.14 | 55.96 | 61.96 | 0.19 |
|  | 3,000 | 86.24 | 6.93 | 0.40 | 56.10 | 62.21 | 0.44 |
|  | 6,000 | 26.16 | 33.06 | 7.29 | 56.74 | 62.79 | 7.65 |
|  | 12,000 | 78.74 | 10.29 | 2.85 | 57.13 | 63.04 | 2.99 |
|  | 24,000 | 70.15 | 16.15 | 6.15 | 57.71 | 63.87 | 7.74 |
|  | 36,000 | 75.23 | 21.85 | 11.53 | 58.20 | 64.55 | 12.44 |
|  | 48,000 | 62.07 | 26.21 | 10.30 | 57.32 | 64.26 | 12.47 |
| Hold | 0 | 88.09 | 6.80 | 0.20 | 55.91 | 61.62 | 0.20 |
|  | 500 | 88.11 | 6.80 | 0.18 | 56.10 | 61.91 | 0.18 |
|  | 1,000 | 88.22 | 6.72 | 0.19 | 56.35 | 62.01 | 0.16 |
|  | 3,000 | 82.96 | 3.68 | 2.19 | 55.91 | 62.26 | 1.13 |
|  | 6,000 | 87.58 | 58.78 | 57.26 | 56.59 | 63.23 | 57.54 |
|  | 12,000 | 83.62 | 22.14 | 17.12 | 57.42 | 62.89 | 17.26 |
|  | 24,000 | 83.24 | 72.52 | 66.94 | 58.25 | 63.82 | 67.59 |
|  | 36,000 | 74.37 | 62.92 | 51.96 | 57.42 | 64.11 | 51.95 |
|  | 48,000 | 84.38 | 43.84 | 37.85 | 57.62 | 62.94 | 37.99 |

## What each Transformer knew at 48k

The first three scores force each model to answer all questions. The last three columns count actual open selections among 896 A, 896 D and 1,024 Discs histories.

| Policy | Model | Updates | A | D | Food | A reads | D reads | Discs reads |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Shuffle | 1 | 579 | 37.83 | 28.59 | 57.13 | 0 | 512 | 496 |
|  | 2 | 634 | 58.27 | 17.01 | 55.66 | 32 | 0 | 82 |
|  | 3 | 610 | 62.12 | 17.21 | 58.06 | 766 | 0 | 110 |
|  | 4 | 587 | 36.27 | 27.10 | 56.98 | 0 | 125 | 89 |
|  | 5 | 589 | 55.39 | 20.90 | 57.81 | 98 | 259 | 247 |
| Hold | 1 | 432 | 41.61 | 26.53 | 57.08 | 0 | 0 | 72 |
|  | 2 | 679 | 81.35 | 10.75 | 57.76 | 0 | 0 | 221 |
|  | 3 | 512 | 84.38 | 7.66 | 58.11 | 896 | 0 | 540 |
|  | 4 | 560 | 22.64 | 43.91 | 56.30 | 0 | 886 | 17 |
|  | 5 | 816 | 33.37 | 35.81 | 56.88 | 0 | 10 | 174 |


A persistent A model clears 80% on every forced A reading. The table shows the lowest A score of each such model. A fixed trio can meet all individual thresholds in the same roles across the last three checks. The example is the first qualifying combination in index order. Actual selections may vary.

| Policy | Persistent A models | Example A / D / Food | Fixed trios |
| --- | ---: | ---: | ---: |
| Shuffle | none | none | 0 |
| Hold | none | none | 0 |

## What the matched comparisons show

| Policy | Updates | Switches | Pure live A | Pure live D | Joint at 48k | All requirements |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Greedy | 2,999 | 758 | 88.08 | 84.51 | 86.40 | Yes |
| Quarter | 2,999 | 159 | 87.79 | 84.40 | 86.55 | Yes |
| Shuffle | 2,999 | 2,376 | 53.07 | 31.22 | 10.30 | No |
| Hold | 2,999 | 155 | 56.64 | 37.31 | 37.85 | No |
| Shuffle | 47,969 | 2,376 | 72.81 | 76.63 | 20.89 | No |
| Hold | 47,969 | 155 | 78.68 | 83.91 | 73.15 | No |

* Sparse Hold and sparse Quarter had almost the same number of switches. Only nine Hold changes occurred across a world change between decision ticks. For Quarter the count was 112. Hold distributed its 1,095 pure D updates among all five models, with at most 351 for one model. Quarter gave 1,093 to T2.
* Sparse Shuffle had a maximum forced D score of 34.18% on T2 at 6k. Sparse Hold reached 72.81% on T5 at 24k. Neither learned the rule to criterion, even with the best individual model selected after scoring. Food stayed above the floor for both readers throughout.
* Both random schedules scored worse on live letters and final joint accuracy after reducing their updates. Their full-rate versions had each reached over 87% D by 6k but lost A in the process. Here both random schedules had much poorer acquisition. Reducing the number of gradients alone did not protect the group.

One fixed sequence per schedule and one stream cannot characterize all random assignments. The live supplier changes with the writer, so the matched open reader gives a cleaner comparison of what the groups learned. Checkpoints from 3k all come just after Discs.

## Verification and reproduction

All 187 tests passed. The audit regenerated both seeded assignment schedules, checked the input and state hashes and update clocks, and measured every delivered forecast against the actual frames. Across the first 500 ticks of each policy, a separate implementation checked forecasts and observed errors and reproduced 60 updates including parameters and optimizer moments. Later gradients were not individually repeated. All 75 sets of open forecasts were regenerated from saved weights and independently scored. The closed exam stayed sealed.

Every choice and live supplier matched the full-rate random schedules. The first writer and update losses matched in each arm. Every update time matched sparse Greedy. For all 5,998 applied updates the two observed forecast losses of the selected predictor matched its training losses exactly.

From this directory with the project environments and archives vm-00222, vm-00241, vm-00377, vm-00378 and vm-00309, run

```sh
export OUT="$(mktemp -d)"
make test run CARD=1
```

Only the independent comparison reads the earlier training traces. Both assignment generators ignore the errors.

A clean export of `exp/vm-00384` matched the source manifest and passed 187 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Test whether a shorter gap between error-based decisions gets back some of the early acquisition speed without returning to overlapping updates.
