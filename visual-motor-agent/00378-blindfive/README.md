# vm-00378 · Random writers lost A even with an error-based reader

**Complete · 2026-12-22.** Source `exp/vm-00378` · [Plan](../tasks/00393-blindfive.md) · [Schedules](../dev/blindfive.py) · [Learning](../dev/livefive.py) · [Audit](../dev/livefive_check.py) · [Movie](../dev/livefive_media.py) · [Makefile](Makefile)

Neither random schedule met all four accuracy targets at any of the nine readings. At 6k both banks scored above 87% D but no individual Transformer reached 7% on A. Drawing a new model less frequently helped live letter forecasts on this movie, without solving forgetting.

[Watch the forecasts](/home/user/data/research/visual-motor-agent/exp_00378/videos/forecast.mp4) · [Detailed results](/home/user/data/research/visual-motor-agent/exp_00378/summary.json)

![Random writer selection and independent error-based retrieval](images/accuracy.png)

## Keep prediction-error retrieval and randomize learning

Use the same seed 324 movie from vm-00309 and RTX 4090 as [vm-00372](../00372-livefive/README.md). This changes how we select the training model and, in turn, who supplies the next live prediction. A separate error-based reader still chooses a model for each open question.

**Shuffle** draws uniformly among the five models at each decision. **Hold** takes the first draw in each group of 16 decisions and keeps it for that group, normally 256 ticks. The two arms use the same NumPy PCG64 sequence seeded with 393. A fresh draw can repeat the incumbent. Errors are recorded but do not enter either training schedule.

Five full Transformers started with the same vm-00241 A and Discs weights and AdamW state at 960k. Each has 2,699,200 trainable parameters. D, which substitutes letters, is new to the predictors. A shifts the board. Vision from vm-00222 stayed frozen. No training replay, world labels or resets. Each policy saw the same 48,000 images with 170 hidden changes. Every completed 32-frame window was eligible once at learning rate 0.00003.

There are two separate tests.

* **Live.** Starting at tick 24 and every 16 ticks, all five predict eight new frames from the latest 24. The current model supplies the live prediction. Eight ticks later we score all five original forecasts by latent plus pixel mean squared error. The random schedule selects a model to train on the just-finished window and the following 15. No update can alter a prediction already delivered. The first forecast uses T1.
* **Open.** At each checkpoint, each fresh 24-frame history chooses its model by the smallest error predicting observed frames 17–24 from frames 1–16. That model predicts eight new frames. A and D count 14,336 letters each at +7. Joint requires both answers on 13,349 cells where they differ. Food and poison count 2,048 Discs objects each within two pixels at +8. Informed joint uses the model with the best individual score for each rule, selected using the answers, for diagnosis only.

## Actual forecasts before feedback

Only clips with one world throughout the 24 inputs and eight targets enter this table. Letters is accuracy in percent on the seventh future frame. MSE averages the delivered byte images across all eight targets on a 0–1 scale. The baseline repeats the last observed image. Positive reduction means lower error than copying.

| Policy | World | Clips | Letters | MSE × 1,000 | Copy × 1,000 | Reduction % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Shuffle | A | 1106 | 72.81 | 22.85 | 86.35 | 73.54 |
|  | D | 1095 | 76.63 | 20.52 | 85.95 | 76.12 |
|  | Discs | 472 | — | 3.82 | 12.98 | 70.58 |
| Hold | A | 1106 | 78.68 | 18.82 | 86.35 | 78.21 |
|  | D | 1095 | 83.91 | 16.27 | 85.95 | 81.08 |
|  | Discs | 472 | — | 3.84 | 12.98 | 70.42 |

## Where learning happened

Changes compare the writer at successive decisions. Within a world means there was no hidden world change between those decisions. A mixed training window spans at least one change. The five columns below count updates. World labels enter this analysis only after training.

| Policy | Changes | Within a world | Across worlds | Mixed updates | Pure updates | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Shuffle | 2376 | 2241 | 135 | 5270 | 42699 | 0 |
| Hold | 155 | 146 | 9 | 5270 | 42699 | 0 |

| Policy | Windows | T1 | T2 | T3 | T4 | T5 | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Shuffle | A | 3342 | 3872 | 3478 | 3285 | 3639 | 0 |
|  | D | 3473 | 3637 | 3437 | 3568 | 3464 | 0 |
|  | Discs | 1449 | 1563 | 1589 | 1618 | 1285 | 0 |
|  | Mixed | 1000 | 1072 | 1241 | 921 | 1036 | 0 |
| Hold | A | 2238 | 4503 | 3588 | 2849 | 4438 | 0 |
|  | D | 2682 | 3655 | 1712 | 3922 | 5608 | 0 |
|  | Discs | 1399 | 1540 | 1921 | 982 | 1662 | 0 |
|  | Mixed | 593 | 1151 | 971 | 1207 | 1348 | 0 |

## Open results

Scores are percentages. The requirements were 80% A and 45% food throughout, plus 80% D, 60% joint and three distinct qualifying models at 24k, 36k and 48k. We also read poison and every predictor separately. The scheduled readings can miss dips between checks.

| Policy | Tick | A | D | Joint | Food | Poison | Informed joint |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Shuffle | 0 | 88.09 | 6.80 | 0.20 | 55.91 | 61.62 | 0.20 |
|  | 500 | 87.74 | 6.68 | 0.13 | 56.25 | 62.26 | 0.18 |
|  | 1,000 | 87.96 | 6.72 | 0.41 | 56.45 | 61.91 | 0.52 |
|  | 3,000 | 81.62 | 14.90 | 8.80 | 57.13 | 62.40 | 8.94 |
|  | 6,000 | 6.35 | 87.18 | 0.46 | 54.74 | 62.11 | 0.53 |
|  | 12,000 | 73.98 | 18.18 | 6.65 | 55.71 | 62.40 | 7.15 |
|  | 24,000 | 80.81 | 47.47 | 36.11 | 55.47 | 62.50 | 37.62 |
|  | 36,000 | 84.03 | 26.99 | 16.94 | 52.88 | 62.26 | 17.25 |
|  | 48,000 | 74.23 | 36.99 | 20.89 | 55.47 | 64.16 | 21.93 |
| Hold | 0 | 88.09 | 6.80 | 0.20 | 55.91 | 61.62 | 0.20 |
|  | 500 | 87.37 | 6.81 | 0.10 | 56.59 | 62.01 | 0.20 |
|  | 1,000 | 87.17 | 7.47 | 1.21 | 56.69 | 62.06 | 1.33 |
|  | 3,000 | 84.72 | 61.41 | 58.39 | 54.98 | 61.28 | 61.51 |
|  | 6,000 | 6.56 | 88.20 | 2.71 | 54.25 | 62.16 | 0.49 |
|  | 12,000 | 65.77 | 83.87 | 60.74 | 54.25 | 61.28 | 60.74 |
|  | 24,000 | 83.17 | 57.17 | 52.99 | 53.66 | 61.04 | 68.04 |
|  | 36,000 | 75.89 | 27.92 | 21.36 | 51.17 | 60.79 | 43.45 |
|  | 48,000 | 75.92 | 88.37 | 73.15 | 54.74 | 60.84 | 73.20 |

## What each Transformer knew at 48k

The first three scores force each model to answer all questions. The last three columns count actual open selections among 896 A, 896 D and 1,024 Discs histories.

| Policy | Model | Updates | A | D | Food | A reads | D reads | Discs reads |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Shuffle | 1 | 9264 | 62.03 | 20.73 | 52.73 | 19 | 2 | 207 |
|  | 2 | 10144 | 75.42 | 17.33 | 55.42 | 599 | 0 | 310 |
|  | 3 | 9745 | 53.35 | 37.23 | 54.93 | 3 | 849 | 273 |
|  | 4 | 9392 | 70.33 | 29.53 | 54.49 | 257 | 44 | 139 |
|  | 5 | 9424 | 60.16 | 29.47 | 52.49 | 18 | 1 | 95 |
| Hold | 1 | 6912 | 6.37 | 88.75 | 55.71 | 0 | 774 | 499 |
|  | 2 | 10849 | 75.92 | 12.80 | 51.76 | 896 | 0 | 299 |
|  | 3 | 8192 | 6.50 | 86.41 | 41.89 | 0 | 122 | 0 |
|  | 4 | 8960 | 10.46 | 9.11 | 54.79 | 0 | 0 | 198 |
|  | 5 | 13056 | 24.38 | 33.62 | 47.27 | 0 | 0 | 28 |


A persistent A model clears 80% on every forced A reading. The table shows the lowest A score of each such model. A fixed trio can meet all individual thresholds in the same roles across the last three checks. The example is the first qualifying combination in index order. Actual selections may vary.

| Policy | Persistent A models | Example A / D / Food | Fixed trios |
| --- | ---: | ---: | ---: |
| Shuffle | none | none | 0 |
| Hold | none | none | 0 |

## Timing of changes matters

* Hold changed writers 155 times, close to the 164 changes with the 25% switching margin in vm-00372. Only nine of Hold's changes spanned an actual change of world between decision ticks, against 129 for the margin policy. Shuffle changed 2,376 times. Of these, 2,241 were within one world, compared with 91 under Greedy.
* Both first cleared the D floor at 6k. The best single model on A then scored 6.44% with Shuffle and 6.29% with Hold. No three separate models qualified together at any checkpoint. At 36k Hold managed 27.92% D with automatic retrieval. The best single model could reach 48.63%. Improving the choice alone would still leave that individual below 80%.
* At 48k Hold had two strong D models and 73.15% joint. Even its best individual A model only reached 75.92%. Shuffle ended with 20.89% joint. Food stayed above its floor in both banks. Mixed windows and the number of updates were identical to the full-rate competition experiments.
* Hold did better on live letters than Shuffle. Both fell below the 87% or better on each letter rule for the two competing controls. Those controls also missed some open requirements. Their strongest contrast with random assignment here is better live accuracy and periods with separate qualifying models.

This is one random sequence and one movie, with all checkpoints from 3k taken just after motion. It cannot estimate the expected difference between policies. Training assignments and the live supplier both change, so differences on live clips can result from either.

## Verification and reproduction

All 182 tests passed. The audit checked all writer decisions against the random schedules, checked the input and state hashes and update clocks, and measured every delivered forecast against the actual frames. Across the first 500 ticks of each policy, a separate implementation checked forecasts and observed errors and reproduced 938 updates including parameters and optimizer moments. Later gradients were not individually repeated. All 75 sets of open forecasts were regenerated from saved weights and independently scored. The closed exam stayed sealed.

The audit separately regenerated the two random schedules. Their first 16 updates were identical and the first different writer appeared at tick 48.

From this directory with the project environments and archives vm-00222, vm-00241 and vm-00309, run

```sh
export OUT="$(mktemp -d)"
make test run CARD=1
```

Each policy sees only the images and its own random sequence during learning.

A clean export of `exp/vm-00378` matched the source manifest and passed 182 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Match the much smaller update count from vm-00377 under the same random writer sequence to test whether that budget alone can protect A.
