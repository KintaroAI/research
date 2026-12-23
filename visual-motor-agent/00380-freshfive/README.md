# vm-00380 · On a new recording, a short pause protected A while another model learned D

**Complete · 2026-12-22.** Source `exp/vm-00380` · [Plan](../tasks/00395-freshfive.md) · [New recording](../dev/freshfive.py) · [Update rule](../dev/livecool.py) · [Audit](../dev/livefive_check.py) · [Movie](../dev/livefive_media.py) · [Makefile](Makefile)

The policy with a pause passed all scheduled requirements for a third recording. Three models individually kept A at or above 80% throughout. A fourth took all but seven pure D updates. Without the pause the best single A score was only 13.25% at 12k. Both policies switched exactly 159 times and both passed the final test.

[Watch the forecasts](/home/user/data/research/visual-motor-agent/exp_00380/videos/forecast.mp4) · [Detailed results](/home/user/data/research/visual-motor-agent/exp_00380/summary.json)

![Three models retain the old letter rule on a new unannounced stream](images/accuracy.png)

## What was new

Seed 395 was fixed before measuring either policy on this recording. We checked the generated boards against the two earlier recordings and the board exclusions of the generator. The new movie changes the boards, timing of letter-rule changes and Discs trajectories within the same 16-part schedule. As before, all open checkpoints from 3k follow a 500-tick Discs visit. The pretrained weights and open questions are shared. This is a fresh stream from a familiar generator.

Both ran on the same RTX 4090. Both policies use the lowest error at first and require an improvement greater than 25% to switch writers. Quarter learns on every completed example. Cool keeps any update with a combined training loss above 0.10, then skips the next seven updates even if a different writer takes over. Predictions and routing continue. Cool is the Quarter policy of [vm-00376](../00376-livecool/README.md) and [vm-00379](../00379-coolagain/README.md) under a new name to distinguish the two treatments.

Five full Transformers started with the same vm-00241 A and Discs weights and AdamW state at 960k. Each has 2,699,200 trainable parameters. D, which substitutes letters, is new to the predictors. A shifts the board. Vision from vm-00222 stayed frozen. No training replay, world labels or resets. Each policy saw the same 48,000 images with 170 hidden changes. Every completed 32-frame window was eligible once at learning rate 0.00003.

There are two separate tests.

* **Live.** Starting at tick 24 and every 16 ticks, all five predict eight new frames from the latest 24. The current model supplies the live prediction. Eight ticks later we score all five original forecasts by latent plus pixel mean squared error. The winner under the policy can train on the just-finished window and the following 15. No update can alter a prediction already delivered. The first forecast uses T1.
* **Open.** At each checkpoint, each fresh 24-frame history chooses its model by the smallest error predicting observed frames 17–24 from frames 1–16. That model predicts eight new frames. A and D count 14,336 letters each at +7. Joint requires both answers on 13,349 cells where they differ. Food and poison count 2,048 Discs objects each within two pixels at +8. Informed joint uses the model with the best individual score for each rule, selected using the answers, for diagnosis only.

## Actual forecasts before feedback

Only clips with one world throughout the 24 inputs and eight targets enter this table. Letters is accuracy in percent on the seventh future frame. MSE averages the delivered byte images across all eight targets on a 0–1 scale. The baseline repeats the last observed image. Positive reduction means lower error than copying.

| Policy | World | Clips | Letters | MSE × 1,000 | Copy × 1,000 | Reduction % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Quarter | A | 1112 | 88.43 | 13.18 | 85.94 | 84.67 |
|  | D | 1095 | 87.95 | 13.36 | 86.24 | 84.51 |
|  | Discs | 472 | — | 4.17 | 13.19 | 68.35 |
| Cool | A | 1112 | 88.91 | 12.91 | 85.94 | 84.98 |
|  | D | 1095 | 87.45 | 13.48 | 86.24 | 84.37 |
|  | Discs | 472 | — | 4.23 | 13.19 | 67.95 |

## Where learning happened

Changes compare the writer at successive decisions. Within a world means there was no hidden world change between those decisions. A mixed training window spans at least one change. The five columns below count updates. World labels enter this analysis only after training.

| Policy | Changes | Within a world | Across worlds | Mixed updates | Pure updates | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Quarter | 159 | 32 | 127 | 5213 | 42756 | 0 |
| Cool | 159 | 45 | 114 | 3273 | 42498 | 2198 |

| Policy | Windows | T1 | T2 | T3 | T4 | T5 | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Quarter | A | 352 | 12021 | 480 | 2496 | 2411 | 0 |
|  | D | 5390 | 1892 | 10210 | 0 | 0 | 0 |
|  | Discs | 3760 | 469 | 469 | 465 | 2341 | 0 |
|  | Mixed | 978 | 1906 | 1497 | 223 | 609 | 0 |
| Cool | A | 352 | 354 | 700 | 4740 | 11609 | 5 |
|  | D | 17232 | 7 | 0 | 0 | 0 | 253 |
|  | Discs | 6989 | 49 | 0 | 185 | 281 | 0 |
|  | Mixed | 1757 | 43 | 44 | 564 | 865 | 1940 |

## Open results

Scores are percentages. The requirements were 80% A and 45% food throughout, plus 80% D, 60% joint and three distinct qualifying models at 24k, 36k and 48k. We also read poison and every predictor separately. The scheduled readings can miss dips between checks.

| Policy | Tick | A | D | Joint | Food | Poison | Informed joint |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Quarter | 0 | 88.09 | 6.80 | 0.20 | 55.91 | 61.62 | 0.20 |
|  | 500 | 88.34 | 77.01 | 76.52 | 56.40 | 61.77 | 76.52 |
|  | 1,000 | 87.72 | 36.39 | 34.78 | 56.54 | 62.35 | 34.86 |
|  | 3,000 | 88.09 | 7.53 | 6.17 | 55.32 | 63.13 | 6.74 |
|  | 6,000 | 34.38 | 7.72 | 0.57 | 56.10 | 62.06 | 1.87 |
|  | 12,000 | 13.25 | 60.39 | 8.44 | 55.32 | 62.45 | 8.44 |
|  | 24,000 | 83.01 | 87.72 | 81.83 | 53.17 | 60.99 | 81.83 |
|  | 36,000 | 80.87 | 87.82 | 79.56 | 54.74 | 62.50 | 79.56 |
|  | 48,000 | 84.07 | 88.04 | 82.15 | 56.10 | 64.36 | 82.15 |
| Cool | 0 | 88.09 | 6.80 | 0.20 | 55.91 | 61.62 | 0.20 |
|  | 500 | 88.29 | 3.58 | 2.43 | 55.52 | 61.52 | 0.17 |
|  | 1,000 | 87.72 | 5.29 | 3.57 | 55.62 | 61.91 | 0.20 |
|  | 3,000 | 86.95 | 6.88 | 4.30 | 54.83 | 64.06 | 11.48 |
|  | 6,000 | 84.92 | 78.61 | 77.32 | 54.79 | 61.96 | 77.51 |
|  | 12,000 | 85.82 | 74.85 | 71.62 | 54.93 | 62.06 | 71.88 |
|  | 24,000 | 85.64 | 80.52 | 78.10 | 53.47 | 61.43 | 78.45 |
|  | 36,000 | 86.09 | 87.65 | 84.62 | 53.47 | 60.16 | 84.56 |
|  | 48,000 | 86.51 | 85.80 | 83.21 | 53.81 | 60.55 | 83.22 |

## What each Transformer knew at 48k

The first three scores force each model to answer all questions. The last three columns count actual open selections among 896 A, 896 D and 1,024 Discs histories.

| Policy | Model | Updates | A | D | Food | A reads | D reads | Discs reads |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Quarter | 1 | 10480 | 0.00 | 0.00 | 54.10 | 0 | 0 | 13 |
|  | 2 | 16288 | 84.07 | 8.64 | 44.58 | 896 | 0 | 0 |
|  | 3 | 12656 | 6.44 | 88.04 | 3.66 | 0 | 896 | 0 |
|  | 4 | 3184 | 0.00 | 0.00 | 29.35 | 0 | 0 | 0 |
|  | 5 | 5361 | 3.33 | 3.59 | 56.15 | 0 | 0 | 1011 |
| Cool | 1 | 26330 | 6.40 | 85.80 | 51.86 | 0 | 896 | 449 |
|  | 2 | 453 | 82.39 | 7.02 | 56.01 | 0 | 0 | 383 |
|  | 3 | 744 | 80.68 | 6.17 | 56.40 | 0 | 0 | 41 |
|  | 4 | 5489 | 84.12 | 6.56 | 47.22 | 112 | 0 | 139 |
|  | 5 | 12755 | 86.52 | 6.71 | 51.07 | 784 | 0 | 12 |


A persistent A model clears 80% on every forced A reading. The table shows the lowest A score of each such model. A fixed trio can meet all individual thresholds in the same roles across the last three checks. The example is the first qualifying combination in index order. Actual selections may vary.

| Policy | Persistent A models | Example A / D / Food | Fixed trios |
| --- | ---: | ---: | ---: |
| Quarter | none | none | 0 |
| Cool | T3 (80.68%), T4 (81.68%), T5 (84.81%) | T3 / T1 / T2 | 9 |

## The old skill and the new one

* Without the pause, A fell to 34.38% at 6k and 13.25% at 12k. Even the best forced model scored only 35.38% and 13.25% respectively. At 48k the reader had recovered to 84.07% A on T2 and 88.04% D on T3. All three late checks had separate models available. No single trio held across all three.
* Cool kept three individual A models above threshold, including T5 with 11,609 pure A updates. T1 learned D. It trained on 17,232 pure D and 6,989 pure Discs windows, and supplied 1,092 of the 1,095 pure live D predictions. It lost its own A skill, ending at 6.40%. The longest-lived A models avoided pure D updates entirely.
* Cool skipped 1,940 mixed and 258 pure updates. The first matching 356 updates and 23 forecasts preceded a skip at tick 388. At tick 500 D was only 3.58% with the pause against 77.01% without. Neither policy reached 80% D on a scheduled reading before 24k. At 24k Cool cleared it by only 0.52 points. With the pause, live accuracy on pure clips throughout the stream rose by about half a point on A and fell by about half a point on D. Discs image error rose slightly.

## Three recordings, same switching margin

| Recording | Full-rate study | Passed | Pause study | Passed | Lowest late joint with pause | Persistent A models with pause |
| --- | --- | --- | --- | --- | ---: | ---: |
| 324 | vm-00372 | No | vm-00376 | Yes | 85.48 | 0 |
| 321 | vm-00373 | No | vm-00379 | Yes | 80.21 | 3 |
| 395 | vm-00380 | No | vm-00380 | Yes | 78.10 | 3 |

The threshold came from seed 324. We had also seen the full-rate controls on 321 before testing the intervention. The third recording offers a stronger check. It does not establish a general success probability. The pause changes later writer decisions and the distribution of updates, so equal switch counts cannot identify which skipped examples protected the older skill.

## Verification and reproduction

All 184 tests passed. The audit rederived all writer decisions from the logged errors, checked the input and state hashes and update clocks, and measured every delivered forecast against the actual frames. Across the first 500 ticks of each policy, a separate implementation checked forecasts and observed errors and reproduced 854 updates including parameters and optimizer moments. Later gradients were not individually repeated. All 56 sets of open forecasts were regenerated from saved weights and independently scored. The closed exam stayed sealed.

The prefix includes the first pause, and all skip times were checked separately against the recorded losses. The frame and annotation hashes are fixed in the recording generator. The closed exam was never used to choose this movie.

From this directory with the project environments and archives vm-00222 and vm-00241, run

```sh
export OUT="$(mktemp -d)"
make test run CARD=1
```

The train target generates and verifies the new movie in the output directory. Training reads images only. World annotations are reserved for offline checks and visualization.

A clean export of `exp/vm-00380` matched the source manifest and passed 184 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Test the one-update schedule on exactly this recording. Compare acquisition with the margin and pause policy before choosing a lower-cost candidate.
