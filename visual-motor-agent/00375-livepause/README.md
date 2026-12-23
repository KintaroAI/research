# vm-00375 · A pause after a handoff skips mixed windows but still loses skills

**Complete · 2026-12-22.** Source `exp/vm-00375` · [Plan](../tasks/00390-livepause.md) · [Policy](../dev/livepause.py) · [Training](../dev/livefive.py) · [Audit](../dev/livefive_check.py) · [Prefix](../dev/livefive_replay.py) · [Movie](../dev/livefive_media.py) · [Makefile](Makefile)

Neither policy passed. Delaying updates for 31 ticks after a switch removed more than half the mixed windows in both runs. Yet Greedy fell to 1.31% D at 12k, and Quarter fell to 4.25% joint at 36k. Both looked considerably better at the end.

[Watch the forecasts](/home/user/data/research/visual-motor-agent/exp_00375/videos/forecast.mp4) · [Detailed results](/home/user/data/research/visual-motor-agent/exp_00375/summary.json)

![Live questions and open retention with a 31-tick update pause](images/accuracy.png)

## Does waiting out a change help?

We tested the principle of [vm-00315](../00315-steady/README.md) with the five full Transformers in [vm-00372](../00372-livefive/README.md). Same vm-00309 recording, seed 324 and RTX 4090. Greedy accepts the lowest error and Quarter requires over 25% improvement to switch after the first decision.

Five full Transformers started with the same vm-00241 A and Discs weights and AdamW state at 960k. Each has 2,699,200 trainable parameters. D, which substitutes letters, is new to the predictors. A shifts the board. Vision from vm-00222 stayed frozen. No training replay, world labels or resets. Each policy saw the same 48,000 images with 170 hidden changes. Every completed 32-frame window was eligible once at learning rate 0.00003.

There are two separate tests.

* **Live.** Starting at tick 24 and every 16 ticks, all five predict eight new frames from the latest 24. The current model supplies the live prediction. Eight ticks later we score all five original forecasts by latent plus pixel mean squared error. The winner under the policy can train on the just-finished window and the following 15. No update can alter a prediction already delivered. The first forecast uses T1.
* **Open.** At each checkpoint, each fresh 24-frame history chooses its model by the smallest error predicting observed frames 17–24 from frames 1–16. That model predicts eight new frames. A and D count 14,336 letters each at +7. Joint requires both answers on 13,349 cells where they differ. Food and poison count 2,048 Discs objects each within two pixels at +8. Informed joint uses the model with the best individual score for each rule, selected using the answers, for diagnosis only.

Here a change of writer skips that tick's update and the next 30. A further change starts the pause again. The first decision starts without a pause. Forecasting and competition continue. The first skips occurred at ticks 48 and 624 respectively. The prior 16 and 592 updates and all corresponding issued forecasts matched the unmodified controls.

## Actual forecasts before feedback

Only clips with one world throughout the 24 inputs and eight targets enter this table. Letters is accuracy in percent on the seventh future frame. MSE averages the delivered byte images across all eight targets on a 0–1 scale. The baseline repeats the last observed image. Positive reduction means lower error than copying.

| Policy | World | Clips | Letters | MSE × 1,000 | Copy × 1,000 | Reduction % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | A | 1106 | 81.58 | 17.32 | 86.35 | 79.95 |
|  | D | 1095 | 83.62 | 16.03 | 85.95 | 81.35 |
|  | Discs | 472 | — | 3.78 | 12.98 | 70.92 |
| Quarter | A | 1106 | 83.73 | 15.69 | 86.35 | 81.83 |
|  | D | 1095 | 84.96 | 15.35 | 85.95 | 82.14 |
|  | Discs | 472 | — | 3.73 | 12.98 | 71.27 |

## Where learning happened

Changes compare the writer at successive decisions. Within a world means there was no hidden world change between those decisions. A mixed training window spans at least one change. The five columns below count updates. World labels enter this analysis only after training.

| Policy | Changes | Within a world | Across worlds | Mixed updates | Pure updates | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | 288 | 159 | 129 | 2021 | 38400 | 7548 |
| Quarter | 155 | 46 | 109 | 2499 | 40905 | 4565 |

| Policy | Windows | T1 | T2 | T3 | T4 | T5 | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | A | 501 | 5180 | 4510 | 5287 | 121 | 2017 |
|  | D | 6900 | 0 | 2 | 9562 | 0 | 1115 |
|  | Discs | 5321 | 189 | 34 | 465 | 328 | 1167 |
|  | Mixed | 326 | 210 | 126 | 1333 | 26 | 3249 |
| Quarter | A | 523 | 4691 | 6635 | 431 | 4614 | 722 |
|  | D | 2127 | 1754 | 0 | 1927 | 10987 | 784 |
|  | Discs | 469 | 5384 | 443 | 451 | 469 | 288 |
|  | Mixed | 153 | 466 | 279 | 62 | 1539 | 2771 |

## Open results

Scores are percentages. The requirements were 80% A and 45% food throughout, plus 80% D, 60% joint and three distinct qualifying models at 24k, 36k and 48k. We also read poison and every predictor separately. The scheduled readings can miss dips between checks.

| Policy | Tick | A | D | Joint | Food | Poison | Informed joint |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | 0 | 88.09 | 6.80 | 0.20 | 55.91 | 61.62 | 0.20 |
|  | 500 | 87.23 | 6.79 | 0.09 | 56.59 | 62.30 | 0.20 |
|  | 1,000 | 82.58 | 6.93 | 2.20 | 56.25 | 62.40 | 2.73 |
|  | 3,000 | 90.37 | 80.15 | 79.80 | 53.81 | 61.18 | 79.80 |
|  | 6,000 | 35.85 | 86.96 | 34.38 | 53.61 | 62.84 | 34.38 |
|  | 12,000 | 84.60 | 1.31 | 0.49 | 54.64 | 60.25 | 0.26 |
|  | 24,000 | 85.75 | 86.33 | 84.56 | 53.42 | 60.74 | 84.56 |
|  | 36,000 | 85.64 | 67.38 | 62.92 | 50.39 | 63.13 | 62.92 |
|  | 48,000 | 86.42 | 87.18 | 85.26 | 54.74 | 63.53 | 85.26 |
| Quarter | 0 | 88.09 | 6.80 | 0.20 | 55.91 | 61.62 | 0.20 |
|  | 500 | 87.23 | 6.79 | 0.09 | 56.74 | 62.45 | 0.20 |
|  | 1,000 | 87.83 | 22.06 | 21.85 | 56.35 | 62.06 | 21.87 |
|  | 3,000 | 62.36 | 82.45 | 59.97 | 54.64 | 63.18 | 59.97 |
|  | 6,000 | 82.65 | 5.11 | 3.27 | 54.64 | 61.47 | 0.14 |
|  | 12,000 | 13.26 | 37.08 | 4.12 | 53.71 | 61.13 | 4.12 |
|  | 24,000 | 85.82 | 84.70 | 82.73 | 54.74 | 60.25 | 82.73 |
|  | 36,000 | 34.74 | 19.66 | 4.25 | 53.37 | 64.79 | 5.34 |
|  | 48,000 | 78.22 | 87.42 | 77.71 | 52.93 | 62.11 | 77.71 |

## What each Transformer knew at 48k

The first three scores force each model to answer all questions. The last three columns count actual open selections among 896 A, 896 D and 1,024 Discs histories.

| Policy | Model | Updates | A | D | Food | A reads | D reads | Discs reads |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | 1 | 13048 | 0.12 | 2.26 | 54.74 | 0 | 0 | 1024 |
|  | 2 | 5579 | 0.02 | 0.00 | 46.83 | 0 | 0 | 0 |
|  | 3 | 4672 | 86.42 | 6.78 | 50.05 | 896 | 0 | 0 |
|  | 4 | 16647 | 6.75 | 87.18 | 45.70 | 0 | 896 | 0 |
|  | 5 | 475 | 0.16 | 0.00 | 43.46 | 0 | 0 | 0 |
| Quarter | 1 | 3272 | 2.13 | 6.19 | 47.61 | 0 | 0 | 0 |
|  | 2 | 12295 | 78.22 | 6.68 | 52.93 | 896 | 0 | 1024 |
|  | 3 | 7357 | 0.00 | 0.00 | 52.69 | 0 | 0 | 0 |
|  | 4 | 2871 | 0.00 | 0.00 | 40.38 | 0 | 0 | 0 |
|  | 5 | 17609 | 6.99 | 87.42 | 20.26 | 0 | 896 | 0 |

## Compared with learning every tick

| Policy | Mixed updates before | Mixed updates now | Pure windows skipped | Joint at 24k before | Joint at 24k now | Joint at 36k before | Joint at 36k now |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | 5,270 | 2,021 | 4,299 | 85.35 | 84.56 | 80.33 | 62.92 |
| Quarter | 5,270 | 2,499 | 1,794 | 4.60 | 82.73 | 59.21 | 4.25 |

Greedy first cleared all four scores at 3k. A dropped to 35.85% at 6k, and D at 12k fell even lower than the unmodified 44.42%. The pause did rescue the final A score, 86.42% against 69.58%, while D fell below threshold at 36k. Quarter first cleared all scores at 24k then lost both letter skills by the next reading. At 48k Quarter still fell short on A. Food stayed above 45% throughout both runs.

Actual live letter performance declined as well. Greedy went from 87.86% A and 88.17% D to 81.58% and 83.62%. Quarter went from 87.16% and 88.39% to 83.73% and 84.96%. This is one movie, with a different training trajectory once the first update is skipped. The policy cannot intercept damage that occurs before a handoff, or when a writer stays in place across a world change.

## Verification and reproduction

All 184 tests passed. The audit rederived all writer decisions from the logged errors, checked the input and state hashes and update clocks, and measured every delivered forecast against the actual frames. Across the first 500 ticks of each policy, a separate implementation checked forecasts and observed errors and reproduced 891 updates including parameters and optimizer moments. Later gradients were not individually repeated. All 58 sets of open forecasts were regenerated from saved weights and independently scored. The closed exam stayed sealed.

From this directory with the project environments and archives vm-00222, vm-00241, vm-00309 and vm-00372, run

```sh
export OUT="$(mktemp -d)"
make test run CARD=1
```

The control supplies only the prefix verification. Neither training run reads a control trace.

A clean export of `exp/vm-00375` matched the source manifest and passed 184 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Use the observed training loss as an earlier warning. Separately, try updating only on the exact window whose prediction errors chose the writer.
