# vm-00372 · Accurate live forecasts can conceal severe loss of an old skill

**Complete · 2026-12-22.** Source `exp/vm-00372` · [Plan](../tasks/00387-livefive.md) · [Learning](../dev/livefive.py) · [Open tests](../dev/five_eval.py) · [Audit](../dev/livefive_check.py) · [Prefix](../dev/livefive_replay.py) · [Movie](../dev/livefive_media.py) · [Makefile](Makefile)

Neither policy protected both letter rules across the full test. Both scored over 87% on each rule in uninterrupted parts of the live stream. Yet after 24,000 ticks with a switching margin, A accuracy on other boards was only 7.09%. The best individual model managed 8.14%. The final score hid the loss.

[Watch all 2,999 live choices and four open comparisons](/home/user/data/research/visual-motor-agent/exp_00372/videos/forecast.mp4) · [Detailed results](/home/user/data/research/visual-motor-agent/exp_00372/summary.json)

![Live forecasting, open accuracy and distribution of updates](images/accuracy.png)

## Remove the episode boundaries

The previous tests assigned a 500-tick episode from its first 24 frames. We instead used the [vm-00309 recording](../00309-entry/README.md), seed 324, with A and D changing on the same board and Discs interspersed. This changes the input distribution, the timing of evidence and the update windows together. The paired comparison here changes only how much better a challenger must be. Greedy takes the lowest error at every decision. Quarter needs a reduction greater than 25% after the first choice. Both started with A on an RTX 4090.

Five full Transformers started with the same vm-00241 A and Discs weights and AdamW state at 960k. Each has 2,699,200 trainable parameters. D, which substitutes letters, is new to the predictors. A shifts the board. Vision from vm-00222 stayed frozen. No training replay, world labels or resets. Each policy saw the same 48,000 images with 170 hidden changes. Every completed 32-frame window was eligible once at learning rate 0.00003.

There are two separate tests.

* **Live.** Starting at tick 24 and every 16 ticks, all five predict eight new frames from the latest 24. The current model supplies the live prediction. Eight ticks later we score all five original forecasts by latent plus pixel mean squared error. The winner under the policy can train on the just-finished window and the following 15. No update can alter a prediction already delivered. The first forecast uses T1.
* **Open.** At each checkpoint, each fresh 24-frame history chooses its model by the smallest error predicting observed frames 17–24 from frames 1–16. That model predicts eight new frames. A and D count 14,336 letters each at +7. Joint requires both answers on 13,349 cells where they differ. Food and poison count 2,048 Discs objects each within two pixels at +8. Informed joint uses the model with the best individual score for each rule, selected using the answers, for diagnosis only.

## Actual forecasts before feedback

Only clips with one world throughout the 24 inputs and eight targets enter this table. Letters is accuracy in percent on the seventh future frame. MSE averages the delivered byte images across all eight targets on a 0–1 scale. The baseline repeats the last observed image. Positive reduction means lower error than copying.

| Policy | World | Clips | Letters | MSE × 1,000 | Copy × 1,000 | Reduction % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | A | 1106 | 87.86 | 13.25 | 86.35 | 84.65 |
|  | D | 1095 | 88.17 | 13.12 | 85.95 | 84.73 |
|  | Discs | 472 | — | 3.72 | 12.98 | 71.35 |
| Quarter | A | 1106 | 87.16 | 13.62 | 86.35 | 84.23 |
|  | D | 1095 | 88.39 | 13.05 | 85.95 | 84.82 |
|  | Discs | 472 | — | 3.71 | 12.98 | 71.42 |

## Where learning happened

Changes compare the writer at successive decisions. Within a world means there was no hidden world change between those decisions. A mixed training window spans at least one change. The five columns below count updates. World labels enter this analysis only after training.

| Policy | Changes | Within a world | Across worlds | Mixed updates | Pure updates | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | 236 | 91 | 145 | 5270 | 42699 | 0 |
| Quarter | 164 | 35 | 129 | 5270 | 42699 | 0 |

| Policy | Windows | T1 | T2 | T3 | T4 | T5 | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | A | 2947 | 586 | 0 | 4747 | 9336 | 0 |
|  | D | 0 | 13339 | 4176 | 64 | 0 | 0 |
|  | Discs | 4338 | 289 | 1491 | 1041 | 345 | 0 |
|  | Mixed | 748 | 2106 | 573 | 548 | 1295 | 0 |
| Quarter | A | 5253 | 4736 | 4951 | 551 | 2125 | 0 |
|  | D | 11213 | 0 | 0 | 6366 | 0 | 0 |
|  | Discs | 469 | 3756 | 934 | 465 | 1880 | 0 |
|  | Mixed | 2585 | 788 | 708 | 826 | 363 | 0 |

## Open results

Scores are percentages. The requirements were 80% A and 45% food throughout, plus 80% D, 60% joint and three distinct qualifying models at 24k, 36k and 48k. We also read poison and every predictor separately. The scheduled readings can miss dips between checks.

| Policy | Tick | A | D | Joint | Food | Poison | Informed joint |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | 0 | 88.09 | 6.80 | 0.20 | 55.91 | 61.62 | 0.20 |
|  | 500 | 87.63 | 6.79 | 0.13 | 56.45 | 62.21 | 0.16 |
|  | 1,000 | 87.86 | 29.77 | 28.69 | 56.30 | 61.91 | 28.69 |
|  | 3,000 | 84.27 | 85.32 | 82.48 | 54.93 | 61.77 | 82.48 |
|  | 6,000 | 81.31 | 86.80 | 80.37 | 54.93 | 63.04 | 80.37 |
|  | 12,000 | 84.91 | 44.42 | 41.17 | 52.59 | 61.57 | 41.17 |
|  | 24,000 | 86.57 | 87.66 | 85.35 | 53.08 | 59.86 | 85.35 |
|  | 36,000 | 85.79 | 83.48 | 80.33 | 53.12 | 65.53 | 80.33 |
|  | 48,000 | 69.58 | 87.19 | 68.62 | 51.90 | 62.45 | 76.09 |
| Quarter | 0 | 88.09 | 6.80 | 0.20 | 55.91 | 61.62 | 0.20 |
|  | 500 | 87.23 | 6.79 | 0.09 | 56.74 | 62.45 | 0.20 |
|  | 1,000 | 87.73 | 22.06 | 21.85 | 56.40 | 62.06 | 21.87 |
|  | 3,000 | 61.37 | 85.64 | 59.88 | 54.74 | 63.18 | 59.88 |
|  | 6,000 | 82.65 | 5.58 | 3.70 | 55.18 | 61.72 | 0.13 |
|  | 12,000 | 9.68 | 74.45 | 7.30 | 53.12 | 61.18 | 7.32 |
|  | 24,000 | 7.09 | 87.43 | 4.60 | 54.79 | 61.72 | 7.00 |
|  | 36,000 | 82.60 | 65.12 | 59.21 | 51.46 | 64.16 | 59.21 |
|  | 48,000 | 85.97 | 87.38 | 84.82 | 51.66 | 62.84 | 84.82 |

## What each Transformer knew at 48k

The first three scores force each model to answer all questions. The last three columns count actual open selections among 896 A, 896 D and 1,024 Discs histories.

| Policy | Model | Updates | A | D | Food | A reads | D reads | Discs reads |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | 1 | 8033 | 76.33 | 5.71 | 51.95 | 516 | 0 | 1007 |
|  | 2 | 16320 | 6.36 | 87.19 | 42.63 | 0 | 896 | 0 |
|  | 3 | 6240 | 0.00 | 0.00 | 51.37 | 0 | 0 | 17 |
|  | 4 | 6400 | 0.15 | 0.02 | 48.63 | 0 | 0 | 0 |
|  | 5 | 10976 | 62.99 | 13.46 | 2.73 | 380 | 0 | 0 |
| Quarter | 1 | 19520 | 6.44 | 87.38 | 2.73 | 0 | 896 | 0 |
|  | 2 | 9280 | 85.97 | 6.91 | 52.39 | 896 | 0 | 11 |
|  | 3 | 6593 | 0.00 | 0.00 | 51.76 | 0 | 0 | 1013 |
|  | 4 | 8208 | 3.06 | 48.20 | 43.95 | 0 | 0 | 0 |
|  | 5 | 4368 | 18.29 | 2.55 | 53.32 | 0 | 0 | 0 |

## Why both policies fell short

* **Greedy** first met all four scores at 3,000. T3 then fell from 86.80% D at 6,000 to 0% at 12,000. In between it took 1,955 single-world D windows, no single-world A or Discs windows and 125 mixed windows. The best D alternative managed 44.42%. By 24,000 T2 had recovered D for the bank. At 48,000 the reader got only 69.58% A. Even the best fixed model reached only 76.33%.
* **Quarter** reached 85.64% D on T1 at 3,000, then T1 took all 500 updates in the next Discs visit and scored only 1.92% D at 6,000. At 24,000 none of the five models cleared 9% A. Quarter first met all four scores together at 48,000, with 84.82% joint.

The margin reduced within-world changes from 91 to 35. Of these, 55 and five respectively came on already pure 32-frame windows. A change detected late can still count as within-world. Each policy trained on 5,270 mixed windows out of 47,969. Each had 326 mixed clips excluded from the pure live score. That score measures a different set of examples from the open test, on the current streaming boards while the model adapts.

All open checks starting at 3,000 happened just after 500 Discs ticks. These measurements establish poor access at those times. They do not isolate which intervening updates caused the damage. Tying scores to the last world and ignoring the readings before 48,000 would both distort the result.

## Verification and reproduction

All 179 tests passed. The audit rederived all writer decisions from the logged errors, checked the input and state hashes and update clocks, and measured every delivered forecast against the actual frames. Across the first 500 ticks of each policy, a separate implementation checked forecasts and observed errors and reproduced 938 updates including parameters and optimizer moments. Later gradients were not individually repeated. All 67 sets of open forecasts were regenerated from saved weights and independently scored. The closed exam stayed sealed.

From this directory with the project environments and archives vm-00222, vm-00241 and vm-00309, run

```sh
export OUT="$(mktemp -d)"
make test run CARD=1
```

Run from an empty output directory. The source recording provides only frames to the learner. The movie and audit use its labels for analysis. The prefix check trains independent copies solely to verify the run.

A clean export of `exp/vm-00372` matched the source manifest and passed 179 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Repeat unchanged on the other recording. Test whether pausing updates at a handoff or after a large loss reduces forgetting without making D too slow to learn.
