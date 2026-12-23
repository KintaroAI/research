# vm-00376 · Pausing after a large error protected the bank on one recording

**Complete · 2026-12-22.** Source `exp/vm-00376` · [Plan](../tasks/00391-livecool.md) · [Policy](../dev/livecool.py) · [Learning](../dev/livefive.py) · [Audit](../dev/livefive_check.py) · [Prefix](../dev/livefive_replay.py) · [Movie](../dev/livefive_media.py) · [Makefile](Makefile)

Quarter passed every scheduled requirement, with a minimum joint score of 85.48% at the last three checks. One model learned D and kept it. Access to A passed from one model to another. No single model held A above 80% throughout. Greedy still lost A.

[Watch the forecasts](/home/user/data/research/visual-motor-agent/exp_00376/videos/forecast.mp4) · [Detailed results](/home/user/data/research/visual-motor-agent/exp_00376/summary.json)

![Live predictions and retention after suppressing seven overlapping updates](images/accuracy.png)

## Limit repeated updates after a surprising observation

Use [vm-00372](../00372-livefive/README.md) on the same RTX 4090 and the same seed 324 recording from vm-00309. Keep the minimum-error rule for Greedy and require a reduction over 25% to switch for Quarter. Keep an update even when its latent plus pixel training loss exceeds 0.10. In that case skip the next seven updates, regardless of which model is selected. Those are the windows that share one or more target frames with this example. Continue making predictions and routing normally. This threshold is exploratory. We picked it after seeing the original loss distribution on this same movie.

Five full Transformers started with the same vm-00241 A and Discs weights and AdamW state at 960k. Each has 2,699,200 trainable parameters. D, which substitutes letters, is new to the predictors. A shifts the board. Vision from vm-00222 stayed frozen. No training replay, world labels or resets. Each policy saw the same 48,000 images with 170 hidden changes. Every completed 32-frame window was eligible once at learning rate 0.00003.

There are two separate tests.

* **Live.** Starting at tick 24 and every 16 ticks, all five predict eight new frames from the latest 24. The current model supplies the live prediction. Eight ticks later we score all five original forecasts by latent plus pixel mean squared error. The winner under the policy can train on the just-finished window and the following 15. No update can alter a prediction already delivered. The first forecast uses T1.
* **Open.** At each checkpoint, each fresh 24-frame history chooses its model by the smallest error predicting observed frames 17–24 from frames 1–16. That model predicts eight new frames. A and D count 14,336 letters each at +7. Joint requires both answers on 13,349 cells where they differ. Food and poison count 2,048 Discs objects each within two pixels at +8. Informed joint uses the model with the best individual score for each rule, selected using the answers, for diagnosis only.

## Actual forecasts before feedback

Only clips with one world throughout the 24 inputs and eight targets enter this table. Letters is accuracy in percent on the seventh future frame. MSE averages the delivered byte images across all eight targets on a 0–1 scale. The baseline repeats the last observed image. Positive reduction means lower error than copying.

| Policy | World | Clips | Letters | MSE × 1,000 | Copy × 1,000 | Reduction % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | A | 1106 | 88.40 | 12.78 | 86.35 | 85.20 |
|  | D | 1095 | 88.19 | 13.05 | 85.95 | 84.82 |
|  | Discs | 472 | — | 3.75 | 12.98 | 71.14 |
| Quarter | A | 1106 | 88.44 | 12.69 | 86.35 | 85.30 |
|  | D | 1095 | 88.04 | 13.04 | 85.95 | 84.83 |
|  | Discs | 472 | — | 3.76 | 12.98 | 71.03 |

## Where learning happened

Changes compare the writer at successive decisions. Within a world means there was no hidden world change between those decisions. A mixed training window spans at least one change. The five columns below count updates. World labels enter this analysis only after training.

| Policy | Changes | Within a world | Across worlds | Mixed updates | Pure updates | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | 492 | 345 | 147 | 3410 | 42557 | 2002 |
| Quarter | 175 | 52 | 123 | 3345 | 42559 | 2065 |

| Policy | Windows | T1 | T2 | T3 | T4 | T5 | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | A | 507 | 1487 | 0 | 10845 | 4769 | 8 |
|  | D | 1 | 0 | 17444 | 0 | 0 | 134 |
|  | Discs | 2795 | 1713 | 0 | 1707 | 1289 | 0 |
|  | Mixed | 214 | 99 | 1615 | 998 | 484 | 1860 |
| Quarter | A | 523 | 3545 | 9789 | 3041 | 717 | 1 |
|  | D | 17440 | 0 | 0 | 0 | 0 | 139 |
|  | Discs | 989 | 653 | 1876 | 290 | 3696 | 0 |
|  | Mixed | 1607 | 247 | 1124 | 170 | 197 | 1925 |

## Open results

Scores are percentages. The requirements were 80% A and 45% food throughout, plus 80% D, 60% joint and three distinct qualifying models at 24k, 36k and 48k. We also read poison and every predictor separately. The scheduled readings can miss dips between checks.

| Policy | Tick | A | D | Joint | Food | Poison | Informed joint |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | 0 | 88.09 | 6.80 | 0.20 | 55.91 | 61.62 | 0.20 |
|  | 500 | 87.63 | 6.79 | 0.13 | 56.45 | 62.21 | 0.16 |
|  | 1,000 | 84.65 | 6.14 | 1.17 | 56.35 | 62.01 | 0.20 |
|  | 3,000 | 87.81 | 76.51 | 76.18 | 53.37 | 62.45 | 76.10 |
|  | 6,000 | 82.97 | 86.68 | 81.86 | 54.05 | 62.94 | 86.08 |
|  | 12,000 | 78.06 | 87.20 | 77.53 | 51.61 | 59.42 | 84.99 |
|  | 24,000 | 73.13 | 87.61 | 72.21 | 52.34 | 61.13 | 72.21 |
|  | 36,000 | 81.88 | 87.11 | 81.68 | 51.56 | 61.91 | 81.68 |
|  | 48,000 | 74.81 | 87.81 | 74.31 | 53.52 | 63.62 | 81.14 |
| Quarter | 0 | 88.09 | 6.80 | 0.20 | 55.91 | 61.62 | 0.20 |
|  | 500 | 87.23 | 6.79 | 0.09 | 56.74 | 62.45 | 0.20 |
|  | 1,000 | 85.67 | 5.49 | 3.42 | 55.42 | 62.16 | 0.20 |
|  | 3,000 | 86.63 | 69.33 | 68.08 | 54.74 | 63.13 | 68.40 |
|  | 6,000 | 86.01 | 86.12 | 85.28 | 54.98 | 61.87 | 85.71 |
|  | 12,000 | 85.13 | 87.32 | 84.79 | 54.83 | 61.62 | 85.56 |
|  | 24,000 | 85.96 | 87.83 | 85.48 | 53.96 | 60.64 | 85.80 |
|  | 36,000 | 86.18 | 87.19 | 85.56 | 51.03 | 63.09 | 85.57 |
|  | 48,000 | 86.06 | 87.76 | 85.50 | 52.20 | 62.60 | 85.50 |

## What each Transformer knew at 48k

The first three scores force each model to answer all questions. The last three columns count actual open selections among 896 A, 896 D and 1,024 Discs histories.

| Policy | Model | Updates | A | D | Food | A reads | D reads | Discs reads |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | 1 | 3517 | 4.16 | 6.38 | 54.64 | 0 | 0 | 347 |
|  | 2 | 3299 | 65.69 | 5.41 | 53.86 | 0 | 0 | 353 |
|  | 3 | 19059 | 6.47 | 87.81 | 49.22 | 0 | 896 | 0 |
|  | 4 | 13550 | 74.50 | 5.69 | 47.85 | 635 | 0 | 80 |
|  | 5 | 6542 | 81.77 | 6.28 | 52.00 | 261 | 0 | 244 |
| Quarter | 1 | 20559 | 6.41 | 87.76 | 43.70 | 0 | 896 | 33 |
|  | 2 | 4445 | 61.06 | 5.92 | 48.68 | 0 | 0 | 183 |
|  | 3 | 12789 | 86.07 | 6.72 | 53.91 | 891 | 0 | 45 |
|  | 4 | 3501 | 73.91 | 6.58 | 46.29 | 5 | 0 | 178 |
|  | 5 | 4610 | 48.63 | 6.11 | 55.08 | 0 | 0 | 585 |


A persistent A model clears 80% on every forced A reading. The table shows the lowest A score of each such model. A fixed trio can meet all individual thresholds in the same roles across the last three checks. The example is the first qualifying combination in index order. Actual selections may vary.

| Policy | Persistent A models | Example A / D / Food | Fixed trios |
| --- | ---: | ---: | ---: |
| Greedy | none | none | 0 |
| Quarter | none | T3 / T1 / T2 | 3 |

## What changed

* **Quarter.** T1 got all 17,440 pure D updates and supplied every pure live D clip. It also took 989 pure Discs updates and 523 pure A updates. Its A score ended at 6.41%. T3 had only 52.23% A at 6k and 73.05% at 12k. It recovered to 86.44%, 86.19% and 86.07% at the late checks. T3, T1 and T5 could cover A, D and food respectively across those checks. The unmodified bank reached only 7.09% A at 24k. The lowest scheduled A score with the pause was 85.13%.
* **Greedy.** T3 got all but one pure D update. Both arms first cleared the four score requirements together at 6k. Greedy then missed A at 12k, 24k and 48k. This was partly a reading problem. At 48k T5 alone scored 81.77% A but the automatic selection scored 74.81%. At 24k the best individual A score was only 73.13%.
* **Which updates disappeared?** Greedy fired 286 times, 267 on mixed windows. It skipped 1,860 mixed and 142 pure updates. Quarter fired 295 times, 276 on mixed windows. It skipped 1,925 mixed and 140 pure updates. The [31-tick pause on a handoff](../00375-livepause/README.md) skipped many more pure windows, 4,299 and 1,794 respectively. Neither of those runs passed.

These are comparisons on one stream with different subsequent routing and gradients. Every scheduled reading from 3k onward followed a Discs visit. The experiment cannot isolate which particular missed gradient helped or show that the threshold will transfer.

## Verification and reproduction

All 187 tests passed. The audit rederived all writer decisions from the logged errors, checked the input and state hashes and update clocks, and measured every delivered forecast against the actual frames. Across the first 500 ticks of each policy, a separate implementation checked forecasts and observed errors and reproduced 938 updates including parameters and optimizer moments. Later gradients were not individually repeated. All 64 sets of open forecasts were regenerated from saved weights and independently scored. The closed exam stayed sealed.

The first D frame arrived at tick 555. Both policies matched the original controls through 526 updates and 34 issued predictions, with the first skip at 558. The independently trained prefix ends before that skip. The separate skip check reconstructed every pause from the full log of training losses.

From this directory with the project environments and archives vm-00222, vm-00241, vm-00309 and vm-00372, run

```sh
export OUT="$(mktemp -d)"
make test run CARD=1
```

Only the prefix comparison reads the control outputs.

A clean export of `exp/vm-00376` matched the source manifest and passed 187 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Repeat the threshold unchanged on a different recording and compare with learning once on each exact competed window.
