# vm-00381 · One update per forecast transferred with a switching margin

**Complete · 2026-12-22.** Source `exp/vm-00381` · [Plan](../tasks/00396-onceagain.md) · [Recording](../dev/onceagain.py) · [Policy](../dev/liveonce.py) · [Audit](../dev/livefive_check.py) · [Movie](../dev/livefive_media.py) · [Makefile](Makefile)

Quarter passed on a second recording, with three individual models keeping A above 86% throughout. Greedy also had a model that retained A. At 24k its reader chose another model for 128 of 896 A questions and fell to 77.19%. The best forced predictor reached 87.90%.

[Watch the forecasts](/home/user/data/research/visual-motor-agent/exp_00381/videos/forecast.mp4) · [Detailed results](/home/user/data/research/visual-motor-agent/exp_00381/summary.json)

![One update per decision on the other unannounced recording](images/accuracy.png)

## Same policy, second recording

Repeat [vm-00377](../00377-liveonce/README.md) unchanged, switching to the seed 321 recording from vm-00306. The full-rate controls on the same movie are [vm-00373](../00373-liveagain/README.md). Both policies ran on an RTX 4090. Greedy chooses the minimum error each time. Quarter requires an improvement greater than 25% to change the writer.

Five full Transformers started with the same vm-00241 A and Discs weights and AdamW state at 960k. Each has 2,699,200 trainable parameters. D, which substitutes letters, is new to the predictors. A shifts the board. Vision from vm-00222 stayed frozen. No training replay, world labels or resets. Each policy saw the same 48,000 images with 174 hidden changes. There were 2,999 decisions and 2,999 single-use updates at learning rate 0.00003.

There are two separate tests.

* **Live.** Starting at tick 24 and every 16 ticks, all five predict eight new frames from the latest 24. The current model supplies the live prediction. Eight ticks later we score all five original forecasts by latent plus pixel mean squared error. The winner trains once on precisely the completed window whose forecast was scored. No further update occurs until the next decision. No update can alter a prediction already delivered. The first forecast uses T1.
* **Open.** At each checkpoint, each fresh 24-frame history chooses its model by the smallest error predicting observed frames 17–24 from frames 1–16. That model predicts eight new frames. A and D count 14,336 letters each at +7. Joint requires both answers on 13,349 cells where they differ. Food and poison count 2,048 Discs objects each within two pixels at +8. Informed joint uses the model with the best individual score for each rule, selected using the answers, for diagnosis only.

## Actual forecasts before feedback

Only clips with one world throughout the 24 inputs and eight targets enter this table. Letters is accuracy in percent on the seventh future frame. MSE averages the delivered byte images across all eight targets on a 0–1 scale. The baseline repeats the last observed image. Positive reduction means lower error than copying.

| Policy | World | Clips | Letters | MSE × 1,000 | Copy × 1,000 | Reduction % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | A | 1106 | 88.33 | 13.37 | 86.71 | 84.58 |
|  | D | 1091 | 85.71 | 15.20 | 86.11 | 82.35 |
|  | Discs | 472 | — | 3.72 | 13.26 | 71.93 |
| Quarter | A | 1106 | 88.05 | 13.69 | 86.71 | 84.22 |
|  | D | 1091 | 84.61 | 15.78 | 86.11 | 81.67 |
|  | Discs | 472 | — | 3.74 | 13.26 | 71.78 |

## Where learning happened

Changes compare the writer at successive decisions. Within a world means there was no hidden world change between those decisions. A mixed training window spans at least one change. The five columns below count updates. World labels enter this analysis only after training.

| Policy | Changes | Within a world | Across worlds | Mixed updates | Pure updates | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | 356 | 209 | 147 | 330 | 2669 | 44970 |
| Quarter | 180 | 63 | 117 | 330 | 2669 | 44970 |

| Policy | Windows | T1 | T2 | T3 | T4 | T5 | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | A | 26 | 7 | 1073 | 0 | 0 | 16512 |
|  | D | 1089 | 2 | 0 | 0 | 0 | 16362 |
|  | Discs | 1 | 13 | 15 | 399 | 44 | 7032 |
|  | Mixed | 166 | 18 | 127 | 9 | 10 | 5064 |
| Quarter | A | 32 | 30 | 23 | 78 | 943 | 16512 |
|  | D | 2 | 1089 | 0 | 0 | 0 | 16362 |
|  | Discs | 0 | 472 | 0 | 0 | 0 | 7032 |
|  | Mixed | 6 | 190 | 4 | 11 | 119 | 5064 |

## Open results

Scores are percentages. The requirements were 80% A and 45% food throughout, plus 80% D, 60% joint and three distinct qualifying models at 24k, 36k and 48k. We also read poison and every predictor separately. The scheduled readings can miss dips between checks.

| Policy | Tick | A | D | Joint | Food | Poison | Informed joint |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | 0 | 88.09 | 6.80 | 0.20 | 55.91 | 61.62 | 0.20 |
|  | 500 | 87.86 | 6.81 | 0.13 | 56.40 | 61.57 | 0.25 |
|  | 1,000 | 87.71 | 6.88 | 1.04 | 56.35 | 61.72 | 1.13 |
|  | 3,000 | 87.74 | 1.51 | 1.06 | 56.40 | 62.70 | 0.19 |
|  | 6,000 | 87.68 | 87.12 | 85.62 | 57.76 | 63.13 | 85.66 |
|  | 12,000 | 88.24 | 88.57 | 86.34 | 57.52 | 63.57 | 86.34 |
|  | 24,000 | 77.19 | 88.87 | 75.56 | 58.06 | 63.96 | 86.29 |
|  | 36,000 | 87.03 | 86.71 | 85.60 | 58.25 | 65.14 | 85.90 |
|  | 48,000 | 88.43 | 89.77 | 86.81 | 58.15 | 65.33 | 86.81 |
| Quarter | 0 | 88.09 | 6.80 | 0.20 | 55.91 | 61.62 | 0.20 |
|  | 500 | 88.05 | 6.80 | 0.12 | 56.45 | 62.01 | 0.19 |
|  | 1,000 | 87.99 | 6.76 | 0.26 | 56.01 | 61.72 | 0.20 |
|  | 3,000 | 87.69 | 1.49 | 0.32 | 56.88 | 61.52 | 0.20 |
|  | 6,000 | 86.56 | 77.72 | 75.64 | 56.74 | 62.65 | 75.77 |
|  | 12,000 | 87.60 | 88.12 | 85.55 | 57.47 | 62.30 | 85.81 |
|  | 24,000 | 87.37 | 88.39 | 86.11 | 57.76 | 63.28 | 86.23 |
|  | 36,000 | 87.89 | 86.87 | 85.92 | 57.13 | 64.45 | 85.92 |
|  | 48,000 | 88.15 | 89.63 | 86.49 | 58.45 | 64.26 | 86.46 |

## What each Transformer knew at 48k

The first three scores force each model to answer all questions. The last three columns count actual open selections among 896 A, 896 D and 1,024 Discs histories.

| Policy | Model | Updates | A | D | Food | A reads | D reads | Discs reads |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | 1 | 1282 | 6.43 | 89.77 | 56.15 | 0 | 896 | 2 |
|  | 2 | 40 | 0.86 | 0.68 | 52.98 | 0 | 0 | 0 |
|  | 3 | 1215 | 88.43 | 6.79 | 55.76 | 896 | 0 | 127 |
|  | 4 | 408 | 0.08 | 0.01 | 59.08 | 0 | 0 | 795 |
|  | 5 | 54 | 11.68 | 3.08 | 51.32 | 0 | 0 | 100 |
| Quarter | 1 | 40 | 43.76 | 5.30 | 55.57 | 0 | 0 | 94 |
|  | 2 | 1781 | 6.45 | 89.63 | 58.69 | 0 | 896 | 798 |
|  | 3 | 27 | 87.35 | 6.74 | 55.81 | 0 | 0 | 23 |
|  | 4 | 89 | 88.16 | 6.84 | 56.20 | 409 | 0 | 28 |
|  | 5 | 1062 | 88.12 | 6.76 | 56.93 | 487 | 0 | 81 |


A persistent A model clears 80% on every forced A reading. The table shows the lowest A score of each such model. A fixed trio can meet all individual thresholds in the same roles across the last three checks. The example is the first qualifying combination in index order. Actual selections may vary.

| Policy | Persistent A models | Example A / D / Food | Fixed trios |
| --- | ---: | ---: | ---: |
| Greedy | T3 (87.34%) | T3 / T1 / T2 | 3 |
| Quarter | T3 (87.35%), T4 (86.36%), T5 (86.87%) | T3 / T2 / T1 | 9 |

## Retention and access differed

* Greedy first passed the four scores at 6k. At 24k T3 scored 87.90% on A and T4 scored 85.11%. The reader split the A questions between T3 and T5, giving the latter 128 histories. T5 alone scored 45.09% over all A questions. The 128 histories sent to T5 were all at display age four. On those 2,048 letters T5 got 513 right and T3 got every one right. This accounts for the full 10.71-point difference. The bank had enough models for every skill at that checkpoint but failed the deployed A requirement. By 48k T3 handled all A questions and T1 all D.
* Quarter passed the score requirements from 12k. T2 learned from 1,089 of 1,091 pure D windows and all 472 pure Discs windows selected for training. It supplied 1,088 pure D forecasts. At 48k it scored 89.63% D and 58.69% food. Three other models kept A throughout. T3 had just 27 updates while T5 had 1,062. This is compatible with retention by both lightly and more heavily trained models.

## Acquisition cost

At 3k both policies were near 1.5% on D. At 6k Greedy had reached 87.12% while Quarter still scored 77.72%. By 12k both were above 88%. Under full-rate learning on this recording Greedy had met all scheduled requirements and Quarter had missed some. Sparse learning reversed that ranking. Live D accuracy on pure clips fell from 88.47% to 85.71% for Greedy and from 87.65% to 84.61% for Quarter. Fewer gradients cost some early adaptability.

On seed 324 both sparse policies had passed the complete test. Quarter thus passed on both recordings with the same 2,999 updates per stream. Greedy changed writers 356 times here versus 758 there. Its D specialist also changed from T2 to T1. Both recordings start from the same checkpoint, share the same generator and use the same open probes. Checks from 3k onward all follow a Discs visit.

## Verification and reproduction

All 183 tests passed. The audit rederived all writer decisions from the logged errors, checked the input and state hashes and update clocks, and measured every delivered forecast against the actual frames. Across the first 500 ticks of each policy, a separate implementation checked forecasts and observed errors and reproduced 60 updates including parameters and optimizer moments. Later gradients were not individually repeated. All 62 sets of open forecasts were regenerated from saved weights and independently scored. The closed exam stayed sealed.

The first delivered clip and first update matched the corresponding dense controls. At tick 33 the sparse arms skipped the next update.

From this directory with the project environments and archives vm-00222, vm-00241, vm-00306 and vm-00373, run

```sh
export OUT="$(mktemp -d)"
make test run CARD=1
```

The control is used only for the prefix verification.

A clean export of `exp/vm-00381` matched the source manifest and passed 183 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Check the same sparse rule on seed 395 and contrast it with the seven-tick pause. Test whether scoring every eight frames helps early D learning.
