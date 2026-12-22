# vm-00373 · A stable three-model assignment emerges on a second recording

**Complete · 2026-12-22.** Source `exp/vm-00373` · [Plan](../tasks/00388-liveagain.md) · [Movie selection](../dev/liveagain.py) · [Training](../dev/livefive.py) · [Scoring](../dev/five_eval.py) · [Audit](../dev/livefive_check.py) · [Movie](../dev/livefive_media.py) · [Makefile](Makefile)

Greedy passed all scheduled requirements on this recording. From tick 26,501 to the end, every training window wholly inside one world went to the same three models. T1 took D, T2 took Discs and T3 took A. Quarter ended with slightly higher joint accuracy but failed earlier readings. Neither policy passed on both recordings.

[Watch actual forecasts and writer changes](/home/user/data/research/visual-motor-agent/exp_00373/videos/forecast.mp4) · [Detailed results](/home/user/data/research/visual-motor-agent/exp_00373/summary.json)

![Performance, writer changes and three-model specialization on seed 321](images/accuracy.png)

## Which part transferred?

We kept [vm-00372](../00372-livefive/README.md) unchanged except for the movie. We used the [vm-00306 recording](../00306-unbroken/README.md), seed 321. This gives different boards, switch times and motion. The models share initial weights and open evaluation histories with the other recording. Both policies ran on the RTX 4090. Greedy selects the lowest error at each decision. Quarter keeps the writer unless a challenger reduces error by more than 25%.

Five full Transformers started with the same vm-00241 A and Discs weights and AdamW state at 960k. Each has 2,699,200 trainable parameters. D, which substitutes letters, is new to the predictors. A shifts the board. Vision from vm-00222 stayed frozen. No training replay, world labels or resets. Each policy saw the same 48,000 images with 174 hidden changes. Every completed 32-frame window was eligible once at learning rate 0.00003.

There are two separate tests.

* **Live.** Starting at tick 24 and every 16 ticks, all five predict eight new frames from the latest 24. The current model supplies the live prediction. Eight ticks later we score all five original forecasts by latent plus pixel mean squared error. The winner under the policy can train on the just-finished window and the following 15. No update can alter a prediction already delivered. The first forecast uses T1.
* **Open.** At each checkpoint, each fresh 24-frame history chooses its model by the smallest error predicting observed frames 17–24 from frames 1–16. That model predicts eight new frames. A and D count 14,336 letters each at +7. Joint requires both answers on 13,349 cells where they differ. Food and poison count 2,048 Discs objects each within two pixels at +8. Informed joint uses the model with the best individual score for each rule, selected using the answers, for diagnosis only.

## Actual forecasts before feedback

Only clips with one world throughout the 24 inputs and eight targets enter this table. Letters is accuracy in percent on the seventh future frame. MSE averages the delivered byte images across all eight targets on a 0–1 scale. The baseline repeats the last observed image. Positive reduction means lower error than copying.

| Policy | World | Clips | Letters | MSE × 1,000 | Copy × 1,000 | Reduction % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | A | 1106 | 89.05 | 12.95 | 86.71 | 85.07 |
|  | D | 1091 | 88.47 | 12.78 | 86.11 | 85.16 |
|  | Discs | 472 | — | 3.79 | 13.26 | 71.44 |
| Quarter | A | 1106 | 87.52 | 13.76 | 86.71 | 84.13 |
|  | D | 1091 | 87.65 | 13.60 | 86.11 | 84.21 |
|  | Discs | 472 | — | 3.83 | 13.26 | 71.09 |

## Where learning happened

Changes compare the writer at successive decisions. Within a world means there was no hidden world change between those decisions. A mixed training window spans at least one change. The five columns below count updates. World labels enter this analysis only after training.

| Policy | Changes | Within a world | Across worlds | Mixed updates | Pure updates | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | 252 | 100 | 152 | 5394 | 42575 | 0 |
| Quarter | 164 | 38 | 126 | 5394 | 42575 | 0 |

| Policy | Windows | T1 | T2 | T3 | T4 | T5 | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | A | 484 | 768 | 7590 | 4306 | 4470 | 0 |
|  | D | 17453 | 0 | 0 | 0 | 0 | 0 |
|  | Discs | 593 | 4333 | 2136 | 129 | 313 | 0 |
|  | Mixed | 2478 | 372 | 1234 | 637 | 673 | 0 |
| Quarter | A | 500 | 9078 | 3850 | 3925 | 265 | 0 |
|  | D | 3972 | 6476 | 0 | 5090 | 1915 | 0 |
|  | Discs | 469 | 469 | 2806 | 473 | 3287 | 0 |
|  | Mixed | 547 | 2313 | 656 | 1488 | 390 | 0 |

## Open results

Scores are percentages. The requirements were 80% A and 45% food throughout, plus 80% D, 60% joint and three distinct qualifying models at 24k, 36k and 48k. We also read poison and every predictor separately. The scheduled readings can miss dips between checks.

| Policy | Tick | A | D | Joint | Food | Poison | Informed joint |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | 0 | 88.09 | 6.80 | 0.20 | 55.91 | 61.62 | 0.20 |
|  | 500 | 88.44 | 6.82 | 0.13 | 56.84 | 62.35 | 0.09 |
|  | 1,000 | 88.45 | 52.41 | 51.89 | 56.74 | 62.45 | 51.90 |
|  | 3,000 | 87.47 | 58.36 | 56.66 | 53.81 | 61.43 | 57.20 |
|  | 6,000 | 82.32 | 86.77 | 81.31 | 51.76 | 60.79 | 81.69 |
|  | 12,000 | 83.50 | 87.72 | 83.00 | 55.47 | 60.74 | 83.00 |
|  | 24,000 | 85.93 | 82.51 | 77.73 | 55.52 | 63.82 | 77.73 |
|  | 36,000 | 84.57 | 86.89 | 83.23 | 56.54 | 64.89 | 83.23 |
|  | 48,000 | 86.23 | 87.22 | 84.49 | 55.86 | 62.99 | 84.49 |
| Quarter | 0 | 88.09 | 6.80 | 0.20 | 55.91 | 61.62 | 0.20 |
|  | 500 | 87.60 | 6.82 | 0.10 | 57.03 | 62.50 | 0.21 |
|  | 1,000 | 87.58 | 52.55 | 52.09 | 56.79 | 62.50 | 52.04 |
|  | 3,000 | 85.48 | 14.64 | 13.55 | 54.49 | 63.18 | 13.55 |
|  | 6,000 | 79.37 | 87.71 | 78.13 | 54.79 | 62.16 | 84.85 |
|  | 12,000 | 83.75 | 87.07 | 83.03 | 54.39 | 61.67 | 83.12 |
|  | 24,000 | 84.90 | 75.98 | 69.59 | 56.84 | 63.72 | 69.59 |
|  | 36,000 | 76.96 | 86.61 | 75.20 | 56.01 | 63.62 | 75.20 |
|  | 48,000 | 86.56 | 87.19 | 85.15 | 54.25 | 63.82 | 85.15 |

## What each Transformer knew at 48k

The first three scores force each model to answer all questions. The last three columns count actual open selections among 896 A, 896 D and 1,024 Discs histories.

| Policy | Model | Updates | A | D | Food | A reads | D reads | Discs reads |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | 1 | 21008 | 6.32 | 87.22 | 42.82 | 0 | 896 | 0 |
|  | 2 | 5473 | 3.22 | 0.99 | 55.86 | 0 | 0 | 1023 |
|  | 3 | 10960 | 86.23 | 7.69 | 53.96 | 896 | 0 | 1 |
|  | 4 | 5072 | 0.00 | 0.00 | 7.03 | 0 | 0 | 0 |
|  | 5 | 5456 | 0.00 | 0.00 | 51.27 | 0 | 0 | 0 |
| Quarter | 1 | 5488 | 1.21 | 1.17 | 41.70 | 0 | 0 | 0 |
|  | 2 | 18336 | 6.76 | 87.19 | 40.58 | 0 | 896 | 0 |
|  | 3 | 7312 | 86.56 | 7.30 | 52.54 | 896 | 0 | 0 |
|  | 4 | 10976 | 0.00 | 0.00 | 17.33 | 0 | 0 | 0 |
|  | 5 | 5857 | 0.00 | 0.00 | 54.25 | 0 | 0 | 1024 |

## Specialization depends on the recording

**Greedy** first cleared all four scores at 6,000. T1 took all 17,453 pure D updates and issued all 1,091 pure D live forecasts. It also took 484 pure A, 593 pure Discs and 2,478 mixed updates. At every open check from 1,000 ticks onward it served all 896 D histories. It lost A in the process, falling from 87.42% at 500 to 5.26% at 1,000.

D was stable while A moved between models. At 12,000, T4 supplied every A answer, at 24,000 T5 did, then T3 at 36,000 and 48,000. T3 itself had fallen to 12.07% A at 12,000. Three different models met the late A, D and food requirements at each check. The same triple could not cover the whole interval. The final 12,000 ticks included 4,273 pure D updates to T1, 1,876 pure Discs to T2 and 4,487 pure A to T3. Other models could still receive mixed windows. At the end T3 scored 86.23% A and 53.96% food.

**Quarter** first cleared the scores at 12,000. At 6,000 T3 could score 85.98% A alone but actual A accuracy was 79.37%. This loss was partly in access. At 24,000 D was 75.98% and at 36,000 A was 76.96%. At each of those checks the best individual model also failed that floor. T2 changed from 84.90% A and 8.01% D to 6.69% A and 86.61% D across those two readings. At 48,000 three different models supplied all A, D and Discs answers respectively.

On seed 324 Greedy distributed pure D over three writers and ended at 69.58% A. Quarter's 164 handoffs here matched its count there exactly, yet D and A failed at different times. Neither switch count nor final accuracy establishes retention. Only one of the four policy and recording combinations satisfied the full test.

## Limits and reproduction

Each reading from tick 3,000 onward followed a 500-tick motion segment. The pure clip scores exclude mixed histories, and adapting to recurring rules on the same board can give high live accuracy despite poor generalization to other boards. We have two recordings and one pretrained starting point.

All 180 tests passed. The audit rederived all writer decisions from the logged errors, checked the input and state hashes and update clocks, and measured every delivered forecast against the actual frames. Across the first 500 ticks of each policy, a separate implementation checked forecasts and observed errors and reproduced 938 updates including parameters and optimizer moments. Later gradients were not individually repeated. All 65 sets of open forecasts were regenerated from saved weights and independently scored. The closed exam stayed sealed.

From this directory with the project environments and archives vm-00222, vm-00241 and vm-00306, run

```sh
export OUT="$(mktemp -d)"
make test run CARD=1
```

The open reader and live incumbent are measured separately. The only source file used by the learner from vm-00306 is frames.npy.

A clean export of `exp/vm-00373` matched the source manifest and passed 180 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Test protection against gradients near a transition while leaving forecasts and causal routing active. Verify any promising change on both recordings.
