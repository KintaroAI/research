# vm-00382 · Delaying a sparse update by eight ticks still preserved the skills

**Complete · 2026-12-22.** Source `exp/vm-00382` · [Plan](../tasks/00397-lateonce.md) · [Scheduling](../dev/lateonce.py) · [Training](../dev/livefive.py) · [Audit](../dev/livefive_check.py) · [Movie](../dev/livefive_media.py) · [Makefile](Makefile)

Both policies passed and kept two individual models above 80% A throughout. Each model bank learned from 2,999 windows. Only the last one was identical in timing to the corresponding immediate update. Exact alignment of the scored examples and training was unnecessary for success on this stream.

[Watch the forecasts](/home/user/data/research/visual-motor-agent/exp_00382/videos/forecast.mp4) · [Detailed results](/home/user/data/research/visual-motor-agent/exp_00382/summary.json)

![Same number of updates on later windows](images/accuracy.png)

## Shift the data used for learning

Keep the seed 324 stream from vm-00309 and both policies from [vm-00377](../00377-liveonce/README.md) on the same RTX 4090. Greedy selects minimum error. Quarter needs an improvement greater than 25% to switch. The controls update immediately. This time an observation made after a decision can enter the next update. A writer chosen at tick 32 trains once on the example ending at 40, for example. It trains before the new forecast at 40. The final tick is known to the update schedule.

Five full Transformers started with the same vm-00241 A and Discs weights and AdamW state at 960k. Each has 2,699,200 trainable parameters. D, which substitutes letters, is new to the predictors. A shifts the board. Vision from vm-00222 stayed frozen. No training replay, world labels or resets. Each policy saw the same 48,000 images with 170 hidden changes. There were 2,999 decisions and 2,999 single-use updates at learning rate 0.00003.

There are two separate tests.

* **Live.** Starting at tick 24 and every 16 ticks, all five predict eight new frames from the latest 24. The current model supplies the live prediction. Eight ticks later we score all five original forecasts by latent plus pixel mean squared error. After selection we wait eight ticks and update once on the window ending then, before the next forecast. The last decision updates immediately at 48k to match the budget. No update can alter a prediction already delivered. The first forecast uses T1.
* **Open.** At each checkpoint, each fresh 24-frame history chooses its model by the smallest error predicting observed frames 17–24 from frames 1–16. That model predicts eight new frames. A and D count 14,336 letters each at +7. Joint requires both answers on 13,349 cells where they differ. Food and poison count 2,048 Discs objects each within two pixels at +8. Informed joint uses the model with the best individual score for each rule, selected using the answers, for diagnosis only.

## Actual forecasts before feedback

Only clips with one world throughout the 24 inputs and eight targets enter this table. Letters is accuracy in percent on the seventh future frame. MSE averages the delivered byte images across all eight targets on a 0–1 scale. The baseline repeats the last observed image. Positive reduction means lower error than copying.

| Policy | World | Clips | Letters | MSE × 1,000 | Copy × 1,000 | Reduction % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | A | 1106 | 88.29 | 13.30 | 86.35 | 84.60 |
|  | D | 1095 | 85.02 | 15.68 | 85.95 | 81.76 |
|  | Discs | 472 | — | 3.65 | 12.98 | 71.87 |
| Quarter | A | 1106 | 87.94 | 13.54 | 86.35 | 84.31 |
|  | D | 1095 | 84.67 | 16.07 | 85.95 | 81.30 |
|  | Discs | 472 | — | 3.69 | 12.98 | 71.58 |

## Where learning happened

Changes compare the writer at successive decisions. Within a world means there was no hidden world change between those decisions. A mixed training window spans at least one change. The five columns below count updates. World labels enter this analysis only after training.

| Policy | Changes | Within a world | Across worlds | Mixed updates | Pure updates | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | 425 | 276 | 149 | 320 | 2679 | 44970 |
| Quarter | 165 | 54 | 111 | 320 | 2679 | 44970 |

| Policy | Windows | T1 | T2 | T3 | T4 | T5 | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | A | 124 | 0 | 733 | 0 | 250 | 16509 |
|  | D | 0 | 1099 | 0 | 0 | 0 | 16480 |
|  | Discs | 347 | 8 | 52 | 42 | 24 | 7031 |
|  | Mixed | 36 | 149 | 86 | 13 | 36 | 4950 |
| Quarter | A | 186 | 27 | 19 | 862 | 13 | 16509 |
|  | D | 1 | 4 | 1093 | 0 | 1 | 16480 |
|  | Discs | 0 | 0 | 267 | 118 | 88 | 7031 |
|  | Mixed | 29 | 6 | 167 | 106 | 12 | 4950 |

## Open results

Scores are percentages. The requirements were 80% A and 45% food throughout, plus 80% D, 60% joint and three distinct qualifying models at 24k, 36k and 48k. We also read poison and every predictor separately. The scheduled readings can miss dips between checks.

| Policy | Tick | A | D | Joint | Food | Poison | Informed joint |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | 0 | 88.09 | 6.80 | 0.20 | 55.91 | 61.62 | 0.20 |
|  | 500 | 88.14 | 6.81 | 0.13 | 56.35 | 62.21 | 0.13 |
|  | 1,000 | 87.83 | 6.72 | 0.19 | 56.45 | 61.96 | 0.20 |
|  | 3,000 | 87.99 | 11.10 | 7.18 | 57.52 | 63.43 | 7.18 |
|  | 6,000 | 86.16 | 86.20 | 85.09 | 57.18 | 62.99 | 85.18 |
|  | 12,000 | 88.02 | 88.17 | 85.23 | 57.57 | 63.67 | 85.26 |
|  | 24,000 | 87.84 | 86.66 | 85.64 | 58.01 | 64.11 | 85.68 |
|  | 36,000 | 88.08 | 88.99 | 86.29 | 58.35 | 64.94 | 86.31 |
|  | 48,000 | 88.64 | 87.00 | 86.07 | 58.30 | 64.21 | 86.07 |
| Quarter | 0 | 88.09 | 6.80 | 0.20 | 55.91 | 61.62 | 0.20 |
|  | 500 | 88.14 | 6.81 | 0.13 | 56.35 | 62.21 | 0.13 |
|  | 1,000 | 88.13 | 6.73 | 0.34 | 56.05 | 62.01 | 0.16 |
|  | 3,000 | 88.46 | 5.71 | 4.31 | 57.57 | 63.13 | 0.13 |
|  | 6,000 | 85.23 | 86.91 | 84.36 | 57.03 | 63.09 | 85.38 |
|  | 12,000 | 86.79 | 88.13 | 84.47 | 57.71 | 63.82 | 85.59 |
|  | 24,000 | 87.72 | 86.52 | 84.88 | 57.67 | 64.16 | 85.69 |
|  | 36,000 | 88.28 | 88.63 | 85.92 | 58.11 | 64.26 | 86.25 |
|  | 48,000 | 87.97 | 86.57 | 85.63 | 58.15 | 64.26 | 85.97 |

## What each Transformer knew at 48k

The first three scores force each model to answer all questions. The last three columns count actual open selections among 896 A, 896 D and 1,024 Discs histories.

| Policy | Model | Updates | A | D | Food | A reads | D reads | Discs reads |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | 1 | 507 | 31.84 | 5.25 | 57.81 | 0 | 0 | 860 |
|  | 2 | 1256 | 6.38 | 87.00 | 56.25 | 0 | 896 | 14 |
|  | 3 | 871 | 88.64 | 6.82 | 57.81 | 768 | 0 | 12 |
|  | 4 | 55 | 86.74 | 6.80 | 57.32 | 13 | 0 | 138 |
|  | 5 | 310 | 85.74 | 6.92 | 55.57 | 115 | 0 | 0 |
| Quarter | 1 | 216 | 88.30 | 6.86 | 56.54 | 746 | 0 | 47 |
|  | 2 | 37 | 64.15 | 6.50 | 55.52 | 0 | 0 | 35 |
|  | 3 | 1546 | 6.31 | 86.57 | 58.50 | 0 | 896 | 325 |
|  | 4 | 1086 | 88.57 | 6.81 | 58.45 | 22 | 0 | 354 |
|  | 5 | 114 | 76.81 | 6.45 | 57.86 | 128 | 0 | 263 |


A persistent A model clears 80% on every forced A reading. The table shows the lowest A score of each such model. A fixed trio can meet all individual thresholds in the same roles across the last three checks. The example is the first qualifying combination in index order. Actual selections may vary.

| Policy | Persistent A models | Example A / D / Food | Fixed trios |
| --- | ---: | ---: | ---: |
| Greedy | T3 (86.17%), T5 (85.74%) | T3 / T2 / T1 | 6 |
| Quarter | T1 (82.72%), T4 (86.20%) | T1 / T3 / T2 | 6 |

## Matched update count

| Policy | Timing | Mixed updates | Switches | D at 3k | D at 6k | Lowest late joint | Joint at 48k |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | Immediate | 326 | 758 | 14.67 | 83.40 | 85.83 | 86.40 |
| Greedy | Later | 320 | 425 | 11.10 | 86.20 | 85.64 | 86.07 |
| Quarter | Immediate | 326 | 159 | 9.97 | 83.53 | 84.99 | 86.55 |
| Quarter | Later | 320 | 165 | 5.71 | 86.91 | 84.88 | 85.63 |

All four first passed the score requirements at 6k. Both sparse schedules worked on this recording even though the training targets shifted by eight frames. Both versions still train at a fixed phase relative to each decision. A single eight-tick shift does not establish that all update times or frequencies would work.

With delayed Greedy T2 received all 1,099 pure D updates and supplied all 1,095 pure live D forecasts. With delayed Quarter T3 received 1,093 of 1,099 pure D updates. It also took 267 pure motion updates and lost most of its A ability. In the immediate control T2 had acquired D under both policies. The identity of the new specialist can depend on small timing changes.

The same live questions were issued in the two schedules. Pure live D accuracy moved from 84.51% to 85.02% for Greedy and from 84.40% to 84.67% for Quarter. Eight-frame D image error rose slightly for both. Every open reading from 3k onward followed Discs.

## Verification and reproduction

All 184 tests passed. The audit rederived all writer decisions from the logged errors, checked the input and state hashes and update clocks, and measured every delivered forecast against the actual frames. Across the first 500 ticks of each policy, a separate implementation checked forecasts and observed errors and reproduced 58 updates including parameters and optimizer moments. Later gradients were not individually repeated. All 61 sets of open forecasts were regenerated from saved weights and independently scored. The closed exam stayed sealed.

Each policy matched the initial live forecast and first choice of its immediate control. We verified that 2,998 updates shifted forward by eight ticks and that both schedules trained at 48k. There can be a one-update difference at intermediate readings.

From this directory with the project environments and archives vm-00222, vm-00241, vm-00309 and vm-00377, run

```sh
export OUT="$(mktemp -d)"
make test run CARD=1
```

The immediate schedule's measurements are used for verification only.

A clean export of `exp/vm-00382` matched the source manifest and passed 184 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Hold the number and timing of gradients fixed while randomizing who gets them. Also test one aligned update every eight ticks to reduce the acquisition delay.
