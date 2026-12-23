# vm-00385 · Consecutive eight-frame forecasts improved early D prediction on one recording

**Complete · 2026-12-22.** Source `exp/vm-00385` · [Plan](../tasks/00400-strideeight.md) · [Schedule](../dev/strideeight.py) · [Policy](../dev/liveonce.py) · [Training](../dev/livefive.py) · [Audit](../dev/livefive_check.py) · [Movie](../dev/livefive_media.py) · [Makefile](Makefile)

Both policies passed. On exactly the live questions from the 16-tick schedule, D accuracy rose from 84.51% to 86.84% for Greedy and from 84.40% to 86.92% for Quarter. At 3k both were better on open D as well. Both first cleared the accuracy floors at the 6k reading.

[Watch the forecasts](/home/user/data/research/visual-motor-agent/exp_00385/videos/forecast.mp4) · [Detailed results](/home/user/data/research/visual-motor-agent/exp_00385/summary.json)

![Competition and one update every eight ticks with non-overlapping targets](images/accuracy.png)

## Train on every target frame once

Change the 16-tick interval of [vm-00377](../00377-liveonce/README.md) to eight ticks on the same RTX 4090 and the same vm-00309 recording, seed 324. Greedy chooses the smallest error. Quarter needs a reduction greater than 25% for a change. Forecasts now cover every frame after tick 24 exactly once as a target. Inputs can still overlap. At a decision the previous forecast is scored, the chosen model trains, and only then do we issue the next forecast if one remains.

Five full Transformers started with the same vm-00241 A and Discs weights and AdamW state at 960k. Each has 2,699,200 trainable parameters. D, which substitutes letters, is new to the predictors. A shifts the board. Vision from vm-00222 stayed frozen. No training replay, world labels or resets. Each policy saw the same 48,000 images with 170 hidden changes. There were 5,997 decisions and 5,997 single-use updates at learning rate 0.00003.

There are two separate tests.

* **Live.** Starting at tick 24 and every eight ticks, all five predict eight new frames from the latest 24. The current model supplies the live prediction. Eight ticks later we score all five original forecasts by latent plus pixel mean squared error. The winner trains once on precisely the completed window whose forecast was scored. No further update occurs until the next decision. No update can alter a prediction already delivered. The first forecast uses T1.
* **Open.** At each checkpoint, each fresh 24-frame history chooses its model by the smallest error predicting observed frames 17–24 from frames 1–16. That model predicts eight new frames. A and D count 14,336 letters each at +7. Joint requires both answers on 13,349 cells where they differ. Food and poison count 2,048 Discs objects each within two pixels at +8. Informed joint uses the model with the best individual score for each rule, selected using the answers, for diagnosis only.

## Actual forecasts before feedback

Only clips with one world throughout the 24 inputs and eight targets enter this table. Letters is accuracy in percent on the seventh future frame. MSE averages the delivered byte images across all eight targets on a 0–1 scale. The baseline repeats the last observed image. Positive reduction means lower error than copying.

| Policy | World | Clips | Letters | MSE × 1,000 | Copy × 1,000 | Reduction % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | A | 2213 | 88.79 | 12.98 | 86.51 | 84.99 |
|  | D | 2194 | 86.95 | 13.90 | 86.06 | 83.85 |
|  | Discs | 944 | — | 3.65 | 13.00 | 71.96 |
| Quarter | A | 2213 | 88.64 | 13.00 | 86.51 | 84.97 |
|  | D | 2194 | 87.04 | 13.87 | 86.06 | 83.88 |
|  | Discs | 944 | — | 3.53 | 13.00 | 72.87 |

## Where learning happened

Changes compare the writer at successive decisions. Within a world means there was no hidden world change between those decisions. A mixed training window spans at least one change. The five columns below count updates. World labels enter this analysis only after training.

| Policy | Changes | Within a world | Across worlds | Mixed updates | Pure updates | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | 750 | 620 | 130 | 646 | 5351 | 41972 |
| Quarter | 228 | 142 | 86 | 646 | 5351 | 41972 |

| Policy | Windows | T1 | T2 | T3 | T4 | T5 | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | A | 287 | 0 | 34 | 1892 | 0 | 15403 |
|  | D | 0 | 2194 | 0 | 0 | 0 | 15385 |
|  | Discs | 701 | 0 | 38 | 178 | 27 | 6560 |
|  | Mixed | 81 | 318 | 6 | 207 | 34 | 4624 |
| Quarter | A | 66 | 138 | 53 | 1652 | 304 | 15403 |
|  | D | 2194 | 0 | 0 | 0 | 0 | 15385 |
|  | Discs | 0 | 0 | 944 | 0 | 0 | 6560 |
|  | Mixed | 313 | 27 | 79 | 177 | 50 | 4624 |

## Open results

Scores are percentages. The requirements were 80% A and 45% food throughout, plus 80% D, 60% joint and three distinct qualifying models at 24k, 36k and 48k. We also read poison and every predictor separately. The scheduled readings can miss dips between checks.

| Policy | Tick | A | D | Joint | Food | Poison | Informed joint |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | 0 | 88.09 | 6.80 | 0.20 | 55.91 | 61.62 | 0.20 |
|  | 500 | 87.70 | 6.80 | 0.13 | 56.40 | 61.96 | 0.20 |
|  | 1,000 | 87.73 | 6.18 | 3.52 | 56.05 | 62.21 | 0.16 |
|  | 3,000 | 88.71 | 33.04 | 31.36 | 57.62 | 63.09 | 31.37 |
|  | 6,000 | 87.95 | 87.73 | 85.91 | 56.79 | 62.99 | 85.99 |
|  | 12,000 | 87.66 | 87.91 | 86.03 | 56.84 | 62.70 | 86.03 |
|  | 24,000 | 86.05 | 86.76 | 85.71 | 57.71 | 64.65 | 86.12 |
|  | 36,000 | 85.80 | 88.19 | 85.68 | 57.52 | 65.09 | 86.32 |
|  | 48,000 | 87.15 | 89.63 | 85.62 | 56.59 | 65.72 | 86.53 |
| Quarter | 0 | 88.09 | 6.80 | 0.20 | 55.91 | 61.62 | 0.20 |
|  | 500 | 87.70 | 6.80 | 0.13 | 56.40 | 61.96 | 0.20 |
|  | 1,000 | 80.98 | 6.07 | 2.58 | 55.91 | 61.91 | 0.20 |
|  | 3,000 | 86.87 | 27.52 | 24.42 | 58.25 | 63.67 | 24.56 |
|  | 6,000 | 86.12 | 88.16 | 85.77 | 58.74 | 64.75 | 86.22 |
|  | 12,000 | 87.92 | 89.33 | 86.32 | 58.89 | 64.45 | 86.42 |
|  | 24,000 | 87.25 | 86.82 | 85.87 | 60.16 | 66.02 | 86.03 |
|  | 36,000 | 88.34 | 88.36 | 86.31 | 59.42 | 66.11 | 86.31 |
|  | 48,000 | 88.94 | 89.29 | 86.72 | 59.38 | 66.70 | 86.72 |

## What each Transformer knew at 48k

The first three scores force each model to answer all questions. The last three columns count actual open selections among 896 A, 896 D and 1,024 Discs histories.

| Policy | Model | Updates | A | D | Food | A reads | D reads | Discs reads |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | 1 | 1069 | 0.00 | 0.00 | 59.18 | 0 | 0 | 674 |
|  | 2 | 2512 | 6.56 | 89.63 | 55.66 | 0 | 896 | 0 |
|  | 3 | 78 | 44.56 | 6.58 | 55.62 | 10 | 0 | 131 |
|  | 4 | 2277 | 88.07 | 6.72 | 49.12 | 766 | 0 | 219 |
|  | 5 | 61 | 73.91 | 6.73 | 12.30 | 120 | 0 | 0 |
| Quarter | 1 | 2573 | 6.49 | 89.29 | 55.52 | 0 | 896 | 0 |
|  | 2 | 165 | 87.61 | 6.81 | 56.05 | 0 | 0 | 23 |
|  | 3 | 1076 | 73.84 | 6.49 | 59.86 | 0 | 0 | 823 |
|  | 4 | 1829 | 88.25 | 6.72 | 56.98 | 460 | 0 | 106 |
|  | 5 | 354 | 88.94 | 6.83 | 56.93 | 436 | 0 | 72 |


A persistent A model clears 80% on every forced A reading. The table shows the lowest A score of each such model. A fixed trio can meet all individual thresholds in the same roles across the last three checks. The example is the first qualifying combination in index order. Actual selections may vary.

| Policy | Persistent A models | Example A / D / Food | Fixed trios |
| --- | ---: | ---: | ---: |
| Greedy | T4 (87.25%) | T4 / T2 / T1 | 2 |
| Quarter | T2 (86.87%), T4 (86.04%), T5 (87.25%) | T2 / T1 / T3 | 9 |

## Did the extra decisions help?

The full live table includes twice as many questions apart from the endpoints. Here we compare only the matching 2,999 forecast times, with the same 1,106 pure A, 1,095 pure D and 472 pure Discs clips under each schedule. Errors are MSE × 1,000.

| Policy | Interval | Live A | Live D | Error A | Error D | Error Discs | Open D at 3k | Open D at 6k |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | 16 | 88.08 | 84.51 | 13.478 | 15.425 | 3.731 | 14.67 | 83.40 |
| Greedy | 8 | 88.62 | 86.84 | 12.991 | 13.933 | 3.622 | 33.04 | 87.73 |
| Quarter | 16 | 87.79 | 84.40 | 13.330 | 15.609 | 3.703 | 9.97 | 83.53 |
| Quarter | 8 | 88.46 | 86.92 | 13.025 | 13.887 | 3.521 | 27.52 | 88.16 |

All six matched errors fell. The cost is 5,997 gradients and sets of five forecasts compared with 2,999. As a fraction of opportunities, Greedy changed writers 12.51% of the time here compared with 25.28% before. Quarter changed 3.80% versus 5.30%. All counts exclude the first decision from the denominator.

Greedy gave every pure D update to T2. T4 held A throughout. T1 lost A and scored zero on both letter tests from 24k onward. T5 lost food. Quarter gave every pure D update to T1 and all pure motion updates to T3. It retained A on T2, T4 and T5, with 1,652 of 2,213 pure A updates on T4. T1 had been the opening A learner and finished at only 6.49% A. Quarter dipped to 80.98% deployed A at 1k. This small margin of safety matters for other recordings.

Checks from 3k onward followed motion. This is a single recording. The change increases update frequency and the number of opportunities to choose a different writer together. We cannot attribute the gain to either alone.

## Verification and reproduction

All 183 tests passed. The audit rederived all writer decisions from the logged errors, checked the input and state hashes and update clocks, and measured every delivered forecast against the actual frames. Across the first 500 ticks of each policy, a separate implementation checked forecasts and observed errors and reproduced 118 updates including parameters and optimizer moments. Later gradients were not individually repeated. All 65 sets of open forecasts were regenerated from saved weights and independently scored. The closed exam stayed sealed.

Both arms matched their controls on the first delivered clip, choice and update losses. The extra update was at tick 40. All selected forecast losses equaled the training losses on those windows. The matching-time results are in shared.json.

From this directory with the project environments and archives vm-00222, vm-00241, vm-00309 and vm-00377, run

```sh
export OUT="$(mktemp -d)"
make test run CARD=1
```

The controls supply the initial check. The matching-time table uses the original scores plus the measured subset from this study.

A clean export of `exp/vm-00385` matched the source manifest and passed 183 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Repeat the shorter interval on the other two streams and check a longer uninterrupted run. Track the weakest A score as well as the new skill.
