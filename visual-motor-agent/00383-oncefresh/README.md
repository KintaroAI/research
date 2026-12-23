# vm-00383 · One update per decision and a switching margin passed all three streams

**Complete · 2026-12-22.** Source `exp/vm-00383` · [Plan](../tasks/00398-oncefresh.md) · [Recording](../dev/oncefresh.py) · [Learning](../dev/liveonce.py) · [Audit](../dev/livefive_check.py) · [Movie](../dev/livefive_media.py) · [Makefile](Makefile)

With sparse Quarter on all three recordings the same model indices separated the new letter rule from the old one. T2 took over 99% of pure D updates. T3, T4 and T5 each stayed at or above 80% A on every reading. This pattern emerged under the 25% switching margin with 2,999 updates. No model had a reserved role.

[Watch the forecasts](/home/user/data/research/visual-motor-agent/exp_00383/videos/forecast.mp4) · [Detailed results](/home/user/data/research/visual-motor-agent/exp_00383/summary.json)

![Sparse learning, switching and individual retention on the third recording](images/accuracy.png)

## Keep the procedure unchanged

Use the seed 395 movie from [vm-00380](../00380-freshfive/README.md), with the same two policies as [vm-00377](../00377-liveonce/README.md) and [vm-00381](../00381-onceagain/README.md). The first tests used seeds 324 and 321. The movie and experiment plan were fixed before measuring performance on 395. Greedy takes minimum error each time. Quarter requires an improvement greater than 25% to switch. Both ran on the same RTX 4090.

Five full Transformers started with the same vm-00241 A and Discs weights and AdamW state at 960k. Each has 2,699,200 trainable parameters. D, which substitutes letters, is new to the predictors. A shifts the board. Vision from vm-00222 stayed frozen. No training replay, world labels or resets. Each policy saw the same 48,000 images with 170 hidden changes. There were 2,999 decisions and 2,999 single-use updates at learning rate 0.00003.

There are two separate tests.

* **Live.** Starting at tick 24 and every 16 ticks, all five predict eight new frames from the latest 24. The current model supplies the live prediction. Eight ticks later we score all five original forecasts by latent plus pixel mean squared error. The winner trains once on precisely the completed window whose forecast was scored. No further update occurs until the next decision. No update can alter a prediction already delivered. The first forecast uses T1.
* **Open.** At each checkpoint, each fresh 24-frame history chooses its model by the smallest error predicting observed frames 17–24 from frames 1–16. That model predicts eight new frames. A and D count 14,336 letters each at +7. Joint requires both answers on 13,349 cells where they differ. Food and poison count 2,048 Discs objects each within two pixels at +8. Informed joint uses the model with the best individual score for each rule, selected using the answers, for diagnosis only.

## Actual forecasts before feedback

Only clips with one world throughout the 24 inputs and eight targets enter this table. Letters is accuracy in percent on the seventh future frame. MSE averages the delivered byte images across all eight targets on a 0–1 scale. The baseline repeats the last observed image. Positive reduction means lower error than copying.

| Policy | World | Clips | Letters | MSE × 1,000 | Copy × 1,000 | Reduction % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | A | 1112 | 88.94 | 13.97 | 85.94 | 83.74 |
|  | D | 1095 | 85.37 | 15.31 | 86.24 | 82.24 |
|  | Discs | 472 | — | 4.23 | 13.19 | 67.96 |
| Quarter | A | 1112 | 88.24 | 13.23 | 85.94 | 84.61 |
|  | D | 1095 | 84.91 | 15.56 | 86.24 | 81.95 |
|  | Discs | 472 | — | 4.22 | 13.19 | 67.99 |

## Where learning happened

Changes compare the writer at successive decisions. Within a world means there was no hidden world change between those decisions. A mixed training window spans at least one change. The five columns below count updates. World labels enter this analysis only after training.

| Policy | Changes | Within a world | Across worlds | Mixed updates | Pure updates | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | 666 | 516 | 150 | 320 | 2679 | 44970 |
| Quarter | 158 | 43 | 115 | 320 | 2679 | 44970 |

| Policy | Windows | T1 | T2 | T3 | T4 | T5 | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | A | 967 | 0 | 145 | 0 | 0 | 16648 |
|  | D | 0 | 1095 | 0 | 0 | 0 | 16397 |
|  | Discs | 20 | 2 | 351 | 87 | 12 | 7032 |
|  | Mixed | 119 | 155 | 29 | 11 | 6 | 4893 |
| Quarter | A | 22 | 22 | 233 | 815 | 20 | 16648 |
|  | D | 4 | 1091 | 0 | 0 | 0 | 16397 |
|  | Discs | 0 | 323 | 149 | 0 | 0 | 7032 |
|  | Mixed | 7 | 173 | 43 | 95 | 2 | 4893 |

## Open results

Scores are percentages. The requirements were 80% A and 45% food throughout, plus 80% D, 60% joint and three distinct qualifying models at 24k, 36k and 48k. We also read poison and every predictor separately. The scheduled readings can miss dips between checks.

| Policy | Tick | A | D | Joint | Food | Poison | Informed joint |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | 0 | 88.09 | 6.80 | 0.20 | 55.91 | 61.62 | 0.20 |
|  | 500 | 88.03 | 6.56 | 0.43 | 56.84 | 61.96 | 0.18 |
|  | 1,000 | 87.93 | 4.21 | 2.96 | 56.01 | 62.35 | 0.20 |
|  | 3,000 | 87.34 | 10.52 | 7.21 | 57.13 | 63.43 | 7.23 |
|  | 6,000 | 87.73 | 86.52 | 84.64 | 57.03 | 63.13 | 84.70 |
|  | 12,000 | 81.73 | 87.48 | 79.75 | 56.30 | 62.01 | 85.95 |
|  | 24,000 | 85.13 | 89.15 | 83.67 | 56.59 | 62.16 | 86.54 |
|  | 36,000 | 86.60 | 88.71 | 85.99 | 56.93 | 62.30 | 86.66 |
|  | 48,000 | 88.02 | 87.71 | 86.20 | 57.57 | 64.60 | 86.31 |
| Quarter | 0 | 88.09 | 6.80 | 0.20 | 55.91 | 61.62 | 0.20 |
|  | 500 | 87.96 | 6.65 | 0.46 | 55.57 | 61.91 | 0.19 |
|  | 1,000 | 88.02 | 6.84 | 1.03 | 55.91 | 62.16 | 1.04 |
|  | 3,000 | 87.27 | 7.44 | 5.94 | 56.49 | 62.30 | 5.90 |
|  | 6,000 | 85.97 | 75.33 | 71.55 | 56.54 | 61.96 | 73.32 |
|  | 12,000 | 84.14 | 86.87 | 81.79 | 56.74 | 63.23 | 85.71 |
|  | 24,000 | 83.49 | 89.29 | 82.42 | 57.18 | 64.01 | 86.34 |
|  | 36,000 | 80.76 | 89.22 | 79.28 | 58.15 | 63.72 | 86.35 |
|  | 48,000 | 84.59 | 88.04 | 82.92 | 58.15 | 63.48 | 86.27 |

## What each Transformer knew at 48k

The first three scores force each model to answer all questions. The last three columns count actual open selections among 896 A, 896 D and 1,024 Discs histories.

| Policy | Model | Updates | A | D | Food | A reads | D reads | Discs reads |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | 1 | 1106 | 88.53 | 6.66 | 7.52 | 628 | 0 | 0 |
|  | 2 | 1252 | 6.52 | 87.71 | 56.05 | 0 | 896 | 2 |
|  | 3 | 525 | 84.49 | 6.72 | 58.79 | 140 | 0 | 855 |
|  | 4 | 98 | 86.26 | 6.46 | 48.05 | 128 | 0 | 154 |
|  | 5 | 18 | 47.87 | 3.77 | 55.86 | 0 | 0 | 13 |
| Quarter | 1 | 33 | 27.60 | 5.35 | 55.32 | 47 | 0 | 53 |
|  | 2 | 1609 | 6.55 | 88.04 | 58.64 | 0 | 896 | 174 |
|  | 3 | 425 | 85.41 | 6.34 | 57.86 | 0 | 0 | 730 |
|  | 4 | 910 | 87.98 | 6.68 | 57.03 | 500 | 0 | 59 |
|  | 5 | 22 | 87.66 | 6.79 | 56.25 | 349 | 0 | 8 |


The 320 live forecasts that spanned at least one change were harder. With the same eight-frame MSE scaled by 1,000, Greedy scored 57.23 and Quarter 55.97 against 80.06 for copying. Those reductions of 28.51% and 30.09% use the delivered byte predictions from live.npy, selecting every 32-frame window at the issue cadence whose offline labels were not constant.

A persistent A model clears 80% on every forced A reading. The table shows the lowest A score of each such model. A fixed trio can meet all individual thresholds in the same roles across the last three checks. The example is the first qualifying combination in index order. Actual selections may vary.

| Policy | Persistent A models | Example A / D / Food | Fixed trios |
| --- | ---: | ---: | ---: |
| Greedy | T1 (87.42%), T3 (84.49%) | T1 / T2 / T3 | 5 |
| Quarter | T3 (81.57%), T4 (87.36%), T5 (87.66%) | T3 / T2 / T1 | 9 |

## Did the old knowledge survive?

Greedy passed all requirements on this stream and first cleared the accuracy floors together at 6k. T1 and T3 kept A throughout. T1 itself lost food, falling to 7.52% at 48k. T2 got all 1,095 pure D updates. On the other two recordings Greedy passed seed 324 and failed seed 321 because its reader chose poorly for A at 24k.

Quarter first passed the scores at 12k. At 36k the open reader gave 115 A questions to T1, whose standalone score was just 34.18%. T4 alone was at 87.90% and T5 at 87.66%. All 115 histories were at display age four, also the weak point for Greedy on seed 321. T1 answered 44.40% of these letters correctly. T4 scored 100% on those same cells. The deployed 80.76% A cleared the floor by less than a point. At 48k T2 scored 88.04% D, 58.64% food and only 6.55% A. This model specialized at the cost of its own A skill. Other models kept A.

### Same sparse Quarter rule across recordings

| Movie | First four scores together | Lowest A | Lowest late joint | Pure D updates to T2 | Changes | Persistent A models |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 324 | 6k | 87.70 | 84.99 | 1,093 of 1,095 | 159 | T3, T4, T5 |
| 321 | 12k | 86.56 | 85.92 | 1,089 of 1,091 | 180 | T3, T4, T5 |
| 395 | 12k | 80.76 | 79.28 | 1,091 of 1,095 | 158 | T3, T4, T5 |

The same switching margin without skipped updates failed at least one requirement in each movie. The seven-tick pause after a loss above 0.10 also passed all three movies but kept no single A model above 80% throughout the first. On 395 the pause gave 87.45% live D accuracy on pure clips versus 84.91% with sparse Quarter. The sparse schedule cleared 80% D at an open reading earlier here, 12k against 24k. These are different measures of acquisition.

The five copies share the same starting checkpoint, and ties favor lower indices. All streams begin with A. These choices can influence which model specializes. The recordings use one generator and the same open questions. The checkpoints starting at 3k all follow motion. This evidence supports further tests under different starting orders, more than three rules and longer absences.

## Verification and reproduction

All 186 tests passed. The audit rederived all writer decisions from the logged errors, checked the input and state hashes and update clocks, and measured every delivered forecast against the actual frames. Across the first 500 ticks of each policy, a separate implementation checked forecasts and observed errors and reproduced 60 updates including parameters and optimizer moments. Later gradients were not individually repeated. All 60 sets of open forecasts were regenerated from saved weights and independently scored. The closed exam stayed sealed.

Only Quarter has a matching full-rate control on this movie. The first clip, choice and update matched it. Tick 33 was the first omitted update.

From this directory with the project environments and archives vm-00222, vm-00241 and vm-00380, run

```sh
export OUT="$(mktemp -d)"
make test run CARD=1
```

Use the stream subdirectory from vm-00380. Its recording generator also verifies the input bytes.

A clean export of `exp/vm-00383` matched the source manifest and passed 186 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Compare this update budget with random writers. Probe why the reader sometimes overlooks an accurate specialist at particular display ages.
