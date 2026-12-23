# vm-00379 · A loss-triggered pause and switching margin worked on both recordings

**Complete · 2026-12-22.** Source `exp/vm-00379` · [Plan](../tasks/00394-coolagain.md) · [Recording](../dev/coolagain.py) · [Learning](../dev/livecool.py) · [Audit](../dev/livefive_check.py) · [Movie](../dev/livefive_media.py) · [Makefile](Makefile)

Quarter passed on the second movie, with a minimum late joint score of 80.21%. T1 learned D. Three other models kept A above 85% at every reading. T1 also learned from 7,103 pure Discs windows. Preserving skills did not require one exclusive owner per world.

[Watch the forecasts](/home/user/data/research/visual-motor-agent/exp_00379/videos/forecast.mp4) · [Detailed results](/home/user/data/research/visual-motor-agent/exp_00379/summary.json)

![Live forecasts, pauses, open checks and assignments on seed 321](images/accuracy.png)

## Keep the threshold fixed

Change only the stream from [vm-00376](../00376-livecool/README.md) to vm-00306, seed 321. The full-rate controls on this recording are [vm-00373](../00373-liveagain/README.md). Both policies ran on the RTX 4090. Greedy takes minimum error. Quarter switches only for an improvement greater than 25%. In either case, after each update whose training loss exceeds 0.10 we skip the following seven updates across any handoffs. The triggering update stands. The threshold was selected on the other recording. Routing and forecasting continue while learning is paused.

Five full Transformers started with the same vm-00241 A and Discs weights and AdamW state at 960k. Each has 2,699,200 trainable parameters. D, which substitutes letters, is new to the predictors. A shifts the board. Vision from vm-00222 stayed frozen. No training replay, world labels or resets. Each policy saw the same 48,000 images with 174 hidden changes. Every completed 32-frame window was eligible once at learning rate 0.00003.

There are two separate tests.

* **Live.** Starting at tick 24 and every 16 ticks, all five predict eight new frames from the latest 24. The current model supplies the live prediction. Eight ticks later we score all five original forecasts by latent plus pixel mean squared error. The winner under the policy can train on the just-finished window and the following 15. No update can alter a prediction already delivered. The first forecast uses T1.
* **Open.** At each checkpoint, each fresh 24-frame history chooses its model by the smallest error predicting observed frames 17–24 from frames 1–16. That model predicts eight new frames. A and D count 14,336 letters each at +7. Joint requires both answers on 13,349 cells where they differ. Food and poison count 2,048 Discs objects each within two pixels at +8. Informed joint uses the model with the best individual score for each rule, selected using the answers, for diagnosis only.

## Actual forecasts before feedback

Only clips with one world throughout the 24 inputs and eight targets enter this table. Letters is accuracy in percent on the seventh future frame. MSE averages the delivered byte images across all eight targets on a 0–1 scale. The baseline repeats the last observed image. Positive reduction means lower error than copying.

| Policy | World | Clips | Letters | MSE × 1,000 | Copy × 1,000 | Reduction % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | A | 1106 | 89.03 | 12.69 | 86.71 | 85.37 |
|  | D | 1091 | 87.90 | 13.01 | 86.11 | 84.89 |
|  | Discs | 472 | — | 3.77 | 13.26 | 71.60 |
| Quarter | A | 1106 | 88.82 | 13.12 | 86.71 | 84.87 |
|  | D | 1091 | 87.84 | 13.01 | 86.11 | 84.89 |
|  | Discs | 472 | — | 3.83 | 13.26 | 71.12 |

## Where learning happened

Changes compare the writer at successive decisions. Within a world means there was no hidden world change between those decisions. A mixed training window spans at least one change. The five columns below count updates. World labels enter this analysis only after training.

| Policy | Changes | Within a world | Across worlds | Mixed updates | Pure updates | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | 485 | 336 | 149 | 3427 | 42428 | 2114 |
| Quarter | 162 | 44 | 118 | 3315 | 42428 | 2226 |

| Policy | Windows | T1 | T2 | T3 | T4 | T5 | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | A | 484 | 12055 | 752 | 25 | 4302 | 0 |
|  | D | 17306 | 0 | 0 | 0 | 0 | 147 |
|  | Discs | 32 | 1808 | 1681 | 3253 | 730 | 0 |
|  | Mixed | 1584 | 1168 | 253 | 31 | 391 | 1967 |
| Quarter | A | 500 | 8235 | 265 | 6124 | 2488 | 6 |
|  | D | 17312 | 0 | 0 | 0 | 0 | 141 |
|  | Discs | 7103 | 401 | 0 | 0 | 0 | 0 |
|  | Mixed | 1807 | 667 | 9 | 500 | 332 | 2079 |

## Open results

Scores are percentages. The requirements were 80% A and 45% food throughout, plus 80% D, 60% joint and three distinct qualifying models at 24k, 36k and 48k. We also read poison and every predictor separately. The scheduled readings can miss dips between checks.

| Policy | Tick | A | D | Joint | Food | Poison | Informed joint |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | 0 | 88.09 | 6.80 | 0.20 | 55.91 | 61.62 | 0.20 |
|  | 500 | 88.44 | 6.82 | 0.13 | 56.84 | 62.35 | 0.09 |
|  | 1,000 | 87.72 | 2.98 | 2.18 | 55.57 | 61.28 | 0.19 |
|  | 3,000 | 88.14 | 27.03 | 23.95 | 53.61 | 61.13 | 23.96 |
|  | 6,000 | 76.70 | 87.84 | 76.05 | 52.88 | 61.91 | 76.05 |
|  | 12,000 | 78.12 | 87.75 | 77.68 | 53.66 | 62.16 | 78.63 |
|  | 24,000 | 85.87 | 87.93 | 85.34 | 53.56 | 63.09 | 85.34 |
|  | 36,000 | 69.07 | 87.41 | 68.98 | 54.49 | 62.79 | 69.22 |
|  | 48,000 | 78.10 | 88.20 | 77.80 | 54.25 | 62.35 | 77.80 |
| Quarter | 0 | 88.09 | 6.80 | 0.20 | 55.91 | 61.62 | 0.20 |
|  | 500 | 87.60 | 6.82 | 0.10 | 57.03 | 62.50 | 0.21 |
|  | 1,000 | 87.60 | 2.91 | 2.12 | 55.47 | 61.52 | 0.19 |
|  | 3,000 | 87.28 | 35.81 | 33.81 | 54.49 | 63.33 | 34.00 |
|  | 6,000 | 85.56 | 80.67 | 78.20 | 53.37 | 61.67 | 79.03 |
|  | 12,000 | 86.02 | 86.64 | 85.09 | 56.40 | 61.33 | 85.68 |
|  | 24,000 | 86.96 | 83.00 | 80.21 | 53.27 | 61.18 | 80.37 |
|  | 36,000 | 85.96 | 83.32 | 82.33 | 53.71 | 61.38 | 82.72 |
|  | 48,000 | 86.85 | 86.96 | 84.79 | 52.83 | 61.28 | 85.22 |

## What each Transformer knew at 48k

The first three scores force each model to answer all questions. The last three columns count actual open selections among 896 A, 896 D and 1,024 Discs histories.

| Policy | Model | Updates | A | D | Food | A reads | D reads | Discs reads |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | 1 | 19406 | 6.47 | 88.20 | 44.92 | 0 | 896 | 2 |
|  | 2 | 15031 | 78.10 | 5.61 | 46.83 | 896 | 0 | 76 |
|  | 3 | 2686 | 11.18 | 4.23 | 56.40 | 0 | 0 | 457 |
|  | 4 | 3309 | 15.28 | 6.65 | 53.86 | 0 | 0 | 344 |
|  | 5 | 5423 | 51.65 | 4.42 | 46.53 | 0 | 0 | 145 |
| Quarter | 1 | 26722 | 6.42 | 86.96 | 45.31 | 0 | 896 | 205 |
|  | 2 | 9303 | 75.17 | 5.92 | 50.73 | 0 | 0 | 272 |
|  | 3 | 274 | 87.49 | 6.76 | 56.45 | 250 | 0 | 341 |
|  | 4 | 6624 | 85.74 | 6.77 | 56.88 | 325 | 0 | 160 |
|  | 5 | 2820 | 86.34 | 6.81 | 56.59 | 321 | 0 | 46 |


A persistent A model clears 80% on every forced A reading. The table shows the lowest A score of each such model. A fixed trio can meet all individual thresholds in the same roles across the last three checks. The example is the first qualifying combination in index order. Actual selections may vary.

| Policy | Persistent A models | Example A / D / Food | Fixed trios |
| --- | ---: | ---: | ---: |
| Greedy | none | none | 0 |
| Quarter | T3 (87.49%), T4 (85.69%), T5 (86.19%) | T3 / T1 / T2 | 9 |

## How the models divided the work

Both policies gave every pure D update and all 1,091 pure live D predictions to T1. With Quarter the same model also took 7,103 of the 7,504 pure Discs updates. Its final forced scores were 86.96% D and 45.31% food but only 6.42% A. It supplied all open D predictions at 48k and 205 of the 1,024 Discs predictions. At 48k the reader used three models for A, none of which trained on a pure D or Discs window. T3 received only 274 updates and none after tick 2,511. T4 kept learning through tick 47,519.

Both paused arms learned less at first. At 1k D fell from 52.41% to 2.98% for Greedy and from 52.55% to 2.91% for Quarter. All four crossed 80% D at the 6k reading. Across pure live clips, Greedy went from 89.05% A and 88.47% D to 89.03% and 87.90%. Quarter went from 87.52% A and 87.65% D to 88.82% and 87.84%.

Quarter first met all four scores together at 6k. Its weakest late D was 83.00% at 24k. Without the pause, Quarter scored 75.98% D there and 76.96% A at 36k. There were 162 switches here against 164 before. Similar change counts conceal different training histories.

Greedy previously met every requirement on this movie. It now missed A at 6k, 12k, 36k and 48k. At 48k every A question went to T2, which was also the best individual model at just 78.10%. Its consistently good live A on pure clips does not establish retention on different boards. Greedy first met all four scores at 24k and then lost A again.

On the original movie, Quarter passed by moving the A role between models. Here three models kept it all along. Both tests share initial weights, training generator and open questions, with motion immediately before all readings from 3k onward. The two successful runs give no guarantee about other streams.

## Verification and reproduction

All 188 tests passed. The audit rederived all writer decisions from the logged errors, checked the input and state hashes and update clocks, and measured every delivered forecast against the actual frames. Across the first 500 ticks of each policy, a separate implementation checked forecasts and observed errors and reproduced 938 updates including parameters and optimizer moments. Later gradients were not individually repeated. All 59 sets of open forecasts were regenerated from saved weights and independently scored. The closed exam stayed sealed.

Both arms matched their full-rate controls through 503 updates and the first 32 delivered forecasts. The first skip occurred at tick 535. The 500-tick prefix ends earlier. A separate check verified the timing of every skip from the logged losses.

From this directory with the project environments and archives vm-00222, vm-00241, vm-00306 and vm-00373, run

```sh
export OUT="$(mktemp -d)"
make test run CARD=1
```

The prior recording supplies frames and offline annotations. Only the comparison after training uses the control outputs.

A clean export of `exp/vm-00379` matched the source manifest and passed 188 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Compare the full-rate and paused Quarter policies on a new movie fixed before scoring. Check whether the simpler sparse update schedule transfers too.
