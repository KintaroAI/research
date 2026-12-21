# vm-00239 · Fast and slow weights over 1.2 million ticks

**Complete · 2026-12-21.** Source `exp/vm-00239` · [Plan](../tasks/00254-extended-consolidating.md) · [Schedule](../dev/switch_train.py) · [Training](../dev/shift_train.py) · [Evaluation](../dev/shift_eval.py) · [Scoring](../dev/switch_scores.py) · [Audit](../dev/switch_check.py) · [Makefile](Makefile)

**The lower joint rate across opposite visit endings went from 0.20% at 480k to 1.19% at 1.2 million ticks.** The predictor fell short of the joint reliability criterion. At 1,200,000 ticks the +7 scores were 8.45% right, 89.14% left and 8.29% correct for both histories.

[Compare histories](/home/user/data/research/visual-motor-agent/exp_00239/comparison.html) · [Watch the video](/home/user/data/research/visual-motor-agent/exp_00239/videos/forecast.mp4) · [Paired counts](/home/user/data/research/visual-motor-agent/exp_00239/pairs.json) · [Full scores](/home/user/data/research/visual-motor-agent/exp_00239/summary.json)

![The two directions for identical current pages at the last two saved checkpoints](images/forecast.png)

## Test

Extend [vm-00237](../00237-memory/README.md) to 1.2 million ticks, preserving the 4,000-tick visits and every episode through tick 480,000. Use the exact same initialization. Compare the end of each right visit with the end of the next left visit at five evenly spaced intervals. The schedule was selected for [vm-00237](../00237-memory/README.md) using earlier results, so this is an exploratory comparison. Use the same consolidation as vm-00237. After every AdamW step, move the slow vector toward the candidate with a 3,000-update half-life. Decay the residual with a 1,000-update half-life. Use the combined weights for both learning and testing.

The model sees 24 frames and predicts eight together. Each page contains all 16 letters from a to p. Every seven frames they move one position around a single ring in reading order. The two histories finish on identical grids and show opposite movements. At +7 every letter has moved exactly once. A correct pair requires the model to give two different correct answers for the same cell. Always choosing the same direction gets zero pairs right.

Each save covers the same 128 held-out grids × seven ages × 16 positions. The 14,336 matched positions come from 896 pages per direction. The seven ages of a page are correlated. R and L indicate right and left. Last is the direction of the episode just completed. Both pages counts grids with every cell correct under both histories. Common R and Common L count the fractions where the model gives the indicated shift for both histories. Clear hits require a correct letter within 20% of the ink-to-paper contrast in pixel RMSE.

| Ticks | Last | Right % | Left % | Both % | Both clear % | Both pages | Common R % | Common L % |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | — | 0.17 | 0.22 | 0.00 | 0.00 | 0 | 0.10 | 0.14 |
| 236000 | R | 2.71 | 1.51 | 0.03 | 0.00 | 0 | 0.22 | 0.26 |
| 240000 | L | 1.17 | 31.36 | 0.29 | 0.03 | 0 | 0.08 | 0.96 |
| 476000 | R | 44.42 | 4.62 | 1.97 | 0.79 | 0 | 1.42 | 0.43 |
| 480000 | L | 0.29 | 89.96 | 0.20 | 0.13 | 0 | 0.00 | 0.11 |
| 716000 | R | 90.42 | 0.33 | 0.15 | 0.06 | 0 | 0.21 | 0.02 |
| 720000 | L | 0.39 | 89.30 | 0.27 | 0.17 | 0 | 0.01 | 0.06 |
| 956000 | R | 90.28 | 1.16 | 1.02 | 0.77 | 0 | 0.15 | 0.00 |
| 960000 | L | 1.92 | 88.94 | 1.74 | 1.22 | 0 | 0.01 | 0.15 |
| 1196000 | R | 90.22 | 1.34 | 1.19 | 0.94 | 0 | 0.20 | 0.00 |
| 1200000 | L | 8.45 | 89.14 | 8.29 | 6.36 | 0 | 0.01 | 0.33 |

## Reading the result

The final comparison with [vm-00237](../00237-memory/README.md) was 0.99 percentage points higher, below the ten-point margin for a material difference. The optimizer state, losses and forecasts matched the shorter reference at 480k. This single trajectory changes both the number of updates and the number of fresh starting grids.

Compared with [vm-00238](../00238-extended-ordinary/README.md) at 1.2 million ticks (77.67%), the lower joint rate was 76.49 percentage points lower. This is a material decline. Both runs started from the same predictor and used the same windows. Feedback also changes the effective update rate. At initialization the slow norm was 84.9796 and the fast norm was zero. At the final checkpoint the slow and fast norms were 89.8454 and 1.0640, respectively. All saved norms were finite.

At 1,200,000 ticks, the model solved both histories for 1,189 of 14,336 cells and 0 of 896 whole grids. The highest observed joint rate was 8.29% at tick 1,200,000. At the final save, the two histories received the same rightward answer in 0.01% of cells and the same leftward answer in 0.33%. Across display ages, paired accuracy ranged from 0.29% to 15.09%.

The lowest accuracy across the last two checks was 1.34% on the left at tick 1196000. The lower joint score was 1.19%.

**Reliable use of direction failed.** This requires acquisition in each direction and 25% paired hits at each of the last two checks. Acquisition requires ten percentage points above all three baselines (copy, 6.25% uniform and initialization) and two points above initial clear hits. **Strong performance failed.** This requires 70% per direction and 60% joint at both checks.

At 1,196,000 ticks the acquisition results were right pass and left fail. At 1,200,000 ticks the acquisition results were right fail and left pass.

## Timing and legibility

At +1 the same page often persists, so copying gets 85.71% right. Copy scores zero at +7. First shift measures the first actual change, at +7 minus the page age. Clear hits, exact pages out of 896, last-page matches and opposite-shift matches use +7.

| Ticks | Test | +1 % | First shift % | +7 % | Clear hits % | Pages | Copy % | Opposite % |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1196000 | R | 79.77 | 65.51 | 90.22 | 87.60 | 756 | 4.84 | 0.16 |
| 1196000 | L | 38.02 | 1.11 | 1.34 | 0.99 | 0 | 0.68 | 0.24 |
| 1200000 | R | 49.17 | 3.22 | 8.45 | 6.43 | 0 | 1.99 | 0.39 |
| 1200000 | L | 80.65 | 63.92 | 89.14 | 86.83 | 756 | 6.40 | 0.17 |

Each age has 2,048 paired cells, or 128 paired pages. At age 0 the page just changed. At age 6 it will change on the next tick.

| Ticks | Age | Right % | Left % | Both % | Both clear % | Both pages |
|---|---|---:|---:|---:|---:|---:|
| 1196000 | 0 | 32.13 | 1.46 | 0.39 | 0.05 | 0 |
| 1196000 | 1 | 99.76 | 0.05 | 0.05 | 0.00 | 0 |
| 1196000 | 2 | 100.00 | 3.22 | 3.22 | 2.93 | 0 |
| 1196000 | 3 | 100.00 | 2.25 | 2.25 | 1.76 | 0 |
| 1196000 | 4 | 100.00 | 1.90 | 1.90 | 1.56 | 0 |
| 1196000 | 5 | 100.00 | 0.44 | 0.44 | 0.24 | 0 |
| 1196000 | 6 | 99.66 | 0.05 | 0.05 | 0.05 | 0 |
| 1200000 | 0 | 1.42 | 24.56 | 0.29 | 0.05 | 0 |
| 1200000 | 1 | 0.49 | 99.76 | 0.49 | 0.39 | 0 |
| 1200000 | 2 | 9.86 | 100.00 | 9.86 | 7.47 | 0 |
| 1200000 | 3 | 15.09 | 100.00 | 15.09 | 11.91 | 0 |
| 1200000 | 4 | 14.21 | 100.00 | 14.21 | 10.99 | 0 |
| 1200000 | 5 | 12.45 | 100.00 | 12.45 | 9.42 | 0 |
| 1200000 | 6 | 5.66 | 99.66 | 5.66 | 4.30 | 0 |

The same frozen encoder and decoder recover 89.57% right and 89.38% left given the true future clips. This misses the 95% vision target. It measures reconstruction separately from forecasting. One seed and one rule give an exploratory result. The open grids were checked for overlap with all training pages up to rotation. The final exam stayed closed.

## Reproduction

A fresh six-layer seed 1 predictor used [frozen vision](../00222-duration/README.md), AdamW at 0.00003 with zero weight decay, and summed mean squared errors in codes and pixels. We reset the observation window and page clock every 500 ticks. We kept the predictor weights and both moments across episodes. The newest complete 32-frame window trained once for 1,125,600 updates over 2,400 episodes. No replay, labels, world ID or phase input entered training.

Use the archived vm-00222 vision weights. From this directory run the following commands.

```sh
export OUT="$(mktemp -d)"
export CARD=1
make test parity
make run score
make tables check media
make verify
```

The independent CPU audit rebuilds the training pages, checks the optimizer clocks and saved inputs, samples predictions and recounts every score from the stored forecasts.

A clean export of `exp/vm-00239` matched the recorded source and configuration hashes, passed all 110 tests and repeated the training run from its registered starting state. Every checkpoint, loss trace, reconstruction and forecast matched the original. The tag also reproduced the summaries, paired decisions, figure, movie and interactive comparison.

## Next

Use an ordinary lower learning rate as the next control to test whether shrinking updates can account for any difference.
