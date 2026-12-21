# vm-00238 · Ordinary weights over 1.2 million ticks

**Complete · 2026-12-21.** Source `exp/vm-00238` · [Plan](../tasks/00253-extended-ordinary.md) · [Schedule](../dev/switch_train.py) · [Training](../dev/shift_train.py) · [Evaluation](../dev/shift_eval.py) · [Scoring](../dev/switch_scores.py) · [Audit](../dev/switch_check.py) · [Makefile](Makefile)

**The lower joint rate across opposite visit endings went from 57.76% at 480k to 77.67% at 1.2 million ticks.** The predictor cleared the joint reliability criterion. At 1,200,000 ticks the +7 scores were 86.07% right, 89.26% left and 84.91% correct for both histories.

[Compare histories](/home/user/data/research/visual-motor-agent/exp_00238/comparison.html) · [Watch the video](/home/user/data/research/visual-motor-agent/exp_00238/videos/forecast.mp4) · [Paired counts](/home/user/data/research/visual-motor-agent/exp_00238/pairs.json) · [Full scores](/home/user/data/research/visual-motor-agent/exp_00238/summary.json)

![The two directions for identical current pages at the last two saved checkpoints](images/forecast.png)

## Test

Extend [vm-00234](../00234-visits-4000/README.md) to 1.2 million ticks, preserving the 4,000-tick visits and every episode through tick 480,000. Use the exact same initialization. Compare the end of each right visit with the end of the next left visit at five evenly spaced intervals. The schedule was selected for [vm-00237](../00237-memory/README.md) using earlier results, so this is an exploratory comparison.

The model sees 24 frames and predicts eight together. Each page contains all 16 letters from a to p. Every seven frames they move one position around a single ring in reading order. The two histories finish on identical grids and show opposite movements. At +7 every letter has moved exactly once. A correct pair requires the model to give two different correct answers for the same cell. Always choosing the same direction gets zero pairs right.

Each save covers the same 128 held-out grids × seven ages × 16 positions. The 14,336 matched positions come from 896 pages per direction. The seven ages of a page are correlated. R and L indicate right and left. Last is the direction of the episode just completed. Both pages counts grids with every cell correct under both histories. Common R and Common L count the fractions where the model gives the indicated shift for both histories. Clear hits require a correct letter within 20% of the ink-to-paper contrast in pixel RMSE.

| Ticks | Last | Right % | Left % | Both % | Both clear % | Both pages | Common R % | Common L % |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | — | 0.17 | 0.22 | 0.00 | 0.00 | 0 | 0.10 | 0.14 |
| 236000 | R | 86.74 | 0.49 | 0.28 | 0.15 | 0 | 81.13 | 0.02 |
| 240000 | L | 1.36 | 88.65 | 1.00 | 0.34 | 0 | 0.06 | 72.37 |
| 476000 | R | 89.45 | 58.36 | 57.76 | 52.87 | 38 | 8.48 | 0.06 |
| 480000 | L | 72.65 | 89.56 | 71.76 | 67.17 | 313 | 0.11 | 2.00 |
| 716000 | R | 88.34 | 71.62 | 70.97 | 66.95 | 334 | 3.24 | 0.13 |
| 720000 | L | 82.35 | 89.86 | 81.48 | 78.59 | 516 | 0.03 | 0.57 |
| 956000 | R | 88.82 | 77.89 | 77.24 | 73.68 | 398 | 1.86 | 0.06 |
| 960000 | L | 84.38 | 89.01 | 83.27 | 81.26 | 558 | 0.07 | 0.29 |
| 1196000 | R | 89.22 | 78.40 | 77.67 | 74.78 | 332 | 1.81 | 0.11 |
| 1200000 | L | 86.07 | 89.26 | 84.91 | 83.50 | 632 | 0.03 | 0.20 |

## Reading the result

The final comparison with [vm-00234](../00234-visits-4000/README.md) was 19.91 percentage points higher, a material gain. The optimizer state, losses and forecasts matched the shorter reference at 480k. This single trajectory changes both the number of updates and the number of fresh starting grids.

At 1,200,000 ticks, the model solved both histories for 12,172 of 14,336 cells and 632 of 896 whole grids. The highest observed joint rate was 84.91% at tick 1,200,000. At the final save, the two histories received the same rightward answer in 0.03% of cells and the same leftward answer in 0.20%. Across display ages, paired accuracy ranged from 4.83% to 100.00%.

The lowest accuracy across the last two checks was 78.40% on the left at tick 1196000. The lower joint score was 77.67%.

**Reliable use of direction passed.** This requires acquisition in each direction and 25% paired hits at each of the last two checks. Acquisition requires ten percentage points above all three baselines (copy, 6.25% uniform and initialization) and two points above initial clear hits. **Strong performance passed.** This requires 70% per direction and 60% joint at both checks.

At 1,196,000 ticks the acquisition results were right pass and left pass. At 1,200,000 ticks the acquisition results were right pass and left pass.

## Timing and legibility

At +1 the same page often persists, so copying gets 85.71% right. Copy scores zero at +7. First shift measures the first actual change, at +7 minus the page age. Clear hits, exact pages out of 896, last-page matches and opposite-shift matches use +7.

| Ticks | Test | +1 % | First shift % | +7 % | Clear hits % | Pages | Copy % | Opposite % |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1196000 | R | 80.58 | 64.63 | 89.22 | 87.05 | 768 | 6.74 | 0.17 |
| 1196000 | L | 80.58 | 52.34 | 78.40 | 75.22 | 332 | 9.08 | 1.94 |
| 1200000 | R | 81.49 | 60.45 | 86.07 | 84.24 | 633 | 8.20 | 0.29 |
| 1200000 | L | 81.17 | 64.11 | 89.26 | 86.93 | 765 | 6.88 | 0.10 |

Each age has 2,048 paired cells, or 128 paired pages. At age 0 the page just changed. At age 6 it will change on the next tick.

| Ticks | Age | Right % | Left % | Both % | Both clear % | Both pages |
|---|---|---:|---:|---:|---:|---:|
| 1196000 | 0 | 24.56 | 7.32 | 2.20 | 0.24 | 0 |
| 1196000 | 1 | 100.00 | 63.18 | 63.18 | 51.42 | 0 |
| 1196000 | 2 | 100.00 | 99.51 | 99.51 | 99.07 | 118 |
| 1196000 | 3 | 100.00 | 98.54 | 98.54 | 97.75 | 99 |
| 1196000 | 4 | 100.00 | 96.44 | 96.44 | 95.65 | 60 |
| 1196000 | 5 | 100.00 | 95.75 | 95.75 | 94.92 | 48 |
| 1196000 | 6 | 100.00 | 88.09 | 88.09 | 84.38 | 7 |
| 1200000 | 0 | 12.84 | 25.00 | 4.83 | 1.03 | 0 |
| 1200000 | 1 | 91.94 | 99.95 | 91.89 | 88.53 | 34 |
| 1200000 | 2 | 99.95 | 100.00 | 99.95 | 99.95 | 127 |
| 1200000 | 3 | 99.95 | 100.00 | 99.95 | 99.95 | 127 |
| 1200000 | 4 | 99.95 | 100.00 | 99.95 | 99.95 | 127 |
| 1200000 | 5 | 100.00 | 100.00 | 100.00 | 100.00 | 128 |
| 1200000 | 6 | 97.85 | 99.90 | 97.75 | 95.07 | 89 |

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

A clean export of `exp/vm-00238` matched the recorded source and configuration hashes, passed all 110 tests and repeated the training run from its registered starting state. Every checkpoint, loss trace, reconstruction and forecast matched the original. The tag also reproduced the summaries, paired decisions, figure, movie and interactive comparison.

## Next

Compare with the matched extension using a decaying fast component and slow consolidation.
