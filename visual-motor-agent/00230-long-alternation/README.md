# vm-00230 · What changes with five times the exposure?

**Complete · 2026-12-21.** Source `exp/vm-00230` · [Plan](../tasks/00245-long-alternation.md) · [Schedule](../dev/switch_train.py) · [Training](../dev/shift_train.py) · [Evaluation](../dev/shift_eval.py) · [Scoring](../dev/switch_scores.py) · [Audit](../dev/switch_check.py) · [Makefile](Makefile)

**The lower paired accuracy across adjacent checks went from 0.38% at 96k to 86.56% at 480k.** The predictor cleared the joint reliability criterion. At 480,000 ticks the +7 scores were 88.58% right, 88.67% left and 86.56% correct for both histories.

[Compare histories](/home/user/data/research/visual-motor-agent/exp_00230/comparison.html) · [Watch the video](/home/user/data/research/visual-motor-agent/exp_00230/videos/forecast.mp4) · [Paired counts](/home/user/data/research/visual-motor-agent/exp_00230/pairs.json) · [Full scores](/home/user/data/research/visual-motor-agent/exp_00230/summary.json)

![The two directions for identical current pages at the last two saved checkpoints](images/forecast.png)

## Test

Continue the exact training sequence of [vm-00229](../00229-alternate/README.md) from scratch to 480k ticks, alternating every 500 ticks. Each direction contributes 240k ticks. The saved 96k checkpoint including AdamW moments, the loss prefix and both 96k forecast files match the original run. This is a longer observation of the same trajectory.

The model sees 24 frames and predicts eight together. Each page contains all 16 letters from a to p. Every seven frames they move one position around a single ring in reading order. The two histories finish on identical grids and show opposite movements. At +7 every letter has moved exactly once. A correct pair requires the model to give two different correct answers for the same cell. Always choosing the same direction gets zero pairs right.

Each save covers the same 128 held-out grids × seven ages × 16 positions. The 14,336 matched positions come from 896 pages per direction. The seven ages of a page are correlated. R and L indicate right and left. Last is the direction of the episode just completed. Both pages counts grids with every cell correct under both histories. Common R and Common L count the fractions where the model gives the indicated shift for both histories. Clear hits require a correct letter within 20% of the ink-to-paper contrast in pixel RMSE.

| Ticks | Last | Right % | Left % | Both % | Both clear % | Both pages | Common R % | Common L % |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | — | 0.17 | 0.22 | 0.00 | 0.00 | 0 | 0.10 | 0.14 |
| 95500 | R | 25.84 | 11.26 | 0.39 | 0.09 | 0 | 21.23 | 8.80 |
| 96000 | L | 10.72 | 27.51 | 0.38 | 0.10 | 0 | 8.64 | 23.31 |
| 191500 | R | 79.14 | 72.00 | 61.66 | 52.69 | 11 | 3.30 | 1.67 |
| 192000 | L | 71.63 | 78.42 | 60.65 | 49.20 | 7 | 2.02 | 3.64 |
| 287500 | R | 88.51 | 88.31 | 85.76 | 84.32 | 665 | 0.22 | 0.17 |
| 288000 | L | 88.53 | 88.55 | 85.86 | 84.56 | 672 | 0.17 | 0.12 |
| 383500 | R | 88.26 | 88.04 | 86.10 | 85.51 | 746 | 0.10 | 0.10 |
| 384000 | L | 88.28 | 88.41 | 86.27 | 85.57 | 741 | 0.09 | 0.10 |
| 479500 | R | 89.04 | 89.05 | 86.64 | 85.62 | 756 | 0.10 | 0.06 |
| 480000 | L | 88.58 | 88.67 | 86.56 | 85.64 | 761 | 0.06 | 0.06 |

## Reading the result

The lower of the last two joint scores was 86.18 percentage points higher than at 96k. This is a material gain under the planned comparison. The model saw more fresh grids as well as more updates. A change here cannot be attributed to either factor alone.

At 480,000 ticks, the model solved both histories for 12,409 of 14,336 cells and 761 of 896 whole grids. The highest observed joint rate was 86.64% at tick 479,500. At the final save, the two histories received the same rightward answer in 0.06% of cells and the same leftward answer in 0.06%. Across display ages, paired accuracy ranged from 6.25% to 100.00%.

The first pair of checks to meet the strong criterion was at 191.5k and 192k ticks. The jump in whole pages came later. At 192k the model got only seven whole grids right under both histories. At 288k it got 672. By 480k, **1,920 of the 1,927 missed pairs came from age 0**, when the observed page had just changed. At the other six ages together it missed seven of 12,288 pairs. This isolates a timing problem for further study. The frozen visual interface, the timing of four-frame clips and the predictor may all contribute.

The lowest accuracy across the last two checks was 88.58% on the right at tick 480000. The lower joint score was 86.56%.

**Reliable use of direction passed.** This requires acquisition in each direction and 25% paired hits at each of the last two checks. Acquisition requires ten percentage points above all three baselines (copy, 6.25% uniform and initialization) and two points above initial clear hits. **Strong performance passed.** This requires 70% per direction and 60% joint at both checks.

At 479,500 ticks the acquisition results were right pass and left pass. At 480,000 ticks the acquisition results were right pass and left pass.

## Timing and legibility

At +1 the same page often persists, so copying gets 85.71% right. Copy scores zero at +7. First shift measures the first actual change, at +7 minus the page age. Clear hits, exact pages out of 896, last-page matches and opposite-shift matches use +7.

| Ticks | Test | +1 % | First shift % | +7 % | Clear hits % | Pages | Copy % | Opposite % |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 479500 | R | 81.22 | 63.90 | 89.04 | 86.77 | 765 | 7.05 | 0.17 |
| 479500 | L | 81.25 | 63.70 | 89.05 | 86.71 | 759 | 7.13 | 0.15 |
| 480000 | R | 81.02 | 63.55 | 88.58 | 86.73 | 765 | 7.29 | 0.14 |
| 480000 | L | 81.18 | 63.52 | 88.67 | 86.72 | 764 | 7.01 | 0.14 |

Each age has 2,048 paired cells, or 128 paired pages. At age 0 the page just changed. At age 6 it will change on the next tick.

| Ticks | Age | Right % | Left % | Both % | Both clear % | Both pages |
|---|---|---:|---:|---:|---:|---:|
| 479500 | 0 | 23.44 | 23.83 | 7.08 | 1.07 | 0 |
| 479500 | 1 | 99.95 | 99.71 | 99.66 | 99.22 | 121 |
| 479500 | 2 | 100.00 | 100.00 | 100.00 | 100.00 | 128 |
| 479500 | 3 | 100.00 | 100.00 | 100.00 | 100.00 | 128 |
| 479500 | 4 | 100.00 | 100.00 | 100.00 | 100.00 | 128 |
| 479500 | 5 | 100.00 | 100.00 | 100.00 | 100.00 | 128 |
| 479500 | 6 | 99.90 | 99.80 | 99.71 | 99.07 | 123 |
| 480000 | 0 | 20.21 | 20.90 | 6.25 | 1.27 | 0 |
| 480000 | 1 | 100.00 | 99.90 | 99.90 | 99.41 | 126 |
| 480000 | 2 | 100.00 | 100.00 | 100.00 | 100.00 | 128 |
| 480000 | 3 | 100.00 | 100.00 | 100.00 | 100.00 | 128 |
| 480000 | 4 | 100.00 | 100.00 | 100.00 | 100.00 | 128 |
| 480000 | 5 | 100.00 | 100.00 | 100.00 | 100.00 | 128 |
| 480000 | 6 | 99.85 | 99.90 | 99.76 | 98.83 | 123 |

The same frozen encoder and decoder recover 89.57% right and 89.38% left given the true future clips. This misses the 95% vision target. It measures reconstruction separately from forecasting. One seed and one rule give an exploratory result. The open grids were checked for overlap with all training pages up to rotation. The final exam stayed closed.

## Reproduction

A fresh six-layer seed 1 predictor used [frozen vision](../00222-duration/README.md), AdamW at 0.00003 with zero weight decay, and summed mean squared errors in codes and pixels. We reset the observation window and page clock every 500 ticks. We kept the predictor weights and both moments across episodes. The newest complete 32-frame window trained once for 450,240 updates over 960 episodes. No replay, labels, world ID or phase input entered training.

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

A clean export of `exp/vm-00230` matched the recorded source and configuration hashes, passed all 97 tests and repeated the training run from its registered starting state. Every checkpoint, loss trace, reconstruction and forecast matched the original. The tag also reproduced the summaries, paired decisions, figure, movie and interactive comparison.

## Next

Test whether switching after every update changes the speed of acquisition. Now that the predictor has demonstrated both rules, give it an extended run in just one direction. Check both rules before any return training. Compare starting the interruption at 192k with starting it at 480k.
