# vm-00235 · What survives 24,000 ticks away?

**Complete · 2026-12-21.** Source `exp/vm-00235` · [Plan](../tasks/00250-visits-24000.md) · [Schedule](../dev/switch_train.py) · [Training](../dev/shift_train.py) · [Evaluation](../dev/shift_eval.py) · [Scoring](../dev/switch_scores.py) · [Audit](../dev/switch_check.py) · [Makefile](Makefile)

**The lower joint accuracy at the final two checks was 0.29%, compared with 86.56% under strict 500-tick alternation.** The predictor fell short of the joint reliability criterion. At 480,000 ticks the +7 scores were 0.38% right, 89.73% left and 0.29% correct for both histories.

[Compare histories](/home/user/data/research/visual-motor-agent/exp_00235/comparison.html) · [Watch the video](/home/user/data/research/visual-motor-agent/exp_00235/videos/forecast.mp4) · [Paired counts](/home/user/data/research/visual-motor-agent/exp_00235/pairs.json) · [Full scores](/home/user/data/research/visual-motor-agent/exp_00235/summary.json)

![The two directions for identical current pages at the last two saved checkpoints](images/forecast.png)

## Test

Each direction lasts 48 consecutive episodes (24,000 ticks). Start on the right. This gives 20 visits, with 240k ticks in each direction. The last two checks in each 96k interval are at the end of a right visit and at the end of the following left visit. Compare with [500-tick visits](../00230-long-alternation/README.md) on identical initial grids at equal total exposure. The assignment of directions to those grids changes.

The model sees 24 frames and predicts eight together. Each page contains all 16 letters from a to p. Every seven frames they move one position around a single ring in reading order. The two histories finish on identical grids and show opposite movements. At +7 every letter has moved exactly once. A correct pair requires the model to give two different correct answers for the same cell. Always choosing the same direction gets zero pairs right.

Each save covers the same 128 held-out grids × seven ages × 16 positions. The 14,336 matched positions come from 896 pages per direction. The seven ages of a page are correlated. R and L indicate right and left. Last is the direction of the episode just completed. Both pages counts grids with every cell correct under both histories. Common R and Common L count the fractions where the model gives the indicated shift for both histories. Clear hits require a correct letter within 20% of the ink-to-paper contrast in pixel RMSE.

| Ticks | Last | Right % | Left % | Both % | Both clear % | Both pages | Common R % | Common L % |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | — | 0.17 | 0.22 | 0.00 | 0.00 | 0 | 0.10 | 0.14 |
| 72000 | R | 84.70 | 0.28 | 0.12 | 0.05 | 0 | 81.53 | 0.01 |
| 96000 | L | 4.43 | 5.45 | 0.05 | 0.03 | 0 | 3.28 | 4.26 |
| 168000 | R | 86.01 | 0.29 | 0.13 | 0.06 | 0 | 82.90 | 0.01 |
| 192000 | L | 0.80 | 86.62 | 0.50 | 0.31 | 0 | 0.01 | 0.43 |
| 264000 | R | 87.88 | 0.31 | 0.17 | 0.12 | 0 | 82.28 | 0.00 |
| 288000 | L | 0.50 | 88.04 | 0.31 | 0.21 | 0 | 0.00 | 0.11 |
| 360000 | R | 88.16 | 0.47 | 0.31 | 0.16 | 0 | 78.22 | 0.01 |
| 384000 | L | 0.48 | 88.57 | 0.32 | 0.19 | 0 | 0.00 | 0.08 |
| 456000 | R | 88.30 | 0.55 | 0.36 | 0.18 | 0 | 76.49 | 0.01 |
| 480000 | L | 0.38 | 89.73 | 0.29 | 0.14 | 0 | 0.01 | 0.15 |

## Reading the result

Compared with [vm-00230](../00230-long-alternation/README.md), the lower joint score was 86.27 percentage points lower. This is a material decline. Rightward accuracy went from 88.30% before the final 24,000-tick left visit to 0.38% after it. The acquired rightward skill declined by at least ten points.

At 480,000 ticks, the model solved both histories for 41 of 14,336 cells and 0 of 896 whole grids. The highest observed joint rate was 0.50% at tick 192,000. At the final save, the two histories received the same rightward answer in 0.01% of cells and the same leftward answer in 0.15%. Across display ages, paired accuracy ranged from 0.00% to 0.83%.

The lowest accuracy across the last two checks was 0.38% on the right at tick 480000. The lower joint score was 0.29%.

**Reliable use of direction failed.** This requires acquisition in each direction and 25% paired hits at each of the last two checks. Acquisition requires ten percentage points above all three baselines (copy, 6.25% uniform and initialization) and two points above initial clear hits. **Strong performance failed.** This requires 70% per direction and 60% joint at both checks.

At 456,000 ticks the acquisition results were right pass and left fail. At 480,000 ticks the acquisition results were right fail and left pass.

## Timing and legibility

At +1 the same page often persists, so copying gets 85.71% right. Copy scores zero at +7. First shift measures the first actual change, at +7 minus the page age. Clear hits, exact pages out of 896, last-page matches and opposite-shift matches use +7.

| Ticks | Test | +1 % | First shift % | +7 % | Clear hits % | Pages | Copy % | Opposite % |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 456000 | R | 81.10 | 62.49 | 88.30 | 86.75 | 767 | 7.14 | 0.20 |
| 456000 | L | 26.40 | 0.80 | 0.55 | 0.27 | 0 | 0.54 | 76.95 |
| 480000 | R | 52.56 | 0.42 | 0.38 | 0.17 | 0 | 0.45 | 0.22 |
| 480000 | L | 80.80 | 64.63 | 89.73 | 87.07 | 746 | 5.87 | 0.15 |

Each age has 2,048 paired cells, or 128 paired pages. At age 0 the page just changed. At age 6 it will change on the next tick.

| Ticks | Age | Right % | Left % | Both % | Both clear % | Both pages |
|---|---|---:|---:|---:|---:|---:|
| 456000 | 0 | 18.16 | 1.51 | 0.15 | 0.00 | 0 |
| 456000 | 1 | 99.95 | 2.00 | 2.00 | 1.03 | 0 |
| 456000 | 2 | 100.00 | 0.20 | 0.20 | 0.20 | 0 |
| 456000 | 3 | 100.00 | 0.00 | 0.00 | 0.00 | 0 |
| 456000 | 4 | 100.00 | 0.00 | 0.00 | 0.00 | 0 |
| 456000 | 5 | 100.00 | 0.00 | 0.00 | 0.00 | 0 |
| 456000 | 6 | 100.00 | 0.15 | 0.15 | 0.05 | 0 |
| 480000 | 0 | 1.22 | 29.20 | 0.54 | 0.10 | 0 |
| 480000 | 1 | 0.34 | 99.95 | 0.34 | 0.15 | 0 |
| 480000 | 2 | 0.20 | 100.00 | 0.20 | 0.20 | 0 |
| 480000 | 3 | 0.10 | 100.00 | 0.10 | 0.10 | 0 |
| 480000 | 4 | 0.00 | 100.00 | 0.00 | 0.00 | 0 |
| 480000 | 5 | 0.00 | 100.00 | 0.00 | 0.00 | 0 |
| 480000 | 6 | 0.83 | 98.93 | 0.83 | 0.44 | 0 |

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

A clean export of `exp/vm-00235` matched the recorded source and configuration hashes, passed all 104 tests and repeated the training run from its registered starting state. Every checkpoint, loss trace, reconstruction and forecast matched the original. The tag also reproduced the summaries, paired decisions, figure, movie and interactive comparison.

## Next

Compare the ordinary schedule with decaying fast weights and slow consolidation. Keep the same starting grids and visit lengths.
