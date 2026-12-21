# vm-00234 · What survives 4,000 ticks away?

**Complete · 2026-12-21.** Source `exp/vm-00234` · [Plan](../tasks/00249-visits-4000.md) · [Schedule](../dev/switch_train.py) · [Training](../dev/shift_train.py) · [Evaluation](../dev/shift_eval.py) · [Scoring](../dev/switch_scores.py) · [Audit](../dev/switch_check.py) · [Makefile](Makefile)

**The lower joint accuracy at the final two checks was 57.76%, compared with 86.56% under strict 500-tick alternation.** The predictor cleared the joint reliability criterion. At 480,000 ticks the +7 scores were 72.65% right, 89.56% left and 71.76% correct for both histories.

[Compare histories](/home/user/data/research/visual-motor-agent/exp_00234/comparison.html) · [Watch the video](/home/user/data/research/visual-motor-agent/exp_00234/videos/forecast.mp4) · [Paired counts](/home/user/data/research/visual-motor-agent/exp_00234/pairs.json) · [Full scores](/home/user/data/research/visual-motor-agent/exp_00234/summary.json)

![The two directions for identical current pages at the last two saved checkpoints](images/forecast.png)

## Test

Each direction lasts 8 consecutive episodes (4,000 ticks). Start on the right. This gives 120 visits, with 240k ticks in each direction. The last two checks in each 96k interval are at the end of a right visit and at the end of the following left visit. Compare with [500-tick visits](../00230-long-alternation/README.md) on identical initial grids at equal total exposure. The assignment of directions to those grids changes.

The model sees 24 frames and predicts eight together. Each page contains all 16 letters from a to p. Every seven frames they move one position around a single ring in reading order. The two histories finish on identical grids and show opposite movements. At +7 every letter has moved exactly once. A correct pair requires the model to give two different correct answers for the same cell. Always choosing the same direction gets zero pairs right.

Each save covers the same 128 held-out grids × seven ages × 16 positions. The 14,336 matched positions come from 896 pages per direction. The seven ages of a page are correlated. R and L indicate right and left. Last is the direction of the episode just completed. Both pages counts grids with every cell correct under both histories. Common R and Common L count the fractions where the model gives the indicated shift for both histories. Clear hits require a correct letter within 20% of the ink-to-paper contrast in pixel RMSE.

| Ticks | Last | Right % | Left % | Both % | Both clear % | Both pages | Common R % | Common L % |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | — | 0.17 | 0.22 | 0.00 | 0.00 | 0 | 0.10 | 0.14 |
| 92000 | R | 81.16 | 0.29 | 0.04 | 0.03 | 0 | 78.17 | 0.10 |
| 96000 | L | 1.00 | 75.80 | 0.16 | 0.06 | 0 | 0.52 | 71.29 |
| 188000 | R | 85.55 | 0.42 | 0.17 | 0.10 | 0 | 81.29 | 0.01 |
| 192000 | L | 0.82 | 87.74 | 0.50 | 0.21 | 0 | 0.08 | 75.93 |
| 284000 | R | 87.16 | 0.62 | 0.29 | 0.12 | 0 | 80.79 | 0.06 |
| 288000 | L | 3.10 | 88.09 | 2.53 | 1.15 | 0 | 0.10 | 61.83 |
| 380000 | R | 88.56 | 30.10 | 29.51 | 22.12 | 0 | 23.73 | 0.08 |
| 384000 | L | 54.02 | 89.53 | 53.17 | 45.97 | 1 | 0.06 | 6.03 |
| 476000 | R | 89.45 | 58.36 | 57.76 | 52.87 | 38 | 8.48 | 0.06 |
| 480000 | L | 72.65 | 89.56 | 71.76 | 67.17 | 313 | 0.11 | 2.00 |

## Reading the result

Compared with [vm-00230](../00230-long-alternation/README.md), the lower joint score was 28.80 percentage points lower. This is a material decline. Rightward accuracy went from 89.45% before the final 4,000-tick left visit to 72.65% after it. The acquired rightward skill declined by at least ten points.

At 480,000 ticks, the model solved both histories for 10,287 of 14,336 cells and 313 of 896 whole grids. The highest observed joint rate was 71.76% at tick 480,000. At the final save, the two histories received the same rightward answer in 0.11% of cells and the same leftward answer in 2.00%. Across display ages, paired accuracy ranged from 2.98% to 97.66%.

The lowest accuracy across the last two checks was 58.36% on the left at tick 476000. The lower joint score was 57.76%.

**Reliable use of direction passed.** This requires acquisition in each direction and 25% paired hits at each of the last two checks. Acquisition requires ten percentage points above all three baselines (copy, 6.25% uniform and initialization) and two points above initial clear hits. **Strong performance failed.** This requires 70% per direction and 60% joint at both checks.

At 476,000 ticks the acquisition results were right pass and left pass. At 480,000 ticks the acquisition results were right pass and left pass.

## Timing and legibility

At +1 the same page often persists, so copying gets 85.71% right. Copy scores zero at +7. First shift measures the first actual change, at +7 minus the page age. Clear hits, exact pages out of 896, last-page matches and opposite-shift matches use +7.

| Ticks | Test | +1 % | First shift % | +7 % | Clear hits % | Pages | Copy % | Opposite % |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 476000 | R | 81.20 | 64.18 | 89.45 | 87.23 | 757 | 6.04 | 0.12 |
| 476000 | L | 78.98 | 38.16 | 58.36 | 53.12 | 38 | 6.21 | 8.96 |
| 480000 | R | 81.89 | 51.53 | 72.65 | 67.75 | 313 | 6.22 | 2.13 |
| 480000 | L | 81.36 | 63.52 | 89.56 | 87.21 | 747 | 5.77 | 0.20 |

Each age has 2,048 paired cells, or 128 paired pages. At age 0 the page just changed. At age 6 it will change on the next tick.

| Ticks | Age | Right % | Left % | Both % | Both clear % | Both pages |
|---|---|---:|---:|---:|---:|---:|
| 476000 | 0 | 26.66 | 5.81 | 1.81 | 0.44 | 0 |
| 476000 | 1 | 99.80 | 24.90 | 24.76 | 15.58 | 0 |
| 476000 | 2 | 100.00 | 85.64 | 85.64 | 82.42 | 10 |
| 476000 | 3 | 100.00 | 85.69 | 85.69 | 82.23 | 5 |
| 476000 | 4 | 100.00 | 88.87 | 88.87 | 86.04 | 12 |
| 476000 | 5 | 100.00 | 88.38 | 88.38 | 85.35 | 11 |
| 476000 | 6 | 99.66 | 29.20 | 29.15 | 18.07 | 0 |
| 480000 | 0 | 8.74 | 28.03 | 2.98 | 0.63 | 0 |
| 480000 | 1 | 62.11 | 99.37 | 61.77 | 47.61 | 0 |
| 480000 | 2 | 96.83 | 100.00 | 96.83 | 95.95 | 79 |
| 480000 | 3 | 97.66 | 100.00 | 97.66 | 96.92 | 87 |
| 480000 | 4 | 96.58 | 100.00 | 96.58 | 96.00 | 73 |
| 480000 | 5 | 96.58 | 100.00 | 96.58 | 96.14 | 74 |
| 480000 | 6 | 50.05 | 99.51 | 49.90 | 36.91 | 0 |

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

A clean export of `exp/vm-00234` matched the recorded source and configuration hashes, passed all 104 tests and repeated the training run from its registered starting state. Every checkpoint, loss trace, reconstruction and forecast matched the original. The tag also reproduced the summaries, paired decisions, figure, movie and interactive comparison.

## Next

Compare the ordinary schedule with decaying fast weights and slow consolidation. Keep the same starting grids and visit lengths.
