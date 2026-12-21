# vm-00236 · Does the spacing of returns matter?

**Complete · 2026-12-21.** Source `exp/vm-00236` · [Plan](../tasks/00251-irregular.md) · [Schedule](../dev/switch_train.py) · [Training](../dev/shift_train.py) · [Evaluation](../dev/shift_eval.py) · [Scoring](../dev/switch_scores.py) · [Audit](../dev/switch_check.py) · [Makefile](Makefile)

**The lower joint accuracy at the final two checks was 86.66%, compared with 86.56% under strict 500-tick alternation.** The predictor cleared the joint reliability criterion. At 480,000 ticks the +7 scores were 89.21% right, 89.24% left and 86.66% correct for both histories.

[Compare histories](/home/user/data/research/visual-motor-agent/exp_00236/comparison.html) · [Watch the video](/home/user/data/research/visual-motor-agent/exp_00236/videos/forecast.mp4) · [Paired counts](/home/user/data/research/visual-motor-agent/exp_00236/pairs.json) · [Full scores](/home/user/data/research/visual-motor-agent/exp_00236/summary.json)

![The two directions for identical current pages at the last two saved checkpoints](images/forecast.png)

## Test

Within each group of 16 episodes, shuffle seven right and seven left directions, then finish with right and left. Use Python random.Random(249) and a fresh list in each group. This preserves equal exposure every 8k ticks and the last two directions at the checkpoints. Runs of the same direction are possible. Compare with [strict alternation](../00230-long-alternation/README.md).

The model sees 24 frames and predicts eight together. Each page contains all 16 letters from a to p. Every seven frames they move one position around a single ring in reading order. The two histories finish on identical grids and show opposite movements. At +7 every letter has moved exactly once. A correct pair requires the model to give two different correct answers for the same cell. Always choosing the same direction gets zero pairs right.

Each save covers the same 128 held-out grids × seven ages × 16 positions. The 14,336 matched positions come from 896 pages per direction. The seven ages of a page are correlated. R and L indicate right and left. Last is the direction of the episode just completed. Both pages counts grids with every cell correct under both histories. Common R and Common L count the fractions where the model gives the indicated shift for both histories. Clear hits require a correct letter within 20% of the ink-to-paper contrast in pixel RMSE.

| Ticks | Last | Right % | Left % | Both % | Both clear % | Both pages | Common R % | Common L % |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | — | 0.17 | 0.22 | 0.00 | 0.00 | 0 | 0.10 | 0.14 |
| 95500 | R | 9.77 | 9.91 | 0.20 | 0.05 | 0 | 7.27 | 7.48 |
| 96000 | L | 5.88 | 31.12 | 0.50 | 0.14 | 0 | 3.78 | 24.97 |
| 191500 | R | 84.49 | 12.25 | 10.85 | 6.18 | 0 | 39.73 | 0.17 |
| 192000 | L | 56.40 | 51.10 | 32.36 | 21.43 | 0 | 3.78 | 3.06 |
| 287500 | R | 86.74 | 83.43 | 80.69 | 77.82 | 360 | 0.86 | 0.14 |
| 288000 | L | 84.91 | 86.12 | 81.65 | 79.09 | 443 | 0.20 | 0.45 |
| 383500 | R | 89.20 | 89.16 | 85.89 | 84.38 | 657 | 0.11 | 0.15 |
| 384000 | L | 89.02 | 89.45 | 85.76 | 83.97 | 613 | 0.09 | 0.31 |
| 479500 | R | 89.32 | 89.41 | 86.66 | 85.69 | 745 | 0.09 | 0.09 |
| 480000 | L | 89.21 | 89.24 | 86.66 | 85.54 | 735 | 0.06 | 0.11 |

## Reading the result

Compared with [vm-00230](../00230-long-alternation/README.md), the lower joint score was 0.10 percentage points higher. This is below the ten-point margin for a material difference. The schedule contained 562 switches. The longest uninterrupted visit was 3,500 ticks. The visit lengths, number of switches and assignment of directions to grids all changed, so this comparison cannot isolate unpredictability.

At 480,000 ticks, the model solved both histories for 12,423 of 14,336 cells and 735 of 896 whole grids. The highest observed joint rate was 86.66% at tick 479,500. At the final save, the two histories received the same rightward answer in 0.06% of cells and the same leftward answer in 0.11%. Across display ages, paired accuracy ranged from 8.35% to 100.00%.

The lowest accuracy across the last two checks was 89.21% on the right at tick 480000. The lower joint score was 86.66%.

**Reliable use of direction passed.** This requires acquisition in each direction and 25% paired hits at each of the last two checks. Acquisition requires ten percentage points above all three baselines (copy, 6.25% uniform and initialization) and two points above initial clear hits. **Strong performance passed.** This requires 70% per direction and 60% joint at both checks.

At 479,500 ticks the acquisition results were right pass and left pass. At 480,000 ticks the acquisition results were right pass and left pass.

## Timing and legibility

At +1 the same page often persists, so copying gets 85.71% right. Copy scores zero at +7. First shift measures the first actual change, at +7 minus the page age. Clear hits, exact pages out of 896, last-page matches and opposite-shift matches use +7.

| Ticks | Test | +1 % | First shift % | +7 % | Clear hits % | Pages | Copy % | Opposite % |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 479500 | R | 80.84 | 63.96 | 89.32 | 87.20 | 761 | 6.46 | 0.14 |
| 479500 | L | 81.08 | 64.00 | 89.41 | 87.10 | 752 | 6.41 | 0.14 |
| 480000 | R | 81.17 | 63.72 | 89.21 | 86.93 | 745 | 6.38 | 0.17 |
| 480000 | L | 81.15 | 63.98 | 89.24 | 87.14 | 756 | 6.40 | 0.10 |

Each age has 2,048 paired cells, or 128 paired pages. At age 0 the page just changed. At age 6 it will change on the next tick.

| Ticks | Age | Right % | Left % | Both % | Both clear % | Both pages |
|---|---|---:|---:|---:|---:|---:|
| 479500 | 0 | 25.63 | 26.66 | 7.76 | 2.05 | 0 |
| 479500 | 1 | 99.90 | 99.85 | 99.76 | 99.27 | 123 |
| 479500 | 2 | 100.00 | 100.00 | 100.00 | 100.00 | 128 |
| 479500 | 3 | 100.00 | 99.90 | 99.90 | 99.90 | 126 |
| 479500 | 4 | 100.00 | 99.95 | 99.95 | 99.95 | 127 |
| 479500 | 5 | 100.00 | 99.95 | 99.95 | 99.95 | 127 |
| 479500 | 6 | 99.71 | 99.56 | 99.27 | 98.73 | 114 |
| 480000 | 0 | 25.63 | 25.24 | 8.35 | 2.20 | 0 |
| 480000 | 1 | 99.90 | 99.80 | 99.71 | 99.37 | 122 |
| 480000 | 2 | 100.00 | 100.00 | 100.00 | 100.00 | 128 |
| 480000 | 3 | 99.80 | 99.95 | 99.76 | 99.76 | 123 |
| 480000 | 4 | 99.85 | 99.95 | 99.80 | 99.76 | 124 |
| 480000 | 5 | 99.90 | 100.00 | 99.90 | 99.85 | 126 |
| 480000 | 6 | 99.37 | 99.71 | 99.07 | 97.85 | 112 |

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

A clean export of `exp/vm-00236` matched the recorded source and configuration hashes, passed all 104 tests and repeated the training run from its registered starting state. Every checkpoint, loss trace, reconstruction and forecast matched the original. The tag also reproduced the summaries, paired decisions, figure, movie and interactive comparison.

## Next

Compare the ordinary schedule with decaying fast weights and slow consolidation. Keep the same starting grids and visit lengths.
