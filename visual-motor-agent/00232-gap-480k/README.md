# vm-00232 · Can the predictor retain both shifts after 480k alternating ticks?

**Complete · 2026-12-21.** Source `exp/vm-00232` · [Plan](../tasks/00247-gap-480k.md) · [Schedule](../dev/switch_train.py) · [Training](../dev/shift_train.py) · [Evaluation](../dev/shift_eval.py) · [Scoring](../dev/switch_scores.py) · [Audit](../dev/switch_check.py) · [Makefile](Makefile)

**Leftward prediction went from 88.67% to 35.44% during 240k ticks of rightward training.** After 6k ticks back on the left it reached 89.06%. The test of retention ends before those return updates.

[Compare histories](/home/user/data/research/visual-motor-agent/exp_00232/comparison.html) · [Watch the video](/home/user/data/research/visual-motor-agent/exp_00232/videos/forecast.mp4) · [Paired counts](/home/user/data/research/visual-motor-agent/exp_00232/pairs.json) · [Full scores](/home/user/data/research/visual-motor-agent/exp_00232/summary.json)

![The two directions for identical current pages at the last two saved checkpoints](images/forecast.png)

## Test

From identical fresh weights, alternate right and left every episode for 480,000 ticks. Verify the entire prefix at this boundary against [vm-00230](../00230-long-alternation/README.md), including weights, moments, input hashes, losses and forecasts. Then withhold the left direction for 240,000 ticks (480 rightward episodes). Finish with 6,000 ticks back on the left. There is no reset of the predictor or optimizer. Earlier training showed acquisition of both directions by this boundary. The new question is whether that performance survives prolonged exposure to only one direction.

The model sees 24 frames and predicts eight together. Each page contains all 16 letters from a to p. Every seven frames they move one position around a single ring in reading order. The two histories finish on identical grids and show opposite movements. At +7 every letter has moved exactly once. A correct pair requires the model to give two different correct answers for the same cell. Always choosing the same direction gets zero pairs right.

Each save covers the same 128 held-out grids × seven ages × 16 positions. The 14,336 matched positions come from 896 pages per direction. The seven ages of a page are correlated. R and L indicate right and left. Last is the direction of the episode just completed. Both pages counts grids with every cell correct under both histories. Common R and Common L count the fractions where the model gives the indicated shift for both histories. Clear hits require a correct letter within 20% of the ink-to-paper contrast in pixel RMSE.

| Ticks | Last | Right % | Left % | Both % | Both clear % | Both pages | Common R % | Common L % |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | — | 0.17 | 0.22 | 0.00 | 0.00 | 0 | 0.10 | 0.14 |
| 479500 | R | 89.04 | 89.05 | 86.64 | 85.62 | 756 | 0.10 | 0.06 |
| 480000 | L | 88.58 | 88.67 | 86.56 | 85.64 | 761 | 0.06 | 0.06 |
| 480500 | R | 89.08 | 89.25 | 86.75 | 85.69 | 757 | 0.13 | 0.12 |
| 483000 | R | 88.87 | 88.99 | 86.51 | 85.70 | 755 | 0.08 | 0.12 |
| 492000 | R | 89.13 | 88.73 | 86.47 | 85.27 | 717 | 0.17 | 0.12 |
| 528000 | R | 89.27 | 87.14 | 85.39 | 83.91 | 610 | 0.81 | 0.08 |
| 576000 | R | 88.89 | 79.08 | 77.64 | 74.87 | 154 | 5.31 | 0.12 |
| 624000 | R | 88.94 | 67.49 | 66.21 | 62.82 | 21 | 13.07 | 0.10 |
| 672000 | R | 89.50 | 47.61 | 46.67 | 42.64 | 1 | 29.48 | 0.09 |
| 720000 | R | 88.67 | 35.44 | 34.74 | 30.54 | 0 | 39.77 | 0.09 |
| 722000 | L | 88.81 | 87.59 | 85.76 | 84.78 | 668 | 0.28 | 0.09 |
| 726000 | L | 89.60 | 89.06 | 86.89 | 85.64 | 747 | 0.10 | 0.08 |

## Reading the result

The left score was 87.14% after 48k ticks away. By the end of the absence it was 53.24 percentage points lower relative to the start, so it declined by at least ten points and finished above the exact-score floor. Its lowest observed value during the absence was 35.44% after 240,000 ticks. That minimum met the exact-score floor. Rightward accuracy at the start, after 48k and at the end of the absence was 88.58%, 89.27% and 88.67%, respectively.

After 2k ticks back, leftward accuracy reached 87.59%. After 6k it met the return criterion of at least 86.67%. These are scores after further learning. The last pair of saves measures the return phase only. The age and legibility tables also refer to the return. The loss test uses a 16.25% floor on exact hits. Full acquisition also requires clear hits.

At 726,000 ticks, the model solved both histories for 12,456 of 14,336 cells and 747 of 896 whole grids. The highest observed joint rate was 86.89% at tick 726,000. At the final save, the two histories received the same rightward answer in 0.10% of cells and the same leftward answer in 0.08%. Across display ages, paired accuracy ranged from 9.28% to 100.00%.

The lowest accuracy across the last two checks was 87.59% on the left at tick 722000. The lower joint score was 85.76%.

**Reliable use of direction passed.** This requires acquisition in each direction and 25% paired hits at each of the last two checks. Acquisition requires ten percentage points above all three baselines (copy, 6.25% uniform and initialization) and two points above initial clear hits. **Strong performance passed.** This requires 70% per direction and 60% joint at both checks.

At 722,000 ticks the acquisition results were right pass and left pass. At 726,000 ticks the acquisition results were right pass and left pass.

## Timing and legibility

At +1 the same page often persists, so copying gets 85.71% right. Copy scores zero at +7. First shift measures the first actual change, at +7 minus the page age. Clear hits, exact pages out of 896, last-page matches and opposite-shift matches use +7.

| Ticks | Test | +1 % | First shift % | +7 % | Clear hits % | Pages | Copy % | Opposite % |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 722000 | R | 81.25 | 63.39 | 88.81 | 86.60 | 740 | 7.02 | 0.17 |
| 722000 | L | 81.28 | 61.76 | 87.59 | 85.94 | 689 | 7.83 | 0.36 |
| 726000 | R | 80.80 | 65.05 | 89.60 | 87.02 | 764 | 6.57 | 0.15 |
| 726000 | L | 80.96 | 64.05 | 89.06 | 86.75 | 749 | 6.77 | 0.15 |

Each age has 2,048 paired cells, or 128 paired pages. At age 0 the page just changed. At age 6 it will change on the next tick.

| Ticks | Age | Right % | Left % | Both % | Both clear % | Both pages |
|---|---|---:|---:|---:|---:|---:|
| 722000 | 0 | 23.05 | 17.43 | 5.81 | 1.03 | 0 |
| 722000 | 1 | 99.27 | 97.41 | 96.88 | 95.80 | 76 |
| 722000 | 2 | 99.80 | 99.51 | 99.32 | 99.27 | 114 |
| 722000 | 3 | 99.85 | 99.71 | 99.56 | 99.56 | 119 |
| 722000 | 4 | 99.90 | 99.90 | 99.80 | 99.80 | 124 |
| 722000 | 5 | 99.90 | 99.90 | 99.80 | 99.80 | 124 |
| 722000 | 6 | 99.90 | 99.27 | 99.17 | 98.19 | 111 |
| 726000 | 0 | 27.39 | 24.32 | 9.28 | 1.66 | 0 |
| 726000 | 1 | 99.85 | 99.46 | 99.37 | 99.22 | 116 |
| 726000 | 2 | 100.00 | 99.95 | 99.95 | 99.95 | 127 |
| 726000 | 3 | 100.00 | 100.00 | 100.00 | 100.00 | 128 |
| 726000 | 4 | 100.00 | 100.00 | 100.00 | 100.00 | 128 |
| 726000 | 5 | 100.00 | 100.00 | 100.00 | 99.95 | 128 |
| 726000 | 6 | 99.95 | 99.66 | 99.61 | 98.73 | 120 |

The same frozen encoder and decoder recover 89.57% right and 89.38% left given the true future clips. This misses the 95% vision target. It measures reconstruction separately from forecasting. One seed and one rule give an exploratory result. The open grids were checked for overlap with all training pages up to rotation. The final exam stayed closed.

## Reproduction

A fresh six-layer seed 1 predictor used [frozen vision](../00222-duration/README.md), AdamW at 0.00003 with zero weight decay, and summed mean squared errors in codes and pixels. We reset the observation window and page clock every 500 ticks. We kept the predictor weights and both moments across episodes. The newest complete 32-frame window trained once for 680,988 updates over 1,452 episodes. No replay, labels, world ID or phase input entered training.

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

A clean export of `exp/vm-00232` matched the recorded source and configuration hashes, passed all 104 tests and repeated the training run from its registered starting state. Every checkpoint, loss trace, reconstruction and forecast matched the original. The tag also reproduced the summaries, paired decisions, figure, movie and interactive comparison.

## Next

Compare the two lengths of initial alternating training. Then vary how often each direction is revisited during acquisition.
