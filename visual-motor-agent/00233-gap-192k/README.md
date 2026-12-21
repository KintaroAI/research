# vm-00233 · Can the predictor retain both shifts after 192k alternating ticks?

**Complete · 2026-12-21.** Source `exp/vm-00233` · [Plan](../tasks/00248-gap-192k.md) · [Schedule](../dev/switch_train.py) · [Training](../dev/shift_train.py) · [Evaluation](../dev/shift_eval.py) · [Scoring](../dev/switch_scores.py) · [Audit](../dev/switch_check.py) · [Makefile](Makefile)

**Leftward prediction went from 78.42% to 0.18% during 240k ticks of rightward training.** After 6k ticks back on the left it reached 84.15%. The test of retention ends before those return updates.

[Compare histories](/home/user/data/research/visual-motor-agent/exp_00233/comparison.html) · [Watch the video](/home/user/data/research/visual-motor-agent/exp_00233/videos/forecast.mp4) · [Paired counts](/home/user/data/research/visual-motor-agent/exp_00233/pairs.json) · [Full scores](/home/user/data/research/visual-motor-agent/exp_00233/summary.json)

![The two directions for identical current pages at the last two saved checkpoints](images/forecast.png)

## Test

From identical fresh weights, alternate right and left every episode for 192,000 ticks. Verify the entire prefix at this boundary against [vm-00230](../00230-long-alternation/README.md), including weights, moments, input hashes, losses and forecasts. Then withhold the left direction for 240,000 ticks (480 rightward episodes). Finish with 6,000 ticks back on the left. There is no reset of the predictor or optimizer. Earlier training showed acquisition of both directions by this boundary. The new question is whether that performance survives prolonged exposure to only one direction.

The model sees 24 frames and predicts eight together. Each page contains all 16 letters from a to p. Every seven frames they move one position around a single ring in reading order. The two histories finish on identical grids and show opposite movements. At +7 every letter has moved exactly once. A correct pair requires the model to give two different correct answers for the same cell. Always choosing the same direction gets zero pairs right.

Each save covers the same 128 held-out grids × seven ages × 16 positions. The 14,336 matched positions come from 896 pages per direction. The seven ages of a page are correlated. R and L indicate right and left. Last is the direction of the episode just completed. Both pages counts grids with every cell correct under both histories. Common R and Common L count the fractions where the model gives the indicated shift for both histories. Clear hits require a correct letter within 20% of the ink-to-paper contrast in pixel RMSE.

| Ticks | Last | Right % | Left % | Both % | Both clear % | Both pages | Common R % | Common L % |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | — | 0.17 | 0.22 | 0.00 | 0.00 | 0 | 0.10 | 0.14 |
| 191500 | R | 79.14 | 72.00 | 61.66 | 52.69 | 11 | 3.30 | 1.67 |
| 192000 | L | 71.63 | 78.42 | 60.65 | 49.20 | 7 | 2.02 | 3.64 |
| 192500 | R | 77.91 | 72.79 | 61.02 | 50.29 | 10 | 3.50 | 1.97 |
| 195000 | R | 87.90 | 44.48 | 41.92 | 30.45 | 0 | 15.51 | 0.33 |
| 204000 | R | 89.38 | 2.26 | 1.65 | 0.68 | 0 | 74.71 | 0.06 |
| 240000 | R | 89.20 | 0.25 | 0.13 | 0.07 | 0 | 82.44 | 0.00 |
| 288000 | R | 89.41 | 0.20 | 0.13 | 0.04 | 0 | 80.72 | 0.01 |
| 336000 | R | 89.70 | 0.16 | 0.07 | 0.02 | 0 | 79.99 | 0.00 |
| 384000 | R | 89.71 | 0.20 | 0.13 | 0.06 | 0 | 78.45 | 0.00 |
| 432000 | R | 89.42 | 0.18 | 0.15 | 0.06 | 0 | 77.25 | 0.00 |
| 434000 | L | 4.10 | 18.06 | 0.14 | 0.03 | 0 | 2.65 | 14.38 |
| 438000 | L | 1.14 | 84.15 | 0.43 | 0.25 | 0 | 0.29 | 77.09 |

## Reading the result

The left score was 0.25% after 48k ticks away. By the end of the absence it was 78.24 percentage points lower relative to the start, so it fell below the 16.25% exact-score floor. Its lowest observed value during the absence was 0.16% after 144,000 ticks. That minimum was below the exact-score floor. Rightward accuracy at the start, after 48k and at the end of the absence was 71.63%, 89.20% and 89.42%, respectively.

After 2k ticks back, leftward accuracy reached 18.06%. After 6k it met the return criterion of at least 76.42%. These are scores after further learning. The last pair of saves measures the return phase only. The age and legibility tables also refer to the return. The loss test uses a 16.25% floor on exact hits. Full acquisition also requires clear hits.

With a 480k lead-in, [vm-00232](../00232-gap-480k/README.md) changed from 88.67% to 35.44% over the same duration. The starting skill levels and the exact grids during the interruption differ. This comparison cannot attribute a difference solely to duration.

At 438,000 ticks, the model solved both histories for 62 of 14,336 cells and 0 of 896 whole grids. The highest observed joint rate was 61.66% at tick 191,500. At the final save, the two histories received the same rightward answer in 0.29% of cells and the same leftward answer in 77.09%. Across display ages, paired accuracy ranged from 0.00% to 2.25%.

The lowest accuracy across the last two checks was 1.14% on the right at tick 438000. The lower joint score was 0.14%.

**Reliable use of direction failed.** This requires acquisition in each direction and 25% paired hits at each of the last two checks. Acquisition requires ten percentage points above all three baselines (copy, 6.25% uniform and initialization) and two points above initial clear hits. **Strong performance failed.** This requires 70% per direction and 60% joint at both checks.

At 434,000 ticks the acquisition results were right fail and left pass. At 438,000 ticks the acquisition results were right fail and left pass.

## Timing and legibility

At +1 the same page often persists, so copying gets 85.71% right. Copy scores zero at +7. First shift measures the first actual change, at +7 minus the page age. Clear hits, exact pages out of 896, last-page matches and opposite-shift matches use +7.

| Ticks | Test | +1 % | First shift % | +7 % | Clear hits % | Pages | Copy % | Opposite % |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 434000 | R | 48.47 | 3.19 | 4.10 | 2.53 | 0 | 2.98 | 16.99 |
| 434000 | L | 59.34 | 11.87 | 18.06 | 11.45 | 0 | 4.80 | 3.40 |
| 438000 | R | 37.50 | 1.37 | 1.14 | 0.77 | 0 | 0.75 | 78.81 |
| 438000 | L | 81.18 | 58.55 | 84.15 | 82.06 | 453 | 6.24 | 0.67 |

Each age has 2,048 paired cells, or 128 paired pages. At age 0 the page just changed. At age 6 it will change on the next tick.

| Ticks | Age | Right % | Left % | Both % | Both clear % | Both pages |
|---|---|---:|---:|---:|---:|---:|
| 434000 | 0 | 4.59 | 7.91 | 0.34 | 0.10 | 0 |
| 434000 | 1 | 5.08 | 15.97 | 0.39 | 0.10 | 0 |
| 434000 | 2 | 3.91 | 20.70 | 0.05 | 0.00 | 0 |
| 434000 | 3 | 3.42 | 19.97 | 0.05 | 0.00 | 0 |
| 434000 | 4 | 3.52 | 19.87 | 0.05 | 0.00 | 0 |
| 434000 | 5 | 3.52 | 19.63 | 0.00 | 0.00 | 0 |
| 434000 | 6 | 4.69 | 22.36 | 0.10 | 0.05 | 0 |
| 438000 | 0 | 3.37 | 15.38 | 0.44 | 0.15 | 0 |
| 438000 | 1 | 2.98 | 86.91 | 2.25 | 1.32 | 0 |
| 438000 | 2 | 0.59 | 97.46 | 0.29 | 0.29 | 0 |
| 438000 | 3 | 0.15 | 98.68 | 0.00 | 0.00 | 0 |
| 438000 | 4 | 0.15 | 98.68 | 0.00 | 0.00 | 0 |
| 438000 | 5 | 0.15 | 98.63 | 0.00 | 0.00 | 0 |
| 438000 | 6 | 0.59 | 93.31 | 0.05 | 0.00 | 0 |

The same frozen encoder and decoder recover 89.57% right and 89.38% left given the true future clips. This misses the 95% vision target. It measures reconstruction separately from forecasting. One seed and one rule give an exploratory result. The open grids were checked for overlap with all training pages up to rotation. The final exam stayed closed.

## Reproduction

A fresh six-layer seed 1 predictor used [frozen vision](../00222-duration/README.md), AdamW at 0.00003 with zero weight decay, and summed mean squared errors in codes and pixels. We reset the observation window and page clock every 500 ticks. We kept the predictor weights and both moments across episodes. The newest complete 32-frame window trained once for 410,844 updates over 876 episodes. No replay, labels, world ID or phase input entered training.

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

A clean export of `exp/vm-00233` matched the recorded source and configuration hashes, passed all 104 tests and repeated the training run from its registered starting state. Every checkpoint, loss trace, reconstruction and forecast matched the original. The tag also reproduced the summaries, paired decisions, figure, movie and interactive comparison.

## Next

Compare the two lengths of initial alternating training. Then vary how often each direction is revisited during acquisition.
