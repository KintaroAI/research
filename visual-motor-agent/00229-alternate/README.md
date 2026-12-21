# vm-00229 · Can switching every 500 ticks teach both directions?

**Complete · 2026-12-21.** Source `exp/vm-00229` · [Plan](../tasks/00244-alternate.md) · [Schedule](../dev/switch_train.py) · [Training](../dev/shift_train.py) · [Evaluation](../dev/shift_eval.py) · [Scoring](../dev/switch_scores.py) · [Audit](../dev/switch_check.py) · [Makefile](Makefile)

**After 96k ticks the predictor still favored the most recent direction.** Over one 500-tick leftward episode, rightward accuracy fell from 25.84% to 10.72% while leftward accuracy rose from 11.26% to 27.51%. At the end only 54 of 14,336 cells (0.38%) were correct for both histories.

[Compare histories](/home/user/data/research/visual-motor-agent/exp_00229/comparison.html) · [Watch the video](/home/user/data/research/visual-motor-agent/exp_00229/videos/forecast.mp4) · [Paired counts](/home/user/data/research/visual-motor-agent/exp_00229/pairs.json) · [Full scores](/home/user/data/research/visual-motor-agent/exp_00229/summary.json)

![The two directions for identical current pages at the last two saved checkpoints](images/forecast.png)

## Test

We used the same seed, starting grids and total exposure as [48k moving right](../00226-shift/README.md) followed by [48k moving left](../00228-reverse/README.md), stopping before that study's return phase. We changed the order of directions. The direction alternated every 500 ticks, starting with a rightward episode. Over 192 episodes the model observed each direction for 48k ticks. At every 24k interval we saved before and after the last leftward episode.

The model sees 24 frames and predicts eight together. Each page contains all 16 letters from a to p. Every seven frames they move one position around a single ring in reading order. The two histories finish on identical grids and show opposite movements. At +7 every letter has moved exactly once. A correct pair requires the model to give two different correct answers for the same cell. Always choosing the same direction gets zero pairs right.

Each save covers the same 128 held-out grids × seven ages × 16 positions. The 14,336 matched positions come from 896 pages per direction. The seven ages of a page are correlated. R and L indicate right and left. Last is the direction of the episode just completed. Both pages counts grids with every cell correct under both histories. Common R and Common L count the fractions where the model gives the indicated shift for both histories. Clear hits require a correct letter within 20% of the ink-to-paper contrast in pixel RMSE.

| Ticks | Last | Right % | Left % | Both % | Both clear % | Both pages | Common R % | Common L % |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | — | 0.17 | 0.22 | 0.00 | 0.00 | 0 | 0.10 | 0.14 |
| 23500 | R | 5.56 | 2.89 | 0.13 | 0.03 | 0 | 2.61 | 1.37 |
| 24000 | L | 3.38 | 3.96 | 0.03 | 0.00 | 0 | 1.53 | 1.81 |
| 47500 | R | 15.28 | 1.61 | 0.04 | 0.01 | 0 | 14.22 | 1.37 |
| 48000 | L | 1.86 | 9.04 | 0.01 | 0.00 | 0 | 1.62 | 8.19 |
| 71500 | R | 11.28 | 2.83 | 0.02 | 0.01 | 0 | 10.26 | 2.59 |
| 72000 | L | 3.82 | 9.53 | 0.00 | 0.00 | 0 | 3.41 | 8.82 |
| 95500 | R | 25.84 | 11.26 | 0.39 | 0.09 | 0 | 21.23 | 8.80 |
| 96000 | L | 10.72 | 27.51 | 0.38 | 0.10 | 0 | 8.64 | 23.31 |

## Reading the result

By 96k the blocked model had 0.26% right and 84.47% left, with 17 paired hits (0.12%). Alternation raised the weaker score to 10.72% and cut the stronger one to 27.51%. The 54 paired hits are close to the 56 expected from two independent uniform guesses among 16 letters. The model's errors are correlated, so this is a reference value only.

The model gave the right-shift answer under both histories in 21.23% of cells at 95.5k. After 500 left ticks that fraction fell to 8.64% while common left answers rose from 8.80% to 23.31%. The higher-scoring direction also flipped across each earlier checkpoint pair. Each time it matched the direction trained most recently. The histories supplied enough evidence to solve the task, but this model rarely used that evidence successfully in both directions at the same cell. Neither direction was established at both final checks. This measures difficulty acquiring both rules together. It cannot quantify forgetting of an already acquired pair of skills.

The lowest accuracy across the last two checks was 10.72% on the right at tick 96000. The lower joint score was 0.38%.

**Reliable use of direction failed.** This requires acquisition in each direction and 25% paired hits at each of the last two checks. Acquisition requires ten percentage points above all three baselines (copy, 6.25% uniform and initialization) and two points above initial clear hits. **Strong performance failed.** This requires 70% per direction and 60% joint at both checks.

## Timing and legibility

At +1 the same page often persists, so copying gets 85.71% right. Copy scores zero at +7. First shift measures the first actual change, at +7 minus the page age. Clear hits, exact pages out of 896, last-page matches and opposite-shift matches use +7.

| Ticks | Test | +1 % | First shift % | +7 % | Clear hits % | Pages | Copy % | Opposite % |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 95500 | R | 65.37 | 17.29 | 25.84 | 16.60 | 0 | 4.00 | 10.62 |
| 95500 | L | 56.39 | 7.67 | 11.26 | 6.45 | 0 | 2.34 | 24.09 |
| 96000 | R | 56.72 | 7.44 | 10.72 | 6.10 | 0 | 2.74 | 27.01 |
| 96000 | L | 66.02 | 18.23 | 27.51 | 18.12 | 0 | 4.99 | 10.25 |

Each age has 2,048 paired cells, or 128 paired pages. At age 0 the page just changed. At age 6 it will change on the next tick.

| Ticks | Age | Right % | Left % | Both % | Both clear % | Both pages |
|---|---|---:|---:|---:|---:|---:|
| 95500 | 0 | 9.86 | 5.91 | 0.49 | 0.05 | 0 |
| 95500 | 1 | 23.29 | 10.40 | 1.32 | 0.29 | 0 |
| 95500 | 2 | 29.35 | 12.21 | 0.68 | 0.15 | 0 |
| 95500 | 3 | 30.91 | 12.94 | 0.05 | 0.05 | 0 |
| 95500 | 4 | 30.71 | 13.28 | 0.05 | 0.00 | 0 |
| 95500 | 5 | 30.66 | 13.13 | 0.15 | 0.10 | 0 |
| 95500 | 6 | 26.07 | 10.94 | 0.00 | 0.00 | 0 |
| 96000 | 0 | 6.01 | 10.25 | 0.39 | 0.10 | 0 |
| 96000 | 1 | 9.33 | 26.46 | 1.51 | 0.34 | 0 |
| 96000 | 2 | 11.33 | 32.57 | 0.44 | 0.15 | 0 |
| 96000 | 3 | 12.74 | 30.57 | 0.05 | 0.00 | 0 |
| 96000 | 4 | 12.99 | 31.10 | 0.10 | 0.05 | 0 |
| 96000 | 5 | 12.70 | 31.20 | 0.10 | 0.00 | 0 |
| 96000 | 6 | 9.96 | 30.42 | 0.05 | 0.05 | 0 |

The same frozen encoder and decoder recover 89.57% right and 89.38% left given the true future clips. This misses the 95% vision target. It measures reconstruction separately from forecasting. One seed and one rule give an exploratory result. The open grids were checked for overlap with all training pages up to rotation. The final exam stayed closed.

## Reproduction

A fresh six-layer seed 1 predictor used [frozen vision](../00222-duration/README.md), AdamW at 0.00003 with zero weight decay, and summed mean squared errors in codes and pixels. We reset the observation window and page clock every 500 ticks. We kept the predictor weights and both moments across episodes. The newest complete 32-frame window trained once for 90,048 updates over 192 episodes. No replay, labels, world ID or phase input entered training.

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

A clean export of `exp/vm-00229` matched the recorded source and configuration hashes, passed all 97 tests and repeated the training run from its registered starting state. Every checkpoint, loss trace, reconstruction and forecast matched the original. The tag also reproduced the summaries, paired decisions, figure, movie and interactive comparison.

## Next

Extend the same stream to 480k ticks. Verify the 96k prefix, then check whether paired accuracy improves after longer exposure. A further control can alternate individual updates on two live streams while preserving every training window.
