# vm-00237 · Does decay toward slow weights help?

**Complete · 2026-12-21.** Source `exp/vm-00237` · [Plan](../tasks/00252-memory.md) · [Schedule](../dev/switch_train.py) · [Training](../dev/shift_train.py) · [Evaluation](../dev/shift_eval.py) · [Scoring](../dev/switch_scores.py) · [Audit](../dev/switch_check.py) · [Makefile](Makefile)

**The lower joint score across the final two saves was 0.20% with fast and slow weights, versus 57.76% with ordinary training.** The predictor fell short of the joint reliability criterion. At 480,000 ticks the +7 scores were 0.29% right, 89.96% left and 0.20% correct for both histories.

[Compare histories](/home/user/data/research/visual-motor-agent/exp_00237/comparison.html) · [Watch the video](/home/user/data/research/visual-motor-agent/exp_00237/videos/forecast.mp4) · [Paired counts](/home/user/data/research/visual-motor-agent/exp_00237/pairs.json) · [Full scores](/home/user/data/research/visual-motor-agent/exp_00237/summary.json)

![The two directions for identical current pages at the last two saved checkpoints](images/forecast.png)

## Test

Use the same starting grids, direction sequence and checkpoints as [vm-00234](../00234-visits-4000/README.md). After each AdamW update, move the slow vector toward the provisional weights with a half-life of 3,000 updates. Shrink the difference from that slow vector with a 1,000-update half-life. Evaluate and train with the resulting sum of slow and fast components. Both Adam moments persist. The frozen encoder and decoder stay unchanged.

The model sees 24 frames and predicts eight together. Each page contains all 16 letters from a to p. Every seven frames they move one position around a single ring in reading order. The two histories finish on identical grids and show opposite movements. At +7 every letter has moved exactly once. A correct pair requires the model to give two different correct answers for the same cell. Always choosing the same direction gets zero pairs right.

Each save covers the same 128 held-out grids × seven ages × 16 positions. The 14,336 matched positions come from 896 pages per direction. The seven ages of a page are correlated. R and L indicate right and left. Last is the direction of the episode just completed. Both pages counts grids with every cell correct under both histories. Common R and Common L count the fractions where the model gives the indicated shift for both histories. Clear hits require a correct letter within 20% of the ink-to-paper contrast in pixel RMSE.

| Ticks | Last | Right % | Left % | Both % | Both clear % | Both pages | Common R % | Common L % |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | — | 0.17 | 0.22 | 0.00 | 0.00 | 0 | 0.10 | 0.14 |
| 92000 | R | 2.29 | 1.10 | 0.00 | 0.00 | 0 | 0.35 | 0.23 |
| 96000 | L | 1.41 | 17.85 | 0.13 | 0.01 | 0 | 0.10 | 0.90 |
| 188000 | R | 2.18 | 1.74 | 0.07 | 0.03 | 0 | 0.27 | 0.18 |
| 192000 | L | 1.47 | 22.93 | 0.38 | 0.10 | 0 | 0.10 | 0.82 |
| 284000 | R | 4.87 | 5.48 | 0.14 | 0.04 | 0 | 1.10 | 1.39 |
| 288000 | L | 0.48 | 84.51 | 0.24 | 0.13 | 0 | 0.01 | 0.22 |
| 380000 | R | 11.89 | 5.96 | 0.72 | 0.24 | 0 | 1.27 | 0.78 |
| 384000 | L | 0.32 | 89.49 | 0.19 | 0.06 | 0 | 0.01 | 0.14 |
| 476000 | R | 44.42 | 4.62 | 1.97 | 0.79 | 0 | 1.42 | 0.43 |
| 480000 | L | 0.29 | 89.96 | 0.20 | 0.13 | 0 | 0.00 | 0.11 |

## Reading the result

Compared with [vm-00234](../00234-visits-4000/README.md), the lower joint score was 57.56 percentage points lower. This is a material decline. This single schedule was chosen using the earlier results. A change could reflect altered effective learning speed as well as consolidation. No reward or direction signal controlled the transfer. All tests used the live predictor. A separate test of slow weights alone would address a different question.

Slow weights started with a Euclidean norm of 84.9796. The fast component started at zero. At the last save the slow norm was 87.4187 and the fast norm was 1.0546, or 1.21% of the slow norm. Both components were finite at every save. Norms describe parameter changes, without measuring how much knowledge each component contains.

At 480,000 ticks, the model solved both histories for 28 of 14,336 cells and 0 of 896 whole grids. The highest observed joint rate was 1.97% at tick 476,000. At the final save, the two histories received the same rightward answer in 0.00% of cells and the same leftward answer in 0.11%. Across display ages, paired accuracy ranged from 0.00% to 0.93%.

The lowest accuracy across the last two checks was 0.29% on the right at tick 480000. The lower joint score was 0.20%.

**Reliable use of direction failed.** This requires acquisition in each direction and 25% paired hits at each of the last two checks. Acquisition requires ten percentage points above all three baselines (copy, 6.25% uniform and initialization) and two points above initial clear hits. **Strong performance failed.** This requires 70% per direction and 60% joint at both checks.

At 476,000 ticks the acquisition results were right pass and left fail. At 480,000 ticks the acquisition results were right fail and left pass.

## Timing and legibility

At +1 the same page often persists, so copying gets 85.71% right. Copy scores zero at +7. First shift measures the first actual change, at +7 minus the page age. Clear hits, exact pages out of 896, last-page matches and opposite-shift matches use +7.

| Ticks | Test | +1 % | First shift % | +7 % | Clear hits % | Pages | Copy % | Opposite % |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 476000 | R | 71.93 | 30.11 | 44.42 | 33.52 | 0 | 4.47 | 1.23 |
| 476000 | L | 47.98 | 3.63 | 4.62 | 2.70 | 0 | 1.72 | 1.85 |
| 480000 | R | 37.05 | 0.52 | 0.29 | 0.17 | 0 | 0.77 | 0.24 |
| 480000 | L | 80.66 | 64.00 | 89.96 | 86.10 | 686 | 4.32 | 0.24 |

Each age has 2,048 paired cells, or 128 paired pages. At age 0 the page just changed. At age 6 it will change on the next tick.

| Ticks | Age | Right % | Left % | Both % | Both clear % | Both pages |
|---|---|---:|---:|---:|---:|---:|
| 476000 | 0 | 12.26 | 3.81 | 0.59 | 0.05 | 0 |
| 476000 | 1 | 41.31 | 4.20 | 1.56 | 0.68 | 0 |
| 476000 | 2 | 53.32 | 4.79 | 2.73 | 1.42 | 0 |
| 476000 | 3 | 56.20 | 4.44 | 2.15 | 0.93 | 0 |
| 476000 | 4 | 57.03 | 4.64 | 2.49 | 1.03 | 0 |
| 476000 | 5 | 54.93 | 4.25 | 2.44 | 0.98 | 0 |
| 476000 | 6 | 35.89 | 6.25 | 1.86 | 0.44 | 0 |
| 480000 | 0 | 1.03 | 35.16 | 0.39 | 0.05 | 0 |
| 480000 | 1 | 0.05 | 99.51 | 0.05 | 0.05 | 0 |
| 480000 | 2 | 0.00 | 100.00 | 0.00 | 0.00 | 0 |
| 480000 | 3 | 0.00 | 100.00 | 0.00 | 0.00 | 0 |
| 480000 | 4 | 0.00 | 100.00 | 0.00 | 0.00 | 0 |
| 480000 | 5 | 0.00 | 100.00 | 0.00 | 0.00 | 0 |
| 480000 | 6 | 0.93 | 95.07 | 0.93 | 0.78 | 0 |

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

A clean export of `exp/vm-00237` matched the recorded source and configuration hashes, passed all 110 tests and repeated the training run from its registered starting state. Every checkpoint, loss trace, reconstruction and forecast matched the original. The tag also reproduced the summaries, paired decisions, figure, movie and interactive comparison.

## Next

Compare this rule with an ordinary predictor at a lower learning rate before ascribing any gains specifically to consolidation.
