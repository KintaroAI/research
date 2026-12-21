# vm-00258 · Is quarter-rate AdamW enough without replay?

**Complete · 2026-12-21.** Source `exp/vm-00258` · [Plan](../tasks/00273-no-replay.md) · [Training](../dev/balance_train.py) · [Forecasts](../dev/cross_eval.py) · [Scoring](../dev/no_replay_scores.py) · [Audit](../dev/no_replay_check.py) · [Restart check](../dev/no_replay_verify.py) · [Makefile](Makefile)

**A smaller learning rate delayed forgetting. It did not preserve the old motion skill for a million ticks.** Food accuracy started at 55.91%, was 54.35% at 240,000 letter ticks and fell to 28.37% by one million. With replay at the same learning rate it ended at 59.52%. The two predictors finished only three correct letter cells apart.

[Interactive comparison](/home/user/data/research/visual-motor-agent/exp_00258/comparison.html) · [Watch predictions](/home/user/data/research/visual-motor-agent/exp_00258/videos/forecast.mp4) · [Accuracy chart](/home/user/data/research/visual-motor-agent/exp_00258/images/accuracy.png) · [Open scores and counts](/home/user/data/research/visual-motor-agent/exp_00258/summary.json)

![Accuracy over a million letter ticks with and without replay](images/accuracy.png)

## What the comparison isolates

At 240,000 letter ticks [a smaller learning rate alone](../00249-quarter/README.md) retained 54.35% food accuracy, close to the starting 55.91%. [The same rate with replay](../00257-recovery/README.md) reached 59.52% after a million letter ticks. We tested how far the lower rate would go on its own.

QuarterLong used ordinary AdamW at 0.0000075 for 2,000 consecutive episodes of the familiar letter shift A. It received no Discs training after the fork. The matched Quarter run used identical A episodes and a 1,000-tick reminder of old Discs observations after every 40,000 A ticks. We read Quarter immediately **before** each reminder. At a million A ticks it had received 24,000 additional stored ticks, or 22,512 extra optimizer updates. The comparison includes this extra computation.

## One million letter ticks

The starting predictor scored 55.91% on food and 88.09% on A. The first two rows hold the optimizer and rate fixed. For context the last two show the [split predictor without replay](../00252-long-dual/README.md) and [with replay](../00257-recovery/README.md), both at 0.00003. All four use the same RTX 4090 and shared starting model.

| Training | Food % | Food hits | Original hits still correct | A % | Letter hits |
| --- | ---: | ---: | ---: | ---: | ---: |
| Quarter rate, no replay | 28.37 | 581 | 496 | 89.28 | 12,799 |
| Quarter rate, replay | 59.52 | 1,219 | 967 | 89.26 | 12,796 |
| Fast and slow, no replay | 17.77 | 364 | 302 | 89.36 | 12,811 |
| Fast and slow, replay | 55.96 | 1,146 | 930 | 89.31 | 12,803 |

Original hits still correct counts how many of the starting predictor’s 1,145 successful food predictions remained correct on the same targets. The full test has 2,048 food targets and 14,336 letter cells.

At a million letter ticks, replay added 638 food hits out of 2,048, a gain of 31.15 percentage points. The model with replay got three fewer letter cells right out of 14,336, a cost of 0.02 points. It had seen 40,000 uninterrupted letter ticks since the most recent reminder.

Without replay, the quarter-rate predictor retained more food accuracy than the split model at its usual rate, 28.37% versus 17.77%. Both lost substantial accuracy. The split comparison changes both the update rule and the learning rate, so it cannot isolate the effect of dividing the weights.

## Retention between visits

Protection requires the minimum measured food score within ten percentage points of the fork (45.91% or higher) and the minimum A score within five (83.09% or higher). Sustained accuracy requires that the mean food score at 840k–1M trails the 240k–400k mean by at most five points. Both windows contain five readings. The minima use the 25 readings from 40,000 through 1,000,000 ticks, excluding the starting model.

| Training | Min food % | Min A % | Early food % | Late food % | Late minus early (points) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Quarter rate, no replay | 28.37 | 87.69 | 51.46 | 32.43 | -19.02 |
| Quarter rate, replay | 56.93 | 87.63 | 60.73 | 58.73 | -2.00 |

For a replay benefit we required at least five more food points at 1M and in the late mean, with no more than five points lost on A at 1M. Differences use unrounded counts.

Without replay, the model failed both tests. The first measured food score below the 45.91% floor was 45.61% at 520,000 ticks, down from 46.97% at 480,000. Its late mean fell 19.02 points below its early mean. The minimum shift score stayed at 87.69%.

Replay passed the benefit test. Its first measured lead of at least five points came at 200,000 ticks, when it led by 5.32 points. It led by 26.30 points on average over the final five readings and by 31.15 points at the endpoint. Its own early-to-late mean fell 2.00 points. The effect here is for this particular schedule, sample of old episodes and training seed.

## Same targets at the endpoint

| Target | Both correct | No replay only | Replay only | Neither correct |
| --- | ---: | ---: | ---: | ---: |
| Food | 494 | 87 | 725 | 742 |
| Letters | 12,776 | 23 | 20 | 1,517 |

| Recording | Initial food hits | No replay | Replay | Net change with replay |
| --- | ---: | ---: | ---: | ---: |
| 1001 | 282 | 140 | 313 | +173 |
| 3001 | 270 | 144 | 292 | +148 |
| 3002 | 294 | 148 | 304 | +156 |
| 3003 | 299 | 149 | 310 | +161 |

Each recording contributes 512 food targets. They are four tests of the same trained weights.

Of the 1,145 food targets predicted correctly at the fork, the predictor with replay kept 967 correct and the predictor without replay kept 496. On the full food test, the replay predictor got 725 targets right that the other missed, and the reverse occurred on 87 targets. All four recordings favored replay. The interactive comparison includes examples of both outcomes. The first two rows of the image below coincide because the first fixed example is also the first case where replay leads.

![Matched targets and predictions from the two quarter-rate models](images/forecast.png)

## Full quarter-rate trajectory

Time counts A ticks after the shared fork. The first 40,000 ticks precede any replay. Differences are replay minus no replay in percentage points. A threshold crossing is the first observed crossing at this sampling interval.

| A ticks | No replay food % | Replay food % | Food change | No replay A % | Replay A % | A change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 55.91 | 55.91 | +0.00 | 88.09 | 88.09 | +0.00 |
| 40,000 | 56.93 | 56.93 | +0.00 | 87.90 | 87.90 | +0.00 |
| 80,000 | 56.69 | 59.38 | +2.69 | 87.69 | 87.63 | -0.06 |
| 120,000 | 55.86 | 60.84 | +4.98 | 88.02 | 88.09 | +0.06 |
| 160,000 | 55.86 | 60.50 | +4.64 | 88.40 | 88.37 | -0.03 |
| 200,000 | 55.08 | 60.40 | +5.32 | 88.09 | 88.07 | -0.02 |
| 240,000 | 54.35 | 60.11 | +5.76 | 88.01 | 87.97 | -0.03 |
| 280,000 | 52.73 | 61.28 | +8.54 | 87.78 | 87.79 | +0.01 |
| 320,000 | 51.42 | 60.94 | +9.52 | 88.02 | 87.95 | -0.07 |
| 360,000 | 49.66 | 61.52 | +11.87 | 88.71 | 88.43 | -0.27 |
| 400,000 | 49.12 | 59.81 | +10.69 | 89.01 | 88.81 | -0.20 |
| 440,000 | 47.71 | 58.59 | +10.89 | 89.25 | 88.97 | -0.28 |
| 480,000 | 46.97 | 58.89 | +11.91 | 88.94 | 88.83 | -0.12 |
| 520,000 | 45.61 | 58.59 | +12.99 | 89.13 | 89.08 | -0.05 |
| 560,000 | 44.63 | 57.81 | +13.18 | 88.60 | 88.62 | +0.02 |
| 600,000 | 43.60 | 58.74 | +15.14 | 88.99 | 88.90 | -0.10 |
| 640,000 | 42.72 | 58.35 | +15.62 | 89.23 | 89.20 | -0.03 |
| 680,000 | 42.19 | 60.50 | +18.31 | 89.09 | 88.98 | -0.11 |
| 720,000 | 41.02 | 58.79 | +17.77 | 89.22 | 89.26 | +0.04 |
| 760,000 | 39.75 | 58.30 | +18.55 | 89.29 | 89.23 | -0.06 |
| 800,000 | 37.35 | 58.64 | +21.29 | 89.41 | 89.45 | +0.03 |
| 840,000 | 36.43 | 58.54 | +22.12 | 89.22 | 89.24 | +0.03 |
| 880,000 | 34.77 | 59.91 | +25.15 | 89.45 | 89.36 | -0.09 |
| 920,000 | 32.23 | 58.40 | +26.17 | 88.80 | 88.83 | +0.02 |
| 960,000 | 30.37 | 57.28 | +26.90 | 88.99 | 89.13 | +0.14 |
| 1,000,000 | 28.37 | 59.52 | +31.15 | 89.28 | 89.26 | -0.02 |

## Method and checks

The [vm-00241 predictor](../00241-discs/README.md) alternated shifts and Discs for 960,000 ticks on seed 1. We kept its AdamW moments and step 900,480. The [vm-00222 encoder and decoder](../00222-duration/README.md) stayed frozen. One six-layer Transformer observes 24 grayscale 64 × 64 frames and jointly predicts the next eight. On each new complete 32-frame window it takes one optimizer step using pixel and latent mean squared error. No world label or weight decay. A fresh 500-tick episode produces 469 updates. A episodes 1920 through 3919 in order gave 938,000 updates and an ending clock of 1,838,480.

We reran the first 240,000 ticks to obtain the missing 40,000-tick checkpoints. The pre-replay predictors at 40,000 matched, and the 240,000-tick predictor matched vm-00249, including optimizer state. We checked the episode order against the replay trajectory with the Discs episodes removed.

In A, all sixteen letters shift one position to the right in reading order every seven ticks. Letter accuracy counts exact glyphs at +7 over 128 grids, seven display ages and sixteen cells per grid. Food accuracy counts positive template matches within two pixels of the true center at +8. The four open recordings are 1001, 3001, 3002 and 3003. The final exam stayed closed. These are paired comparisons on one training seed. The checkpoints are correlated, and the scoring only detects changes in forecast performance.

## Reproduction

Use the project CPU and GPU Python environments, the archived parent results and the RTX 4090. Run from this directory with a fresh output location.

```sh
export OUT="$(mktemp -d)"
make test parity
make run score
make tables check media
make restart verify
```

The independent CPU audit checks the training record, forecasts and scores. The GPU restart check repeats one episode after every nonterminal checkpoint. The forecast check regenerates the open predictions from the archived weights.

A clean export of `exp/vm-00258` matched the recorded source hashes and passed 290 tests. Verification reused the recorded trajectory. We restarted the first 500 ticks after each of the 25 nonterminal checkpoints. Both loss terms matched exactly on all 11,725 sampled updates. The tagged code reproduced every archived forecast, score, chart, video and gallery, and passed the independent CPU audit.

## Next

Halve each reminder to one 500-tick stored episode while keeping the 40,000-tick spacing and the same quarter learning rate. Use the first episode of each original pair. Compare pre-visit accuracy and the late mean against the full schedule and the no-replay run to measure how much practice is needed.
