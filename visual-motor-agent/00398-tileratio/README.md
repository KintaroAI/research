# vm-00398 · Does stronger competition improve motion prediction?

**Complete · 2026-12-22.** Source `exp/vm-00398` · [Plan](../tasks/00413-tileratio.md) · [Trainer](../dev/tilemix.py) · [Forecasts](../dev/tilemix_eval.py) · [Scores](../dev/tilemix_scores.py) · [Media](../dev/tilemix_media.py) · [Makefile](Makefile)

**Stronger competition helped Breakout and hurt Discs.** Across the last six checks, 100/0 reached 29.80% ball accuracy, up from 25.64% with 75/25. Food accuracy fell from 20.65% to 5.44%. The intermediate 90/10 ratio moved both scores in the same directions. This makes 75/25 the safer common choice among the three competitive settings.

[Compare the models on the same histories](/home/user/data/research/visual-motor-agent/exp_00398/comparison.html) at each of ten saves. The viewer samples 32 fixed examples per world independently of performance.

[Watch the forecasts](/home/user/data/research/visual-motor-agent/exp_00398/videos/forecast.mp4) · [Detailed results](/home/user/data/research/visual-motor-agent/exp_00398/summary.json)

![Six-check open scores for the different ways of weighting patches during training](images/accuracy.png)

## What changed

We repeated [vm-00396](../00396-patchlearn/README.md) with more emphasis on each model's winning tiles. Local in the chart means 75/25. We compared 90/10 and 100/0 with the original 75/25 and uniform training. The ratios describe relative weights for winning versus losing a tile within one predictor's loss. They do not divide model parameters or prescribe the size of each parameter update.

At 100/0 a model receives no direct loss on a tile it lost. All positions still participate in attention and the decoder's receptive fields overlap. A latent site can receive nonzero weight from a neighboring winning tile. If a predictor loses all 64 tiles, it keeps its current weights, optimizer moments and clock.

Uniform gives every location equal weight. Competitive training compares the predictors' errors against the training target after all eight frames arrive, averaging squared pixel errors over each block of 8 × 8 pixels and over time. Each model's weights are normalized to mean one when nonempty. Exact ties split equally. A 2 × 2 average of tile weights scales each latent site's loss. The map is detached from backpropagation.

## Forecasts eight ticks ahead

Both original [vm-00391](../00391-tencontest/README.md) Transformers T8 and T10 predict on every example. To select a forecast, test each model on predicting observed frames 17–24 from 1–16. **Whole** uses the lower-error predictor everywhere. **Hard** chooses the lower-error predictor separately in each 8 × 8 tile. Ties fall back to Whole, then T8. Both models forecast the future from all 24 observations. No answers or world labels enter selection. We also score each model by itself.

We count a hit if the object is detected within two pixels of its actual center. Each open check covers 1,024 histories per world with 2,048 targets per disc type, 1,005 eligible balls and 1,024 paddles. The percentages below average 9k, 12k, 15k, 18k, 21k and 24k ticks. These checks repeat the same questions.

| Learning | Readout | Food | Poison | Ball | Paddle |
| --- | ---: | ---: | ---: | ---: | ---: |
| Uniform | T8 | 22.13 | 31.45 | 22.01 | 96.70 |
| Uniform | T10 | 16.53 | 30.59 | 24.46 | 96.63 |
| Uniform | Whole | 20.61 | 31.05 | 23.58 | 96.83 |
| Uniform | Hard | 20.35 | 31.61 | 22.85 | 96.71 |
| 75/25 | T8 | 22.55 | 29.44 | 23.76 | 96.81 |
| 75/25 | T10 | 17.38 | 31.70 | 28.09 | 96.52 |
| 75/25 | Whole | 20.90 | 30.64 | 26.00 | 96.76 |
| 75/25 | Hard | 20.65 | 31.62 | 25.64 | 96.71 |
| 90/10 | T8 | 21.36 | 28.40 | 26.83 | 96.73 |
| 90/10 | T10 | 14.49 | 29.79 | 29.95 | 96.31 |
| 90/10 | Whole | 17.41 | 29.46 | 28.66 | 96.71 |
| 90/10 | Hard | 13.83 | 29.27 | 28.11 | 96.70 |
| 100/0 | T8 | 16.13 | 25.26 | 27.93 | 96.89 |
| 100/0 | T10 | 11.18 | 27.95 | 32.22 | 96.04 |
| 100/0 | Whole | 11.59 | 27.61 | 30.36 | 96.53 |
| 100/0 | Hard | 5.44 | 25.91 | 29.80 | 96.70 |

## Paired comparisons

The plan compared each stronger ratio with 75/25 using Hard. A promising ratio must gain at least two points on that world's primary object, win at four or more late checks and lose at most two points on the secondary object. To recommend it, we also required a two-point gain against Uniform Whole. Changes are in percentage points with strict wins out of six. All differences use unrounded scores.

| Learning comparison | Readout | Food | Poison | Ball | Paddle |
| --- | ---: | ---: | ---: | ---: | ---: |
| 90/10 minus 75/25 | Hard | -6.81 (0/6) | -2.35 (0/6) | +2.47 (6/6) | -0.02 (2/6) |
| 90/10 minus 75/25 | Whole | -3.49 (0/6) | -1.18 (0/6) | +2.65 (6/6) | -0.05 (3/6) |
| 90/10 minus 75/25 | T10 | -2.89 (0/6) | -1.90 (0/6) | +1.86 (5/6) | -0.21 (1/6) |
| 100/0 minus 75/25 | Hard | -15.20 (0/6) | -5.71 (0/6) | +4.16 (6/6) | -0.02 (2/6) |
| 100/0 minus 75/25 | Whole | -9.31 (0/6) | -3.03 (0/6) | +4.36 (6/6) | -0.23 (0/6) |
| 100/0 minus 75/25 | T10 | -6.20 (0/6) | -3.75 (0/6) | +4.13 (6/6) | -0.47 (0/6) |
| 90/10 minus Uniform | Hard | -6.52 (0/6) | -2.34 (0/6) | +5.26 (6/6) | -0.02 (3/6) |
| 90/10 minus Uniform | practical | -6.77 (0/6) | -1.78 (0/6) | +4.53 (6/6) | -0.13 (2/6) |
| 100/0 minus Uniform | Hard | -14.91 (0/6) | -5.70 (0/6) | +6.95 (6/6) | -0.02 (1/6) |
| 100/0 minus Uniform | practical | -15.16 (0/6) | -5.14 (0/6) | +6.22 (6/6) | -0.13 (1/6) |

The practical rows compare a stronger ratio using Hard with Uniform using Whole.

Both stronger ratios passed both Breakout criteria. With Hard they beat 75/25 at all six checks, by 2.47 points on average at 90/10 and 4.16 at 100/0. Paddle accuracy slipped by less than 0.02 points in each case. T10 alone reached 32.22% at 100/0. Even the weaker individual ball predictor, T8, improved by 4.16 points over its own 75/25 score.

Both ratios failed both Discs criteria. The food losses relative to 75/25 averaged 6.81 and 15.20 points with Hard. Each stronger treatment lost on every late check. Poison also declined.

### All checkpoints with Hard

| Ticks | Food Uniform | Food 75/25 | Food 90/10 | Food 100/0 | Ball Uniform | Ball 75/25 | Ball 90/10 | Ball 100/0 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 8.98 | 8.98 | 8.98 | 8.98 | 19.30 | 19.30 | 19.30 | 19.30 |
| 500 | 22.75 | 22.80 | 16.65 | 9.38 | 15.52 | 17.61 | 17.41 | 17.61 |
| 3,000 | 17.92 | 19.82 | 12.30 | 4.74 | 23.08 | 26.87 | 30.85 | 32.94 |
| 6,000 | 21.73 | 23.68 | 13.96 | 4.69 | 20.20 | 22.59 | 27.36 | 30.65 |
| 9,000 | 23.83 | 24.71 | 21.83 | 11.82 | 19.80 | 22.49 | 25.87 | 28.46 |
| 12,000 | 17.77 | 17.58 | 9.52 | 2.20 | 16.22 | 19.20 | 22.59 | 21.99 |
| 15,000 | 19.63 | 20.07 | 12.60 | 5.42 | 23.28 | 25.77 | 25.97 | 30.95 |
| 18,000 | 16.31 | 16.99 | 9.28 | 3.12 | 25.27 | 28.76 | 30.55 | 33.13 |
| 21,000 | 23.34 | 23.88 | 15.28 | 5.81 | 32.74 | 35.52 | 37.91 | 35.62 |
| 24,000 | 21.24 | 20.65 | 14.50 | 4.30 | 19.80 | 22.09 | 25.77 | 28.66 |

### Variation by open recording

The changes in Hard accuracy below are in percentage points.

| Comparison | 1001 | 3001 | 3002 | 3003 |
| --- | ---: | ---: | ---: | ---: |
| 90/10 vs 75/25 food | -7.19 | -6.77 | -6.61 | -6.67 |
| 90/10 vs 75/25 ball | 4.05 | 1.17 | 1.87 | 2.81 |
| 100/0 vs 75/25 food | -15.72 | -15.17 | -14.71 | -15.20 |
| 100/0 vs 75/25 ball | 3.78 | 3.91 | 4.55 | 4.42 |

### Matched targets and missed detections

Fixed is the number of targets hit only by the first condition. Lost is the number hit only by the reference. We pair each target with itself at the same late save.

| Comparison | Object | Fixed | Lost | Both hit | Both wrong |
| --- | ---: | ---: | ---: | ---: | ---: |
| 90/10 vs 75/25 | food | 464 | 1,301 | 1,236 | 9,287 |
| 90/10 vs 75/25 | poison | 817 | 1,106 | 2,780 | 7,585 |
| 90/10 vs 75/25 | ball | 463 | 314 | 1,232 | 4,021 |
| 90/10 vs 75/25 | paddle | 16 | 17 | 5,925 | 186 |
| 100/0 vs 75/25 | food | 295 | 2,163 | 374 | 9,456 |
| 100/0 vs 75/25 | poison | 957 | 1,659 | 2,227 | 7,445 |
| 100/0 vs 75/25 | ball | 687 | 436 | 1,110 | 3,797 |
| 100/0 vs 75/25 | paddle | 23 | 24 | 5,918 | 179 |

Missing rates for Hard count only absent detections. A detection too far away also fails the hit test.

| Learning | Food | Poison | Ball | Paddle |
| --- | ---: | ---: | ---: | ---: |
| Uniform | 15.70 | 11.30 | 65.77 | 1.82 |
| 75/25 | 14.46 | 10.41 | 62.29 | 1.86 |
| 90/10 | 11.98 | 9.52 | 59.90 | 1.81 |
| 100/0 | 7.62 | 7.40 | 57.63 | 1.86 |

## How much did each model contribute?

Train reports T10's percentage of actual training wins across all 64 tiles, including under Uniform where those wins have no effect. Whole and Hard give T10's share of whole images or tiles across the six late open checks. The Both column shows the share of histories using both predictors under Hard. Agreement asks how often the local winner also made the closer +8 tile, comparing squared errors on rounded images and excluding ties in either contest. Difference measures mean absolute disagreement between T8 and T10 in gray levels out of 255.

| World | Learning | Train % | Whole % | Hard % | Both % | Agreement % | Difference |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Discs | Uniform | 44.27 | 35.32 | 43.24 | 100.00 | 51.70 | 5.10 |
| Discs | 75/25 | 47.69 | 41.73 | 46.36 | 100.00 | 51.43 | 6.36 |
| Discs | 90/10 | 64.69 | 61.33 | 63.64 | 100.00 | 57.49 | 10.78 |
| Discs | 100/0 | 72.38 | 90.38 | 72.53 | 100.00 | 64.29 | 18.22 |
| Breakout | Uniform | 51.44 | 43.05 | 55.16 | 100.00 | 54.36 | 0.77 |
| Breakout | 75/25 | 51.78 | 44.56 | 56.49 | 100.00 | 55.33 | 0.82 |
| Breakout | 90/10 | 52.53 | 43.70 | 55.55 | 100.00 | 55.28 | 0.90 |
| Breakout | 100/0 | 53.61 | 47.46 | 55.48 | 100.00 | 56.46 | 0.97 |

The three quantiles describe the share of training tiles won by a model on a step. Skipped counts steps with zero support, excluding ties. Longest counts consecutive all-loss steps.

| World | Learning | Model | 5th % | Median % | 95th % | Skipped | Longest | Updates |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Discs | 90/10 | T8 | 23.44 | 34.38 | 48.44 | 0 | 0 | 23,628 |
| Discs | 90/10 | T10 | 51.56 | 65.62 | 76.56 | 0 | 0 | 23,628 |
| Discs | 100/0 | T8 | 18.75 | 28.12 | 35.94 | 0 | 0 | 23,628 |
| Discs | 100/0 | T10 | 64.06 | 71.88 | 81.25 | 0 | 0 | 23,628 |
| Breakout | 90/10 | T8 | 23.44 | 46.88 | 73.44 | 0 | 0 | 23,628 |
| Breakout | 90/10 | T10 | 26.56 | 53.12 | 76.56 | 0 | 0 | 23,628 |
| Breakout | 100/0 | T8 | 21.88 | 45.31 | 73.44 | 0 | 0 | 23,628 |
| Breakout | 100/0 | T10 | 26.56 | 54.69 | 78.12 | 0 | 0 | 23,628 |

At 100/0 on Discs, T10 received 72.53% of forecast tiles. Both predictors still won training tiles at every step. Neither skipped an update in either world. On Discs their predictions differed by 18.22 gray levels on average, compared with 6.36 at 75/25. Even though the local choice agreed more often with the predictor that had lower squared error on the +8 tile, the combined food score of 5.44% fell below both individual scores of 16.13% and 11.18%. Choosing one predictor for the entire image recovered some accuracy at 11.59%. Both individual models also deteriorated.

Missing food detections under Hard fell from 14.46% to 7.62% as hit accuracy fell. More predictions were detected in the wrong place. One possibility is that combining different forecasts across tiles breaks moving objects. This test does not identify the cause.

## Matching and verification

Each world starts separately from the same pair and frozen [vm-00222](../00222-duration/README.md) vision. Each model uses four real frames per grid, 24 observed frames and eight joint future frames. The original 12 visits of 2,000 ticks from seed 409 supply 23,628 legal windows, with no windows spanning resets. Each predictor has separate fresh AdamW state at 0.00003 with zero weight decay. There is no training replay.

We authenticated the original vm-00396 control files, recounted the control scores and checked training frame hashes, initial forecasts and observed errors. Ordinary AdamW reproduced the first twelve updates of each new run, including graph replay and both optimizer moments. We checked each optimizer clock against the number of all-loss windows, and tested the empty-mask path with nonzero momentum. Tests also check relative weights, ties and which pixel and latent terms receive a direct gradient. The scoring code reconstructs the selected images and verifies the project detectors on each target. The closed exam stayed sealed.

This comparison has one starting pair, one training sequence per world and no world switching. The six saves are correlated. A small difference cannot establish equivalence.

From this directory with the project environments and archives for vm-00222, vm-00391 and vm-00396, run

```sh
export OUT="$(mktemp -d)"
make test run CARD=1
```

Training used CARD=1 and evaluation EVAL_CARD=0. Evaluation read saved weights as they became available. The Makefile reproduces the same steps sequentially. The archive contains model snapshots, training counts, selected images, pair forecasts and score details. Control images remain in the vm-00396 archive.

A clean export of `exp/vm-00398` matched the source manifest and passed 15 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Test a universal rule that reduces competition when the two forecasts disagree strongly. First use the saved images to check where errors occur relative to tile boundaries, and compare a whole-image selector. Keep 75/25 as the common training reference.
