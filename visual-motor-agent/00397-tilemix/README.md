# vm-00397 · Does the right training weight need to land on the right patch?

**Complete · 2026-12-22.** Source `exp/vm-00397` · [Plan](../tasks/00412-tilemix.md) · [Trainer](../dev/tilemix.py) · [Forecasts](../dev/tilemix_eval.py) · [Scores](../dev/tilemix_scores.py) · [Media](../dev/tilemix_media.py) · [Makefile](Makefile)

**Putting extra weight on the actual winning regions helped on Breakout.** With the same patch selector, ball accuracy was 25.64% for 75/25, 23.45% with shuffled placement and 22.85% for uniform training. Correct placement beat shuffled placement at all six late checks. On Discs, the food difference was just 0.20 points.

[Compare the models on the same histories](/home/user/data/research/visual-motor-agent/exp_00397/comparison.html) at each of ten saves. The viewer samples 32 fixed examples per world independently of performance.

[Watch the forecasts](/home/user/data/research/visual-motor-agent/exp_00397/videos/forecast.mp4) · [Detailed results](/home/user/data/research/visual-motor-agent/exp_00397/summary.json)

![Six-check open scores for the different ways of weighting patches during training](images/accuracy.png)

## What changed

Local uses 75/25 weights, giving the winning model three times the raw weight of the other on that tile. We removed the link between training weight and location in Shuffled. The Shuffled run gets exactly the same numbers of T8 wins, T10 wins and ties at every training step as the original 75/25 run. We randomly place those assignments across the 64 tiles using a new permutation each step. We use the same permutation for both models so the weights still complement each other.

We reconstruct the multiset from the [vm-00396](../00396-patchlearn/README.md) training log. Neither true open answers nor later steps enter learning. This is an offline control using same-step counts from another run. A model's own new predictions can differ from that run. Their actual win counts are reported separately. The shuffle preserves each example's weight histogram before pooling. It can disrupt spatial correlations and change the distribution after pooling.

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
| Shuffled | T8 | 22.08 | 31.39 | 22.17 | 96.86 |
| Shuffled | T10 | 16.80 | 30.48 | 25.14 | 96.66 |
| Shuffled | Whole | 20.55 | 31.04 | 24.51 | 96.94 |
| Shuffled | Hard | 20.45 | 31.84 | 23.45 | 96.83 |

## Paired comparisons

The primary question is whether 75/25 beats Shuffled with the same Hard readout. The plan required a gain of at least two percentage points on the primary object in that world, wins at four or more of six late checks and no more than two points lost on its secondary object. Changes are in percentage points with strict wins out of six. All differences use unrounded scores.

| Learning comparison | Readout | Food | Poison | Ball | Paddle |
| --- | ---: | ---: | ---: | ---: | ---: |
| 75/25 minus Shuffled | Hard | +0.20 (3/6) | -0.21 (3/6) | +2.19 (6/6) | -0.11 (0/6) |
| 75/25 minus Shuffled | Whole | +0.35 (4/6) | -0.40 (3/6) | +1.49 (5/6) | -0.18 (1/6) |
| 75/25 minus Shuffled | T10 | +0.59 (5/6) | +1.22 (6/6) | +2.95 (5/6) | -0.15 (2/6) |
| Shuffled minus Uniform | Hard | +0.10 (3/6) | +0.23 (4/6) | +0.60 (4/6) | +0.11 (5/6) |
| Shuffled minus Uniform | Whole | -0.06 (2/6) | -0.02 (1/6) | +0.93 (5/6) | +0.11 (4/6) |
| Shuffled minus Uniform | T10 | +0.27 (5/6) | -0.11 (3/6) | +0.68 (3/6) | +0.03 (2/6) |
| 75/25 minus Uniform | Hard | +0.29 (4/6) | +0.02 (2/6) | +2.79 (6/6) | +0.00 (2/6) |
| 75/25 minus Uniform | Whole | +0.29 (4/6) | -0.42 (2/6) | +2.42 (6/6) | -0.07 (1/6) |
| 75/25 minus Uniform | T10 | +0.85 (5/6) | +1.11 (6/6) | +3.63 (6/6) | -0.11 (2/6) |

Breakout passed the planned test. The gain of 2.19 points over Shuffled cost 0.11 points on the paddle. There were 429 additional ball hits and 297 hits lost across six checks, a net gain of 132 out of 6,030 opportunities. The direction was consistent across all four recordings. The Shuffled advantage over Uniform was smaller at 0.60 points. The correctly placed weights also helped T10 alone, adding 2.95 points over Shuffled with five wins in six checks.

Discs failed the test. Food improved in three of six checks. The small gain varied in direction across recordings. Poison fell by 0.21 points.

### All checkpoints with Hard

| Ticks | Food Uniform | Food 75/25 | Food Shuffled | Ball Uniform | Ball 75/25 | Ball Shuffled |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 8.98 | 8.98 | 8.98 | 19.30 | 19.30 | 19.30 |
| 500 | 22.75 | 22.80 | 22.27 | 15.52 | 17.61 | 15.62 |
| 3,000 | 17.92 | 19.82 | 18.99 | 23.08 | 26.87 | 22.69 |
| 6,000 | 21.73 | 23.68 | 22.02 | 20.20 | 22.59 | 21.99 |
| 9,000 | 23.83 | 24.71 | 24.37 | 19.80 | 22.49 | 19.60 |
| 12,000 | 17.77 | 17.58 | 18.75 | 16.22 | 19.20 | 15.42 |
| 15,000 | 19.63 | 20.07 | 20.17 | 23.28 | 25.77 | 24.38 |
| 18,000 | 16.31 | 16.99 | 15.67 | 25.27 | 28.76 | 25.87 |
| 21,000 | 23.34 | 23.88 | 22.85 | 32.74 | 35.52 | 35.12 |
| 24,000 | 21.24 | 20.65 | 20.90 | 19.80 | 22.09 | 20.30 |

### Variation by open recording

The changes in Hard accuracy below are in percentage points.

| Comparison | 1001 | 3001 | 3002 | 3003 |
| --- | ---: | ---: | ---: | ---: |
| 75/25 vs Shuffled food | 0.88 | -0.65 | 0.26 | 0.29 |
| 75/25 vs Shuffled ball | 1.39 | 2.34 | 2.28 | 2.74 |

### Matched targets and missed detections

Fixed counts targets where only the first condition hit. Lost counts targets where only the reference hit. We pair each target with itself at the same late save.

| Comparison | Object | Fixed | Lost | Both hit | Both wrong |
| --- | ---: | ---: | ---: | ---: | ---: |
| 75/25 vs Shuffled | food | 503 | 479 | 2,034 | 9,272 |
| 75/25 vs Shuffled | poison | 581 | 607 | 3,305 | 7,795 |
| 75/25 vs Shuffled | ball | 429 | 297 | 1,117 | 4,187 |
| 75/25 vs Shuffled | paddle | 14 | 21 | 5,928 | 181 |

Missing rates for Hard count only absent detections. A detection too far away also fails the hit test.

| Learning | Food | Poison | Ball | Paddle |
| --- | ---: | ---: | ---: | ---: |
| Uniform | 15.70 | 11.30 | 65.77 | 1.82 |
| 75/25 | 14.46 | 10.41 | 62.29 | 1.86 |
| Shuffled | 15.59 | 11.09 | 65.52 | 1.86 |

## How much did each model contribute?

Train reports T10's percentage of actual training wins across all 64 tiles, including under Uniform where those wins have no effect. Whole and Hard give T10's share of whole images or tiles across the six late open checks. Both counts histories using both predictors under Hard. Agreement asks how often the local winner also made the closer +8 tile, comparing squared errors on rounded images and excluding ties in either contest. Difference measures mean absolute disagreement between T8 and T10 in gray levels out of 255.

| World | Learning | Train % | Whole % | Hard % | Both % | Agreement % | Difference |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Discs | Uniform | 44.27 | 35.32 | 43.24 | 100.00 | 51.70 | 5.10 |
| Discs | 75/25 | 47.69 | 41.73 | 46.36 | 100.00 | 51.43 | 6.36 |
| Discs | Shuffled | 44.31 | 36.02 | 43.82 | 100.00 | 51.73 | 5.12 |
| Breakout | Uniform | 51.44 | 43.05 | 55.16 | 100.00 | 54.36 | 0.77 |
| Breakout | 75/25 | 51.78 | 44.56 | 56.49 | 100.00 | 55.33 | 0.82 |
| Breakout | Shuffled | 51.56 | 43.39 | 55.84 | 100.00 | 54.82 | 0.79 |

On Breakout, both predictors contributed to every late patch forecast in all three conditions. Correct placement helped even without assembling images from patches. T10 on its own with 75/25 reached 28.09%, above the 25.64% for the patch selector. This is evidence that spatial placement matters during learning in this setting. The control cannot distinguish alignment with model wins from other properties lost in shuffling, such as contiguous regions and the weights after latent pooling.

## Matching and verification

Each world starts separately from the same pair and frozen [vm-00222](../00222-duration/README.md) vision. Each model uses four real frames per grid, 24 observed frames and eight joint future frames. The original 12 visits of 2,000 ticks from seed 409 supply 23,628 legal windows, with no windows spanning resets. Each predictor has separate fresh AdamW state at 0.00003 with zero weight decay. There is no training replay.

We authenticated the original vm-00396 control files, recounted the control scores and checked training frame hashes, initial forecasts and observed errors. Ordinary AdamW reproduced the first twelve updates of each new run, including graph replay and both optimizer moments. We checked all 23,628 per-step assignment histograms in each world against the original 75/25 logs. Random placement uses NumPy with seed inputs 412 and the world index. The stored assigned arrays contain the maps used for training. The scoring code reconstructs the selected images and verifies the project detectors on each target. The closed exam stayed sealed.

This comparison has one starting pair, one training sequence per world and no world switching. The six saves are correlated. A small difference cannot establish equivalence.

From this directory with the project environments and archives for vm-00222, vm-00391 and vm-00396, run

```sh
export OUT="$(mktemp -d)"
make test run CARD=1
```

Training used CARD=1 and evaluation EVAL_CARD=0. Evaluation read saved weights as they became available. The Makefile reproduces the same steps sequentially. The archive contains model snapshots, training counts, selected images, pair forecasts and score details. Control images remain in the vm-00396 archive.

A clean export of `exp/vm-00397` matched the source manifest and passed 12 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Check the result on a fresh stream and compare against shifting the whole training map by a random offset that preserves its spatial structure. Keep T10 as an individual readout alongside the causal selectors.
