# vm-00396 · Do predictors benefit from learning more on the patches they win?

**Complete · 2026-12-22.** Source `exp/vm-00396` · [Plan](../tasks/00411-patchlearn.md) · [Learning](../dev/patchlearn.py) · [Forecasts](../dev/patchlearn_eval.py) · [Scoring](../dev/patchlearn_scores.py) · [Media](../dev/patchlearn_media.py) · [Makefile](Makefile)

**Learning more from winning patches helped on Breakout.** With the same fixed patch selector, ball accuracy rose from 22.85% to 25.64% at +8, ahead at every late check. Discs food improved by only 0.29 points. The strongest ball score came from using the locally trained T10 alone, at 28.09%.

[Inspect the two models, their assignments and the combined images](/home/user/data/research/visual-motor-agent/exp_00396/comparison.html) at any of ten checkpoints. The viewer uses 32 fixed histories per world chosen independently of scores.

[Watch the forecasts](/home/user/data/research/visual-motor-agent/exp_00396/videos/forecast.mp4) · [Detailed results](/home/user/data/research/visual-motor-agent/exp_00396/summary.json)

![Six-check comparison of uniform training and local training on food, poison, ball and paddle](images/accuracy.png)

## What changed during learning?

In [vm-00393](../00393-patchvote/README.md) two models shared almost every image. This time we let the division of work affect what the models learn. We used the same two predictors throughout each run, T8 and T10 from [vm-00391](../00391-tencontest/README.md) at one million ticks. We kept the original four-frame output format, eight predicted frames, 24 observed frames and frozen [vm-00222](../00222-duration/README.md) vision.

* **Uniform** updates both predictors on the whole image. Each independently minimizes its own pixel and latent mean squared errors, added together.
* **Local** compares the two forecasts against a training target once its eight frames are available. On each 8 × 8 pixel tile the model with lower squared error over those frames gets weight 1.5. The loser gets 0.5. Exact ties give both 1. Each model's 64 weights are divided by their mean. Each latent vector receives the average weight of four neighboring tiles. Neither model receives gradients through the choice.

Both models still learn on every legal training tick. A win gives a tile three times the weight of a loss in the same model's objective. It does not guarantee a particular parameter change. The two predictors have separate AdamW state.

## Which predictor supplies the forecast?

For each open history, test each model on predicting frames 17–24 from 1–16. **Whole** takes the predictor with lower error overall. **Hard** takes the winner per 8 × 8 tile, holding the map fixed. Local ties follow Whole and global ties favor T8. Both predictors then forecast from all 24 observations. The answers to the open questions are used only for scoring. The moving map from [vm-00395](../00395-driftmap/README.md) is separate.

Scores below are percentages of eligible objects detected within two pixels eight ticks ahead. T8 and T10 show each model used alone. Six saves from 9k through 24k are averaged, each on the same 1,024 histories per world. There are 2,048 targets of each disc type, 1,005 eligible balls and 1,024 paddles per check.

| Readout | Food Uniform | Food Local | Poison Uniform | Poison Local | Ball Uniform | Ball Local | Paddle Uniform | Paddle Local |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| T8 | 22.13 | 22.55 | 31.45 | 29.44 | 22.01 | 23.76 | 96.70 | 96.81 |
| T10 | 16.53 | 17.38 | 30.59 | 31.70 | 24.46 | 28.09 | 96.63 | 96.52 |
| Whole | 20.61 | 20.90 | 31.05 | 30.64 | 23.58 | 26.00 | 96.83 | 96.76 |
| Hard | 20.35 | 20.65 | 31.61 | 31.62 | 22.85 | 25.64 | 96.71 | 96.71 |

### Did the extra weight help?

Each cell gives the change in percentage points and the number of checkpoints with a strict win.

| Difference | Food | Poison | Ball | Paddle |
| --- | ---: | ---: | ---: | ---: |
| Local Hard minus Uniform Hard | +0.29 (4/6) | +0.02 (2/6) | +2.79 (6/6) | +0.00 (2/6) |
| Local Whole minus Uniform Whole | +0.29 (4/6) | -0.42 (2/6) | +2.42 (6/6) | -0.07 (1/6) |
| Local Hard minus Uniform Whole | +0.04 (3/6) | +0.57 (5/6) | +2.06 (6/6) | -0.11 (0/6) |
| Hard minus Whole under Uniform | -0.25 (2/6) | +0.55 (6/6) | -0.73 (1/6) | -0.11 (0/6) |
| Hard minus Whole under Local | -0.25 (2/6) | +0.98 (6/6) | -0.36 (2/6) | -0.05 (3/6) |

The plan required a Local Hard gain of at least two points over Uniform Hard on the primary skill, food or ball, with at least four wins and at most a two-point loss on poison or paddle respectively. A practical recommendation also requires two points over Uniform Whole on the primary skill.

Breakout passed. Local Hard gained 2.79 points over Uniform Hard with equal paddle accuracy and 2.06 over Uniform Whole. The ball gain over Uniform Hard appeared in all four recordings. Across the six saves there were 210 fewer missing balls and 168 more hits. Discs failed. Its food gain varied in direction across recordings.

Changing the training rule improved both individual predictors on the ball, from 22.01% to 23.76% for T8 and from 24.46% to 28.09% for T10. Local T10 beat Uniform T10 at all six late checks. Using one whole-image winner under Local reached 26.00%. Combining tiles under Local gave back 0.36 points against that choice. The benefit is present even when the patch map is used only during learning. Selecting T10 by its open ball score is a diagnostic. A causal selector would need to identify it without knowing those scores. Differences use unrounded values.

### Consistency over time

| Ticks | Uniform Hard food | Local Hard food | Uniform Whole food | Uniform Hard ball | Local Hard ball | Uniform Whole ball |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 8.98 | 8.98 | 10.16 | 19.30 | 19.30 | 20.60 |
| 500 | 22.75 | 22.80 | 22.41 | 15.52 | 17.61 | 16.52 |
| 3,000 | 17.92 | 19.82 | 17.48 | 23.08 | 26.87 | 23.68 |
| 6,000 | 21.73 | 23.68 | 22.07 | 20.20 | 22.59 | 22.09 |
| 9,000 | 23.83 | 24.71 | 23.54 | 19.80 | 22.49 | 20.60 |
| 12,000 | 17.77 | 17.58 | 18.02 | 16.22 | 19.20 | 16.92 |
| 15,000 | 19.63 | 20.07 | 20.02 | 23.28 | 25.77 | 22.19 |
| 18,000 | 16.31 | 16.99 | 16.21 | 25.27 | 28.76 | 26.57 |
| 21,000 | 23.34 | 23.88 | 24.37 | 32.74 | 35.52 | 34.33 |
| 24,000 | 21.24 | 20.65 | 21.48 | 19.80 | 22.09 | 20.90 |

Mean Local Hard change against Uniform Hard in percentage points by open recording follows.

| Object | 1001 | 3001 | 3002 | 3003 |
| --- | ---: | ---: | ---: | ---: |
| Food | 1.20 | -0.33 | -0.26 | 0.55 |
| Poison | 0.29 | 0.13 | -0.03 | -0.33 |
| Ball | 1.93 | 1.95 | 4.42 | 2.88 |
| Paddle | -0.07 | 0.00 | 0.07 | 0.00 |

### Which individual outcomes changed?

We pair targets across the two Hard forecasts at the same checkpoint. Each target recurs at six saves. The last two columns report the percentage without a detection. Finding the object too far away also counts as an error.

| Object | Fixed by Local | Lost by Local | Both hit | Both wrong | Missing Uniform | Missing Local |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Food | 493 | 457 | 2,044 | 9,294 | 15.70 | 14.46 |
| Poison | 580 | 578 | 3,306 | 7,824 | 11.30 | 10.41 |
| Ball | 413 | 245 | 1,133 | 4,239 | 65.77 | 62.29 |
| Paddle | 14 | 14 | 5,928 | 188 | 1.82 | 1.86 |

## Do the two predictors specialize?

T10's training win rates use all 64 tiles per legal window. First and last are the first and final 2,000-tick visits. T8 takes the remaining non-tied tiles. The same diagnostic is recorded under Uniform, where it has no effect on learning.

| World | Learning | First % | All % | Last % | All ties % |
| --- | ---: | ---: | ---: | ---: | ---: |
| Discs | Uniform | 43.39 | 44.27 | 44.45 | 0.00007 |
| Discs | Local | 46.27 | 47.69 | 46.69 | 0.00000 |
| Breakout | Uniform | 51.42 | 51.44 | 50.96 | 0.00000 |
| Breakout | Local | 52.46 | 51.78 | 51.09 | 0.00000 |

The next table uses the late open checks. The first two percentages show how often T10 was selected globally and its share of the Hard tiles. Both is the percentage of histories that use both models. The next two percentages measure how often the selected predictor had lower squared error on the actual +8 tile. We compare rounded images and exclude tiles tied on observed or future error for both methods. This differs from the pixel-level diagnostic in vm-00395. The final column gives mean absolute disagreement between the two individual forecasts in gray levels out of 255.

| World | Learning | T10 Whole | T10 tiles | Both | Whole correct tile | Hard correct tile | Disagreement |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Discs | Uniform | 35.32 | 43.24 | 100.00 | 51.65 | 51.70 | 5.10 |
| Discs | Local | 41.73 | 46.36 | 100.00 | 50.64 | 51.43 | 6.36 |
| Breakout | Uniform | 43.05 | 55.16 | 100.00 | 50.26 | 54.36 | 0.77 |
| Breakout | Local | 44.56 | 56.49 | 100.00 | 51.20 | 55.33 | 0.82 |

Both predictors contributed to every late Hard forecast. On Breakout the tile winner predicted the lower-error future tile in 55.33% of comparisons under Local, above the 51.20% of Whole. The map still lost on ball accuracy. A tile with an easier background has the same weight in this diagnostic as one containing the ball. On Discs the models diverged more in gray levels while food accuracy changed little. Patch sharing and disagreement alone do not demonstrate complementary object specialists.

## Verification and limits

Each world started separately from the same pair. Both conditions used the same seed 409 streams as [vm-00394](../00394-motiontime/README.md), with twelve 2,000-tick visits, 23,628 sliding updates per predictor and 24,000 ticks. No training replay or world ID entered the models. We used fresh AdamW at 0.00003 without weight decay. We verified frozen vision and checked the first twelve joint updates and optimizer moments against conventional training. Tests verified that the detached weights scale the pixel and latent loss gradients as intended.

The two models matched the original vm-00391 forecasts and observed errors at initialization. Uniform reproduced every corresponding vm-00394 weight snapshot and scored forecast for T8 on Discs and T10 on Breakout. We reconstructed every map and image from the saved components and recounted individual targets against the project readers. The closed exam remained sealed.

This is one continuation per condition, with a fixed pair and separate worlds. It cannot establish retention after a switch, spontaneous selection among ten Transformers, or what would happen with different patch sizes or a learned selector.

From this directory with the project environments and archives for vm-00222, vm-00391 and vm-00394, run

```sh
export OUT="$(mktemp -d)"
make test run CARD=1
```

Training used CARD=1 and forecasting used EVAL_CARD=0. During the experiment evaluation and scoring read completed outputs as they became available. The default commands execute sequentially. Each world and learning folder includes both parameter vectors, training counts, images, maps and optimizer state. The summary includes every score, detection count and paired comparison.

A clean export of `exp/vm-00396` matched the source manifest and passed 5 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Repeat the matched Breakout comparison on a fresh stream, keeping T10 as a prespecified individual readout alongside both causal selectors. A shuffled training map with identical weight distribution could then distinguish an effect of choosing the winning regions from an effect of varying the loss weights.
