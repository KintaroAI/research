# vm-00406 · How much does a Transformer forget in 200,000 ticks away?

**Complete · 2026-12-23.** Source `exp/vm-00406` · [Plan](../tasks/00421-longabsence.md) · [Run](../dev/longabsence.py) · [Training](../dev/ratecontrol.py) · [Optimizer](../dev/salience.py) · [Checks](../dev/longabsence_check.py) · [Recount](../dev/longabsence_recount.py) · [Scores](../dev/longabsence_scores.py) · [Media](../dev/longabsence_media.py) · [Makefile](Makefile)

**Only Random 10% retained the letter rule after 200,000 ticks away. It was also the only method that missed the ball acquisition target.** Ordinary training learned the ball best but lost most of its earlier accuracy on letters and Discs. All four returned to high letter scores once they could practice again.

[Explore all four models and switches](/home/user/data/research/visual-motor-agent/exp_00406/comparison.html)

[Watch the four forecasts](/home/user/data/research/visual-motor-agent/exp_00406/videos/forecast.mp4) · [Detailed results](/home/user/data/research/visual-motor-agent/exp_00406/summary.json)

![Accuracy while away from letters, other skills over time and the return to letters](images/accuracy.png)

## What survives before any relearning?

One million ticks of short visits in [vm-00405](../00405-writebudget/README.md) allowed a return to each world after just 4,000 ticks. In this experiment a model spends **200,000 ticks away from letters**, first learning Discs and then Breakout. The last block shows whether it can recover when new letter boards appear.

All four runs started from the same [P1 predictor](../00241-discs/README.md). Each watched 100k ticks of letter rule A, 100k of Discs, 100k of Breakout and finally 100k more of A. We tested all worlds without learning on the tests. The **300k** score comes immediately before the first new A frame. Scores at **400k** include a full block of renewed practice.

Accuracy is in percent. The drop is the 100k score minus the 300k score in percentage points. The plan requires at least 80% at both ends and a drop of at most ten points to call A retained. LR is learning rate. The two random methods redraw their selection of weights every update.

| Method | After A 100k | After Discs 200k | Before A 300k | Drop | Retained | After return 400k |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 88.63 | 1.40 | 4.14 | 84.49 | No | 89.45 |
| Lower LR | 88.35 | 76.28 | 68.23 | 20.12 | No | 88.78 |
| Random 10% | 88.41 | 88.69 | 87.53 | 0.87 | Yes | 89.13 |
| Random 30% | 88.37 | 74.85 | 62.56 | 25.82 | No | 89.03 |

Ordinary lost 84.49 points. It reached only 1.40% after Discs, then 4.14% after Breakout. Lower LR and Random 30% limited the damage to 20.12 and 25.82 points. Both fell short of the planned 80% minimum. Random 10% fell less than one point, from 88.41% to 87.53%. Its result shows that a smaller fraction of updates can protect this specific rule over the longer absence. Its motion results below show the cost.

## Was the failure temporary?

The minimum is the worst saved A score during the absence. The next columns give the absolute tick of the first observed drop of at least ten or thirty points relative to 100k. A fall of thirty points is our working definition of severe interference. The two five-point columns show the first fall more than five points behind and the first subsequent check within five points or better. These may precede another decline.

The last column gives **ticks of new A practice** until the first saved score within five points of the 100k value. Zero means already there at 300k. A dash means no such observation. Checks are irregular, so timing is bounded by samples.

| Method | Minimum | At tick | Down 10 | Down 30 | Down >5 | Back within 5 | Return ticks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 0.33 | 150,000 | 100,032 | 100,032 | 100,032 | 300,500 | 500 |
| Lower LR | 68.23 | 300,000 | 175,000 | — | 125,000 | 300,032 | 32 |
| Random 10% | 87.53 | 300,000 | — | — | — | — | 0 |
| Random 30% | 62.56 | 300,000 | 175,000 | — | 125,000 | 300,032 | 32 |

Ordinary returned from 4.14% to 81.88% in 100 ticks and 85.09% in 500. Lower LR and Random 30% were already within five points after 32 ticks, our earliest check. New letter boards ruled out repeating the training pages in the same order. Quick recovery is consistent with residual knowledge or fast relearning. Without a control starting from an untrained predictor we cannot tell how much each explanation contributes.

### Letter accuracy at every check

A board of 16 letters shifts right by one cell every seven ticks. We count correct letter identities at +7 on 14,336 positions. The same open questions appear throughout, including while the model is training on motion.

| Tick | Ordinary | Lower LR | Random 10% | Random 30% |
| --- | ---: | ---: | ---: | ---: |
| 0 | 87.11 | 87.11 | 87.11 | 87.11 |
| 500 | 87.54 | 87.64 | 87.71 | 87.57 |
| 2,000 | 87.95 | 88.07 | 87.85 | 87.97 |
| 10,000 | 88.43 | 88.40 | 88.27 | 88.18 |
| 25,000 | 87.93 | 88.00 | 88.33 | 87.97 |
| 50,000 | 88.06 | 88.41 | 88.75 | 88.35 |
| 75,000 | 88.10 | 88.20 | 88.50 | 88.32 |
| 100,000 | 88.63 | 88.35 | 88.41 | 88.37 |
| 100,032 | 1.59 | 87.03 | 88.36 | 87.92 |
| 100,100 | 1.12 | 86.41 | 88.28 | 85.00 |
| 100,500 | 1.46 | 86.36 | 88.26 | 83.82 |
| 101,000 | 1.44 | 86.40 | 88.46 | 83.95 |
| 102,000 | 3.26 | 86.10 | 88.47 | 84.21 |
| 104,000 | 6.72 | 86.36 | 88.56 | 84.14 |
| 110,000 | 7.29 | 86.08 | 88.65 | 84.23 |
| 125,000 | 2.87 | 83.20 | 88.45 | 82.51 |
| 150,000 | 0.33 | 81.86 | 88.85 | 82.04 |
| 175,000 | 0.86 | 77.95 | 88.62 | 78.24 |
| 200,000 | 1.40 | 76.28 | 88.69 | 74.85 |
| 200,032 | 0.86 | 75.82 | 88.68 | 74.53 |
| 200,100 | 1.40 | 75.75 | 88.65 | 73.97 |
| 200,500 | 1.61 | 77.36 | 88.53 | 76.81 |
| 201,000 | 0.65 | 77.32 | 88.46 | 76.99 |
| 202,000 | 0.46 | 76.57 | 88.45 | 76.48 |
| 204,000 | 0.77 | 73.50 | 88.54 | 74.90 |
| 210,000 | 1.51 | 69.89 | 88.59 | 70.13 |
| 225,000 | 4.32 | 70.87 | 88.71 | 69.23 |
| 250,000 | 3.50 | 70.70 | 88.25 | 69.03 |
| 275,000 | 3.60 | 69.59 | 87.79 | 65.22 |
| 300,000 | 4.14 | 68.23 | 87.53 | 62.56 |
| 300,032 | 30.45 | 84.95 | 87.92 | 84.14 |
| 300,100 | 81.88 | 88.63 | 88.58 | 88.96 |
| 300,500 | 85.09 | 88.75 | 89.03 | 88.71 |
| 301,000 | 86.57 | 88.60 | 88.51 | 88.43 |
| 302,000 | 86.93 | 88.38 | 88.55 | 88.32 |
| 304,000 | 87.60 | 88.71 | 88.62 | 88.56 |
| 310,000 | 88.64 | 88.66 | 88.90 | 88.80 |
| 325,000 | 86.80 | 87.48 | 88.00 | 87.72 |
| 350,000 | 88.94 | 89.00 | 89.15 | 89.07 |
| 375,000 | 88.15 | 87.81 | 88.32 | 87.97 |
| 400,000 | 89.45 | 88.78 | 89.13 | 89.03 |

### The first 500 ticks after a switch

Each number is the score 500 ticks after the boundary minus the score at the boundary, in points. Negative numbers are losses. The switch at 100k introduces Discs, 200k introduces Breakout and 300k returns to A.

| Switch | Method | A | Food | Poison | Ball | Paddle |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 100,000 | Ordinary | -87.17 | 10.84 | 13.04 | 0.00 | -3.12 |
| 100,000 | Lower LR | -1.99 | 4.93 | 3.96 | 0.00 | -3.03 |
| 100,000 | Random 10% | -0.15 | 1.66 | 2.05 | 0.00 | -0.39 |
| 100,000 | Random 30% | -4.55 | 6.74 | 4.10 | 0.00 | -2.25 |
| 200,000 | Ordinary | 0.22 | -7.03 | -17.53 | 0.00 | 29.39 |
| 200,000 | Lower LR | 1.08 | -2.00 | -6.01 | 0.00 | 31.25 |
| 200,000 | Random 10% | -0.16 | -0.93 | -4.25 | 0.00 | 29.00 |
| 200,000 | Random 30% | 1.95 | -1.76 | -5.91 | 0.00 | 30.96 |
| 300,000 | Ordinary | 80.95 | 1.51 | 3.42 | -16.12 | -3.91 |
| 300,000 | Lower LR | 20.51 | 6.93 | 3.81 | -1.29 | -1.46 |
| 300,000 | Random 10% | 1.50 | 1.27 | 5.22 | -0.50 | -0.49 |
| 300,000 | Random 30% | 26.15 | 5.81 | 6.88 | -5.97 | -1.56 |

Ordinary crossed the severe threshold by the very first check, just 32 ticks into Discs, falling from 88.63% to 1.59%. We also inspected its saved letter cells with the [glyph reader](../dev/printed_read.py). Blank or tied readings rose from 73 of 14,336 at tick 100,000 to 11,885 at 100,032. At 300k only 436 were blank or tied, yet just 4.14% of positions were correct. By then most cells had a nonblank template as their closest match. This tells us the pattern of errors changed. It does not establish that the predicted letters were legible.

## Do the motion skills survive too?

### Discs

Food and poison use 2,048 center predictions each, eight ticks ahead, scored within two pixels. Practice ends at tick 200k. The last column checks for a decline of at most five points between 200k and 400k. The initial and post-practice levels matter because a model can be stable at a poor score.

| Test | Method | Start | After A | Discs 200k | Breakout 300k | A 400k | Drop | Within 5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Food | Ordinary | 56.84 | 36.67 | 58.79 | 0.68 | 7.23 | 51.56 | No |
| Food | Lower LR | 56.84 | 52.88 | 65.97 | 15.58 | 35.06 | 30.91 | No |
| Food | Random 10% | 56.84 | 56.74 | 65.43 | 44.34 | 50.34 | 15.09 | No |
| Food | Random 30% | 56.84 | 50.78 | 65.67 | 16.75 | 33.89 | 31.79 | No |
| Poison | Ordinary | 63.38 | 43.95 | 64.50 | 3.47 | 8.79 | 55.71 | No |
| Poison | Lower LR | 63.38 | 59.28 | 70.85 | 15.58 | 33.45 | 37.40 | No |
| Poison | Random 10% | 63.38 | 63.38 | 70.12 | 33.25 | 48.05 | 22.07 | No |
| Poison | Random 30% | 63.38 | 60.21 | 69.97 | 16.06 | 36.38 | 33.59 | No |

**No method held either Discs score within five points.** Even Random 10%, the best at the end, lost 15.09 points on food and 22.07 on poison. The sharpest damage appeared after Breakout. During the subsequent A block, both Discs scores rose in all four models, without further Discs practice. For example, Random 30% poison accuracy went from 69.97% to 16.06% to 36.38%. This partial rebound makes it hard to infer permanent erasure from one bad checkpoint.

### Breakout

The 100k Breakout block was the predictor's first chance to learn this world. A hit requires the ball center within two pixels at +8. We require ten percentage points above the higher of copying the most recent frame (0.60%) and the model at 200k, measured at the end of Breakout. There are 1,005 eligible balls.

| Method | Before | Threshold | 200.5k | 210k | 250k | 300k | Acquired | 400k |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 0.00 | 10.60 | 0.00 | 0.80 | 13.83 | 29.85 | Yes | 1.09 |
| Lower LR | 0.00 | 10.60 | 0.00 | 0.00 | 6.97 | 18.21 | Yes | 5.77 |
| Random 10% | 0.00 | 10.60 | 0.00 | 0.00 | 0.20 | 2.69 | No | 0.70 |
| Random 30% | 0.00 | 10.60 | 0.00 | 0.00 | 4.98 | 17.31 | Yes | 3.78 |

The following scores cover the final letter block. Breakout gets only 100k ticks away in this order. Paddle accuracy measures 1,024 positions at +8.

| Test | Method | 300k | 300.5k | 302k | 310k | 350k | 400k | Drop |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ball | Ordinary | 29.85 | 13.73 | 16.92 | 16.92 | 4.48 | 1.09 | 28.76 |
| Ball | Lower LR | 18.21 | 16.92 | 16.42 | 14.33 | 6.77 | 5.77 | 12.44 |
| Ball | Random 10% | 2.69 | 2.19 | 1.89 | 1.49 | 1.00 | 0.70 | 1.99 |
| Ball | Random 30% | 17.31 | 11.34 | 11.64 | 10.35 | 7.36 | 3.78 | 13.53 |
| Paddle | Ordinary | 98.44 | 94.53 | 93.65 | 93.95 | 92.97 | 87.60 | 10.84 |
| Paddle | Lower LR | 97.36 | 95.90 | 96.19 | 96.19 | 97.07 | 96.48 | 0.88 |
| Paddle | Random 10% | 95.80 | 95.31 | 95.41 | 95.21 | 94.43 | 93.75 | 2.05 |
| Paddle | Random 30% | 97.56 | 96.00 | 96.00 | 96.00 | 96.39 | 96.19 | 1.37 |

Ordinary had the best ball score after practice at 29.85%, then fell to 1.09% after the final A block. All three methods that learned the ball ended below 6%. Random 10% lost only 1.99 points because it started at 2.69%. It did learn the paddle, scoring 95.80% after Breakout and 93.75% after A. The contrast between ball and paddle shows why we measure the two objects separately.

### Missing balls

Each entry counts undetected balls out of 1,005. The remainder include both hits and detections in the wrong location.

| Tick | Ordinary | Lower LR | Random 10% | Random 30% |
| --- | ---: | ---: | ---: | ---: |
| 200,000 | 1000 | 1004 | 1005 | 1005 |
| 200,500 | 978 | 982 | 991 | 987 |
| 210,000 | 950 | 977 | 966 | 974 |
| 250,000 | 760 | 861 | 949 | 894 |
| 300,000 | 575 | 740 | 931 | 759 |
| 300,500 | 740 | 747 | 949 | 829 |
| 310,000 | 711 | 785 | 962 | 842 |
| 400,000 | 947 | 897 | 974 | 921 |

## Does A survive at every timing?

Age zero is the first frame after a shift, age six the last frame before the next one. Each timing uses 128 boards with 2,048 letter positions in total.

| Method | Tick | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| P1 | 0 | 10.64 | 99.17 | 100.00 | 100.00 | 100.00 | 100.00 | 99.95 |
| Ordinary | 100,000 | 21.34 | 99.61 | 100.00 | 100.00 | 100.00 | 100.00 | 99.46 |
| Lower LR | 100,000 | 18.65 | 99.95 | 100.00 | 100.00 | 100.00 | 100.00 | 99.85 |
| Random 10% | 100,000 | 18.85 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| Random 30% | 100,000 | 18.70 | 99.95 | 100.00 | 100.00 | 100.00 | 100.00 | 99.95 |
| Ordinary | 200,000 | 0.44 | 0.15 | 1.42 | 1.71 | 1.76 | 1.90 | 2.39 |
| Lower LR | 200,000 | 13.38 | 82.81 | 92.38 | 86.23 | 86.82 | 90.09 | 82.28 |
| Random 10% | 200,000 | 21.39 | 99.90 | 100.00 | 100.00 | 100.00 | 100.00 | 99.56 |
| Random 30% | 200,000 | 11.67 | 76.32 | 91.55 | 86.67 | 87.60 | 91.55 | 78.61 |
| Ordinary | 300,000 | 2.69 | 2.98 | 3.96 | 4.93 | 4.74 | 4.74 | 4.93 |
| Lower LR | 300,000 | 10.11 | 63.72 | 88.72 | 83.25 | 82.08 | 83.84 | 65.92 |
| Random 10% | 300,000 | 19.82 | 97.22 | 100.00 | 100.00 | 100.00 | 100.00 | 95.70 |
| Random 30% | 300,000 | 10.45 | 54.25 | 84.13 | 80.08 | 78.56 | 78.32 | 52.10 |
| Ordinary | 400,000 | 27.73 | 99.76 | 100.00 | 100.00 | 100.00 | 100.00 | 98.68 |
| Lower LR | 400,000 | 21.58 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 99.85 |
| Random 10% | 400,000 | 23.88 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| Random 30% | 400,000 | 23.44 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 99.76 |

The hardest case for every method after initial practice was a board that had just shifted. At 300k Random 10% still reached 95.70% or better for every other timing. Ordinary fell below 5% at all seven timings, so its failure extends across the cycle.

## What changed in the weights?

All four methods use the whole model to predict and compute gradients. Ordinary and Lower LR update all 2,699,200 parameters on a 4090. Ordinary uses 0.00003 and Lower LR uses the fixed [vm-00404](../00404-ratecontrol/README.md) rate of 0.00000921758757463284. Both random runs train on a 3090 with rate 0.00003. They select the highest 10% or 30% of the same fresh per-weight random scores on each step (seed 41801). Unselected weights, their moments and clocks pause. Adam starts fresh with betas 0.9 and 0.999, epsilon 1e-8 and zero weight decay.

### Selections per parameter

Overlap is the percentage of one selection also chosen on the following step. A write advances optimizer state, although a parameter can remain numerically unchanged.

| Method | Per tick | Ever | Min | Mean | Max | Overlap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 2,699,200 | 2,699,200 | 399,969 | 399,969.0 | 399,969 | 100.00 |
| Lower LR | 2,699,200 | 2,699,200 | 399,969 | 399,969.0 | 399,969 | 100.00 |
| Random 10% | 269,920 | 2,699,200 | 39,105 | 39,996.9 | 40,910 | 10.00 |
| Random 30% | 809,760 | 2,699,200 | 118,561 | 119,990.7 | 121,384 | 30.00 |

### Net displacement

Each entry is the Euclidean distance between two sets of weights divided by the initial norm for that interval, in percent. The first four columns cover each 100k block. Away covers 100k to 300k. Overall covers the full 400k. Movement in opposite directions can cancel.

| Method | First A | Discs | Breakout | Second A | Away | Overall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 15.92 | 17.03 | 21.28 | 16.64 | 27.83 | 33.18 |
| Lower LR | 7.33 | 7.45 | 11.08 | 6.73 | 13.65 | 15.86 |
| Random 10% | 5.70 | 5.53 | 7.68 | 5.19 | 9.68 | 12.14 |
| Random 30% | 9.39 | 9.58 | 12.61 | 8.89 | 16.09 | 19.66 |

Across the 200k absence the four displacement values rank in the same order as the letter drops. Random 10% changed least at 9.68% and Ordinary most at 27.83%. This association cannot separate the effects of how often a parameter changes, how many change together and how far the values move.

## Design, verification and limitations

The starting checkpoint is P1 at 972k, pretrained on Discs and A. The [frozen encoder and decoder](../00222-duration/README.md) have seen Breakout images. The six-layer Transformer uses 24 frames to predict eight jointly. Each tick from 32 onward supplies one complete window. Each update minimizes the sum of latent and pixel mean squared errors. All 399,969 updates per run use the newest window. The first 31 updates after each change contain frames from two worlds. There is no replay, world label, router, optimizer reset or training on probes. The closed exam stayed sealed.

We grouped the original 2,000-tick clips of [vm-00402](../00402-longthird/README.md) by world in chronological order. We used the first 50 A clips, first 50 Discs clips, first 50 Breakout clips and next 50 A clips. Each 100k block has a single world with the original episode boundaries. The last block uses different A boards. Compared with the earlier short visits this changes order, exposure counts and time away. One starting model and one sequence cannot establish generality. The training card also differs between dense and random updates.

We checked P1, frozen vision, the original recording and the reordered sequence. Per run we checked all trace rows, 41 saved checkpoints, ten optimizer states and five individual updates (tick 32, the first tick after each switch and tick 400,000). The sampled checks independently recomputed losses, selections, clocks, idle positions and a double-precision Adam step. We reconstructed the random scores for 45 paired updates, including five available only in optimizer snapshots. Every saved 10% mask was contained in the corresponding 30% mask.

We generated open forecasts through two inference paths on the 4090 and recounted all 164 sets of saved predictions independently from pixels. All four initial predictions and observed errors matched exactly. The archive includes every score, seven letter timings, forecast pixels, selected masks, per-weight clocks and optimizer snapshots.

From this directory with the project environments and archives for vm-00222, vm-00241 and vm-00402, run

```sh
export OUT="$(mktemp -d)"
make test run CARD=0 DENSE_CARD=1 EVAL_CARD=1
```

Use the 3090 as card 0 and the 4090 as card 1. Evaluation followed completed snapshots in this experiment. The reproduction commands run evaluation after training.

A clean export of `exp/vm-00406` matched the source manifest and passed 127 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Test the cursor puzzle as a new skill. First check that the frozen vision system reproduces all five command glyphs on the board. Then measure successful clicks on unfamiliar layouts before any updates, after time away and after 32, 100 and 500 ticks of renewed demonstrations. Keep evaluation separate from those demonstrations. This would test whether the rapid recovery also appears when the agent has to use its predictions to complete a sequence of moves.
