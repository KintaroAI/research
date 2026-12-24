# vm-00405 · Can a fresh random 30% learn the ball faster while preserving Discs?

**Complete · 2026-12-23.** Source `exp/vm-00405` · [Plan](../tasks/00420-writebudget.md) · [Run](../dev/writebudget.py) · [Training](../dev/ratecontrol.py) · [Optimizer](../dev/salience.py) · [Checks](../dev/writebudget_check.py) · [Recount](../dev/writebudget_recount.py) · [Scores](../dev/writebudget_scores.py) · [Media](../dev/writebudget_media.py) · [Makefile](Makefile)

**Random 30% learned the ball faster than 10% and kept most of its Discs accuracy.** It reached 37.21% ball accuracy after Breakout, up from 11.18% with 10%. Lower-rate ordinary training averaged 37.18%, a difference of one hit across three repeats of 1,005 questions. Random 30% also retained 69.48% on poison discs before their return, close to 10% (71.08%) and well above ordinary training (60.97%).

[Explore the predictions side by side](/home/user/data/research/visual-motor-agent/exp_00405/comparison.html)

[Watch the forecasts](/home/user/data/research/visual-motor-agent/exp_00405/videos/forecast.mp4) · [Detailed results](/home/user/data/research/visual-motor-agent/exp_00405/summary.json)

![Learning speed, retention through intervening worlds and letter timing with three update rules](images/accuracy.png)

## Did the larger update budget help?

We trained **one new Transformer** for a million ticks. It used all weights to predict and updated a fresh random 30% each tick. We compared it with two archived runs from [vm-00404](../00404-ratecontrol/README.md) using the same questions, frames and checkpoints. The direct comparison is with Random 10%. Dense updated all weights at a lower learning rate and is included as a reference.

These are percentages averaged over the final three complete cycles. Discs scores are measured just before Discs returns. Ball and paddle are measured after Breakout, at the same ticks (984k, 990k and 996k). A is measured then and again after the following Discs visit (986k, 992k and 998k). The initial row uses the starting predictor on the same open questions.

| Method | A after Breakout | Before A | Food | Poison | Ball | Paddle |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| P1 | 87.11 | — | 56.84 | 63.38 | 0.00 | 3.52 |
| Random 10% | 88.48 | 88.38 | 66.57 | 71.08 | 11.18 | 97.49 |
| Random 30% | 88.25 | 88.24 | 64.96 | 69.48 | 37.21 | 98.44 |
| Dense | 87.56 | 88.22 | 62.03 | 60.97 | 37.18 | 98.27 |

For the planned tradeoff, 30% had to keep A and pass the two ball checks below. Relative to 10% it also needed at least five points more on the ball after Breakout. For each disc type it could give up at most three points before the next visit and lose at most three extra points from practice to return. We used unrounded scores for each decision.

| 30% minus 10% | Before Discs | Extra drop | Within limits |
| --- | ---: | ---: | ---: |
| Food | -1.61 | 0.13 | Yes |
| Poison | -1.60 | 0.46 | Yes |

The ball difference was **+26.04 percentage points**. Both disc types stayed within the limits. Random 30% gave up about 1.6 points before each returned and lost less than half an extra point during the gap. It also kept A and cleared both ball checks. Relative to Dense, the 30% method kept 2.93 more points on food and 8.51 more on poison before Discs returned. The similar late ball means do not imply that either model predicts the ball reliably. Both still failed on most questions.

## How fast did the model learn to place the ball?

Each open test asks for the ball position eight ticks ahead. A hit requires the center within two pixels. The threshold is ten percentage points above the higher of copying the last frame (0.60%) and that method at tick 4,000, just before its first Breakout visit (0.00% for all three). Passing requires clearing it at both 990k and 996k. The 984k result shows the preceding visit.

| Method | Threshold | First pass | First pair | 984k | 990k | 996k | Pass |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random 10% | 10.60 | 978k | 990k and 996k | 8.26 | 11.74 | 13.53 | Yes |
| Random 30% | 10.60 | 360k | 360k and 420k | 34.23 | 38.11 | 39.30 | Yes |
| Dense | 10.60 | 360k | 360k and 420k | 32.14 | 40.40 | 39.00 | Yes |

First pass and first pair scan all saved Breakout exits. After the first 60k we sampled every 60k until 960k, then each visit exit from 978k. A pair means two consecutive **saved** Breakout exits, which can have unsampled visits between them. These are observations of progress at checkpoints. We cannot date the exact tick when the skill appeared.

Random 30% first reached the 107-hit threshold at 360k, with exactly 107 hits. It cleared the bar at all 14 subsequent saved Breakout exits. Dense also first passed at 360k. Random 10% first passed at 978k, fell below at 984k and passed again at the final two exits. The gap in learning speed is already apparent at 240k, with 72 hits for Random 30%, 71 for Dense and one for Random 10%.

### The learning trajectory

Columns show the ball at +8 and letters at +7. All trained points in this table follow Breakout.

| Tick | Ball 10% | Ball 30% | Ball Dense | A 10% | A 30% | A Dense |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.00 | 0.00 | 0.00 | 87.11 | 87.11 | 87.11 |
| 6,000 | 0.00 | 0.00 | 0.00 | 86.92 | 84.79 | 85.25 |
| 12,000 | 0.10 | 0.10 | 0.00 | 87.14 | 82.89 | 83.66 |
| 24,000 | 0.00 | 0.10 | 0.10 | 87.32 | 84.30 | 80.74 |
| 36,000 | 0.10 | 0.00 | 0.00 | 87.28 | 85.37 | 81.39 |
| 48,000 | 0.10 | 0.00 | 0.00 | 87.24 | 84.70 | 79.75 |
| 54,000 | 0.10 | 0.00 | 0.00 | 87.44 | 85.81 | 81.96 |
| 60,000 | 0.10 | 0.00 | 0.00 | 87.12 | 85.46 | 81.40 |
| 120,000 | 0.00 | 1.09 | 1.00 | 87.62 | 88.40 | 87.91 |
| 180,000 | 0.10 | 2.49 | 3.28 | 87.35 | 87.09 | 87.34 |
| 240,000 | 0.10 | 7.16 | 7.06 | 87.53 | 87.46 | 87.33 |
| 300,000 | 0.70 | 7.46 | 7.66 | 87.61 | 87.13 | 87.09 |
| 360,000 | 1.79 | 10.65 | 11.04 | 88.80 | 88.34 | 88.34 |
| 420,000 | 1.99 | 10.95 | 10.65 | 88.20 | 87.02 | 87.17 |
| 480,000 | 1.69 | 13.73 | 14.33 | 88.09 | 87.51 | 86.95 |
| 540,000 | 1.99 | 16.42 | 16.52 | 88.35 | 87.24 | 86.60 |
| 600,000 | 4.48 | 24.48 | 22.49 | 88.31 | 87.28 | 87.03 |
| 660,000 | 4.78 | 22.89 | 23.38 | 88.04 | 87.28 | 86.69 |
| 720,000 | 5.77 | 29.65 | 30.35 | 88.36 | 87.65 | 87.15 |
| 780,000 | 6.77 | 22.89 | 26.97 | 88.12 | 87.68 | 87.35 |
| 840,000 | 8.46 | 24.38 | 25.77 | 88.16 | 87.32 | 87.31 |
| 900,000 | 7.06 | 29.75 | 31.64 | 88.28 | 88.06 | 88.46 |
| 960,000 | 9.25 | 23.98 | 30.15 | 88.32 | 87.68 | 88.32 |
| 978,000 | 12.84 | 33.13 | 37.11 | 88.19 | 88.22 | 87.28 |
| 984,000 | 8.26 | 34.23 | 32.14 | 88.46 | 88.23 | 87.83 |
| 990,000 | 11.74 | 38.11 | 40.40 | 88.46 | 88.20 | 87.67 |
| 996,000 | 13.53 | 39.30 | 39.00 | 88.53 | 88.34 | 87.19 |

## How much survived two intervening worlds?

Each row follows the same three visits through the next two worlds. For Discs start at 980k, 986k and 992k, then measure after A and after Breakout. For A start at 982k, 988k and 994k, then measure after Breakout and after Discs. For Breakout start at 984k, 990k and 996k, then measure after Discs and after A. Drop is the score after practice minus the score before returning, in points. Negative values mean the score rose. The separate 1M column follows A.

| Test | Method | Practiced | 2k away | 4k away | Drop | 1M |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | Random 10% | 89.28 | 88.48 | 88.38 | 0.90 | 88.70 |
| A | Random 30% | 89.14 | 88.25 | 88.24 | 0.91 | 88.66 |
| A | Dense | 89.09 | 87.56 | 88.22 | 0.87 | 88.87 |
| Food | Random 10% | 66.62 | 66.47 | 66.57 | 0.05 | 67.29 |
| Food | Random 30% | 65.14 | 64.60 | 64.96 | 0.18 | 64.75 |
| Food | Dense | 64.13 | 60.69 | 62.03 | 2.10 | 59.86 |
| Poison | Random 10% | 71.53 | 71.04 | 71.08 | 0.46 | 70.21 |
| Poison | Random 30% | 70.39 | 68.28 | 69.48 | 0.91 | 68.31 |
| Poison | Dense | 69.99 | 56.40 | 60.97 | 9.02 | 57.03 |
| Ball | Random 10% | 11.18 | 11.84 | 12.14 | -0.96 | 14.33 |
| Ball | Random 30% | 37.21 | 31.87 | 36.72 | 0.50 | 43.98 |
| Ball | Dense | 37.18 | 23.45 | 42.75 | -5.57 | 48.66 |
| Paddle | Random 10% | 97.49 | 97.33 | 97.30 | 0.20 | 97.27 |
| Paddle | Random 30% | 98.44 | 98.24 | 98.37 | 0.07 | 98.05 |
| Paddle | Dense | 98.27 | 97.49 | 98.05 | 0.23 | 97.56 |

**Ball accuracy dipped after Discs and rebounded after letters in all three late cycles for Random 30%.** It went from 37.21% to 31.87% and back to 36.72% before the next Breakout visit. Dense showed a larger swing, from 37.18% to 23.45% and up to 42.75%. The similar scores immediately after Breakout hide different behavior between visits. Dense also had the strongest ball score at 1M, right after A. With a fixed order we cannot tell why accuracy rebounded.

For letters, the declines from practice to the end of Breakout were 0.80, 0.89 and 1.53 points for 10%, 30% and Dense respectively. All three retained A through the full 4,000 ticks away.

### The seven letter timings

Rule A shifts a board of 16 letters one place to the right every seven ticks. At age zero the board has just shifted. Age six is the last frame before the next shift. Each timing uses 128 boards with 2,048 positions. We score the forecast seven ticks ahead by letter identity. The retention criterion requires a mean of at least 80% across all timings at both late checks away from A.

| Method | Check | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| P1 | Start | 10.64 | 99.17 | 100.00 | 100.00 | 100.00 | 100.00 | 99.95 |
| Random 10% | After A | 24.97 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| Random 30% | After A | 24.09 | 99.98 | 100.00 | 100.00 | 100.00 | 100.00 | 99.93 |
| Dense | After A | 23.73 | 99.92 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| Random 10% | After Breakout | 19.38 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 99.98 |
| Random 30% | After Breakout | 18.38 | 99.61 | 100.00 | 100.00 | 100.00 | 100.00 | 99.79 |
| Dense | After Breakout | 19.17 | 95.30 | 100.00 | 100.00 | 100.00 | 100.00 | 98.47 |
| Random 10% | Before A | 18.70 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 99.98 |
| Random 30% | Before A | 18.13 | 99.64 | 100.00 | 100.00 | 100.00 | 100.00 | 99.89 |
| Dense | Before A | 21.97 | 96.55 | 100.00 | 100.00 | 100.00 | 100.00 | 99.01 |
| Random 10% | 1M after A | 20.95 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 99.95 |
| Random 30% | 1M after A | 20.70 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 99.90 |
| Dense | 1M after A | 22.12 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 99.95 |

The hardest case was a page that had just shifted. At the late Breakout checks Random 30% averaged 18.38% at age zero and at least 99.60% at every other age. The starting predictor scored only 10.64% at age zero. The weak timing was already present before any Breakout training.

## What changed in the model?

Both random runs start from the [vm-00241 P1 predictor at 972k](../00241-discs/README.md) on the 3090 with fresh Adam state and learning rate 0.00003. P1 knew Discs and A. Breakout dynamics were new to P1, although the [frozen vision model](../00222-duration/README.md) had seen Breakout images. Both random runs use the same seed (41801), CUDA environment, and full forward and backward passes. Each update selects the highest 809,760 or 269,920 random scores out of 2,699,200. There is no permanent partition. Inactive weights keep their values, moments and clocks. Adam uses betas 0.9 and 0.999, epsilon 1e-8 and no weight decay. Dense trained on the 4090 at 0.00000921758757463284.

Each method saw the [vm-00402 recording](../00402-longthird/README.md) of Discs, A and Breakout, switching every 2,000 ticks for 166 cycles followed by Discs and A. The six-layer predictor forecasts eight frames jointly from 24 observed frames. Each step uses the latest complete window and minimizes the sum of latent and pixel mean squared errors. Training spans switches without resets, replay or world labels. There are 999,969 updates, starting at tick 32.

### Actual writes per weight

We counted selections over all updates. Adjacent overlap is the percentage selected again on the next tick. A write advances optimizer state and can leave the floating-point weight value unchanged.

| Method | Ever updated | Min | Mean | Max | Overlap |
| --- | ---: | ---: | ---: | ---: | ---: |
| Random 10% | 2,699,200 | 98,395 | 99,996.9 | 101,503 | 10.00 |
| Random 30% | 2,699,200 | 297,534 | 299,990.7 | 302,210 | 30.00 |
| Dense | 2,699,200 | 999,969 | 999,969.0 | 999,969 | 100.00 |

### Net parameter displacement

Each entry is the Euclidean distance between two vectors divided by the starting vector's norm, in percent. The first column spans 4k to 4.5k. The other tick columns cover the 2,000-tick Breakout visit ending there. Late averages the last three visits. Overall covers the full million ticks. Changes that reverse can cancel.

| Method | 500 ticks | 6k | 60k | 240k | 480k | 720k | 960k | Late | Overall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random 10% | 0.81 | 1.19 | 0.65 | 0.66 | 0.68 | 0.69 | 0.70 | 0.71 | 18.78 |
| Random 30% | 1.31 | 2.08 | 1.20 | 1.23 | 1.23 | 1.19 | 1.18 | 1.19 | 30.91 |
| Dense | 1.21 | 1.97 | 0.89 | 0.81 | 0.76 | 0.74 | 0.72 | 0.71 | 31.56 |

The first Breakout visit moved Random 30% slightly farther than Dense. Their overall displacements were also close, but late Breakout visits moved Random 30% about 1.67 times as far as Dense. Random 30% still showed smaller short-term changes in Discs scores. Net distance alone is a poor guide to the amount of interference in this example.

## All late checks

These are percentages on the same 14,336 letter positions, 2,048 food discs, 2,048 poison discs, 1,005 eligible balls and 1,024 paddles. Objects are measured at +8 within two pixels. The last column counts undetected balls, one cause of a failed prediction. The final three rows follow A and are outside the main Breakout comparison.

| Tick | Last world | Method | A | Food | Poison | Ball | Paddle | Ball absent |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 978,000 | Breakout | Random 10% | 88.19 | 65.48 | 70.26 | 12.84 | 98.24 | 808 |
| 978,000 | Breakout | Random 30% | 88.22 | 63.18 | 67.97 | 33.13 | 98.83 | 530 |
| 978,000 | Breakout | Dense | 87.28 | 59.42 | 57.96 | 37.11 | 98.34 | 481 |
| 980,000 | Discs | Random 10% | 88.11 | 66.85 | 71.53 | 10.15 | 97.95 | 839 |
| 980,000 | Discs | Random 30% | 88.55 | 64.89 | 69.63 | 28.26 | 98.24 | 611 |
| 980,000 | Discs | Dense | 88.01 | 64.01 | 69.24 | 17.41 | 97.75 | 747 |
| 982,000 | A | Random 10% | 89.15 | 67.04 | 69.73 | 10.25 | 97.95 | 842 |
| 982,000 | A | Random 30% | 88.78 | 64.75 | 67.09 | 31.44 | 98.44 | 559 |
| 982,000 | A | Dense | 88.90 | 60.99 | 54.54 | 37.91 | 98.05 | 472 |
| 984,000 | Breakout | Random 10% | 88.46 | 66.60 | 70.90 | 8.26 | 97.46 | 858 |
| 984,000 | Breakout | Random 30% | 88.23 | 65.28 | 68.75 | 34.23 | 98.44 | 582 |
| 984,000 | Breakout | Dense | 87.83 | 62.01 | 60.21 | 32.14 | 98.44 | 598 |
| 986,000 | Discs | Random 10% | 88.32 | 66.65 | 71.04 | 7.96 | 97.56 | 871 |
| 986,000 | Discs | Random 30% | 88.05 | 66.06 | 70.26 | 29.75 | 98.54 | 645 |
| 986,000 | Discs | Dense | 88.31 | 64.84 | 70.41 | 22.49 | 98.05 | 719 |
| 988,000 | A | Random 10% | 89.52 | 66.21 | 71.24 | 8.26 | 97.46 | 873 |
| 988,000 | A | Random 30% | 89.63 | 64.94 | 67.58 | 32.74 | 98.73 | 614 |
| 988,000 | A | Dense | 89.26 | 60.25 | 53.71 | 39.50 | 98.73 | 516 |
| 990,000 | Breakout | Random 10% | 88.46 | 66.41 | 70.95 | 11.74 | 97.46 | 817 |
| 990,000 | Breakout | Random 30% | 88.20 | 64.99 | 68.90 | 38.11 | 98.44 | 544 |
| 990,000 | Breakout | Dense | 87.67 | 62.40 | 59.77 | 40.40 | 98.14 | 501 |
| 992,000 | Discs | Random 10% | 88.37 | 66.36 | 72.02 | 14.23 | 97.17 | 785 |
| 992,000 | Discs | Random 30% | 88.08 | 64.45 | 71.29 | 28.56 | 98.14 | 646 |
| 992,000 | Discs | Dense | 88.10 | 63.53 | 70.31 | 21.29 | 97.36 | 717 |
| 994,000 | A | Random 10% | 89.17 | 66.16 | 72.17 | 13.83 | 97.17 | 790 |
| 994,000 | A | Random 30% | 89.01 | 64.11 | 70.17 | 33.43 | 98.34 | 586 |
| 994,000 | A | Dense | 89.12 | 60.84 | 60.94 | 40.10 | 97.85 | 473 |
| 996,000 | Breakout | Random 10% | 88.53 | 66.70 | 71.39 | 13.53 | 97.56 | 790 |
| 996,000 | Breakout | Random 30% | 88.34 | 64.60 | 70.80 | 39.30 | 98.44 | 524 |
| 996,000 | Breakout | Dense | 87.19 | 61.67 | 62.94 | 39.00 | 98.24 | 505 |
| 998,000 | Discs | Random 10% | 88.46 | 67.38 | 70.31 | 13.33 | 97.27 | 806 |
| 998,000 | Discs | Random 30% | 88.58 | 66.02 | 69.82 | 37.31 | 98.05 | 547 |
| 998,000 | Discs | Dense | 88.25 | 63.62 | 69.58 | 26.57 | 97.07 | 674 |
| 1,000,000 | A | Random 10% | 88.70 | 67.29 | 70.21 | 14.33 | 97.27 | 790 |
| 1,000,000 | A | Random 30% | 88.66 | 64.75 | 68.31 | 43.98 | 98.05 | 468 |
| 1,000,000 | A | Dense | 88.87 | 59.86 | 57.03 | 48.66 | 97.56 | 393 |

## Verification and limits

We checked hashes for P1, vision, the recorded stream and archived control inputs. The training audit checked every trace row, 67 saves and 13 optimizer snapshots. At ticks 32, 4,001, 44,001, 58,001, 60,001 and 996,001 we independently replayed a single step and checked the loss, mask, idle values and clocks against a reference Adam calculation. We reconstructed the random rankings and compared 72 saved pairs of masks, including updates saved only for optimizer checks. Every saved 10% selection was contained in the 30% selection. At the very first update the overlapping weights and their Adam moments agreed exactly. Later, the two predictors saw the same frames from different parameter states, so the common positions could receive different gradients.

Two inference paths on the 4090 checked the new predictions. We independently recounted 201 sets of saved forecasts from pixels, including both controls, and checked all seven letter timings. The three initial predictions and observed errors matched exactly. We did not retrain the archived controls. The closed exam stayed sealed.

One initialization, stream, world order and sequence of random numbers limit generalization. Changing the budget affects both the average frequency of updates and the number of weights that change together. Dense also changes learning rate and training card. We measured prediction quality and retention, with no claim of a speedup from sparse writes.

From this directory with the project environments and archives for vm-00222, vm-00241, vm-00402, vm-00403 and vm-00404, run

```sh
export OUT="$(mktemp -d)"
make test run CARD=0 EVAL_CARD=1
```

Use the 3090 as card 0 and the 4090 as card 1. Evaluation followed saved checkpoints during training. The Makefile runs these stages in sequence by default. The data folder contains the new weights, masks, clocks, forecast pixels, all three score series, comparison viewer and video.

A clean export of `exp/vm-00405` matched the source manifest and passed 99 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Repeat the 30% run with a second mask seed on the same frames. This tests whether the tradeoff depends on the particular sequence of selected weights. Pair it with a 10% run using that same new seed to check the advantage directly. If it holds up, compare random selection against a rotating schedule with the same number of writes to test whether randomness itself helps.
