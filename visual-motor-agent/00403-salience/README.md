# vm-00403 · Can a Transformer keep its old skills by updating only 10% of its weights?

**Complete · 2026-12-23.** Source `exp/vm-00403` · [Plan](../tasks/00418-salience.md) · [Training](../dev/salience.py) · [Checks](../dev/salience_check.py) · [Probes](../dev/salience_eval.py) · [Scores](../dev/salience_scores.py) · [Movement](../dev/salience_displacement.py) · [Media](../dev/salience_media.py) · [Makefile](Makefile)

**A fresh random 10% on every update preserved the most letter skill.** At the last three Breakout exits it averaged 87.26% on A, compared with 77.64% for the top 10% by weight times gradient and 49.55% for ordinary training. All three predictions used the full model. Restricting inference to the latest 10% left both masked models below 0.5% on A at those checks on average. All three learned to locate the paddle. None predicted the ball reliably.

[Compare open predictions and visit exits](/home/user/data/research/visual-motor-agent/exp_00403/comparison.html). In the viewer, try A at tick 4,500 and Question 4 of 28. The first question and the movie use the same board just after a shift, the hardest phase even at initialization. Question 4 shows it three ticks later.

[Watch the five prediction modes](/home/user/data/research/visual-motor-agent/exp_00403/videos/forecast.mp4) · [Detailed results](/home/user/data/research/visual-motor-agent/exp_00403/summary.json)

![Letter retention and object accuracy with dense and masked updates](images/accuracy.png)

## What changed?

Three separate runs started from the same predictor. Each watched the [vm-00401](../00401-thirdworld/README.md) stream once. One Transformer learns in each run. P1 from [vm-00241](../00241-discs/README.md) knew Discs and letter rule A. The [frozen vision model](../00222-duration/README.md) had seen Breakout images but P1 had never trained on its dynamics. Discs, A and Breakout repeat for ten cycles, 2,000 ticks per visit. All arms have fresh optimizer states, no world labels or replay, and the same 59,969 updates on sliding 32-frame windows, including the first 31 ticks after a switch.

All three compute the full prediction and gradient of latent plus pixel mean squared errors. The first 24 frames predict the next eight. Once all targets arrive, Dense updates all 2,699,200 predictor parameters. Top ranks every scalar by `abs(weight × gradient)` for that window and updates the top 269,920. Random chooses 269,920 anew each tick independently of the data. This is a global ranking across layers and includes biases, positional parameters and normalization. The cost of computing a dense gradient remains.

The score estimates how much setting one weight to zero could change this loss to first order. Its absolute value ignores which direction helps, other weights' interactions and the effect on previous tasks. It does not measure how much a proposed Adam step would improve a future prediction. All arms use Adam at 0.00003 with betas 0.9 and 0.999, epsilon 1e-8 and zero weight decay. Each coordinate's moments and bias correction clock pause whenever it is excluded.

**Full inference** uses all predictor weights. **Top10 and Random10** take the respective trained models and keep only the exact mask selected on the last update. The other 90% become zero for that evaluation, including any omitted normalization weights. The mask stays fixed across all questions at that check. It never uses the test targets. The frozen encoder, decoder and residual path from the last code still operate, so even a poor 10% predictor can show visual structure.

## Did Top lose less A through Breakout?

Mean open accuracy in percent over the last three cycles. The first A column uses ticks 46k, 52k and 58k, immediately after A. The second uses 48k, 54k and 60k, immediately after Breakout. Drop is the difference in percentage points. The four object scores are also taken at Breakout exits.

| Predictor | A after A | A after Breakout | Drop | Food | Poison | Ball | Paddle |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense | 87.79 | 49.55 | 38.24 | 45.02 | 46.52 | 0.86 | 76.46 |
| Top | 88.35 | 77.64 | 10.71 | 58.41 | 62.53 | 0.00 | 80.63 |
| Random | 88.49 | 87.26 | 1.22 | 61.80 | 67.82 | 0.10 | 83.59 |
| Top10 | 0.35 | 0.43 | -0.08 | 1.20 | 2.15 | 0.27 | 28.16 |
| Random10 | 0.18 | 0.17 | 0.01 | 0.99 | 2.28 | 0.50 | 26.66 |

The planned comparison uses full inference. Top must beat both controls on mean A after Breakout by at least five points and show a smaller drop than each. Food, ball and paddle must each stay within five points of Dense or improve. **Top missed the criterion.** It retained 28.09 points more A than Dense but 9.62 points less than Random, and lost more through Breakout than Random. It met the object tolerances. With Dense at 0.86% ball accuracy, the five-point tolerance on that metric was too loose to detect any decline. Even Copy scored 0.60%.

### First switch and last cycle

The starting P1 measured 87.11% on A, 56.84% on food, 63.43% on poison, 0.00% on the ball and 3.52% on the paddle. Here are the same open letter and ball questions around the first arrival of Breakout and in the final cycle. The 4,500 check is 500 ticks into Breakout.

| Tick | Dense A | Top A | Random A | Dense ball | Top ball | Random ball |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2,000 | 87.63 | 87.40 | 87.21 | 0.00 | 0.00 | 0.00 |
| 4,000 | 87.88 | 88.48 | 87.84 | 0.10 | 0.10 | 0.00 |
| 4,500 | 0.00 | 69.28 | 86.93 | 0.00 | 0.00 | 0.00 |
| 6,000 | 0.00 | 64.96 | 86.92 | 0.00 | 0.00 | 0.00 |
| 12,000 | 0.00 | 42.25 | 87.14 | 0.10 | 0.00 | 0.10 |
| 24,000 | 1.70 | 48.33 | 87.32 | 0.10 | 0.00 | 0.00 |
| 36,000 | 57.85 | 76.52 | 87.28 | 0.70 | 0.10 | 0.10 |
| 48,000 | 28.63 | 74.89 | 87.23 | 1.49 | 0.00 | 0.10 |
| 54,000 | 59.48 | 79.12 | 87.44 | 0.30 | 0.00 | 0.10 |
| 56,000 | 69.51 | 77.37 | 87.44 | 0.30 | 0.10 | 0.10 |
| 58,000 | 87.64 | 88.15 | 88.39 | 0.20 | 0.00 | 0.10 |
| 60,000 | 60.54 | 78.93 | 87.12 | 0.80 | 0.00 | 0.10 |

The first 500 Breakout ticks wiped out Dense's open letter performance. Top kept 69.28% and Random kept 86.93%. All three could perform A again just after practicing it. This is why the comparison uses the same open questions both before and after intervening worlds.

### How much survives until the next visit?

Each pair below uses the same questions immediately after practice and 4,000 ticks later, immediately before practice resumes. We average the nine completed gaps per world. A measures 14,336 letter positions at +7. At +8 we count centers within two pixels among 2,048 food discs, 2,048 poison discs, 1,005 eligible balls and 1,024 paddles.

| Predictor | A | Before A | Food | Before Discs | Ball | Before Breakout | Paddle | Before Breakout |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense | 87.75 | 27.28 | 53.35 | 40.17 | 0.48 | 0.17 | 68.44 | 71.59 |
| Top | 88.35 | 56.89 | 59.79 | 56.52 | 0.03 | 0.07 | 76.74 | 75.79 |
| Random | 88.18 | 87.25 | 61.15 | 60.80 | 0.06 | 0.08 | 80.34 | 79.05 |
| Top10 | 0.31 | 0.50 | 1.06 | 1.11 | 0.34 | 0.35 | 27.97 | 27.28 |
| Random10 | 0.17 | 0.15 | 1.04 | 1.04 | 0.53 | 0.50 | 26.69 | 26.73 |

For Random, mean A accuracy stayed above 87% both after practice and immediately before return. This rules out the explanation that accuracy was high only because it had already begun relearning A at the start of each measured visit. It does not establish what happens over longer absences.

### Inference using only the selected 10%

Late means immediately after each kind of visit, on all three worlds. These compare the same checkpoints as the full predictors. For sparse inference both the predictor weights and the chosen mask change between visits.

| Predictor | Last visit | A | Food | Poison | Ball | Paddle |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Top | Discs | 74.45 | 60.56 | 66.24 | 0.10 | 75.16 |
| Top10 | Discs | 0.36 | 1.09 | 1.77 | 0.30 | 27.34 |
| Random | Discs | 87.40 | 62.21 | 67.99 | 0.07 | 83.24 |
| Random10 | Discs | 0.15 | 1.01 | 2.28 | 0.50 | 26.66 |
| Top | A | 88.35 | 58.12 | 62.94 | 0.03 | 78.52 |
| Top10 | A | 0.35 | 1.06 | 2.21 | 0.40 | 27.15 |
| Random | A | 88.49 | 61.69 | 68.33 | 0.07 | 83.24 |
| Random10 | A | 0.18 | 1.04 | 2.34 | 0.50 | 26.79 |
| Top | Breakout | 77.64 | 58.41 | 62.53 | 0.00 | 80.63 |
| Top10 | Breakout | 0.43 | 1.20 | 2.15 | 0.27 | 28.16 |
| Random | Breakout | 87.26 | 61.80 | 67.82 | 0.10 | 83.59 |
| Random10 | Breakout | 0.17 | 0.99 | 2.28 | 0.50 | 26.66 |
| Copy | Any | 0.00 | 1.07 | 2.20 | 0.60 | 26.66 |

The latest mask alone lost almost all letter and disc accuracy. Retaining only the parameters that received the latest update removes most of the paths used to compute the original prediction. These masks were selected for a single training window and the model never practiced predicting with the other weights absent.

## Does the mask protect a stable part of the model?

The first five numbers are the percentage of one mask also in another. Next tick compares adjacent updates. The others compare the masks selected at two visit exits separated by the indicated number of visits. One or two visits means a different world, three or six means the same world. Coverage is the percentage of all parameters selected at least once by that tick. The final column gives the percentage of updates received by the most frequently selected tenth over the whole run.

| Arm | Next tick | 1 visit | 2 visits | 3 visits | 6 visits | By 2k | By 6k | By 60k | Busiest tenth |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Top | 56.29 | 33.22 | 33.46 | 45.03 | 44.90 | 74.64 | 85.41 | 89.55 | 49.68 |
| Random | 10.00 | 10.01 | 10.01 | 9.99 | 10.00 | 100.00 | 100.00 | 100.00 | 10.22 |

Top selected 89.55% of the predictor at least once. The busiest tenth received 49.68% of its updates. Top masks taken one cycle apart shared 45.03% of their coordinates, compared with 33.22% one visit apart. That is consistent with some world dependence. It does not imply separate parameter sets. Random reached every parameter within the first 2,000 ticks. Its strong retention cannot require a permanently frozen subset of predictor weights.

### Which weights did Top select?

Ever is the percentage of each family updated at least once. Mean is the percentage selected on an average training tick. The last three columns use the ten visit exits per world. Each denominator is that family's size. They need not sum to 100%.

| Family | Parameters | Ever | Mean | Discs | A | Breakout |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Attention | 889,344 | 88.85 | 10.62 | 10.55 | 8.49 | 11.91 |
| Feed-forward | 1,775,232 | 89.73 | 8.53 | 8.56 | 9.52 | 7.92 |
| Input and output | 24,832 | 98.15 | 67.15 | 66.35 | 72.88 | 65.45 |
| Normalization | 4,992 | 97.62 | 72.85 | 74.67 | 70.23 | 73.62 |
| Position and blank | 4,800 | 99.60 | 77.82 | 82.19 | 79.61 | 71.94 |

Top selected a much larger fraction of the small input, output and normalization groups than of either main weight matrix family. This is a statement about the score and frequency of selection. No group was individually disabled to test its necessity.

### How far did the parameters move?

This supplementary reading uses the distance between saved parameter vectors as a percentage of the starting vector's length for each interval. It measures net change, so updates that cancel do not add to the distance. The late column averages the final three Breakout visits separately.

| Arm | First 500 ticks of Breakout | First Breakout visit | Late Breakout visit | Whole run |
| --- | ---: | ---: | ---: | ---: |
| Dense | 2.73 | 3.89 | 2.42 | 14.77 |
| Top | 1.14 | 1.91 | 0.94 | 7.28 |
| Random | 0.81 | 1.19 | 0.65 | 4.93 |

Random moved least and retained the most A. At the same time its paddle accuracy rose from 3.52% at initialization to 83.59% over the last three Breakout exits. That shows some new learning, though the ball result remains poor. Smaller parameter changes could account for part of the retention advantage. This pilot cannot separate that effect from the choice of weights.

## Verification and limits

We verified P1, the vm-00401 frames and frozen vision. Checks covered every recorded update budget and cutoff, all saved masks and per-coordinate clocks, and adjacent overlap bounds. Four individual steps per arm were independently recomputed at ticks 32, 4,001, 44,001 and 58,001. They checked the gradient, selection including random draws, double-precision Adam reference and bitwise isolation of idle weights and optimizer state. Two inference paths checked the open forecasts and a separate reader recounted all 158 sets from pixels.

The open A score pools seven timings. At 60k, Random got only 10.01% at the first timing, just after a shift, versus at least 99.80% at each other timing. P1 already scored only 10.64% at this first timing before training. The aggregate therefore conceals a persistent limitation.

One stream, one initialization, one random mask sequence and a single budget. Overlapping windows change by only one frame, which can raise the overlap of consecutive Top masks. Changes across worlds also reflect time since practice. We did not measure a deployment speedup or run a sparse forward pass during training. The closed exam stayed sealed.

From this directory with the project environments and archives for vm-00222, vm-00241 and vm-00401, run

```sh
export OUT="$(mktemp -d)"
make test run CARD=0 EVAL_CARD=0
```

Training and evaluation used the 3090. Evaluation followed completed saves. The Makefile runs them sequentially. The data archive includes unrounded scores, masks for each saved update, cumulative clocks, selected optimizer snapshots and all open predictions. After running the Makefile, regenerate the supplementary displacement reading from this directory.

```sh
(cd ../dev && ./venv/bin/python -B salience_displacement.py --out "$OUT")
```

A clean export of `exp/vm-00403` matched the source manifest and passed 75 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Compare Random with a lower learning rate for Dense that gives similar parameter displacement on the first Breakout visit. Keep full inference and the same order. Extend the comparison if both preserve A, since the ball test needs enough learning time to expose a potential cost.
