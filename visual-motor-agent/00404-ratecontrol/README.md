# vm-00404 · Can a random tenth keep letters and learn the ball in a million ticks?

**Complete · 2026-12-23.** Source `exp/vm-00404` · [Plan](../tasks/00419-ratecontrol.md) · [Training](../dev/ratecontrol.py) · [Optimizer](../dev/salience.py) · [Checks](../dev/ratecontrol_check.py) · [Probes](../dev/ratecontrol_eval.py) · [Pilot check](../dev/ratecontrol_prefix.py) · [Scores](../dev/ratecontrol_scores.py) · [Media](../dev/ratecontrol_media.py) · [Makefile](Makefile)

**Both methods kept the letter rule and passed the minimum ball test. Ordinary training at a lower rate learned the ball much better.** Over the last three complete cycles it placed the ball within two pixels in 37.18% of forecasts after Breakout. Updating a fresh random tenth managed 11.18%. The advantage went the other way on Discs. Before Discs returned, Random kept 71.08% on poison discs and Dense kept 60.97%.

[Compare the open forecasts](/home/user/data/research/visual-motor-agent/exp_00404/comparison.html)

[Watch the two predictors](/home/user/data/research/visual-motor-agent/exp_00404/videos/forecast.mp4) · [Detailed results](/home/user/data/research/visual-motor-agent/exp_00404/summary.json)

![Letter retention and object predictions during one million ticks](images/accuracy.png)

## What survived between visits?

We tested two ways to train one Transformer. Random updates a fresh random 10% of its weights at each tick. Dense updates all weights at a reduced learning rate. Both always predict with the whole model. Both began with the same pretrained skills in Discs and rule A. For rule A, a page of 16 letters shifts one place to the right every seven ticks. Breakout dynamics were new to this predictor.

A million ticks ends just **after A**. Using that checkpoint alone would test A immediately after practice. Instead, the planned comparison uses the last three complete Discs → A → Breakout cycles. We measured A as practice ended (982k, 988k, 994k), at the end of Breakout (984k, 990k, 996k) and after the following Discs visit, just before A returned (986k, 992k, 998k). Drop is the difference in points from the first to the second measurement. All accuracies are percentages.

| Method | A after A | A after Breakout | Drop | Before A | Ball 990k | Ball 996k | Kept A | Learned ball |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random | 89.28 | 88.48 | 0.80 | 88.38 | 11.74 | 13.53 | Yes | Yes |
| Dense | 89.09 | 87.56 | 1.53 | 88.22 | 40.40 | 39.00 | Yes | Yes |

We required 80% on both means away from A. For a retention lead we also required five points more after Breakout, a smaller drop and the same direction before A returns. Random minus Dense was **+0.92 points** after Breakout and **+0.17** before A. The difference in drop (Dense minus Random) was **+0.73 points**. Both retained A. Neither reached the five-point lead.

At both 990k and 996k we required ten percentage points over the stronger of copying the last frame (0.60% ball) and that model's score just before it first saw Breakout (0.00% Random, 0.00% Dense). The resulting threshold was 10.60% for each, or at least 107 hits in 1,005 cases. Random scored 118 and 136 hits. Dense scored 406 and 392. Both passed. Random had only 83 hits one cycle earlier at 984k, so its pass is sensitive to which visits we sample. Even Dense missed the correct location in more than half the cases.

### Matched visits

Each row averages three exits from the indicated world in the same late cycles. The two references use the same questions. The open tests count 14,336 letter positions at +7. At +8 a hit requires a predicted center within two pixels, out of 2,048 food discs, 2,048 poison discs, 1,005 eligible balls or 1,024 paddles. An undetected object is an error.

| Method | Just finished | A | Food | Poison | Ball | Paddle |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Copy | Any | 0.00 | 1.07 | 2.20 | 0.60 | 26.66 |
| P1 | Start | 87.11 | 56.84 | 63.38 | 0.00 | 3.52 |
| Random | Discs | 88.27 | 66.62 | 71.53 | 10.78 | 97.56 |
| Dense | Discs | 88.14 | 64.13 | 69.99 | 20.40 | 97.72 |
| Random | A | 89.28 | 66.47 | 71.04 | 10.78 | 97.53 |
| Dense | A | 89.09 | 60.69 | 56.40 | 39.17 | 98.21 |
| Random | Breakout | 88.48 | 66.57 | 71.08 | 11.18 | 97.49 |
| Dense | Breakout | 87.56 | 62.03 | 60.97 | 37.18 | 98.27 |

The next pairs follow the same three sets of visits for 4,000 ticks each, through two other worlds. For example, before Breakout refers to 988k, 994k and 1M, after A.

| Method | Food | Before Discs | Poison | Before Discs | Ball | Before Breakout | Paddle | Before Breakout |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random | 66.62 | 66.57 | 71.53 | 71.08 | 11.18 | 12.14 | 97.49 | 97.30 |
| Dense | 64.13 | 62.03 | 69.99 | 60.97 | 37.18 | 42.75 | 98.27 | 98.05 |

**The order of the intervening worlds matters for reading the score.** Follow the same three Breakout exits through the next two visits. Dense ball accuracy fell from 37.18% to 23.45% after Discs, then recovered to 42.75% after A, before the next Breakout visit. All three cycles showed this dip and rebound. Random went from 11.18% to 11.84% to 12.14%. This makes a single dip weak evidence of permanent forgetting. With one fixed order we cannot tell what caused the rebound. The first table under Matched visits uses the Discs and A visits *preceding* those Breakout exits, which explains its different ball means.

Random also kept its Discs scores steadier. Poison accuracy fell just 0.46 points between leaving Discs and returning. Dense lost 9.02 points over that gap. Both retained the paddle above 97%.

### Every late checkpoint

The final column counts undetected balls out of 1,005. A detected ball may still be in the wrong place. The last two rows show 1M separately from the three complete cycles.

| Tick | Last world | Method | A | Food | Poison | Ball | Paddle | Ball absent |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 978,000 | Breakout | Random | 88.19 | 65.48 | 70.26 | 12.84 | 98.24 | 808 |
| 978,000 | Breakout | Dense | 87.28 | 59.42 | 57.96 | 37.11 | 98.34 | 481 |
| 980,000 | Discs | Random | 88.11 | 66.85 | 71.53 | 10.15 | 97.95 | 839 |
| 980,000 | Discs | Dense | 88.01 | 64.01 | 69.24 | 17.41 | 97.75 | 747 |
| 982,000 | A | Random | 89.15 | 67.04 | 69.73 | 10.25 | 97.95 | 842 |
| 982,000 | A | Dense | 88.90 | 60.99 | 54.54 | 37.91 | 98.05 | 472 |
| 984,000 | Breakout | Random | 88.46 | 66.60 | 70.90 | 8.26 | 97.46 | 858 |
| 984,000 | Breakout | Dense | 87.83 | 62.01 | 60.21 | 32.14 | 98.44 | 598 |
| 986,000 | Discs | Random | 88.32 | 66.65 | 71.04 | 7.96 | 97.56 | 871 |
| 986,000 | Discs | Dense | 88.31 | 64.84 | 70.41 | 22.49 | 98.05 | 719 |
| 988,000 | A | Random | 89.52 | 66.21 | 71.24 | 8.26 | 97.46 | 873 |
| 988,000 | A | Dense | 89.26 | 60.25 | 53.71 | 39.50 | 98.73 | 516 |
| 990,000 | Breakout | Random | 88.46 | 66.41 | 70.95 | 11.74 | 97.46 | 817 |
| 990,000 | Breakout | Dense | 87.67 | 62.40 | 59.77 | 40.40 | 98.14 | 501 |
| 992,000 | Discs | Random | 88.37 | 66.36 | 72.02 | 14.23 | 97.17 | 785 |
| 992,000 | Discs | Dense | 88.10 | 63.53 | 70.31 | 21.29 | 97.36 | 717 |
| 994,000 | A | Random | 89.17 | 66.16 | 72.17 | 13.83 | 97.17 | 790 |
| 994,000 | A | Dense | 89.12 | 60.84 | 60.94 | 40.10 | 97.85 | 473 |
| 996,000 | Breakout | Random | 88.53 | 66.70 | 71.39 | 13.53 | 97.56 | 790 |
| 996,000 | Breakout | Dense | 87.19 | 61.67 | 62.94 | 39.00 | 98.24 | 505 |
| 998,000 | Discs | Random | 88.46 | 67.38 | 70.31 | 13.33 | 97.27 | 806 |
| 998,000 | Discs | Dense | 88.25 | 63.62 | 69.58 | 26.57 | 97.07 | 674 |
| 1,000,000 | A | Random | 88.70 | 67.29 | 70.21 | 14.33 | 97.27 | 790 |
| 1,000,000 | A | Dense | 88.87 | 59.86 | 57.03 | 48.66 | 97.56 | 393 |

### Do all seven letter timings survive?

Age zero means the page just shifted. Age six is the last frame before it shifts again. Each timing contributes 128 pages with 16 positions each. Late rows average the same three visits as the main comparison.

| Method | Check | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Both | P1 | 10.64 | 99.17 | 100.00 | 100.00 | 100.00 | 100.00 | 99.95 |
| Random | After A | 24.97 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| Dense | After A | 23.73 | 99.92 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| Random | After Breakout | 19.38 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 99.98 |
| Dense | After Breakout | 19.17 | 95.30 | 100.00 | 100.00 | 100.00 | 100.00 | 98.47 |
| Random | Before A | 18.70 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 99.98 |
| Dense | Before A | 21.97 | 96.55 | 100.00 | 100.00 | 100.00 | 100.00 | 99.01 |
| Random | 1M after A | 20.95 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 99.95 |
| Dense | 1M after A | 22.12 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 99.95 |

The mean hides a shared weakness. Right after a shift, Random scored 19.38% and Dense 19.17% at the late Breakout checks. At every other timing both averaged at least 95% across the three late Breakout exits. P1 already had trouble at age zero (10.64%), so the low score there predates Breakout training.

## What changed after the pilot?

The two runs watched the exact million-frame [vm-00402](../00402-longthird/README.md) stream, switching every 2,000 ticks for 166 cycles followed by Discs and A. Its first 60k frames match [vm-00403](../00403-salience/README.md). Mean accuracy over the cycles ending at 48k, 54k and 60k was as follows. The last two columns are measured at Breakout exits.

| Method | A after A | A after Breakout | Drop | Ball | Paddle |
| --- | ---: | ---: | ---: | ---: | ---: |
| Random | 88.49 | 87.27 | 1.22 | 0.10 | 83.59 |
| Dense | 88.30 | 81.04 | 7.26 | 0.00 | 81.97 |

In vm-00403 ordinary training at 0.00003 retained 49.55% after Breakout. Lowering its rate to about 0.00000922 here closed much of the pilot gap. That historical comparison also changes the GPU. The table below starts before Breakout, includes 500 ticks of exposure at 4,500, then compares matching Breakout exits. R is Random and D is lower-rate Dense.

| Tick | A R | A D | Ball R | Ball D | Paddle R | Paddle D |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,000 | 87.84 | 88.15 | 0.00 | 0.00 | 3.22 | 2.93 |
| 4,500 | 86.93 | 84.77 | 0.00 | 0.00 | 29.20 | 29.79 |
| 6,000 | 86.92 | 85.25 | 0.00 | 0.00 | 66.21 | 75.78 |
| 12,000 | 87.14 | 83.66 | 0.10 | 0.00 | 78.71 | 75.98 |
| 24,000 | 87.32 | 80.74 | 0.00 | 0.10 | 83.59 | 71.19 |
| 48,000 | 87.24 | 79.75 | 0.10 | 0.00 | 85.64 | 83.40 |
| 60,000 | 87.12 | 81.40 | 0.10 | 0.00 | 83.01 | 81.84 |
| 120,000 | 87.62 | 87.91 | 0.00 | 1.00 | 88.96 | 84.57 |
| 180,000 | 87.35 | 87.34 | 0.10 | 3.28 | 91.70 | 94.73 |
| 240,000 | 87.53 | 87.33 | 0.10 | 7.06 | 92.09 | 94.92 |
| 300,000 | 87.61 | 87.09 | 0.70 | 7.66 | 95.21 | 96.00 |
| 360,000 | 88.80 | 88.34 | 1.79 | 11.04 | 95.80 | 96.97 |
| 420,000 | 88.20 | 87.17 | 1.99 | 10.65 | 96.39 | 97.66 |
| 480,000 | 88.09 | 86.95 | 1.69 | 14.33 | 97.17 | 97.36 |
| 540,000 | 88.35 | 86.60 | 1.99 | 16.52 | 96.78 | 98.24 |
| 600,000 | 88.31 | 87.03 | 4.48 | 22.49 | 96.97 | 98.05 |
| 660,000 | 88.04 | 86.69 | 4.78 | 23.38 | 97.17 | 98.14 |
| 720,000 | 88.36 | 87.15 | 5.77 | 30.35 | 97.66 | 98.34 |
| 780,000 | 88.12 | 87.35 | 6.77 | 26.97 | 96.68 | 97.46 |
| 840,000 | 88.16 | 87.31 | 8.46 | 25.77 | 97.75 | 98.44 |
| 900,000 | 88.28 | 88.46 | 7.06 | 31.64 | 97.85 | 98.44 |
| 960,000 | 88.32 | 88.32 | 9.25 | 30.15 | 97.85 | 97.95 |
| 984,000 | 88.46 | 87.83 | 8.26 | 32.14 | 97.46 | 98.44 |
| 990,000 | 88.46 | 87.67 | 11.74 | 40.40 | 97.46 | 98.14 |
| 996,000 | 88.53 | 87.19 | 13.53 | 39.00 | 97.56 | 98.24 |

The early 6.23-point gap on letters shrank to 0.20 at 240k. On the ball, Dense first exceeded 10.60% at a saved Breakout exit at 360k. Random first did so at 978k, then fell below it at 984k. The long run changed the answer about learning the ball, especially for Random. Neither time is an estimate of the exact tick of acquisition.

## Did the two methods move the weights by the same amount?

We fixed Dense's learning rate before training. On the first Breakout visit of vm-00403 the two parameter vectors moved 1.19481% (Random) and 3.88867% (ordinary). We multiplied the ordinary rate of 0.00003 by their ratio to get 0.00000921758757463284. We defined a match as a Dense to Random displacement ratio between 0.8 and 1.2 on that visit.

Displacement is the Euclidean distance from the earlier weights to the later ones divided by the norm of the earlier weights, in percent. Reversals can cancel. The first column covers ticks 4k to 4.5k. Each subsequent tick column covers the 2,000 ticks of Breakout ending there. Late averages the last three Breakout visits. Overall compares 1M with the start.

| Method | 500 ticks | 6k | 60k | 480k | 984k | 990k | 996k | Late | Overall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random | 0.81 | 1.19 | 0.65 | 0.68 | 0.72 | 0.70 | 0.70 | 0.71 | 18.78 |
| Dense | 1.21 | 1.97 | 0.89 | 0.76 | 0.72 | 0.72 | 0.71 | 0.71 | 31.56 |

The ratio was **1.64** on the first visit, outside the planned range. Even the first 500 ticks gave 1.50. Late it was 1.01 and overall 1.68. We kept both rates fixed. This comparison cannot isolate a causal effect of choosing weights randomly. Reducing the learning rate also changes subsequent predictions, gradients and optimizer state.

### How often did each weight actually learn?

Both methods use the full 2,699,200-parameter predictor for inference and gradient computation, including biases and normalization. Random samples 269,920 distinct positions each update using seed 41801. Unchosen positions keep their weights, Adam moments and individual clocks unchanged. Adjacent overlap is the mean percentage of a mask selected again at the very next tick.

| Method | Ever updated | Min writes | Mean writes | Max writes | Adjacent overlap |
| --- | ---: | ---: | ---: | ---: | ---: |
| Random | 2,699,200 | 98,395 | 99,996.9 | 101,503 | 10.00 |
| Dense | 2,699,200 | 999,969 | 999,969.0 | 999,969 | 100.00 |

This gives each weight fewer updates without reserving permanent subsets for different worlds. Both still pay for a dense backward pass.

## Method, verification and limits

Each run starts from [P1 at 972k](../00241-discs/README.md) with fresh per-coordinate Adam state, betas 0.9 and 0.999, epsilon 1e-8 and no decay. The [frozen vision model](../00222-duration/README.md) had seen Breakout images. The six-layer predictor sees 24 frames and predicts eight jointly. Each time a new target window is complete it takes one step on the sum of latent and pixel mean squared error. There are 999,969 steps from tick 32 through 1M, including windows spanning switches. No replay, world labels, routing or resets. One stream, one initialization and one mask sequence limit generalization. The closed exam stayed sealed.

We checked the source recordings and starting weights, frozen vision, every trace row, 67 saves per run, all saved masks and 32-bit update clocks. Thirteen optimizer states per run support six independent step checks at ticks 32, 4,001, 44,001, 58,001, 60,001 and 996,001. These compare losses, masks, paused coordinates, clocks and a double-precision reference Adam step. The entire Random 60k prefix matched the pilot's trace, all 32 saved states and nine optimizer snapshots.

Random trained on the 3090 as in the pilot. Dense trained on the 4090. Both predictors were evaluated on the same 4090 with two independent paths. A separate reader recounted all 134 sets of open forecasts from the saved pixels. On the original 3090 the 32 Random checks reproduced the pilot's pixels, observed errors and scores exactly. On the 4090, 1.31% of those pixels changed by one gray level and no accuracy changed by more than 0.098 percentage points. Ball hit counts were identical across devices. This comparison tests inference differences. The effect of training on different cards remains unknown.

The first verifier advanced its own random generator while measuring the size of a draw. Its comparison at tick 31, before training, caught the extra draw. We reset the verifier to the original offset, added a regression test and reran both checks. No training or forecast changed. The first check is archived in `src/first-check`.

The archived folder `src/launch` preserves the launch manifests and original Makefile and evaluator. After observing the device difference we added the original-device check and recorded the cross-device differences separately. The training and forecast generation code, decision criteria and scores used for comparison stayed unchanged.

From this directory with the project environments and archives for vm-00222, vm-00241, vm-00402 and vm-00403, run

```sh
export OUT="$(mktemp -d)"
make test run CARD=0 DENSE_CARD=1 EVAL_CARD=1
```

Use the 3090 as card 0 and the 4090 as card 1. In the experiment, evaluation followed completed snapshots during training. The same commands run sequential stages by default. The archive includes raw counts, timing breakdowns, traces, saved weights, masks, clocks, forecasts, per-device checks and the interactive viewer.

A clean export of `exp/vm-00404` matched the source manifest and passed 67 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Keep lower-rate Dense as the baseline. Test a fresh random **30%** at the same 0.00003 rate, changing only the fraction updated relative to Random. A useful intermediate result would improve ball acquisition while keeping the smaller loss of Discs accuracy. Measure the ball after both intervening worlds again. A separate comparison with the other two worlds in reverse order could test whether Discs consistently suppresses the ball or whether the dip follows the first switch.
