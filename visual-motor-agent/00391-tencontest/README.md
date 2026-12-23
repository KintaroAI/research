# vm-00391 · Four of ten Transformers took most of the training

**Complete · 2026-12-22.** Source `exp/vm-00391` · [Plan](../tasks/00406-tencontest.md) · [Inputs](../dev/tencontest_inputs.py) · [Training](../dev/tencontest.py) · [Open tests](../dev/tencontest_eval.py) · [Analysis](../dev/tencontest_scores.py) · [Media](../dev/tencontest_media.py) · [Makefile](Makefile)

**The competition settled around two overlapping roles.** T4 and T6 learned the letter shift. T8 and T10 became the strongest Breakout predictors. Discs drew mainly on T6, T8 and T10, and none consistently cleared the food criterion. In the last 180,000 ticks those four models took 95.93% of updates combined. Adding T9 was necessary to reach 95% in each individual 30,000-tick window. All ten received updates in every late window.

At the end, T4 scored 75.26% on letters and T10 located 22.39% of balls within two pixels. Averaging the final Breakout pair on all three tests gave just 5.48% on letters. Selecting a model separately for each open history recovered 75.08% on letters without further training. An active pair can give a very incomplete picture of what the ten models know.

[Explore all 62,498 contests and 15 checkpoints](/home/user/data/research/visual-motor-agent/exp_00391/comparison.html). Scrub to any decision or select a world to compare the ten predictors. The timeline shows both active models and the challenger.

[Watch the opening, middle and late visits](/home/user/data/research/visual-motor-agent/exp_00391/videos/forecast.mp4) · [Detailed results](/home/user/data/research/visual-motor-agent/exp_00391/summary.json)

![Training share, dominant pairs by world, and independent final open scores](images/accuracy.png)

## Two continue, one tries

We tested whether prediction error alone would keep giving all ten randomly initialized Transformers a chance to learn. Two trained on every tick from 32 to 1,000,000. The other eight kept their weights and optimizer states. No replay, balancing term or world label influenced training or selection. Each model had its own 2,699,200 parameters, private AdamW moments and clock. The encoder and decoder were shared and frozen at [vm-00222](../00222-duration/README.md).

Discs, Breakout and letter rule A alternated every 2,000 frames. One million ticks covered 167 visits each to Discs and Breakout, and 166 to A. Each A visit showed four fresh permutations of 16 letters for 500 ticks each. Every seven ticks the letters advance one place around the board. All three worlds used the same 64 × 64 pixel interface. Histories, model selection and optimizers continued across every cut.

At tick 24 all ten forecast the following eight frames. With independent internal weights but a zero-initialized output projection, all ten made the same first prediction. The index tie break seated T1 and T2 at tick 32. They trained alone for the opening Discs visit. All ten had received updates by tick 4,000.

Every 16 ticks starting at tick 40, the pair and one inactive model issued independent eight-frame forecasts from the latest 24 frames before that tick’s training. A seeded shuffle offered outsiders without replacement, restarting after admission or exhaustion. Eight ticks later the incumbents completed their update, then the three saved forecasts competed on pixel MSE. A challenger had to beat the weaker incumbent strictly. The next tick used the two lowest errors, breaking ties in favor of incumbents and then by index. A challenger received no training for its trial. This only compares three models at each decision. The most accurate of the ten might be waiting.

## Who trained?

Each tick after the first 31 contributes two updates. Over all 1,999,938 updates, T10 + T8 took 52.45%. In the last 180k, T10 + T8 took 60.92%. The smallest fixed set covering at least 95% **in every one** of the six late windows needed **5** models. The qualifying smallest set was T4 + T6 + T8 + T9 + T10. Only T4, T6, T8 and T10 received at least 1% in every late window.

| Ticks | Two busiest | Top 2 | Top 3 | For 95% | Effective | Admitted | Rate | Rank only |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0–30k | T1 + T4 | 28.48% | 40.36% | 10 | 9.33 | 483/1,873 | 25.79% | 590 |
| 820–850k | T8 + T10 | 60.16% | 76.45% | 5 | 4.27 | 99/1,875 | 5.28% | 618 |
| 850–880k | T10 + T8 | 65.95% | 89.55% | 4 | 3.54 | 104/1,875 | 5.55% | 611 |
| 880–910k | T6 + T8 | 58.77% | 86.48% | 4 | 3.81 | 89/1,875 | 4.75% | 627 |
| 910–940k | T10 + T8 | 66.40% | 86.35% | 4 | 3.57 | 81/1,875 | 4.32% | 628 |
| 940–970k | T10 + T6 | 62.13% | 84.85% | 4 | 3.78 | 133/1,875 | 7.09% | 635 |
| 970–1000k | T8 + T10 | 58.80% | 85.28% | 4 | 3.84 | 169/1,875 | 9.01% | 574 |
| Last 180k | T10 + T8 | 60.92% | 84.63% | 4 | 3.90 | 675/11,250 | 6.00% | 3693 |
| Whole run | T10 + T8 | 52.45% | 68.67% | 8 | 5.49 | 5,781/62,498 | 9.25% | 16031 |

The effective count is 1 divided by the sum of squared update fractions. It equals the number of equally busy models that would give the same concentration. Each row ranks the models again. Rank-only changes reverse the two incumbents without admitting an outsider. The six late bins end at the last tick and are separate from the chart’s 30k bins starting from zero.

There were 5,782 uninterrupted pair runs, ignoring rank changes. The opening run was T1 + T2 from 32 through 2,144 (2,113 ticks). The longest was T8 + T10 from 384,481 through 388,512 (4,032 ticks). The final training run was T8 + T10 from 999,953 through 1,000,000 (48 ticks). Median duration was 48 ticks. 35 lasted at least 2,000 ticks. The verdict at 1M selected T8 + T10 with no subsequent training.

### Did switches happen inside a world?

**Yes, in 86 of the last 90 visits.** Comparing consecutive unordered pairs of writers inside each visit shows at least one membership change on 28 of 30 Discs visits, 28 of 30 Breakout visits and all 30 A visits. There were 671 such changes. Another four admissions occurred on the final tick of a visit. T8 and T10 filled both seats at all six late checkpoints, yet they appeared together in just 4,477 of 11,250 late contests (39.80%).

### Final 180k by world

| World | Most common pair | Uses / 3,750 | Frequency | Two busiest | Updates | Within only¹ | For 95% | Admitted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Discs | T8 + T10 | 1509 | 40.24% | T10 + T8 | 68.33% | 69.19% | 3 | 256 |
| Breakout | T8 + T10 | 2553 | 68.08% | T10 + T8 | 83.84% | 83.94% | 3 | 243 |
| A | T4 + T6 | 1442 | 38.45% | T4 + T6 | 61.97% | 62.75% | 5 | 176 |

Pair frequency uses the unordered incumbents when the forecast was issued. The training shares count each model separately. No world reached the planned 80% threshold for one recurring pair. ¹ The within-only column recomputes the two highest shares after excluding 32-frame windows spanning two worlds. The interactive viewer lists mixed windows separately. Its world rows use the within-only convention.

| ID | All updates | All | Late | Discs | Breakout | A | Tried | Entered | First | Last update |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| T1 | 65,681 | 3.28% | 0.20% | 0.09% | 0.27% | 0.25% | 1357 | 28 | 8 | 990,800 |
| T2 | 65,009 | 3.25% | 0.12% | 0.05% | 0.24% | 0.08% | 1383 | 20 | 8 | 995,024 |
| T3 | 41,184 | 2.06% | 0.18% | 0.08% | 0.25% | 0.21% | 1398 | 29 | 10 | 994,528 |
| T4 | 166,272 | 8.31% | 11.30% | 0.79% | 2.11% | 31.00% | 1079 | 67 | 1573 | 999,664 |
| T5 | 79,168 | 3.96% | 0.53% | 0.33% | 0.89% | 0.36% | 1361 | 41 | 10 | 995,600 |
| T6 | 324,336 | 16.22% | 23.71% | 28.17% | 11.97% | 30.97% | 804 | 165 | 2146 | 999,952 |
| T7 | 49,008 | 2.45% | 0.36% | 0.04% | 0.43% | 0.60% | 1375 | 26 | 7 | 986,128 |
| T8 | 497,200 | 24.86% | 28.26% | 31.95% | 39.89% | 12.95% | 649 | 121 | 3571 | 1,000,000 |
| T9 | 160,256 | 8.01% | 2.68% | 2.11% | 0.00% | 5.92% | 1323 | 53 | 44 | 997,648 |
| T10 | 551,824 | 27.59% | 32.66% | 36.39% | 43.95% | 17.65% | 521 | 125 | 3873 | 1,000,000 |

The three world columns and trial counts use only the last 180k. “Tried” counts challenges, “Entered” successful challenges and “First” first-place finishes among all three participants. World attribution uses the last target tick. Across the whole run 30,938 individual updates and 499 forecasts straddled a world boundary. Changes of board within A stay inside A.

## Does time in the pair correspond to skill?

T4, T6, T8 and T10 accounted for 98.19% of updates in the last 30k. T4 received 37,200 of its 40,672 late updates on A. T6 split most of its time between A and Discs. The highest late shares on both motion worlds went to T8 and T10. T9 remained an occasional learner. The other five each received under 1% of all late updates. They still competed, but none met a repeated acquisition criterion.

T4 and T6 each scored just over 75% on A at the end. For Breakout, T8 and T10 each exceeded 96% on the paddle, while ball accuracy stayed under 23%. On food, T10 crossed the margin at 910k and T8 crossed it at 1M. Neither repeated that result. The all-ten suffix choice favored T4 on 835 of the 896 letter histories. This is evidence for useful skills outside the current pair. It does not show that the live router retrieves them as quickly as the diagnostic can.

| Predictor | A | Food | Poison | Ball | Paddle | Readings above margin¹ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| T1 | 1.56 | 1.03 | 2.15 | 0.50 | 26.66 | 0 / 0 / 0 |
| T2 | 0.92 | 1.03 | 2.05 | 0.50 | 26.56 | 0 / 0 / 0 |
| T3 | 0.79 | 1.03 | 2.39 | 0.50 | 26.76 | 0 / 0 / 0 |
| T4 | 75.26 | 0.05 | 2.05 | 0.00 | 56.84 | 6 / 0 / 0 |
| T5 | 3.22 | 0.93 | 2.39 | 0.60 | 36.82 | 0 / 0 / 0 |
| T6 | 75.14 | 6.10 | 14.89 | 0.00 | 76.27 | 6 / 0 / 0 |
| T7 | 2.67 | 1.03 | 2.25 | 0.50 | 26.66 | 0 / 0 / 0 |
| T8 | 5.33 | 12.35 | 8.25 | 18.01 | 96.19 | 0 / 1 / 6 |
| T9 | 4.64 | 3.86 | 10.79 | 0.30 | 36.62 | 0 / 0 / 0 |
| T10 | 4.84 | 4.64 | 4.69 | 22.39 | 96.58 | 0 / 1 / 6 |
| Initial T1–T10 | 0.17 | 1.03 | 2.39 | 0.50 | 26.76 | — |
| Copy | 0.00 | 1.07 | 2.20 | 0.60 | 26.66 | — |
| Final pair | 5.48 | 8.59 | 6.84 | 12.44 | 96.58 | — |
| Suffix choice | 75.08 | 8.54 | 10.55 | 19.10 | 93.85 | — |

Numbers are percentages on the same open histories after one million ticks. A scores exact characters at +7 (14,336 letters on 128 boards, seven ages). At +8 an object must be detected within two pixels of the target. There are 2,048 food discs, 2,048 poison discs, 1,005 eligible balls and 1,024 paddles. A fixed guess of one letter everywhere gets 6.25% because each board contains each letter once. Copy repeats the last image. A good paddle score alone says little about tracking the ball.

¹ Counts out of six late checks for A / food / ball. A and food need at least 10 percentage points above **both** that model’s start and Copy, ball needs at least 2. Two qualifying readings count as partial acquisition. Models meeting this repeated criterion were **T4 + T6** for A, **—** for food and **T8 + T10** for ball (— means none). These descriptive thresholds do not establish mastery. The six readings reuse the same questions and are not independent.

“Final pair” averages the two models selected after the last verdict on every open history, averaging the two byte images and rounding ties to even. “Suffix choice” is a separate diagnostic. It tries all ten on frames 1–16 to predict the already observed frames 17–24 and selects the lowest pixel error per question before forecasting from all 24 frames. Neither procedure fed labels back to the live router.

### Best individual at each checkpoint

| Ticks | Selected next | A | Food | Poison | Ball | Paddle |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0k | — | T1 · 0.17 | T1 · 1.03 | T1 · 2.39 | T1 · 0.50 | T1 · 26.76 |
| 6k | T2 + T6 | T4 · 1.15 | T7 · 1.07 | T3 · 2.39 | T7 · 0.60 | T2 · 26.95 |
| 30k | T4 + T9 | T1 · 1.33 | T9 · 1.22 | T6 · 2.54 | T3 · 0.60 | T6 · 26.95 |
| 60k | T4 + T7 | T7 · 1.30 | T4 · 1.22 | T7 · 2.64 | T1 · 0.60 | T4 · 27.15 |
| 120k | T4 + T3 | T1 · 1.49 | T7 · 1.17 | T6 · 3.03 | T3 · 0.60 | T6 · 27.54 |
| 240k | T6 + T10 | T6 · 6.00 | T1 · 1.07 | T6 · 3.76 | T2 · 0.60 | T8 · 36.33 |
| 480k | T10 + T6 | T4 · 11.23 | T6 · 1.71 | T6 · 9.47 | T10 · 0.80 | T8 · 71.88 |
| 720k | T6 + T10 | T4 · 25.53 | T6 · 1.46 | T6 · 8.45 | T10 · 13.33 | T8 · 81.54 |
| 820k | T10 + T8 | T6 · 47.41 | T8 · 8.35 | T6 · 25.83 | T8 · 5.97 | T8 · 96.09 |
| 850k | T8 + T10 | T6 · 44.60 | T8 · 9.23 | T6 · 18.85 | T8 · 7.56 | T8 · 94.34 |
| 880k | T10 + T8 | T6 · 65.24 | T8 · 8.35 | T6 · 22.22 | T8 · 6.37 | T8 · 94.92 |
| 910k | T8 + T10 | T4 · 80.02 | T10 · 15.14 | T10 · 29.74 | T10 · 15.82 | T8 · 96.48 |
| 940k | T10 + T8 | T4 · 77.46 | T6 · 8.84 | T6 · 25.93 | T10 · 20.30 | T8 · 96.68 |
| 970k | T10 + T8 | T4 · 74.87 | T6 · 9.72 | T6 · 18.02 | T10 · 17.21 | T8 · 96.78 |
| 1000k | T8 + T10 | T4 · 75.26 | T8 · 12.35 | T6 · 14.89 | T10 · 22.39 | T10 · 96.58 |

Each cell uses the most successful model on that column’s targets, lowest ID on ties. This hindsight comparison can combine five different models. It does not represent a deployable policy.

### Missed detections at 1M

| Predictor | Food | Poison | Ball | Paddle |
| --- | ---: | ---: | ---: | ---: |
| T1 | 0 | 0 | 745 | 13 |
| T2 | 0 | 0 | 737 | 13 |
| T3 | 0 | 0 | 735 | 13 |
| T4 | 1922 | 1290 | 954 | 120 |
| T5 | 60 | 85 | 810 | 15 |
| T6 | 767 | 1045 | 972 | 17 |
| T7 | 0 | 0 | 733 | 13 |
| T8 | 1014 | 1330 | 712 | 16 |
| T9 | 587 | 486 | 933 | 266 |
| T10 | 1647 | 1669 | 662 | 18 |
| Copy | 0 | 0 | 843 | 14 |
| Pair | 1414 | 1565 | 817 | 20 |
| Auto | 985 | 1235 | 716 | 18 |

A displacement of more than two pixels counts as an incorrect location. A miss here means the object was not detected at all.

### A prediction can earn hits while drawing the wrong world

![The first open question per world, with the last input, the true future and four individual forecasts at 720k, 820k and one million ticks](images/examples.png)

At 720k T10 scored 134 of 1,005 ball hits (13.33%). The first Breakout example shows bright shapes resembling the letter grid. The ball detector can reward a shape near the target even in a cluttered image. T10’s 720k score needs that caveat. The all-ten suffix test chose T10 on 0 of 1,024 Breakout questions and got 5 hits. It saw the whole frame and its score included the extra shapes. At 820k the grid is gone from this example.

We selected these four models and added the illustration after seeing the 720k results. Each checkpoint shows the first open history of each world. The checkpoints through 720k all end after A, except initialization. Every checkpoint from 820k onward ends after Breakout. In particular, **all six late skill tests sample the same cycle phase**. They do not tell us how scores change immediately after the two other worlds.

## What did the live forecasts cost?

| Window | Trials | First | Second | Trial | Pair mean | Copy | Flat |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| First 30k | 1873 | 34.7536 | 35.0375 | 37.5425 | 34.7943 | 33.6759 | 50.8300 |
| Whole run | 62498 | 13.2173 | 15.4046 | 33.5867 | 13.3476 | 33.5405 | 50.3517 |
| Within | 61999 | 13.0954 | 15.2694 | 33.5602 | 13.2381 | 33.6713 | 50.3514 |
| Mixed | 499 | 28.3580 | 32.2078 | 36.8730 | 26.9579 | 17.2859 | 50.3866 |
| Last 180k | 11250 | 7.8683 | 8.7363 | 28.9860 | 7.7686 | 33.5605 | 50.4423 |
| Discs late within | 3720 | 5.5291 | 5.8878 | 11.9360 | 5.3933 | 12.3460 | 15.0464 |
| Breakout late within | 3720 | 1.0968 | 1.2054 | 3.6879 | 0.9971 | 2.9172 | 10.6494 |
| A late within | 3720 | 16.7141 | 18.8587 | 71.2399 | 16.6919 | 85.8107 | 125.6342 |

Pixel mean squared errors × 1,000, lower is better. All eight target frames count. First and second refer to the incumbent order **before** seeing these targets. Pair mean scores the unrounded average prediction. Copy holds the last observed frame. Flat fills the forecast with the most frequent gray level in that frame, breaking ties toward the darker shade. We added this diagnostic after the 240k check showed frequent selection despite missing objects. It had no role in training or in the planned criteria. Each row compares forecasts of the same clips with no retrospective substitutions. Within excludes all cuts between worlds.

Over the late within-world Discs forecasts the incumbent average beat both Copy and Flat on pixel error. That improvement coexisted with weak food localization. The router rewards matching the whole eight-frame sequence, and a small moving object contributes only part of the error.

## Limitations and verification

One initialization and one recording cannot tell us how often this outcome recurs. There was no random-routing or single-model control. All three worlds returned regularly, so a late score can reflect relearning. A model that rarely trained and never acquired a skill gives no evidence of forgetting it. No closed exam was opened.

The [contest audit](../dev/tencontest_check.py) replayed every draw, verdict and training assignment, checked private clocks, saved row hashes and sampled forecasts. All ten trained between every pair of saved states, so the snapshots alone cannot verify idle rows. The [gradient audit](../dev/tencontest_grad.py) reproduced the first 6,000 ticks from seed, then checked shorter segments from later full checkpoints. It checked the state of all ten models, including idle rows, and compared sampled updates against ten separate ordinary AdamW optimizers over 737 ticks (1,474 individual updates). An initial independent forecast comparison at tick 2,024 differed by up to 0.000098. Explicitly freezing the verification reader during inference, as in training, restored exact agreement without any tolerance. [GPU verification](../dev/tencontest_verify.py) regenerated every stored open forecast and observed suffix error. A [separate CPU recount](../dev/tencontest_open.py) checked all scores, misses and selection counts.

From this directory with the project environments and archives for vm-00222, run

```sh
export OUT="$(mktemp -d)"
make test run CARD=1
```

Use a 4090 for training (CARD=1) and a 3090 for the open checks (EVAL_CARD=0) in PCI bus order. The original run evaluated checkpoints on the second GPU while training continued. The Makefile can run them in sequence. To exercise the offline page as well, run `make browser` with Node, Playwright and Chromium installed.

Predictor seed 23301 uses the same CPU initialization stream as the earlier cold competition. AdamW uses learning rate 0.00003, no weight decay and one independent latent-plus-pixel objective per active model. The trial order uses seed [406, 1]. The two motion streams started at seed 406. Thirteen Breakout visits contained an exact match to an open input history and were redrawn with seed 407, with one needing another draw with seed 408. The filter used only the observed 24 frames. All 664 training boards were distinct from one another and the open boards up to rotation.

The data folder holds `stream/inputs.json`, `Cold/training.npz`, `Cold/samples.npz`, the saved states, raw forecasts, verification logs, `summary.json` and a checksum manifest. The summary includes all visits, all bins and every model’s changes from its initial and Copy scores. Stored IDs are zero-based, so 0 corresponds to T1. The video shows every contest in the first 6,000 ticks and in the 6,000 ticks following 498k and 990k. Each image shows the final frame of the indicated eight-frame forecast.

A clean export of `exp/vm-00391` matched the source manifest and passed 46 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Keep the trained models fixed and compare whole-frame error with error weighted toward pixels that changed in the observed history. Use only past frames to choose the model. Measure food and ball hits, extra detections and the cost of leaving A. For the next training run, sample after each world in the cycle and compare against a random admission rule with the same number of updates.
