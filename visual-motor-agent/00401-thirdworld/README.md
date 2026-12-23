# vm-00401 · Does a random Transformer take up Breakout when the other two know Discs and A?

**Complete · 2026-12-23.** Source `exp/vm-00401` · [Plan](../tasks/00416-thirdworld.md) · [Inputs](../dev/thirdworld_inputs.py) · [Starting weights](../dev/thirdworld.py) · [Contest](../dev/tencontest.py) · [Checks](../dev/thirdworld_check.py) · [Probes](../dev/thirdworld_eval.py) · [Scores](../dev/thirdworld_scores.py) · [Live letters](../dev/thirdworld_letters.py) · [Media](../dev/thirdworld_media.py) · [Makefile](Makefile)

**New earned training in all ten Breakout visits and learned little from it.** It trained on 528 of the 20,000 Breakout ticks. Its ball accuracy was 0.60% before the first visit and 0.60% at the end. P1 and P2 learned to locate the paddle while losing accuracy on their old skills. None cleared the ball criterion.

[Explore the first Breakout visit and every contest](/home/user/data/research/visual-motor-agent/exp_00401/comparison.html). P1 and P2 are the pretrained Transformers. New starts randomly.

[Watch the contest](/home/user/data/research/visual-motor-agent/exp_00401/videos/forecast.mp4) · [Detailed results](/home/user/data/research/visual-motor-agent/exp_00401/summary.json)

![Training shares for three predictors and their ball accuracy through 60k](images/accuracy.png)

## What was new to the predictors?

Both parents started with 480,000 ticks on A and 480,000 on Discs from [vm-00241](../00241-discs/README.md). P1 continued on A there. P2 trained on Discs after the same fork in [vm-00243](../00243-reverse-gap/README.md). Each branch added 12,000 ticks. We authenticated the checkpoint files, the weight hashes, the two training schedules and their clocks. These are distinct parameter vectors with a shared ancestor. They have equal training time.

| Model | Discs ticks | A ticks | Breakout ticks | Prior updates |
| --- | ---: | ---: | ---: | ---: |
| P1 | 480,000 | 492,000 | 0 | 911,736 |
| P2 | 492,000 | 480,000 | 0 | 911,736 |
| New | 0 | 0 | 0 | 0 |

The third predictor starts with the same seed 41501 weights as New in [vm-00400](../00400-newcomer/README.md). We reset all optimizer moments and clocks. Each predictor has 2,699,200 parameters. The frozen [vm-00222](../00222-duration/README.md) visual encoder and decoder have seen Breakout imagery. Its dynamics are new to the prediction Transformers.

We reused the 30 visits from vm-00400 in a different order. Every 6,000 ticks the stream passes through Discs, A and Breakout for 2,000 ticks each. Each A visit contains four 500-tick letter boards. The router sees pixels without the world, boundaries or clock. No training replay, guaranteed training, balancing penalty or patch weighting.

After 24 observations all three predict the next eight frames. At tick 32 the two with the lowest mean squared pixel error start learning. Starting at tick 40 and every 16 ticks thereafter, everyone forecasts together before the current update. With three models the lone inactive candidate always gets to challenge. After eight more frames it has to beat the weaker incumbent strictly. Both existing learners train on the verdict tick. Any replacement starts the next tick. Each learner minimizes latent plus pixel errors with private AdamW at 0.00003 and no weight decay.

## Who learned the new skill?

The main test asks for the ball within two pixels at +8. To pass, each predictor must beat the better of copying and its own pre-arrival score by at least ten percentage points at both 54k and 60k. Best requires the highest individual accuracy at both checks, with no tie. We separately ask whether New trained on at least half of the 5,907 windows fully inside the last three Breakout visits.

| Model | Before | Floor | 54k | 60k | Acquired | Best |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| P1 | 0.10 | 10.60 | 0.10 | 0.80 | No | No |
| P2 | 0.10 | 10.60 | 0.20 | 0.70 | No | No |
| New | 0.60 | 10.60 | 0.60 | 0.60 | No | No |

All three fell below the ball threshold. On the final check, even the strongest individual score was 0.80%. P1 and P2 rose from 9.08% and 8.40% on the paddle before Breakout to 80.18% and 79.10% afterward. New remained at 26.76% on the paddle. A higher ball score than both incumbents at 54k reflects how poorly they did at that check.

### The first visit and subsequent visits

Percent correct at +8, from the same open histories. Tick 4,000 is the final tick before the first Breakout image. The next three checks come after 500, 1,000 and 2,000 Breakout ticks. Every subsequent save follows another Breakout visit. The last column gives the number of Breakout questions for which the separate history-based selector chose New.

| Tick | P1 ball | P2 ball | New ball | P1 paddle | P2 paddle | New paddle | New picks of 1,024 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.00 | 0.00 | 0.50 | 3.52 | 1.27 | 26.76 | 275 |
| 4,000 | 0.10 | 0.10 | 0.60 | 9.08 | 8.40 | 26.76 | 422 |
| 4,500 | 0.00 | 0.10 | 0.60 | 28.81 | 29.79 | 26.66 | 7 |
| 5,000 | 0.00 | 0.00 | 0.60 | 66.60 | 65.53 | 26.66 | 69 |
| 6,000 | 0.00 | 0.10 | 0.60 | 70.12 | 70.90 | 26.76 | 43 |
| 12,000 | 0.10 | 0.00 | 0.60 | 68.36 | 62.50 | 26.76 | 6 |
| 18,000 | 0.10 | 0.00 | 0.60 | 67.68 | 67.29 | 26.66 | 87 |
| 24,000 | 0.10 | 0.10 | 0.60 | 55.66 | 55.86 | 26.66 | 125 |
| 30,000 | 0.30 | 0.30 | 0.50 | 65.62 | 66.02 | 26.56 | 4 |
| 36,000 | 0.60 | 0.70 | 0.50 | 70.21 | 69.43 | 26.76 | 73 |
| 42,000 | 1.19 | 1.39 | 0.50 | 70.51 | 68.65 | 26.66 | 86 |
| 48,000 | 1.39 | 1.59 | 0.50 | 79.69 | 79.98 | 26.56 | 42 |
| 54,000 | 0.10 | 0.20 | 0.60 | 71.19 | 69.04 | 26.66 | 4 |
| 60,000 | 0.80 | 0.70 | 0.60 | 80.18 | 79.10 | 26.76 | 31 |

## Did New get an opportunity to learn?

At each eligible tick two models train. The percentage of ticks with New active is twice its percentage of individual updates. We count trials and entries by the last target tick. First place includes incumbents and excludes the initial calibration. The overall counts cover all 59,969 eligible ticks. Longest refers to consecutive training ticks.

| Model | Updates | Share % | Trials | Entries | First place | First update | Last update | Longest | Visits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| P1 | 59,681 | 49.76 | 18 | 18 | 1,975 | 32 | 60,000 | 11,889 | 30 |
| P2 | 59,505 | 49.61 | 29 | 29 | 1,735 | 32 | 60,000 | 6,096 | 30 |
| New | 752 | 0.63 | 3,701 | 46 | 38 | 3,009 | 58,208 | 32 | 22 |

The two pretrained models took 99.37% of individual updates. New was the challenger in 3,701 of 3,748 contests. It earned 46 admissions and trained for at most 32 consecutive ticks. It had already received 16 updates on A before Breakout appeared. Of its 752 updates, 528 came from Breakout. Breakout supplied 70.2% of its updates, yet New received just 1.32% of all updates during Breakout.

The rows below count only 32-frame windows within the named world unless marked All Breakout. All Breakout includes the 31 windows after each switch with earlier observations on A. Late covers the last three cycles. The last two rows subdivide within-A windows. Trials, entries and first places refer to New. Each verdict and each training example has its own window. An entry in one row can give training in another.

| Window | Ticks | P1 | P2 | New | New ticks % | New updates % | Trials | Entries | First |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All Breakout | 20,000 | 19,792 | 19,680 | 528 | 2.64 | 1.32 | 1217 | 33 | 27 |
| Discs | 19,690 | 19,674 | 19,690 | 16 | 0.08 | 0.04 | 1238 | 1 | 0 |
| A | 19,690 | 19,626 | 19,562 | 192 | 0.98 | 0.49 | 1228 | 12 | 11 |
| Breakout | 19,690 | 19,482 | 19,370 | 528 | 2.68 | 1.34 | 1207 | 33 | 27 |
| Discs late | 5,907 | 5,891 | 5,907 | 16 | 0.27 | 0.14 | 371 | 1 | 0 |
| A late | 5,907 | 5,875 | 5,891 | 48 | 0.81 | 0.41 | 369 | 3 | 3 |
| Breakout late | 5,907 | 5,827 | 5,843 | 144 | 2.44 | 1.22 | 363 | 8 | 8 |
| A same board | 18,760 | 18,760 | 18,728 | 32 | 0.17 | 0.09 | 1178 | 2 | 1 |
| A board cut | 930 | 866 | 834 | 160 | 17.20 | 8.60 | 50 | 10 | 10 |

### Inside each Breakout visit

The first two rows are cumulative parts of the first visit. The remaining rows give each full visit separately. All rows exclude windows spanning worlds. Trials, entries and first places refer to New.

| Window | Ticks | P1 | P2 | New | New ticks % | New updates % | Trials | Entries | First |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,500 | 469 | 469 | 453 | 16 | 3.41 | 1.71 | 29 | 1 | 1 |
| 5,000 | 969 | 969 | 953 | 16 | 1.65 | 0.83 | 60 | 1 | 1 |
| 6,000 | 1,969 | 1,969 | 1,921 | 48 | 2.44 | 1.22 | 121 | 3 | 3 |
| 12,000 | 1,969 | 1,953 | 1,905 | 80 | 4.06 | 2.03 | 119 | 5 | 3 |
| 18,000 | 1,969 | 1,921 | 1,937 | 80 | 4.06 | 2.03 | 119 | 6 | 4 |
| 24,000 | 1,969 | 1,969 | 1,953 | 16 | 0.81 | 0.41 | 123 | 1 | 1 |
| 30,000 | 1,969 | 1,953 | 1,905 | 80 | 4.06 | 2.03 | 119 | 5 | 5 |
| 36,000 | 1,969 | 1,953 | 1,953 | 32 | 1.63 | 0.81 | 122 | 2 | 0 |
| 42,000 | 1,969 | 1,937 | 1,953 | 48 | 2.44 | 1.22 | 121 | 3 | 3 |
| 48,000 | 1,969 | 1,937 | 1,953 | 48 | 2.44 | 1.22 | 121 | 3 | 3 |
| 54,000 | 1,969 | 1,937 | 1,921 | 80 | 4.06 | 2.03 | 119 | 4 | 4 |
| 60,000 | 1,969 | 1,953 | 1,969 | 16 | 0.81 | 0.41 | 123 | 1 | 1 |

The first Breakout update for New came at tick 4,033. New trained on 48 ticks during the first visit and 16 during the last one. Of the final 5,907 windows fully inside Breakout, it took one seat on just 144 (2.44%). It took a larger share here than on the two familiar worlds, but never reached half of those eligible ticks across the final three visits. The pair changed 93 times across the life. Of those changes, 92 took effect inside a visit.

### Which pair trained?

| Pair | Training ticks | Share % |
| --- | ---: | ---: |
| P1+P2 | 59,217 | 98.75 |
| P1+New | 464 | 0.77 |
| P2+New | 288 | 0.48 |

## What happened to Discs and A?

Each open check measures the same 14,336 letter positions at +7 and object detections at +8 on 2,048 targets of each disc type, 1,005 eligible balls and 1,024 paddles. Pair averages the rounded forecasts of the current pair. Auto chooses the model that made the smallest pixel error on predicting observations 17–24 from 1–16. It then predicts from all 24 observations. Pair is the same pair for all test histories. Auto makes a new decision for each history. Neither affects training.

| Model | Tick | A | Food | Poison | Ball | Paddle |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| P1 | 0 | 87.11 | 56.84 | 63.43 | 0.00 | 3.52 |
| P1 | 4,000 | 87.88 | 47.27 | 50.78 | 0.10 | 9.08 |
| P1 | 4,500 | 0.00 | 42.68 | 44.73 | 0.00 | 28.81 |
| P1 | 6,000 | 0.00 | 42.48 | 35.99 | 0.00 | 70.12 |
| P1 | 60,000 | 60.69 | 47.80 | 48.14 | 0.80 | 80.18 |
| P2 | 0 | 88.60 | 56.40 | 64.36 | 0.00 | 1.27 |
| P2 | 4,000 | 88.27 | 48.97 | 51.17 | 0.10 | 8.40 |
| P2 | 4,500 | 0.00 | 46.53 | 47.22 | 0.10 | 29.79 |
| P2 | 6,000 | 0.00 | 44.58 | 37.16 | 0.10 | 70.90 |
| P2 | 60,000 | 52.53 | 47.46 | 47.80 | 0.70 | 79.10 |
| New | 0 | 0.17 | 1.03 | 2.39 | 0.50 | 26.76 |
| New | 4,000 | 0.17 | 1.03 | 2.39 | 0.60 | 26.76 |
| New | 4,500 | 0.17 | 1.03 | 2.20 | 0.60 | 26.66 |
| New | 6,000 | 0.18 | 1.03 | 2.34 | 0.60 | 26.76 |
| New | 60,000 | 1.01 | 1.03 | 2.10 | 0.60 | 26.76 |
| Pair | 4,000 | 88.09 | 49.22 | 51.22 | 0.10 | 9.08 |
| Pair | 4,500 | 0.00 | 45.36 | 46.44 | 0.10 | 28.71 |
| Pair | 60,000 | 56.86 | 47.95 | 47.90 | 0.70 | 79.98 |
| Auto | 4,000 | 88.18 | 49.02 | 51.66 | 0.60 | 22.75 |
| Auto | 4,500 | 0.17 | 45.41 | 46.39 | 0.10 | 29.30 |
| Auto | 60,000 | 56.94 | 48.24 | 47.95 | 0.90 | 80.27 |
| Copy | All | 0.00 | 1.07 | 2.20 | 0.60 | 26.66 |

At tick 4,000 both pretrained models exceeded 87% on A. By tick 4,500 both scored zero on exactly the same open letter questions. At 60k they reached 60.69% and 52.53%. The final food scores of 47.80% and 47.46% were also below their initial 56.84% and 56.40%. Some food loss happened before the first Breakout frame. The full decline cannot be assigned to Breakout.

### During A and after Breakout

This additional timing check uses already recorded forecasts from the live contests. It was added during analysis because the regular checkpoints fall just after Breakout. Each live reading scores all 16 glyphs at +7 on the sampled windows contained entirely within one board. Models may still be adapting during those visits. The right columns use the fixed open test immediately after the subsequent Breakout visit. The questions, timing and amount of context within a board differ. Differences between these columns cannot directly measure forgetting.

| Cycle | Sampled windows | P1 live | P2 live | New live | P1 after | P2 after | New after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 23 | 89.95 | 89.95 | 0.00 | 0.00 | 0.00 | 0.18 |
| 2 | 21 | 94.64 | 94.05 | 0.30 | 0.00 | 0.00 | 0.24 |
| 3 | 23 | 85.87 | 86.14 | 0.54 | 0.00 | 0.00 | 0.54 |
| 4 | 21 | 91.07 | 90.48 | 0.30 | 4.09 | 2.93 | 0.73 |
| 5 | 23 | 87.77 | 87.23 | 0.82 | 5.13 | 3.03 | 0.59 |
| 6 | 21 | 91.67 | 92.26 | 1.49 | 59.39 | 28.43 | 0.89 |
| 7 | 23 | 89.67 | 88.32 | 0.27 | 53.34 | 26.24 | 0.98 |
| 8 | 21 | 95.54 | 93.75 | 0.30 | 30.10 | 17.33 | 1.12 |
| 9 | 23 | 88.86 | 86.96 | 1.09 | 52.68 | 51.80 | 0.70 |
| 10 | 21 | 95.54 | 95.24 | 0.60 | 60.69 | 52.53 | 1.01 |

On the 220 sampled forecasts per predictor, both parents could still perform the letter rule during A. Each averaged over 85% on every visit. The sharp drops on the open test after switching therefore do not establish permanent loss of the skill.

## Verification and limits

The input recording reproduces the vm-00400 stream hash when put back into its original order. No 24-frame input matched any open history. We checked the starting identities, empty optimizers, all 3,748 verdicts, 718 sampled forecast sets, the training pair on every tick and every checkpoint clock. Separate AdamW optimizers replayed short stretches including the first 500 ticks of Breakout and reproduced the 4,500-tick weights. Two independent inference paths agreed on all open images and observed errors. A second scorer recounted all open tests. Two glyph readers agreed on the sampled A predictions.

One life, one world order and two closely related starting points. The smaller bank, changed pretraining and reordered visits prevent attributing a difference from vm-00400 to novelty alone. The closed exam stayed sealed.

From this directory with the project environments and archives for vm-00222, vm-00241 and vm-00243, run

```sh
export OUT="$(mktemp -d)"
make test run CARD=1
```

Training used the 4090, with evaluation following completed saves on the 3090. The Makefile runs the stages sequentially. To reproduce the separate timing check on the recorded letter forecasts, run from this same directory after the main run.

```sh
(cd ../dev && ./venv/bin/python -B thirdworld_letters.py --out "$OUT")
```

The data archive includes the full training log, checkpoint weights, sampled contest forecasts, open predictions, summary and separate letters.json.

A clean export of `exp/vm-00401` matched the source manifest and passed 64 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Repeat this stream with a minimum stay for an admitted challenger. For example, protect one newly won seat for 256 ticks while leaving the other open to competition. Track how often New trains and whether the extra time raises ball accuracy without displacing the old skills. This tests whether brief access is limiting acquisition.
