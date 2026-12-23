# vm-00400 · Can a random newcomer earn training alongside four experienced Transformers?

**Complete · 2026-12-23.** Source `exp/vm-00400` · [Plan](../tasks/00415-newcomer.md) · [Inputs](../dev/newcomer_inputs.py) · [Starting weights](../dev/newcomer.py) · [Contest](../dev/tencontest.py) · [Checks](../dev/newcomer_check.py) · [Probes](../dev/newcomer_eval.py) · [Analysis](../dev/newcomer_scores.py) · [Media](../dev/newcomer_media.py) · [Makefile](Makefile)

**The fifth predictor trained, briefly.** New earned a seat in 11 of 1,199 challenges and took 208 of 119,938 updates (0.173%). It never held a seat longer than 32 ticks. All four pretrained models continued training in every cycle and took 99.83% of updates together. New finished near its starting accuracy on all three worlds.

[Explore the contests and the training timeline](/home/user/data/research/visual-motor-agent/exp_00400/comparison.html). The model marked **New** is the fifth predictor in this experiment. T4, T6, T8 and T10 keep their original IDs.

[Watch the contest](/home/user/data/research/visual-motor-agent/exp_00400/videos/forecast.mp4) · [Detailed results](/home/user/data/research/visual-motor-agent/exp_00400/summary.json)

![Training opportunities for the new and pretrained predictors](images/accuracy.png)

## Starting conditions

We picked the four busiest predictors over the last 180k ticks of [vm-00391](../00391-tencontest/README.md). They started that run randomly and trained on exactly Discs, Breakout and A. We loaded the final weights at one million ticks. We checked every parent against the original results manifest and counted actual updates from its log. Mixed windows contain two different worlds. We exclude them from the individual world columns throughout the pretraining table.

| Parent | Discs | Breakout | A | Mixed | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| T4 | 12,691 | 36,701 | 114,276 | 2,604 | 166,272 |
| T6 | 106,413 | 68,127 | 145,079 | 4,717 | 324,336 |
| T8 | 218,867 | 172,304 | 97,986 | 8,043 | 497,200 |
| T10 | 231,235 | 190,343 | 121,786 | 8,460 | 551,824 |

**New** is a fresh 2,699,200-parameter predictor with the same architecture. We used CPU seed 41501 and fresh private AdamW moments and clocks for all five. All use [vm-00222](../00222-duration/README.md) frozen shared vision. That gives New an already trained pixel interface. Only the prediction Transformer starts randomly.

Each of ten cycles visits Discs, Breakout and letter rule A for 2,000 ticks each. The motion recordings start from seed 415. The 40 boards beginning at 20000 are disjoint from the parents and open boards up to rotation. These boards also appeared in vm-00392, whose adapted weights were never loaded. An independent check compared all 24-frame inputs against the open histories. No world labels, resets at switches, training replay, patch weighting or balancing incentives enter the competition.

## Who actually trained?

At tick 24 all five forecast eight frames. The two with least squared pixel error when tick 32 arrives take both seats. They train independently every tick from 32 through 60,000 on the latest 24+8 window. At 40 and every 16 ticks thereafter, they and one randomly chosen inactive challenger issue forecasts before training on that tick. Shuffle the three inactive candidates and draw without replacement until a change or exhaustion. A strict win over the weaker incumbent earns a seat after the eight targets arrive and both incumbents have trained. The winner's first possible update comes one tick later. The last verdict carries no updates in this run.

Each seat trains one whole predictor with its own latent and pixel losses, learning rate 0.00003 and no weight decay. A challenger gets no update for trying. The 59,969 eligible ticks give 119,938 individual updates. Share uses that total. Late counts updates in the last 18,000 ticks. Trials and admissions count only the 3,748 scheduled contests, excluding calibration. First place includes incumbents. Visits and cycles count periods with any training. Longest and Idle are the longest consecutive stretches with and without training in eligible ticks.

| ID | Updates | Share % | Late | Trials | Admitted | First place | Visits | Cycles | First tick | Last tick | Longest | Idle |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| T4 | 19,584 | 16.328 | 5,984 | 816 | 34 | 908 | 22 | 10 | 3,057 | 60,000 | 2,016 | 4,000 |
| T6 | 28,736 | 23.959 | 7,808 | 682 | 127 | 464 | 28 | 10 | 945 | 60,000 | 3,888 | 2,224 |
| T8 | 39,329 | 32.791 | 12,416 | 456 | 80 | 1,409 | 30 | 10 | 32 | 58,048 | 2,625 | 2,016 |
| T10 | 32,081 | 26.748 | 9,760 | 595 | 91 | 964 | 27 | 10 | 32 | 59,536 | 2,736 | 4,032 |
| New | 208 | 0.173 | 32 | 1,199 | 11 | 3 | 10 | 7 | 3,041 | 49,264 | 32 | 17,568 |

New was active for 208 of the 59,969 training ticks (0.35% of eligible ticks). These are different denominators because two predictors learn on each tick. It trained in seven of ten cycles, with just 32 updates in the last 18,000 ticks. Its last update came at tick 49,264. The remaining 10,736 ticks went entirely to the pretrained models. There were 343 changes of training pair, 337 inside visits. The four established predictors dominated as a group while the pair kept changing.

### How the training changed

Updates by cycle, with trials and admissions of New. Top two is the combined percentage of updates taken by the two busiest models in that cycle. The last column counts the fewest models needed to cover 95% of updates.

| End | T4 | T6 | T8 | T10 | New | New trials | New entries | Top two % | For 95% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 6,000 | 2,048 | 1,856 | 4,289 | 3,713 | 32 | 118 | 2 | 67.03 | 4 |
| 12,000 | 2,048 | 2,560 | 3,264 | 4,112 | 16 | 117 | 1 | 61.47 | 4 |
| 18,000 | 2,016 | 3,344 | 4,128 | 2,496 | 16 | 119 | 1 | 62.27 | 4 |
| 24,000 | 1,968 | 3,104 | 4,352 | 2,496 | 80 | 119 | 3 | 62.13 | 4 |
| 30,000 | 1,536 | 2,512 | 4,080 | 3,856 | 16 | 117 | 1 | 66.13 | 4 |
| 36,000 | 2,000 | 3,280 | 2,896 | 3,808 | 16 | 123 | 1 | 59.07 | 4 |
| 42,000 | 1,984 | 4,272 | 3,904 | 1,840 | 0 | 121 | 0 | 68.13 | 4 |
| 48,000 | 1,984 | 3,872 | 4,304 | 1,840 | 0 | 122 | 0 | 68.13 | 4 |
| 54,000 | 2,032 | 1,392 | 4,208 | 4,336 | 32 | 122 | 2 | 71.20 | 4 |
| 60,000 | 1,968 | 2,544 | 3,904 | 3,584 | 0 | 121 | 0 | 62.40 | 4 |

### Did world switches create the openings?

First group by the final tick of the target window. Then count only windows contained in one world. The last row pools windows spanning worlds. A new board within A stays within A. A verdict and the training that follows it can fall in different categories.

| Windows | T4 | T6 | T8 | T10 | New | New trials | New entries |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Discs all | 384 | 10,560 | 17,489 | 11,409 | 96 | 401 | 5 |
| Breakout all | 144 | 2,688 | 18,368 | 18,736 | 64 | 394 | 3 |
| A all | 19,056 | 15,488 | 3,472 | 1,936 | 48 | 404 | 3 |
| Discs within | 180 | 10,281 | 17,459 | 11,364 | 96 | 397 | 5 |
| Breakout within | 144 | 2,580 | 18,058 | 18,534 | 64 | 390 | 3 |
| A within | 18,920 | 15,411 | 3,238 | 1,763 | 48 | 403 | 3 |
| Mixed | 340 | 464 | 574 | 420 | 0 | 9 | 0 |

**None of the 208 updates crossed a world change.** New trained for 96 ticks on Discs, 64 on Breakout and 48 on A. Its first success came on Breakout at tick 3,040.

There is a further distinction inside A. A changes the whole board every 500 ticks. All three admissions on A occurred 12 ticks into a new board, at 4,512, 16,512 and 22,512. All 48 following update windows still contained parts of two boards. New received zero A updates with all 32 frames on one board. This is a descriptive observation from the event times. It does not tell us why a challenger won.

All continuous training stretches of New are below. The window columns refer to the admission decision and the first training sample.

| Verdict | Window | First update | Window | Last update | Length |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3,040 | Breakout | 3,041 | Breakout | 3,056 | 16 |
| 4,512 | A | 4,513 | A | 4,528 | 16 |
| 7,392 | Discs | 7,393 | Discs | 7,408 | 16 |
| 16,512 | A | 16,513 | A | 16,528 | 16 |
| 19,152 | Discs | 19,153 | Discs | 19,184 | 32 |
| 20,368 | Breakout | 20,369 | Breakout | 20,400 | 32 |
| 22,512 | A | 22,513 | A | 22,528 | 16 |
| 27,392 | Breakout | 27,393 | Breakout | 27,408 | 16 |
| 31,568 | Discs | 31,569 | Discs | 31,584 | 16 |
| 49,152 | Discs | 49,153 | Discs | 49,168 | 16 |
| 49,248 | Discs | 49,249 | Discs | 49,264 | 16 |

### Which pairs occupied the seats?

The counts below cover training ticks. Exchanging first and second place keeps the same pair.

| Pair | Ticks | Share % |
| --- | ---: | ---: |
| T8+T10 | 26,465 | 44.13 |
| T4+T6 | 14,944 | 24.92 |
| T6+T8 | 9,984 | 16.65 |
| T6+T10 | 3,776 | 6.30 |
| T4+T8 | 2,800 | 4.67 |
| T4+T10 | 1,792 | 2.99 |
| T8+New | 80 | 0.13 |
| T10+New | 48 | 0.08 |
| T4+New | 48 | 0.08 |
| T6+New | 32 | 0.05 |

## Did the new predictor gain a skill?

We measured each model separately at zero and after each cycle. A requires the correct glyph at +7 on 14,336 cells. Object hits at +8 require detection within two pixels. Each check has 2,048 targets each for food and poison, 1,005 balls and 1,024 paddles. Copy repeats the last input. Pair averages two rounded predictions from the active pair following the final A visit. Auto independently selects one of five per question using error on the already observed frames 17–24, then forecasts from all 24. These checks do not affect training.

| Predictor | When | A | food | poison | ball | paddle |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| T4 | Start | 75.26 | 0.05 | 2.05 | 0.00 | 56.84 |
| T4 | End | 86.16 | 1.42 | 6.98 | 0.20 | 33.01 |
| T6 | Start | 75.14 | 6.10 | 14.89 | 0.00 | 76.27 |
| T6 | End | 70.47 | 0.88 | 1.37 | 0.20 | 85.16 |
| T8 | Start | 5.33 | 12.35 | 8.25 | 18.01 | 96.19 |
| T8 | End | 6.00 | 12.84 | 7.81 | 18.71 | 96.29 |
| T10 | Start | 4.84 | 4.64 | 4.69 | 22.39 | 96.58 |
| T10 | End | 6.27 | 8.45 | 16.36 | 14.63 | 95.41 |
| New | Start | 0.17 | 1.03 | 2.39 | 0.50 | 26.76 |
| New | End | 0.41 | 0.98 | 1.95 | 0.40 | 26.76 |
| Copy | End | 0.00 | 1.07 | 2.20 | 0.60 | 26.66 |
| Pair | End | 83.59 | 1.71 | 6.01 | 0.00 | 74.02 |
| Auto | End | 86.16 | 10.40 | 13.28 | 18.31 | 96.09 |

New on each checkpoint, including its cumulative updates and how often Auto selected it among 1,024 Discs, 1,024 Breakout and 896 A histories.

| Tick | Updates | A | food | poison | ball | paddle | Discs picks | Breakout picks | A picks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 0.17 | 1.03 | 2.39 | 0.50 | 26.76 | 2 | 1 | 0 |
| 6,000 | 32 | 0.16 | 0.93 | 2.20 | 0.60 | 26.76 | 3 | 7 | 0 |
| 12,000 | 48 | 0.17 | 1.03 | 2.29 | 0.50 | 26.66 | 7 | 7 | 0 |
| 18,000 | 64 | 0.21 | 1.03 | 2.39 | 0.50 | 26.66 | 2 | 5 | 0 |
| 24,000 | 144 | 0.25 | 1.03 | 2.10 | 0.60 | 26.56 | 2 | 8 | 0 |
| 30,000 | 160 | 0.39 | 1.03 | 2.15 | 0.60 | 26.66 | 1 | 4 | 0 |
| 36,000 | 176 | 0.40 | 1.07 | 2.05 | 0.40 | 26.66 | 2 | 22 | 0 |
| 42,000 | 176 | 0.40 | 1.07 | 2.05 | 0.40 | 26.66 | 2 | 5 | 0 |
| 48,000 | 176 | 0.40 | 1.07 | 2.05 | 0.40 | 26.66 | 2 | 6 | 0 |
| 54,000 | 208 | 0.41 | 0.98 | 1.95 | 0.40 | 26.76 | 2 | 34 | 0 |
| 60,000 | 208 | 0.41 | 0.98 | 1.95 | 0.40 | 26.76 | 2 | 13 | 0 |

There is little evidence of useful acquisition by New. Letter accuracy moved from 0.17% to 0.41%. Food fell from 1.03% to 0.98% and ball from 0.50% to 0.40%. At 60k, Auto chose New on just two Discs and 13 Breakout questions, and no A questions. The final active pair T4 and T6 scored 83.59% on letters together. Their average prediction correctly located none of the 1,005 eligible balls. The per-question selector could recover 18.31% ball accuracy from the bank.

## Verification and limits

We authenticated each starting vector, the parent trace and the four sets of initial predictions. Independent checks replayed all routing decisions, reconstructed the training pair on every tick, checked the saved optimizer clocks and weights, and compared 718 sampled contests with their recorded costs. Separate AdamW optimizers reproduced updates in short stretches from the start and the 6k checkpoint. A second inference path regenerated all open pixels and observed errors. A separate scoring pass recounted the glyphs, object hits, misses, pair scores and Auto choices.

One life, one random initialization, a fixed world order and unequal prior exposure. All post-training saves are after a full cycle, so Pair has just finished A and need not be the pair working on the other worlds. No closed exam was used.

From this directory with the project environments and archives for vm-00222 and vm-00391, run

```sh
export OUT="$(mktemp -d)"
make test run CARD=1
```

Training used the 4090 and the independent open forecasts used the 3090 in PCI bus order. The original evaluation followed completed training checkpoints. The Makefile runs the same stages sequentially. The archive holds the complete stream, optimizer snapshots, training trace, selected live forecasts and open predictions.

A clean export of `exp/vm-00400` matched the source manifest and passed 56 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Compare the same competition with a fixed minimum learning period after a successful challenge. For example, give any new entrant 256 ticks before it can be displaced and keep the other seat open to competition. Measure both skill gained and updates displaced from the four incumbents. This would test whether the short training stretches are the bottleneck.
