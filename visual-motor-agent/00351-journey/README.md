# vm-00351 · One continuous run through noise, a new rule and six returning worlds

**Complete · 2026-12-22.** Source `exp/vm-00351` · [Plan](../tasks/00366-journey.md) · [Stream](../dev/journey_inputs.py) · [Router](../dev/journey_route.py) · [Learning](../dev/journey_train.py) · [Forecasts](../dev/journey_eval.py) · [Audit](../dev/journey_check.py) · [Makefile](Makefile)

**The last slot survived 4,096 shuffled ticks and learned F before the older worlds returned.** On the letters where F and D disagree, the model got both right 5.99% of the time before F, 80.54% after 500 ticks of F and 86.09% at the end. Both readers passed all six thresholds at all nine late readings. Ball prediction remained near zero.

[Watch the forecasts](/home/user/data/research/visual-motor-agent/exp_00351/videos/forecast.mp4) · [Detailed results](/home/user/data/research/visual-motor-agent/exp_00351/summary.json)

![Allocation, accuracy and retained learning in one 52,596-tick stream](images/accuracy.png)

## The test

The bank started from [vm-00337](../00337-relative/README.md) with Breakout, D, E and a frozen predictor covering A and Discs. One Transformer supplied the shared weights. Each adjustable specialist had its own 15,808 values in the same parameter positions. The backbone and [vision](../00222-duration/README.md) stayed frozen. There was no training replay.

1. Show 4,096 shuffled ticks, then only 500 F ticks from [vm-00350](../00350-shuffles/README.md). F changes three of D's sixteen letter mappings. The score requires both correct answers on 2,688 conflicting cells.
2. Continue without resetting state through all 60 unequal visits from [vm-00349](../00349-uneven/README.md). All six worlds return, including another 8,000 ticks of F. This tests learning during repeated exposure. It cannot measure 48,000 ticks of complete absence.
3. Read predictions from both the working model and the last confirmed weights. The live model may include recent changes that will later be discarded.

Each tick completed one 32-frame history. A signature and a flag for large error by the fixed reference were computed from that history. The router received neither a schedule nor a world label. On a poor match it could withhold updates while predictions continued. To spend capacity, 32 consecutive requests needed at least as much agreement as their proposed parent. At tick 4,183 the router copied D and its AdamW history into a new specialist for F. Repacking three saved optimizer histories into two paid for the extra values and key. The signature at tick 4,183 seeded F's key exactly once.

After recruitment, all four specialists could learn. A cold start used one quarter of the usual learning rate for that run. One writer worked provisionally. Its first 32 updates were saved only after another 32 uninterrupted updates. Routing keys used the same confirmation delay. A confirmed writer could evict the least recently committed optimizer history, leaving the other specialist's learned values intact.

## Predictions

All columns after the tick are percentages. Kept columns use confirmed weights. Food stayed at 55.91% and poison at 61.62%. The six late thresholds cover A+D, D, E, D+F, food and paddle.

| Tick | A+D | D | E | D+F | Kept D+F | Paddle | Kept paddle |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 86.19 | 89.42 | 89.29 | 5.99 | 5.99 | 73.44 | 77.25 |
| 500 | 86.19 | 89.42 | 89.29 | 5.99 | 5.99 | 75.59 | 75.59 |
| 3,000 | 86.19 | 89.42 | 89.29 | 5.99 | 5.99 | 75.59 | 75.59 |
| 4,096 | 86.19 | 89.42 | 89.29 | 5.99 | 5.99 | 75.59 | 75.59 |
| 4,596 | 86.19 | 89.42 | 89.29 | 80.54 | 80.51 | 75.59 | 75.59 |
| 6,000 | 86.19 | 89.42 | 89.29 | 80.17 | 80.17 | 76.86 | 69.34 |
| 12,000 | 86.19 | 89.42 | 89.00 | 82.07 | 82.07 | 74.41 | 74.41 |
| 24,000 | 86.17 | 89.84 | 89.33 | 86.16 | 85.49 | 77.15 | 77.15 |
| 28,000 | 86.33 | 89.75 | 89.33 | 85.71 | 85.71 | 77.15 | 77.15 |
| 32,000 | 86.28 | 89.74 | 89.11 | 86.38 | 86.38 | 77.15 | 77.15 |
| 36,000 | 86.19 | 89.06 | 89.09 | 86.01 | 86.01 | 77.15 | 77.15 |
| 40,000 | 86.19 | 89.06 | 89.99 | 85.60 | 85.60 | 79.49 | 79.98 |
| 44,000 | 86.19 | 89.06 | 89.99 | 86.16 | 86.16 | 82.13 | 82.13 |
| 48,000 | 86.28 | 89.38 | 89.38 | 86.16 | 86.16 | 81.64 | 81.64 |
| 52,000 | 86.22 | 89.24 | 88.39 | 86.24 | 86.24 | 81.64 | 81.64 |
| 52,596 | 86.22 | 89.24 | 89.42 | 86.09 | 86.24 | 81.64 | 81.64 |

The 6k committed paddle reading of 69.34% was below the later 70% target. Across all readings from 24k, the worst paddle score was 77.15% for both readers. Minimum paired D+F was 85.60% live and 85.49% committed. At the end, live paddle scored 836/1,024 but ball only 1/1,005. Success at localizing the paddle says little about predicting the ball.

## What remained in memory

- The first 129 allocation blocks failed. Through the 500th F tick, choices, writes and losses matched vm-00350. The 80.54% live and 80.51% committed D+F scores also matched. Of 414 initial F updates, 384 ultimately survived the transition.
- Of 30,544 current updates, 28,672 became permanent, 1,834 rolled back and 38 remained live. Breakout, D and E each kept 7,072. F kept 7,456. All 465 updates on mixed histories rolled back. The separately inherited tail confirmed 32 and discarded 22.
- Of 21 cold starts, 16 evicted an optimizer history and five ended without evicting one. The smaller rate applied to 17,282 steps.
- After recruitment, 721 mixed histories received a route, including 453 provisional training steps. None entered a permanent key. Before recruitment, the immediate policy had already added 12 mixed histories to the Breakout key and one pure F history to D at tick 4,151. This is a remaining weakness. The original three adjustable key directions ended at cosine similarity above 0.9999 with their initial directions. F's final cosine with its key at tick 4,596 was 0.99929.

Persistent private values, optimizer moments and routing arrays used 634,624 bytes before recruitment. The temporary agreement sum added 16,384 bytes during admission. After recruitment the arrays used 587,776 bytes plus 32,768 for the two confirmation sums, or 620,544 bytes. This accounting excludes the common predictor, vision, working and pending copies, small metadata, recordings and audit outputs. It is not a bound on total runtime memory.

## Verification and limits

The 31 histories across the join used the actual F context. The next 47,969 matched vm-00349. Twelve alignment frames were excluded. No complete training history matched any of the 5,632 open queries. The short run and longer prefix agreed on decisions, learned state and predictions. The retrospective key log marks 34 additional contributions from ticks 5,967–6,000 that were confirmed only after the short run stopped. That log is never read by the learner.

Independent checks covered the stream, choices, key and optimizer histories, optimization through 6k and predictions. All 437 tests passed. The closed exam stayed sealed. This is one combination of previously used recordings. Repeated scores on fixed open questions do not establish generalization or uninterrupted stability. This test cannot isolate which component mattered most, and the bank has no further recruitment opportunity under this policy.

From this directory with the project environments and archives vm-00222, vm-00241, vm-00290, vm-00300, vm-00318, vm-00337, vm-00339, vm-00349 and vm-00350, run

```sh
export OUT="$(mktemp -d)"
make test run CARD=1
```

Use END=6000 in a separate output directory for the initial screen.

A clean export of `exp/vm-00351` matched the source manifest and passed 437 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Protect keys during the pre-recruitment stage and check whether the same agreement rule admits unfamiliar motion. Test a further arrival after the storage is spent.
