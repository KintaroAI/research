# vm-00335 · Can a short visit leave a lasting update?

**Complete · 2026-12-22.** Source `exp/vm-00335` · [Plan](../tasks/00350-offset.md) · [Snapshot timing](../dev/offset_train.py) · [Timing audit](../dev/offset_audit.py) · [Evaluation](../dev/interleave_eval.py) · [Checks](../dev/offset_check.py) · [Makefile](Makefile)

**Moving the snapshot earlier kept 88 updates across 11 of 12 short visits.** The original rule kept none. No mixed update became permanent on this recording. Mean paired accuracy changed by just +0.06 points.

[Watch the first 96-frame D visit](/home/user/data/research/visual-motor-agent/exp_00335/videos/forecast.mp4) · [Detailed results](/home/user/data/research/visual-motor-agent/exp_00335/summary.json)

![Timing of provisional updates, confirmation and accuracy](images/accuracy.png)

## One change to confirmation

We reused the [variable-duration stream](../00333-interleave/README.md) with seed 348 and named the new arm Offset. Both versions start with the same three copies of vm-00241 private values and optimizer state, four empty key positions, the same admissible windows and the same predictions available for visual matching. No replay or boundary signals. The optimizer still takes one step at 0.00030 per eligible tick.

The baseline snapshots the live writer after 32 updates and promotes that copy at 64. Offset takes its first snapshot after eight updates and promotes that copy at 32. It takes the next copy at 40 and promotes it at 64. The same cycle continues every 32 steps. Each promotion includes optimizer moments and a clock. A switch or interrupted writer discards all unconfirmed changes. Both rules keep one pending copy.

For an uninterrupted run with at least 32 updates, this reduces the unconfirmed tail from 32–63 updates to 24–55. The first D visit ran from tick 2,001 through 2,096. The new schedule retained the first eight pure D updates at ticks 2,045–2,052. Across the full experiment both versions applied 44,047 updates. Offset confirmed 40,816 versus 40,192 originally. It discarded 3,177 and still had 54 live. All 268 updates involving more than one world were discarded.

## Where the 624 extra updates came from

| Visit length | Visits | Offset visits with none kept | Original confirmed | Offset confirmed |
| --- | ---: | ---: | ---: | ---: |
| 96 | 12 | 1 | 0 | 88 |
| 504 | 12 | 1 | 4224 | 4336 |
| 1400 | 12 | 0 | 15168 | 15304 |
| 2000 | 12 | 0 | 20800 | 21088 |

The short A visit at 14,001–14,096 never made a pure update. Changing confirmation timing alone could not fix it. Longer visits contributed 536 of the extra 624 updates. This prevents attributing any overall accuracy difference solely to the short visits.

## Scores on the original open histories

We kept the nearest visual reader of vm-00333 to isolate the training change. The Auto diagnostic compares three predictors on the suffix already observed. Scores are percentages.

| Ticks | Original A+D | Offset A+D | Offset Auto A+D | Offset D | Offset E | Offset food |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.20 | 0.20 | 0.20 | 6.80 | 6.47 | 55.91 |
| 500 | 0.12 | 0.12 | 1.62 | 3.24 | 22.06 | 27.15 |
| 1,000 | 0.18 | 0.18 | 2.35 | 4.32 | 42.56 | 19.19 |
| 2,000 | 0.16 | 0.16 | 1.96 | 3.61 | 70.39 | 10.99 |
| 3,000 | 0.13 | 0.10 | 1.75 | 6.75 | 70.57 | 57.13 |
| 6,000 | 0.13 | 0.10 | 1.75 | 6.75 | 70.57 | 57.96 |
| 12,000 | 54.82 | 54.99 | 76.84 | 77.03 | 81.08 | 56.69 |
| 16,000 | 59.91 | 59.73 | 82.34 | 82.92 | 82.97 | 57.76 |
| 24,000 | 66.16 | 66.33 | 84.55 | 85.88 | 86.16 | 56.15 |
| 28,000 | 76.06 | 76.17 | 85.35 | 87.19 | 86.32 | 57.47 |
| 32,000 | 78.58 | 78.64 | 85.47 | 87.63 | 87.60 | 56.84 |
| 36,000 | 79.05 | 79.14 | 85.63 | 88.20 | 87.78 | 55.96 |
| 40,000 | 82.04 | 82.06 | 86.00 | 88.83 | 88.07 | 57.76 |
| 44,000 | 82.27 | 82.29 | 85.88 | 88.87 | 88.33 | 55.62 |
| 48,000 | 82.94 | 82.89 | 86.16 | 88.99 | 88.94 | 59.67 |

Mean scores at seven readings from 24k through 48k follow.

| Arm | A | D | E | A+D | Food | Poison |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Jitter | 81.12 | 88.00 | 87.60 | 78.16 | 57.00 | 63.31 |
| Offset | 81.13 | 87.94 | 87.60 | 78.22 | 57.07 | 63.17 |

Every late score cleared the 60% paired, 80% D, 80% E and 45% food floors. No mean declined by more than the allowed point. These differences are small on one schedule. Keeping some updates from brief exposures is the demonstrated benefit.

## Why keep 24 updates in reserve?

The timing audit reclassified existing writer traces. It computed which source windows would have become permanent, without training the other variants. This is possible because the reference network and key decisions do not depend on the updated weights. The table counts mixed windows that would become permanent. Half halves both the block and confirmation delay to 16. Offset 16 keeps the 32-step cycle but moves the pending snapshot to update 16.

| Writer trace | Original | Half | Offset 8 | Offset 16 |
| --- | ---: | ---: | ---: | ---: |
| Fixed | 0 | 0 | 0 | 0 |
| Shuffled | 0 | 0 | 0 | 0 |
| Jitter | 0 | 0 | 0 | 0 |
| Loaded | 0 | 20 | 0 | 20 |
| Empty | 0 | 0 | 0 | 0 |
| Three | 0 | 20 | 0 | 20 |

These observations informed the offset choice. A longer outgoing error streak could still contaminate committed weights, and a provisional predictor can make mistakes before a rollback. There is no general safety guarantee. The closed exam stayed sealed.

## Verification

The full run reproduced the 16k screen. We checked the original proposals, update sequence, snapshot ages, pending values, commit clocks and recorded scores. Independent execution replayed the first 1,000 ticks, including optimizer updates. All 277 tests passed.

From this directory with the project environments and archives vm-00222, vm-00241, vm-00318, vm-00328, vm-00332 and vm-00333, run

```sh
export OUT="$(mktemp -d)"
make test run CARD=1
```

Use END=16000 and a fresh directory for the screen. The six-trace timing audit is also in [timing.json](/home/user/data/research/visual-motor-agent/exp_00335/timing.json).

A clean export of `exp/vm-00335` matched the source manifest and passed 277 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Keep the longer confirmation interval for the next capacity test. A stream made mainly of short visits could test whether partial retention actually yields useful skills.
