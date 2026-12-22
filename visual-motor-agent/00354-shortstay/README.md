# vm-00354 · Short visits can leave eight permanent updates

**Complete · 2026-12-22.** Source `exp/vm-00354` · [Plan](../tasks/00369-shortstay.md) · [Screen](../dev/shortstay_route.py) · [Training](../dev/shortstay_train.py) · [Evaluation](../dev/shortstay_eval.py) · [Audit](../dev/shortstay_check.py) · [Makefile](Makefile)

**All four 96-tick visits to trainable specialists kept eight updates each.** None had survived under the earlier policy. Every late check still passed. Mean late live paddle accuracy moved only 0.03 percentage points. The evidence is for access to memory, with no clear gain in prediction.

[Watch the forecasts](/home/user/data/research/visual-motor-agent/exp_00354/videos/forecast.mp4) · [Detailed results](/home/user/data/research/visual-motor-agent/exp_00354/summary.json)

![Earlier first confirmation on the same sixty visits](images/accuracy.png)

## First confirmation only

We reused [vm-00349 Quarter](../00349-uneven/README.md)'s fixed visual proposals on the same 60 visits, with all weights, optimizer histories and active state restored from the same [vm-00340](../00340-repack/README.md) checkpoint. No rehearsal or extra backpropagation. The assignments came from the frozen reference and the visual router, independently of the private weights. The schedule and its labels were used for a pre-training safety audit, never to choose which weights to update.

The writer still needed 32 consecutive proposals before making ordinary updates. On a fresh activation we saved its eighth update into the existing pending buffer. At update 32 we committed those eight and replaced the pending snapshot with the current state. At update 64 we confirmed the next 24, returning to ordinary 32-step increments. Interruptions discarded the unconfirmed tail. The incoming active writer continued as before. No extra copy or saved optimizer history was needed.

## Results

| Tick | Original paddle | Early paddle | Original kept paddle | Early kept paddle | Early A+D | Early D+F | Ball hits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 75.59 | 75.59 | 75.59 | 75.59 | 86.19 | 85.42 | 0 |
| 500 | 77.34 | 77.34 | 76.37 | 76.37 | 86.19 | 85.38 | 0 |
| 3,000 | 74.41 | 74.41 | 74.41 | 74.41 | 86.19 | 85.42 | 0 |
| 6,000 | 74.41 | 74.41 | 74.41 | 74.41 | 86.19 | 85.42 | 0 |
| 12,000 | 79.20 | 79.20 | 79.69 | 79.69 | 86.19 | 85.42 | 0 |
| 24,000 | 77.15 | 77.15 | 77.15 | 77.15 | 86.33 | 85.57 | 1 |
| 28,000 | 77.15 | 77.15 | 77.15 | 77.15 | 86.28 | 85.83 | 0 |
| 32,000 | 77.15 | 77.15 | 77.15 | 77.15 | 86.20 | 85.79 | 0 |
| 36,000 | 82.13 | 82.13 | 82.13 | 82.13 | 86.20 | 85.79 | 1 |
| 40,000 | 79.20 | 79.98 | 75.20 | 79.88 | 86.22 | 85.71 | 1 |
| 44,000 | 81.64 | 81.35 | 81.64 | 81.35 | 86.21 | 85.75 | 0 |
| 48,000 | 81.64 | 81.35 | 81.64 | 81.35 | 86.22 | 85.83 | 0 |

Early is archived under Quarter, matching its restart rate. All scores are percentages except hits out of 1,005. D+F requires both correct answers where the two rules disagree. The seven late readings start at 24k. Early averaged 79.46% live paddle against 79.44% previously, a 0.03-point gain before rounding. The minimum was unchanged at 77.15%. The committed average moved from 78.86% to 79.45%, with its minimum rising from 75.20% to 77.15%. The late ball score was at most one hit. The final live scores included D at 89.25%, E at 89.40%, food at 55.91% and poison at 61.62%.

## Which steps survived?

| 96-tick visit starts | Writer | Old steps | Early steps |
| --- | ---: | ---: | ---: |
| 24,737 | Breakout | 0 | 8 |
| 25,985 | F | 0 | 8 |
| 29,857 | E | 0 | 8 |
| 39,361 | D | 0 | 8 |

Both the timeline audit before training and the optimizer audit afterward found exactly these 32 additional steps. The four 64-tick visits to trainable specialists still retained none. All other lengths kept the original counts. Of 30,120 current steps, 28,320 were retained, 1,762 discarded and 38 still live. All 453 updates from mixed histories rolled back. The inherited tail separately confirmed 32 and discarded 26. Keys still used immediate updates, so this test establishes safety only for permanent weights on this recording.

Earlier commitment changed the two saved optimizer histories. There were 22 cold starts versus 21, and 19 evictions versus 16. The status of an activation changed at 26,042, 32,123 and 39,515. The first different training loss came at 26,043. The resident IDs or order differed on 5,345 ticks. Both ended with E and F resident and matching clocks, yet every specialist's values had diverged. Final permanent L2 differences for Breakout, D, E and F were 0.693, 0.0186, 0.119 and 0.0155. The outcome includes the effects of these different optimizer histories.

## Verification and limits

The fresh 6k screen matched its longer prefix including both sets of scores. We verified the frozen choices, state histories, rates, all block promotions and forecasts. Independent optimizer checks replayed the initial 1,000 ticks and each of the four newly retained runs. All 406 tests passed. No training history duplicated an open question. The closed exam stayed sealed.

All skills were familiar before this test. It cannot tell us whether eight steps suffice to acquire a new skill or whether a short misleading visit would poison the weights on another schedule.

From this directory with the project environments and archives vm-00222, vm-00241, vm-00290, vm-00300, vm-00318, vm-00340 and vm-00349, run

```sh
export OUT="$(mktemp -d)"
make test run CARD=1
```

Use END=6000 for the screen in a fresh directory. Both lengths audit the complete fixed schedule before training.

A clean export of `exp/vm-00354` matched the source manifest and passed 406 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Measure acquisition on genuinely new short visits. Keep the 64-tick case separate because it rarely reaches the first confirmation opportunity.
