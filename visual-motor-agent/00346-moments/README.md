# vm-00346 · The optimizer clock explains the early gain

**Complete · 2026-12-22.** Source `exp/vm-00346` · [Plan](../tasks/00361-moments.md) · [Observation schedule](../dev/moments_route.py) · [Initialization](../dev/moments_train.py) · [Independent audit](../dev/moments_check.py) · [Makefile](Makefile)

**The fastest child copied D’s weights and step counter and started both moments at zero.** At tick 250 its committed paired D+F score was 80.80%. Copying the whole optimizer reached 61.31%. Resetting everything except the weights reached 26.41%. By 6k all four committed readers reached exactly 2,307 of 2,688 paired conflicts.

[Watch the four children diverge](/home/user/data/research/visual-motor-agent/exp_00346/videos/forecast.mp4) · [Detailed results](/home/user/data/research/visual-motor-agent/exp_00346/summary.json)

![How each inherited part changes acquisition speed](images/accuracy.png)

## Four versions of the same child

[vm-00342](../00342-inherit/README.md) compared copying weights alone with copying the entire optimizer state. We added two intermediate cases on the same F arrival and audited the original endpoints again. All four started from the identical D private vector when the new specialist was recruited at tick 44. No world labels or earlier examples went into training. Every decision about which slot could learn was the same.

| Condition | Step on copy | First moment | Second moment | First update norm | First reading ≥60% |
| --- | ---: | ---: | ---: | ---: | ---: |
| Values | 0 | zero | zero | 0.03629 | 500 |
| Clock | 911264 | zero | zero | 0.11321 | 150 |
| Scale | 911264 | zero | copied | 0.00734 | 250 |
| Full | 911264 | copied | copied | 0.01077 | 250 |

AdamW uses the step count to correct the bias of the running averages. Setting the counter to an old value without corresponding averages changes the initial step size. The first Clock update had 3.12 times the Euclidean norm of the first Values update. The counter carries no per-coordinate gradient pattern. We should interpret this as a change in the effective early learning rate. The larger first step and faster acquisition occurred together. This comparison does not identify the best step size.

## Which addition helped?

Paired D+F requires both answers right on each conflicting cell of the matched queries seven ticks ahead. These are committed percentages. At tick 44 the first new optimizer step is visible but has yet to enter permanent storage.

| Tick | Values | Clock | Scale | Full |
| --- | ---: | ---: | ---: | ---: |
| 0 | 5.99 | 5.99 | 5.99 | 5.99 |
| 44 | 0.41 | 0.41 | 0.41 | 0.41 |
| 64 | 0.41 | 0.41 | 0.41 | 0.41 |
| 100 | 0.41 | 0.41 | 0.41 | 0.41 |
| 150 | 7.81 | 61.53 | 15.36 | 15.25 |
| 250 | 26.41 | 80.80 | 61.53 | 61.31 |
| 500 | 78.72 | 81.36 | 80.77 | 80.77 |
| 1,000 | 80.92 | 83.52 | 81.25 | 81.25 |
| 3,000 | 85.23 | 85.86 | 85.64 | 85.64 |
| 6,000 | 85.83 | 85.83 | 85.83 | 85.83 |

The planned differences at tick 250 were **+54.39 points** for the old clock with zero moments, **−19.27** for adding the second moment and **−0.22** for also adding the first. The last comparison falls below the five-point threshold. These are conditional effects in this order. Starting at step zero with a nonzero second moment was not tested.

| At tick 250 | Live paired | Committed paired | Committed F on unchanged letters |
| --- | ---: | ---: | ---: |
| Values | 37.20 | 26.41 | 89.15 |
| Clock | 80.58 | 80.80 | 88.17 |
| Scale | 72.21 | 61.53 | 88.62 |
| Full | 72.10 | 61.31 | 88.62 |

All 896 open F histories selected the new specialist from the first reading after recruitment. Clock cost 0.98 points on unchanged F cells relative to Values at 250. Both live and committed readers first crossed 60% paired at the same sampled tick in each condition. At 6k all kept D at 89.42%, D conflicts at 86.35%, A+D at 86.19%, E at 89.29%, food at 55.91%, poison at 61.62% and paddle at 75.59%. Ball remained zero of 1,005.

## Checks and limits

We used the original checkpoints and scores for Values and Full and ran fresh training for Clock and Scale. The audit checked identical observations and assignment records, every initialization and clock, early training through 1k in the two new arms and the forecasts. All 370 tests passed. No closed exam was used. This result is specific to the acquisition of a closely related letter rule. A newly allocated vector and a previously trained specialist missing its history are different situations. We cannot conclude that more aggressive updates would also stabilize the latter.

From this directory with the project environments and archives vm-00222, vm-00241, vm-00290, vm-00300, vm-00318, vm-00337, vm-00339, vm-00340 and vm-00342, run

```sh
export OUT="$(mktemp -d)"
make test run CARD=1
```

The comparison uses the original two endpoints and generates fresh child states, scores and forecasts for the two intermediate conditions.

A clean export of `exp/vm-00346` matched the source manifest and passed 370 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Test a bounded early rate change that does not depend on a parent clock and check transfer to short arrivals. Preserve the separate policy for resuming a previously trained specialist.
