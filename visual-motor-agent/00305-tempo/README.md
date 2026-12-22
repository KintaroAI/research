# vm-00305 · A familiar rule on a different clock

**Complete · 2026-12-22.** Source `exp/vm-00305` · [Plan](../tasks/00320-tempo.md) · [Observations](../dev/tempo_inputs.py) · [Selection](../dev/tempo_run.py) · [Audit](../dev/tempo_check.py) · [Makefile](Makefile)

**Seven votes made more assignment errors than either single forecast when display timing changed.** The frozen model treated every A sample on regular six- and eight-frame displays as unfamiliar by majority vote. Even at its original speed, perfect familiarity marks did not prevent early decisions from consuming spare slots.

[Watch one board across clocks and starting ages](/home/user/data/research/visual-motor-agent/exp_00305/videos/route.mp4) · [All counts by order and offset](/home/user/data/research/visual-motor-agent/exp_00305/summary.json)

![False alarms on A and errors in assigning the three contexts](images/accuracy.png)

## A fair test of waiting

On the [earlier stream](../00303-consensus/README.md), each individual probe after the first produced exactly the same marks as a seven-vote majority. We checked this again. To test whether the extra work helps, we used 112 fresh board orbits for A, another 112 for D and 112 new motion clips from one Discs recording. Each pair of A and D histories shared its clock. All proposals committed after 38 observations with the same visual key from frames 1–24. We kept the frozen predictor, vision, [error cutoff](../00300-envelope/README.md) and [allocation rule](../00301-window/README.md). No weights changed.

Each forecast uses 24 frames to predict the following eight. First, Second and Last start at observations 1, 2 and 7. Seven declares an input unfamiliar if at least four of the seven consecutive errors exceed 0.0341093. Second was fixed in advance as the earliest single probe matching Seven on the earlier stream. Last is the most recent evidence. We recorded all offsets.

## What the familiarity probe saw

Each entry below counts false alarms on A before reordering the inputs. At every offset, every D example was unfamiliar and every Discs example familiar.

| Display timing | A examples | First | Second | Last | Seven |
| --- | ---: | ---: | ---: | ---: | ---: |
| Seven, random starting age | 112 | 1 | 0 | 0 | 0 |
| Seven, every fixed age | 784 | 2 | 1 | 1 | 0 |
| Six, every fixed age | 672 | 561 | 561 | 560 | 672 |
| Eight, every fixed age | 896 | 749 | 749 | 751 | 896 |
| Jitter, seven schedules | 784 | 608 | 597 | 608 | 706 |

Jitter sampled each duration independently from five, seven and nine. These forecasts overlap and can share the same timing error. The high error of a familiar transformation at a new speed gives the same binary signal as a new transformation.

## Did the intended slot get the example?

Each condition permuted the first three blocks of 56 D, 112 motion and 112 A episodes, then added another 56 D. Each of the six orders started with three empty slots. Across the whole stream a single permutation paired each world with one slot to maximize correct assignments. A pass required at least 99% correct within each world, no wrong run longer than two and at least 95% final open identification per world from 24 visible frames alone.

| Checks | Orders tested | First passes | Second | Last | Seven |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original duration | 48 | 26 | 28 | 28 | 28 |
| Six frames | 36 | 8 | 8 | 8 | 6 |
| Eight frames | 48 | 2 | 2 | 2 | 2 |
| Jitter | 42 | 0 | 0 | 0 | 0 |

Seven made **11,365** assignment mistakes out of 42,336 decisions at the changed speeds, versus **10,556** for Second and **10,455** for Last. It failed every planned criterion. It passed 28 of the required 48 familiar conditions and 8 of 126 transfer checks, against a target of 120. The transferred error count grew instead of halving. Neither the reorderings nor the repeated ages are independent samples.

**The first two A boards explain a separate failure.** With random starts at the original speed, Seven marked all 336 histories correctly. The first two A keys had cosine 0.429, below the 0.5 threshold. When a free slot was available, the second A opened it. The remaining 110 returned to the first A slot. A later world then had to share a slot. In each of those four failed orders, only one A history out of 112 mapped to the slot left exclusively for A. With A last among the three new worlds, both orders passed. Each had 889 of 896 open A identifications, all 896 D and all 1,024 motion. The same split by order occurred at fixed ages zero through three, with first-pair cosines of 0.432–0.495. All six orders passed at ages four through six, with cosines of 0.539–0.563.

## Checks and limits

A separate implementation reconstructed the input schedules, all 38-frame histories and 46,256 individual probe evaluations, including the 112 motion clips reused across schedules. It checked the earlier offset equivalence, every mark, assignment, open lookup and aggregate. All 70 tests passed. The closed exam stayed sealed. The first two boards are a useful counterexample to early allocation. A single order of boards within each block cannot establish the frequency of this failure.

Use the project CPU environment with vm-00222, vm-00241, vm-00290, vm-00300 and the input votes of vm-00303.

```sh
export OUT="$(mktemp -d)"
make test run
```

An independent run from a clean source tree reproduced every result file, chart and video byte for byte. The plan, Makefile and complete development tree matched the subsequent export of `exp/vm-00305`. That export passed 70 tests and reproduced the media again.

## Next

Reduce the influence of a center estimated from one observation when deciding whether to open another slot. Separately, test familiarity on completed changes displayed at the training cadence. Keep the key fixed to isolate the effect of changing the probe.
