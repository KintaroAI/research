# vm-00325 · A small tolerance lets the spare learn

**Complete · 2026-12-22.** Source `exp/vm-00325` · [Plan](../tasks/00340-tolerance.md) · [Admission](../dev/bound_route.py) · [Training](../dev/bound_train.py) · [Evaluation](../dev/synapse_eval.py) · [Audit](../dev/bound_check.py) · [Makefile](Makefile)

**The new E slot reached 81.03% at 3k and 88.64% at 48k. D held 88.05%.** The visual reader met all four floors at every reading from 24k through 48k. This took a fourth private slot and one shared Transformer.

[Watch the forecasts and writer](/home/user/data/research/visual-motor-agent/exp_00325/videos/forecast.mp4) · [Scores](/home/user/data/research/visual-motor-agent/exp_00325/summary.json)

![Tolerance allows sustained E training with D retained](images/accuracy.png)

## What changed

[vm-00324](../00324-reserve/README.md) trained the spare only 32 times. The high-error writer asked for at least the mean match of the keys previously accepted by the best compatible center, beginning at 32 keys. The first keys came from overlapping histories. The resulting cutoff was so high that learning stopped.

We subtracted **0.05** from that mean, retaining the 0.5 lower bound. This uses the same numerical margin as the separate preference for the previous writer. It changes the admission test for every mature high-error slot. D's initial threshold decreased from 0.8329 to 0.7829.

Everything else stayed the same. We resumed vm-00317 Steady and used vm-00318's seed-333 recording. A fourth slot starts with the vm-00241 private values and optimizer. It commits only after 32 consecutive requests. A slot learns after 32 consecutive proposals, one example per eligible tick using 24 observed context frames and eight targets at rate 0.00030. Shared matrices and vision stay frozen. The learner receives no switch signal, world labels or replay.

## Learning and retention

The new slot committed and trained at tick 32. It received 47,449 proposals in total, including the first 31 held requests. It trained 44,599 times. There were 551 refusals and 2,850 pauses including the held requests. No E example updated any old center, value or optimizer. At 6k the spare had already received 5,572 updates against 32 without tolerance.

Visual accuracy in percent. D and E have 14,336 matched positions whose correct +7 predictions always disagree. D+E counts positions solved correctly under both histories. A+D uses the 13,349 disagreements of those two rules. Food is measured over 2,048 targets at +8.

| Ticks | Spare updates | A | D | E | A+D | D+E | Food |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 86.96 | 88.05 | 6.30 | 84.75 | 5.71 | 60.84 |
| 500 | 469 | 86.29 | 88.05 | 24.55 | 84.05 | 24.25 | 60.84 |
| 3,000 | 2,756 | 86.17 | 88.05 | 81.03 | 83.92 | 80.50 | 60.84 |
| 6,000 | 5,572 | 86.17 | 88.05 | 85.01 | 83.92 | 84.03 | 60.84 |
| 12,000 | 11,078 | 86.17 | 88.05 | 87.60 | 83.92 | 85.74 | 60.84 |
| 24,000 | 22,248 | 86.17 | 88.05 | 88.66 | 83.92 | 85.99 | 60.84 |
| 28,000 | 25,933 | 86.17 | 88.05 | 88.64 | 83.92 | 85.94 | 60.84 |
| 32,000 | 29,575 | 86.17 | 88.05 | 89.29 | 83.92 | 86.07 | 60.84 |
| 36,000 | 33,276 | 86.17 | 88.05 | 88.46 | 83.92 | 85.91 | 60.84 |
| 40,000 | 37,005 | 86.17 | 88.05 | 88.57 | 83.92 | 86.02 | 60.84 |
| 44,000 | 40,799 | 86.17 | 88.05 | 88.99 | 83.92 | 86.07 | 60.84 |
| 48,000 | 44,599 | 86.17 | 88.05 | 88.64 | 83.92 | 86.04 | 60.84 |

The short run passed the continuation rule at both 3k and 6k. Over the seven late readings E stayed at or above 88.46%. Every late reading passed 60% A+D, 80% D, 80% E and 45% food. Poison stayed at 66.06%.

## What is still lost

A fell from 86.96% to 86.17% despite unchanged weights in its own slot. At 48k eight of its 896 histories selected the E slot and eleven selected D. All D, E and Discs histories chose their expected slots. Forcing the new slot also gave 88.64% E. The more expensive reader comparing the candidates' prediction errors on already observed frames gave 87.86% A, 85.71% A+D, 88.05% D, 88.64% E and 60.79% food at 48k.

The adaptive rule was developed using this recording. One long E visit can establish retention on read-only probes. It cannot show that resumed learning on the other worlds is safe. The extra 15,808 values, moments and center still raise capacity. The comparable three-slot result is the next question.

## Verification

The longer run reproduced the 6k screen's proposals, centers, writes, losses, scored checkpoints and metrics exactly. The audit independently replayed the first 1,000 ticks, reconstructed the full routing trace, checked clocks, compared CPU forecasts and checked every score. All 148 tests passed. The closed exam stayed sealed.

To reproduce from this directory with the project environments and vm-00222, vm-00241, vm-00290, vm-00300, vm-00317 and vm-00318 archives, run

```sh
export OUT="$(mktemp -d)"
make test run CARD=1
```

Use a fresh output directory and END=6000 for the short screen.

A clean export of `exp/vm-00325` matched the source manifest and passed 148 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Keep three slots. Use prior on-stream prediction errors to estimate whether one familiar slot can cover its peer, then recycle the freed slot for E. Test the reversed choice too.
