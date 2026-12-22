# vm-00350 · Saving a slot through 4,096 shuffled ticks

**Complete · 2026-12-22.** Source `exp/vm-00350` · [Plan](../tasks/00365-shuffles.md) · [Pages](../dev/shuffles_inputs.py) · [Recruitment](../dev/shuffles_route.py) · [Learning](../dev/shuffles_train.py) · [Audit](../dev/shuffles_check.py) · [Makefile](Makefile)

**Waiting for a consistent pattern saved the only remaining slot.** With the guard, paired D+F accuracy reached 80.54% after 500 F ticks and 85.94% after 6,000. Immediate allocation spent the slot on scrambled letters and finished at 5.92%.

[Watch the forecasts](/home/user/data/research/visual-motor-agent/exp_00350/videos/forecast.mp4) · [Detailed results](/home/user/data/research/visual-motor-agent/exp_00350/summary.json)

![Immediate and guarded recruitment through the longer shuffle](images/accuracy.png)

## Same arrival after a new disturbance

From the same [vm-00337](../00337-relative/README.md) bank, we showed 586 fresh random permutations of 16 letters, seven ticks per page except one tick on the last page. Seed 365 gave a disturbance 16 times as long as [vm-00348](../00348-cohere/README.md). Both arms then saw the same 6,000 F ticks. The 16 alignment frames were excluded. No boundary information, rehearsal or vision updates.

Immediate copied D with its optimizer on the first 32 consecutive allocation requests, at tick 44. The first 19 windows in that block still included the previous scene. It took 1,897 steps on entirely shuffled input and kept 832. It made no updates on entirely F histories. Even forcing that child at the end gave only 0.19% on conflicting F letters.

Agreement compared the length of the mean of 32 normalized signatures to that of the proposed parent. After 129 failed blocks, including transitions, it accepted ticks 4,152–4,183 at 0.98300 against 0.97888. This was the 87th F tick, the same as in the separate clean decision check. All 4,065 pure shuffled windows were refused. Of 5,411 F updates, 4,928 were retained, 422 rolled back and 61 were still provisional. No mixed or wrong weight update survived. Key memory remained vulnerable in both arms. Twelve incoming mixed histories went into Breakout's key. With Agreement, one pure F went into D's key.

## Scores

D+F requires both answers on the 2,688 conflicting cells. Kept scores use permanent weights. Forced scores route F to the child and show accuracy on those conflicting F cells alone. All scores are percentages.

| Tick | Immediate D+F | Agreement D+F | Agreement kept D+F | Forced child F | Agreement A+D | Paddle |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 5.99 | 5.99 | 5.99 | — | 86.19 | 73.44 |
| 500 | 5.99 | 5.99 | 5.99 | — | 86.19 | 75.59 |
| 3,000 | 5.99 | 5.99 | 5.99 | — | 86.19 | 75.59 |
| 4,096 | 5.99 | 5.99 | 5.99 | — | 86.19 | 75.59 |
| 4,596 | 5.99 | 80.54 | 80.51 | 81.55 | 86.19 | 75.59 |
| 6,000 | 5.99 | 84.30 | 83.82 | 87.20 | 86.19 | 75.59 |
| 7,096 | 5.99 | 85.60 | 85.68 | 88.62 | 86.19 | 75.59 |
| 10,096 | 5.92 | 85.94 | 85.83 | 89.66 | 86.19 | 75.59 |

Agreement finished with D at 89.42%, E at 89.29%, food at 55.91%, poison at 61.62% and zero ball hits in 1,005. Both readers passed the six planned floors. Against [clean immediate allocation](../00340-repack/README.md), Agreement's live D+F difference at 500, 3,000 and 6,000 F exposures was −0.30, +0.04 and +0.07 points.

## What this repeats

For Agreement the F choices, writes and losses matched the shorter disturbance exactly. Live, permanent and pending snapshots also matched at 0, 500 and 6,000 F exposures. The new evidence is the longer independent disturbance. The shared F suffix cannot establish generalization to other rules. Consecutive decisions have overlapping histories, so the rejection count is no estimate of independent failure probability. The additional 16,384 bytes for a temporary signature sum are separate from the private values, optimizer moments and keys.

The audit checked separation, decisions, updates and forecasts. All 379 tests passed. The closed exam stayed sealed.

From this directory with the project environments and archives vm-00222, vm-00241, vm-00290, vm-00300, vm-00318, vm-00337, vm-00339, vm-00340, vm-00347 and vm-00348, run

```sh
export OUT="$(mktemp -d)"
make test run CARD=1
```

The clean Agreement control covers decisions only.

A clean export of `exp/vm-00350` matched the source manifest and passed 379 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Give the recruited child only 500 ticks before interleaving all six skills. Check whether the new slot survives alongside the older ones.
