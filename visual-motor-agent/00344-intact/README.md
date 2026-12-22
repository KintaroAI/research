# vm-00344 · Protection without learning when F arrives

**Complete · 2026-12-22.** Source `exp/vm-00344` · [Plan](../tasks/00359-intact.md) · [Route](../dev/intact_route.py) · [Key buffer](../dev/guard_route.py) · [Training](../dev/nearby_train.py) · [Checks](../dev/intact_check.py) · [Makefile](Makefile)

**D kept both its weights and its key exactly. F did not learn.** The new run confirmed the changed reads predicted by [vm-00343](../00343-guard/README.md). Under the guarded policy the router sent 8 of 896 F histories to D at 6k, versus 20 previously. The other 888 used the fixed reference.

[Watch the forecasts](/home/user/data/research/visual-motor-agent/exp_00344/videos/forecast.mp4) · [Detailed results](/home/user/data/research/visual-motor-agent/exp_00344/summary.json)

![Decisions with immediate and confirmed keys and the effect on paired accuracy](images/accuracy.png)

## Fresh optimization

We restarted from the [vm-00337 Cede](../00337-relative/README.md) state and used the first 6k ticks of the original F recording. The router recomputed its decisions before training. We repeated the actual optimizer steps, produced the predictions again and compared with both [vm-00339](../00339-nearby/README.md) and the separate [routing experiment](../00343-guard/README.md). These are the same observations as before, so this checks implementation and the effect of the reader on the same data.

A key update needed a block of 32 consecutive weight updates followed by 32 more. Short assignments were dropped. The extra two signature sums cost 32,768 bytes plus counters. In this three-writer case that takes the private values, moments and routing arrays to 667,392 bytes, over the old 634,624-byte allowance. No replay, changes to shared parameters or new slot. World identities were available for scoring only.

## The decision record

Of 5,969 F-only training windows, 5,911 were refused and 58 accepted into a proposal for D. The longest run was two, short of the 32 needed to begin writing. No F-only update occurred. The 12 outgoing mixed updates rolled back. They confirmed 32 older Breakout steps and left the D predictor intact. No key changed.

| Tick | Changed F reads | Original F | Guarded F | Guarded F conflict | Original D+F | Guarded D+F |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 7.48 | 7.48 | 6.36 | 5.99 | 5.99 |
| 500 | 2 | 7.67 | 7.48 | 6.36 | 5.99 | 5.99 |
| 3000 | 3 | 7.76 | 7.48 | 6.36 | 5.99 | 5.99 |
| 6000 | 12 | 8.42 | 7.48 | 6.36 | 5.92 | 5.99 |

The two predictors compared on F had identical weights across approaches. Only the choice between them changed. At 6k the new routing gained three correctly forecast F cells and lost 137 out of 14,336. It gained two paired correct answers among 2,688 conflicting cells. The guard removes incidental matches on unchanged letters and does not teach the new rule.

At 6k D scored 86.35% on conflicting cells and 89.42% overall. A+D was 86.19%, E 89.29%, food 55.91%, poison 61.62%, paddle 774 of 1,024 and ball zero of 1,005. Committed and live paired D+F were both 5.99%. The contrast with [vm-00340](../00340-repack/README.md), which made a new specialist and reached 85.86% on that test, separates refusal from acquisition.

## Checks and limits

The checker matched every guarded proposal and state, reproduced every applied optimizer step, verified training checkpoints and compared each predictor's forecasts with vm-00339. It independently recounted both readers. All 350 tests passed. The closed exam stayed sealed. A sustained wrong match could still cross the confirmation threshold.

From this directory with the project environments and archives vm-00222, vm-00241, vm-00290, vm-00300, vm-00318, vm-00337, vm-00339 and vm-00343, run

```sh
export OUT="$(mktemp -d)"
make test run CARD=1
```

The first 6,031 frames include the final 31 frames of the preceding movie.

A clean export of `exp/vm-00344` matched the source manifest and passed 350 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Keep the guard in the configuration with room for the extra sums. Test how to preserve capacity when an unpredictable stream precedes a learnable one.
