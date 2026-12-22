# vm-00339 · Three changed letters and no spare slot

**Complete · 2026-12-22.** Source `exp/vm-00339` · [Plan](../tasks/00354-nearby.md) · [New rule](../dev/nearby_inputs.py) · [Routing](../dev/nearby_route.py) · [Training](../dev/nearby_train.py) · [Evaluation](../dev/nearby_eval.py) · [Checks](../dev/nearby_check.py) · [Makefile](Makefile)

**The bank protected D and failed to learn F.** No pure F window produced a gradient. The D predictor still scored 86.35% on the changed letters, while the routed F score on those letters was 6.29%. Only 5.92% of the conflicting cells were right in both contexts. We stopped at 6k.

[Watch the two rules on a matched board](/home/user/data/research/visual-motor-agent/exp_00339/videos/forecast.mp4) · [Detailed results](/home/user/data/research/visual-motor-agent/exp_00339/summary.json)

![Three changed successors, assignments and paired accuracy](images/accuracy.png)

## Why measure only three cells?

We started at the end of [vm-00337 Cede](../00337-relative/README.md), the same opening as [vm-00338](../00338-circuit/README.md). Instead of revisiting the five previous worlds, the next observation stream came from rule F. We swapped the first two entries of the 16-letter cycle that defines D. Changing their order changes exactly three next letters, including the successor of the preceding entry.

For each of 128 boards and seven ages we fixed the final observed board, generated a separate 24-frame history under each rule and scored the prediction seven ticks ahead. Every board contains each of the 16 letters once. There are 14,336 scored cells, but only 2,688 on which the correct D and F answers differ. Paired D+F counts these locations when both forecasts are correct. This distinction matters. At 6k, forcing the D specialist to answer F scored 73.30% overall but just 1.15% on the changed cells.

## What the router saw

The recording used seed 354 and a new board every 500 ticks. We retained the 31 Breakout frames immediately before the change and every state needed to continue training. Three private vectors were occupied by Breakout, D and E. A and Discs used the fixed reference. We made no change to the relative cutoff, 32-proposal waiting period or delayed confirmation. There was no replay, hint about boundaries or change in storage.

During the transition the outgoing Breakout writer received 12 mixed updates. They confirmed 32 older Breakout updates before being rolled back. None of the 12 became permanent. From tick 32 the training windows used F alone. We count those spanning two consecutive F boards here and report the stricter count within a single board in the detailed results.

Of 5,969 pure F windows, 5,893 were refused and 76 were assigned to D. The longest uninterrupted assignment was two. The writer needs 32. The D weights did not change, but the 76 proposals did enter the D key, rotating its direction by about 0.127 degrees. Refusal protects the routing memory on the specific windows it rejects. The waiting rule for weight changes does not guard the keys on accepted windows.

## Results

The primary reader still predicts for every history. At 6k it sent 876 F histories to the frozen base and 20 to D. No F specialist existed.

| Ticks | D overall | F overall | D unchanged | D conflict | F conflict | Paired D+F | Committed D+F |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 89.42 | 7.48 | 90.13 | 86.35 | 6.36 | 5.99 | 5.99 |
| 500 | 89.42 | 7.67 | 90.13 | 86.35 | 6.36 | 5.99 | 5.99 |
| 3,000 | 89.42 | 7.76 | 90.13 | 86.35 | 6.36 | 5.99 | 5.99 |
| 6,000 | 89.42 | 8.42 | 90.13 | 86.35 | 6.29 | 5.92 | 5.92 |

At the final reading, paired A+D was 86.19%, E 89.29%, food 55.91% and poison 61.62%. The paddle scored 774 of 1,024 and the ball zero of 1,005. Changes in Breakout since the opening reflect the outgoing confirmation and rollback. No pure F updates trained these predictors. The screen required a permanent update on the new stream and evidence of useful conflict performance. Both failed.

## Verification and limits

The independent verifier reconstructed the new cycle, checked page separation and the paired denominator, then checked the stream, proposed keys, private state, optimizer clocks, early training and forecast scores. All 331 tests passed. This single close relative of D tests one type of collision. It leaves open the behavior of the keys after a much longer exposure. The closed exam stayed sealed.

From this directory with the project environments and archives vm-00222, vm-00241, vm-00290, vm-00300, vm-00318 and vm-00337, run

```sh
export OUT="$(mktemp -d)"
make test run CARD=1
```

END=6000 reproduces the complete screen. The full 48k recording was generated before the screen.

A clean export of `exp/vm-00339` matched the source manifest and passed 331 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Test whether the fourth private vector and its key can fit in the same persistent storage by retiring two idle optimizer histories. Measure retention on the three changed letters.
