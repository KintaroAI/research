# vm-00347 · A shuffled prelude consumes the last specialist

**Complete · 2026-12-22.** Source `exp/vm-00347` · [Plan](../tasks/00362-decoy.md) · [Inputs](../dev/decoy_inputs.py) · [Routing](../dev/decoy_route.py) · [Training](../dev/decoy_train.py) · [Audit](../dev/decoy_check.py) · [Makefile](Makefile)

**After 256 ticks of random pages the model had no room to learn F.** It had already allocated its only new specialist at tick 44. That specialist retained 32 updates on the shuffled pages. No F-only example reached training. The final paired D+F score was 5.92%, compared with 85.86% for the same 6k F exposures after a clean arrival.

[Watch the shuffled pages and F prediction failure](/home/user/data/research/visual-motor-agent/exp_00347/videos/forecast.mp4) · [Detailed results](/home/user/data/research/visual-motor-agent/exp_00347/summary.json)

![Which stream obtained the new specialist and what happened on the following F queries](images/accuracy.png)

## One change to the recording

We kept the starting state and policy of [vm-00340](../00340-repack/README.md), including the final 31 Breakout frames. Before the same 6k F exposures, we inserted 37 independent shuffles of the alphabet using seed 362. Each page stayed for seven ticks except the last, which stayed for four. The alphabet, visual format and refresh cadence were familiar. This disturbance tests whether the allocator requires a predictable pattern. Sixteen extra frames for batch alignment were excluded from the measured stream.

A run of 32 refused high-error observations bought one new predictor. The closest high-error key at that moment belonged to D. Its committed values, both AdamW moments and clock initialized the new predictor. Two other specialists kept their values but lost their optimizer histories, as in the clean case. Private values, moments and key sums went from 634,624 to 587,776 bytes. No replay, advance warning or switch labels entered learning.

## Who won the capacity?

Of 225 pure shuffled windows, 181 entered the new key and 136 produced updates to its weights. The specialist retained 32 updates and discarded 104. No mixed update survived. At the transition into F another three windows reached the new key. From the 5,969 F-only windows, the router refused 5,892, accepted 73 into D and four into the new key. None trained a predictor.

On the open histories every query still received an answer. D+F counts the 2,688 locations where the answers differ and both must be correct. The last column forces F to use the new specialist while D keeps its visual route. All scores are percentages.

| Tick | F exposures | F overall | F conflict | D+F | Committed D+F | Forced D+F |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 7.48 | 6.36 | 5.99 | 5.99 | — |
| 256 | 0 | 7.48 | 6.36 | 5.99 | 5.99 | 0.00 |
| 500 | 244 | 7.58 | 6.36 | 5.99 | 5.99 | 0.00 |
| 756 | 500 | 7.67 | 6.36 | 5.99 | 5.99 | 0.00 |
| 3000 | 2744 | 7.76 | 6.36 | 5.99 | 5.99 | 0.00 |
| 6000 | 5744 | 8.33 | 6.29 | 5.92 | 5.92 | 0.00 |
| 6256 | 6000 | 8.42 | 6.29 | 5.92 | 5.92 | 0.00 |

At 500 F exposures the clean run scored 80.84% paired versus 5.99% here. After 6k F exposures the reader chose D on 20 F histories and the fixed reference on 876. Forcing the new specialist to answer F scored 19.49% overall and zero on the conflicts. The error was already present in the specialist itself. The D predictor retained 86.35% on conflicting cells.

Both live and committed predictions missed the new skill. At the final reading paired A+D was 86.19%, D 89.42%, E 89.29%, food 55.91%, poison 61.62%, paddle 774 of 1,024 and ball zero of 1,005.

## Checks and limits

The independent reconstruction verified the recording and its separation from the open cases, matched the assignments, replayed all 148 actual optimizer steps and checked stored states and predictions. All 358 tests passed. The closed exam stayed sealed. This is one disturbance and one order. A rule which allocates after a run of rejections is vulnerable to surprising but unstructured observations.

From this directory with the project environments and archives vm-00222, vm-00241, vm-00290, vm-00300, vm-00318, vm-00337, vm-00339 and vm-00340, run

```sh
export OUT="$(mktemp -d)"
make test run CARD=1
```

The comparison uses matched F exposures, so the two main checkpoints here are at 756 and 6,256 total ticks.

A clean export of `exp/vm-00347` matched the source manifest and passed 358 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Check whether the rejected observations agree with each other before allocating the last specialist. Measure any delay this introduces for genuine arrivals.
