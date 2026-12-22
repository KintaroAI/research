# vm-00361 · A less restrictive motion test admitted all eight arrivals at tick 107

**Complete · 2026-12-22.** Source `exp/vm-00361` · [Plan](../tasks/00376-arrivals.md) · [Recordings](../dev/arrivals_inputs.py) · [Decisions](../dev/arrivals_route.py) · [Audit](../dev/arrivals_check.py) · [Makefile](Makefile)

**Relaxed passed eight of eight pairs. Strict passed seven.** Both refused every shuffled recording through tick 4,096. On ordered motion, changing one multiplier reduced the median wait from 283 ticks to 107. Neither rule admitted an arrival by tick 100.

[Watch the paired decisions](/home/user/data/research/visual-motor-agent/exp_00361/videos/forecast.mp4) · [Detailed results](/home/user/data/research/visual-motor-agent/exp_00361/summary.json)

![Release timing for each section in chronological and shuffled order](images/accuracy.png)

## Matched arrivals

[vm-00359](../00359-twice/README.md) allocated a slot after 107 ordered observations. [vm-00360](../00360-recover/README.md) needed 1,067 after shuffled clips. To check timing across other parts of the movie, we used eight disjoint 4,096-frame sections starting at zero-based position 10,096 in the same Breakout recording. For each we also shuffled the 512 intact groups of eight with successive draws from seed 376.

Every path started with the [vm-00332](../00332-fresh/README.md) bank and the same 31 preceding E frames. The router saw observations and frozen prediction errors. It received no switch signal or order label. A pair passed if the ordered path released a slot on a pure block by tick 500 and its shuffled counterpart never released during the test.

## One multiplier

Both policies kept the same distance check and required two consecutive qualifying blocks of 32 requests for the exception. The separate one-block consistency test never passed. For the last 24 observed frames of each block, we measured the peak one-tick change and the mean eight-tick change. Each change is a mean absolute difference across pixels.

- **Strict** required twice the peak to be smaller than the eight-tick mean.
- **Relaxed** required the peak itself to be smaller than that mean. The factor of two in the distance check stayed fixed.

| Section | Strict tick | Strict blocks | Relaxed tick | Relaxed blocks | Qualifying shuffled blocks under Relaxed |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 1131 | 35 | 107 | 3 | 0 |
| 2 | 267 | 8 | 107 | 3 | 0 |
| 3 | 107 | 3 | 107 | 3 | 2 |
| 4 | 139 | 4 | 107 | 3 | 5 |
| 5 | 299 | 9 | 107 | 3 | 0 |
| 6 | 459 | 14 | 107 | 3 | 3 |
| 7 | 427 | 13 | 107 | 3 | 0 |
| 8 | 203 | 6 | 107 | 3 | 4 |

The first block ended at 43 and included 20 histories crossing the E transition. It failed the distance check. On every ordered section, Relaxed qualified at 75 and again at 107, the earliest possible pair after that failed block. Both supporting blocks on every release contained only Breakout windows. Strict also admitted all eight eventually, with one late release at 1,131.

Each shuffled section provided 127 complete blocks. Of 1,016 tests per policy, Strict qualified zero and Relaxed qualified 14. None of those 14 occurred back to back. Among shuffled blocks that passed the distance check, 87 tied exactly on peak and eight-tick mean. A tie fails the strict inequality in both policies. Refusal through 4,096 leaves any later release time unknown.

## Verification and limits

The audit checked every packed frame, recomputed 1,152 four-frame encodings and 192 reference losses per path across the start, interior and end, and reproduced every routing decision and saved state. All 183 tests passed. The closed exam stayed sealed.

These sections share a single recording and the same starting memory. The 14 isolated passes show that Relaxed relied on the second block for safety. We measured decisions only. No training occurred, and the faster releases cannot establish an improvement in forecasts.

From this directory with the project environments and archives vm-00222, vm-00241, vm-00300, vm-00332 and vm-00336, run

```sh
export OUT="$(mktemp -d)"
make test run CARD=1
```

The comparison runs on CPU.

A clean export of `exp/vm-00361` matched the source manifest and passed 183 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Return to the original recovery movie with the relaxed factor. Check for premature allocation or unsafe writes, then compare actual learning and final committed predictions with vm-00360 if the safety check passes.
