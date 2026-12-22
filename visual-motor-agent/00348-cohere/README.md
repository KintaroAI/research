# vm-00348 · Wait for consistent evidence before recruiting

**Complete · 2026-12-22.** Source `exp/vm-00348` · [Plan](../tasks/00363-cohere.md) · [Recruitment](../dev/cohere_route.py) · [Training](../dev/decoy_train.py) · [Scoring](../dev/repack_eval.py) · [Audit](../dev/cohere_check.py) · [Makefile](Makefile)

**The router kept its last specialist free through the shuffled pages and recruited it on the 87th F observation.** Paired D+F reached 80.54% after 500 F ticks and 85.94% after 6k. The previous policy scored 5.99% and 5.92% respectively on the same stream.

[Watch the ten recruitment decisions](/home/user/data/research/visual-motor-agent/exp_00348/videos/forecast.mp4) · [Detailed results](/home/user/data/research/visual-motor-agent/exp_00348/summary.json)

![Evidence for and against recruitment, event timing and conflict accuracy](images/accuracy.png)

## The admission test

We repeated the recording from [vm-00347](../00347-decoy/README.md). A rejected high-error window supplies a unit vector summarizing a history of observations. In a run of 32 such rejections we accumulate a sum. Its length divided by 32 measures how closely the observations agree. Identical signatures give one. More variation reduces the length.

At the end of each block, find the same parent that the previous policy would copy. Require the new mean to be at least as long as the parent's stored mean. If it fails, clear the temporary sum. If it passes, copy that parent's committed values, moments and clock, and start a new key with the current signature. A break also clears the sum. We used no switch signal, old training example or world label.

## The ten decisions

| First tick | Last tick | Agreement | Required | Result |
| --- | ---: | ---: | ---: | ---: |
| 13 | 44 | 0.69013 | 0.97888 | Wait |
| 45 | 76 | 0.93316 | 0.97888 | Wait |
| 77 | 108 | 0.93673 | 0.97888 | Wait |
| 109 | 140 | 0.94843 | 0.97888 | Wait |
| 141 | 172 | 0.95803 | 0.98461 | Wait |
| 173 | 204 | 0.95414 | 0.97888 | Wait |
| 205 | 236 | 0.96258 | 0.97888 | Wait |
| 237 | 268 | 0.92403 | 0.98461 | Wait |
| 269 | 300 | 0.91825 | 0.97888 | Wait |
| 312 | 343 | 0.98300 | 0.97888 | Recruit |

The shuffled prelude ended at tick 256. No pure shuffled window and no window crossing from shuffles into F reached a key. At tick 311, a single accepted proposal to D interrupted a run of ten rejections. After nine rejected blocks, the block at ticks 312–343 qualified. D supplied the copied state. The child received 5,411 F updates and retained 4,928. A further 422 were discarded and 61 were still temporary. The mixed updates at the first switch all rolled back. None of the F-only windows changed an older predictor's weights, though one entered the D key. The ordinary key update policy was still active here.

## What changed

Both answers must be right on each of the 2,688 conflicting cells. The unguarded run is vm-00347. The clean run is [vm-00340](../00340-repack/README.md), where no disturbance preceded F. All percentages in the last two columns use the same number of F observations as this run.

| Tick | F exposures | F conflict | D+F | Committed D+F | Unguarded D+F | Clean D+F |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 6.36 | 5.99 | 5.99 | 5.99 | — |
| 256 | 0 | 6.36 | 5.99 | 5.99 | 5.99 | — |
| 500 | 244 | 55.58 | 55.25 | 28.42 | 5.99 | — |
| 756 | 500 | 81.55 | 80.54 | 80.51 | 5.99 | 80.84 |
| 3000 | 2744 | 86.83 | 84.90 | 85.75 | 5.99 | — |
| 6000 | 5744 | 88.39 | 85.83 | 85.94 | 5.92 | — |
| 6256 | 6000 | 89.66 | 85.94 | 85.83 | 5.92 | 85.86 |

Every reading from tick 500 onward sent all 896 F queries to the child. At 6,256, D kept 86.35% on conflicts, paired A+D was 86.19%, D 89.42%, E 89.29%, food 55.91%, poison 61.62% and paddle 75.59%. Both readers passed the planned checks. The ball remained at zero of 1,005.

## Cost and limits

The new sum uses 16,384 temporary bytes plus counters. The persistent private values, moments and keys went from 634,624 to 587,776 bytes as in the original allocation. Including the temporary sum before allocation exceeds the old array allowance. Common working state, model weights and records are separate.

The independent audit reconstructed the decisions, compared the controls, replayed the first 1,000 ticks and verified stored forecasts and scores. All 367 tests passed. The closed exam stayed sealed. We designed this criterion after examining vm-00347. This is a successful repair on that recording. It does not establish transfer to other disturbances or to less coherent worlds. A brief but orderly distractor may still qualify.

From this directory with the project environments and archives vm-00222, vm-00241, vm-00290, vm-00300, vm-00318, vm-00337, vm-00339, vm-00340 and vm-00347, run

```sh
export OUT="$(mktemp -d)"
make test run CARD=1
```

The 16 alignment frames in the input archive are outside the 6,256 training decisions.

A clean export of `exp/vm-00348` matched the source manifest and passed 367 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Try an independent disturbance and measure the cost of requiring a new rule to look as consistent as a familiar specialist. Check a motion arrival for excessive rejection.
