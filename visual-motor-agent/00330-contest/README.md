# vm-00330 · Should the two keys write different layers?

**Complete · 2026-12-22.** Source `exp/vm-00330` · [Plan](../tasks/00345-contest.md) · [Layer competition](../dev/contest_train.py) · [Evaluation](../dev/return_eval.py) · [Verification](../dev/contest_check.py) · [Makefile](Makefile)

**Letting both keys update the whole private vector worked better.** Both three-block assignments passed the absolute accuracy floors, but the stronger one on food still lost 4.65 points against unrestricted sharing. Its A score also fell.

[Watch layer ownership and forecasts](/home/user/data/research/visual-motor-agent/exp_00330/videos/forecast.mp4) · [Scores and comparisons](/home/user/data/research/visual-motor-agent/exp_00330/summary.json)

![Two ways to split the writable layers compared with unrestricted sharing](images/accuracy.png)

## One-time competition

We used the same [four-key, three-slot model](../00329-twokeys/README.md), seed-342 stream, writer assignments, 31-tick wait and 32-update confirmation rule. Two familiar keys share slot 3. We restricted the parameters that each key could update there. Both still read the complete vector. D and E occupied separate slots and remained unrestricted. There was one ordinary training gradient per eligible tick at 0.00030, with frozen vision and frozen shared matrices. No world labels or replay entered learning.

Before merging, the two familiar slots had their own AdamW second moments. For each slot we summed those moments within each of the six Transformer blocks and normalized by their sum over all six. We ranked blocks by the ratio of the first key's share to the third key's share.

| Block | 1 | 2 | 3 | 4 | 5 | 6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ratio | 0.608 | 1.012 | 1.014 | 1.545 | 2.055 | 3.996 |
| Ranked writer | Discs | Discs | Discs | A | A | A |
| Reverse writer | A | A | A | Discs | Discs | Discs |

Assignments stayed fixed. Each key could update 7,488 coordinates. Both excluded the 832 private input and output coordinates. Excluded values and both optimizer moments stayed unchanged on each update. The slot clock remained shared. The world names in the table describe the observed key roles.

## Open results

Means in percent over seven readings, every 4k from 24k through 48k. Higher is better. Every late reading followed E.

| Shared learning rule | A | Food | Poison | Paired A+D |
| --- | ---: | ---: | ---: | ---: |
| Unrestricted | 87.15 | 58.71 | 64.91 | 84.90 |
| Ranked | 83.32 | 54.05 | 60.07 | 80.93 |
| Reverse | 86.67 | 51.90 | 57.51 | 84.74 |

Ranked gained 2.15 points of food over Reverse but gave up 3.34 points of A. The planned decision required at least one point more food than both alternatives and at most a one-point cost on A and poison. Neither assignment qualified. Food fell as much as 9.13 points with Ranked and 10.74 with Reverse, measured from their common 60.84% opening.

| Ticks | Ranked A | Reverse A | Ranked food | Reverse food | D both | E both |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 86.00 | 86.00 | 60.84 | 60.84 | 88.05 | 88.64 |
| 500 | 86.61 | 86.39 | 60.60 | 59.38 | 88.05 | 88.64 |
| 1,000 | 86.61 | 86.26 | 60.01 | 58.84 | 88.05 | 88.64 |
| 2,000 | 86.42 | 86.18 | 59.52 | 59.38 | 88.05 | 88.64 |
| 3,000 | 86.31 | 86.13 | 59.13 | 59.13 | 89.03 | 88.64 |
| 6,000 | 85.89 | 86.45 | 58.35 | 56.45 | 89.01 | 88.60 |
| 12,000 | 85.86 | 86.52 | 57.42 | 56.15 | 89.33 | 88.87 |
| 24,000 | 86.47 | 86.89 | 57.28 | 53.66 | 89.58 | 89.22 |
| 28,000 | 84.93 | 86.74 | 55.62 | 51.12 | 89.13 | 89.31 |
| 32,000 | 82.98 | 86.06 | 53.08 | 52.10 | 88.87 | 88.68 |
| 36,000 | 82.96 | 87.01 | 54.35 | 53.56 | 89.12 | 88.61 |
| 40,000 | 82.03 | 86.61 | 53.22 | 52.49 | 89.51 | 88.56 |
| 44,000 | 82.21 | 86.77 | 53.12 | 50.10 | 89.50 | 89.01 |
| 48,000 | 81.69 | 86.58 | 51.71 | 50.29 | 89.17 | 88.78 |

D and E matched unrestricted sharing throughout. At 48k both gave 89.17% D and 88.78% E. Both assigned variants met 60% paired A+D, 80% D, 80% E and 45% food at all seven late readings.

## Limits and verification

The ranking reflects historical gradient scale. It cannot establish which layers a skill requires. Relative to unrestricted sharing we also froze both interfaces and reduced the number of editable parameters. Only the comparison of Ranked with Reverse isolates the direction of assignment. We did not try making the routing decision anew for each input or combining different partial layers during prediction.

The long run reproduced the short prefix. Checks reconstructed assignments, training masks, promotions and clocks, replayed the first 2,000 ticks, tested the unchanged D and E histories against vm-00329, and checked open forecasts. All 215 tests passed. The closed exam stayed sealed.

From this directory with the project environments and vm-00222, vm-00241, vm-00317, vm-00318, vm-00325, vm-00326, vm-00327 and vm-00329 archives, run

```sh
export OUT="$(mktemp -d)"
make test run CARD=1
```

Use a fresh output directory and END=6000 for the short screen.

A clean export of `exp/vm-00330` matched the source manifest and passed 215 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Keep unrestricted shared learning. Separately test whether a frozen teacher can protect motion with synthetic inputs when the router fails to admit motion examples.
