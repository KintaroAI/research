# vm-00329 · Two keys can share one set of weights

**Complete · 2026-12-22.** Source `exp/vm-00329` · [Plan](../tasks/00344-twokeys.md) · [Routing](../dev/twokeys_route.py) · [Training](../dev/twokeys_train.py) · [Checks](../dev/twokeys_check.py) · [Makefile](Makefile)

**Separate visual centers restored motion learning in all twelve visits.** The three-slot model reached 89.17% D, 88.78% E, 85.15% paired A+D and 59.03% food at 48k ticks. It passed every late reading. One Transformer still handles each prediction.

[Watch which signature and which weights are active](/home/user/data/research/visual-motor-agent/exp_00329/videos/forecast.mp4) · [Scores and visits](/home/user/data/research/visual-motor-agent/exp_00329/summary.json)

![Three predictors' private states sharing four visual keys](images/accuracy.png)

## What changed

The [previous three-slot model](../00328-buffer/README.md) stored one center for A and Discs. It was too far from every pure motion input to let Discs train. We kept the same three private vectors and gave the familiar vector two separate keys. The two keys remain free to move independently as observations arrive.

For this controlled test we recovered the two historical key sums from vm-00317. Their sum and counts equal the pooled record at the handoff. The [E acquisition](../00326-retire/README.md) had left these centers untouched. A deployed version would retain both at the merger. It cannot recover the two components from their sum alone.

| Key | Earlier role | Private slot used now |
| ---: | --- | ---: |
| 1 | A | 3 |
| 2 | D | 2 |
| 3 | Discs | 3 |
| 4 | E | 1 |

The writer first identifies a compatible key. The 32-proposal wait applies to the key even when the new key maps to the same slot. The update then uses the corresponding parameters and optimizer. We kept the [pending block and rollback](../dev/buffer_train.py) unchanged, with one ordinary update per eligible tick. There is no extra pass over prior examples, supplied switch or world label.

Four float32 key sums with counts and the four-byte map use 65,604 bytes, compared with 98,352 for three float64 sums with counts. The float32 trace matched the original four-key decisions on all 48,000 proposals, eligible writes and open lookups. Rounding could matter closer to a decision boundary. This comparison excludes the common reference, shared Transformer, indices, working copy and pending state.

## Learning on both inputs

The same seed-342 recording cycles A → Discs → D → E over 48k ticks. The familiar slot committed 10,752 pure A updates and 9,920 pure motion updates. Every A visit committed 896 updates. Every Discs visit committed between 800 and 896. The pooled control committed no motion updates. None of the 367 mixed updates reached permanent storage.

Visual scores in percent. The first two columns compare the same three private slots using one versus two familiar centers. Four has an independent private vector for each center. Letter and motion tests use +7 and +8 respectively.

| Ticks | Food pooled | Food split | Food four | Split A | Split D | Split E | Split A+D |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 60.84 | 60.84 | 60.84 | 86.00 | 88.05 | 88.64 | 83.02 |
| 500 | 59.86 | 59.86 | 60.84 | 86.13 | 88.05 | 88.64 | 83.92 |
| 1,000 | 58.94 | 58.94 | 60.84 | 86.08 | 88.05 | 88.64 | 83.87 |
| 2,000 | 58.98 | 59.42 | 59.38 | 86.55 | 88.05 | 88.64 | 83.87 |
| 3,000 | 58.98 | 59.08 | 60.11 | 86.38 | 89.03 | 88.64 | 84.12 |
| 6,000 | 56.20 | 58.25 | 59.57 | 86.83 | 89.01 | 88.60 | 84.30 |
| 12,000 | 55.27 | 57.08 | 59.03 | 87.16 | 89.33 | 88.87 | 84.70 |
| 24,000 | 52.20 | 59.08 | 59.91 | 87.40 | 89.58 | 89.22 | 85.01 |
| 28,000 | 55.86 | 58.30 | 59.67 | 87.07 | 89.13 | 89.31 | 84.77 |
| 32,000 | 55.37 | 57.47 | 58.45 | 86.84 | 88.87 | 88.68 | 84.67 |
| 36,000 | 55.08 | 60.06 | 60.35 | 87.13 | 89.12 | 88.61 | 84.80 |
| 40,000 | 53.42 | 58.50 | 59.18 | 87.03 | 89.51 | 88.56 | 84.87 |
| 44,000 | 53.08 | 58.50 | 59.77 | 87.39 | 89.50 | 89.01 | 85.03 |
| 48,000 | 55.03 | 59.03 | 59.91 | 87.23 | 89.17 | 88.78 | 85.15 |

The opening A change from 85.31% to 86.00% comes from retrieval alone. No training has occurred at that reading. At 48k the shared slot received 882 of 896 A histories and every motion history. Every D and E history went to its expected slot.

| Mean from 24k through 48k | A | Food | Poison | A+D |
| --- | ---: | ---: | ---: | ---: |
| Three slots, pooled | 85.87 | 54.29 | 59.00 | 83.87 |
| Three slots, separate keys | 87.15 | 58.71 | 64.91 | 84.90 |
| Four slots | 86.94 | 59.61 | 65.76 | 84.89 |

Separating the centers improved mean food by 4.42 points and poison by 5.92. Mean food still trailed four slots by 0.90 points. The largest drops from opening were 3.76 points on food at 12k and 2.83 on poison at 3k. The late floor requirements were 60% A+D, 80% D, 80% E and 45% food. Each held across all seven readings.

## Limits and verification

A and Discs already shared useful behavior in the surviving vector at the start. The two keys had previously been discovered in separate slots. This experiment does not demonstrate discovering four modes from scratch in three slots. The benchmark repeats the same world order and the late readings fall at the same phase.

The 6k screen matched the corresponding prefix of the 48k run. The verifier checked the merger, storage, routing, updates, confirmed blocks, initial 1,000 training ticks, sampled forecasts and open scores. All 215 tests passed. The closed exam stayed sealed.

From this directory with the project environments and vm-00222, vm-00241, vm-00290, vm-00300, vm-00317, vm-00318 and vm-00325 through vm-00328 archives, run

```sh
export OUT="$(mktemp -d)"
make test run CARD=1
```

Set END=6000 in a fresh output directory for the short screen.

A clean export of `exp/vm-00329` matched the source manifest and passed 215 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Let the two familiar modes compete over which three Transformer blocks each can update. Compare with the reversed ownership and unrestricted sharing.
