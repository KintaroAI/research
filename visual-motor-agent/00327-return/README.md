# vm-00327 · What breaks when all four worlds return?

**Complete · 2026-12-22.** Source `exp/vm-00327` · [Plan](../tasks/00342-return.md) · [Recording](../dev/return_inputs.py) · [Routing](../dev/return_route.py) · [Training](../dev/return_train.py) · [Checks](../dev/return_check.py) · [Makefile](Makefile)

**Nineteen updates across a switch dropped D from 89.03% to 32.32%.** Both banks still found D's slot for all 896 histories. In the smaller bank a second problem appeared. The merged slot learned from A but rejected every complete Discs window.

[Watch the switches and open forecasts](/home/user/data/research/visual-motor-agent/exp_00327/videos/forecast.mp4) · [Scores and write counts](/home/user/data/research/visual-motor-agent/exp_00327/summary.json)

![Three and four slots on the same alternating stream](images/accuracy.png)

## Start from the same skills

The [three-slot handoff](../00326-retire/README.md) was selected by comparing peer-to-self **pixel** loss on the earlier calibration. The ratios were 1.1808 for replacing slot 1 and 1.3395 for replacing slot 3. This selects the reversed control from that experiment, retaining the motion specialist for both familiar modes. We had already seen those outcomes. The pixel criterion needs validation on an independent calibration.

The [four-slot handoff](../00325-tolerance/README.md) has a separate position for A. The three retained sets of private values, optimizer moments and clocks exactly match the corresponding E, D and motion states in the four-slot bank. Both carry their own routing memory and 31 proposals plus the same last 31 E frames. Both banks are full. There is no replacement during this test.

At seed 342 we generated twelve new cycles of A → Discs → D → E, each visit lasting 1,000 ticks. Each letter visit used a fresh board and starting phase, changing every seven ticks. Discs continued from its last state between visits. The order was predictable but hidden from the learner. Learning used each eligible example once with 24 frames of context and eight observed targets at rate 0.00030. Vision and shared Transformer matrices stayed frozen. No switches, labels or replay entered the updates.

## Two different failures

**Outgoing D updates.** At 3k the first pure D visit had finished. The only writes to D between then and the 6k reading occurred on ticks 3,001 through 3,019. Each example combined D and E. These writes reduced D from 12,764 correct letters to 4,634 of 14,336. The visual reader, the reader comparing errors on already observed frames and a forced D read agreed. Only 229 positions gave E's expected answer at 6k. The errors extend beyond merely applying E's rule to D.

A 31-tick wait protects an incoming slot after its first proposal. The outgoing slot can continue to qualify before proposals change. Across the full run each bank applied 224 mixed updates at D → E and 143 at E → A. Neither wrote at the other two types of transition during their mixed windows. D and E followed identical training trajectories between banks.

**Lost motion training.** Every world had 11,628 pure windows. The three-slot writer rejected every pure Discs window and trained the shared survivor on 11,303 pure A examples. The four-slot bank admitted 11,594 pure Discs windows and trained on 10,981. The shared center began with 216,546 keys from the earlier A position and 45,860 from the motion position. A center can win the nearest-center readout even if it fails the writer's absolute cutoff.

## Open scores

Percentage correct using the nearest visual center. Food is localization at +8 and letter rules are measured at +7. The 1k and 2k readings separate the first A and Discs visits. All seven late readings occur after E. They sample repeated interference at the same phase.

| Ticks | D both | E both | A+D three | A+D four | Food three | Food four |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 88.05 | 88.64 | 82.28 | 83.92 | 60.84 | 60.84 |
| 500 | 88.05 | 84.92 | 83.17 | 84.00 | 59.86 | 60.84 |
| 1,000 | 88.05 | 84.92 | 83.13 | 84.02 | 58.94 | 60.84 |
| 2,000 | 88.05 | 84.92 | 83.13 | 84.02 | 58.94 | 59.28 |
| 3,000 | 89.03 | 84.92 | 83.44 | 84.37 | 58.94 | 59.28 |
| 6,000 | 32.32 | 85.87 | 28.77 | 29.10 | 56.40 | 59.03 |
| 12,000 | 49.14 | 88.76 | 44.57 | 45.09 | 55.22 | 59.28 |
| 24,000 | 47.80 | 89.12 | 43.63 | 44.32 | 52.05 | 58.35 |
| 28,000 | 49.96 | 89.36 | 45.21 | 45.88 | 56.20 | 58.59 |
| 32,000 | 46.30 | 88.78 | 41.67 | 42.20 | 55.81 | 59.33 |
| 36,000 | 40.19 | 88.72 | 36.31 | 36.83 | 54.59 | 59.81 |
| 40,000 | 74.73 | 88.62 | 68.73 | 69.59 | 53.22 | 58.50 |
| 44,000 | 34.83 | 88.95 | 31.11 | 31.46 | 52.64 | 59.96 |
| 48,000 | 61.69 | 88.80 | 56.06 | 56.96 | 55.13 | 59.38 |

Neither bank met the 80% D criterion at any late reading. The other targets were 60% paired A+D, 80% E and 45% food. The 6k stopping rule required both banks to fall below 20% on at least one rule, so we continued to 48k.

At 48k A was 85.80% with three slots and 86.96% with four. Poison was 58.50% versus 66.16%. Worst food losses were 8.79 and 2.49 points, respectively, both at 24k. Worst poison losses were 8.30 points with three slots and 2.34 with four. At 6k both lost 55.73 points of D and 56.02 points of paired D+E relative to opening. E lost 3.72 points after its first switch. A stayed within two points of opening or improved. The shared bank passed the motion floor without receiving any motion-only updates. That distinction matters for a system expected to keep learning.

## Verification and limits

The 48k run reproduced both 6k prefixes exactly. The audit checked the generated recording, sampled frozen predictions, proposals, applied writes, clocks, first 1,000 training ticks and open scores. All 183 tests passed. The closed exam stayed sealed. This is one cyclic recording and one handoff. It does not cover unfamiliar order, more than four worlds or arbitrary old skills.

From this directory with the project environments and vm-00222, vm-00241, vm-00290, vm-00300, vm-00318, vm-00325 and vm-00326 archives, run

```sh
export OUT="$(mktemp -d)"
make test run CARD=1
```

For just the short screen use END=6000 with a fresh output directory.

A clean export of `exp/vm-00327` matched the source manifest and passed 183 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Separate fast learning from permanent storage. Keep a block of recent updates provisional until another block confirms the writer. Test whether a transition then discards the damaging mixed updates. Address motion admission separately.
