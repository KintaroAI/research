# vm-00352 · The letter consistency test blocks motion

**Complete · 2026-12-22.** Source `exp/vm-00352` · [Plan](../tasks/00367-motiongate.md) · [Release](../dev/motiongate_route.py) · [Training](../dev/cede_train.py) · [Scoring](../dev/cede_eval.py) · [Audit](../dev/motiongate_check.py) · [Makefile](Makefile)

**The router rejected all 187 opportunities to allocate a Breakout specialist in 6,000 ticks.** Paddle accuracy stayed at 4.59%. The original policy reached 71.09% on the same observations. Training stopped at 6k.

[Watch the release decisions and forecasts](/home/user/data/research/visual-motor-agent/exp_00352/videos/forecast.mp4) · [Detailed results](/home/user/data/research/visual-motor-agent/exp_00352/summary.json)

![Consistency of motion requests compared with the nearest familiar key](images/accuracy.png)

## What changed

[vm-00348](../00348-cohere/README.md) protected a scarce slot from shuffled letters by testing whether 32 consecutive refused high-error windows agreed. We applied that test to the earlier [vm-00337 Cede](../00337-relative/README.md) Breakout arrival. This uses the same three occupied slots from vm-00332 and the same recording as vm-00336. Vision and the shared Transformer matrices stayed frozen. There was no replay or switch signal.

Immediate, the original control, released the slot shared by A and Discs at the first opportunity. It assigned those skills to the frozen base and initialized the released slot from the base weights and optimizer. Agreement added one condition before release. The length of the mean of 32 unit signatures had to reach the corresponding length for the nearest high-error key at the final observation. That key supplied only the comparison. Each failed block cleared the sum, which cost 16,384 temporary bytes plus counters.

## Why no slot opened

| Request ticks | Reference | Agreement | Required |
| --- | ---: | ---: | ---: |
| 12–43 | D | 0.61956 | 0.97888 |
| 44–75 | D | 0.91338 | 0.97888 |
| 5,452–5,483 | D | 0.97651 | 0.97888 |

The first block included windows spanning the transition. The second consisted entirely of Breakout windows. Even the most consistent block in the recording fell short. D required 0.97888 and E required 0.98461. These thresholds reflect consistency within familiar letter sequences.

The first 11 windows mixed both worlds. All 11 provisional E weight updates rolled back, but the signatures stayed in its routing key. Its count grew from 11,809 to 11,820. The other 5,989 windows were refused, including every pure Breakout window. No new weight update became permanent. In comparison, Immediate had retained 5,920 Breakout updates by 6k.

## Open forecasts

The visual reader chose the first slot for all 1,024 Breakout histories throughout both runs at the readings below. Only Immediate repurposed that slot. Paddle and ball are scored eight ticks ahead within two pixels. The ball column counts hits out of 1,005 for Agreement. All other scores are percentages.

| Tick | Immediate paddle | Agreement paddle | A+D | D | E | Food | Poison | Ball |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 4.59 | 4.59 | 86.28 | 89.42 | 88.43 | 57.76 | 63.23 | 0 |
| 500 | 34.67 | 4.59 | 86.28 | 89.42 | 89.29 | 57.76 | 63.23 | 0 |
| 3,000 | 75.39 | 4.59 | 86.28 | 89.42 | 89.29 | 57.76 | 63.23 | 0 |
| 6,000 | 71.09 | 4.59 | 86.28 | 89.42 | 89.29 | 57.76 | 63.23 | 0 |

At 6k all four prior floors held. The paddle score of 47 hits missed the 40% screen. Copying the last frame scored 273 paddles and six balls. The small increase on E followed rollback of provisional weights from the previous visit.

## Checks and limits

A separate routing check continued through tick 48,000 without training. Across the full recording it rejected all 1,499 complete blocks, including the first 187. These blocks have overlapping input histories. We have no later forecast scores for this policy.

We reconstructed the release tests and replayed the first 1,000 training ticks. Every common checkpoint, forecast and score matched vm-00337 Full, which had no release option. The same key choices and write assignments extended through the routing check. All 320 tests passed. The closed exam stayed sealed. This failure concerns one motion arrival and a reference derived from letters.

From this directory with the project environments and archives vm-00222, vm-00241, vm-00290, vm-00300, vm-00318, vm-00319, vm-00320, vm-00327, vm-00332, vm-00336 and vm-00337, run

```sh
export OUT="$(mktemp -d)"
make test run CARD=1
```

The default 6k screen includes the separate routing check if no slot opens.

A clean export of `exp/vm-00352` matched the source manifest and passed 320 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Test whether strong separation from every existing key can justify a lower consistency requirement. Recheck the earlier shuffled arrivals for premature allocations.
