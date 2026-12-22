# vm-00343 · Wait before changing a routing key

**Complete · 2026-12-22.** Source `exp/vm-00343` · [Plan](../tasks/00358-guard.md) · [Confirmed sums](../dev/guard_route.py) · [Independent audit](../dev/guard_check.py) · [Video](../dev/guard_media.py) · [Makefile](Makefile)

**The delay kept every wrong and mixed observation out of the keys on these two recordings.** Every weight update went to the same writer, and the same ticks were skipped. For the six-world return stream every open query also stayed the same. At the original arrival of F, 17 query decisions changed across three readings. That branch requires a fresh run.

[Watch the switches and key updates](/home/user/data/research/visual-motor-agent/exp_00343/videos/forecast.mp4) · [Detailed results](/home/user/data/research/visual-motor-agent/exp_00343/summary.json)

![Which observations became permanent contributions to routing keys](images/accuracy.png)

## Why the weights and the keys can disagree

An accepted window used to change its key immediately. A gradient needed a run of 32 proposals, then each block of 32 updates needed another 32 to become permanent. A short burst could therefore leave the weights intact while changing future routing. We applied the same delay to writable keys.

Start a sum only on actual training steps. After 32 consecutive updates to that key, hold the sum. Add it to the permanent key when another 32 arrive. A break or change discards unfinished sums. The first key block starts empty in both recordings because the earlier keys already include the incoming tail. This is causal. Retroactive attribution of confirmed contributions is only for measurement.

## What entered memory

The **arrival** repeated the first 6k F ticks from [vm-00339](../00339-nearby/README.md), with three occupied private vectors. **Return** repeated 48k ticks from [vm-00341 Replace](../00341-resident/README.md). All four specialists could train there, while only the D and F keys could change. The observations, opening states, proposal rule, weight policy and evaluation histories were held fixed. The original immediate policy is the comparison for each recording.

| Recording | Policy | Correct pure | Wrong pure | Mixed 32 | Mixed input | D key rotation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Arrival | Immediate | 0 | 76 | 12 | 4 | 0.1273° |
| Arrival | Guard | 0 | 0 | 0 | 0 | 0.0000° |
| Return | Immediate | 15380 | 0 | 302 | 142 | 0.3976° |
| Return | Guard | 14080 | 0 | 0 | 0 | 0.3739° |

Mixed 32 counts contributions whose 24 input and eight target frames span a world change. Mixed input counts the subset where the input itself crosses the change. On Return, 160 of 302 mixed contributions had an entirely outgoing input with the change in the target. The guard also dropped 1,300 correct contributions. It confirmed 440 blocks, split equally between D and F. The F key rotated 0.1116° versus 0.1223° originally.

The two extra 4,096-float working sums cost 32,768 bytes plus counters. Counting these sums along with private values, optimizer moments and keys gives 620,544 bytes on Return and 667,392 on Arrival. Only Return fits the earlier 634,624-byte array allowance with the new buffers included. These counts exclude common execution state and the frozen model.

## When the prior evidence still applies

The rerun used fixed observation signatures and errors. The proposal calculation is independent of the adjustable predictors. Training uses only the selected writer and current window given the opening state. We checked every writer choice and every open lookup before using prior forecasts. We did not train new weights in this experiment.

- **Return** reproduced every proposal, update slot and lookup. All four specialists retained their 7,040 correct updates apiece. The 32k live paddle result remains 697 of 1,024, against 749 committed. The guard preserves that failure. No other live or committed late floor failed.
- **Arrival** changed 18 proposals, first at tick 1,865. Neither policy trained on any F-only window. The first changed open query was F history 244 at tick 500, counting from zero. Two decisions changed at 500, three at 3k and twelve at 6k. These are repeated readings of the same set. Rescoring saved predictions gives a diagnostic paired D+F score of 5.99% versus 5.92% at 6k. We withheld acceptance because the queries changed.

## Checks and limits

The independent checker reconstructed both routes, audited sums, chronology and promotion, compared open choices and matched the original scores. All 379 tests passed. The closed exam stayed sealed. Two observations about these particular streams do not establish that a long, wrong match cannot enter a key. A sustained mistake could still be confirmed.

From this directory with the project environments and archives vm-00290, vm-00300, vm-00337, vm-00339, vm-00340 and vm-00341, run

```sh
export OUT="$(mktemp -d)"
make test run CARD=1
```

The CPU run produces a new routing record for each opening. Original forecasts and optimizer states remain in the referenced archives.

A clean export of `exp/vm-00343` matched the source manifest and passed 379 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Rerun training and make fresh predictions for the F arrival. Test the paddle instability separately from routing.
