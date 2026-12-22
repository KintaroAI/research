# vm-00357 · Protecting the old keys before recruitment

**Complete · 2026-12-22.** Source `exp/vm-00357` · [Plan](../tasks/00372-presplit.md) · [Router](../dev/presplit_route.py) · [Checks](../dev/presplit_check.py) · [Makefile](Makefile)

**The changed router kept all 13 unsafe observations out of the old keys on the combined run.** Across a second recording with sustained visits to known worlds, it removed 563 mixed contributions and still saved 4,224 correct signatures each for Breakout, D and E. The training assignments stayed unchanged on both paths.

[Watch key updates through the two recordings](/home/user/data/research/visual-motor-agent/exp_00357/videos/forecast.mp4) · [Detailed results](/home/user/data/research/visual-motor-agent/exp_00357/summary.json)

![One temporary vector alternates between recruitment and confirmation](images/accuracy.png)

## One sum for two jobs

In [vm-00351](../00351-journey/README.md), weights were protected before recruitment, but the keys still accepted observations immediately. An input cannot simultaneously be a refused recruitment request and a training step for a familiar key. The new router gives these operations the same temporary array.

- While a familiar specialist writes, accumulate its first 32 signatures, then hold that sum through the next 32 uninterrupted writes. Only then add it to the key. Repeat for the next pair.
- Drop any partial pair on interruption. A high-error refusal may immediately begin filling the same array with evidence for recruitment. Clear that sum in turn when a request streak ends.
- At recruitment the triggering signature still seeds the new key. Afterwards the existing two-sum guard can retain consecutive confirmed blocks.

The pre-recruitment state still uses 634,624 bytes in the counted private, optimizer and routing arrays, plus one temporary 16,384-byte vector and counters. After recruitment, the corresponding arrays including both guard sums use 620,544 bytes. This excludes shared parameters, working and pending weights and logs. The price before recruitment is fewer updates to the keys. At most half of a sustained writer's observations can be added.

## Decision results

| Recording | Policy | Proposed writes | Key additions | Mixed | Wrong on pure input | Correct additions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Combined | Immediate before split | 30544 | 28685 | 12 | 1 | 28672 |
| Combined | Protected | 30544 | 28672 | 0 | 0 | 28672 |
| Five familiar worlds | Immediate | 27118 | 28247 | 563 | 0 | 27684 |
| Five familiar worlds | Protected | 27118 | 12672 | 0 | 0 | 12672 |

**Combined.** The same 129 unsuccessful blocks preceded admission at tick 4,183, the 87th F observation. D was still the parent. No old writer stayed active for 32 updates before that event. Freezing old keys would also have removed the 12 mixed contributions to Breakout and one F contribution to D. The present result alone therefore cannot show that the old keys can keep adapting.

**Five familiar worlds.** Starting again at vm-00337 on the full 48,000-tick [vm-00338](../00338-circuit/README.md) circuit gave that positive control. With either policy there were 1,121 recruitment requests but no release. The protected path saved 396 blocks of 32 signatures, all appropriate to their destination. It discarded 15,012 correct additions along with the 563 mixed additions compared with immediate updates. Giving up that many observations could matter when a familiar world changes gradually.

## Scope of equivalence

We independently reconstructed all decisions, key sums, proposed writers, cold activations and learning rates implied by the schedule and open lookups. Relative to the matched immediate controls, the relative-match rescue flag changed twice on the combined stream and 12 times on the circuit without changing the chosen destination. The same proposed writers, activation rates, release decisions and all six sets of open lookups on the combined stream preserve the inputs to the previously measured training and readout. The five original open sets on the circuit also kept their assignments. In the additional F lookup, which vm-00338 never scored, 14 choices changed. They involve two distinct histories across ten readings. This is evidence that the changed keys can affect retrieval outside the familiar domains.

All 173 tests passed. No weight training or new forecast measurement occurred. The closed exam stayed sealed. These are two previously examined streams. Errors sustained across both required blocks can still be committed.

From this directory with the project environments and archives vm-00290, vm-00300, vm-00337, vm-00338, vm-00339 and vm-00351, run

```sh
export OUT="$(mktemp -d)"
make test run CARD=1
```

This CPU comparison uses archived frozen features and reference errors.

A clean export of `exp/vm-00357` matched the source manifest and passed 173 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Measure whether retaining only half the signatures slows adaptation during sustained changes to an existing world. Test the guard alongside more selective motion recruitment.
