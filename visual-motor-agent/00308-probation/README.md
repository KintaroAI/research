# vm-00308 · Use the slot now and learn its key later

**Complete · 2026-12-22.** Source `exp/vm-00308` · [Plan](../tasks/00323-probation.md) · [Selector](../dev/probation_run.py) · [Checks](../dev/probation_check.py) · [Makefile](Makefile)

**Provisional routing reduced the longest mistake streak from 12 to one in both orders.** It used a new slot as soon as the existing ones stopped matching. It waited for 32 consecutive requests to give the slot a permanent center. Simply waiting for 24 requests also passed on this sequence.

[Watch the active slot and its commitment tick](/home/user/data/research/visual-motor-agent/exp_00308/videos/route.mp4) · [All scores](/home/user/data/research/visual-motor-agent/exp_00308/summary.json)

![Activation, permanent keys and routing errors in both orders](images/accuracy.png)

## Two decisions

The 32-request delay in [vm-00307](../00307-patience/README.md) opened a motion slot too late. We kept the two 48,000-frame [orders](../00306-unbroken/README.md), the frozen forecast error, the three empty slots and the same rule for requesting a new slot. One choice is made at the end of each completed example from tick 38. There are no supplied switches or resets. The first slot opens immediately.

- **ThirtyTwo** keeps using and updating the existing routing centers while it waits for the 32nd consecutive request.
- **Wait24** does the same for a shorter wait. This timing was picked after seeing the earlier error streak.
- **Provisional** activates the spare for every request. During the first 31 requests none of the centers, counts or familiarity votes change. The 32nd request establishes a center with only its current observation. If requests stop earlier, the spare remains available.

We recorded proposed updates. No Transformer weights changed. During real training a provisional slot could learn from the first request onward, even if that request were later abandoned.

## Results

All choices, including provisional ones, count in the scores. One fixed mapping maximizes the pure assignments across each order. An example is pure if all 32 frames come from one world. The mixed column counts choices differing from the world at the last frame. Those examples may describe more than one rule.

| Start | Method | Wrong pure of 42,569 | Longest run | Mixed disagreements of 5,394 | Choice changes | Recovered by 31 of 174 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| A | ThirtyTwo | 47 | 12 | 967 | 259 | 172 |
| A | Wait24 | 37 | 3 | 960 | 259 | 173 |
| A | Provisional | 34 | 1 | 918 | 258 | 174 |
| D | ThirtyTwo | 50 | 12 | 992 | 260 | 172 |
| D | Wait24 | 38 | 4 | 988 | 260 | 173 |
| D | Provisional | 34 | 1 | 946 | 259 | 174 |

In each order Provisional sent 29 pure A examples to D and five pure Discs examples to D. It assigned every pure D example correctly. Its 34 errors give 99.92% correct overall, above 99% for each world. For all six runs the independent cosine lookup identified 891/896 A, 896/896 D and 1,024/1,024 motion histories using 24 visible frames alone.

**Activation preceded commitment by 31 ticks.** On the A start the second slot activated at tick 533 and became permanent at 564. On the D start the corresponding ticks were 411 and 442. The third slot activated at 2,513 and became permanent at 2,544 in both orders. Its first 31 examples included the first 12 pure motion examples. All 62 provisional assignments per order led to permanent admission. Wait24 opened the third slot at 2,535 or 2,536.

Provisional differed from ThirtyTwo on exactly those 62 temporary choices. All 62 matched the world at the update tick. With A first they covered 13 pure and 49 mixed examples. With D first the split was 16 and 46. From tick 2,544 onward all three methods made identical choices within each order. The observed improvement is confined to recruitment.

## Interpretation and checks

Both candidates passed each requirement in both orders. The 32-request control missed only the eight-error limit. Each method recovered by 100 ticks on all 174 changes per order. No eight-hit run starting within 31 ticks was followed by a visit in which the method missed every available pure example. That additional test catches some fleeting recoveries but cannot establish that a slot is used throughout a visit.

This comparison uses the same observations that motivated the policy and the waiting times. We have yet to see how either method reacts to a short interruption, starting on Discs or a new sample of board orbits. No retention conclusion follows from these assignment counts alone.

The independent checker reconstructed the earlier ThirtyTwo control, all responses to requests, permanent slot statistics, open scores, recoveries and failures. All 80 tests passed. The closed exam stayed sealed. Use the CPU environment with vm-00290, vm-00300, vm-00306 and vm-00307.

```sh
export OUT="$(mktemp -d)"
make test run
```

An independent run from a clean source tree reproduced every result file, chart and video byte for byte. The plan, Makefile and complete development tree matched the subsequent export of `exp/vm-00308`. That export passed 80 tests and reproduced the media again.

## Next

Lock both successful methods and test a new stream with three starting worlds and one deliberately short interruption. Measure abandoned proposals before committing to model training.
