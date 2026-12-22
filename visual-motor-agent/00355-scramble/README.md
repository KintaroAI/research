# vm-00355 · The router spent its motion slot sooner on shuffled frames

**Complete · 2026-12-22.** Source `exp/vm-00355` · [Plan](../tasks/00370-scramble.md) · [Permutation](../dev/scramble_inputs.py) · [Decisions](../dev/scramble_route.py) · [Audit](../dev/scramble_check.py) · [Makefile](Makefile)

**The new release rule failed.** Given the same 4,096 images, it allocated a specialist at tick 75 in chronological order and tick 43 in random order. Only two of the 4,095 shuffled transitions preserved consecutive source frames. The rule could recognize a different visual scene even when its motion had been scrambled.

[Watch the two recordings and decisions](/home/user/data/research/visual-motor-agent/exp_00355/videos/forecast.mp4) · [Detailed results](/home/user/data/research/visual-motor-agent/exp_00355/summary.json)

![Release decisions on the same images in different orders](images/accuracy.png)

## Matched input

Each arm started from [vm-00332](../00332-fresh/README.md) with the same 31 preceding E frames. Ordered used the original first 4,096 Breakout observations from vm-00336. Random used a permutation of exactly those frames with seed 370. We recomputed codes and errors with the same frozen reference. All 4,096 windows in each arm exceeded the reference error threshold.

We ran the unchanged [vm-00353](../00353-isolate/README.md) router. It could release a slot after 32 high-error refusals if their mean signature length reached the nearest high-error key's consistency, or if the block was both coherent and far from all existing keys. Specifically, the second path required length at least 0.50, nearest cosine below 0.50 and length at least twice that cosine. No labels or gradients entered these decisions.

## What triggered release?

| Order | Ticks | Mean length | Nearest cosine | Twice cosine | Mean pixel change | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordered | 12–43 | 0.61956 | 0.35182 | 0.70365 | 0.47752 | Wait |
| Ordered | 44–75 | 0.91338 | 0.36053 | 0.72105 | 0.56541 | Release |
| Random | 12–43 | 0.58933 | 0.19511 | 0.39021 | 1.94809 | Release |

All blocks missed the strict 0.97888 cutoff. On the first block, shuffling reduced agreement but also lowered the highest cosine from 0.35182 to 0.19511. The lower cosine made the distance exception easier to satisfy. Both first blocks included 20 histories spanning the transition. The successful second ordered block was entirely Breakout. Mean pixel change above uses the 32 arriving images and their immediate predecessors on the 0–255 scale. It is diagnostic only.

| Order | Consecutive pairs | Latent loss | Pixel MSE | Slot proposals | Would confirm | Would discard | Still live |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordered | 4095 | 0.04930 | 0.00337 | 4022 | 3968 | 0 | 54 |
| Random | 2 | 0.08710 | 0.00545 | 3873 | 3648 | 170 | 55 |

Reference errors average all windows, with pixels on a 0–1 scale. The last four columns cover only pure histories. Both arms also proposed 11 mixed writes to E that would all roll back. Even ordinary delayed confirmation would permit 3,648 shuffled steps. After release a writer can keep receiving windows from a consistent-looking scene. The test of when to release a scarce slot is distinct from the test of whether a proposed writer persists.

## Verification and limits

The checker independently reconstructed the permutation, encodings, losses, decisions and hypothetical update counts. The ordered path matched the original through tick 4,096. All 133 tests passed. The closed exam stayed sealed.

No weight training or new forecast scoring occurred. Proposals cannot tell us what a trained specialist would learn, and some layout remains predictable. This is one deterministic counterexample to the assumption that isolation plus consistency establishes temporal order.

From this directory with the project environments and archives vm-00222, vm-00241, vm-00300, vm-00332, vm-00336 and vm-00353, run

```sh
export OUT="$(mktemp -d)"
make test run CARD=1
```

The comparison runs on CPU.

A clean export of `exp/vm-00355` matched the source manifest and passed 133 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Require stronger continuity at one tick than at eight. Test individually permuted frames and a harder permutation that keeps eight-frame runs intact.
