# vm-00359 · A second block separated ordered motion from shuffled clips

**Complete · 2026-12-22.** Source `exp/vm-00359` · [Plan](../tasks/00374-twice.md) · [Decisions](../dev/twice_route.py) · [Audit](../dev/twice_check.py) · [Video source](../dev/twice_media.py) · [Makefile](Makefile)

**The router passed all three decision checks.** Ordered Breakout got the slot at tick 107, 32 ticks later than before. Neither shuffled recording received the slot during 4,096 observations. The experiment measured allocation only.

[Watch the three recordings and decisions](/home/user/data/research/visual-motor-agent/exp_00359/videos/forecast.mp4) · [Detailed results](/home/user/data/research/visual-motor-agent/exp_00359/summary.json)

![Consecutive evidence and slot allocation on three matched recordings](images/accuracy.png)

## One bit of memory

We repeated [vm-00358](../00358-peak/README.md) with the same opening bank, 31 preceding E frames and frozen reference. [Ordered and Random](../00355-scramble/README.md) use the same frames in chronological and individually shuffled order. [Chunks](../00356-smooth/README.md) shuffles intact groups of eight.

The strict consistency rule can still release a slot on one block of 32 consecutive high-error requests. No block reached it here. The distance exception requires a mean signature length of at least 0.50, a closest cosine below 0.50 and length at least twice that cosine. Across the last 24 observed images, twice the largest one-tick mean absolute pixel change must also be smaller than the mean eight-tick change.

The only change is to remember one qualifying exception for the next block. Another qualifying block immediately following it releases the slot. Any missed request or failed second block clears the bit.

| Order | Blocks | Qualified | Pairs | Failed second blocks | Request breaks while waiting | Old release | New release |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordered | 3 | 2 | 1 | 0 | 0 | 75 | 107 |
| Random | 127 | 0 | 0 | 0 | 0 | None | None |
| Chunks | 127 | 1 | 0 | 1 | 0 | 2859 | None |

## When the decisions changed

| Order | Ticks | Length | Closest cosine | Twice peak at 1 | Mean at 8 | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordered | 12–43 | 0.61956 | 0.35182 | 1.26953 | 1.24268 | Wait |
| Ordered | 44–75 | 0.91338 | 0.36053 | 1.62109 | 2.08496 | Remember |
| Ordered | 76–107 | 0.90405 | 0.35890 | 1.62109 | 1.72607 | Release |
| Chunks | 2828–2859 | 0.84478 | 0.36267 | 1.62109 | 1.71143 | Remember |
| Chunks | 2860–2891 | 0.86714 | 0.35501 | 5.13672 | 2.52726 | Clear |

Ordered followed the old path through tick 74. Its first block included 20 mixed histories. The next two blocks contained only Breakout windows and both qualified. On Chunks, the one block that fooled the old rule still qualified at 2,859. The next failed the motion test at 2,891. Random never qualified.

| Order | New motion assignments | E assignments | Skipped | Changed choices | Changed writes | Would confirm | Still live |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordered | 3990 | 11 | 95 | 32 | 32 | 3936 | 54 |
| Random | 0 | 11 | 4085 | 0 | 0 | 0 | 0 |
| Chunks | 0 | 11 | 4085 | 1238 | 1238 | 0 | 0 |

No other key received assignments. Every assignment here proposed a write. The 11 mixed E writes in each run would roll back. Delayed confirmation would keep 3,936 ordered motion updates permanently and leave another 54 provisional at the end. No shuffled update would become permanent.

## Verification and limits

The checker reproduced the single-block decisions, checked the new evidence bit after every observation and reconstructed the proposed and hypothetical permanent updates. All 173 tests passed. The closed exam stayed sealed.

We chose this rule after seeing these recordings. Consecutive blocks use disjoint requests but share underlying observations. There was no break in requests while the bit was set, so the interruption reset has only unit-test coverage here. We did no gradient updates or forecast scoring. These results leave open whether a protected slot can still learn after a disturbance.

From this directory with the project environments and archives vm-00222, vm-00241, vm-00300, vm-00332, vm-00355, vm-00356 and vm-00358, run

```sh
export OUT="$(mktemp -d)"
make test run CARD=1
```

The comparison runs on CPU.

A clean export of `exp/vm-00359` matched the source manifest and passed 173 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Continue from shuffled clips into ordered motion without a reset or boundary signal. Check the proposed writes for contamination, then train and measure recovery if the safety check passes.
