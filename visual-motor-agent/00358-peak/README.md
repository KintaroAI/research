# vm-00358 · The largest jump caught the first scramble but missed a later one

**Complete · 2026-12-22.** Source `exp/vm-00358` · [Plan](../tasks/00373-peak.md) · [Decisions](../dev/peak_route.py) · [Audit](../dev/peak_check.py) · [Video source](../dev/peak_media.py) · [Makefile](Makefile)

**The motion slot still went to shuffled clips.** Looking for a single abrupt jump delayed the mistake from tick 75 to 2,859. Ordered motion still received a slot at 75. Individually shuffled frames received none.

[Watch the three recordings and decisions](/home/user/data/research/visual-motor-agent/exp_00358/videos/forecast.mp4) · [Detailed results](/home/user/data/research/visual-motor-agent/exp_00358/summary.json)

![Release decisions and the largest jumps on the three recordings](images/accuracy.png)

## One change

We used the same [vm-00332](../00332-fresh/README.md) bank and the same 4,096 observed Breakout images in three orders. Ordered and Random come from [vm-00355](../00355-scramble/README.md). Chunks preserves the order within each group of eight images and shuffles those groups as in [vm-00356](../00356-smooth/README.md). It retains 3,584 of 4,095 original transitions.

Each uninterrupted block of 32 requests tests whether the average of the unit visual signatures is long enough to match the consistency of the closest high-error key. No block met that strict criterion. An exception also admits a block if its mean length is at least 0.50, the closest cosine to any occupied key is below 0.50, the length is at least twice that cosine and the motion test passes.

For each of the last 24 observed images we measured the mean absolute pixel change from one tick and eight ticks earlier, on the 0–255 scale. We changed just the one-tick statistic from the average to the **largest** of those 24 values. Twice this peak must be strictly below the average eight-tick change.

| Order | Blocks tested | Met distance rule | Old release | New release | Changed choices | Changed writes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordered | 2 | 1 | 75 | 75 | 0 | 0 |
| Random | 127 | 127 | None | None | 0 | 0 |
| Chunks | 89 | 88 | 75 | 2859 | 2784 | 2784 |

## Why a shuffled sequence passed

| Order | Ticks | Length | Closest cosine | Mean at 1 | Peak at 1 | Mean at 8 | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordered | 44–75 | 0.91338 | 0.36053 | 0.57576 | 0.81055 | 2.08496 | Release |
| Chunks | 44–75 | 0.86564 | 0.35961 | 0.57220 | 2.56836 | 2.30204 | Wait |
| Chunks | 2828–2859 | 0.84478 | 0.36267 | 0.54138 | 0.81055 | 1.71143 | Release |

At the old false release, Chunks had large jumps at ticks 57 and 65 that the mean had diluted. The peak rejected that block. After 88 rejected blocks, the next test barely passed. Twice the peak was 1.62109 against 1.71143 at eight ticks.

The block of requests ran from 2,828 through 2,859. A 2.56836 jump at tick 2,833 was outside the one-tick measurements, which covered 2,836–2,859. The three clip boundaries in that range changed the frame by just 0.81055, 0.81055 and 0.63477. One block with small changes at the joins was enough to spend the slot.

The resulting Chunks path proposed 1,238 motion writes, of which 1,184 would become permanent under delayed confirmation. Ordered would confirm 3,968 and Random zero. All three also proposed 11 mixed writes to E that would roll back.

## Verification and limits

The checker verified the archived inputs and reproduced all mean-based decisions before independently checking the peak rule and hypothetical writes. All 159 tests passed. No weight training or new forecast scoring occurred. The closed exam stayed sealed.

This repair used known recordings with overlapping histories. The 89 Chunks tests are opportunities along one path. We have no estimate of rejection rates on new recordings or on genuine abrupt motion.

From this directory with the project environments and archives vm-00222, vm-00241, vm-00300, vm-00332, vm-00355 and vm-00356, run

```sh
export OUT="$(mktemp -d)"
make test run CARD=1
```

The comparison runs on CPU.

A clean export of `exp/vm-00358` matched the source manifest and passed 159 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Require two consecutive qualifying blocks before the distance exception can spend a slot.
