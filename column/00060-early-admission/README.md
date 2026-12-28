# c/00060 · Can four slots discover the useful operations sooner?

**Complete · 2026-12-28** · Source `c/00060` (`b15ef5a5`) · [Plan](../tasks/00051-early-admission.md) · [Experiment](../dev/early_admission.py) · [Learner](../dev/limited_memory.py) · [Reproduce](Makefile)

**Offering slots twice as often cut the mean wait for a useful
operation from 232 trials to 121.** Only one of four streams
showed the planned gain in correct choices and transfer at 256.
By 640 Early held all 16 targets across streams but selected
only 14, tying Merit. Keep the original interval as the reference.

[Inspect votes and slots](/home/user/data/research/column/exp_00060/001_admission/comparison.html) · [Results by cue](/home/user/data/research/column/exp_00060/001_admission/summary.json) · [Trial records and final answers](/home/user/data/research/column/exp_00060/001_admission/evidence.json)

## Same 39 replacements, sooner

In [C38](../00038-limited-memory/README.md), each cue denotes
a short operation on a marked tile. A rotates clockwise by 90°,
B reflects left to right and C reads the mark as a button. Each
trial gives the learner a six-action A/B path, its cue and a
success bit. The bit reports whether replacing a hidden stretch
of the path with the intended operation preserved the final button.

Group the path's 21 overlapping windows by length and exact pixel
permutation. Four candidates per cue compete by Pearson correlation
of their occurrence count with success since admission. Absences
count as zeros. On a replacement trial the first absent window in
a shuffled order enters before the outcome arrives. Evicted scores
are forgotten. Every limited bank starts with the same four slots
within a seed.

- **Merit** replaces the weakest on trials 33, 65, …, 1,249.
  **Early** does so on 17, 33, …, 625. After that all four keep learning.
- **Clock** and **Early clock** cycle through slots at the matching
  intervals. **Full** keeps all 22 and counts absences before admission.

Seeds 0 and 1 replay C38. Seeds 2 and 3 redraw paths, hidden starts
and shuffled window orders using [C37](../00037-uneven-exploration/README.md)
and C38 sampling. They reuse seeds 0 and 1's tiles, cues and frozen
links respectively. All methods share paths and bits within each seed.

## From first sight to first win

Wait sums trials before first admission across four cues. Entries
give **targets stored / targets selected** out of four at each
checkpoint. A target requires both the correct length and effect.
Every winner at these four checkpoints was unique.

| Seed | Rule | Wait | 64 | 256 | 640 | 1,280 |
|---|---|---:|---|---|---|---|
| 0 | Merit | 1,632 | 0 / 0 | 2 / 2 | 3 / 3 | 4 / 4 |
| 0 | Early | 640 | 0 / 0 | 3 / 3 | 4 / 2 | 4 / 4 |
| 1 | Merit | 544 | 2 / 2 | 3 / 2 | 4 / 4 | 4 / 4 |
| 1 | Early | 464 | 2 / 2 | 3 / 2 | 4 / 4 | 4 / 4 |
| 2 | Merit | 1,376 | 1 / 1 | 2 / 2 | 3 / 3 | 4 / 4 |
| 2 | Early | 720 | 2 / 2 | 2 / 2 | 4 / 4 | 4 / 4 |
| 3 | Merit | 160 | 2 / 1 | 4 / 4 | 4 / 4 | 4 / 4 |
| 3 | Early | 112 | 3 / 1 | 4 / 4 | 4 / 4 | 4 / 4 |

All targets appeared within two trials. Early admitted six sooner
and ten at the same time as Merit. Five won sooner when sampled
every 16 trials. Seed 0's **v** first entered at 337 instead of
1,025. On seed 3 **q**, AB entered at 49, ranked last at 64 and
was evicted at 65. It reentered at 97 and first won at 112, the
same as Merit. This was Early's only target eviction.

### Two temporary losses without eviction

On seed 0, Early selected all four targets at 624. At 640,
two short histories outscored established candidates.

| Cue | Target | Trials scored | Correlation | Winner | Trials scored | Correlation | Target led again |
|---|---|---:|---:|---|---:|---:|---:|
| u | AAB | 512 | 0.4855 | A | 16 | 0.5120 | 656 |
| q | BA | 560 | 0.3277 | B | 32 | 0.4041 | 672 |

Across all 1,280 sampled votes per policy, Early selected the
target 1,079 times and Merit 978. A previously winning target
lost the vote while remaining in memory 41 and 46 times
respectively. These samples share a history.

## Frozen transfer and cost

Compile each winner g and execute gC, gAC and BgC on 192 frozen
open tiles per stream. The two longer contexts give 1,536 transfer
answers per seed. The table aggregates four seeds out of 6,144 at
each checkpoint. Only 384 distinct probe tiles recur across tests.

| Rule | 64 | 256 | 640 | 1,280 | Target evictions | Slot checks |
|---|---:|---:|---:|---:|---:|---:|
| Merit | 1,536 | 3,840 | 5,376 | 6,144 | 0 | 1,548,947 |
| Early | 2,304 | 4,224 | 5,376 | 6,144 | 1 | 1,552,911 |
| Clock | 1,536 | 768 | 768 | 1,152 | 31 | 1,560,264 |
| Early clock | 1,920 | 1,152 | 1,152 | 768 | 39 | 1,551,688 |
| Full | 5,376 | 6,144 | 6,144 | 6,144 | 0 | 3,937,640 |

An incorrect length can still transfer. At 64 on seed 2, Early
chose AAAB for **q**. It has BA's effect, so the third correct
effect gave 1,152 transfer answers despite only two exact recoveries.
At 1,280 Merit, Early and Full each got all 3,072 isolated answers,
9,216 intermediate tiles and 9,216 donor swaps right. Early beat
Early clock on every seed. Clock never admitted seed 0's **v**.

Four packed slots use 188 bytes per cue against 1,034 for Full.
This excludes scratch space, frozen links and audit logs. Each
limited rule used 624 replacements across 16 cue banks. Every
policy scanned 430,080 windows and composed 1,146,880 action maps.

**Decision.** The strict speed criterion failed on both pairs of
seeds. Only seed 0 improved at 256, then lost 384 answers against
Merit at 640. Neither schedule closed Full's early lead. This
stationary test uses exact frozen skills and supplied boundaries.

**Next proposal.** On the saved slot histories, test whether
requiring 64 trials of evidence before a new candidate can win
reduces temporary losses. Keep admissions unchanged, count
delays to useful first wins and compare actual transfer.

## Reproduction and checks

Use CPU Python 3.12.3 with NumPy 2.4.2. Run `make test verify` here
or `make run verify OUT=/tmp/c60-fresh` with a new path. Set
`SOURCE` to [C37](/home/user/data/research/column/exp_00037/001_uneven/)
and `CONTROL` to [C38](/home/user/data/research/column/exp_00038/001_limited/)
if relocated. The closed exam stayed sealed.

- [Ten tests and run](/home/user/data/research/column/exp_00060/run.log) covered timing, state resets, costs and decisions. The extended learner also [reproduced C38](/home/user/data/research/column/exp_00060/c38-replay.log) byte for byte.
- A [separate recount](../dev/verify_early_admission.py) used geometry and exact rational rankings to [verify](/home/user/data/research/column/exp_00060/verify.log) 20,480 bits, 6,400 bank snapshots and 320 frozen tests. This was a self-review.
- A [clean repeat](/home/user/data/research/column/exp_00060/repeat.log) matched every file. [Browser checks](/home/user/data/research/column/exp_00060/browser.log) compared all embedded records with the archive and exercised 480 settings at each of five widths in the [offline viewer](../dev/admission_page.py).
