# c/00037 · Discovering groups without balanced practice

**Complete · 2026-12-27** · Source `c/00037` (`69bae185`) · [Plan](../tasks/00028-uneven-exploration.md) · [Learner](../dev/uneven_exploration.py) · [Reproduce](Makefile)

**Random practice preserved discovery.** Pooling action sequences with
identical effects recovered all four operations on both seeds by 256 trials
per cue. Pooled got 3,072/3,072 final transfer answers right and Separate
got 2,688. **Both planned tests for a pooling advantage failed.** Separate
caught up on both seeds at 640 and tied on seed 0 at the end. One cue on
seed 1 accounted for the entire final difference.

[Inspect the missed cue and swap outputs](/home/user/data/research/column/exp_00037/001_uneven/comparison.html) · [Scores and coverage](/home/user/data/research/column/exp_00037/001_uneven/summary.json) · [Paths, outcomes and decisions](/home/user/data/research/column/exp_00037/001_uneven/evidence.json)

The viewer opens on seed **1**, cue **w**, with **Separate** selected.
At 640 trials AAA just beat AAAA by correlation (0.4245 vs 0.4232).
At 1,280 AAAA won 0.3809 to 0.3722. Four quarter turns leave the tile
unchanged. Switch to **Pooled** to see how AAA and BAB, both a quarter
turn counterclockwise, won together at every checkpoint on this cue.

## What changed

[C36](../00036-discover-groups/README.md) tried all 64 six-action paths
with every hidden placement equally often per path. Here we drew both
paths and placements uniformly **with replacement**. The four cues shared
paths within each seed and drew placements independently. We kept C36's
tile order, buttons, cue assignments and frozen [C33](../00033-frozen-tiles/README.md)
links. A rotates a 6×6 tile clockwise by 90°, B mirrors it left to right
and C reads the marked pixel as a button. Seed 0 used u → AAB, v → AB,
w → AAA and q → BA. Seed 1 exchanged v and q.

The explorer executes its six actions followed by C. The simulator replaces
a hidden stretch of those actions with the cue's operation of equal length
and checks whether the final button stays the same. Only the cue, path
and success bit reach the learner. Successes ranged from 293 to 344 per
1,280 trials, compared with exactly 320 for every cue in C36.

Each path supplies 21 contiguous windows, counting overlaps. Score the
correlation between each candidate's occurrence count and success over
all trials so far, including absences. Zero variance scores zero. Ties
favor shorter sequences, then alphabetical order.

- **Pooled** combines counts for equal lengths with identical source
  indices at all 36 output pixels. **Separate** scores each string alone.
- **Pairs** uses just the five two-action windows. **Shuffled** pools
  after permuting success bits offline within each cue.
- **Constant** always uses AB. **Given** gets the intended operation.

## Recovery and coverage

Each cell counts correct effects **and lengths** out of four for seed 0 /
seed 1. All pooled winners were unique. To replicate C36's early lead,
Pooled had to beat Separate on each seed at both 256 and 640. The large
difference here at 64 was outside that decision rule.

| Trials per cue | Pooled | Separate | Pairs | Shuffled |
|---|---:|---:|---:|---:|
| 64 | 4 / 3 | 2 / 0 | 2 / 2 | 0 / 0 |
| 256 | 4 / 4 | 4 / 3 | 2 / 2 | 0 / 0 |
| 640 | 4 / 4 | 4 / 4 | 2 / 2 | 0 / 1 |
| 1,280 | 4 / 4 | 4 / 3 | 2 / 2 | 0 / 1 |

Counting effect alone adds one Shuffled match on seed 1 at both 256 and
640. Requiring exact spelling removes one Separate match at 64 on seed 0,
where BAA did the same job as AAB. All other counts agree with the table.

Each seed has 1,152 possible combinations of cue, path and hidden start.
Triples have four possible starts and pairs have five. Ranges include
unseen paths. The last column counts distinct combinations across four cues.

| Trials per cue | Paths of 64, seeds 0 / 1 | Visits per path, seeds 0 / 1 | Combinations, seeds 0 / 1 |
|---|---:|---:|---:|
| 64 | 42 / 44 | 0–4 / 0–3 | 235 / 226 |
| 256 | 63 / 63 | 0–10 / 0–8 | 687 / 688 |
| 640 | 64 / 64 | 3–19 / 3–19 | 1,023 / 1,020 |
| 1,280 | 64 / 64 | 8–30 / 11–30 | 1,132 / 1,137 |

Pooled recovered everything with 1,375/2,304 combinations observed
(59.7%). Coverage eventually reached 2,269/2,304 (98.5%). Uniform sampling
still favors the pooled count. The actions are invertible and the mark
distinguishes all eight symmetries. For a given path the probability of
success equals the fraction of placements with the intended effect.
Only the finite sample departs from that exact relationship.

## Frozen transfer

Compile the final winner g into one map per cue. Test gC alone and reuse
it before a rotation (gAC) and after a reflection (BgC). The table combines
the two longer contexts. All conditions reuse the same 192 open test tiles
per seed from C36. The 3,072 answers cover 384 distinct tiles.

| Rule | Seed 0 / 1,536 | Seed 1 / 1,536 | Both / 3,072 |
|---|---:|---:|---:|
| Pooled | 1,536 | 1,536 | 3,072 |
| Separate | 1,536 | 1,152 | 2,688 |
| Pairs | 768 | 768 | 1,536 |
| Shuffled | 0 | 384 | 384 |
| Constant | 384 | 384 | 768 |
| Given | 1,536 | 1,536 | 3,072 |

Pooled also got all 1,536 isolated answers and all 4,608 intermediate
tiles right. Replacing g's output with the next tile's output produced the
expected donor answer 4,608/4,608 times. It beat Pairs, Shuffled and
Constant on each seed, passing the planned recovery test.

## Cost, limits and reproduction

Per seed the shared explorer used 5,120 trials of seven calls. Each
unrestricted method counted 107,520 windows and Pairs counted 25,600.
Pooled scored 22 candidates per cue, Separate 126 and Pairs four.
Pooled still cached the maps for all 126 spellings. Deployed calls were
identical across methods. This leaves open whether a learner can discover
the same groups with only a few stored candidates. Two nearly exhaustive
streams with exact links tell us little about biased exploration, noisy
feedback or approximate equivalence.

From this directory run `make test verify` on the archive or
`make run verify OUT=/tmp/c37-fresh` with a fresh path and the original
C36 archive. CPU Python 3.12.3 and NumPy 2.4.2. Seven unit tests passed.
The [independent audit](../dev/verify_uneven.py) reconstructed the random
draws, all 10,240 bits, 128 checkpoint selections, coverage and frozen
answers including swaps, using geometry and exact fractions for ranking.
A fresh run reproduced every file byte for byte. Chromium checked 288
viewer settings at each of three widths. The closed exam remained sealed.
