# c/00040 · Does the placement of group boundaries matter?

**Complete · 2026-12-27** · Source `c/00040` (`28d9e031`) · [Plan](../tasks/00031-group-boundaries.md) · [Learner](../dev/group_boundaries.py) · [Reproduce](Makefile)

**The original boundaries helped the learner recover operations sooner.**
After 256 trials per cue, the original grouping solved 12 of 12 cue cases
across two seeds, versus 7 with shuffled group lengths. At 640 both solved
all 12. Both finished with 4,608/4,608 correct transfers, ahead of
2,688/4,608 for individual moves. The planned final advantage for the
original grouping failed on both seeds.

The shuffle left 37.8% of hidden operations intact as windows of the
correct length. Those trials account for nearly all the correlation
between the winning operation and success. Arbitrary grouping remains
an open question.

[Interactive comparison](/home/user/data/research/column/exp_00040/001_boundaries/comparison.html) · [Scores and costs](/home/user/data/research/column/exp_00040/001_boundaries/summary.json) · [Evidence](/home/user/data/research/column/exp_00040/001_boundaries/evidence.json) · [Contributions by cue](/home/user/data/research/column/exp_00040/credit.log)

Try **seed 0, cue 5, trial 5**. The last two original groups are AB
and BA. Together they turn the tile halfway around. The shuffled
grouping puts the start of that same movement inside a group. Both
histories receive the same success bit. Only one can count the exact
four moves as a two-group window on this trial.

## What changed

[C39](../00039-recursive-actions/README.md) let a learner use four
operations discovered by [C37](../00037-uneven-exploration/README.md)
as actions. They are sequences of A, a clockwise quarter turn, and B,
a left-right reflection on a 6×6 tile. To generate a success bit, the
simulator secretly replaced two or three consecutive actions by a target
effect. If the marked pixel still produced the same button, the bit was
one. The six anonymous cues cross two lengths with three effects
(A, B and the half turn AA). Only AA was absent from both original action
sets.

C40 scored C39's exact histories again, starting with empty counts.
All arms used the same success bits, primitive moves, order and frozen
skills. The six cues share 1,280 paths per seed. The scorer only receives
the presented path, its executable maps and the bit for that cue.
The hidden span and target are available only for evaluation.

- **Aligned** retains the six original actions.
- **Recut** randomly permutes the six lengths within each trial, then
  cuts the same sequence of primitive moves at those offsets. The draw
  is independent of the bit and shared across cues. Identical draws are
  allowed. Any new piece compiles from the frozen A and B maps.
- **Flat** sees all 12–18 primitive moves with the boundaries removed.

The learner counts contiguous windows, including overlaps, pooling
sequences with identical pixel permutations and equal numbers of calls.
It ranks by Pearson correlation of each count with success across trials,
including absences. Ties favor shorter sequences, then alphabetical order.
The displayed spelling represents an equivalence class.

## Acquisition

Correct effects out of six are shown for seed 0 / seed 1. Recut's last
column also requires the original number of calls. That count can agree
even when the cuts differ. Aligned's two measures always agreed.

| Trials per cue | Aligned | Recut | Flat | Recut effect and length |
|---:|---:|---:|---:|---:|
| 64 | 6 / 5 | 2 / 4 | 1 / 4 | 1 / 3 |
| 256 | 6 / 6 | 4 / 3 | 4 / 4 | 4 / 3 |
| 640 | 6 / 6 | 6 / 6 | 3 / 4 | 6 / 6 |
| 1,280 | 6 / 6 | 6 / 6 | 4 / 3 | 6 / 6 |

Both grouped arms had unique winners by score at every checkpoint.
Recut created single calls for all three targets, including 1,364 and
1,368 occurrences of AA in the two seeds. Its only single-call selections
were three misses on seed 1 at 256. All final choices correctly used
two or three calls. The two-call half turn illustrates why spelling alone
is misleading. Recut selected the class represented by AA followed by BB,
a half turn followed by two cancelling reflections. Flat tied BB with ABB
on both seeds at the end. Neither implements the half turn.

## Frozen reuse

Freeze each final winner g as one map. Test it alone before the reader C,
then before u or after w, two earlier learned actions. The two longer
contexts, guC and wgC, determine transfer. C39's 192 return tiles per
seed recur across all arms and cues. One correct cue produces 384
correct transfers. There are only 12 cue cases and 384 distinct tiles.

| History | Seed 0 / 2,304 | Seed 1 / 2,304 | Both / 4,608 | Half turns / 1,536 |
|---|---:|---:|---:|---:|
| Aligned | 2,304 | 2,304 | 4,608 | 1,536 |
| Recut | 2,304 | 2,304 | 4,608 | 1,536 |
| Flat | 1,536 | 1,152 | 2,688 | 768 |

Recut beat Flat by at least a full cue on each seed, both overall and
on half turns alone. Aligned tied Recut on both tests. Both grouped
arms also solved 2,304/2,304 isolated answers and all 6,912 intermediate
grids. Replacing the first internal step's output with the next tile's
output redirected all 6,912 answers to the donor in each grouped arm.

## How much alignment survived?

Count cuts by absolute offset in the primitive moves. A span survives if
both ends still coincide with cuts, including the edges. The stricter
test also requires the same number of calls between those endpoints.

| Measurement | Seed 0 | Seed 1 | Combined |
|---|---:|---:|---:|
| Interior cuts lost | 3,074 | 3,020 | 6,094 / 12,800 |
| Paths with no changed cuts | 126 | 138 | 264 / 2,560 |
| Hidden spans retaining both ends | 2,847 | 3,030 | 5,877 / 15,360 |
| Also retaining call count | 2,805 | 3,002 | 5,807 / 15,360 |
| Successful trials retaining both ends and count | 382 | 393 | 775 / 2,070 |

**Post hoc score check.** For each final Recut winner, the
[diagnostic](../dev/boundary_credit.py) split the existing Pearson score
by whether the hidden span retained both endpoints and call count. It
used the same global means and denominator for both parts. Each trial
contributes its centered occurrence count times its centered success bit,
divided by the common normalization. The two parts sum to the recorded
score for each cue.

Averaged equally across the 12 cases, preserved spans contributed **+0.1943**
and the remaining trials **−0.0051**, giving **+0.1893** overall. The
preserved part was larger in all 12 cases. This is an accounting of the
winning scores after selection. It cannot establish what would win after
removing those alignments or changing the data.

## Costs and limits

| Per cue, seed 0 / seed 1 | Aligned | Recut | Flat |
|---|---:|---:|---:|
| Observed token types | 4 / 4 | 11 / 11 | 2 / 2 |
| Windows | 26,880 / 26,880 | 26,880 / 26,880 | 155,205 / 153,378 |
| Cached spellings | 2,385 / 2,388 | 6,505 / 6,531 | 6,747 / 6,747 |
| Score records | 44 / 44 | 48 / 48 | 70 / 70 |

The two grouped conditions match window counts. Their vocabularies and
storage differ. After compilation, each transfer uses two tile maps and
one readout. The two existing streams cover only three effects with
exact transformations. Conclusions about learned boundaries are limited
to this noiseless setup.

**Next proposal.** Shift all five interior cuts together by one primitive
step left or right. Original groups are at least two steps long, so this
breaks every internal alignment while keeping six calls and 21 windows.
The two end pieces can now be one to four steps long. Track changes in
available actions, storage and early recovery alongside final transfer.

## Verification

Use `make test verify` in this directory with the archived results or
`make run verify OUT=/tmp/c40-fresh` with a fresh destination and C39's
original archive. CPU Python 3.12.3 and NumPy 2.4.2. Six focused tests
passed. The [independent audit](../dev/verify_group_boundaries.py)
reconstructed the draws, individual actions, 15,360 bits, 144 checkpoint
choices, alignment counts, maps, answers and interventions from geometry
and exact correlation rankings. Aligned and Flat reproduced C39's choices
and predictions. A fresh run reproduced every file byte for byte.
Chromium checked 144 viewer states at each of three widths. The closed
exam stayed sealed.
