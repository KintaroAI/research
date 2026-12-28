# c/00057 · Can correcting for uneven practice save a learned pattern?

**Complete · 2026-12-28** · Source `c/00057` (`1c7156bc`) · [Plan](../tasks/00048-practice-frequency.md) · [Readout](../dev/practice_frequency.py) · [Cells](../dev/cell_curiosity.py) · [Reproduce](Makefile)

**Local frequency correction recovered 339 of 607 lost answers.**
It lowered joint Brier on both seeds for each of the four practice
policies. Only Shared also maintained or improved the number of
correct pairs on both seeds. Random still gave better probabilities
than Shared even after correcting Shared.

[Explore individual patterns and wrong assignments](/home/user/data/research/column/exp_00057/001_frequency/comparison.html) · [All scores](/home/user/data/research/column/exp_00057/001_frequency/summary.json) · [Run and verification log](/home/user/data/research/column/exp_00057/run.log)

## What a cell can know

[C56](../00056-prototype-swaps/README.md) found that changed votes
alone sufficed for most of a large regression in one pattern. Rolling
back those votes throughout the network cost most of its new gains.
In this task labels occur equally often in expectation, yet one group
got only eight examples of one label and 24 of another. A cell can
count how often each label appeared in its own practice.

Use [C55](../00055-random-exploration/README.md)'s two groups of four
cells. In each cell subtract the initial vote of one from every
prototype and label. Count each label's total observed examples
across the cell. Divide each observed count by one plus its label's
total. Scale each row back to its original observed mass, then
restore the priors. Empty rows and rows with only one observed
label stay unchanged. All queries, prototype locations, winner IDs,
and label feedback stay fixed. The cell needs four totals, available
from its existing counts. The test uses no new training.

Original uses the intact forecast after 64 steps. Adjusted uses this
correction after 64. The wrong-label control gives each label another
label's divisor. Use every permutation with no fixed points, nine
per group and 81 independent combinations for joint predictions.
Average the scores of the individual permutations. Both groups
always predict first and receive no test feedback.

## The selected failure

On seed 42 Warmup, the left group's label 1 had 1,062 correct at
step 16 and 455 at step 64 on the same 1,071 scenes. Adjusted
kept all 455, restored 339 earlier successes, and added four cases
that both endpoints missed. This gives **798/1,071** with no top
ties. Wrong assignments restored 37.44 on average, ranging from
zero to 312. The repair beat the mean and restored a strict majority
of the losses as planned.

With the same correction throughout the network, 1,574 of the
1,652 newly correct pairs survived, compared with 292 under C56's
rollback. Across all 4,096 pairs, 82 previously correct predictions
at step 64 became wrong, while the net change was +357.

## Did the network improve?

Brier scores all 16 joint probabilities, lower is better. Correct
pairs are out of 4,096 held-out scenes per seed. Gains kept uses
the pairs wrong at step 16 and right at step 64 before correction.
The last column shows the worst local class accuracy across both
groups, before and after correction.

| Seed | Practice | Original Brier | Adjusted | Wrong mean | Correct before → after | Gains kept | Worst class |
|---|---|---:|---:|---:|---|---|---|
| 42 | Random | 0.55298 | 0.55163 | 0.55533 | 3631 → 3616 | 1634 / 1674 | 82.17% → 78.68% |
| 42 | Shared | 0.71168 | 0.67749 | 0.76669 | 2239 → 3021 | 1392 / 1452 | 0.30% → 32.09% |
| 42 | Warmup | 0.63543 | 0.62344 | 0.65171 | 3078 → 3435 | 1574 / 1652 | 42.48% → 74.51% |
| 42 | Periodic | 0.58962 | 0.57724 | 0.60387 | 3682 → 3594 | 1840 / 2000 | 80.48% → 62.75% |
| 43 | Random | 0.38773 | 0.38180 | 0.39897 | 3941 → 4043 | 1355 / 1355 | 90.31% → 98.55% |
| 43 | Shared | 0.50944 | 0.48739 | 0.55133 | 3943 → 3996 | 2304 / 2306 | 93.59% → 93.20% |
| 43 | Warmup | 0.45829 | 0.44901 | 0.46591 | 4034 → 4029 | 1421 / 1424 | 97.67% → 96.60% |
| 43 | Periodic | 0.45035 | 0.44382 | 0.46033 | 3981 → 3974 | 1509 / 1521 | 93.54% → 92.66% |

Adjusted beat Original and the wrong-label mean on Brier in every
row, keeping a majority of gains. Only Shared passed the further
requirement of no reduction in correct pairs on either seed.
Warmup lost five on seed 43. Random lost 15 on seed 42. Periodic
lost 88 and seven, including a drop of nearly 18 percentage points
on its weakest class in seed 42. The combined criterion remains
inconclusive for these three policies. Do not advance live Warmup.

## What this leaves open

This is a readout test in a world with equally likely labels.
A rare label in a different world could deserve less probability.
Selection may also change which examples of a label get observed.
All controls reuse two seeds and the focal pattern was chosen
from a prior failure. The wrong assignments are related controls,
not independent replications.

**Next proposal.** Use the corrected votes to guide Shared practice
on fresh streams. Compare with applying the same correction only
at test time. Keep random practice and score both readouts for
each learned state. Check whether better coverage and predictions
survive when the intervention changes the questions themselves.

## Checks

Use the column Python 3.12.3 environment with PyTorch 2.10.0 on
one CPU thread. From this folder run `make test verify` against the
archive or `make run verify OUT=/tmp/c57-fresh` with a new path.
Set `CONTROL` to the [C55 directory](/home/user/data/research/column/exp_00055/001_exploration/)
if needed. The closed exam stayed sealed.

- [Four tests](/home/user/data/research/column/exp_00057/test.log) check mass, priors, balance, direction, transition counts and decision limits.
- The [independent verifier](../dev/verify_practice_frequency.py) rebuilt the inputs, checked all intact endpoints and recomputed 664 joint and 704 local scores. A [clean repeat](/home/user/data/research/column/exp_00057/repeat.log) reproduced both outputs and checksums exactly.
- [Offline browser tests](/home/user/data/research/column/exp_00057/browser.log) checked all 72 selections against the archive at four widths, including every reordering in the [viewer](../dev/frequency_page.py).
