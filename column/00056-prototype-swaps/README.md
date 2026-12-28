# c/00056 · What changed when a correct prediction was lost?

**Complete · 2026-12-28** · Source `c/00056` (`aebbd739`) · [Plan](../tasks/00047-prototype-swaps.md) · [Code](../dev/prototype_swaps.py) · [Cells](../dev/cell_curiosity.py) · [Reproduce](Makefile)

**Changing the label votes alone broke 515 of the 607 previously
correct decisions. Changing which prototypes won broke 51.**
But reverting all votes to their earlier values also removed 1,360
of the 1,652 newly correct pairs in that run. Try correcting selective
practice before locking the cells.

[Explore each pattern](/home/user/data/research/column/exp_00056/001_swaps/comparison.html) · [All counts and scores](/home/user/data/research/column/exp_00056/001_swaps/summary.json) · [Independent check](../dev/verify_prototype_swaps.py)

## A frozen intervention

In [C55](../00055-random-exploration/README.md) two groups of four
competitive cells predicted a pair of noisy patterns. Each cell picks
the closest of eight prototypes. The distribution of labels stored
at that prototype supplies its vote. Average the four votes within
a group and multiply the groups’ probabilities to predict the pair.
After 16 random questions, Warmup asked for 48 scenes where cells
disagreed. On seed 42, left pattern 1 fell from 1,062 correct to
455 of the same 1,071 test cases.

Use the locations and counts saved after 16 and 64 steps, crossed
within a cell by prototype index. The two intact snapshots must
reproduce C55. The hybrids each change one part of the early
snapshot. There is no retraining. We used the same 4,096 held-out
scenes in each seed and evaluated every policy and local pattern.

| Changed since step 16 | Locations | Votes | Correct on left 1 | Losses | Gains | Brier |
|---|---:|---:|---:|---:|---:|---:|
| Neither | 16 | 16 | 1,062 | 0 | 0 | 0.49548 |
| Votes | 16 | 64 | 352 | 710 | 0 | 0.70924 |
| Locations | 64 | 16 | 1,010 | 56 | 4 | 0.56943 |
| Both | 64 | 64 | 455 | 607 | 0 | 0.68230 |

None of these predictions had a tie for first place. The hybrid
with later votes lost more cases than the intact final model.
To explain the observed regression, restrict attention to the
607 cases that were correct at 16 and wrong at 64.

| Which changes sufficed to flip the answer? | Cases |
|---|---:|
| Votes alone, locations alone did no harm | 467 |
| Locations alone, votes alone did no harm | 3 |
| Either one on its own | 48 |
| Only the combination | 89 |

The 48 count toward both isolated totals. Votes cleared the
planned majority and exceeded the other change. In 161 losses
all four winners were identical at both endpoints.

This striking example was selected in C55. On the other local
patterns and policies on seed 42, changed votes sufficed in 167
of 299 losses and locations in 111. On seed 43 it was 65 of 199
and 60 respectively. Neither cleared half on seed 43. These
counts reuse scenes across policies. There is no general verdict
that votes dominate forgetting.

## What would a global rollback cost?

The entries are joint Brier and correct pairs out of 4,096.
Lower Brier is better. The last column gives how many of the
pairs newly correct at 64 remained correct after reverting votes
to step 16 while keeping the final locations.

| Seed | Policy | Initial | Change votes | Change locations | Both | Gains kept with old votes |
|---|---|---|---|---|---|---|
| 42 | Random | 0.82051 (2028) | 0.66942 (2543) | 0.79836 (2164) | 0.55298 (3631) | 293 / 1674 |
| 42 | Shared | 0.87330 (802) | 0.76781 (1832) | 0.86424 (714) | 0.71168 (2239) | 74 / 1452 |
| 42 | Warmup | 0.82051 (2028) | 0.70404 (2414) | 0.82054 (2176) | 0.63543 (3078) | 292 / 1652 |
| 42 | Periodic | 0.82972 (1757) | 0.68639 (3237) | 0.82034 (2183) | 0.58962 (3682) | 622 / 2000 |
| 43 | Random | 0.76968 (2638) | 0.59794 (3153) | 0.74060 (2991) | 0.38773 (3941) | 392 / 1355 |
| 43 | Shared | 0.81426 (1668) | 0.68495 (2555) | 0.81529 (1334) | 0.50944 (3943) | 198 / 2306 |
| 43 | Warmup | 0.76968 (2638) | 0.60650 (3548) | 0.75315 (2918) | 0.45829 (4034) | 367 / 1424 |
| 43 | Periodic | 0.77508 (2519) | 0.61207 (3124) | 0.76557 (2854) | 0.45035 (3981) | 444 / 1521 |

In all eight cases the intact final model had lower joint Brier
and more correct pairs than either hybrid. For Warmup on seed 42
changing just the votes kept 1,097 of the 1,652 gains, compared
with 292 for changing just the locations. The latter hybrid had
439 ties for first place. Even crediting every tie as an extra
retained gain gives an upper bound of 731, less than half of
1,652. Keeping the earlier votes everywhere carries a real cost.

## Limits and next test

A prototype may have changed meaning as it moved. Old counts can
be misleading at its new location. The swaps reveal which changes
suffice to flip frozen predictions. During live learning a change
to the votes could also change which example the cells ask for next.

**Next proposal.** Warmup on seed 42 gave the four left labels
19, 8, 24 and 13 answers even though they were equally likely in
the world. Test a correction for uneven label exposure on the
same saved predictions first. Keep each prototype's total evidence
fixed, leave unused prototypes uniform and compare every pattern
with the original readout and random practice.

## Reproduction

From this directory run `make test verify` or use
`make run verify OUT=/tmp/c56-fresh` with a new path. Set `CONTROL`
to the [C55 data directory](/home/user/data/research/column/exp_00055/001_exploration/) if moved.
Use the column Python 3.12.3 environment, PyTorch 2.10.0 on CPU,
one thread. The closed exam stayed sealed.

- [Tests](/home/user/data/research/column/exp_00056/test.log) cover the four ways to lose a decision, retained gains, ties and decision thresholds.
- The [run and independent reconstruction](/home/user/data/research/column/exp_00056/run.log) checked the three C55 input hashes, all 16 intact cases, 16 swaps, 64 local partitions and eight joint partitions.
- A [clean rerun](/home/user/data/research/column/exp_00056/repeat.log) reproduced the JSON, [viewer](../dev/prototype_page.py) and manifest byte for byte. [Browser checks](/home/user/data/research/column/exp_00056/browser.log) compared all 72 settings to the archive at four widths.
