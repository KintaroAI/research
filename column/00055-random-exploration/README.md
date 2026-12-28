# c/00055 · Is early or recurring random exploration more useful?

**Complete · 2026-12-27** · Source `c/00055` (`30f718ba`) · [Plan](../tasks/00046-random-exploration.md) · [Experiment](../dev/random_exploration.py) · [Network](../dev/cell_curiosity.py) · [Reproduce](Makefile)

**Spread the random choices across practice if the cells also use
disagreement.** After 64 steps, one random choice every four steps
beat 16 random choices at the beginning on both seeds by joint Brier.
Random practice throughout still gave the best probability forecasts.
Periodic picked more correct pairs than Random on both seeds.

[Interactive comparison](/home/user/data/research/column/exp_00055/001_exploration/comparison.html) · [Scores](/home/user/data/research/column/exp_00055/001_exploration/summary.json) · [Per-pattern results](/home/user/data/research/column/exp_00055/001_exploration/coverage.json) · [Decisions and frozen states](/home/user/data/research/column/exp_00055/001_exploration/evidence.json)

## What we changed

[C54](../00054-cell-curiosity/README.md) showed how four cells
can agree because all are ignorant. A selector that sought
disagreement almost entirely skipped one common pattern. We
changed when the selector ignores disagreement. Both mixed
schedules spend 16 steps on random practice and 48 on guidance.

| Policy | Steps using the first scene in a fresh random batch | Remaining steps |
|---|---|---|
| Random | All 64 | None |
| Shared | None | Highest shared disagreement |
| Warmup | 1 through 16 | Highest shared disagreement |
| Periodic | 4, 8, …, 64 | Highest shared disagreement |

Each seed reuses C54's initial weights and 64 batches of eight
scenes. Each scene has two fields. Each field contains one of
four equally likely eight-dimensional patterns with independent
Gaussian noise of standard deviation 0.2 per coordinate. Each
group of four [competitive cells](../dev/column.py) sees a
single field. Each cell predicts from the normalized label counts
of its closest prototype out of eight. Counts start at one per
class. The group averages those predictions.

Each group scores each scene by summing the variance across cells
for each of the four class probabilities. Shared maximizes the
mean of the groups' scores. Earliest ties win. Both groups use the
same scene, selected before any feedback. Each receives only its own
label and updates its prototypes and counts under C54's learning
rule. Every policy uses 64 requests, 128 local labels and 512 cell
updates per seed. No replay. The evaluator alone used unselected
labels to count opportunities after training.

## Probability forecasts and top choices

We froze the cells for each evaluation on the same 4,096 held-out
scenes per seed, drawn from the same pattern centers. The joint
forecast multiplies the two groups' probabilities. Brier measures
the mean sum of squared errors over the 16 possible pairs. Lower
is better. At step 0 all forecasts were uniform with Brier 0.93750.
Accuracy requires both choices to be right.

| Seed | Policy | Brier 8 | 16 | 32 | 56 | 64 | Accuracy 64 |
|---|---|---:|---:|---:|---:|---:|---:|
| 42 | Random | 0.87972 | 0.82051 | 0.71131 | 0.59138 | **0.55298** | 88.65% |
| 42 | Shared | 0.89825 | 0.87330 | 0.79192 | 0.74339 | 0.71168 | 54.66% |
| 42 | Warmup | 0.87972 | 0.82051 | 0.72096 | 0.65775 | 0.63543 | 75.15% |
| 42 | Periodic | 0.88051 | 0.82972 | 0.73993 | 0.62993 | 0.58962 | **89.89%** |
| 43 | Random | 0.83385 | 0.76968 | 0.62427 | 0.45437 | **0.38773** | 96.22% |
| 43 | Shared | 0.86766 | 0.81426 | 0.69895 | 0.54702 | 0.50944 | 96.26% |
| 43 | Warmup | 0.83385 | 0.76968 | 0.63659 | 0.49896 | 0.45829 | **98.49%** |
| 43 | Periodic | 0.85650 | 0.77508 | 0.66320 | 0.50290 | 0.45035 | 97.19% |

The planned decision required a strict improvement on both seeds
at 64. Both mixtures beat Shared. Periodic reduced Brier relative
to Warmup by 0.04581 and 0.00794. It trailed Random by 0.03663
and 0.06263. Warmup led Periodic at step 32 when it had already
spent twice as many random choices. Only step 64 matches the two
full exploration budgets.

**Why can accuracy and Brier rank the methods differently?** In a
[post hoc check](../dev/exploration_audit.py), Periodic got 51
and 40 more pairs right than Random. On the 3,350 scenes where
both were right on seed 42, Random assigned the true pair 32.77%
probability on average and Periodic assigned it 29.58%. On the
3,853 such scenes on seed 43 the figures were 43.28% and 37.96%.
Random also had lower Brier on these subsets. A correct first choice
can still leave most of the probability on other pairs.

### Where did the practice go?

On scheduled random steps we counted an override when the first
scene differed from the shared favorite in that same run. Every
score tied on the first step. Slashes
in the local scores separate left and right groups at step 64.

| Seed | Policy | Overrides / random steps | Local Brier | Local accuracy |
|---|---|---:|---|---|
| 42 | Random | 56 / 64 | 0.41115 / 0.17314 | 89.89% / 98.68% |
| 42 | Shared | 0 / 0 | 0.48140 / 0.40902 | 75.07% / 73.12% |
| 42 | Warmup | 13 / 16 | 0.50105 / 0.21184 | 75.81% / 99.07% |
| 42 | Periodic | 13 / 16 | 0.40799 / 0.23855 | 91.38% / 98.39% |
| 43 | Random | 53 / 64 | 0.23939 / 0.12646 | 96.68% / 99.51% |
| 43 | Shared | 0 / 0 | 0.35660 / 0.16403 | 96.61% / 99.66% |
| 43 | Warmup | 14 / 16 | 0.27702 / 0.17475 | 98.63% / 99.85% |
| 43 | Periodic | 15 / 16 | 0.26145 / 0.18225 | 97.88% / 99.32% |

We tracked every least practiced pattern from C54 Shared, including
ties. Each entry gives **random + guided examples / frozen errors**
at 64. The test column gives the denominator for those errors.
Pattern numbers are local to each seed and side.

| Seed and pattern | Test | Random | Shared | Warmup | Periodic |
|---|---:|---:|---:|---:|---:|
| 42 left 3 | 1,088 | 17+0 / 194 | 0+9 / 931 | 3+10 / 221 | 6+6 / 95 |
| 42 right 0 | 994 | 22+0 / 1 | 0+1 / 991 | 5+6 / 4 | 5+8 / 2 |
| 43 left 0 | 1,032 | 11+0 / 100 | 0+4 / 41 | 4+11 / 3 | 4+7 / 4 |
| 43 right 0 | 1,034 | 12+0 / 15 | 0+12 / 7 | 3+15 / 3 | 1+9 / 26 |
| 43 right 1 | 1,026 | 21+0 / 1 | 0+12 / 5 | 5+6 / 2 | 5+8 / 1 |

**Both schedules rescued the preselected failure.** Seed 42 right
pattern 0 was available in 61 batches. Shared recognized 3 of 994
cases after one example. Warmup recognized 990 after 11 examples
and Periodic recognized 992 after 13. Both schedules picked up five
examples on random steps. Some other patterns suffered. On seed 43
right pattern 0, Periodic raised errors from 7 under Shared to 26.

### Did either schedule introduce a new blind spot?

Here the minimum is recomputed for each policy. Entries give
**pattern ID, practice count, correct / tested**. The last column
shows the worst accuracy across all four patterns on each side,
including patterns outside the minimum. Every pattern got some
practice and at least one correct prediction.

| Seed | Policy | Left minimum | Right minimum | Worst left / right |
|---|---|---|---|---|
| 42 | Random | 0, 15, 921/984 | 1, 11, 998/1025 | 82.17% / 97.37% |
| 42 | Shared | 3, 9, 157/1088 | 0, 1, 3/994 | 14.43% / 0.30% |
| 42 | Warmup | 1, 8, 455/1071 | 0, 11, 990/994 | 42.48% / 98.39% |
| 42 | Periodic | 1, 10, 1009/1071 | 0, 13, 992/994 | 80.48% / 94.42% |
| 43 | Random | 0, 11, 932/1032 | 2, 10, 981/985 | 90.31% / 98.55% |
| 43 | Shared | 0, 4, 991/1032 | 0, 12, 1027/1034 and 1, 12, 1021/1026 | 93.59% / 99.32% |
| 43 | Warmup | 2, 12, 1006/1013 | 1, 11, 1024/1026 | 97.67% / 99.71% |
| 43 | Periodic | 0, 11, 1028/1032 | 0, 10, 1008/1034 | 93.54% / 97.49% |

**Warmup’s recognition of one pattern fell from 1,062 to 455 of
1,071.** We noticed seed 42 left pattern 1 after reviewing the
results. Compare the same test scenes at each checkpoint.

| Policy and measure | Step 8 | 16 | 32 | 56 | 64 |
|---|---:|---:|---:|---:|---:|
| Warmup examples so far | 2 | 5 | 6 | 7 | 8 |
| Warmup correct | 802 | 1,062 | 730 | 358 | 455 |
| Periodic examples so far | 2 | 3 | 6 | 8 | 10 |
| Periodic correct | 856 | 1,003 | 968 | 956 | 1,009 |

From 16 to 64, Warmup lost 607 previously correct cases and
recovered none. On 161 of the losses all four winning prototype
IDs were identical at both checkpoints. The label votes changed
enough to flip those decisions. On the other 446 at least one
winner changed, so both the assignments and the votes may matter.
Periodic lost 43 and recovered 49. The [matched-scene audit](/home/user/data/research/column/exp_00055/inspect.log)
includes every pattern and both seeds.

## Decision and limits

Keep Random as the probability baseline. Use Periodic as the
selective comparator. Its accuracy gain warrants a separate test
on fresh seeds if choosing a single action becomes the goal.
These two seeds reuse C54's examples. The held-out scenes are
repeated measurements of the same learners. Group membership and
the joint decoder were fixed. This test shows loss within a single
task and cannot establish continual retention across tasks.

**Next proposal.** Cross the saved prototype locations at 16 and
64 with the label counts at 16 and 64. Score all four combinations
on identical scenes, including both intact snapshots as controls.
Compare lost and recovered cases by pattern under all four policies.
Mixing counts and locations can itself create mismatches, so use
this to diagnose where predictions change before trying to freeze
any part of the learner.

## Reproduction and checks

Use the column environment with Python 3.12.3 and PyTorch 2.10.0,
one CPU thread. The runner and verifier check the pinned C54
[control files](/home/user/data/research/column/exp_00054/001_cells/).
From this directory run `make test verify inspect` against the archive
or `make run verify inspect OUT=/tmp/c55-fresh` with a new path.
Set `CONTROL` to point to the C54 files elsewhere if needed.

- The [12 tests](/home/user/data/research/column/exp_00055/test.log) cover the network, schedules, ties, missing classes, costs and frozen scores.
- Both control trajectories, states and scores matched C54 exactly. Warmup matched Random through step 16 and Periodic matched Shared through step 3. The [run log](/home/user/data/research/column/exp_00055/run.log) records all five planned comparisons.
- The [independent verifier](../dev/verify_random_exploration.py) [reconstructed](/home/user/data/research/column/exp_00055/verify.log) 512 decisions, 4,096 cell updates, 48 frozen evaluations and 384 per-pattern records. A [clean repeat](/home/user/data/research/column/exp_00055/repeat.log) matched all three JSON files byte for byte. The closed exam stayed sealed.
- A [full reproduction](/home/user/data/research/column/exp_00055/final-reproduction.log) matched all five files including the [viewer](../dev/exploration_view.py) and checksums. [Offline browser tests](/home/user/data/research/column/exp_00055/browser.log) covered both seeds, every step, checkpoint and pattern at 14 widths.
