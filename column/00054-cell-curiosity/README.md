# c/00054 · Can disagreement guide practice in a network of learning cells?

**Complete · 2026-12-27** · Source `c/00054` (`fb7de54c`) · [Plan](../tasks/00045-cell-curiosity.md) · [Network](../dev/cell_curiosity.py) · [Cell](../dev/column.py) · [Reproduce](Makefile)

**Random practice beat both shared and independent curiosity on
forecast error at 32 and 64 updates on both seeds.** On seed 42,
right-hand pattern 0 appeared in 61 of 64 batches. Under Shared
the right group never selected it as its local favorite. It trained
on it once and recognized it in 3 of 994 test cases. Random practice
gave it 22 examples and it recognized 993 of 994.

[Explore the cells and decisions](/home/user/data/research/column/exp_00054/001_cells/comparison.html) · [Scores](/home/user/data/research/column/exp_00054/001_cells/summary.json) · [Choices and model states](/home/user/data/research/column/exp_00054/001_cells/evidence.json) · [Practice by pattern](/home/user/data/research/column/exp_00054/coverage.log)

## What changed

[C49](../00049-practice-selection/README.md) improved prediction by
asking where six fixed explanations disagreed. [C53](../00053-shared-questions/README.md)
let two learners jointly select questions by averaging their scores.
We tested whether disagreement also identifies useful examples
when the local representations themselves change during practice.

We used [C16's generator](../dev/benchmark_receptive.py) with two
fields. In each field a uniformly drawn hidden value from 0 to 3
selects one of four unit vectors in eight dimensions. Independent
Gaussian noise has standard deviation 0.2 per channel. The network
must identify the pair of values, one of 16 classes. We used the
generator's two feature labels and encoded the joint class as
four times the left value plus the right value.

### Two groups of four competitive cells

Each group sees only its own field. Every cell starts with eight
random unit prototypes. A prototype stores four local label counts
starting at one each. Its normalized counts predict the pattern.
For each input, a cell uses the prototype with the highest cosine
similarity. A group averages the four cells' predictions.

A step offers eight fresh scenes. For each scene, each group sums
the variance of its four forecasts over the four class probabilities.
Only these two vectors of eight scores reach the coordinator. Both
requests are fixed before either answer arrives. A group gets the
true local pattern for its chosen scene. All four cells update
locally. No unchosen label, other group's label or test answer
enters the learning rule. Unselected scenes are discarded.

Each cell uses the instantaneous [SoftWTACell](../dev/column.py)
update. The winner moves toward the normalized input at rate
0.2 divided by one plus eight times its usage. Below 0.5 similarity
a different least-used unit can take the update at rate 0.2.
We kept temperature 0.3 and usage decay 0.99. We chose a faster
learning rate than C16's 0.05 for this short pilot. The updated
prototype gets one additional label count. Old counts remain as
the prototype moves.

| Policy | Which scene gets feedback? |
|---|---|
| Random | The first scene of the random batch for both groups |
| Independent | The highest local disagreement for each group |
| Shared | The highest mean disagreement across groups for both |
| Late | Shared until step 56, then eight Independent steps |
| Spaced | Independent every eighth step, Shared otherwise |

Ties go to the earliest candidate. Each policy starts from identical
weights and sees the same batches within a seed. We used seeds 42
and 43 for both the NumPy data and PyTorch initialization. Every
policy evaluated all candidates, received 64 labels per group and
made 512 cell updates. Random computes scores only to match costs
and log the choices it ignores. Each batch is new, so a private
choice cannot remove a later shared option.

## Frozen network forecasts

We tested the same 4,096 unseen scenes per seed at each checkpoint
without updating any state. Their noisy fields are new draws from
the same centers. The joint forecast multiplies the left and right
group probabilities. Brier is the mean sum of squared errors over
all 16 classes. Lower is better. The uniform forecast at step zero
scored 0.93750 in all runs. Accuracy requires both top choices to
be correct. The final column counts distinct training scenes
requested across both groups.

| Seed | Policy | Brier 8 | 16 | 32 | 56 | 64 | Accuracy 64 | Requests |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 42 | Random | 0.87972 | 0.82051 | 0.71131 | 0.59138 | **0.55298** | 88.65% | 64 |
| 42 | Independent | 0.88236 | 0.86366 | 0.79138 | 0.73426 | 0.71139 | 65.65% | 119 |
| 42 | Shared | 0.89825 | 0.87330 | 0.79192 | 0.74339 | 0.71168 | 54.66% | 64 |
| 42 | Late | 0.89825 | 0.87330 | 0.79192 | 0.74339 | 0.71570 | 56.79% | 71 |
| 42 | Spaced | 0.89467 | 0.87509 | 0.81509 | 0.74954 | 0.73430 | 45.78% | 72 |
| 43 | Random | 0.83385 | 0.76968 | 0.62427 | 0.45437 | **0.38773** | 96.22% | 64 |
| 43 | Independent | 0.84623 | 0.76745 | 0.70126 | 0.61416 | 0.61070 | 72.49% | 118 |
| 43 | Shared | 0.86766 | 0.81426 | 0.69895 | 0.54702 | 0.50944 | 96.26% | 64 |
| 43 | Late | 0.86766 | 0.81426 | 0.69895 | 0.54702 | 0.52771 | 96.02% | 70 |
| 43 | Spaced | 0.86766 | 0.81015 | 0.69545 | 0.53867 | 0.48826 | 97.34% | 71 |

**Both primary comparisons met the planned criterion for harm.**
Independent and Shared each had higher Brier than Random at all
four seed and checkpoint combinations. Shared and Random requested
exactly the same number of scenes. The comparison controls the
amount of feedback, available candidates and model capacity.

The secondary results were mixed. At 64, Shared barely lost to
Independent on seed 42 and beat it on 43. Late lost to Shared on
both. Spaced lost to both Late and Shared on 42 and beat both on
43. On seed 43 Spaced achieved the highest accuracy, 97.34%, while
Random gave more accurate probabilities overall. Choosing the best
class and assigning it a useful probability are different tests.

### What happened inside the groups?

Entries with a slash show left and right separately. Conflicts
count steps where local favorites differed. Overrides count how
often a group got a scene other than its own first choice. Used
counts how many of the 32 prototypes per side won at least one
test input, summed across the four cells.

| Seed | Policy | Local Brier | Local accuracy | Conflicts | Overrides | Used |
|---|---|---|---|---:|---|---|
| 42 | Random | 0.41115 / 0.17314 | 89.89% / 98.68% | 55 | 51 / 54 | 31 / 32 |
| 42 | Independent | 0.52798 / 0.34445 | 69.58% / 94.29% | 55 | 0 / 0 | 31 / 32 |
| 42 | Shared | 0.48140 / 0.40902 | 75.07% / 73.12% | 51 | 37 / 30 | 32 / 32 |
| 42 | Late | 0.48737 / 0.40998 | 77.88% / 73.19% | 52 | 31 / 28 | 32 / 32 |
| 42 | Spaced | 0.54338 / 0.39301 | 57.69% / 78.15% | 58 | 33 / 30 | 31 / 32 |
| 43 | Random | 0.23939 / 0.12646 | 96.68% / 99.51% | 56 | 51 / 48 | 32 / 32 |
| 43 | Independent | 0.48123 / 0.19476 | 73.19% / 98.95% | 54 | 0 / 0 | 32 / 32 |
| 43 | Shared | 0.35660 / 0.16403 | 96.61% / 99.66% | 50 | 26 / 31 | 32 / 32 |
| 43 | Late | 0.35709 / 0.19365 | 96.53% / 99.49% | 50 | 25 / 25 | 32 / 32 |
| 43 | Spaced | 0.29392 / 0.19953 | 97.75% / 99.58% | 52 | 23 / 27 | 32 / 32 |

In both seeds Random had the lowest local Brier on both sides.
Almost every prototype participated at test time. High usage
alone did not ensure the groups learned every pattern.

### An example of what disagreement misses

After the run we [reconstructed the candidate labels](../dev/cell_coverage.py)
to compare opportunity, selection and frozen predictions. These
labels were available to the evaluator only. Here are two conspicuous
failures selected after seeing the results. Pattern IDs are local
to a field and seed.

| Seed and field | Pattern | Policy | Batches offering it | Requests | Frozen correct |
|---|---:|---|---:|---:|---:|
| 42 right | 0 | Shared | 61 | 1 | 3 / 994 |
| 42 right | 0 | Random | 61 | 22 | 993 / 994 |
| 43 left | 0 | Independent | 59 | 2 | 21 / 1,032 |
| 43 left | 0 | Random | 59 | 11 | 932 / 1,032 |

In the first example the right group gave pattern 0 a mean disagreement
score of 0.02027 across 140 candidates, versus 0.05742 for pattern 1.
It never picked pattern 0 as its local favorite along the Shared
trajectory. All eight candidates tied at the first step. The combined
score picked it once, at step 22. Pattern 1
received 27 updates. In the second example the left group controlled
all its own choices and again rarely asked for pattern 0.

There is a simple way this selector can miss an unfamiliar input.
If every matching prototype has only its initial counts, all four
cells predict uniform probabilities. Their disagreement is exactly
zero. A better-known example with slightly different forecasts
gets priority. The traces show uneven sampling. They do not isolate
its causal contribution from changes in the prototypes and the
label counts attached to them.

## Interpretation and next test

**Retain random practice as the baseline for learning cells.**
Disagreement helped the fixed explanations in C49. Transferring the
idea here changed the learner, data, task and candidate stream
together. This pilot cannot say which difference drove the reversal.
The local fields, groups and joint decoder were assigned by design.
The two seeds give no evidence of spontaneous specialization,
continual retention or reuse of a learned skill in a new task.

**Next proposal.** Give Shared 16 random choices and 48 guided
choices. Compare using all 16 random choices at the start with
using one every fourth step. Keep the original Random and Shared
controls. Check the least practiced pattern and its test errors
alongside the network score. This distinguishes the value of initial
coverage from continuing to explore after the cells start to agree.

## Reproduction and checks

Use the column environment with Python 3.12.3 and PyTorch 2.10.0
on CPU with one thread. From this directory run `make test verify
coverage` against the archive, or `make run verify coverage
OUT=/tmp/c54-fresh` with a new output directory.

- The [seven tests](/home/user/data/research/column/exp_00054/test.log) cover private feedback, recruitment, disagreement, selection timing, ties, frozen state, known scores and decisions.
- The [independent verifier](../dev/verify_cell_curiosity.py) rebuilt the input scenes, initialization and updates. It [checked](/home/user/data/research/column/exp_00054/verify.log) 640 decisions, 5,120 cell updates and 60 frozen evaluations, including the common prefixes. The [run log](/home/user/data/research/column/exp_00054/run.log) records all six planned comparisons.
- The [clean reproduction](/home/user/data/research/column/exp_00054/repeat.log) matched both JSON files byte for byte. The closed exam stayed sealed.
- The [end-to-end reproduction](/home/user/data/research/column/exp_00054/final-reproduction.log) also matched the [viewer](../dev/cell_curiosity_view.py) and checksums. [Offline browser checks](/home/user/data/research/column/exp_00054/browser.log) covered 640 practice steps and 360 frozen test settings at each of nine widths. In the viewer, select Shared on seed 42 and look at the right group's answer counts at 64.
