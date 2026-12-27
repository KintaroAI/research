# 00017 · Can earlier cues protect conflicting local rules?

**Complete · 2026-12-27** · Source `c/00017` · [Plan](../tasks/00008-order-branches.md) · [Model](../dev/order_branches.py) · [Verification](../dev/verify_order_branches.py) · [Makefile](Makefile)

**The learner kept both rules after five lessons of each. After two lessons of the second rule,
it failed every paired test even though both tables already had the correct answers.** The
new branch was winning on the timing of the cues. Only after both rules had been practiced
at the same five timings did cue order alone determine the winner.

[Explore the checkpoints](/home/user/data/research/column/exp_00017/001_order/comparison.html) · [Recorded results](/home/user/data/research/column/exp_00017/001_order/summary.json)

In the viewer, compare lessons 2 and 5. At lesson 5 choose **Adjacent pairs** with a gap
between the cues. The wrong table can reconstruct a unique and perfectly consistent row
while getting half of its tiles wrong.

## What the learner saw

An episode starts with eight single-tile observations. Two are distinct cues, A and B.
All others are neutral, including the first and last. A before B means an adjacent input
pair produces 1 if its two tiles differ (XOR). B before A reverses every answer (XNOR).
The input row comes next. The learner must predict the row beneath it before the result
arrives. Each 0 and 1 represents a four-pixel texture.

Each training input is 00110. Its four neighboring pairs cover the full local truth table.
One lesson therefore suffices to learn either table in isolation. Five lessons place the two
cues side by side, moving from positions 2–3 to positions 6–7. Then the other rule gets the
same five placements in the same order. We also ran the reverse curriculum from scratch.
No learner saw rule labels, the time of the switch or old training examples after it.

The [local cell](../dev/neighbor_cells.py) learns two texture prototypes and four associations
per table. One control overwrites the same table on a conflict. The other learners can
recruit a second table. Before the outcome, they select the table whose average cue features
are closest in squared distance to the current opening. Ties go to the older table. Once
the actual result arrives, the matching table gets credit and updates its average. If no
table predicted the outcome exactly, the learner recruits a spare. A wrong prediction
can therefore train the correct branch.

## What survived?

Each frozen test covers every eight-tile binary input row and both cue orders. We count
a pair as correct only when all seven predictions are right in **both** orders on that
same input. The table gives final paired accuracy after five new lessons. Both curricula
gave the same results.

| Learner | Five familiar timings | Ten new gaps | 91 longer timings | All 106 timings |
|---|---:|---:|---:|---:|
| One shared table | 0% | 0% | 0% | 0% |
| Two tables, counts of each cue | 0% | 0% | 0% | 0% |
| Two tables, counts of adjacent pairs | 100% | 0% | 14.29% | 16.98% |
| Two tables, counts of all ordered pairs | 100% | 100% | 100% | 100% |

The shared table learned the second rule and lost the first. Cue counts kept both tables
but always tied and selected the first. Adjacent pairs worked whenever the cues touched,
including 13 of 91 placements in 16-tile openings. Inserting even one neutral observation
made opposite orders indistinguishable to that learner.

For the final learner, each incoming tile adds the counts of earlier tiles to the corresponding
ordered pairs. It resets this trace at every opening. **Only this learner passed the planned
test** on all 25,856 pairs at unfamiliar timings per curriculum. Exchanging its two cue
histories at evaluation reversed every answer after lesson 5. The 27,136 pairs per curriculum
cover 106 distinct timing choices times 256 input rows. Routing happens before the row, so
these are 106 routing challenges and many exact checks of each table.

## When did the second skill become usable?

The ordered-pair learner's result changed sharply within five lessons. Each count below
is out of 106 cue placements, aggregated over eight- and sixteen-tile openings.

| New lessons completed | Old rule | New rule | Both | Old rule with original table forced |
|---:|---:|---:|---:|---:|
| 0 | 106 | 0 | 0 | 106 |
| 1 | 74 | 40 | 8 | 106 |
| 2 | 66 | 40 | 0 | 106 |
| 3 | 66 | 48 | 8 | 106 |
| 4 | 66 | 58 | 18 | 106 |
| 5 | 106 | 106 | 106 | 106 |

The old prototypes, associations and context average stayed unchanged. After two new
lessons, 66 placements always selected the first table and 40 always selected the second.
The two orders of any one placement went to the same table. During the second block only
one of five live forecasts was correct before the outcome arrived. Perfect accuracy after
the last update hides those failures.

**Why the dip?** The ordered pairs involving neutral tiles encode how early the cues
appeared. At lesson 2 the new table had seen early cues only. After lesson 5 both tables
had the same average timing. Their scores then differed only on whether A preceded B.
This dependence on balanced timing is a limitation of the result.

## A wrong reconstruction can appear certain

After choosing the table, we hid the input row except its first tile and gave the
[dynamic program](../dev/neighbor_cells.py) the actual seven outcomes. Both tables
always produced exactly one compatible row. The correct route restored all eight tiles.
The wrong route flipped tiles 2, 4, 6 and 8, satisfying every local constraint under the
wrong rule. Paired restoration scores matched the forecast scores above at every check.
Certainty under one selected table cannot validate the selection.

## Limits and next test

This small deterministic world supplies episode boundaries, noiseless cues and complete
coverage of all pairs in every lesson. The time trace, nearest-mean selection and spare
capacity were designed by hand. The learner discovered which observations belonged to
which branch. The experiment does not establish spontaneous hierarchical wiring or
retention in a language model.

A harder test would keep the new rule's cues earlier throughout training. Can a cell
downweight repeated background events while preserving the order of rare cues? Measure
the worst point during learning as well as the final score.

## Reproduction

Run `make test run verify OUT=/tmp/column17` here with Python 3.10+ on CPU. The standard
library suffices. A rerun matched the saved JSON byte for byte. Ten unit tests passed.
The [independent recount](../dev/verify_order_branches.py) uses an analytic distance
calculation to check all 10,176 selections. It also checks every forecast, inverse,
training choice, aggregate and the data embedded in the [viewer](../dev/order_branches.html.in).
