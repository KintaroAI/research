# 00018 · Should repeated evidence saturate?

**Complete · 2026-12-27** · Source `c/00018` · [Plan](../tasks/00009-trace-saturation.md) · [Model](../dev/trace_saturation.py) · [Verification](../dev/verify_trace_saturation.py) · [Makefile](Makefile)

**One vote per distinct ordered pair protected both rules when the second rule's cues
always appeared early or late. It lost the ability to tell the rules apart when repetition
itself carried the answer.** In the timing test the two learners performed identically on
the live stream. Only the paired tests revealed the difference.

[Explore all checkpoints](/home/user/data/research/column/exp_00018/001_saturation/comparison.html) · [Recorded choices and counts](/home/user/data/research/column/exp_00018/001_saturation/summary.json)

Try **Repetition matters** in the viewer. Select XNOR as the actual rule and compare the
AB and BA rows under **Inspect counts** and **Inspect one vote**.

## The single change

In [Column 17](../00017-order-branches/README.md), the learner kept two opposite rules
in separate local tables. During the switch it sometimes selected the wrong one because
the cues for the new rule had appeared earlier. By the final check both rules had the
same average timing. Here we keep the timing difference through the final lesson.

The learner counts how often one tile occurred before another during the opening.
It includes every ordered pair regardless of separation. A repeated background tile
can therefore contribute many votes. Our comparison replaces each positive count by
one, once per opening, in both learning and selection. AB and BA remain separate.

Both learners pick the nearest mean of earlier openings before predicting. Ties go to
the first table. After seeing the outcome, the learner recruits a spare table if needed
or updates the table that predicted it correctly. Each five-tile training row contains
all four pairs of inputs. No labels identify a rule, no lesson from the first rule
returns during the second block, and each episode has a known beginning and end.

## The same live score hid opposite behavior

A before B signals XOR and B before A signals XNOR. The five lessons on the first rule
place the adjacent cues after 1, 2, 3, 4 and 5 neutral tiles. The second block uses 1, 2,
1, 2 and 1. We mirror both schedules for a late switch and run both curricula from scratch.

A timing counts only if the learner predicts the complete output on **both** cue orders
for the same input. These are joint successes out of 541 placements. The results were
identical for both timing directions and either starting rule.

| Trace | After 1 lesson | 2 | 3 | 4 | 5 | Worst after recruitment | Correct live forecasts in new block |
|---|---:|---:|---:|---:|---:|---:|---:|
| Count each occurrence | 22 | 0 | 0 | 0 | 0 | 0 | 4/5 |
| One vote per distinct pair | 541 | 541 | 541 | 541 | 541 | 541 | 4/5 |

The first live prediction of the new block failed for both learners. They both got
the next four right as the new rule kept appearing at its preferred times. At the final
test the raw counts always selected the old table at 305 placements and the new one at
236. Reversing the cues at fixed positions never changed the choice.

All openings have at least one neutral tile on both ends. With one vote, a neutral
tile always appears before and after each cue. Only AB versus BA can differ. This
explains why that learner passed from its first new lesson onward. Of the 541
placements, 47 have touching cues and 494 have gaps of 1 to 28 neutral tiles. The
longest gap alone is one placement. We tested all interior placements in openings of
length 8, 16 and 32.

## When repetition carries the rule

Now XOR opens with AAABBA and XNOR with ABBAAA, surrounded by neutral tiles.
We insert the test gap between the two Bs. Extra As lengthen the openings to 12, 20 and
36 tiles. The five training positions match across rules to remove the timing advantage
by the final check. No changes to the learner were made for this comparison.

| Trace | First rule | Joint successes after lessons 1, 2, 3, 4, 5 | Worst / 541 | Final / 541 |
|---|---|---|---:|---:|
| Count each occurrence | XOR | 3, 3, 3, 12, 541 | 3 | 541 |
| Count each occurrence | XNOR | 157, 166, 172, 201, 541 | 157 | 541 |
| One vote per distinct pair | Either | 0, 0, 0, 0, 0 | 0 | 0 |

Each pattern contains four As and two Bs and starts and ends with A.
AAABBA has **six AB pairs and two BA pairs**. ABBAAA reverses those counts.
Each pattern contains both directions. One vote makes their representations
identical, so the learner always chooses the old table. Full counts recover both
rules at the last check. Before then, the new table's mean timing differs from the
old one. With gaps between the Bs, the side containing three As changes how many
neutral tiles precede each A. This makes the intermediate results sensitive to
which pattern came first.

## What this establishes

The first table remained unchanged and solved every one of the 256 eight-tile inputs
in isolation at every checkpoint. The second did the same immediately after recruitment.
Every timing therefore represents 256 input checks with the same choice of table.
The 138,496 paired rows per checkpoint show exhaustive coverage. They share the same 541 pairs
of routing decisions. This is a small deterministic example with exact cues and predictable
boundaries.

One vote meets the planned timing criterion. The counterexample rules out applying
it indiscriminately. A next test could let each pair retain counts when those counts
consistently distinguish consequences across several timings. Check how that behaves
when two lessons provide too little variation to separate timing from rule identity.

## Reproduction

Run `make test run verify OUT=/tmp/column18` on CPU with Python 3.10+ and its standard
library. The [tests](../dev/test_trace_saturation.py) compare the raw control to the
previous learner. The [independent recount](../dev/verify_trace_saturation.py) enumerates
ordered pairs directly and checks 77,904 frozen selections, 120 live decisions, every
score and the data in the [offline viewer](../dev/trace_saturation.html.in). Reproducing
the experiment gave byte-identical JSON.
