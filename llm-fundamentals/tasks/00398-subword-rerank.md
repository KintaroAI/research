# F410 · Let the children reorder 16 closed candidates

[F405](../00405-subword-bankread/README.md) found the target
half in 25.29% of first choices and in 61.53% of shortlists
of 16. F398 already predicts two keys for each 64-ID packet's
32-ID children without expanding it. Can the second key head
help choose a better packet and return more exact answers?

## Keep the reader fixed

Use only [F398](../00398-subword-twinroots/README.md)'s Hybrid
writer, choices and decoder. Freeze all checkpoints. Keep the
same 16,384 half packets from all 8,192 open report stories.
Use all 65,536 exact eight-ID questions in the same order as
F405. Preserve the ranking of each initial lookup by the FP64
dot product of the 128-dimensional FP32 query and packet keys.
Break ties by earliest address. Reuse the first score for
identical key vectors to prevent matrix reduction order from
breaking mathematical ties. Require agreement with F405's
original first choices and shortlist eligibility. No training.
No closed exam.

## Decision before expanding

Take the first 16 candidate packets. Use the frozen second
projection head to predict each packet's two child keys. For
each packet take the larger FP64 dot product with the quote's
second key. Add this to the original packet score with equal
weights. The highest total wins. Ties between reranked candidates
prefer earlier original rank. Only now run the same two local
choices and decode one answer, as in F405. Those local choices
use the existing FP32 computation. Keep the payload cost separate
from any transient or cached keys.

Repeat the sum rule at 1, 4 and 128 candidates to show the
effect of budget. A budget of 1 must reproduce F405. At 16,
also compare using the child score alone and deliberately
damaging the assignment of child scores. For the damaged
control, move the scores forward by a uniformly sampled
nonzero cyclic offset within each question's shortlist. Draw
offsets from 1 through 15 in question order with NumPy
default_rng(4101). This preserves the same list of scores
but no candidate keeps its score. After each winner selection,
use the ordinary intact local reader and decoder.

Record target-half recall, correct location, correct answer
IDs, whole answers and joint returns. A joint hit requires
the original passage and all eight correct IDs. Break out
unique quotes and count repaired and newly missed locations
and joint returns versus F405. Retain the literal control.
Report a shortlist upper bound using the correct half when
it appears in the shortlist and counting other cases as misses.
Record the work per lookup. This retains the exhaustive initial
scan and makes no sublinear search claim.

## Success and checks

At budget 16 require paired 95% lower gains over F405 of
at least five percentage points for passage location and
half a point for joint returns. Both gains over damaged
assignments must have positive lower bounds. Sample 8,192
whole query stories 5,000 times with replacement, seed 4102.
Keep the bank fixed. Other comparisons are descriptive and
the panel has informed several adaptive choices.

Before scoring, authenticate all earlier archives. On 512
pilot stories and 1,024 candidate halves, reproduce F405
top-16 recall and its damaged score. Check that live
projection of shortlisted raw packets matches projection of
all packets followed by gathering. Require every single-
candidate decision to match, one answer per selected passage
to agree with the full read, damage to be a derangement,
and synthetic tests of ties and budgets. Verify no checkpoint
changes. Stop on any failed prerequisite, nonfinite value or
GPU pass above 1,200 seconds. Replay from scratch in a fresh
process. Independently verify every shortlist, choice, local
path, answer, interval and decision on CPU.
