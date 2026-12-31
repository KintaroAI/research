# F501 · Can practice on one grouping transfer to the other?

[F491](../00491-subword-edgemix/README.md) retained both
two and four leaves with a quarter short practice. The
unseen three-leaf case missed. [F497](../00497-subword-edgefill/README.md)
showed that filling the fourth slot by duplicating one
record biased prediction toward repeats in that passage.
Here give the shared merge explicit three-leaf experience
on only one of the two chronological groupings.

## Practice

Use the F491 Quarter initialization, frozen writer, leaf
compressor, frozen language models, schedule, AdamW settings,
4,096 batches of 256 and single next-eight objective.
Preserve the exact indexed inputs and order, 322,076 trainable
parameters and 8,388,608 supervised targets per fit. One
prediction per row. The four 48-ID leaves are A, B, C, D in
order, followed by 14 literal IDs and then eight targets.
As in F491, one shared M produces 14-byte Q4 intermediate
messages. The last M delivers only 28 hard signs. The
receiver still gets 28 bytes including literals, using 16
positions. The merge has no flag for shape or depth.

Use the exact same mirrored row pairs and PCG64 seed 4911
as F491. Hold all 192 deep rows per batch unchanged. Select
32 short rows by the Eighth mask. Use the other 32 of the
Quarter mask for the new three-leaf practice. Keep three
merge calls on each row. Mask unused outputs before the
last call so they cannot receive gradients.

* Short rows predict with M(C,D). Deep rows predict with
  M(M(A,B),M(C,D)).
* **Right practice** is primary. Use M(B,M(C,D)) on
  the middle group of 32. Never train on M(M(B,C),D).
* **Left practice** is a separate reverse-direction
  check. Use M(M(B,C),D) and hold M(B,M(C,D)) out.

Each schedule has an intact and two matched control fits.
Latest uses C,D in place of A,B for deep cases and C in
place of B for three leaves, in training and evaluation.
Broken displaces the old pair or B by half a batch in
training only. The masked short predictions never use
A or B. Six fits total. Train from the common initial
weights. No picking between the two schedules.

On 512 separate pilots require .02 overall savings against
whole-root displacement on each practiced shape at 1,024
and 4,096 updates, including for matched controls. Stop
for failed controls, nonfinite results or campaign end.
Use terminal checkpoints only.

## Test familiar and unseen shapes separately

Evaluate the two triples at the terminal checkpoint, after
training has finished. Use the exact four F497 open panels,
each with 8,192 stories. No task looks at A for a three-leaf
forecast or for any three-leaf score mask. Use identical
aligned donors, F497 exclusive repeat and New masks, and
the same packet parser on serialized intermediate records.
No tuning on these panels. Do not open the closed exam.

1. **Primary**. After Right practice apply the F497 gates
   to Right. Save at least .005 bits per subword overall
   and .10 on B-only targets over each of the same weights
   applied to C,D, F487's dedicated Short, and replacing B
   with the corresponding passage from the donor.
2. **Unseen shape**. After Right practice apply the same
   gates separately to Left. A familiar-shape success alone
   licenses no transfer claim.
3. Reverse both tests for Left practice, retaining distinct
   decisions. These checks cannot rescue the primary.
4. **Additional controls**. For every study arm compare
   to the corresponding Latest and Broken fits on the same
   grouping. To claim utility against the matched controls
   require .005 overall and .10 on B-only targets versus
   both, in addition to passing the original F497 gates.
   To claim improvement from practice over F491 Quarter on
   that grouping require positive lower bounds against
   its archived predictions on every panel, separately
   overall and on B-only targets. Report changes on C-only,
   D-only and New as diagnostics.

This is transfer to a shape never targeted by the specified
fit. The four panels and their reference costs are familiar
open data. All six fits share initialization and training
order.

## Retention of the original tasks

Independently for both schedules repeat the F491 retention
and utility gates on the original three panels. Shard 39
is used exclusively for the three-leaf comparison. To claim
that one shared computation retains all practiced tasks
require both the familiar three-leaf gate on all four
panels and the following on all original panels.

* Four leaves save .01 overall against dedicated Short,
  frozen Short, matched Latest, matched Broken and swapping
  the older pair. Require .10 on Old versus dedicated Short,
  Latest and pair swap, and .10 on First versus swapping A.
  Use F487's original masks.
* Require upper penalty below .01 at two leaves against both
  dedicated and frozen Short. At four leaves require upper
  penalty below .005 against F487 Tree and .01 against
  F487 Direct.

Observe all required point margins and positive lower
95% bounds on savings. For penalties require the upper
bounds under their limits. A point miss is negative, an
interval-only miss inconclusive. Use F487's 5,000 paired
bootstrap draws of whole donor pairs, PCG64 seed 4872.

## Qualify before practice

Replay F487 references and raw evidence for four leaves
on their original panels. Replay F497's raw, short and
F491 Quarter original triple predictions on all four panels
and check wire identity. Require the raw 158 IDs to beat
the latest 110 by .005 overall and .20 on B-only targets,
and .20 on those targets over donor B, with positive
lower bounds. Require at least 100 examples of every
three-leaf slice per panel. Check exact F491 feature
and row masks, matched budget, no gradient from unused
passages, causal scoring and all six disposable updates.
Stop before any full fit if these tests fail.

Run fresh terminal replay and an independent CPU audit
of masks, budget, message bytes, forecasts, intervals,
decisions and original checks.
