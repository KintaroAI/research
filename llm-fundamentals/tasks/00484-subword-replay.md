# F496 · Can a frozen subword Transformer screen attention candidates?

Bring [F178](../00178-attention-replay/README.md)'s offline method
to the dense 4K checkpoint from [F435](../00435-recsa-length/README.md).
Then recompute all four layers of the same model with each policy.
A good reconstruction of the output of one head might not preserve
next-word accuracy when feedback across layers is allowed.

## Capture an ordinary causal reader

Use F435 DenseLong at step 16,384. No fitting or checkpoint
selection. Recover original BF16 predictions for a controlled
4K row. Use FP32 with TF32 off for all comparisons, both Full
and approximate. Check that Full costs no more than .01 extra
bits on the first 4K ordinary window. Save the post-rotation
queries and keys, values, attention outputs and 4,096 input IDs
of row zero for the F257 validation and report streams. This is
a **subword** pack compatible with the F178 standalone tool,
which also accepts a custom search function. Do not use a
quadratic archive of attention probabilities. Report archive size.

## Methods

Use F178 Full and the following five candidates. Keep all causal
positions from the current and previous 128-position block. Split
the earlier range into completed aligned blocks of 32.

* Local sees only the exact local range.
* Recent opens the last four earlier blocks and keeps one
  multiplicity-weighted mean for each rejected subtree.
* Mean and Tree search by the current query's agreement with
  mean keys. Keep four branches at each depth. Mean drops all
  rejected groups. Tree keeps one mean for each.
* Time8 uses the same selected positions as Tree and splits
  each rejected group into eight equal-sized temporal means.

This chronological binary hierarchy uses the dense model's
rotated Q and K. It differs from the eight-way tree, local
rotary ranks and learned pools of F420. Record head output
error, distribution distance and logical lookup costs. Include
all the summary reads. Charge prefix storage separately. No
runtime or sparse training claim.

## Offline and complete forecasts

Use the last position in each consecutive set of 64 on both
captured rows, all 16 heads, giving 1,024 queries per split.
Use F178 NumPy replay as reference. Compare all five FP32
vectorized outputs on the exact same input states. Require
pooled relative RMS discrepancy below .001 per policy and
maximum absolute discrepancy below .01, plus agreement of the
full FP32 head against the independent dense reference within
.0001 maximum absolute. Report disagreements. The capture
qualification runs on validation only. Stop if report alignment
fails. With exactly copied inputs also check that altering a
suffix cannot affect earlier states or outputs.

Run the five substitutions independently in **every** layer
on the first 16 consecutive F257 open report rows of 4,096
next-subword targets. Keep Dense as the full control. Compare
each method by mean bits and first-choice errors on all 65,536
targets and on the last 1,024 per row. Always predict the actual
next ID, even after a previous miss. Compare first choices to
Full separately. Check for nonfinite values.

## Decisions

The primary question is whether the ranking by head error
agrees with ranking by forecast cost. Rank on the **validation**
capture only, by the square root of summed squared errors divided
by summed dense answer energy. Break exact ties in the order
listed. Evaluate on the 16 report rows. Require the same best
candidate, at least eight of ten strict pair orders matching,
and a 95% paired lower bound above five matching orders over
5,000 bootstrap draws of whole report rows, seed 4961.
Name the reversals. Test the same decision descriptively for
the final quarter. The criteria compare five related methods
on one checkpoint. They do not validate a general proxy.

Test practical quality independently for every policy. Require
paired 95% upper bounds below .02 extra bits and .005 extra
error rate versus Full. A point miss is negative, a bound-only
miss inconclusive. Do not equate a well ordered ranking with
a useful replacement. No closed exam material.

## Reproduction checks

Check F435 terminal digest, historical prediction control, rotor
and vocabulary, no future access, small hand examples, F178 pack
reader, replay discrepancies and decision thresholds. Verify native
Dense against the explicit head computation. Recreate every stored
array in a fresh process. Independently recount inputs, offline
reference, costs, comparisons and uncertainty on CPU.
