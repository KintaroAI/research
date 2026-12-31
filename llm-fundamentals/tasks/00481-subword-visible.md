# F493 · Should a passage earn a small stake by beating Recent?

[F490](../00490-subword-lateaccess/README.md) found that a small
initial weight often helped more than waiting through eight
predictions. Always starting at .0625, even when the margin over
another passage was weak, caused many small losses. Test whether
a second comparison made **before** the continuation can identify
good uses of that weight. No new candidate search or training.

## Use the visible observation twice

Keep all F490 winners, strict cutoffs, recovered or literal payloads,
and archived F258 continuation prices. Keep the original 32-ID
observation and the 32 future targets. The candidate won against
seven other retrieved records on the visible span. Does it also
make that span easier to predict than no retrieval at all?

Start with Selective. For each refusal, condition on the first
eight visible IDs. Price the **last 24 visible IDs**, first with
Recent alone and then with the winning passage prepended. Take
the difference in total bits saved by adding the passage. Starting
after eight allows both views some local context. Neither view
gets any target ID or hidden text.

Recompute both visible prices with the frozen F258 weights in
CPU float32. Keep the original GPU reduced-precision candidate
selection and continuation prices untouched. Match the record,
slot and tokenizer upstream. Check numeric agreement on fixed
controls before the comparison. Charge 31 positions to price
the observation alone and 95 for the prefixed version on every
initial refusal. Share neither computation with the earlier
ranking in the work estimate. Charge the existing 760 for
ranking, 63 for Recent and 127 on every positive starting weight.
Report verification and calibration separately from logical work.

## Calibration and transfer

Use [F476](../00476-subword-tagtest/README.md)'s 3,072
**missing-source** cases via [F483](../00483-subword-silence/README.md)
for the new cutoff only. Allow up to another 1.5% of all missing
cases a small weight, or 46 questions. Set the cutoff at the
47th largest saving among initial refusals. Strictly exceed this
cutoff and require positive savings. Freeze the cutoff before
the transfer panels. This is a budget on calibration, not a
promise of the same fraction elsewhere.

* Primary interruption test on both [F486](../00486-subword-delayread/README.md)
  panels separately. Each has 3,072 questions from four origin
  banks of 768 after 96 hidden IDs.
* Primary scale test at 524,288 [F488](../00488-subword-pairread/README.md)
  Pair records. Repeat at 65,536 as reference. Each size uses
  the same 1,536 F471 questions. The original high cutoff was
  set on these missing queries with a different readout.
* Preserve each panel's original source-present and opposite-bank
  missing conditions. Check that no calibration observation is
  shared with a transfer panel. All stories are open research
  data previously used to assess policies. No closed probes.

## Hold the opening count fixed

**Visible** grants .75 when the original lead exceeds 37.2937
bits and otherwise .0625 when the evidence above passes. Zero
otherwise. Keep archived full precision. Give the remainder
to Recent and update probabilities after each outcome exactly as
in F490. **Order** uses the same number of small grants in each
origin bank and condition, on the largest original leads among
the refusals, earlier story first on ties. **Rotate** shifts
Visible's small grants by half the refusal count within each
group. These matched controls retain the charged comparison work
and are batched diagnostics. Order can be computed more cheaply
when the grant count is known. Do not use source labels in the
deployed decision. Freeze the assignments before scoring future
targets and keep all 32 issued predictions.

Replay F490 Soft, Selective and Recalibrated at their own costs.
Also report the exact number of added approvals, how many were
right, gains on true and wrong additions, average and gross losses
versus Recent, number harmed by >1e−10, >.1 and >1 bit per
continuation, worst loss and logical positions. Refused passages
at .0625 carry a maximum excess of −log₂(.9375) bits. Therefore
a proper application cannot add .1-bit losses over Selective.
Any smaller losses still count against the original harm target.

## Decisions

Use 5,000 paired whole-question resamples within origin bank,
seed 4931, with the same draws across policies, availability
and bank sizes. Use percentile endpoints at 2.5 and 97.5.
Test each panel separately. A joint claim needs both gap
panels and the larger scale. A failed point target is negative.
Unresolved bounds with passing points are inconclusive.

1. **Does the comparison identify good opportunities?** Require
   positive mean savings with the source over Selective, Rotate
   and Order, with positive paired lower endpoints. Require
   missing-source savings within .001 of Selective including
   the lower endpoint. Compare the single registered policy
   only. If no questions earn permission, the new signal has
   no demonstrated benefit.
2. **Does it meet the existing target?** Require 90% of Soft's
   present gain including a positive paired lower endpoint for
   the difference from .9 Soft. Require absent high permissions
   and all harmed fractions at most 3% on the missing condition,
   and mean missing gain at least −.002, including the adverse
   endpoints. If Soft saves under .010 or its lower limit is
   nonpositive, call retention inconclusive. Require at most
   two excess bits per continuation within 1e−10.

## Before the comparison

Pin the F258 checkpoint, inputs, prior reports and source arrays.
Reconstruct all slots, evidence spans, permission thresholds and
reference gains. Verify the observation path against independent
cross entropy and mutate later words to check causality. On the
first 32 cases of each bank and condition compare archived and
CPU winner prices on the last 24 observed IDs. Require absolute
error averaged over tokens below .10 bits and median absolute
total error below one bit in each subgroup. Check Recent
continuation prices against the same limits on the same cases.
Ensure correct addresses are useful against rotated addresses on
a fixed immediate calibration subset with the observed 24, using
a positive mean gain over rotation in each bank.

Exercise empty and tied grants, wrong evidence, severe losses,
calibration counts, grant pairing, complete summaries and paired
decisions on synthetic data. Stop on any failed prerequisite.
Run a fresh reversed replay and an independent CPU calculation
of cumulative likelihoods, assignments, costs and decisions.
