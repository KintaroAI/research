# F488 · What does recovering all 221 hits buy?

[F481](../00481-subword-pairpost/README.md) kept every true
source hit from exhaustive ranking at 524,288 records with
608 posting visits or fewer. Other competitors changed.
Can a reader actually use these records? Do the changes in
the other candidates harm decisions to abstain?

## Keep the evidence fixed

Use both [F479](../00479-subword-budgetpost/README.md)
banks at 1,024, 65,536 and 524,288 records. Keep all 1,536
[F471](../00471-subword-tags/README.md) questions and
the paired absent-source condition. Use the F481 Pair and
the F479 Full and Rescore32 lists without recomputing or
tuning them. Keep all eight finalists, including any fallback
slots. Report all three sizes. The two large sizes determine
the main decision, and 1,024 checks transfer and the known
one-tag failure.

Retrieve the exact original 64 IDs. Reconstruct each bank
from F471 source passages and F257 training distractors
using F479 offsets and permutations. Never use a learned
writer or a reconstructed message. Load the frozen F258
reader and score each finalist on just the 32 visible IDs.
Prefer the minimum total loss, ties by list order. Record
the lead over second place in bits. Freeze all winners and
permissions before reading the following 32 targets.

## Calibrated and inherited permissions

Apply the [F483](../00483-subword-silence/README.md) cutoffs
exactly, without any new calibration.

* **Soft** accepts a lead strictly above the inherited
  24.3860 bits. Start the retrieved forecast at .75 on
  acceptance and .0625 otherwise.
* **Selective** uses the 37.2937-bit cutoff. Start at .75
  or zero. This is primary. Share identical computations
  with Soft and count its own logical read positions only
  where the continuation would be used.

The numbers above are rounded for description. Use the
exact archived values. Give Recent the remaining weight
and update both views from each realized target. Charge
760 input positions for ranking, 63 for Recent, 127 if
the retrieved continuation has positive prior weight.
Report address work separately using the archived index
counters. Report accepted, harmed and lost hits separately
with and without the source, along with committed savings
against Recent. Also measure a supplied exact source with
weight one as a reference for the information available.
It is unavailable to deployed routing.

This is a development comparison. F483 calibrated on the
missing-source F471 questions used here, with a different
readout. The enlarged banks use nested training distractors.
A pressure on false acceptance here is meaningful. Passing
this control would still require separate transfer tests.
F479 filtered exact sources and questions from distractors.
Inspect possible overlaps with the answer after committing
forecasts. Report any such cases without changing the banks.

## Three decisions

Use 5,000 paired whole-question resamples within each
originating bank, seed 4881, reporting 2.5th and 97.5th
percentiles. Keep the same query paired across history
sizes, shortlists, source presence and policies. Use bits
saved per predicted ID against Recent. Require a positive
lower bound and a mean saving of at least .010 for Full
at each primary size before interpreting relative retention.
Otherwise call its comparison inconclusive.

1. **Preserve Full.** For Pair with Selective at 65,536
   and 524,288 require at least 95% of Full Selective's
   present savings, with positive lower bound for the
   difference from 90% of Full. Keep absent savings within
   .001 bits of Full including the paired lower bound at
   both sizes. Also report this decision for Soft.
2. **Beat singleton.** At 524,288 require positive
   present gain over Rescore32 using Selective on both
   sides, point and lower bound. Require a positive
   point gain in each bank separately. Keep absent savings
   within .001 bits of Rescore32 including the lower bound.
3. **Permission transfer.** At both larger sizes require
   Pair Selective to keep 90% of Pair Soft present savings
   with positive paired lower bound. Require no more than
   3% high permissions when the source is absent including
   the upper bound and no more than 3% harmed on the point
   estimate. Require mean absent cost relative to Recent
   no worse than .002 bits including the upper bound and
   at most two excess bits per question with either support
   condition. As in F483, use a tolerance of 1e-10 bits.

Report point failures as negative and interval failures
alone as inconclusive. No claim about free generation,
new questions or changes to model weights.

## Qualification

Pin F257, F258, F457, F471, F479, F481 and F483 including
the reader weights, fixed cutoffs and question identities.
Check support and all archive mappings. Reproduce F471
Recent costs and the F457 literal control's observed costs,
winners and subsequent prices using exact source payloads.
Use one pilot of 128 per originating bank for supplied
context against Recent and a rotated record. Require at
least .02 bits mean gain against each in each bank. Damage
future inputs to test causal pricing. Verify strict cutoffs,
zero priors, score ordering, work, two-bit limits, paired
aggregation and decisions on counterexamples. Stop on any
qualification failure. Rebuild in reverse query order,
then require an independent CPU audit of IDs, costs, choices,
positions, overlap and verdicts. No closed exam.
