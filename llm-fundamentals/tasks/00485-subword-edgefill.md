# F497 · Can a repeated leaf restore the practiced tree?

[F491](../00491-subword-edgemix/README.md) found that
practicing two and four leaves worked but using three left
a tradeoff. Grouping B and C first preserved earlier
repeats but offered little overall benefit. Grouping C and
D first improved the average, with smaller savings on B.

Can we put the same three passages into the practiced tree
by reusing one leaf? Keep the order, merge weights and all
information fixed. No updates, tuning, choice by example
or closed exam.

## Inputs and interventions

Use the frozen F491 Quarter tree, with Repeat as a separate
assignment check. Use F487 Short as the dedicated C,D
baseline. Keep 48 IDs per leaf, 14 literal suffix IDs, eight
immediate teacher-forced predictions, and the identical Q4
leaf records. No candidate may use A. The earlier leaf B
precedes C and D. The two reference shapes use the same
parent as F491 in both merge calls.

* Left merges B,C and then combines that result with D.
* Right merges C,D and then combines B with that result.

Three alternatives use one more application of the exact
same parent. Call the three successive leaves B, C, D.

* **DoubleB** is primary. Merge B,B and C,D and then
  combine both messages.
* **DoubleC** merges B,C and C,D before combining.
* **DoubleD** merges B,C and D,D before combining.

Every repeated leaf is the same record read twice, with
fixed routing and no learned padding, offsets or extra
token. Each 14-byte Q4 intermediate must be stored and
read back before it reaches the final merge. The receiver
gets a hard 28-bit message and 14 literals in 28 bytes,
16 positions. Count the retained bytes from three distinct
leaf records, intermediate records and the final packet.
For each shape replace B with that of its donor halfway
around the panel before any merge. Replace every occurrence
of B consistently. Keep all other inputs fixed.

## Panels and qualification

Replay F491's three open panels of 8,192 stories each
(F348, shards 44 and 40) and add 8,192 stories sampled
from shard 39 for transfer to a fourth open panel. Read
only the raw TinyStories shard 39 for selection. Use
the archived F257 training ID stream and the existing
open panel arrays for overlap checks. No data01, other
raw shards or closed evaluation material. Earlier research
may have used shard 39 for unrelated probes.

Use PCG64 seed 4971. Follow F484's rule of one random
interior 214-ID window per distinct canonical document,
with at least one spare ID on each side and no blank-line
crossing. Check each of the four 48-ID leaves and final
24-ID tail against all earlier F491 panels, including
pilots. Remove repeated tails and 192-ID histories.
Randomly order eligible cases. Of the first 9,216
candidates take the first 8,192 without a training hit
on any 48-ID leaf or on the final 24 IDs. No candidate
cost or prediction may affect selection.

Before evaluating new treatments, replay original C,D
costs, serialized messages and the F491 predictions for
both original brackets and their donor swaps. Check
that the raw 158-ID forecast beats the 110 recent IDs by
.005 overall and by .20 on Earlier. Require .20 on
Earlier over substituting B in the same raw forecast.
Apply to every panel with positive lower bounds and at
least 100 Earlier targets each. Require at least 100
examples in each diagnostic target slice too. Stop
if a prerequisite, frozen fingerprint, byte check,
causal challenge or raw evidence requirement fails.

## Decision and explanation

Keep the F491 three-leaf gates. For Quarter DoubleB require
at least .005 bits saved per next subword overall and .10
on Earlier against **each** of its own short path, dedicated
Short and its corresponding donor intervention on **every**
panel. Require positive paired lower 95% bounds for every
one of these effects. Report point misses as negative and
interval-only misses as inconclusive. Apply the same gates
independently to every other shape and Repeat. These
secondary comparisons cannot change the primary decision.
No tuning on the new panel.

Earlier uses F491's B-only mask. Require an ASCII letter,
at most 400,000 occurrences in training, one occurrence
or more in B and none in the rest of the available context,
earlier answers or donor B. For diagnosis also measure the
analogous C-only and D-only slices, excluding the respective
donor leaf. New excludes all 158 source IDs, previous
answers and donor B. Ignore A entirely in scoring.
Use 5,000 bootstrap resamples of whole donor pairs with
PCG64 seed 4872. All effects compare identical targets.

Report paired savings against the two original shapes
and the effect of which passage is doubled at matched
operations. To claim that DoubleB resolves the observed
tradeoff require the primary gates plus positive lower
bounds on its overall savings over Left and on its Earlier
savings over Right on every panel. To claim it improves one
of the original strengths as well, separately require a
positive lower bound against Right overall or against Left
on Earlier across all four panels for that strength.
Effects from other slices are exploratory. No conclusion
about balanced depth alone follows from changing both
leaf multiplicity and number of merges.

Repeat the entire frozen prediction path in a fresh process.
Independently audit case selection, fixed records, donor
interventions, score masks, intervals and decisions on CPU.
