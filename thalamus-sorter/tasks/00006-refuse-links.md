# Task 00006 · Can a receiver refuse an unhelpful pair?

**Date** 2026-12-27

**Status** Complete. See the [results](../00032-refuse-links/README.md).

**Experiment** [ts-00032](../00032-refuse-links/README.md)

## Question

[ts-00031](../00031-slow-decoys/README.md) ranked potential senders by how often their
changes coincided beyond chance. Every receiver still chose two, even when its actual inputs
were hidden. Can a small amount of local evidence justify keeping a proposed pair?

## One decision per receiver

Use the two ts-00031 seeds, 31001 and 31002. Match its 512 training rows with slow decoys
for sparse AND and changing XOR, both with visible parents and with independent hidden parents.
Hold the eight candidates, all 28 pair trials, tie breaks and the winning two-input lookup
table fixed. Learn a second prediction from the same 512 rows, the receiver's majority bit
with ties going to zero.

Give each receiver 128 additional training observations from the same kind of stream.
No candidates or predictions change on these rows. Count how many more correct predictions
the pair makes than the constant. **Accept the pair if its net gain is at least four
predictions out of 128.** This threshold is half the eight expected positive examples
for sparse AND. Otherwise drop both connections and output the constant. Compare against
accepting the identical pair everywhere. No parameters change after the 128 observations.

Repeat for a matched challenge under a strong common cause. Switch all sender probabilities
between 1/8 and 7/8 in alternating 16-row blocks with random phase, equal time at each.
Use ordinary conditionally independent sender bits and AND. In the positive case, the
receiver uses its actual visible parents. In the negative case an independent hidden ring
shares the same schedule. Visible channels can now predict hidden results during validation
even without a direct link. This is a deliberate test of transfer when common drive ends.

Rank, fit and decide from the observed signals alone. Supply no density, coordinates, parent
IDs, case labels or test observations. Generate new fair, independent test inputs and any
hidden sources with a separate random stream **after all decisions are frozen**. Use 1,024
common test rows per seed. Replace the original ts-00031 test draws so they cannot inform
this decision. No tuning, retries or test-derived cutoffs.

## Decision criteria

Report coverage, exact accepted pairs where defined, all-receiver accuracy including
fallbacks, accepted-only accuracy when defined and the cost relative to forced links.

On **each** seed require the following for the original two tasks.

- With visible inputs keep at least 28/32 exact pairs per task. Stay within four percentage
  points of forced accuracy on fair inputs and reach at least 95% on AND and 90% on XOR.
- With hidden inputs refuse at least 28/32 pairs per task. Overall fair-input accuracy must
  stay within two percentage points of the majority predictor, including any fallbacks.

Apply the same AND checks to the common-cause challenge and report its verdict separately.
Require both sets on both seeds before claiming robustness to this shared drive. If the
original checks pass but the challenge fails, retain only the narrower claim that this
gate filters the original hidden-ring controls. The design cannot prove causality.
