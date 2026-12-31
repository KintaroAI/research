# F518 · Does assigning a permission to the right question help within strata?

[F517](../00517-recsa-permission/README.md)'s hard Choose gained
13 combined strict pairs against a half-panel rotation. That rotation
exchanged F228 and F242 stories. Check whether permissions still
help relative to random assignments within each existing stratum.

## Frozen CPU comparison

Use F517's 384 saved hard decisions for each of Lead and Gap and
the underlying Local and Group name preferences. No blending,
new predictions, fitting or closed exam. Count each placement's
strict pair once, requiring both edits to win. Hold the predictions
and correct names fixed. Move each story's two decisions together.
Stratify on its original chosen ID into 0–127 (medium), 128–255
(far), and 256–511 (transfer). Require counts 96, 96, 192.

For each stratum and placement, calculate the exact expected total
wins under uniform assignment. Add the Local wins to the number
of Group decisions times the average difference in wins from
using Group instead of Local. Sum over both placements and strata.

Generate 10,000 independent uniform permutations within strata
with seed 5181. Each draw uses a common assignment for both
placements and both edits. Allow fixed points. Test whether
the original combined wins exceed the random control. Use the
one-sided p value (1 + draws at least as good)/(10,001).
Require at least five wins above the exact expectation and
p below .05. A point miss is negative, uncertainty alone
inconclusive. Report contributions separately.

## Checks

Bind F517 sources and verified arrays. Reproduce every hard
choice and the original rotation count. Check the stratum
boundaries, exact expectation by exhaustive toy assignments,
draw validity and verdict edges. Stop on any failed control.
Repeat in a fresh process and independently audit all assignments,
counts and decisions. The test assumes exchangeability within
these broad groups, conditional on observed permissions.
