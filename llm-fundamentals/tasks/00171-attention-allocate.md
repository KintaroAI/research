# F183 · Which head should open more leaves?

**29 December 2026** · [F182](../00182-attention-budget/README.md)

## Design

F182 showed shrinking average error with more reads. Test whether
the current query helps decide where to spend them. Each group is
four heads of the same layer and position. Keep 64 remote leaves
in total, an average of 16 per head. Allow 8, 16 or 32 per head,
so 13 allocations exist. Each can be chosen after eight reads per
head. These 8, 16 and 32 snapshots come from the same nested search.
Use F182 arrays for each start, one validation passage for fitting
and the other report passage for scoring. No GPU or Transformer.
The report passage has been studied already. Do not tune on it.

Compare uniform to the lowest validation-error fixed allocation per
layer. Add a fixed-seed random choice, ranking by mass still in
summaries after eight leaves, and a small ridge predictor trained
on the validation passage only. Estimate the changes in squared
error from 8 to 16 and from 8 to 32 by head. With an unpenalized
intercept per head, regress these gains on the six F182 diagnostics
after eight reads, including output change from four, standardized
on validation with ridge penalty 16. Choose the allocation with
greatest predicted total gain. The isolated decision function
receives diagnostics for the current four heads only. Measure also
an oracle allowed to use dense errors as the attainable bound.

## Controls and decision

Verify all four F182 file identities, schemas, exact endpoints
and 8-to-32 search cost accounting. Require a toy oracle to pick
a planted solution and detect harm from reversed gains. Validate
the choices against a separate enumeration. Censor unavailable
report columns and change all other positions when testing causality.
Stop on any failure, invalid allocation or after 10 minutes.

Measure relative output error and TV, selected leaves, query-to-query
switches and selection probes. The budget counts exact leaves.
Compare total remote keys scored as 2048 exact plus the probes
for all visited summaries assuming caching. Separately count the
extra diagnostic work. No kernel speed claims. Require the adaptive
ridge method to reduce relative error by 5% against uniform and 2%
against the best validation-fixed allocation on each start, with
no more than 2% extra remote keys on average over uniform. A split
result is inconclusive. If the oracle cannot improve over fixed by
2%, prioritize better summaries or a different task.
