# 00044 · Which branches change the forecast most per byte?

**2026-12-27** · [F00057](../00057-branch-value/README.md)

[F00056](../00056-prune-counts/README.md) used a training frequency cutoff
to fit a tenth of a packed tree. Change only how the retained contexts are
chosen. Does it help to prefer endings where an extra character changes the
forecast substantially, given the cost of storing its answers?

## Freeze one ranking before looking at scores

Read the final pooled F00048 training counts. Use the F00049 rule for every
forecast in the full tree, starting with a uniform distribution over 27
characters. The shorter context has weight eight times the number of distinct
successors. For each nonroot context c, let p be its full 27-way probability
vector and q that of the immediate parent obtained by removing the oldest
character. Compute this training-only score in double precision.

```text
value(c) = training_count(c) × sum_i p_i log2(p_i / q_i) / packed_bytes(c)
```

This measures disagreement weighted by support. It does not use held-out
answers or measure the actual loss saved by including that branch. Charge
the original context ID, total, distinct count and every successor ID and
frequency at their original dtypes. Keep the root and charge its storage.
Rank the remaining contexts across all depths by descending value, then
ascending depth, then ascending numeric context ID. Keep the longest prefix
whose total bytes including root times ten do not exceed the full tree's
packed bytes. Stop at the first unaffordable item. Verify that the next
item would exceed the budget. Do not refill with cheaper items or require
parent closure. Save the choices and their hashes before evaluating.

Use original counts without subtracting discarded observations from
surviving contexts. For prediction recompute smoothing on **retained
ancestors only**, skipping discarded parents. Reuse F00056's packing,
scoring and diagnostics unchanged. Report packed totals, context and
successor counts by depth, skipped parents, changes in longest match and
the same five frequency groups based on the original eight-character input
count, including the prespecified singleton group.

## Matched evaluation

Use the four F00054 open probes in their original order. Score targets
8 through 128 inside each 129-character row, with the true history. Keep
the F00053 SG and GS Winner forecasts, restricted to letters and space.
Their causal weights start neutral per probe and use all observed targets
including each row's first seven. Compare tree alone and each fixed 75%
tree, 25% Winner probability mixture. Require F00056's full and frequency
references to match, including row alignment, sizes and scores. Keep the
same frequency baseline selected by the original integer cutoff procedure.
These are familiar tests. No training, threshold tuning or changes to the
prediction rule. CPU only, three threads.

## Decision and checks

Apply both requirements to each method separately, using bits per character.

- Versus the full tree, cost at most 0.03 on the equal-weight mean of the
  four tests and at most 0.05 on any test, as in F00056.
- Versus the frequency tree, save at least 0.02 on the equal-weight mean
  and lose at most 0.01 on any test.

All six comparisons must pass for overall success. Report adverse results
and diagnostic groups regardless. Stop on mismatched input, references,
scores, budget, invalid probabilities or numerical failure. Independently
check the ranking, packing, choices, parent traversal and test predictions.
Reproduce the run, archive evidence with checksums and provide an offline
viewer. Keep neural weights, temporary ranking space and the cost of
building the complete training tree separate from retained count storage.
