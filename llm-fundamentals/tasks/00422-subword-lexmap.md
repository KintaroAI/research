# F434 · Can a short dictionary repair a frozen listener?

[F428](../00428-subword-peer/README.md) compares two independently
initialized readers of the same subwords. Changing who wrote the
summary while keeping the adapter fixed added over one bit per
prediction in the provisional scores. Here test whether aligning
**word rows alone** repairs the frozen summary channel. This is a
matched-language test of the [translation idea](../../LEARNED_SUMMARIES.md#translating-an-emergent-vocabulary-into-english).
Both readers learned the same text in the same order.

## Fixed messages and fixed readers

Require verified F428 results and a failed frozen swap. For both
directions, regenerate its exact AB and BA inputs to the frozen
BB and AA adapters. Each recipient gets the source mean of the
first 15 subword embeddings as one 256-coordinate FP16 vector
with the original F428 scale. Give the final literal through the
recipient table exactly as before. A map changes the **stored**
first vector, never revisiting its component subwords at read
time. Compute in FP64 and round to FP16 before the frozen
adapter. No retraining, paired sentences or adapter updates.
The shared tokenizer and final ID are explicit common knowledge.

Use PCG64 seed 4341 to permute the 10,000 word IDs. The first
2,048 supply potential dictionary entries. Use 32, 128, 256, 512,
1,024 or 2,048 nested aligned pairs. Independently permute the
source and recipient row order for unsupervised matching.
Do not supply spelling, vocabulary indices or frequencies to
the mapper. Lexical scoring uses the same 7,952 disjoint IDs
even at the smaller budgets.

## Compare alignments

Use the source token rows scaled before fitting as in F428 and
the recipient's original token rows. Follow
[F409](../00409-subword-keymap/README.md) with centered maps and
a learned offset. These commute with averaging before rounding.
Keep each fitted affine transform in FP64 and charge its bytes.

* **Ridge** uses F409's 1% regularizer at each budget.
  **Orthogonal** uses the SVD at 512, 1,024 and 2,048 pairs.
  Also score both fits on the complete 10,000-row dictionary.
  Those are in-sample lexical references.
* **Wrong** rotates the 2,048 target rows by half a panel before
  ridge. **Shift** matches the two unpaired vocabulary means.
  **Constant** sends the recipient's mean summary from its first
  4,096 F418 training rows instead of any source content.
  Compare to F428's unchanged **Swap**, native **Own** and newly
  fitted **Adapted**.
* **Shape** receives two independently shuffled embedding tables.
  Center each table and normalize each row. Describe each word
  by similarities at fixed ranks among all its nonself neighbors.
  Use 64 log-spaced integer ranks from 1 to 5,000, rounded and
  deduplicated, from each end. Standardize columns per table,
  then normalize each descriptor. Take reciprocal nearest
  descriptors by cosine. Fit an orthogonal map to those pairs.
  **Refine** repeats four times, now taking reciprocal nearest
  words by cosine after applying the previous map to the source
  table. Give each direction its own sequence of maps. Record
  the number and correctness of proposed pairs at each stage,
  without consulting those labels during fitting. This has
  quadratic costs for this 10,000-row test.

## Score retrieval and prediction separately

For each held-out type map its scaled source embedding. Rank all
10,000 recipient rows by cosine with that mapped vector, resolving
ties by first recipient row in a fixed independent permutation.
Report exact top one and top ten. Real word identity is used only
for declared pairs and final scoring. The shared corpus could
correlate token statistics even in the unpaired case. F428's one
scale ratio used matching training distributions.

Score eight natural immediate targets on all 8,192 F418 stories.
Also test the 391 rows with **no** dictionary words among the 15
IDs forming the mean, using the full 2,048 exclusions at every
smaller budget. The supplied final ID or targets can include
dictionary words. Count the same groups in both directions.

The primary candidate is Ridge with 2,048 pairs. Require both
directions to recover at least 80% of the Swap-to-Own cost gap,
the retention margin used in F414. Require at least .02 bits
saved against Constant, Wrong and Shift, using F428's margin.
Also require a positive saving over Swap on the 391 excluded
rows. Require each lower paired 95% bound positive on the
specified saving or excess above 80%. Require at least 10%
correct first choices among the 7,952 unpaired words. This
separates a transferable dictionary from chance (.01%) or
correct identification of just a handful of types. Call a
point miss negative, a bound-only miss inconclusive.

Use 5,000 paired bootstrap samples by story, PCG64 seed 4182.
Apply the same test descriptively to the smaller budgets,
Orthogonal, Shape and Refine. Report dictionary size effects,
including whether either inferred map meets the test without
provided correspondences. Do not select a new primary afterward.
The complete dictionary is descriptive only. These are reused
open stories. Keep the closed exam sealed.

## Qualification

Bind both readers, their scales and adapters. Reproduce Swap
and Own forecasts. Require both swaps to have a cost at least
.1 above Own. Check the 2,048/7,952 split, 391-story subgroup,
packing, map storage and commuting averages. Recover at least
99% of a scrambled isometric table without supplied pairs and
show damage after deliberately shifting the mapping. Require
at least 257 reciprocal matches per fit in either direction on
actual unpaired tables. Check known ranks, first forecast
isolation and decision boundaries. Stop on insufficient support,
failed controls, nonfinite outputs or campaign end. Requalify
any changes. Recompute maps and predictions in a fresh process.
Audit lexical winners, continuations, intervals and decisions
on CPU.
