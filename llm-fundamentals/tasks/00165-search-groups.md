# F177 · Should each skipped branch remember time or similar keys?

**29 December 2026** · [F176](../00176-search-layers/README.md) · [F175](../00175-search-reader/README.md) · [F174](../00174-search-routes/README.md)

## Single change

Restoring full attention in layer two saved 0.031–0.033 bits/byte.
Keep F175 Mean+ in all four layers. In layer two only, split each
skipped sibling into eight groups and retain their mean keys, mean
values and log counts in the softmax. Leave the search unchanged.
Each query in that layer must open exactly the same original leaves.
Subsequent hidden states may change. Empty groups are masked.

* Time uses eight consecutive equal subintervals within each node.
* Interleaved groups by absolute position modulo eight.
* Similar groups individual keys by their closest Euclidean center.
  Fit eight centers per second-layer head separately on each start.
  Use the first four training rows of 8192 bytes, through the original
  layer-one Mean+ policy. Initialize with eight distinct random rows per
  head (seed 177), run 20 Lloyd steps, keep a previous center on an
  empty assignment. Discard raw training rows. No Transformer updates.
* Compare to Full and unmodified Mean+. Also replace search with
  Recent+ throughout while keeping the eight Time or Similar groups
  in layer two. Use the same centers as for search. Identical reserved
  slots, though the number of occupied slots can differ.

Evaluate both F157 Dense starts on the next 16 F146 report rows
(16–31 inclusive). These were outside the F175 and F176 sample.
Prior work has used the open corpus. Use one 4090, FP32, TF32 off.
No closed exam. Record elapsed seconds, peak allocation, individual
row loss, last quarter and next-byte mistakes. The extra work in layer
two includes index construction and up to eight times as many summary
slots. Charge the separate codebook fit as well.

## Checks and decisions

Reproduce F175's first Mean+ row within 0.00001 on each start.
Verify F146 train/report hashes, training-only centers, finite groups
and exact partition counts. Check constructed known-key groups
against full attention, and show a damaged membership changes the
answer. Compare each method's second-layer read with independent
explicit FP64 grouping on real queries within 0.0001. Require the
same leaf search for each grouping and future-edit invariance of
earlier logits within 0.0001. Recheck changes to data, models,
algorithms or scoring. Stop on admission failure, nonfinite scores
or 25 minutes of compute.

For Time and Similar separately require loss within 0.05 bits/byte
of Full, at least 0.005 better than Mean+ and at least 0.005 better
than its matched recency control. Require positive lower 95% limits
on both gains, 10,000 paired resamples of whole rows with seed 177.
Both starts must pass for the same policy. Inconsistent passes are
inconclusive. Apply the same gain and interval threshold against Time
and Interleaved before crediting learned similarity. These exploratory
contrasts share data. Interleaved provides a content-blind control.
If temporal subdivision wins, test sharing the search across nearby
queries to reduce cost before proposing a training run.
