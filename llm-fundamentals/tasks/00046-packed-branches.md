# 00046 · How much can the same ranking buy with fewer bytes?

**2026-12-27** · [F00059](../00059-packed-branches/README.md)

[F00057](../00057-branch-value/README.md) chose informative endings using
their training counts and forecast disagreement per byte. Change only
the encoding of the frozen counts. Can we keep enough extra endings to
meet [F00056](../00056-prune-counts/README.md)'s quality limits at the
same absolute budget of **3,883,640 bytes**?

## Fix the order and charge every byte

Use the original pooled F00048 training table. Load the archived F00057
scores and reproduce its exact stable ranking across all nonroot endings.
Check the hashes of scores, order, selected mask and retained counts.
Keep its original ranking costs in the score. Never rerank, require a
missing ancestor, skip an expensive item or use held-out results to
select records.

Store one little-endian binary image. Charge a 40-byte header containing
a four-byte version marker and nine uint32 context counts for lengths
zero through eight. Store the following arrays in order by length within
each section.

1. Sorted uint64 context keys within each length.
2. One uint32 start per key, relative to that length's successor array,
   plus one uint32 end sentinel at each length, including any empty one.
3. One uint32 word per observed successor, with the count shifted left
   five bits and the symbol ID in the low five bits.

The fixed cost is 76 bytes including all sentinels. Each context costs
12 more bytes plus four per observed successor. Include the root. Charge
the actual binary length. No persistent totals, distinct counts, lookup
tables or repeated context keys. Check key, offset, count and symbol
bounds before packing. Compare with both full-tree encodings explicitly.
The original budget is one tenth of the original full tree rounded down.
Its fraction of the compact full tree will be different.

## Three direct lookups

1. Pack every ending as a full reference.
2. Pack exactly the original F00057 set and verify unchanged scores.
3. Starting with the root, keep the longest prefix of that same order
   whose entire compact representation fits the budget. Verify the next
   item exceeds it. Record the selections and hashes before scoring.

Read each tree directly from its binary image. Locate the matching key by
binary search, recover the number of distinct answers from the two offsets
and sum the packed counts for that ending. Use bounded transient batches.
Never expand a tree into parallel count tables for inference. Apply the
F00049 smoothing rule on matching retained endings only, including the
root. An absent parent leaves the shorter prediction unchanged.

## Matched controls and decision

Repeat F00054's four open tests. Score the same targets 8 through 128
within each real row of 129 characters. Compare the tree alone and the
two fixed mixtures of 75% tree and 25% F00053 Winner probability, SG
and GS, restricted to lowercase letters and space. Use the same causal
branch weights updated by all preceding answers including the first
seven per row. No training. CPU only, up to three threads.

For each predictor, compare the extended prefix to both the full tree
and the original F00057 prefix. **Pass** only if loss against the full
tree increases by at most 0.03 bits per character on the equal-weight
mean of the four probes and by at most 0.05 on each probe, for all three
predictors. Report every failed check. Improvement over F00057 is
descriptive. Show counts and bytes, the distribution of retained lengths
and the five F00056 training-frequency groups for the original eight
characters, including the once-seen group.

Stop on mismatched archives, order, size, packing, row identities,
baseline scores or invalid probabilities. Independently verify records
and predictions, including absent parents. Reproduce the run and archive
the compact extended model, checksums and offline viewer. Keep one-time
selection, training storage, neural weights and temporary computation
separate from prediction bytes. The open tests are familiar and share
their sources with training.
