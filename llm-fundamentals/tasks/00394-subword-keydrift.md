# F406 · Can a newer writer find an old record by quotation?

[F396](../00396-subword-stableforecast/README.md) recovered 1,920
of 2,048 old messages by practicing the old reading format on current
text. Does the same intervention protect a saved **search key**?
A correct read is only useful after finding its record.

## Freeze all versions

Use [F354](../00354-subword-relative/README.md) Split, its
[F373](../00373-subword-scales/README.md) Both continuation and
F396 Practice and Fixed exactly as saved. Fixed kept the tree
constant but could update the projection from its messages to keys.
No new fitting. Use all 2,048 F396 report records, two consecutive
banks of 1,024 in original order. Each record has 64 subwords and
one 1,024-byte Split root. All four consecutive 16-subword excerpts
ask for their own record. Keep the full banks even in subgroup counts.

As in [F361](../00361-subword-shortcut/README.md) and
[F364](../00364-subword-reencode/README.md), project the four original
16-ID messages separately through the version's key head to FP16
vectors of length 128. Average the four in FP64, then normalize.
Encode each quote separately as a 16-ID input and normalize its
projected key. Only the key reaches a full cosine scan. Sort ties by
lower bank row. The original Split keys are computed now by replaying
the frozen writer, as they would have been at storage time. They are
an extra index, distinct from the saved roots.

## Cross version against two references

**Initial** uses Split for both quote and bank. For each continuation,
encode the original quote with that continuation and compare three
banks.

* **Saved** keeps the original Split keys.
* **Fresh** writes keys from the original records with the current
  writer and projection. It measures the same-version opportunity.
* **Refresh** passes only Split roots to the current decoder.
  Re-encode its returned IDs with the current writer and projection.
  No original text may enter that bank. Recompute all keys even if
  the decoder usually fails.

To diagnose drift, also query the original bank twice. Try the new
tree with Split's projection (**Tree**) and the Split tree with the new
projection (**Head**). Both use the original 16 IDs of the quote.
For Fixed the first must equal Initial and the second must equal
Saved. As a damaged control cycle Initial's keys by one row per bank.

Report top one, top ten, first-place ties, component position and
bank rates. Separate retrieval from the joint event that the right
record wins and its entire old root decodes correctly. For Fresh use
the newly written root instead. Count top-one and joint rates again
for F396's 1,870 initially readable records. Also report preservation
of initially successful quote lookups and top one on unambiguous
quotes, excluding only those occurring in a second record in the
same bank. Duplicate text retains its original target in all primary
comparisons. Report the cosine between the original and new quote
keys, and compare old and current roots with the F396 reads.

## Gates and decisions

Before scoring, regenerate the records from F257's open report stream.
Match each checkpoint, all F396 roots, original and current reads,
and the old-read success counts for all three continuations. Verify
that standalone excerpts give the same keys as the original children,
that isolated queries ignore adjacent text, and that recovered intact
records give exactly the Fresh keys. Match Fixed's tree to Split.
Check known ranks, ties, duplicates, bank boundaries and the rules.
For Initial require at least 20% first overall, 15% in each bank,
10% at every position and at most 1% with cycled keys. Stop if the
measurement path fails. No closed data.

**Primary** tests Saved for Practice. Require at least 20% top one,
at most five percentage points below Initial and at most five below
Practice Fresh. Require the paired lower 95% bounds for both differences
to exceed minus five points. If Practice Fresh is below 20%, report
insufficient current opportunity. **Secondary** asks if Practice
Refresh remains within two points of Fresh with the corresponding
paired lower bound above minus two. If Fresh beats Saved by at least
five points, also require Refresh to recover at least 80% of that gap
with a positive lower bound on recovery minus 80% of the gap.
Point misses are negative. Interval misses alone are inconclusive.
All other comparisons are diagnostic.

Use 5,000 percentile bootstrap draws, seed 4061. Keep four quotes
together, resample records within each bank, and pair methods on
each draw. These intervals condition on the two fixed candidate banks
and reused open passages. Retrieval of a literal component of a mean
cannot establish semantic retrieval, prediction, long-term stability
or shorter storage. Replay every array. Independently rank the saved
keys on CPU and recount subgroups, paired intervals and decisions.
Allow up to 12 minutes per stage and 35 minutes overall.
