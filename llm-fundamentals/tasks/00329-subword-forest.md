# F341 · What can a reader find between background merges?

**Append simulation · CPU only · frozen messages**
[F339](../00339-subword-indexscale/README.md) recovered 72.34% of the
nearest ten in a 98,304-record bank with 430 comparisons after grouping
the entire bank offline. Test a read while the last and most expensive
cascade of merges is still pending. Use the same archived 48-byte messages
and the same 768 queries. Keep the original packet and payload order
fixed. No training or closed exam.

## Build sealed groups as records arrive

Append 256 consecutive batches of 384 packets. Each batch forms an
immutable F339 Grouped subtree with three keys per terminal node.
Expose it only when complete. Simulate a list of consecutive runs.
After each of the first 255 appends, merge the last two equal-sized
runs repeatedly. Compare two strategies, keeping the same merge schedule.

* **Join** creates just two new child summaries and a new root.
  Preserve the children, their internal vectors and the local grouping.
  Keep the two older ranges in source order. Carry each run's exact sum
  in FP64 so the tree can grow without recomputing earlier centroids.
* **Regroup** leaves the earlier runs readable until a replacement
  index has been built offline. For each merge, read the two ranges
  of unchanged original addresses in chronological order and use F339
  Grouped on their union. Only index membership and routing summaries
  change. Do not overwrite the leaf packets. Repeated rebuilds and
  this assumption about available background work must be charged.

Simulate both schedules, sharing the same initial batch build when
possible. No run may depend on a later record. Record start, size,
inputs and publication for every run. Hash the input messages and
index data. Never mutate a published run. Publish by replacing the
two handles only after a new index is ready. Preserve old handles at
the test snapshot and recheck them after the final merges. This models
snapshot isolation in one process. It is no test of concurrent writers,
failure recovery or serving a partial batch.

## Evaluate before the last carries

**Primary** snapshot after publishing batch 256 and **before** its
merges. There are nine runs of 128, 64, 32, 16, 8, 4, 2, 1 and 1
batches, from oldest to newest. Earlier merges have kept up.
Evaluate both strategies on exactly these runs. Then complete the
eight pending merges. Require the single fully regrouped tree to match
the F339 Grouped tree and retrieval. Report the completed Join tree
too. Compare to F339 Order and Grouped, each built once over all
98,304 records. The fully merged snapshot cannot substitute for the
primary read.

Run a single global beam over the forest, aligned by **remaining
depth**. Start with the tallest tree. At each level offer the children
of retained nodes, then both children of every run entering at that
height, in source order. Never score a run's root. Keep at most B of
these nodes globally by query similarity, stable ties in visit order.
All competitors at one decision cover the same number of leaves. No
separate B-sized search per run. At the final level read three keys per
survivor from the original packets, following stored positions. Search
gets neither labels, exact top tens nor future index data.

At depth D, with R roots, at most 2BD + 2R internal comparisons
plus 3B leaf scores suffice. R and D grow logarithmically under this
schedule. Test widths 8, **16** and 32. At width 16 the primary
expected count is 382 parent comparisons plus 48 leaves. Use FP16
parents for parity with F339. Additionally pack the primary Regroup
forest in [F338](../00338-subword-tinyindex/README.md)'s Q64 signs
and score the same widths from physical 64-byte packets without access
to full parent vectors. This is a storage diagnostic.

## Decision and limits

Match the full scan's ten nearest keys, including exact repeats.
Use the F339 tie tolerance of 1e−9 and overlap of fractional memberships,
dividing by ten even on an incomplete list. No noun exclusions. Report
recall by run by dividing recovered top-ten mass by available mass, and
show support counts. Keep literal marker and related-word proxies as
diagnostics. Compare on 5,000 paired gallery draws within orientation
as F339. The intervals condition on one reused bank and one set of
queries. They do not estimate drift across future stream segments.

Require primary Regroup at width 16 to keep at least 90% of fully
grouped recall and to beat both primary Join and F339 Order. Require a
nonnegative paired 95% lower bound on Regroup minus 0.90 × Grouped
and positive paired lower bounds against Join and Order. Count no more
than 430 comparisons per query and no more than 1% of the bank. A point
miss is negative. An interval miss alone is inconclusive. Also price
historical partitions and scores, bytes published, worst replacement,
peak live index including old and new snapshots, per-query routing
bytes, dictionary references and the shared packet store. Separate
measured construction work from conceptual counts and reference scans.
Never infer actual serving speed from the score count alone.

## Qualification and verification

Require F339 and upstream hashes, the F338 coordinate convention,
identical query and candidate keys, F339 prefix rebuild and search
replay, and full-bank score and membership agreement. Check legal
append and carry traces without looking at the model results, stable
ties, a damaged index, a known route to a later-entering run, complete
coverage under exhaustive search on a small unequal forest, no
duplication or loss, and independent counts. Record any failed
prerequisite and block downstream scoring. Replay deterministically
and independently check the stored runs, untouched leaves, probe
metrics and decisions on CPU. A timeout, mismatch or nonfinite value
is inconclusive. Cap each command at 2,400 seconds and the study at
120 minutes. Keep CPU use within 12 threads and memory within 12 GB.
