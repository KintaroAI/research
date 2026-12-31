# F479 · Can eight stable subwords address a large archive on a budget?

[F471](../00471-subword-tags/README.md) let the search see all
addresses in each 1,024-record bank. Eight rare subwords did
well on the original stories. That is an exploratory result.
As the archive grows, a frequent subword can point to thousands
of records. Test a sparse index with a fixed, logarithmic lookup
budget. [F389](../00389-subword-streambank/README.md) already
limits posting visits on a different query. Here we have just
eight write-time tags, a 32-ID query, and require a final list
of eight. Compare distributing visits across tags with spending
them on the most specific tags first. Keep the text disjoint from
the separate F476 confirmation.

## Sources and lengths

Freeze the F471 table and rare-eight selection. Reproduce
all F471 top-eight lists on both original banks. Repeat at
8,192, 65,536 and 524,288 records. For each bank add **real**
64-ID training windows from F257, starting at 300,000,000 and
stepping by 64, taking disjoint halves of the remaining full blocks
for the two banks. Use no label information or learned transforms.
Discard distractors that contain an exact copy of any original
32-ID question or that duplicate any original 64-ID source. Keep
the first 523,264 survivors in each bank. Report repeated tag sets.
These distractors can span story boundaries. Their texts are
independent of the query construction. Do not assume every
irrelevant record lacks useful information.

Randomize each expanded bank before building the index, with
PCG64 seed 479000 plus bank number times 1,000,000 plus size.
Keep the same query IDs, true addresses transported with records,
and smaller pools nested. F471's original order stays at 1,024
to check ties. Each bank has 768 queries. Test each against both
banks. Only source-present histories have a true slot. Hold the
observed IDs fixed and log work and overlap even for absent sources.

## Compact keys and bounded algorithms

At build time store each ID's posting list of record positions in
ascending order, with 32-bit pointers and 32-bit slots. For the
reranker also keep eight unsigned 16-bit IDs per record. Use
F471's fixed shared word weights and letter mask. Report all
address bytes, temporary space and operation counts separately
from stored messages. For each query rank by summing the fixed
weights of distinct matching letter-bearing IDs in ascending
token order. Resolve ties by smaller slot as in F471.

* **Full** reads every matching posting. An unlimited version of
  either bounded search must produce exactly this result.
* **Even** divides the budget equally across observed tags,
  leftover positions going to the shortest lists first. Do not
  reallocate unused shares from shorter lists.
* **Shortest** reads complete lists from shortest to longest,
  stopping at the cap. Ties use the smaller token ID. Both methods
  take evenly spaced midpoint records on a partially read list.
* **Rescore** is primary. Take the same reached positions as
  Shortest, then score their eight saved tags against all observed
  query words. This adds at most eight probes per unique candidate.
* **Long** reverses list length priority before the same rescore.

Count unique touches for each query. If fewer than eight candidates
were reached fill the remaining ranks by ascending unused slots.
Require that termination needs no uncounted walk through unrelated
positions. Use only the visible 32 IDs. Keep each cap proportional
to ceil(log2(bank size)), with factors 8, 32 and 128. Use factor
32 as primary, giving 512 visits at 65,536. Fixed-size heap selection
or repeated linear best-of-eight scans avoid a hidden full sort of
the archive. No per-query vector over the whole bank for bounded
runs. The exhaustive diagnostic may use dense scratch.

## Decisions and checks

Report top-one, top-eight, touched sources, full hits retained,
losses and useful promotions from outside the exhaustive top eight.
Separate three claims.

* **Budget** at 65,536. Require at least 90% of the exact top-eight
  hit count net and 85% of its individual hits, with a positive
  lower paired bound on net hits minus .90 times Full. Enforce
  the posting and rescore budgets and at least a fourfold decrease
  in mean posting visits. Extra tag reads count separately.
* **Utility** at 65,536 requires at least 25% absolute top-eight
  coverage for Rescore with a lower bound above 20%. Report also
  the ceiling from any shared rare ID. A post-filter cannot save
  a completely missed source.
* **Scale** requires both recall fractions at 524,288, with the
  same net bound. Show the full curve. No extrapolation beyond it.

Use 5,000 paired bootstrap draws over queries within each bank,
seed 4791. Report lower 2.5th and upper 97.5th percentiles.
A missed point guard is negative and inadequate intervals alone
are inconclusive. No claim about final next-word benefit or
latency. Count list visits, work on saved tags and storage.

Before admission require exact F471 reference lists, hand-checked
cases with no overlaps, ties, partial lists, valid sparse limits
and immediate termination at zero budget, independence from unknown
tokens and accurate ballot counts. Abort on nonfinite values,
reference mismatches or a budget violation. Save indices, query
lists, tie diagnostics and per-query results. Rebuild and replay
in a fresh process. Require an independent CPU audit of the sparse
traversal, storage, baseline and decision logic.
No training and no closed data.
