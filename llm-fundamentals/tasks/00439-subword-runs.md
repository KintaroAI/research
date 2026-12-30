# F451 · Can a growing content index keep the value of a static one?

[F389](../00389-subword-streambank/README.md) repeatedly rebuilt
its index. [F426](../00426-subword-indexbatch/README.md) reduced
construction time by batching splits. [F447](../00447-subword-padfold/README.md)
found that combining keys from both halves of an earlier passage
improves both search and prediction on a fixed bank. Keep that
passage task and vary maintenance alone. No training, new
calibration or closed exam.

## The stream and what stays fixed

Append both banks of 24,576 records in F447's stored address
order. This simulates arrivals in a randomized order. The order
has no natural temporal relationship between stories. An ID is
the immutable append offset. Keep the exact original 128 IDs and
the frozen F447 summed key at that offset forever. No key updates
or eviction. Never supply questions or targets to the builder.

Use the same 1,396 open F376 histories with a 96-subword gap,
asked once in each bank. All comparisons share F447's feature
vectors, logical reader work, two prices, acceptance rule, soft
mixture, Recent and known-address checks. Use full 1,536-query
batches as in F447, repeat with reversed order and alternate
copies and strip all padding. The fixed full-bank comparison is
primary. Earlier routing checks below are secondary.

## Index and controls

* **Static** rebuilds the F447 Regroup hierarchy across a whole
  snapshot at each measured power of two in completed chunks.
  Require exact agreement at full size with F447.
* **Time** groups triples in append order.
* **Chunks** partitions each 384-record block separately by
  the same five-round content splits as Static. Keep each
  block fixed from then on.
* **Log** starts as Chunks. When a third block of the same
  size arrives, merge the oldest pair into one block of double
  size. Recursively apply that rule at the next level. Rebuild
  each merged range using the same content splits. Delay carries
  so a final power of two still has multiple distinct blocks,
  avoiding a trivial comparison with Static.
* **Align** uses the same carries. Keep every triple fixed.
  To join two blocks, compare the difference of the left and
  right child directions in one block to that of the other.
  A negative dot product pairs left with right, otherwise
  left with left. Descend each paired subtree in turn and
  interleave the resulting matched triples. Rebuild summary
  nodes by addition over the new layout. This tests a linear
  merge with no split sorting above the initial block.

For all methods use one chronological hierarchy over aligned
blocks with content summaries over the actual descendants.
Use the same global beam of width 64. Search tree children
together and open 192 records at full size, choosing two by
the F447 summed-key score. Never pay one beam per block.
At 24,576 records require exactly 1,022 node comparisons plus
192 passage scores and 1,302 logical reader positions. At
partially filled boundaries mask absent branches and include
the entire unfinished chronological tail of up to 383 records
in final scoring. Report the resulting worst-case bound.
Keep the old and new ID permutations separate from the records.

## Costs and prefix evidence

Measure actual online appends including tail storage, merges,
bridge updates and summary construction on both banks. Record
all 64 flushes. Count per-level builds, rows remapped, split
passes, sorts, projected vectors, alignment comparisons,
summary work, storage and deterministic burst sizes. Separate
actual retained arrays, allocated capacity, metadata and
temporary work. Describe sort costs separately from dot
products and distinguish worst-case from amortized update
work. Compare with Static built once, the repeated snapshots
and a work-count baseline rebuilding all currently live Log
blocks after every flush.

Use matched single-thread CPU build and search timings across
the two banks in at least three orders after warmup. Give
medians and spread. Separate frozen vector extraction and GPU
forecasting from index work. Timing on a shared machine is
descriptive. Distinguish the operation counts from elapsed time.

At 384, 768, 1,536, 3,072, 6,144, 12,288 and 24,576 committed
records measure the true candidate rate for every question
whose source has arrived. Compare with Static at the same
snapshot and budget. Check live queries across a partially
filled block, an incomplete hierarchy and a carry. Use only
visible records in every search. Report source coverage by
arrival age at full size. Earlier prefixes and age slices are
descriptive, with changing eligibility.

## Fixed decision criteria

For Log and separately for Align require each of the following
on all 1,396 paired histories at full size. Use 5,000 paired
whole-story draws, seed 4511, with 95% percentile intervals.
Resample both banks and every method together. Each candidate
is judged on its own. Report both regardless of outcome.

1. Retain at least 95% of Static's present savings over Recent
   on average, with the lower bound retaining at least 90%.
   Use paired differences against those fractions of Static.
2. Keep the change in true two-finalist coverage against Static
   at or above −.02 with a lower bound of at least −.05.
3. Keep missing-source savings over Recent and the difference
   against Static above −.001 including both lower bounds.
4. Use at most one quarter the projected-vector comparisons of
   resetting the Log blocks at all 64 flushes. Include seed
   projections and alignment dots. Also test whether Align
   halves the projected-vector count of Log. Retain equal
   search and reader budgets at full size throughout.

A missed point threshold is negative. An interval miss alone
is inconclusive. Compare with Time and Chunks, at equal search
cost, to separate the contribution of content grouping from
that of ongoing merging. These comparisons are descriptive.
A pass establishes retention on this panel. It does not show
that merging beats the cheaper controls, that time-local
queries improve, or that the system handles writer drift.

## Qualification and audit

Pin the verified F447 and F443 archives, F370 and F258 models,
source IDs, ordering and hardware. Reproduce the supplied
passage and damage controls and all paired Recent forecasts.
Test carry sizes, atomic tails, record identity, summary
directions and prefix invariance. Damage hidden IDs to check
that stored context and visible queries stay fixed. Compare a
small exhaustive search against the routed result with every
leaf opened, including a partial block. Check final Static
layout, summary, search and F447 pricing on known examples.
Unit-test acceptance boundaries and zero weighting of copies.

Replay from fresh state, verify all retained predictions and
choices in reversed order, require consistency for every probe
and independently audit on CPU the layouts, counters, search,
source assignments, prices, forecasts, intervals and decisions.
Verify hashes. Stop if controls or repeatability fail. Timing
is never a pass condition.
