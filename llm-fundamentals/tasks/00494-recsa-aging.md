# F506 · Does an older scale need to count every original word?

The [F505](../00505-recsa-frontier/README.md) preliminary results
show a large loss increase when groups keep all their original
weight. Limiting total multiplicity to 3,840 helped. Applying
an age limit to key rotations as well gave 2.22352 bits per
wordpiece at 16K, against 2.14304 for Local. Can we reduce
this residual while retaining the same nearby answers?

## Freeze and compare

Use F505's protected DenseLong, same F435/F492/F503 questions,
rotations of old summaries, grouping, projected keys, values,
profiling and scoring. Keep each 128-ID query block exact through
its current query. Also keep either one or four full blocks
immediately preceding it exact. Group everything older as in
F505. Adjust only where the original local band ends. Both costs
remain O(n log n) in attention scores for fixed width. Charge
all padded positions. A larger band does more work.

* **Local1** and **Local4** exclude all older groups.
* **Both1** and **Both4** use F505's shift of each old group
  center to at most 3,840 positions behind block start and its
  cap on the total older weight of 3,840. Keep this constant
  unchanged under the larger window, including when the total
  of exact positions plus older weight exceeds 4,096.
* **Age1** and **Age4** use the same shift. Assign each of the
  16 summaries of each completed subtree a fixed multiplicity
  of eight. Each available scale gets the equivalent of 128
  words regardless of age. A single old block has exactly its
  original weight, while a node holding 32 blocks counts only
  one in total. Absent levels have zero weight. This is a
  prior on the weights before the query interacts with keys.
  Store all nodes unchanged.

## Claims

The primary mechanism test requires Age1 to save at least .03
bits over Both1 at 16K with a positive paired lower bound and
at most .03 extra bits against the matched reset by upper bound.
Require at least 90% of **the same** intact wins as Both1,
reporting its count separately. Test Age4 against Both4 with
the same rule. Also apply F505's stricter practical rule at each
width independently. Require 90% intersection with the 4K dense
wins and upper paired bounds under .03 bits and .005 excess
first-choice error against the reset. Only call Age4 a useful
extension over the wider Local4 if it additionally gains at least
five intact pairs at a positive lower bound and the upper loss
penalty against Local4 is under .01. Report F505's distant test
separately. An intersection criterion cannot be replaced by a
count. Point misses are negative. Misses on confidence alone
are inconclusive. Reuse seed 5051 and 5,000 paired percentile
draws over stories or windows. Keep 65K secondary.

## Guardrails

Before the comparison require the original F505 Local and Both
forecasts on all 28 ordinary 16K windows, equivalent direct
aggregation of old keys and weights and exact temporal coverage
at both widths. Check the overlapping band, its left edge,
empty histories, causal suffix edits, boundaries and threshold
arithmetic. Use verified F505 narrow controls. Recompute every
new forecast in a fresh process and check the original raw
arrays by digest. Recalculate all outcomes on CPU. Stop on any
broken reference or nonfinite score. No fitting and no exam use.
