# F419 · Does a score mean the same thing at two writing dates?

In [F417](../00417-subword-vintages/README.md), Pair found zero
original targets first and 3,711 intermediate ones when the dates
competed. Refresh from old roots reached 3,688 and 3,694 hits per
8,192 queries. Can we restore access to the earlier records with a
cheap adjustment to scores alone?

## Replay the identical searches on CPU

Use the frozen Pair query projections and exact F417 stored and
refreshed keys. Each query is one literal 16-subword quotation. Each
target has 64 subwords and a key averaging its four projected pieces.
Compute full cosine scores in FP64. Compare the same 1,024 candidates
per bank with the same 512 records per date. Score both assignments
of the dates so each of the 8,192 quotes has a target at each date.
Each query is scored independently. No learning or tuning. Keep
the original and intermediate messages and Pair reads untouched.

**Raw** uses the original cosine scores without date metadata.
For each quote, compare two ways of using an extra date bit per
candidate. **Center** subtracts the mean score of all 512 candidates
at that date. **Standard** additionally divides by their population
standard deviation. Only the date of each stored candidate is known.
The target date, row identity, read success, and quote position are
unavailable to these methods. Highest score wins with earlier row
breaking ties. This preserves within-date ordering. Account for 1,024
scores, per-date reductions and ranking separately from key refresh.

Two diagnostic alternatives use the same full scores. **Margin**
lets the date with the larger standardized difference between its
two best scores provide the winner. **Wrong** applies Standard
to a balanced false partition, assigning alternating pairs of slots
to the same group, so each group has 256 of each actual date.
This tests whether grouping itself suffices. **Refresh** replays
F417's complete key rebuild, with its extra per-record decode and
encode. **Known date** is an evaluator-only ceiling. Take the best
raw match among just the 512 entries at the correct writing date.
This is also the most hits possible with one finalist per date
and a perfect selector, or with any strictly increasing score
transform per date. Its labels never touch the other arms.

## Setup and decision

Pin the F417 result, raw projections and root reads, and the open
F257 report passages. Require the exact original raw and refresh
winners on both orientations, counts by date, 0 and 3,711 raw wins
versus 3,688 and 3,694 with Refresh, and 16,383 intermediate winners
under Raw. Check 512 candidates of each date per bank, balanced
false partitions and the 8,192 targets at each date. Before testing
interventions, check known offsets and scale changes on constructed
scores, within-date order, ties, incorrect tags, joint reads and
decision boundaries. Require nondegenerate score spreads in all
groups. Stop on a failed prerequisite or changed setup.

**Primary** asks whether Standard restores access to older records
without merely exchanging which format gets ignored. Require a gain
of at least five percentage points of top-one accuracy on original
targets, with lower paired bound above zero. This is F409's minimum
repair and nearly half the single-date F417 score on that archive.
Require loss of no more than five points on intermediate targets
with lower bound above minus five, F406's drift tolerance. Also
require a positive equal-date average gain over Raw and a positive
original-date gain over Wrong, both with positive lower bounds.
A point miss is negative, a bound miss alone is inconclusive. If
Known date cannot recover five points on original targets report
insufficient opportunity. Other comparisons are diagnostic.

Report first, joint first and exact reading, which date wins,
the ceiling, and the picked fraction of those eligible hits for
methods preserving each date's ranks. Include top one at each
bank and quote position for Standard. Use 5,000 paired percentile
bootstrap draws with seed 4191. Resample records in each bank,
keeping four quotes and both assignments together. The intervals
condition on fixed competitors, two checkpoints' stored keys
and this reused open panel. This cannot establish performance on
new data or sparse candidate sets. Allow seven minutes per stage
and 40 minutes total. Replay all saved arrays in another process,
then check rankings and decisions with a separate CPU recount.
