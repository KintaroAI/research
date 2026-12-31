# F455 · Can recent records compete in a growing content index?

[F451](../00451-subword-runs/README.md) matched the static
reader's number of wins on the older half, then lost 50 on
the newer half. Log searched just 5.99 of 192 records in
the final four chunks on average. [F347](../00347-subword-entry/README.md)
found that protecting new groups in a different search
improved their representation at a cost elsewhere. Separate
the effect of budget allocation from the size and quality
of content groups. Retain an option with O(N log N) total work.

## Inputs and matched forecasts

Use both F451 append streams, frozen F370 keys, F258 reader,
two prices, causal soft mixture and 96-subword gap without
changes. No training, calibration, eviction or closed exam.
Use the same 1,396 stories in both banks. Input records keep
their chronological addresses and exact text. Verify full
batch forecasts and reverse-order replay as in F447.

Score two prefixes with the same query and continuation IDs.
The main test uses all 64 chunks of 384 records each. Also
measure 56 chunks, a non-power of two with an unfinished
page. Run every question on both banks at each stop. At
56 retain only histories with a source already in the
stream, and keep their opposite bank missing controls too.
Determine eligibility after search. Do not count these
overlapping prefixes as independent evidence.

## Arms

* Use F451 Static at full size as the fixed reference and
  require exact recovery of F451 Log, fixed Chunks and Align.
  Run Log, Chunks and Align at the earlier snapshot as well.
* **Fair** changes only the Log beam. For each range of m
  records reserve floor(64 m / N) slots at each pruning
  depth. Take its best available children first, then fill
  spare slots by global score. Use the same rule for **FairAlign**
  on the frozen Align layout. Keep at most 64 survivors in
  total, breaking ties by the prior visit order. Apply the
  reservation only to nodes wholly contained in a range.
  At most 64 ranges can receive a positive quota. Determine
  them once per snapshot. Charge scheduling and extra scoring
  overhead separately. At 64 chunks these quotas sum to 64.
* **Catch** uses the original global beam. Carry equal-sized
  blocks forward eagerly, stopping when the last pair covers
  the entire bank. Keep complete aligned blocks of 32 and 32
  chunks at the main endpoint and 32, 16 and 8 at the earlier
  one. Apply the same content rebuild to every equal pair
  merged. This models catch-up work already completed by a
  reader's arrival. Measure all of it synchronously and make
  no claim about overlapping writes and reads.
* **Pages** keeps Chunks until a page of 16 chunks closes,
  then rebuilds this range exactly once using the original
  content splits. Only link larger groups in chronological
  order. The page size stays fixed as the bank grows. Check
  whether bounded regrouping preserves enough of Static's
  savings with O(N log N) or cheaper total maintenance.

One global beam scores the same number of 128-coordinate
directions in every arm. Require 1,022 internal comparisons
plus 192 exact passage comparisons at full size, 992 plus
192 at 56 chunks. Price two and predict 32 new subwords
using 1,302 logical reader positions in either case. Charge
duplicates as in F447 but assign them zero weight. Include
live partial-prefix tests on the new schedules.

## Costs and decision

For Fair, Catch, Pages and FairAlign separately retain the
F451 gates on the complete bank. Use 5,000 paired whole-story
bootstrap draws with seed 4551 for percentile intervals at
95%. Keep the two banks and all methods together. Use seed
4552 for the eligible earlier subset. Report all arms without
selecting on a favorable interval.

1. Require at least 95% of Static's savings when the source
   is present and a lower bound retaining 90%. Use paired
   differences against these fractions.
2. Keep true two-finalist coverage against Static at or above
   −.02, with a lower bound of at least −.05.
3. Keep missing savings over Recent and over Static above
   −.001, including lower bounds.
4. Use at most one quarter of the projected-vector work
   of resetting all live F451 Log blocks after every flush.
   Include seed projections and alignment products. Require
   exactly matched search and reader budgets.

A point or work miss is negative. An interval miss alone
is inconclusive. Treat earlier-prefix comparisons against
Log as descriptive. In each snapshot separately report
slot exposure and empty visits for the newest four chunks.
Report how many older and recent sources actually become
finalists and winners, mean savings and any displaced
sources. Distinguish fair exposure from correct choices.

Count all flushes, merges, address replacements, allocation
and summary work, including unfinished chunks, burst cost
and amortization. Explicitly classify which strategies keep
O(N log N) total search plus maintenance for N appends and
N bounded queries. Time at least three single-thread CPU
orders per bank after warmup for the index work, including
reservation overhead. Separate measurement-only copies
and frozen models. Timings are descriptive on shared hardware.

## Qualification and audit

Pin F451, F447 and the original inputs and codes, the same
GPU type, visibility and reader controls. Verify synthetic
protected and unprotected choices, ties, carries, ranking
against the whole bank with an open beam, sibling pairs and
visibility across the two endpoint schedules. Verify the
old placements, prices and controls on the actual panel,
the two eligibility counts and unchanged old record bytes.
Require no effect from damaging later answers on a first
forecast. Verify the limits and exact row weighting. Stop
on broken prerequisites.

Replay in a fresh process, reverse the query order and
change the padding. Independently audit on CPU the routes,
budgets, chronological records, prices, coverage, scores,
intervals, cost ledgers and decisions. Timings need not
repeat. Report evidence on these reused open stories only.
