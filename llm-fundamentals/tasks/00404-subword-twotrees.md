# F416 · Does an arrival tree add useful evidence to a similarity tree?

[F389](../00389-subword-streambank/README.md) placed one earlier
passage in a rolling bank and replayed queries at three hidden
distances. [F395](../00395-subword-streammix/README.md) made better
predictions by retaining a recent-only view. Now change only the
arrangement of search, testing whether allocating half the budget
to time helps at the same count of similarity scores. A second path
can help even if order contributes nothing. Include a scrambled
time path. This tests an external index on randomly interleaved
stories. A negative result would leave open whether preserving
time can help on a naturally ordered sequence of related passages.

## Test one frozen reader with four search layouts

Reuse F389's audited open panel and schedule, seed 3891. No training.
Keep the closed exam sealed. Two FIFO banks each hold 24,576 records
of 64 exact subwords. Rebuild from live records only at each of six
waves. Ask the same 3,840 queries on both banks, one containing the
source and the other missing it. Half are asked after two further
waves. Replay this schedule three times in isolation, rotating gaps
0, 32 and 96 between record and observed 96-subword query. For each
story the query and 32 following targets stay fixed. Nothing after
the query reaches routing. Hide gap, delay, identity, source and
future writes. Store choices before pricing the future. No use of
an older layout in a new wave or rotation.

Use F370 Random at update 4,096 for 128-coordinate FP16 record
and query keys. Each tree has 8,192 groups of three records. Encode
each of 16,382 non-root nodes with its normalized sum of descendant
unit keys, stored as FP16. At every depth score both children of
each surviving node against the unit query and retain the top
scores, with stable ties. Recompute exact key similarity only on
the surviving groups. Duplicate addresses in two paths cost two
comparisons and can only occupy one finalist position. Rank by
similarity then bank address. Price the two strongest distinct
passages. Preserve F389's frozen F258 reader, Two rule and F395
Soft mixture. Candidate cost on the visible query sets the winner.
The trained acceptance rule sets its starting weight to 75% or
6.25% with the rest on recent text. Update the mixture only after
each true subword. Measure every target including declines.

* **Grouped** rebuilds F389's balanced recursive similarity
  grouping with 64 survivors per level when possible.
* **Time** uses the same search in FIFO order. No recency bonus.
* **Dual** searches both trees and merges before pricing.
* **Shuffle** changes only the Time half of Dual, permuting live
  addresses by a fixed generator seeded 4161 plus bank number
  before building the second tree.

Each arm uses exactly 1,022 internal and 192 record scores. For
Dual and Shuffle keep all nodes at depths 1–4, then 28 per tree
at depths 5–11. Keep 29 Grouped and 28 others at depth 12 and
32 each at depth 13. Thus 512 + 510 internal scores and 96 + 96
record scores. Do not replace repeated addresses. Charge both
indexes, sharing only record keys and payloads. Report serialized
array bytes, rebuild and query times, both final reads, pricing
costs and duplicated work. Use matched batched operations on GPU 1
and CPU. Charge each arm for common work. Timings are descriptive
under shared load. This does not test incremental index updates
or change the reader's own attention.

## Decide whether maintaining two indexes earns its cost

The primary outcome is bits saved per new subword on source-present
trials relative to recent-only, averaged equally over gaps within
story. Require Dual to beat Grouped by at least 0.001 bits and
Shuffle by more than zero. For each contrast require a positive
paired lower bound. On source-missing trials require Dual to lose
less than 0.001 bits versus each, including lower bounds. The
0.001 threshold is about 5% of F395's benefit and matches its
missing-source tolerance. A point miss is negative. A bound miss
alone is inconclusive. A secondary decision compares Grouped to
Time with the same material margin and missing-source guard.

Use 5,000 paired bootstrap resamples of whole stories, seed 4162,
keeping all gaps and both banks together. Estimate conditional
intervals at 95% with fixed models, bank contents and schedules.
Also report by gap and delay. Count source coverage before and
after final ranking and pricing, with rescues and displacements
by the second tree. Diagnostic comparisons are unadjusted.
Require 3,840 trials per gap per support condition, 1,920 for
each delay. Keep source recovery and useful predictions separate.

## Before admission

* Verify F389 and F395 archives, code, model fingerprints, panel,
  scheduler, gap rotation, source availability and age. Check all
  six waves in three rotations, including 11,520 matched pairs.
* Compare an actual full-size bank against F389 on at least 32
  queries per side. Reproduce key projection at batch 512, grouped
  placements, rankings, decisions and costs. Check both layouts
  and the shuffled one against exhaustive rankings when opened
  completely. Recover the exact self-query and detect reassignment
  of its label on 16 distinct addresses. Check that pricing does
  not use targets and first prediction is causal. Preserve at
  least 0.02 bits saved per subword for supplied records at every
  gap on F389's separate 256-story pilot.
* Check score counts, actual candidate paths, duplicate handling,
  address ties, shuffled permutations, mixture order, thresholds
  and charged positions. Match F389 and F395 references again
  across all scored trials. Compare every saved choice and score
  with a fresh process. Separately audit the paths and paired
  statistics on CPU.

Stop on a failed gate, changed setup, failed replay or campaign
deadline. No arm changes, extra seeds or early selection.
