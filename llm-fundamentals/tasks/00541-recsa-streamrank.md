# F553 · Does choosing two of sixteen improve forecasts on different stories?

[F548](../00548-recsa-admitted/README.md) improved retrieval by
training only on examples whose source really made the list.
Test both addresses and predictions on different stories, with
the primary thresholds of [F551](../00551-recsa-finalists/README.md).
Use F542's streams, seen by other open studies. No adaptation,
new training or closed exam.

## Freeze the search, candidates and readers

In [F542](../00542-recsa-calibration/README.md)'s two banks, each
of 3,072 questions has its source in one bank only. Each bank
has 49,152 records of 128 subwords. Keep the 96 omitted subwords,
96 visible ones and 32 next-token forecasts. Order questions as
in F549, 12 streams of 128 per shard. No availability flag, source
address label, rank, outcome, question ID or future token may
enter the comparator. The resumption time is known.

* **Even** retains the original 16 highest raw leaf scores among
  192 records visited by the balanced tree. Resolve ties by smaller
  record address.
* **RareKeys** keeps the original 16 lexical proposals. Search
  work differs between selectors. All comparisons within a
  selector use the same candidates.
* **Original** retains F549's first pair, the two highest original
  scores on Even, or the lexical winner and the best folded key
  among the other 15 on RareKeys. **Exact** sorts the same 16
  by FP64 cosine. **Found** uses the fixed F548 FoundCombine
  checkpoint and training normalization. Supply just its four
  cosine and 16 exact term features. Break Exact and Found ties
  by earlier finalist slot. Preserve the actual first pairs and
  scores. No forced placement.

Compare [F546](../00546-recsa-sharedprice/README.md) Shared and
[F544](../00544-recsa-pointer/README.md) Pointer at fixed weights.
Both see the records and the original pair cosines. Shared uses
the visible passage-conditioned prices to weight two readings
and Recent, adjusting probabilities after each observed target.
Pointer attends to the 256 record tokens and can mix copying
with Recent. Each forecast can see preceding true targets.
Use F549's verified Original outputs. Score both banks before
matching by availability. Report per-policy work, the additional
16-way comparison, raw record and vector access, scoring positions
and sharing of offline evaluation work. No latency claim.

## Decisions

**Primary is Found against Exact on Even with Shared.** Require
additional savings in bits per predicted subword of .003 on present
sources and .0015 balanced equally over present and missing, both
with positive lower bounds. Also require a positive balanced gain
over Original with a positive lower bound. On missing sources
allow at most .001 bits deterioration versus Exact with lower
bound above −.002 and at most two percentage points more
continuations harmed versus Recent. For RareKeys halve the
two gain thresholds, keeping the other tests. Evaluate Pointer
separately with the same criteria. No Forced arm on these banks.

Test first and two-slot address transfer separately with F548's
30 additional hits over Exact for each measure and positive lower
bounds. Report first, top two and coverage among 16, the changes
from gaining, losing, retaining and missing the source among two,
and harms on missing examples. These are evaluation labels only.
Keep both banks, both readers and all policies paired across
5,000 resamples of whole streams within each shard, seed 5491.
Use percentile 95% intervals. Point misses are negative. A missed
bound alone is inconclusive.

## Checks

Wait for verified F549. Bind all model and panel hashes. Confirm
source separation from F478 documents, F540 training and validation
queries and records and F544's earlier training windows. Require
both original addresses on every trial, matching F549 first-pair
outcomes and support counts. Recover earlier F548 held-out ranks.
Replay the Original reader forecasts on at least 64 trials per
selector across both banks, including future mutations and pair
exchange. Require a supplied-address benefit of at least .02
bits and lower savings after rotation on 256 pilots. Confirm
feature ordering, candidate permutation and decision boundaries.
Stop on failed controls or nonfinite values. Recreate the new
forecasts independently in a fresh process. Audit ranking,
availability, both readers' probability calculations, accounting
and paired decisions on CPU. Use F549's device for exactness.
