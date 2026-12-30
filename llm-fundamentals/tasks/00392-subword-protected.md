# F404 · Keep recent text while looking for an older name

[F400](../00400-subword-backtrack/README.md)'s fixed Tree Soft
walk got 46 older name edits right that Recent missed, while
losing 109 of Recent's 116 nearby wins. Can we keep almost all
the near wins and at least half of those 46 older wins within
the same 288-position ceiling for the long read?

## Shift the boundary

Reuse the open [F325](../00325-subword-suffix/README.md) panel.
Hold back the most recent **160** subwords for every reader.
Store only the preceding two 64-subword records per story. Keep
F400's 384 placements of these two records, coins, permuted
addresses, background records and filler draws. Replace the 384
deleted third records by additional disjoint F376 fillers after
the ones already reserved by F400. Keep 24,576 total records.
No training, fitting or access to closed data.

Search with the **first 96 of the 160**, immediately following
the newest eligible record. Keep the last 64 out of the query
but include them in all final predictions. Freeze F386's Tree
width-64 search, Rare literal search, two-candidate pricing
and each acceptance rule. Search sees only the permuted bank
and queries. It cannot use the target pair, addresses of true
sources, boundaries, name locations or distance bands. Read one
predecessor by chronological time after selection. Time zero
gets a reserved filler predecessor.

In the primary test fix selection and acceptance across both
versions of every edit using F400's random spelling coin, both
for the bank and for the query. For a distant cue only the
retrieved text can change. For a nearby cue only the protected
160 can change. Count the latter as retention, **never** as
retrieval. Score both versions with the same surrounding records.
Also rerun with all coins flipped and report live counts using
each spelling's own route. In live comparisons a changed query,
other records or tree partitions could change the route.

## Read and score

* **Recent** uses the protected 160 alone.
* **Anchor** prepends the winning 64.
* **Walk** prepends its immediate predecessor and the winner.
* **Unrelated** replaces that predecessor by a distinct random
  filler from F400's control sample, keeping the same winner.
* **Known** supplies the latest eligible record and its predecessor.
  This must reproduce the 288-subword Full prediction exactly.

Compare Force (long view), Hard (long view if accepted, Recent
otherwise) and Soft (75% long when accepted and 6.25% otherwise,
remaining weight on Recent). For each paired story require strict
preference for each version's own name over the other at the
next mention. One target, no posterior updates. Report cue
availability, winner location, gate decisions, fixed and live
wins, changes against Recent, overlap with F400 and logical
reader costs. Show near, middle and far bands separately.

## Checks and decision

Check F325's four archived baselines, F400's original interventions
and wins, F386 choices on 32 examples, bank identity except for
the removed records, disjoint fillers, query alignment, and
Known on all pairs. Exercise both query-changing and bank-changing
edits, missing cues, time-zero padding, ties and threshold cases.
Stop on setup failure, replay disagreement or a stage exceeding
20 minutes. Use GPU 1, then independently recount on CPU.

**Primary** is fixed Tree Soft Walk. Require retention of at least
111 of Recent's 116 wins and recovery of at least 23 of the 46
older F400 wins. Also require at least five percentage points
net gain over Recent across all 384, with a positive paired 95%
lower bound. Any point miss is negative. A bound miss alone is
inconclusive. Repeat the same test for Rare as a comparison.
Use 5,000 paired resamples within the three bands, NumPy seed
4042, with indexes, coins and decisions fixed. Compare Walk with
Anchor and Unrelated on the 256 older cues and Tree with Rare on
all 384 as diagnostics. A better combined result need not imply
that a predecessor itself helps. These edited stories and the
earlier wins are known, so this tests preservation on this panel
only. It changes the indexed text, query position and protected
window together and does not isolate any one of them.
