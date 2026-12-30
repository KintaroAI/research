# F402 · Does sorting the past still help when the latest piece is known?

[F399](../00399-subword-ordercost/README.md) attributed 93.84% of
Child's gain over a shuffle to choosing the final piece. Now give all
methods the true last piece. Ask whether ordering the other seven
makes them more useful and how much a cheap backward search retains.

## Same stories and latest fragment

Reuse the same 3,840 open [F386](../00386-subword-confirm/README.md)
report windows and frozen [F390](../00390-subword-reassemble/README.md)
Child links for the eight touching pieces of 16 subwords in [80,208).
The only time hint is **which piece is last**. Remove that one from
the random presentation and keep it at the end. No other position,
target, document ID or reader likelihood reaches the sorter.

Use the integer directed edges from F390 unchanged. No teacher,
additional fit or threshold calibration. Break ties by presentation
slot, lexicographically for whole orders. Keep every story. F258 reads
the exact selected text and prices the same 32 real subwords [208,240)
in BF16 on GPU 1, showing only earlier true targets. Bind prefixes
before reading labels. Require exact replay of all F399 references.

## Interventions

* **Latest** reads only the known 16. **TrueLast** keeps the other
  seven shuffled before it. **True** gives the original full 128.
* **Search** scores the 5,040 permitted orders by the sum of all
  seven directed joins and takes the best. **Pin** preserves F390's
  unconstrained Child order except for moving the known piece to the
  end. This checks whether the constraint at search time matters.
* **Walk** starts at the known last piece and repeatedly prepends
  the best predecessor from those remaining. It uses 7 + 6 + … + 1
  scores. **OneJoin** selects just the best predecessor from seven,
  leaving the six earlier pieces in presentation order. These methods,
  Pin and Search give the reader the full 128 subwords.
* **Pair** uses only the two pieces chosen by OneJoin. At the same
  32-subword cost, **RandomPair** takes the immediately preceding
  shuffled piece in TrueLast and **TruePair** supplies the correct
  predecessor. Show effects against Latest and RandomPair, and the
  foregone benefit against TruePair. Only True and TruePair require
  earlier timestamps.

Report bits per target overall and on the first, next seven and last
24. Count correct predecessor and whole-order matches for full-length
paths, and compare Search, Pin, Walk and OneJoin on those same stories.
Also report Search minus Pin benefit and OneJoin minus Walk cost, with
positive reductions always favoring the named method. Disclose unique
saved edges consulted, candidate sums or edge selections, and prefix
lengths. F390 already computed the 56 possible directed scores. Count
what each selected read needs and avoid end-to-end speed claims.

## Decisions

Let G be the difference in mean bits between TrueLast and True.
Test **Search** against TrueLast with two requirements. Save at least
0.010 bits per target and at least 25% of G. Require paired positive
lower 95% bounds for both savings and savings minus 0.25G. The earlier
F399 estimate of G was 0.10436. If G is below 0.02, report insufficient
opportunity. Separately ask whether **Walk** saves at least 0.010 bits
and at least 80% of Search's saving. Apply the same lower-bound rules.
Without a positive Search saving call relative retention inconclusive.
Point misses are negative, interval misses alone inconclusive. The
other controls are diagnostics. Use 5,000 draws with replacement,
seed 4021 and percentile intervals. Pair methods, positions and
references within every story.

## Admission and limits

Verify F399, F390 and F386 fingerprints. Rebuild all eight-piece
inputs, random slots and earlier full, shuffled-final and latest
costs. Verify the three F399 references on 32 rows before admission,
and the positive opportunity using their fixed archived costs.
Test zero and planted edges, a deliberately greedy trap, known last
in every slot, tie order, changes to unused future inputs, caller
independence from the earlier ranks, and isolation of the first
target. Check exactness against an independent optimizer on at least
32 actual rows before scoring. Replay all results, independently
recover the selections on CPU and recount costs and intervals. Stop
on failed prerequisites, mismatched replay, changed weights or
nonfinite costs. No new training or closed data. Allow 15 minutes
per stage and 40 minutes total within the session clock.
