# F347 · Can late entries compete at fixed cost?

[F341](../00341-subword-forest/README.md) found just 209 of 900
available top-ten hits in its six youngest trees, against 610 with
whole-bank grouping. New trees enter a beam whose members have
already survived repeated comparisons. Test whether reserving a place
for their best candidate for three levels improves recovery without
materially reducing total recall. No training. Keep the closed exam
sealed.

## Same records at different ages

Use F341's 98,304 frozen packets, source positions, 768 queries,
48 galleries and FP16 Regroup index construction. Evaluate the pinned
nine-tree view after 256 batches of 384 records and before the last
eight merges. Rebuild the nine grouped trees directly from their own
ranges. The sizes in batches are 128, 64, 32, 16, 8, 4, 2, 1 and 1.
Verify that the unrotated trees reproduce the published snapshot.

Repeat after starting the sequence of batches at offsets 0, 43, 85,
128, 171 and 213, wrapping around. Each group retains chronological
order in its rotated input. Keep original positions for scoring and
never alter a packet. The last six trees together cover 32 batches.
These six tail windows are disjoint. Each tail reappears in the
oldest tree when the rotation shifts by 128 batches. Compare retrieval
of the **same records** as late and old, with unchanged queries and
top-ten targets. This changes the competing records and grouping within
a tree as well as entry depth, so it cannot separate their effects.
These rotations are a controlled diagnostic on one reused bank.

## Five policies on every snapshot

Follow the F341 width-16 search by remaining depth, expanding both
children of retained nodes and both children of entering roots. Resolve
score ties in visit order. Only the six youngest trees receive special
treatment. Their first round is the one that scores their two children.

* **Plain** takes the highest 16 scores globally as in F341.
* **Three**, the primary test, protects the best candidate in each
  eligible tree during its first three rounds, then fills remaining
  places by global score. Protection consumes ordinary places. Return
  survivors in score order. There are at most four protected places
  at a time. The shortest tree has seven rounds, leaving at least four
  rounds of ordinary competition.
* **One** limits the protection to the first round to test whether
  admission alone suffices.
* **First** protects the first visited child of each eligible tree in
  place of its best, for the same three rounds. This checks whether
  giving the new tree any place is enough.
* **Gap** uses the same three rounds but reserves no places. Add the
  positive part of a child's score minus its sibling's score to that
  child's score for this round only. This cheap alternative helps a
  distinctive candidate without shielding a weak pair.

At most 16 survivors per level including protected candidates. Require
382 internal and 48 leaf comparisons for every query in every arm.
The 430 total and the 393,472 message bytes before directory positions
and codebook references match F341. Report extra selection work. Read
only visited messages. The router receives no markers, full rankings
or top-ten membership. After routing, decode only the 48 selected
leaves for final scores. The evaluator searches the entire frozen bank
once for comparison.

## Decision

Use F341 fractional top-ten overlap including repeats with 1e−9 tie
tolerance. Pool recovered and available mass across the six disjoint
tail windows for **late recall**. Compute overall recall on all queries
and rotations with equal weight. Compare primary Three against Plain.
A five-point gain recovers about one ninth of the original late deficit.
Allow at most one point of overall loss, smaller than the uncertainty
of the original 58.32% estimate.

Require a gain of at least five points in late recall, a positive 95%
paired lower bound on that gain, and an overall change at least minus
one point with a lower bound at least minus one point. Also require
Three to beat First on late recall with a positive paired lower bound.
Point failure is negative. Passing all points with an interval miss is
inconclusive. Otherwise pass. Resample the original 48 galleries 5,000
times within orientation and keep all six rotations of a query together.
Recompute the ratio within each draw. Publish paired differences with
One and Gap as diagnostics, plus the six separate tail trees, the
matched old placements, whole-bank F339 retrieval and branch survival.
A pass would establish local progress. It need not recover the original
90% overall retention target.

## Qualification, limits and verification

Before scoring, require upstream hashes, packet and query parity, full
top-ten agreement, exact F341 layout and Plain paths, and a positive
support count in each tail tree of each rotation. Validate all six
permutations and the paired records. Exercise delayed entry with a
known route and a damaged version on real vector dimensions, stable
ties and fractional metrics. Check the three-round expiry, simultaneous
entry, an unprotected late run, counts and bootstrap decisions. Block
scoring on a failed prerequisite. Any nonfinite result, mismatched
replay or timeout is inconclusive. Verify a deterministic CPU replay
and independently recount paths, full-bank memberships, changes and
intervals. Use one CPU thread, a 12 GB address-space cap, 2,400 seconds
per command and 90 minutes total.
