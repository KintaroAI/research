# F400 · Return to an earlier name through a nearby passage

[F325](../00325-subword-suffix/README.md) could follow many edits
in the latest 64 subwords before a protected suffix, and very few
further away. [F392](../00392-subword-donor/README.md) found related
passages useful for average prediction. Can the reader use that
association to recover a particular earlier name?

## Retrieval and intervention

Use F325's 384 matched report stories. Keep their 96 most recent
subwords for the query. Each pair changes one earlier name and
nothing else. The next target is the same name. Keep candidate
names, true locations, pair membership and target costs out of
retrieval. Build one index with one spelling per story chosen
by an independent coin. Store all three earlier 64-ID fragments
per story along with 23,424 unrelated records. Use F386's 22,656
report fillers and 768 of F376's. Require disjoint canonical
documents. In the time stream assign one triple to each random
segment of 64 records, with random offset between 2 and 61.
Use independent address shuffling before building the indexes.
All queries come after all writes. NumPy seed 4001. The reader
can look up two predecessors by time. No story boundary or
segment number enters the selection.

Freeze F386's width-64 search, Two and Rare2 selection, with each
original acceptance rule. Use F258 to price the candidates from
the observed query. Evaluate these addresses with the two F325
variants of the earlier passage. Change the indicated cue after
selection while keeping the address and decision fixed. This is a
controlled intervention on what gets read. A win requires strict
preference for each version's own name. It is impossible if no
read text changed. The two candidate labels are used only for
scoring. For completeness rebuild both indexes after switching
all 384 names and score the two independent live routes separately.
Those routes can change for unrelated reasons.

## Compare reads at a single next target

* **Anchor** reads only the chosen 64-ID winner before the query.
* **Walk** reads its two immediate predecessors then the winner
  and query. No extra search and no check for story boundaries.
* **Unrelated** replaces both predecessors by two distinct random
  filler records. Exclude the winner. Use the same substitution
  for both spellings at fixed addresses. Match Walk's length.
* **Reverse** swaps the predecessors while keeping the winner last.
* **Known** supplies the actual most recent record as anchor and
  reads its two predecessors. This must reproduce F325 Full.
  Also replay Recent alone, Located and Suffix.

For missing predecessors at the very start use two reserved
filler records as padding and report how often. Score each policy
forcing the read, applying the original hard decision or applying
F392 Soft. At this one target Soft simply gives the full-prefix
reader 75% on acceptance or 6.25% otherwise, with the remainder
on the common suffix. There is no posterior update until after
scoring.

## Decision and checks

Primary comparison uses **Tree Soft** and fixed routes. Require
Walk to win on at least 20% of pairs, and beat Anchor and
Unrelated by five points each with positive lower bounds. Also
test these criteria for Rare Soft. Report forced and hard results,
literal differences, acceptance, true record availability, slot
of the winner, recovery by distance and the independently routed
pairs. Compute 5,000 paired bootstrap samples stratified by the
three name distances with seed 4002. A point miss is negative and
a bound miss alone inconclusive. Hold the index, coin decisions
and random controls fixed. This design tests one purposefully
balanced name task. It cannot establish everyday prediction gains.

Require the original F325 baselines, prior F386 feature and
decision agreement on 32 trials, address round trips and one
controlled intervention on a synthetic bank. Test route independence
from target labels, membership and content of each intervention.
Keep only open inputs. Stop on failed setup or mismatched replay.
Run on GPU 1 with two index builds and independent CPU recount.
Allow 40 minutes per stage within the remaining campaign.
