# F421 · Should time guide the search or supply the neighbors after search?

[F416](../00416-subword-twotrees/README.md) tested two trees on randomly
interleaved passages. The second tree could not rely on runs from the
same story there. Use the [F407](../00407-subword-fallback/README.md)
and [F413](../00413-subword-freshnames/README.md) open banks instead.
Each queried story now has three consecutive records. Hold the short
view, memory contents, number of candidate scores and price fixed.

## Reopen the same past

Use F400's 384 pairs and F413's disjoint 192. Each panel has one
24,576-record bank. Both are previously studied open panels.
Keep F370 Random, the F386 Two price and refusal rule, F258 and the
160-subword fallback with Soft mixing. Do not train.

For each panel, its original random coin fixes which spelling of the
earlier name is stored when the bank is built. All records precede
the query. Placement within the bank is randomized independently
of chronology. Search and price with only the last 96 subwords.
The additional 64 before these appear only in the fallback and
overlap one bank entry. No search method can match that overlap.
Expose no story ID, cue label, candidate names, true location, order
within story or later outputs to search. Keep the chosen path and
its acceptance fixed for both spellings. Change only the name in
the visible input records and fallback. A strict win requires the
correct next name to be preferred in each version.

Search as in F416. Build **Grouped** with learned similarity at
width 64. Build **Time** at the same width on records sorted by
arrival, retaining physical addresses for score ties. **Dual** and
**Shuffle** split the same budget between Grouped and another tree.
Dual's second tree is Time. Shuffle's is the physical placement, a
random permutation of arrival order. Each method pays for 1,022
summary scores and 192 record scores, including repeated records.
Price two distinct candidates and select one. Charge both layouts,
shared text and keys, index builds, search, prices and both reader
views. Report each method's logical reader positions.

After selection, **Walk** reads the chosen passage and its two
immediate predecessors in arrival order. **Filler** replaces both
predecessors with F400 or F413 length-matched unrelated text while
keeping the anchor, price and fallback unchanged. Keep the shared
suffix after the three retrieved passages. Earlier spellings inside
a paired query are the only possible input differences. Count
*which* older names reached the reader separately from its wins.

## Compare under a fixed budget

For each layout, count strict paired wins by band. Pool the two
older bands, with 160–223 and 224–287 intervening subwords. These
384 pairs have the edited name outside both query and fallback.
Keep near wins as a guard on 192 pairs with gaps 96–159. Report
each panel separately and pool by story count. Resample 5,000 times
using seed 4211 within each panel and band, preserving all choices.

* Favor Dual Walk over Grouped Walk only for an increase of at least
  three percentage points on older pairs, with positive paired 95%
  lower bound. Demand a positive lead with positive lower bound over
  Shuffle Walk too. Three points is 12 additional older wins, about
  a sixth of Grouped's 71 older wins. Keep at least 95% of Recent
  wins overall as in F413.
* Secondary replication requires Grouped Walk to beat Grouped Filler
  by at least five percentage points with positive lower bound on
  older pairs and meet the same retention guard. This repeats a known
  positive control at the same reader costs. Compare Time Walk
  to Grouped Walk and the additional layouts descriptively.

A point miss is negative. Uncertainty alone is inconclusive. Hold
bank contents fixed in paired intervals. This cannot establish
effects on ordinary text, live rerouting or average mention rates.

## Before admission

Recheck F400, F407, F413 and F416 inputs, decisions, frozen
checkpoints and data. Require the original 384+192 complete pairs,
128+64 per distance band and a single changed spelling in each.
Reproduce 116+59 near wins with Recent, zero older wins without
the cue, 296+151 wins with all context, 329+164 with supplied
addresses and 163+82 with the known Grouped Walk. Check route
identity under address remapping and time permutations. Recreate
full history by walking from known final records, damage it with
filler and verify that missing cue pairs give identical input.
Exercise all widths, score ties, duplicate visits, costs and decision
boundaries. Verify in a fresh process and audit the paths, prices,
paired comparisons and decisions independently on CPU. Stop on a
failed check, missing stratum or campaign timeout. No extra seeds,
threshold changes or closed exam access.
