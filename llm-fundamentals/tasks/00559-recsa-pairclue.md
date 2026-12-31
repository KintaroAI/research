# F571 · Can unordered subword pairs identify an earlier passage?

[F481](../00481-subword-pairpost/README.md) used pairs to
narrow long lists. Its questions followed the stored record
immediately. Test it on [F561](../00561-recsa-doublebank/README.md)'s
interrupted stories at 98,304 records per bank. The working
hypothesis is that unordered pairs identify a subject even
when the wording changes. Keep the tree and both trained
components fixed. No refit or closed exam.

## Search

Use the same 6,144 stories and both trials per story in F561
order. Store 128 subwords, skip 96, observe 96, predict the next
32 with outcomes revealed after each prediction. Resumption
time is supplied. One bank contains the exact source, the other
does not. Keep all answers, cohorts and source labels outside
search and prediction.

Tag each record with its eight rarest distinct letter-bearing
IDs using F471's fixed frequency table. Use smaller IDs to
break ties. Store each address under all unordered pairs
of its tags, at most 28. Keep the postings in address order.
Take the 16 rarest distinct letter-bearing IDs of the visible
question with the same rule and probe each pair, at most 120.
Use F481's compressed row representation. Rank matches by
descending sum of training rarity weights, then shorter list
and lexicographic pair order. Take lists in that order. Use
the midpoints of equal subdivisions for a partial final list.

Let B be the exact number of posting visits F561's Sample and
Mix would use on this question and bank, derived from the
eight rarest lexical clue frequencies capped at 16. Define
Sample order as those eight lists in order of increasing
bank frequency then clue ID, with the same sampled entries
as F561 sorted by ascending random priority within each list.

* **Half** spends up to floor(B/2) on pairs and spends every
  remaining visit in Sample order. This is primary.
* **Fill** spends up to B on pairs then finishes in Sample
  order. **Pair** uses only the pair portion of Fill.
* **Tags** replaces Half's pair visits with singleton tag
  postings for the same 16 query IDs. Visit lists in query
  rarity order with the same midpoint rule. Spend all remaining
  visits in Sample order.
* **Shift** uses Half with only the pair requests rotated
  by 1,536 questions within cohort and bank, holding B, the
  Sample lists, tree and all scoring inputs fixed.

Count duplicate visits in the budget. Require exact B for
Half, Fill, Tags and Shift on every trial. Pair may spend
less. Report source access without a visit limit for queried
pair and singleton lists, after the limit, and in the combined
postings. Score distinct reached records exactly as F561 by
the full lexical overlap, falling back to earliest unused
records to reach 16. Alternate with the same narrow tree,
tree first, skipping duplicates. Keep 16 distinct nominees
and select two by F548 Found at 3,072 steps. Use F546 Shared
to read them. Reuse F561 references and deduplicate repeated
offline views only.

## Costs and decisions

Charge 729 tree comparisons, all dictionary requests, including
misses, binary-search comparisons, posting visits, distinct
raw reads, fallback and lexical work separately. Include index
storage, training frequency table, build work and 16 comparator
inputs and two reads. Compare Half against both Mix and Sample.
Additional dictionaries and probes must be disclosed even if
actual visits match. No speed claim.

Require at least 120 net additional sources among 16, 60 among
two, .0015 present and .00075 balanced additional bits saved per
subword against each, with positive lower bounds. For missing
sources require at most .001 deterioration, lower bound above
−.002, and at most two percentage points more harmed forecasts
relative to Recent. Require a positive balanced lower bound over
Shift, positive point gains over Sample in both arrival cohorts,
and at most 110% of Sample's total lexical record scans. Point
misses fail. Bound-only misses are inconclusive. Apply the four
gain and missing safeguards separately against full Even and
RareKeys. Report the change versus Tags, Fill, Pair and Wide.
Use F561's 5,000 paired draws of 12 groups of 128 within each
chronological shard, seed 5612. Break out both cohorts.

## Checks

Pin F561, F471, the histories, models and fit exclusions.
Verify unique sources, exact prompt and answer exclusions,
the fixed rarity table and prior ranks, costs and prices on
at least 64 trials across both cohorts and banks. Check real
pair requests against exhaustive tag matches on small sets,
short lists, repeated tags, partial midpoints, priority order,
damaged requests, future corruption, cost and decision logic.
Require the supplied-source pilot to gain at least .02 and
beat rotation. Block on failure. Require fresh replay and
CPU audit of the index, allocations, search, reader from saved
prices, pair comparisons, costs and decisions.
