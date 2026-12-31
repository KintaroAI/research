# F519 · Spend the same 280 locator scores on one, two or four trees

[F515](../00515-recsa-closer/README.md) solved 19 of 128
interrupted pairs with each of two tree layouts. Only ten wins
were shared. Is this useful when the reader gets just **one**
proposal chosen without knowing the correct address?

## Matched search and selection

Freeze F441's detector, locator and F444's 16K candidate vectors,
query and original normalized-mean binary tree. Use the same
128 F515 open stories with both placements and both edits.
A query sees only the visible prefix. Each placement uses the
same story seed. The two edits give identical search inputs.
No training, tuning or closed exam.

Compare three policies.

* **One** opens a content tree with initial beam 16.
* **Two** uses the content tree and one shuffle with beams of eight.
* **Four** uses the same two layouts, chronological and a second
  shuffle with beams of four. The shuffle seeds are 4825 plus
  row and 104825 plus row. The first reproduces F444's Gap seed.
  Use it even on Lead so matching does not require a placement label.

Nominally equal widths have unequal costs. There are 535–773
eligible mentions in each query and exactly ten binary levels.
A beam of four costs at most 2 + 4 + 8 × 8 = 70 query-vector
scores. Give each policy exactly 280 such scores per question,
split equally across its trees. Each tree first runs the
ordinary F444 beam. Include both intermediate and final
scores, single-child visits and repeated work across trees.
Count any score of a carried singleton again. Use every
remaining score to expand previously pruned nodes in that tree.
Take the deepest eligible node first, then highest already
computed score, then leftmost. Visit its unscored children
from left to right. Charge every child. If only one score
remains, stop after it. This spends the same number of actual
scores even when final parents vary in size. Report the ordinary
beam costs and hits separately so the effect of this extra
work is visible.

Each tree proposes its best scored final leaf, then the policy
selects the largest of those scores using the already charged
dot products. Break final ties by earliest mention, then tree
order. Index construction, topology and memory costs are
separate from query scores. Show actual work, distinct visited
addresses and the cost of testing all components. No speed or
incremental update claim. Small floating-point differences
between CPU scores and the archived GPU scan must not change
the winning aligned block under exhaustive ranking.

## One read and diagnostic comparisons

Use [F515](../00515-recsa-closer/README.md)'s unchanged Age4 reader.
At the supplied question each layer replaces the mean containing
the selected eight-ID aligned group by those exact items at
rotary slots starting 128 before the question. The original
group must be outside the exact band, otherwise fall back
to unchanged Age4. No cue or answer labels for selection.
Report Gap wins on both edits, correct first choices over all
10,000 names and other wordpieces, intact Lead wins, identical
Lead wins preserved and lost and new versus Age4. Count exact
block hits and fallback. For the diagnostic upper bound, score
each tree's own selected block separately. Count cases where
any component could win and where the final choice discarded
that win. These extra reader calls are for evaluation only.
Check that deployed scores match an actual single selection.

Compare with verified F515 Group, Shuffle, unchanged Age4 and
full Scan. Decompose failures into eligible block absent,
missing from final visits, scored but outranked and selected
but unsolved. Distinguish exhaustive Scan failures from misses
of its winning block by search. Never interpret Scan as a
ceiling on task accuracy. Report how many correct blocks and
solvable cases were available to a perfect selector using
F511 age 128 only after forecasting.

## Decisions

Primary comparison is **Two versus One** on Gap strict wins,
preferring each name to the alternative under its own edit.
Require a positive paired gain with lower 95% bound above zero,
at least ten more wins than unchanged Age4 with a positive
lower bound, and at least 90% of the same 83 intact Age4 wins.
Test Four versus One separately. Both must beat the single
wider tree to claim a benefit for both. Report each policy
against the original F515 Group arm on the same criteria.
A separate efficiency test repeats F516's 80% intersection
threshold for the same 27 Scan wins, preserving at least
90% of intact Age4 wins at less than half the Scan query
scores. Show the overlap and score count for each placement.
Bootstrap 5,000 draws of 128 complete stories with seed 5191,
keeping edits, policies and placements paired. A point miss
is negative. A miss only on a confidence bound is inconclusive.

## Qualification and checks

Bind the archives. Verify F441 masked inputs, F444 original
beam addresses and counts, and complete F515 Group and Shuffle
answers in both placements including the 19 + 19 Gap wins
with ten in common. Reproduce the full scan by exhaustive
leaf ranking. Check future isolation, eligibility, known-answer
and damaged controls, ties, costs including partial final
expansions, oracle versus actual choices, aligned-group
identity and decision thresholds. Require deterministic
finite scores and exactly 280 charged comparisons with
no repeated node expansion within one tree. Stop on a failed
prerequisite. Reproduce all scores in a fresh process and
independently audit search, cost, selection, outcomes and
decisions on CPU.
