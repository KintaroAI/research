# 00041 · Can balanced practice explain the advantage of disagreement?

**27 December 2026** · [C50](../00050-family-balance/README.md) · [C49](../00049-practice-selection/README.md)

C49's Disagreement policy sampled more families than Random and
improved forecasts at 32 and 64 bits on both logs. Does a simple
count of earlier queries achieve the same gain? Test one new
selection rule. Keep the estimator, feedback and scoring unchanged.

## Matched selection

Use the [C49 protocol](00040-practice-selection.md) and reproduce both
controls exactly. Reuse the two C47 logs of 429 shorter strings, C44's
frozen Infer operations at 1,278 trials and C48's six explanations.
Each of 32 paired permutations per log uses Random(49000+i) for i
from 0 to 31. These reorder existing observations. They supply no new
experience. Never use test outcomes or the simulator rule in selection.

Add **Novelty**. Screen the same pool as Disagreement. Only the raw
moves and requested edit are visible at inspection. Exclude edits
giving the same board under both readings. Group eligible items by
the proportional difference of their two word-count vectors up to
sign, using C48's definition. Include every available family, even if
it has no test cases. Select an item from the family with the fewest
previous queries among families with items left. Break ties by the
earliest remaining usable item in the shared permutation. Sample
without replacement. The whole order can be prepared before revealing
any outcomes. Require the same first query as the other policies.

Reveal the observed order, random exploratory choice and match bit
only for each selected item. Fit exactly as in C49. Charge Novelty
for screening the whole pool, computing family counts and ordering
items. It uses no forecast to select. Count candidate inspections,
disagreement scores, coverage, and report how many queries go to
common, neutral and rare families. Costs are logical counts per fit.

## Measurements and decision

At 8, 16, 32 and 64 useful bits forecast before the test edit on the
same 839 longer strings. Average expected binary Brier over the 12,685
conflicting edits and then across permutations per log. Report paired
wins, ties and losses, the fixed 75% control on the selected prefix,
confidence and error on informative and neutral cases separately, and
weight on the true rule. The 9,404 equivalent edits pass for everyone.
Full practice access is primary. Repeat C49's seven exclusions,
removing each test family before selection and scoring only that
family, combining disjoint test cases. Judge that transfer separately.

Keep C49's two later checkpoints and both streams. Count broader
coverage as useful if Novelty beats Random at all four comparisons.
Recommend replacing Disagreement only if Novelty also scores at least
as well as Disagreement at all four, beats its own Fixed on both logs
at 64 and satisfies C48's confidence checks there (informative above
62.5%, neutral below 62.5%). Require strictly lower mean Brier in all
four for a consistent head-to-head win in either direction. Otherwise
report mixed or tied results without claiming equivalence. Compare
32 Novelty with 64 Random on both logs before claiming half the
feedback. Apply the same four-way score comparisons separately to
excluded families. The earlier checkpoints diagnose onset only.

Stop on source or C49 control drift, missing coverage, leakage,
mismatched first queries, duplicated observations, invalid feedback,
changed frozen skills or verification failure. Stop after the planned
tests. No tuning or closed exam.
