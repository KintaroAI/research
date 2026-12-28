# 00042 · Does a predictor benefit from choosing its own questions?

**27 December 2026** · [C51](../00051-borrowed-curiosity/README.md) · [C50](../00050-family-balance/README.md)

C50 found that choosing where likely explanations disagree beat a
policy that samples every family evenly. Is a good schedule enough,
or should a predictor choose in response to its own feedback?

## Intervention

Keep C50's two C47 logs, frozen C44 operations at 1,278 trials,
six C48 explanations and C49 disagreement selector. Every candidate
has the same raw 14 moves and edit address in both streams. Only
differing boards qualify. Both selectors start from the same prior
and see the same eligible pool. Use the 32 existing permutations
Random(49000+i) per log, sampling without replacement. Keep the
seven separate family exclusions, filtering before selection.

A is the original stream. For each seed, create one independent
stream B using the same simulator rule. In C47 practice order use
Python Random(51000+seed) and draw randrange(2), randrange(4),
randrange(2) for hidden reading, cue draw and exploratory choice on
each of the 429 items including those skipped. Reuse this stream
across shuffles and folds. Only the simulator uses the true rule.
Reconstruct the match bit from the boards. Reveal only the event
order, exploratory choice and match bit after a query.

**Primary** compares the predictor on A choosing from its own feedback
with the same predictor answering B's questions. In both cases it
learns only from A's feedback on the queried items. No donor weights,
forecasts, answers or scores enter the recipient's fit. Reproduce
C50's Disagreement trajectories and scores on A exactly.

**Reciprocal check** evaluates the same two schedules on B in the
opposite roles. At each prefix compare the mean of the two own scores
with the mean of the two borrowed scores. Both sides then use the
same two schedules, one per stream, with exactly the same total
allocation across families. This diagnostic uses no new outcomes.
It distinguishes the benefit of matching questions to one's history
from simply getting a better schedule on one log.

## Measurement and decision

At 8, 16, 32 and 64 useful bits forecast before the test edit. Use
expected Brier on C50's 12,685 conflicting edits from 839 longer
strings. The 9,404 equivalent edits pass either way. Average over
the paired shuffles per log. Report paired wins, ties and losses,
informative and neutral behavior, posterior mass on the real rule,
and the fraction of query IDs shared by the two prefixes. Record
candidate inspections and variance calculations for each schedule.
At budget n, borrowing as a standalone policy uses n donor answers
in addition to n recipient answers and needs two learner states.
Reusing the two fixed streams is an offline comparison. Shuffles are
repeated measurements on the same evidence.

Lower error is better. Require the same direction at 32 and 64 on
both logs for a consistent primary win. Attribute a benefit to
matching the learner's own history only if the reciprocal mean also
favors Own in all four comparisons. Apply the same consistency check
for a Borrowed win. Otherwise report mixed or tied evidence without
claiming equivalence. Judge excluded families separately, scoring
each longer string only under its family's exclusion. Inspect earlier
checkpoints for onset. Keep C50's Fixed control on each prefix.

Stop on source or control drift, mismatched starting choices, invalid
feedback, answer leakage, insufficient coverage, unchanged schedules
across every shuffle, changed frozen skills or failed verification.
Stop after the planned comparison. No tuning or closed exam.
