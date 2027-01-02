# F623 · Where should 16 extra comparisons go?

1 January 2027. One CPU comparison, 42 minute cap. No training. Open evaluation only.
See the [campaign](../../MEMORY_SIX_HOURS.md) and [F622](../00622-e5-middle/README.md).

In F622, all required sessions survived the first cut on all 470 supported
requests, but their strongest passages sometimes disappeared. Another 46
questions lost a session between the middle and final selection. Extra
leaf reads could restore those sessions or admit distractors.

Keep the same frozen E5-base-v2 vectors, F615 120 WordPieces with eight
overlap, F444 Group ordering seed 610 at the visible cutoff and recursive
normalized means before seeing each question. Keep 32/16/8 groups of
eight/four/two in A, 40/16/8 in Early and 32/16/16 in Late. Score eligible
children only. Return four distinct records ranked by the best original
window, breaking ties by earliest record. Neither change spends more than
16 additional comparisons in the worst-case envelope for each request.

The primary target is at least 390/470 complete LongMemEval S returns,
with at most 127,185 comparisons across all 500 queries per widened search
and fewer than the F612 scan's 133,692. Report paired gains and losses,
95% intervals (20,000 question draws, seed 617), all/any evidence,
bytes and cached latency. A zero-crossing interval is inconclusive for
superiority. Retain 170 single, 300 multi including 14 over budget and
30 unsupported requests for work. Trace the six F618 early lost best
passages relative to three levels, the 46 A pair losses and displacements.
Run all four open panels, including rotated cues and the copy reader.
Do not claim generalization from these reused questions.

Before running, check F615 and F622 hashes, these cohorts, four reference
histories including a singleton, a damaged cue or branch, full opening,
tied scores and incomplete groups. Test known answers at both width
boundaries. Reject any changed input, baseline ranking, work count,
unrelated branch change, unsupported scoring change or discrepancy
with independent full-table replay. Requalify on setup change.
Stop if prerequisites fail. Do not tune on the results.
