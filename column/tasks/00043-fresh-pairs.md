# 00043 · How often do learners benefit from choosing their own questions?

**27 December 2026** · [C52](../00052-fresh-pairs/README.md) · [C51](../00051-borrowed-curiosity/README.md)

C51's reciprocal comparison favored keeping each learner's own
questions with a full pool on two pairs. One learner benefited from
borrowing in both later comparisons. Estimate the size and frequency
of this effect over **32 fresh independent pairs**.

## Draw fresh experience on both sides

Keep the [C51 protocol](00042-borrowed-curiosity.md) and its two
fixed pools. Assign pairs 0–15 to pool 0 and 16–31 to pool 1. Each
pool retains its 429 raw strings, edit addresses, availability,
frozen C44 operations, cue convention and 839 longer test strings.
For pair p, generate A and B from scratch using Python Random with
seeds 52000 + 2p and 52001 + 2p respectively. Each draws the hidden
reading, cue noise and exploratory choice as in C51 on all items in
practice order. No logged answers enter either fit.

Use C51's disagreement rule, six explanations, 32 paired tie-breaking
shuffles 49000–49031, full pool and seven family exclusions. Hold each
answer table fixed across those repeated measurements. Reveal the
order, exploratory choice and match bit only after selection. Swap
only selected IDs. Give every predictor its own feedback. At n answers,
a standalone borrower also needs n donor answers. Check that the same
two schedules occur once per side of each reciprocal comparison.

## Score and decision

Freeze forecasts at 8, 16, 32 and 64 useful observations before the
test edit. Use C51's expected Brier on 12,685 conflicting edits, with
9,404 equivalent edits passing separately. First average over shuffles
within each pair. The gain is swapped minus own, averaging both
recipients. Positive favors Own. The two members of a pair share
questions, and the shuffles share outcomes. Use the **pair** as the
independent unit. Count pair and individual wins, ties and losses,
including how often one learner benefits from borrowing while its
partner prefers its own questions. Show the distribution of gains,
pool means, question overlap, confidence, neutral and informative
scores and costs. Apply the same analysis to the excluded families
separately. Combine disjoint test cases as in C51.

Use the two later budgets for decisions, with 8 and 16 diagnostic.
For each budget compute a descriptive 95% percentile bootstrap
interval for mean gain. Use the same 20,000 bootstrap draws everywhere.
Start Random(52999) once. Per draw take 16 randrange(16) indices with
replacement from pool 0, then 16 more from pool 1. Average the 32 gains
and use sorted positions 499 and 19499 (zero based). The interval
describes new feedback conditional on these pools. Do not count
shuffles, recipients, edits or folds as independent replications.

Require mean gains of the same sign in both pools and intervals
excluding zero in that direction at both later budgets to support a
repeatable average advantage. Mixed evidence or an interval touching
zero is inconclusive. Judge the full pool first and excluded families
separately. Report individual exceptions even when the mean passes.
Stop on repeated answer streams, invalid draws or feedback, coverage
failure, schedule mismatch, leakage, source drift or failed independent
verification. Stop after this replication. No tuning or closed exam.
