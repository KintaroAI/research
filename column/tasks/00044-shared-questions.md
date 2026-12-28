# 00044 · How much practice can two predictors choose together?

**27 December 2026** · [C53](../00053-shared-questions/README.md) · [C52](../00052-fresh-pairs/README.md)

C52's independent lists overlapped by 78.75% at 64. Can shared
selection reduce distinct requests while keeping the advantage of
personalized practice? Does reserving the final eight choices help?

## Change only who selects the next question

Replay C52's same 32 pairs, 16 per fixed pool. Keep both answer
tables per pair (seeds 52000–52063), 32 common orders 49000–49031,
429 practice strings, edit addresses, frozen C44 operations, feedback
rules, private six-hypothesis fits and 839 test strings. These are
matched comparisons on reused experience. Give each learner exactly
64 usable answers per fit, without replacement. Use only open probes.

- **Independent** reproduces the two C52 own schedules and predictions.
- **Shared** chooses each question for both by the arithmetic mean
  of their two current disagreement scores for each available signed
  difference. Evaluate each score with that learner's own past answers.
- **Hybrid** follows Shared exactly for 56, then forks the two remaining
  lists. Each learner chooses its own last eight under Independent.
  They may choose the same items. Neither sees the other's choices
  during these eight steps.

Break ties by the first remaining eligible item in the common order.
Both learners commit to their next questions before either answer is
revealed. Each fit receives only its own event order, exploratory
choice and match bit. Shared requests can indirectly convey something
about the partner's earlier answers. Report costs for both selectors,
each learner's answers, and distinct requested IDs per pair.

## Evaluate once at 64

Primary outcome is expected Brier on the 12,685 conflicting edits
with the full pool. Score equivalent effects separately. Repeat with
each of seven test families excluded as a secondary diagnostic,
combining disjoint test edits and averaging costs per fit as in C52.
Include informative and neutral scores and confidence. Match the
C52 independent paths and scores to the archived control.

Measure the extra loss of Hybrid versus Independent, Shared versus
Independent and Hybrid versus Shared. Positive means the first
has higher error. Average shuffles within pairs. Count lower, equal
and higher errors separately for pairs and individuals. Report split
pairs, worst individual losses and the number exceeding the margin.
Compute paired mean differences and descriptive 95% intervals using
C52's exact 20,000 stratified resamples of pairs. Do not pool shuffles,
learners or folds as independent observations.

Use a working tolerance of 0.0005 Brier, about one quarter of C52's
0.001965 full-pool gain over swapping at 64. This is a research
choice. A shared policy preserves average quality if both pool means
and the interval upper endpoint are below that tolerance versus
Independent. If both means and the lower endpoint exceed it, mark
the cost too large. Otherwise the comparison is inconclusive.
Require lower mean distinct requests in both pools for a saving.
Judge whether the eight private choices help against Shared at zero
using the same direction rule. Report the raw differences even when
inconclusive. Do not infer a guarantee for individuals or lower
compute cost from an average or a reduction in distinct requests.

Stop on source drift, mismatched controls, insufficient coverage,
feedback leakage, diverging shared prefixes, failed independent
verification or after this comparison. No tuning or closed exam.
