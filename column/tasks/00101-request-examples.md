# 00101 · Can a few chosen examples resolve hidden wiring ties?

**28 December 2026** · [C110](../00110-request-examples/README.md) · [C109](../00109-recombine-detectors/README.md) · [C94](../00094-asking-once/README.md)

C109 Search had 1,092 wrong choices tied at zero practice
errors when both required detectors were intact. Another
168 tasks could never be solved by these candidates. Test
whether requesting observations that divide the current
leaders cheaply resolves the first problem. Can a local
conflict tell the reader when to stop asking?

## Before and after a question

Pin C107 Last and C109. Use both groups of 48 layouts, the
12 new disjoint pairs per layout and all eight nonlinear
upper gates per pair. Rebuild Search and Scratch through
the same first 32 guesses and correctness reports. Retain
the entire candidate loss vector and original priorities.
Verify all prefix histories, selected functions and frozen
scores against C109. Never give the learner a target pair,
gate, representability flag or future answer. The reader
only sees the eight shuffled messages for Search or eight
two-bit raw pairs for Scratch. No state crosses tasks.

Offer rows 33–64 unlabeled, holding out rows 65–256 for
evaluation under every policy. This uses C109 data already
studied, with a new policy comparison. Commit each question
and its prediction before returning one correctness bit.
Recover the answer from it and update every candidate once.
No replacement or replay. Use the single first minimum
before each report and at freeze, as in C109.

- **Split** scores each available row by the smaller of
  the zero and one votes among all current minimum-loss
  candidates. Buy the highest score. Break ties by a fresh
  random row order each round, shared across trials on a
  pair. Ask even when the best score is zero.
- **Random** makes identical scans, including the split
  calculation, but buys the first row in that random order.
  Use fixed full-width scans over all 32 rows and candidate
  columns, masking inactive candidates and bought rows.
  Compare four extra labels for both policies on both
  learners. Charge the scans separately from extra
  correctness reports. A cheaper random reader could omit
  all screening.
- **Guard** takes a prefix of Search Split. Before opening
  the pool or asking again, freeze on a positive minimum
  or a single leader. Otherwise inspect the pool and stop
  if no remaining row divides the leaders. Use at most
  four labels. Score the resulting predictor even on a
  contradiction. Report costs as if run alone, including
  the screen that discovers agreement.

A positive minimum proves the clean data inconsistent with
the candidate family. Failure to find a conflict proves
nothing about the rest of the domain. A split that receives
either answer preserves some zero-error leader if any
existed. Thus extra contradictions can first appear only
on a unanimous prediction. Check this implication.

## Decisions before execution

At **four extra reports** require Search Split to make
strictly fewer held errors and solve strictly more complete
functions than Search Random in each group. Apply this
both across all tasks and separately among representable
tasks with multiple perfect fits after 32. Call the effect
on ties supported only if both comparisons pass. Apply
the same whole-group rule separately against Scratch Split
to assess transfer with matched label budgets but unequal
work. Count ties on either score as inconclusive. Report
paired layout wins and losses, deletion of any one layout,
and reversed prediction priorities. The latter leave
losses and question choices invariant.

- Score the same 192 disjoint rows and exactness on all
  256 assignments, accepting any grouping. Also use the
  strict subset whose four target raw bits never occurred
  through row 64, including the whole offer. Compare after
  zero, one, two and four extra labels, and descriptively
  against C109's full 64 reports. Count live errors on
  paid questions and the common prefix. Report tie counts,
  conflicts, intended pair recovery, gains, losses and
  unresolved examples separately by initial ambiguity and
  representability. Those strata are evaluator-only.
- Assess Guard's label and screening savings, missed
  contradictions, mistaken decisions, loss of exact solves
  or added errors, including on impossible tasks. Count
  how often each stop condition fires. No changes to the
  frozen bank. Check retention of C107 tables and forecasts,
  C109 prefix state and individual message interventions
  on the chosen answers after four rounds.

CPU only, at most four workers. Stop for leakage, unmatched
budgets, failed replay or retention, inconsistent separate
reconstruction or deterministic repeat mismatch. Keep nulls.
No result-based changes to learners or checkpoint choices.
