# 00077 · Would a learner's own winning errors warn about forgetting?

**2026-12-27** · [F00090](../00090-personal-alarm/README.md)

[F00087](../00087-smaller-shifts/README.md) saw serious forgetting after
an i↔o exchange with no alarm. Seven of the eight misses at the 0.03
limit never crossed the pooled threshold even once. If the two learners
normally win on text of different difficulty, pooling their errors may
hide a change in one learner's performance. Test only this explanation,
using archived pre-update errors. These examples informed the design.

## Change one reference distribution

Use the [F00081](../00081-third-branch/README.md) pooled rule unchanged
as the comparator. For each completed excerpt, record the winner (lower
mean pre-update loss, Live on a tie) and the winning loss in bits per
character. For any 128 losses define the threshold as their mean plus
the larger of 0.10 and three population standard deviations.

At excerpt t the recent readings are t−3 through t. The prior history
ends at t−4. The pooled rule compares the four-reading mean with the
threshold from the last 128 prior winners, regardless of their identities.
The personal rule makes only the following substitution.

1. For each learner appearing in the recent four, take its last 128 wins
   through t−4. Use the threshold from those 128 losses for every recent
   win by that learner. None of the four recent readings enter either
   reference, even if the same learner won repeatedly.
2. If that learner has fewer than 128 prior wins, use the pooled threshold
   for those wins. Count all such windows and report how often a full
   personal reference was available. Neither detector can score the first
   131 readings in a new paired history. Thereafter score every window,
   including windows with a cold learner. No shorter variance estimates
   or skipped streaks.
3. For each of the four wins subtract its threshold from its loss.
   Average these signed differences. A strictly positive margin advances
   the streak, any other value resets it. Latch the first fourth
   consecutive positive margin. Keep measuring through the end of every
   trace. Overlapping windows share data.

Use only completed excerpts and available learner identities. No replay,
sources, spellings, switches, probe scores or phase boundaries within
either rule. Neither alarm intervenes. Run on CPU with no training,
no parameter search and no access to the closed exam.

## Checks before interpretation

In both SG and GS, inspect the entire paired Winner histories of
[F00064](../00064-local-split/README.md),
[F00067](../00067-second-opening/README.md) and
[F00072](../00072-ordered-split/README.md), including returns. Require
silence starting from the first eligible window. Extend the matching
prefix separately for each continuation, without resets or boundary flags.

* From F00064, require silence on the full 6,144 ordinary H excerpts
  of [F00068](../00068-third-text/README.md). Repeat with all eight
  spellings in F00087 for 512 excerpts each. Plain H is the identical
  first 512 of the long H trace, counted once for the short comparison.
  The known a↔e control should trigger within 16.
* From F00067, use the two **original pair** controls in
  [F00085](../00085-second-window/README.md) for 512 each. Require
  silence on ordinary H and an alert within 16 on a↔e. Exclude the
  later three-model trajectories.

Verify that the pooled detector matches the known controls and the
earlier F00087 timings and margins. Stop on a data, lineage or
implementation mismatch. A warning on a familiar prefix fails the
control and preempts any subsequent decision. Show subsequent evidence
separately for diagnosis, without credit for a new alert. Measure every
condition even if the personal rule fails.

## Decision and limitations

Keep controls separate from the 12 F00087 stress trajectories. For each
of the two strict damage cutoffs, 0.03 and 0.15 bits per character, use
the largest increase on the four earlier routed tests after 512 updates.
A damaging continuation needs an alarm by 16, otherwise report it as
late (17–512) or silent. Any alarm on a continuation within the limit
is false. Report both alarm timings, longest streaks, margins and
changes in classification. For preempted continuations give no credit
for correct silence or early detection. Report F00085 damage separately.

Require all control checks, no new false alarms and retention of every
pooled hit before calling any improvement useful. The primary test
also requires recovering **both i↔o misses by 16**. Report full
reliability separately at each cutoff, requiring all controls, timely
hits on every damaging stress case and silence on all others. No
follow-up threshold choices on these scores.

This is a retrospective association with harm at one endpoint. Earlier
detection does not establish that intervention would protect either
model. Count overlapping prefixes and repeated spellings as paired
comparisons. Independently reconstruct thresholds, eligibility,
winning identities, margins and decisions, repeat the calculation
exactly and archive a portable viewer, measurements and checksums in
`~/data/research/llm-fundamentals/exp_00090/`.
