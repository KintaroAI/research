# 00009 — Should repeated evidence saturate?

**Date** 2026-12-27

## Context

In [Column 17](../00017-order-branches/README.md) both local tables could be correct
while the selector failed every paired test. The new table initially attracted openings
with early cues. Its prototype matched the old table's average timing by the fifth lesson.

## One change

Compare the same ordered-pair trace with each count replaced by 1 if the pair appeared
at least once in the opening. Apply this change to both prototype learning and selection.
Keep the traces of both directions distinct. Use the same branches, nearest-mean distance,
first-table tie rule, observable-error recruitment and update procedure as Column 17.

## Training and tests

- **Timing bias.** Teach XOR with A before B and XNOR with B before A. Teach five
  episodes of one rule, then five of the other, without replay. Each eight-tile opening
  has neutral tiles on both ends. Cues touch in training. The old block uses 1, 2, 3,
  4 and 5 neutral tiles before the pair. The new block keeps using 1, 2, 1, 2 and 1.
  Mirror both schedules to put the new rule late instead. Repeat both with the reverse
  curriculum.
- **Repetition counterexample.** Give XOR the sequence AAABBA and XNOR the sequence
  ABBAAA. These have the same ends, symbol counts and distinct ordered pairs. Their
  pair multiplicities differ. Match the five training positions across rules in this
  diagnostic so timing is uninformative at the final check. Use both curricula.
- **Evaluation.** Freeze just before the first new lesson and after each of five updates.
  For every pair of interior positions in openings of 8, 16 or 32 tiles, use those
  positions for A and B in the timing test and for the two Bs with the extra four As
  inserted outside them in the counterexample. This preserves the same numbers of
  neutral tiles before, between and after the cues in both tests. Evaluate every
  eight-tile input row in both rules. Pair credit requires both entire output rows correct.
  Score gaps separately, as well as the first table forced on its old rule.

## Decision

Stop on a changed inactive branch, failed reference check or inconsistent local associations.
Report the worst paired result after recruitment and the final result for every schedule.
Saturation passes the timing test only if all five post-recruitment checks are perfect in
every timing curriculum, including unfamiliar gaps. A failure on the counterexample rules
out using this compression everywhere. No tuning runs.
