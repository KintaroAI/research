# 00019 · Which pair directions survive conflicting evidence?

**In progress · 2026-12-27** · [Plan](../tasks/00010-stable-directions.md)

## Goal

Can one learner recognize both ordinary order and repetition while ignoring a
usually correct distractor?

## Hypothesis

Pair direction can distinguish both families. Local consistency within each branch
may expose distractors whose ordering sometimes changes without a change in outcome.

## Method

Teach both cue families sequentially, with no replay. Compare counts, presence,
direction and directions stable within each branch. Check both families at every
update after the second branch appears. The experiment needs Python 3.10+ and the
standard library on CPU. Run `make test run verify`.
