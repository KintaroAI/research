# 00017 · Can earlier cues protect conflicting local rules?

**In progress · 2026-12-27** · [Plan](../tasks/00008-order-branches.md)

## Goal

Can a small local cell switch between opposite consequences of the same input
after learning one rule and then the other without replay?

## Hypothesis

Remembering the order of earlier cues should separate two rules on unfamiliar
delays. Counting adjacent events may work only at familiar delays.

## Method

Give each rule five demonstrations, reversing the curriculum in a second deterministic
check. Test a shared table and three two-table learners with different context features.
Require complete recovery on paired input rows in both rules at unseen cue separations
and longer delays. Check the old branch independently of selection.

Run `make test run` with Python 3.10 or newer. The experiment uses only the CPU and
standard library. Results go to `~/data/research/column/exp_00017/001_order/`.
