# 00079 · Does the budget survive new return passages?

**2026-12-27** · [F00092](../00092-fresh-returns/README.md)

In the first two [F00091](../00091-quarter-parent/README.md) cases the
one-in-four rule saved 377–383 optimizer steps. One of those cleared
the 0.003 improvement target against Skip by about 0.00032. Check the
same targets on different passages regardless of whether the other
cases pass. Wait for exact verification of F00091 before training.

## Change only the text used during returns

Rebuild the same four three-learner states after 512 X excerpts
as [F00089](00076-parent-returns.md). Verify the exact starting
probes, hashes, clocks and next-character priors. Reuse the same
fresh return stream across all four cases to isolate the effect of
starting state on the comparison. Retain the same 16 alternating
visits of 64 excerpts, physical models, rates, tie order and evaluation
probes. Never reset the prior at the return or between visits. Never
update the models on the probes. Keep the closed exam sealed.

Replace both streams. Start with the 5,000 records of the data03
training shard beginning at row offset 20,000. Normalize as in
F00033. Use 512 disjoint blocks of 128 targets plus the single
preceding input character. G is GPT-4 text and X is GPT-3.5 text
with a and e exchanged. Check both the raw and changed passages
against the previous X and G material, the other training data and
open probes for arbitrary-offset matches of 128 or more characters.
Use the first clean blocks, dropping a whole block on a duplicate,
as in F00033. Shuffle G with seed 2913 and X with 2914.

## Same comparisons

Use the original Live, Skip and Quarter implementations. F00089's
Redirect is outside this question. Live lets the best learner take
the update. Skip spends no update when the protected parent wins.
Quarter spends one on each fourth parent win, carrying its count
across all visits. Always evaluate the three predictors. The models
see no labels or switch timing. The first 512 training excerpts
are recomputed once per starting state. No training replay within
a trajectory.

Repeat the [F00091 gates](00078-quarter-parent.md) exactly. Stop
for damage over 0.15 on any of five open tests at 128, in which
case the full comparison fails. Stop on nonfinite values or failed
data, parity or model checks. Require at least one third fewer
updates than Live, at most 0.01 extra overall loss against Live,
at least 0.003 gain against Skip and at most 0.03 added test cost.
All three returning story parents must qualify. Report the fourth
case with its absent Shakespeare parent separately.

Repeat every trained trajectory, compare weights, optimizer states,
all choices and losses and initial predictions. Report both schedules
even if the conclusions differ. This checks new passages within the
same corpus and spelling conflict. Shared initialization histories
and tests preclude an independent statistical claim.
