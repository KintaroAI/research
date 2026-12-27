# 00078 · Can an older learner update once per four wins?

**2026-12-27** · [F00091](../00091-quarter-parent/README.md)

The first [F00089](../00089-parent-returns/README.md) return trajectories
show a tradeoff. Skipping wins by the returning story learner saved
499–510 of 1,024 updates. Its overall cost was 0.01077–0.01393 bits
per character more than letting it learn. Forcing the update onto the
runner-up damaged the absent skill in two starts. Try one intermediate
rate. Start after complete verification of F00089.

## One change

Keep the same three predictors and their optimizer histories after
512 X excerpts in F00082 and F00085. Restore by recomputing these
initial trajectories as in F00089. Check the prior at the transition
and preserve it across all visits. Keep the identical 16 visits of 64
fresh excerpts each, alternating G (ordinary GPT-4 stories) and X
(GPT-3.5 stories with a and e swapped), starting with G. Shakespeare
stays absent. No replay within a run, source signals or forecast resets.

When the parent wins, count its wins from the first return onward.
Only on wins 4, 8, 12 and so on does it take a step. Skip the others.
Use no catch-up multiplier, decay on skipped updates or change in
learning rate. Keep the count across all visits. Other winners train
as before. Predictions always include all learners. No rate sweep.
Use verified F00089 Live and Skip as controls and require exact parity
with Skip through the prediction on the fourth parent win. Compare
the nonreturning parent separately, where no benefit is expected.

## Decide before measuring

Use the same 0.15 damage stop on all five tests at 128 and assess
again at 1,024. Stop for failed comparisons or nonfinite values.
Require each of the three G-parent cases to meet every condition:

- save at least one third of the 1,024 updates against Live,
- lose at most 0.01 bits per character online overall against Live,
- gain at least 0.003 overall against Skip, and
- lose at most 0.03 on any of the five tests versus the state
  before these returns.

Report per-source as well as overall cost and counts. A near miss
does not qualify. Compare exact weights, optimizer states, clocks,
scores and choices from two runs. This is a study of update counts,
not a measurement of energy, runtime or FLOPs. Every learner still
makes a prediction and the code can construct unused gradients.
The rate is selected from a tradeoff on the same short visits.
