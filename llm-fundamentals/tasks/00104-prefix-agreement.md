# F00116 · Can two parts of the passage agree on when to commit?

**28 December 2026** · [F114](../00114-early-commitment/README.md)
dropped the trailing predictor after an eight-bit lead in the suffix.
On old G stories with i and o exchanged, 107 and 102 decisions to keep
the updated child were followed by a reversal. The original had won
the earlier prefix on 102 and 95 of those passages.

## One new decision, fixed before measurement

Use seed 2701, both orders and the final F111 Most systems at 65,536
H exposures. Keep all weights frozen. As in F112, choose the best
eligible original on the first 32 targets under Table 25. Compare its
prefix loss with the updated copy. Lower cumulative loss wins, original
on ties. Do not carry those losses into the posterior.

Start Adaptive on the next 96 targets at equal weights. Update the
weights after each observation using the likelihood assigned to the
observed character, with zero switching. **Agree** stops predicting
with the trailer only when a lead of at least eight cumulative bits
within the suffix favors the prefix winner. Continue evaluating both
through a contradiction. The first later agreement at eight bits can
still trigger release. The target that triggers release always uses
both. Never reopen on that passage.

I expect agreement to prevent most of the excess on G i/o while
retaining at least half of the possible savings. A failure mode is a
prefix and early suffix that both favor the same poor continuation.
Keep the F114 gates unchanged. Treat all F112 and F114 probes as
prior evidence and add a new held-out set. Repeat the loss and work
comparison for F111 Least.

## Controls

Keep Original, Current, Plain, Guard, full Adaptive and F114 Odds as
anchors. Check prior scores and decisions. Freeze two timing controls
from the F112 development set before applying them to later sets, per
order and learner. They receive no source or spelling labels.

- **Clock** commits to the suffix leader at the nearest integer mean
  duration of Agree, halves up. The original wins ties.
- **Hold** runs full Adaptive on a random subset and F114 Odds
  otherwise. Freeze the probability at (mean Agree − mean Odds) /
  (96 − mean Odds) on development, zero if both already run to the
  end. This matches the expected duration there without consulting
  the current prefix to decide when to wait. Use seed 2950 and separate
  order and learner indices for independent uniform draws in row order.

Score the controls only on later sets. For a separate timing claim
require lower maximum probe excess over Adaptive than both on the new
sample in both orders. Require their mean dual durations each within
two targets of Agree. Treat a larger mismatch as inconclusive about
timing at equal cost.

## Primary decision and stopping

Loss is bits per character on the 96 suffix targets. Require the
following on F111 Most in **each** order on **each** of F112
development, F112 confirmation, F114 confirmation and F116 confirmation.

1. Reduce H loss at least 0.03 from Original and stay within +0.03 of
   F109 Table Current on H.
2. Keep each old probe within +0.03 of Original.
3. Keep every probe within +0.01 of full Adaptive.
4. Use both suffix predictors on at most 48 targets on average.

Report per-probe durations and cached costs, plus F114’s two alternate
cost conventions. Distinguish agreement at the first crossing, agreement
only later and no release. Count decisions where the chosen predictor
lost on the remaining targets, by direction. Decompose excess loss over
Adaptive into contributions from these decisions. Inspect whether the
prefix and the first decisive suffix lead jointly favored a losing
predictor. Give exploratory 95% paired percentile intervals for Agree
minus Adaptive and Odds, using 4,000 passage resamples per probe with
seed 2951. Share draws across orders, rules and paired spellings.

Stop on leakage, mutation, nonfinite loss, disagreement with archived
anchors or a failed independent check. No training, closed exam,
threshold search, sample replacement or new variants based on scores.

## Actual streaming check

Implement single-passage incremental CPU inference with per-layer key
and value caches. Process the observed prefix once for every candidate.
Reuse both available states. Time through the last target, including
prefix routing, forecasts, weight updates and release. Validate emitted
losses, stop times and choices against the full-prefix causal replay.

Measure Adaptive and Agree on 16 new passages per probe in each Most
order, drawn with seed 2952 before inspecting scores. Use one CPU
thread, double precision, warmed models, four paired rounds and
balanced execution order within each round. Compare the ratio of
total elapsed times. Require at least 10% lower elapsed time in both
orders in the original and repeat before calling the observed CPU
saving meaningful. This is a separate implementation check. The main
test counts forward work. Report hardware, timing variation and scope.

## Inputs and reproduction

Use F101’s Gutenberg 100 grid and TinyStories data08 with seed 2949.
Select 1,024 S, 1,024 G and 1,024 H bases. Exchange i and o on a paired
presentation of each S and G passage. Reject any 48-character overlap
within the new sample, including between paired spellings, and against
the F114 history and its new rows. Use one offset per story and require
distinct normalized stories against data06 and data07 selections.

Use CPU double precision on new data. Score each anchor on the same
forecasts as its comparison. Check the source manifest, masks,
posterior decisions, costs and verdict independently. Repeat on
separately reproduced F109 and F111 states. Verify deterministic outputs
exactly and keep timing measurements separate.
