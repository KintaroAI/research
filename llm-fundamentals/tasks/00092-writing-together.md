# F104 · Can two writers use each other's information?

**27 December 2026** · Shared starting point and test for two authorized
comparisons. [F103](../00103-writing-tree/README.md) found that averaging
two writers saved 0.01322 bits per character over the continued single,
but never separated diversity from confidence correction. Do the children
benefit if their frozen parent supplies its hidden representation?

## Training

Use the F103 68,801-parameter model after 16M Tiny Shakespeare targets,
seed 2701. Keep its weights and moments. Same opposing shifts, data,
order, learning rate, number of updates and per-writer row counts as F103.
Keep the closed exam sealed. Compare at 24M and decide at 32M.

1. Use the training assignments recorded in F103 when the better predictor
   got the row. Compare with a random permutation **within each batch**
   preserving each writer's exact exposure and optimizer clock. Average
   next-character probabilities equally. Check both alone. Include the
   continued single before and after temperature calibration.
2. Repeat both schedules with each child able to see the frozen parent's
   last normalized 48-dimensional state at each position, projected into
   the residual stream between the child's two blocks. Add a private
   zero-initialized 48 by 48 linear map without bias to each optimizer.
   A matched control projects its own detached normalized first-block
   output instead. Compare with no map and with the same trained map
   muted or supplied with the parent's state from a different passage at
   evaluation. Each representation sees only the history at that position.
   Freeze assignments across these interventions to isolate the effect of
   the message. No feedback from new winners to the schedule. Stop on
   leakage, invalid clocks, failed checks or nonfinite scores.

## Measurements and decision

Use the original 384 development and 384 open test windows. Fit a single
temperature on development only for each arm, with a common temperature
across its two distributions before averaging. Score both raw and
calibrated loss on the 96 real targets after an initial character and 32
prefix targets. Primary measure is mean bits per character on the separate
100 writing prompts with rolling 128-character context, predicting each
of 128 real characters before revealing it. Report paired 95% bootstrap
intervals over prompts. Reuse of open examples limits generalization.

Generate 128 characters per prompt, matching F103 uniform draws and 0.8
sampling temperature for the six pair configurations. Include single,
calibrated single (0.8 times its fitted temperature) and genuine continuations.
Randomize versions across nine masked AI readers so each sees exactly
one output per prompt. Show the true prompt only. Judge grammatical clause,
understandable thought, relevance and sustained continuity separately.
Also count complete known words, 12-character repetitions and training
copies of 48 characters or more.

To credit competitive training require 0.01 bits per character improvement
over random and the calibrated single (close to the F103 gain), with
paired intervals excluding zero. To credit a parent require 0.01 gain
over both corresponding controls on the competitive schedule, consistent
direction on random, worse with the link disabled and with mismatched
messages, and intervals excluding zero against the matched self control.
Use raw pair forecasts for these decisions. Check sensitivity to calibration.
Require a positive paired interval for understandable thoughts over the
relevant controls before claiming a writing gain. Report inconclusive or
negative findings. No deeper tree, automatic growth or extra seeds here.

## Exploratory follow-up after scoring

Most of the competitive pair's gain over Plain was on consecutive letters.
Test how far back the message needs matching text. No new training or
sampling. Keep each child's true 128-character history and replace the
parent's earlier context with the previous prompt's history at the same
step, preserving only its last 0, 1, 4, 8, 16, 32, 64, 96 or 128 characters.
Recompute all parent states on this hybrid sequence. The endpoints must
match Wrong and Parent. Measure the extra bits per character as agreement
grows, relative to Parent, on the same real 100 × 128 positions. This is
sensitivity to a mismatched input. An artificial join and distribution
shift prevent inferring a precise semantic memory length.
