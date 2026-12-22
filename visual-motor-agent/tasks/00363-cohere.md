# Task 00363 · Require agreement among rejected observations before spending a slot

The 256-tick shuffled prelude in [vm-00347](../00347-decoy/README.md) consumed the only new predictor before F arrived. Test one extra requirement for recruitment on exactly that stream. Keep the adverse control and the clean [vm-00340](../00340-repack/README.md) arrival as reference points. The idea was chosen after inspecting vm-00347. A separate test will be needed to check transfer.

## One decision changes

For a block of 32 consecutive refused high-error observations, accumulate their normalized signature vectors. At the end identify the parent that the previous policy would copy, the high-error key closest to the current observation. Require the norm of the block mean to meet or exceed the norm of the parent's stored mean. Both are measured in the same feature space, with no world-specific thresholds. If the block fails, discard its sum and start another block. A break before 32 clears it too. Rejecting a block never changes the bank or keys. No prior observation is stored for retraining. Only the latest signature initializes an approved new key. The new statistic uses one temporary 4,096-element float32 sum, plus counters.

Otherwise follow exactly vm-00347, including prediction, update policy, F movie, arrival state, clocks, and promotion. No changes to the reader or the treatment of the two optimizers. No switch labels, rehearsal, or access to the closed exam.

## Evaluation

Keep the previous ticks, comparisons and floors. Check recruitment timing, parent, failed blocks, false allocations before F, mixed updates, any use of F-only data for existing predictors and the correct retained steps. Compare D+F after 500 and 6k F observations to both reference runs. Require no early allocation, no wrong or mixed permanent writes, actual confirmed F learning and at least 60% paired D+F at the end for both readers. Also require 60% A+D, 80% D and E, 45% food and 70% paddle. Inspect ball prediction. Stop at 6,256 even if the gate never opens, and report protection separately from acquisition. Audit all chosen blocks and rejections, training and the recorded scores.
