# Task 00306 · Does one misassigned episode destroy a skill?

[Task 00305](00305-spread.md) assigned 1,631 out of 1,632 episodes to the right slot in the original order. The one error came in the 28th A episode, where the D slot scored 0.6754 versus 0.6737 for the A slot. In task 00296 a single 500-tick episode could teach the other skill. Now apply the gradient updates. Test whether a small preference for the previous writer changes retention on this development stream.

## Change only the choice of writer

Repeat the 816k stream from [task 00296](00296-third-copy.md), with three initially identical full predictors and optimizer states from vm-00241 at 960k. Frozen vision, same 469 new updates per 500-tick episode. No replay, world names, spare skill labels, extra updates or switch notifications. Assume known episode boundaries. Build the Lag key from the first 24 images, using the frozen CPU encoder and no future information. The predetermined stream permits precomputing the decisions, since the encoder and keys never see model predictions or training outcomes. Independently check the decisions and the pixels in chronological order. Neither arm asks the Transformer to choose the writer.

- **Spread** uses the primary threshold rule from task 00305, including the same single error. Confirm exact assignment parity.
- **Guard** keeps the previous writer when an already occupied challenger improves cosine by no more than 0.05. Never veto allocation to an unused slot. Add each key to the sum that actually receives the updates. This is an exploratory threshold chosen after seeing the one collision. Verify how many decisions change.

At each evaluation, route each open 24-frame history independently with the current sums and counts. Give an empty slot the same chance as in training, using its untouched predictor. No previous-writer preference or mutation in evaluation. Measure all individual predictors as well as the suffix selector from task 00296 on exactly the same weights to separate assignment from readout. The assessment computes all predictions for comparison. A deployed key selector would evaluate only its chosen predictor.

## Test and decision

The two arms share an identical training prefix. Check weights, clocks, AdamW moments at visit boundaries and training losses before divergence. Retain the same audit and open tests as task 00296, including every scheduled reading. Add readings just before and after the known collision (349,500 and 350,000 ticks). Compare forced D and the other metrics through the remainder of A and the return of D. Abort on assignment discrepancies, drift in an idle copy, invalid data or failed verification. Keep the closed exam unopened.

Require 60% joint, 80% D and 45% food simultaneously at the four visit ends and every reading from 24k onward. Call an isolated error destructive only if Spread had at least 80% D just before and loses at least 30 percentage points of forced D in that episode, stays below 80% at the end of A and Guard remains at or above 80% there. Require Guard to pass the simultaneous thresholds and gain at least ten points of mean endpoint joint over Spread to advance. Separate failures where a skill remains in the weights but the key chooses badly. This is one known order and one seed. It cannot establish robustness to a different order, unsignalled boundaries or other kinds of input.
