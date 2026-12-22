# Task 00315 · Set the familiarity threshold from experience

The Absolute control of [task 00314](00314-familiarity.md) used an error threshold chosen after seeing the open examples. Can we set the threshold by the learner's own recent training history, without a calibration set, a new set of labels or replay? Keep all other familiarity and assignment rules fixed.

## Read a scalar before the test

From the original vm-00241 trajectory ending at 960k, take only the last 96k ticks of already incurred errors. That is 192 episodes or 90,048 complete examples, with no access to any subsequent training. The predictor learned on 24 visible frames and eight targets. For each update, use its latent plus pixel mean squared error before that step. Estimate the boundary without seeing a probe or using its results.

- **Maximum**, primary, takes the largest of those 90,048 values. This could be kept with one running maximum since the beginning of that period.
- **Quantile** takes the nearest-rank 99.9th percentile over the same period, guarding against unusual events. Use the full scalar trace here and state the memory cost.
- **Absolute** keeps the development setting of 0.125.

Use each threshold to mark a history unfamiliar only when the original frozen model's 16-to-8 error strictly exceeds it. The history used in the probe is shorter than the training window, so matching the error distributions is an assumption. No parameter tuning. Record the thresholds before generating new cases. Verify the training prefix and step bounds independently.

## Compare on new streams

First recount all 12 development schedules of task 00314, including exact parity with Absolute. Then apply all three methods to the same six block orders with new boards, a new motion recording and fresh random phases across the seven-frame clock. Use the vm-00290 episode counts. Draw D episodes 15000–15671, A episodes 11000–11479 and successive 500-frame Discs episodes from a new passive recording with seed 315. Choose the initial 24 frames at offsets 0–6 sampled from generator 315. Verify orbit separation. For every order the controller receives no visit or world labels. The episode boundary and the preexisting base model are available.

Use the same individual assignment, longest wrong run and open classification requirements as task 00314. Advance Maximum only with all 12 development passes, all six fresh passes and at most two wrong assignments per new order. Apply the same criteria to the secondary methods and report errors by world, slot occupancy and the worst streak even for failed methods. Report how many fresh orders are perfect. Verify inputs, scores, probe costs and all choices. No learning in this screening step. The closed exam stays sealed.
