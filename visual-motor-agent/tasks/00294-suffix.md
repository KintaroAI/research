# Task 00294 · Choose a predictor using only the observed history

The controllers in [vm-00278](../00278-provisional/README.md) use a synthetic strip to suggest an early switch. Can two existing models supply a useful choice on real task pixels before the first new outcome? Return to the actual letter shift (A), substitution (D) and moving Discs tasks. Evaluate recognition separately from learning.

## One mechanism

Take the two frozen vm-00250 Reduced checkpoints at 0 and 96k. The first is the vm-00241 model after training on A and Discs. The second saw an additional 96k D ticks. Use the original frozen vision. For each 24-frame open history, let both models see just its first 16 frames and extrapolate the last eight already observed frames. Pick the model with the smaller mean squared latent error plus mean squared pixel error on those eight frames, with ties to the earlier checkpoint. Apply the selected predictor to the whole 24-frame history to predict eight future frames. Give the controller no world ID, outcome feedback, target, age, strip or previous route. There is no model update or experience log.

Compare the two constant choices, timing-shuffled choices (pool the two letter streams within each age and independently permute motion choices), the automatic choice, and an informed diagnostic that chooses the trained specialist on each letter rule and the original model on Discs. Measure the routing gap to the informed letter control. Check every future frame against the archived forecasts from vm-00250. Confirm separate coding of the prefix and verify pixels/latent scores. Check both rules across all seven ages on the same 128 boards, including the shared answer at +7 and +8 at age zero. Report food and poison on Discs at +8. Discs has no uniquely correct expert assignment.

## Decision

Use the 13,349 A/D conflicts at +7. Advance if the automatic choice exceeds both constant controls and the shuffled control by at least ten percentage points on joint accuracy, and passes the earlier 60% joint, 80% D and 45% food checks. A gap over five points to the informed letter control merits inspecting the age breakdown before training. Report first-use performance, the extra computation, the two full checkpoint copies, dependence on prior specialization and the cost of the shortened prediction context. Do not infer robustness under online learning. Stop on leakage, mismatched histories or changes to the full forecasts. Keep the closed exam unopened.
