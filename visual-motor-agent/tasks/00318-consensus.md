# Task 00318 · Should learning wait for repeated evidence of unfamiliarity?

The full 24-to-8 prediction check in [task 00316](00316-window.md) still marked seven familiar A episodes unfamiliar in the original aligned stream. These errors were isolated, but a single episode can supply hundreds of updates. Compare one prediction with votes from seven overlapping forecasts. Train one packed model per arm to measure the actual cost of the different assignments.

## Change only the mark that selects a writer

Start three empty slot sums. Use the same observed 24-frame visual key, the same frozen vm-00241 predictor at 960k as the familiarity probe, and the same maximum from [task 00315](00315-envelope.md). An observed 24-to-8 prediction error above that value supplies one vote for unfamiliar. **Single** uses the first such vote at tick 32. **Seven** uses a strict majority of the first seven such votes by tick 38. Seven spans the familiar display cadence. These correlated observations are not independent.

Apply the compatibility, free-slot and previous-writer rules of task 00314 to both. Count one key and one decision per 500-tick episode. Do not provide world labels or visit boundaries. Use the 816k aligned stream of task 00306, introducing D for 96k and then spending 240k each on Discs, A and D. Require Single to match task 00316 exactly on that stream. Verify the vote statistic and the corresponding changes before running expensive training. If no assignment differs, stop at the assignment result.

Start both arms from the same original vm-00241 weights and optimizer states. Use three packed sets of 15,808 private values, the winning rate from task 00309 and the one working Transformer of task 00310 with the same frozen vision. The frozen original probe can reuse the same model with its original vector values. It is computed separately in this implementation because its outputs never depend on the learner. Keep the initial six complete training windows out of **both** arms. At tick 38 apply one update on frames 7–38. Then apply one update per tick on the most recent complete window, ending at frame 500. No updates before the choice and no replay. This gives 463 updates per episode.

## Scores and decision

Use open 24-frame visual queries independently of the writing decision. With no occupied slot choose slot zero. Otherwise choose the highest cosine among occupied slots, as in task 00316. To avoid losing the starting skills while slots are empty, also report the independent suffix choice among all three views, including still-unused slots. **Use suffix as the primary readout** throughout so skills cannot be declared lost just because a slot is not eligible for the occupied-only readout. Never use future frames for a forecast choice.

Use 500, 3k, 6k, 12k, 24k, 48k, 96k and the other task 00306 readings within each visit. Add readings immediately before and after every episode with different assignments. Check accuracy of the individual views and any loss during A before D returns. Verify every writer, shared input, initial state, clock, idle state and common prefix. Independently replay the first differing episode in both arms.

Require Seven to retain 60% joint, 80% D and 45% food on all readings from 24k, including those immediately after disagreements. For a material gain require five points higher worst joint than Single from 24k. Also report any case where Single and Seven both succeed, the cost of skipping early windows and the number of additional frozen probes. No stopping for low scores. Stop on failed integrity or nonfinite results. This tests one known order with supplied episode starts. Reusing these episodes limits generalization. No closed exam.
