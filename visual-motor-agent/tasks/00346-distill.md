# Task 00346 · Can predictions from imagined contexts protect old motion?

In [vm-00328](../00328-buffer/README.md), the three-slot bank retained D and E but its pooled familiar key rejected every pure Discs window. Its motion predictor changed as it learned A. Use this adverse case to measure generative consolidation with no retained examples. This is a synthetic rehearsal branch, separate from the main no-rehearsal system.

## Single question

Does rolling a frozen teacher forward produce more useful protection than matching its predictions on random contexts with the same starting statistics? Compare both against the unchanged Three arm from vm-00328. Reuse that arm's opening, decisions, clocks, 32-update pending rule, inherited private AdamW, frozen vision, recording and current-window updates. Give both treatments the same teacher, input draws and extra loss weight. The original A/D/E/Discs frames and labels are unavailable to the generator at return time.

## Before the return

Over the final 24k ticks of vm-00317 Steady, collect population mean and standard deviation of the six input code planes for each accepted update by the familiar survivor (slot 3). Accumulate over windows and time at each of the 64 × 4 × 4 coordinates, with float64 sums stored finally in float32. Do not consult world labels. Save these two summaries and the pre-return slot 3 private values as the fixed teacher. Never retain a past example or its target in the learner. Count the teacher and statistics against the memory budget.

## At return

Every eighth applied update to that slot, count from one and do not rewind on rollback. Draw an independent standard normal tensor of shape (1,6,64,4,4) with NumPy default_rng([346, zero-based draw index]) in float32. Transform by the stored standard deviation and mean. Raw asks the frozen teacher to predict the following two planes. Roll first advances the teacher three times, shifting out two planes and appending two predictions each time. Both distill the next two planes and their decoded frames with one latent MSE plus one pixel MSE, added with weight one to the current loss. Use one combined gradient and one optimizer step. The teacher has no access to the open exam. A preliminary training-stream diagnostic suggested reduced temporal diversity after rollout. Report fidelity separately.

## Decisions

Score at 0, 500, 1k, 2k, 3k, 6k. If neither passes 60% paired A+D, 80% D, 80% E and 45% food at 6k, stop. Otherwise continue to 12k, 24k and then every 4k to 48k. Require all four floors on the seven late readings. Credit a protective effect if mean food gains at least two points over unregularized Three with A and poison each no more than one point lower. Credit the rollout specifically only if it also beats Raw on food by at least one point with those same guardrails. Report costs, label-free selection of summaries, discarded writes and leakage limits. Verify the synthetic generator, actual clocks, initial training, forecasts and open scores. Keep the closed exam sealed.
