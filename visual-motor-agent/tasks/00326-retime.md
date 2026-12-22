# Task 00326 · Can the same predictor recognize the rule at another speed?

[Task 00320](00320-tempo.md) found two errors in assigning short episodes without changing any weights. A familiar transformation looked unfamiliar under a change of speed. An isolated bad match to a slot with one observation also spent a spare. Separate these failures in a paired two by two comparison on the same 29 development conditions. No new training, samples, calibration, threshold search or closed exam.

## Test two decisions separately

Keep all 38 frames per observation, the actual visual key from frames 1–24 and independent open lookup based on that key alone. Reuse the controls, thresholds, boards, motion, clock schedules and all six orders from task 00320.

- **Last** uses the original predictor on observations 7–30 to score 31–38.
- **Retime** uses the same one forecast and the same error threshold from task 00315. Read the last five contiguous runs of identical images in the observed 38. If there are five and each of the three complete inner runs lasts at least four frames, present their images for 6, 7, 7, 7 and 5 frames. This puts the first change at the second starting phase of a seven-tick demonstration. Use the first 24 of those 32 images to score the last eight. Otherwise use Last. Apply the same test to every input. The first and last runs may be clipped. This retrospective check decides where a completed example would go. It does not predict the actual future clock.
- **One** commits an empty slot immediately as before.
- **Two** uses the provisional rule from task 00323, requiring two consecutive requests for a new slot after the first. Until confirmed, output that slot as the writer but freeze routing statistics. Unlike the rolling windows in task 00323, each request is based on another episode. Count unconfirmed writes even if a slot is subsequently used by a different world.

## Decision

With no change to admission, test whether Retime removes at least 90% of Last's false alarms on A at changed speeds, with at most one extra false alarm across the original conditions and no new mark errors on D or motion. Also report coverage by world and all clocks. Keep assignment scores separate. At each clock and in each of the six orders report assignment counts per world and longest consecutive error run under the best single slot permutation, assignments on the first three A boards, unconfirmed writes and counts of correct open lookups. A pass keeps the original criteria of 99% in every world, longest run at most two and 95% correct open identifications per world.

For each change of admission at fixed probe and each change of probe at fixed admission, report the difference in passes and mistakes. Advance the combined rule only if it passes all 48 original and at least 120 of 126 changed speed orders with at most half the changed speed mistakes of Last with One. Prefer a simpler passing rule. Stop on any input or control mismatch. Independently reconstruct exposures, forecast errors, keys, decisions and scores. The original boards and orders are reused across clocks. Treat this as a mechanism check. A fresh trial must follow before claiming transfer.
