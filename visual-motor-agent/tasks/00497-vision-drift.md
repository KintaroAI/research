# Task 00497 · Can changing vision alone break a frozen predictor?

Use existing weights only. This small probe addresses one part of the
[deferred comparison](../ARCHITECTURE.md#deferred-test-of-forgetting-with-frozen-and-live-vision-2026-12-20).
The [vm241](../00241-discs/README.md) predictor had acquired A and Discs at tick 960,000.
Keep that one Transformer fixed throughout. Its original encoder and decoder came from
[vm222](../00222-duration/README.md) at 80,000 updates. The [vm437 Clean](../00437-board-vision/README.md)
continuation updated both halves on cursor boards without either old world. It also
changed the objective and optimizer. This is a compatibility test using an existing
specialization run. It cannot estimate the cost of live vision when a predictor also
learns, or distinguish the causes of any change in the visual weights.

## Frozen interventions

For each Clean snapshot at 500, 3,000 and 20,000 visual updates, evaluate the original
pair, the newer encoder alone, newer decoder alone and both newer halves. Reuse the shared
baseline. Preserve the original continuous code, six observed clips, direct two-clip
prediction and residual addition. No learning, selection, replay or parameter adjustment.

Use the same open inputs as vm241 and no others. For A, test 128 held-out permutations
at seven display ages, scoring 14,336 glyphs at +7. For Discs, use recordings 1001, 3001,
3002 and 3003, 256 histories each, scoring 2,048 solid food centers and 2,048 checkered
poison centers at +8. Keep the closed exam sealed. Reproduce the original pipeline first.
Require original forecast and optical scores for letters and food within 0.1 percentage
point of the archived vm241 counts, and no more than one gray level of pixel disagreement
at the measured frames. Stop on a mismatch and check the implementation and precision.

Predict only from the 24-frame histories. Separately reconstruct the eight true future
frames to check the visual interface itself. Also score the latest repainted observation
held still, raw copying and the actual answers. Report exact letters, clear hits, whole
pages, detections within two pixels, missing detections, and a stricter food center and
painted area check alongside the template measure. Preserve paired outcomes for each
letter and each food center. Show the same examples across interventions. Use one fixed
example per open recording for the viewer and video, starting with its first test row.
No example selection using forecast quality.

## Decision

For A and food separately, compare both newer halves to the original pair at 20,000.
The vm241 threshold of at least ten percentage points lost on the matched forecasts
counts as substantial. If true-future reconstruction simultaneously loses no more than
two points on that same primary measure, call it a forecast failure despite preserved
recognition. Otherwise report the two changes separately. Do not attribute a decline
to predictor weight changes. They are forbidden here.

Show all earlier snapshots and both individual swaps. At each snapshot report whether
changing just one component already costs ten points. A large mixed-pair loss can reflect
a mismatch between encoder and decoder. It need not imply failure of the intact new pair.
Track retained, lost and newly correct targets by matching to the original forecast and
original reconstruction separately. Report both worlds even if only one passes. Verify
the scores independently, publish the open measurements, offline viewer and video, and
record all version and checkpoint checks. No new trial in response to interim scores.
