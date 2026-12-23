# Task 00410 · Should a patch winner move with the image?

Test one change to [vm-00393](../00393-patchvote/README.md). A fixed rule gave each 8 × 8 patch to whichever of two predictors had lower error there on observed frames 17–24. If the winning predictor is better at drawing a particular object, moving its assignment along the estimated path might help. Leave the models, global pair, original forecasts, patch evidence, horizons and questions fixed. No training, world labels in the rule, future evidence for routing or closed exam.

## Transfer rule

Use the six saved vm-00391 checkpoints from 850k to 1M, exactly the three open sets and the archived vm-00393 pair images at +7 for A and +8 for Discs and Breakout. Verify the manifest and replay **Whole** (global winner) and **Hard** (winner per 8 × 8 patch).

For **Drift**, track each 8 × 8 tile in frame 24 back to frame 16. Among valid source tiles within 16 pixels along each axis, at two-pixel spacing, minimize summed squared gray-level error. Prefer the shortest displacement in a tie, then earliest old row and column. Only move a tile when matching it elsewhere reduces error by at least 20% versus the same location, with positive improvement. This also leaves unchanged backgrounds at rest.

Project the Hard assignment at each current tile by its observed displacement multiplied by horizon / 8, rounded to the nearest pixel with ties to even. Clip at image edges. In overlaps use the moving tile with the largest absolute reduction in matching error, then the lowest current raster index. Uncovered pixels use their original Hard assignment. Only the choice of predictor moves. Read its original predicted pixel at the destination. No optical interpolation or warping the output. Apply the same rule to all three worlds.

## Measurements

* Score exact A glyphs at +7, food and poison centers, ball and paddle within two pixels at +8. Report missed detections, six-check means, by-check rows, recording variation, and paired repairs and losses. Judge a primary skill (A, food, ball) promising if Drift gains at least two percentage points on average against Hard and wins at four or more of six checkpoints. Check the same criterion versus Whole. Require both comparisons on the same skill and at most two points lost on either other primary mean for a general recommendation.
* Did we move enough assignments to matter? Count moving tiles, projected pixels, changed model IDs, and examples with a change. Measure which choice picks the more accurate unrounded forecast at each future pixel, excluding exact error ties. Separate all pixels, pixels whose true value changed by at least 16 gray levels from frame 24, and changed pixels where the assignment differs from Hard. Report pixel MSE alongside the task metrics. These future-conditioned diagnostics never feed the selector. A changed pixel may correspond to an object leaving as well as entering.
* Verify all baseline scores, causal matching, geometry, collision handling, inputs and source hashes. Recount scores independently, inspect fixed examples, and publish the chart, offline comparison, video and code after review. This is one frozen run and one displacement heuristic, with repeated questions. It cannot establish a training effect, continual retention or a general limit on motion routing.
