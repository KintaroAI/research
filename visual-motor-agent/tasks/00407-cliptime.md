# Task 00407 · Are letters lost when four future frames share one code?

In [vm-00391](../00391-tencontest/README.md) T4 read 75% of letter rule A at +7. The same target pages yielded 8% accuracy after seeing the current page once, over 98% after three to six views, then 53% just before the next change. A single four-frame grid must represent different pages at +5 through +8 on views 1, 2 and 7. Check whether output packing contributes. Leave the input history alone. No spatial selection or draft feedback in this test.

## Test

Use the 1M T4 weights, the same 24 observed images, the frozen 80k vm-00222 codec, eight joint future frames per pass, and the established 128 open A boards at seven ages. Hold the closed exam out. Compare 4, 2 and 1 distinct future time steps per grid. Preserve all eight targets. For two, expand each pair as [a,a,b,b] into the same four-channel visual interface. For one, repeat each image four times. Average the repeated output channels for each tick. For four retain the original order. Use normalized latent and pixel squared error on the expanded blocks. Score only after collapsing to real time.

First pass the true future through vision in each format, without a Transformer. This reconstruction control sees the answer and cannot be used for picking predictions. Separately, make actual forecasts. Use two, four or eight output grids accordingly. Expand the original two future time embeddings by copying each for its positions, adding a small fixed centered offset along the original time difference to break ties. Leave the original six observed positions untouched. Keep all other parameters, heads and layers. Report added parameters, code size and the difference in work. More output tokens and repeated-channel averaging are part of this intervention. It is not a pure test of model capacity.

Continue on the same 24,000 fresh A ticks per format. Use board IDs 20000–20047 with the usual seven ticks per shift. Check against the training and open pages up to rotation. Use a fresh AdamW for each arm, 0.00003 without decay. Update once per 32-frame sliding window within each 500-tick board, omitting the 31 windows crossing each reset. No replay or learning during evaluation. Check at initialization, 500, 3k, 6k and every 3k through 24k. Compare with the equally continued original. This is a single-checkpoint adaptation on A, not a new multiworld life.

## Readings

Primary is mean exact +7 letter accuracy on the original boundary views 1, 2 and 7 over the six late saves (9k through 24k). Look for at least 5 percentage points over four, ahead at four or more saves, losing at most 2 mean points on the original steady views 3–6. Keep the groups fixed across treatments. Report each view, exact whole boards, overall letter accuracy, four open recording splits, visual quality and the matched input/control; inspect +1 through +8 and boundary errors. Check paired repairs and regressions. Do not claim the input codec is exonerated or that any change generalizes to motion.

Validate hashes, exact replay of the original T4 +7 images at initialization, packing and timing, frozen vision, gradient/update behavior and denominators. Independently count saved answers. Produce images, video and offline examples. Two independent readings, documentation, commit, tag, verify, push and verify remote.
