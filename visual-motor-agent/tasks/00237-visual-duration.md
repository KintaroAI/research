# Task 00237 · Can longer visual training sharpen the edges?

The owner asked whether training the encoder and decoder for longer can help. Continue the shared 64-channel, four-frame [vm-00219](../00219-print/README.md) training from 40k to 80k updates. Leave both ongoing Transformer comparisons untouched.

## Isolate duration

One training seed, same architecture, same training split, same equal batches of 16 clips per world and same temporally weighted squared error. The optimizer moments were omitted from the 40k save, so replay the identical vm-00219 trajectory through 40k. Match the input hashes, all 40k clip selections, loss trace and each saved model exactly before proceeding. Continue with the same AdamW moments at the existing 0.0001 rate. Extend the draw sequence from the original generator on those same three tapes. Save each 10k and preserve the final optimizer for any later continuation. Start no new predictors.

## Frozen comparisons

Use [vm-00221](../00221-width/README.md) inputs, 64-channel scoring and thresholds unchanged. Compare 40k, 50k, 60k, 70k and 80k. Use the endpoint for the primary comparison. Report per-world and mean edge RMSE, recovered contrast and full-frame RMSE. Show the solid food boundary separately from screen-aligned checks and dots, and newly printed versus old symbols. Count ball and food recovery, balanced and natural glyph accuracy, blank paper and clear hits. Compare the same frame and enlarged details in a video and an offline gallery. No closed exam or new training data.

Call it visibly promising if mean edge RMSE falls at least 5% from 40k to 80k and all existing object and character checks still pass. Separately report whether solid food contrast rises by at least five percentage points. Check if the measured three-tick displacements and simple straight-line projections from vm-00221 improve on exactly the same 2,048 Discs tracks. Report median displacement error, within-two counts, +16 overall and the original constant-motion subset. Check the actual endpoints even if an intermediate save looks better. A single trajectory is an exploratory check. A projection from decoded frames is separate from a Transformer forecast. Verify against the archived 40k results and independently recount the readings.
