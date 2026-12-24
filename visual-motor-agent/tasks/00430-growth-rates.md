# Task 00430 · Can slower updates to inherited weights protect a skill after growth?

Repeat the [vm-00414](../00414-double-depth/README.md) comparison with three additional learning rates for the original 2,699,200 parameters. The added 2,699,200 parameters always use Adam at 0.00003. Keep the board, original 100k cursor checkpoint, exact inserted layers, frozen vision, 24-frame history, eight-frame prediction, loss, frames and optimizer state. One matched training sequence per method. No replay of cursor practice, world labels, extra seeds or closed exam.

- Frozen keeps all inherited parameters, moments and clocks unchanged. Train the new blocks only.
- Tenth uses 0.000003 for the inherited parameters.
- Hundredth uses 0.0000003 for the inherited parameters.
- Reuse Base (six blocks) and Grown (twelve blocks, full rate on all weights) results from vm-00414. All three new runs use twelve blocks and always predict through all twelve. No bypass or switch at evaluation.

Train 100k Discs updates followed by 100k Breakout updates on the original stream with 31 carried frames at each switch. Use both cards for training, the original evaluation card for all frozen probes. Compare by update count, with the training card recorded for each method. Test at 0, 1, 2, 4, 8, 12, 16, 20, 24, 28, 32, 64, 128, 256, 500, 10k, 100k and 200k updates away. Require exact initial forecasts and check new and inherited updates independently at both switches.

## What counts as improvement?

Use the same 180 held starts and first ring clicked within 12 actions. Record first sampled drops strictly below 80% and 50%, any later rebounds, and the time-weighted mean through 500 updates by trapezoidal interpolation. Compare paired hits, first actions and second clicks. The primary comparison is with full-rate Grown. Score an early delay only if both the first sample below 80% comes later and the 0–500 mean increases. A method with no drop satisfies the first part. Require at least 80% success after both 100k and 200k away to call retention sustained.

Check learning on the same open motion probes after each world. Require the Breakout ball score to beat both copying and that method's pre-Breakout score by at least ten points. Report food and poison accuracy after Discs and their loss during Breakout. For a joint improvement require the delay, ball acquisition and no more than ten points lost versus Grown on each of food and poison after Discs and ball after Breakout. Evaluate long-term retention separately. These practical thresholds are descriptive. Check displacement for old and new weights. A frozen original network can still lose the game if its new layers change the outputs.

Prepare an offline viewer, chart and video. Independently audit results, document limitations, reproduce the frozen assessments from the source tag, commit and push.
