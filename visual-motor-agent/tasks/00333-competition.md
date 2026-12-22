# Task 00333 · Four worlds competing for three slots

[vm-00317](../00317-absence/README.md) kept D intact through 240k ticks of A and Discs. The 31-tick pause worked because no proposal run for D reached 32. Does the same mechanism still protect D against a sustained unfamiliar fourth world?

## One continuation, fixed before scoring

Resume the final Steady state, including all three private vectors, AdamW moments and clocks, committed router, and preceding 31 frames and choices. Keep the frozen vm-00222 vision, vm-00241 shared weights, vm-00300 maximum threshold, routing and learning rate 0.00030. Make at most one update each tick on 24 input and eight observed target frames, only after 32 consecutive proposals agree. No labels, resets, replay or additional slots.

Replace the stream with 48,000 ticks of E. Use the first 16-cycle drawn from seed 333 that disagrees with D on all 16 substitutions. Keep the same glyphs, spatial layout and seven-tick duration. Use 96 independent 500-tick boards with random starting ages, seed [333, block, 0 or 1]. Check board separation and score across boundaries without skipping the seam. Run the full stream even after failure to measure recovery. Stop on invalid inputs, state or scores.

## Readings

Use copies at 0, 500, 3k, 6k, 12k, 24k, 28k, 32k, 36k, 40k, 44k and 48k. Also save 1k for replay verification. Keep the established open A, D and Discs probes and the closed exam sealed. Match E to the same 128 ending boards at all seven ages. Score decoded +7 letters and +8 Discs food hits within two pixels. Measure both D and E right at matching positions, where all 14,336 answers conflict. Histories show the rule. The final input frame alone cannot.

Use visual retrieval from 24 input frames as primary. Compare forced slot scores and choices based on prediction errors within those 24 frames. Count proposed and actual updates by slot, longest unfamiliar streak, pauses, state changes and retrieval. Check whether E answers replace D on D histories. A fall when forcing the original D slot implies a change in its predictions. A drop only in retrieval points to routing.

Call it simultaneous learning if every reading from 24k through 48k meets 60% A+D joint, 80% D, 45% food, 80% E and 60% D+E joint, with visual and forced D each at most two percentage points below its opening value or better. Report individual checkpoints and failures. One seed, one order and a related substitution test cannot establish general capacity. Verify source, opening forecasts, routing, optimizer continuity, independent scores and sampled predictions. Include chart, video and reproduction commands in [vm-00318](../00318-competition/README.md).
