# Task 00334 · Does the fourth world displace a remembered skill?

Use the owner's choice of Breakout. Resume [vm-00317](../00317-absence/README.md) Steady at 240k, independently of the letter-rule pilot. The question is whether three occupied slots can accept a new moving world while keeping A, D and Discs. Breakout is familiar to the frozen vision system. Which slot the writer assigns is an empirical question.

## Fixed design

Run 48,000 ticks of the existing watched Breakout court from seed 334. Carry the preceding 31 frames and choices from vm-00317. Keep its exact weights, AdamW states and clocks, visual keys and familiarity counts. Same frozen vm-00222 vision, frozen shared vm-00241 Transformer, vm-00300 maximum threshold and three writable private vectors. Keep learning rate 0.00030. Update at most once per tick on 24 input and eight observed target frames when the last 32 proposed writers agree. No replay, resets of the learner, supplied boundaries or labels. Stop on invalid state or data. Finish the full stream even if retention fails early.

## Measurements

Score copies at 0, 500, 3k, 6k, 12k, 24k, 28k, 32k, 36k, 40k, 44k and 48k. Save 1k for verification too. Keep the closed exam sealed. Preserve the three established probes and add 24-frame histories at the regular starts of the four open Breakout recordings. Count the ball and paddle within two pixels at +8 among eligible targets, including misses as failures. Compare to copying the last visible frame. Use visual retrieval from 24 frames as primary. Force each slot and also select by prediction errors inside each observed history. Track writer streaks and updates, private weight changes and retrieval separately.

Require at each reading from 24k through 48k the previous 60% A+D joint, 80% D, 45% food floors, and no drop over two percentage points on either visual or forced D. Use a gain of at least two percentage points on the ball over both opening and copying at every late reading as a minimum sign of learning. Report raw accuracy and misses even on a pass. A small gain is not evidence of mastery. Report any collateral loss on A or Discs, even above the floors. One seed and one order test this mechanism, not a general limit of three slots. Verify the starting forecasts, router, updates and scores, include media and reproduce from the tagged source.
