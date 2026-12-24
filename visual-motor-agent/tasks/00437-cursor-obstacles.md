# Task 00437 · Can autonomous play teach visible obstacle avoidance?

Start both models from vm-00411 Ordinary after 100,000 empty-board demonstrations, with its Adam state, frozen vision and no prior self-play. Run **Ordinary** and **Explorer** for 100,000 decisions each at 0.000003, one dense update from every real transition. Keep the five command squares, choose from unrounded predictions, render one noisy square confirming the executed action, and supply the real board from the world as in Lit. No replay, rewards, labels for better moves or training on tests. Only Explorer uses vm-00421's action adjustment, 0.18 per decaying visit to a previously seen outcome with a four-turn half-life. The controller sees pixels only.

## World

Use a visible solid gray 7 × 7 obstacle on a 6 × 6 board. A blocked move consumes a decision and leaves the cursor still. Keep the layout fixed until the target is clicked, including while the cursor is over it. A successful click immediately replaces both target and obstacle, retaining cursor and visual history. Clear familiarity for each new target. After 12 unsuccessful decisions record a timeout and restart with a fresh cursor and history. No artificial reset after two clicks. One block cannot disconnect this board, and a shortest path plus click fits in 12 turns.

Use the same random generator (43701) and command-noise sequence (43702) per arm. At each new target use a fair coin to draw from layouts with the obstacle on the original horizontal-first path or from layouts where it is off that path. Exclude the last obstacle cell, the cursor and reserved combinations. The old path is used only for sampling and analysis. Once the learners diverge their live games may differ. Use common frozen tests for comparisons.

## Tests and interpretation

At 0, 500, 3k, 6k, 12k, 25k, 50k, 75k and 100k, disable learning and familiarity. Use the Standard byte-rounded reader. Keep 72 ordered target and obstacle combinations out of play, two adjacent blockers for each possible goal. Pair columns 0–1, 2–3 and 4–5, and likewise rows. For each goal reserve its paired horizontal and vertical neighbors as blockers. Use the following fixed tests.

- 36 pairs of diagonal starts, one pair per goal. Swap which of the two direct moves is blocked. Count pairs with both first moves going by the free route and pairs with both games solved in three decisions. This is the primary anticipation test. Compare against the original checkpoint. Check ability to predict a stationary cursor on attempted collisions separately from actual avoidance, using predicted cursor pixels and a moving control.
- 144 aligned starts requiring a true detour and 144 further unaligned starts with the usual horizontal-first route obstructed. Report clicks within 12 moves, collision-free clicks and collisions. Use command seed 43703. No training sees any of these goal and obstacle combinations.
- Empty-board Standard games including the original 180 reserved starts. Record first clicks and completion of both targets. This tests retention of the original game. The same cursor and target may have appeared together with a block during play.

For this pilot, call anticipation promising if at least 18 of 36 pairs are solved in three turns on both layouts and at least 9 more than at baseline, at both 75k and 100k. Require at least 144/180 empty-board pairs for retention at both. Compare Explorer with Ordinary, including whether it improves by at least 4 pairs on both late checks. Treat smaller effects descriptively. Measure click rates, collisions, changes after collisions, timeouts and overrides in live play by interval. Separate getting unstuck with assistance from learning to avoid the block unaided. One matched seed and one obstacle. No closed exam.

Reconstruct live choices and board transitions independently, check sample predictions and Adam updates, and regenerate frozen games from tagged code. Save checkpoints, summaries, interactive viewer and video in exp_00422.
