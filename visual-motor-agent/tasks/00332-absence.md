# Task 00332 · Does D survive an extended absence?

Resume [vm-00315](../00315-steady/README.md) Steady at 48k, including all three private states, optimizer moments and clocks, routing sums, counts, familiarity counts, previous choices and recent frames. Keep the shared vm-00241 weights and vm-00222 vision frozen. The last 500 frames were Discs. Apply no D update to refresh the starting point.

## Intervention

Continue for 240,000 ticks on a new recording (seed 332) containing only A and Discs. Use 80 blocks of 2,500 shift frames (seven frames per board with random initial phase) and 500 moving Discs frames. Carry the last 31 observed frames into the first update. No resets, switch labels, replay, relabeling, synthetic cue or D examples for the learner. The frozen familiarity probe, visual key and Provisional policy stay active. All three slots remain writable. Count every proposal and write to the slot which learned D, including mixed transitions.

Run **Steady** with the same 31-tick pause after a change and **All** with only that pause disabled. Both use the same starting weights, data, decisions and RTX 4090, AdamW at 0.00030. The control asks whether the pause is necessary during absence. Both used the pause during acquisition. Keep the closed exam sealed.

## Measurements before any return update

At 0, 500, 3k, 6k, 12k, 24k, 48k, 96k, 120k, 144k, 168k, 192k, 216k and 240k additional ticks, evaluate on the established open histories with no training and no updates to routing state. The final cold D test is the return. No subsequent D training. Measure nearest-center joint, A, D, food and poison as in vm-00315. Report forced D in the original D slot (index 1), suffix D, D lookup counts, first-frame vs later D, slot clocks, parameter changes and any loss before the final sample. Use a 1k optimizer snapshot too.

Require the same simultaneous floors (60% joint, 80% D and 45% food) and no more than two percentage points lost on either visual or forced D relative to the start at each late reading (120k through 240k inclusive). Judge each arm separately. A stable forced score with a visual loss suggests a retrieval issue. A fall under forced access shows damage to the skill. If both pass, do not claim a unique benefit from pausing. If no updates reach D, distinguish protection by isolation from robustness under interference.

## Checks

Stop on invalid inputs or verification failure. Bind the starting state and the training data to their source. Check the seam, causal masks, idle slots, shared weights, clocks and matched starts. Independently replay through tick 1,000, recount open results and inspect D assignments and ages. Report all outcomes on this one recording, with a video and reproducible commands.
