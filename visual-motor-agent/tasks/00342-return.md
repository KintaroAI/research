# Task 00342 · Return to all four worlds with learning enabled

[The recycling screen](../00326-retire/README.md) suggests that the original motion slot can cover both familiar worlds. The live code-plus-pixel cost ratio favored removing that slot. Its reversed control kept the old skills in the short E screen. An exploratory read of the same calibration shows that the pixel-only ratio would choose the reversed arm. Select by this latter ratio here, document the earlier look and check whether the old worlds survive actual learning on their return.

## Single comparison

Use the final 48k checkpoint, 31 preceding frames, writer history, signatures, counts and all private state from the three-slot pixel choice and compare with four positions from [vm-00325](../00325-tolerance/README.md). Do not change the admission or update mechanisms. Keep the bank full, with no further replacement. High-error windows use the 0.05 tolerance and all windows can be refused. Keep the 31-tick pause, current-example learning, rate 0.00030, frozen vision and shared matrices. No task labels or histories enter the learner beyond the current and immediately preceding frames and proposals. There is no replay.

## Recording

Generate 48k new ticks with seed 342, 12 repetitions of A, Discs, D and E in that order, each visit 1,000 ticks. Use new letter boards and phases with one board per visit, following the previous rules at seven ticks per change. Continue the Discs simulation between its visits with the original null action. This balanced cyclic stream tests return and repeated switching, without testing unpredictable ordering. The router has no access to that order.

## Decision

Measure visual, forced and observed-error reads at the opening and 500, 1k (end of A), 2k (end of Discs), 3k, 6k, 12k, 24k, 28k, 32k, 36k, 40k, 44k and 48k. Count updates and admissions by world on pure windows, plus mixed-window writes. Inspect shared-slot motion accuracy during and after A visits and whether Discs ever learns. Require at least 60% joint A+D, 80% D, 80% E and 45% food at every late reading from 24k. Separately report how much A and motion fall and any loss greater than two points. Keep running through the full horizon unless both arms collapse below 20% D or E by 6k, in which case stop early. Keep the closed exam sealed. Verify transitions, activation, clocks, predictions and scores independently.
