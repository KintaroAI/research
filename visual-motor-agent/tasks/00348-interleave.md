# Task 00348 · Stress the order and duration of return visits

The empty router in [vm-00332](../00332-fresh/README.md) begins learning from the inherited vm-00241 predictor without inherited keys or private specialization. How much does success depend on a regular training order? Test two paired contrasts with the same generator and same model, giving each world 12k of 48k ticks.

## Paired streams

Use seed 348 for new boards, phases and a continuous motion simulation. Use one fresh board for each letter visit and one visit per world in every 4k round. Preserve within-world chronology. Check the open histories and prior training boards for overlap. Do not access the closed exam.

- **Fixed** repeats A, Discs, D, E with visits of 1,000 ticks. This is the new-seed control.
- **Shuffled** uses precisely the same visits of 1,000 ticks, in a different order. Each group of four rounds uses a balanced Latin square with rows given by cyclic label shifts of 0,1,3,2. Draw a relabeling and row order for each square with NumPy seed [348,2], retaining the first schedule whose eleven between-round transitions are distinct with no self switch. Each directed change appears three or four times overall. Compare directly to Fixed for order.
- **Jitter** uses the same shuffled order, varying visit duration. Each square has one fixed permutation of the four lengths 96, 504, 1,400 and 2,000 assigned to its four positions. Draw with seed [348,3] until each position has three distinct lengths across the squares. Every world sees each length three times. Compare with Shuffled for duration. The total per world and its starting letter boards stay matched. A different duration changes the number of letter cycles observed and the locations where the continuous motion tape is cut.

## Test

Initialize empty for each arm, reconstruct all observations including mixed windows, and use the same recruitment, shared low-error slot, full vector updates, wait and 32-update confirmation as vm-00332. No world labels, supplied switches, retained examples or imagined replay. Do not train on incomplete opening histories.

Record 0, 500, 1k, 2k, 3k, 6k, 12k, 16k, 24k and every 4k to 48k. At 16k all arms have seen 4k of every world. End early if all three lack at least 30% each on D and E and 40% food at 16k. Otherwise run all three through 48k. Require 60% paired A+D, 80% D, 80% E and 45% food at every late reading. Report pure and mixed confirmed writes, how many visits per duration retain no permanent change, and assignment errors separately from weight failures. Use a separate diagnostic when the closest visual key and observed-error reader disagree. Verify all three recordings, mappings, updates, clocks, synthetic-free training and predictions. This is one new seed and one deliberately balanced order.
