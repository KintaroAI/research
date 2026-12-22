# Task 00345 · Let familiar keys compete for writable layers

[Two separate keys](../00329-twokeys/README.md) can send A and motion to one trainable slot. Can the two reduce interference by writing different Transformer blocks while both read the entire slot?

## Single mechanism

Replay the vm-00329 experiment on the same seed-342 stream, starting from the same three states and the same four compact key sums. Reuse its writer choices, wait, 32-update confirmation rule and learning rate. No change to D or E. Change only which coordinates of the shared familiar vector can be updated by a winning key. Keep shared Transformer matrices and vision frozen. Train on current examples once, without experience replay or world labels.

Use the last vm-00317 Steady private Adam second moments, available just before merging the two familiar predictors. For each of their six equal Transformer blocks, compute the share of the slot's total second moment mass over these six blocks. Rank blocks by the first familiar key's share divided by the other key's share. Assign the top three to key 1 and the remaining three to key 3. This one-time competition gives each key 7,488 trainable coordinates. Keep the input and output private vectors fixed on both keys, preserving both moments of every excluded coordinate. Keep a common slot clock. Compare Ranked with the exact reverse assignment under the same budget. Both predict with all layers.

## Decision

Read the end of A and Discs separately. Use 0, 500, 1k, 2k, 3k and 6k. If neither arm passes 60% paired A+D, 80% D, 80% E and 45% food at 6k, stop. Otherwise continue both to 12k, 24k and each 4k through 48k. Require the four floors at all seven late readings. To credit the ranking require at least one point higher mean food than both reversed and unrestricted vm-00329, losing at most one point each on mean A and poison. Also report worst motion loss and any benefit of the opposite direction. This is a single exploratory order. The ranking favors second-moment demand and does not directly measure interference. Verify masks, frozen values and moments, activations, rollbacks, clocks, forecasts and applied updates. Do not open the closed exam.
