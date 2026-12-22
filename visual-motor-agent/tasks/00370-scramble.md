# Task 00370 · Does isolated motion get a slot even in a random order?

[vm-00353](../00353-isolate/README.md) rescued a motion arrival while continuing to reject shuffled letters. A static background and a distinctive palette might create a consistent signature even without temporal structure. Test that before trusting a slot release.

## Single change

Take the first 4,096 Breakout frames used in vm-00353, starting from exactly the same 31 preceding E frames and vm-00332 state. Present those 4,096 frames once in chronological order and once in a uniformly permuted order (NumPy default RNG seed 370). Every pixel value, frame count and prior memory is paired. Recompute the same frozen observations and reference prediction errors. Keep the vm-00353 allocation, retrieval and proposed write policy exactly. Use no labels for routing and no exam. The two arms are independent copies of the initial state.

## Decision test

This is a routing diagnostic only. No gradient updates, prediction accuracy claims or later learning rollouts. Record both decisions through 4,096, audit the ordered arm against vm-00353, and verify all eligibility blocks through release. Stop interpreting the capability to reject once the slot is released. Report each release tick, trigger agreement, cutoff and cosine, proposed write counts, training opportunities conditional on sustained routing and the reference errors. Compare the causal change between consecutive frames across each trigger block using mean absolute pixel change on the 0–255 input scale. This is a diagnostic and cannot affect decisions.

Pass only if the ordered recording releases at the verified tick 75 and the permutation never releases. If both release, test an order-sensitive safeguard next. A frame permutation removes much of the useful motion information but can preserve predictable layout and occasional short fragments. It is a deliberate stress test, not a proof that no learning from the input could ever help.
