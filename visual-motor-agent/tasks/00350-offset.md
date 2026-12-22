# Task 00350 · Keep something from a short visit without accepting a switch

In [vm-00333](../00333-interleave/README.md) the 96-frame visits in the variable-duration stream leave little time to confirm two consecutive blocks of 32 updates. The router needs up to a full observation history to recognize a switch and then a streak of 32 proposals to begin writing. A timing audit predicted that halving the confirmation block could retain mixed updates on some earlier recordings. Keep the 32-update rhythm and change just when we save the pending copy.

## Offset the snapshot

Repeat the Jitter stream exactly, same initial weights, assignments, confirmation times, single pending buffer and rollback. Keep one gradient per applied tick. After 8 consecutive updates snapshot the current private values, moments and clock. After 32 promote that snapshot. Repeat at 40 and 64, 72 and 96 and so on. Clear the one pending buffer on promotion and on interruption. This leaves at least 24 and at most 55 updates unconfirmed for uninterrupted runs of at least 32. The original left 32 through 63. The shorter delay is an empirical bet and cannot guarantee safety. Identify the offsets admitting mixed windows on previously tested schedules in a separate analysis.

## Decision

Compare the same nearest visual reader in each run. Use the minimum error on the already observed suffix diagnostically. Score at the exact vm-00333 readings. Stop if a mixed window becomes permanent by 16k, no short visit produces a confirmed update, either D or E is below 30% or food is below 40%. Otherwise continue through 48k. Require at least 10 of the 12 short visits to retain pure updates, no mixed commits, and all late floors of 60% paired A+D, 80% D and E and 45% food. Compare mean D, E, food, poison and joint accuracy to the same seven late Jitter readings with a one-point tolerance. Separate retaining updates from improved scores. This single schedule was used to select the offset. Check source identity, ledger, provisional and committed values, re-execute an early segment, verify forecasts and keep the closed exam sealed.
