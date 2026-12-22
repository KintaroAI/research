# Task 00340 · Allow a 0.05 tolerance around the center

The new slot in [vm-00324](../00324-reserve/README.md) committed and received 32 updates. At tick 64 its own acceptance threshold rose to 0.9868. Most later proposals broke the streak required for learning.

## Single change

Subtract the existing 0.05 tie margin from the high-error center’s mean cosine before applying the 0.5 floor. Keep all other settings of Spare, including the separate 0.05 previous-writer preference. This changes both the old and new slots. In particular D starts at a cutoff of 0.7829, below a few E examples. Record any leakage to D in both centers and updates. Continue to use only current windows, no switch labels or replay and the original seed-333 recording. No new optimizer or encoder changes.

## Decision

Score at 0, 500, 3k and 6k. Continue to 12k, 24k and then every 4k to 48k if the visual reader meets all four floors at 3k or 6k, or all old floors at 6k and E at least 60%. The floors are 60% paired A+D, 80% D, 80% E and 45% food. Require all four at all seven late readings. Compare with the failed screen and inspect visual, forced and observed-error selection separately. Keep the closed exam sealed. This is a test of a fourth slot and does not address reuse at three.
