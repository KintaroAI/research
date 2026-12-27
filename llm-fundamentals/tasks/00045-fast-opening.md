# 00045 · Learn faster until a second branch is needed

**2026-12-27** · [F00058](../00058-fast-opening/README.md)

The Shakespeare-first run in [F00055](../00055-cold-start/README.md)
missed the switch. Its first learner still cost over 3.17 bits per
byte on Shakespeare after a full pass. The new stories were actually
easier. Telling the system exactly when to split did not help. Saved
won 5,938 of the next 6,144 updates and 2,020 of the 2,048 returns.
There may be very little specialized knowledge worth saving this early.

## Change only the rate before recruitment

Use both F00055 orders, the original random initialization, identical
permutations, 128 targets per update, and identical open tests. Use
the ordinary 0.001 learning rate during the first development of the
model with the same 64-step warmup. Keep the 32-update moving average.
The same alarm monitors prediction errors starting at the first update.
After the first alarm, including the triggering update at the fast rate,
apply 0.0001 to both learners. The Live AdamW state continues without a
restart. Saved warms up independently for 64 of its own updates as before.

Archive the first alarm and the entire measured trajectory. Check for
silence during the 6,144 initial examples and detection within 32 rows of
the first change. **Stop a direction on any miss or premature crossing.**
Use no known-boundary rescue. Keep all F00055 first-skill and competitive
early stops. If both arms continue, compare Fixed and Winner on the rest
of that one pass and on the identical 32 fresh return visits. Use the
same filter, storage and learning rules as before. No source, time or
boundary hint to prediction, alarm or credit assignment.

## Score

Apply F00055's target checks directly. Require both directions to detect
the change on time. After 6,144 updates on the new text and again after
the returns, require at most 0.03 damage on the familiar probes relative
to the first learner just before the switch, and at most 0.03 on the new
ones against Fixed's pair. At the end of the absence require at least
0.10 gain on both new probes versus that first learner. On returns require
at least 0.03 saved against Fixed Live. Report separately the gain against
Fixed's pair and the number of assignments to each branch per text.
Compare the first-skill probes directly to F00055 and report any reversal.
Use identical units throughout, bits per byte with lower better.

Rebuild the whole run for verification. Check the original initialization,
data schedule, alarm, before-update forecasts, optimizer clocks, step rates
and saved weights. All evidence is at one seed on previously opened texts.
