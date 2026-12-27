# 00065 · Can slower averaging protect a learner while the detector waits?

**2026-12-27** · [F00078](../00078-slower-average/README.md)

The first complete [F00072](../00072-ordered-split/README.md) trajectories
passed the return goals. However GS lost 0.033947 bits per character on
the later story probe before the first return, exceeding the 0.03
limit. Order matters. After 75 consecutive updates on the new text
less than one fifth of a 32-update exponential average still comes from
before the change. Require full verification of F00072 before running.

## One change

Increase the opening moving average half-life from **32 to 128 updates**.
This puts both observed delays inside one half-life, without changing
the detector or admitting a known switch signal. Use no smoothing after
the fork, as before. Train from the same initial random weights. Keep
all of [F00072's other settings and stopping rules](00059-ordered-split.md)
unchanged. Include both document orders, Single, Fixed and Winner,
all four probes, 6,144 excerpts per source and 32 return visits. Both
learners run at the same rate as in F00072 once recruited. No extra
model, training replay, source ID or switching clock.

## Decision

Stop for the same skill checks at 512 and 2,048 and for a failed
detection within 128. During the second text use the same 0.15 early
damage and cost stops. Require all of the same 0.03 retention, 0.10
acquisition and 0.03 saving over Single gates in both orders. Also
report the 0.03 margin over Fixed. Compare the pair and both component
scores at the fork, before the first return and after all returns.
Check how the balance of updates changed.

Verify the detector histories, original opening model, optimizer and
Single path are identical to F00072. Verify the average changed.
Repeat the full training and check every parameter, optimizer, update
choice, loss trajectory and result. This is one pilot selected using
an open test failure. A successful setting warrants a new start.
