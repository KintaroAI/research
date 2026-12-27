# 00028 · One slow rate for both experts

**2026-12-27** · [F00041](../00041-small-steps/README.md)

F00040 asked each model to learn from 128 next-byte predictions per update. The live
branch, previously trained on 2,048 at once, still took 0.001 steps. Can we lower
only that maximum to match the stored model's 0.0001? Give the compute-matched
random control the same change. No new optimizer, averaging, probing signal or
change to assignment.

Use the same two pairs of starting weights and optimizers, excerpt order, 32 visits,
training rules, balanced random tape and continuous causal prediction mixture.
Regenerate the frozen control and compare its losses with F00040. Require the
same first-row forecasts and check every update, including the local optimizer
clocks, against a fresh repeat. Report both original policies from F00040 too.
The passages are new to these models, although we have now seen F00040's results
on the same material. This is a development test.

Keep the same gates and early stops. For both orders, the winner must save at
least 0.03 bits per byte over matched random updates and strictly improve on
frozen overall. No single original or new endpoint may lose more than 0.03 vs
frozen. Halt after 512 updates in an arm losing 0.25 or more on both sources
vs frozen or immediately on nonfinite scores or a control mismatch.
