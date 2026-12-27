# 00051 · Can the local alarm create two useful specialists?

**2026-12-27** · [F00064](../00064-local-split/README.md)

F00058's adjusted-loss alarm missed the change from Shakespeare to
TinyStories. It worked in the opposite order. F00063 detected the change
in both orders using only earlier local letter transitions, but fired
after 16 excerpts. A fast learner may forget the original text by then.

## One intervention

Repeat both orders of [F00058](../00058-fast-opening/README.md) including
the three-layer Transformer, random seed 2701, shuffle, optimizer, 32-update
half-life of the moving average and the same open probes. Replace the
scalar alarm with [F00063](../00063-longer-comparison/README.md)'s local
detector. Each new temporary table starts after 128 warmup excerpts and
lives for 32 updates. A cumulative advantage over 64 bits is enough.
No world names, ground-truth switches, reset hints, training replay or
mixture with the scalar alarm. Test the shuffled setting only. F00063
already failed on ordered text.

Require no alarm through all 6,144 initial updates. At the first crossing
in the next 32 excerpts, turn the moving average into a new branch
(Saved). After the crossing update, slow both models from 0.001 to
0.0001. Retain Live's optimizer and warm Saved's for 64 of its own
updates. The temperature, positions, context and prediction filter do
not change. Both models forecast every remaining target. Winner lets
only the better predictor learn after observing the entire excerpt.
Fixed keeps training only Live. Its Live forecast is the exact single
control. Each 128-target row comes once, with 6,144 rows per text and
32 further alternating visits of 64 new rows each.

## Decision

Retain F00055's early gates and all F00058 success requirements. A miss
or early alarm stops the direction. Stop if first-skill loss exceeds
log2(27) after 512 updates or 4.5 after 2,048. During the new text, stop
Winner at 512 or 2,048 if familiar damage or the cost versus Fixed on
new text exceeds 0.15. Check the following in **both** directions.

- At the end of the absence and after all returns, at most 0.03 extra
  bits per byte on either familiar probe versus the original model
  just before the switch, and at most 0.03 on either new one versus
  Fixed's pair.
- At the end of the absence save at least 0.10 on both new probes versus
  the first learner just before the switch.
- On the 32 visits save at least 0.03 over Fixed Live overall. Also
  report the separate margin over Fixed's pair. Either branch may learn
  the new skill. Report the actual allocation on both texts.

Check the initial weights, first-stage probes and common adjusted losses
against F00058. Verify detector scores and timing against F00063 on the
shared schedule. Measure both learners at the crossing for diagnosis.
Rebuild the entire run to check every parameter, optimizer, trajectory
and score. This is a one-seed pilot on familiar open tests. If successful,
confirm with independently initialized weights and shuffled inputs.
