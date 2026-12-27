# ts-00034 · Can a motion example steer the next position forecast?

**Planned · 2026-12-27** · [Task 00008](../tasks/00008-cue-motion.md) · [Reproduce](Makefile)

Train one small local displacement predictor on pixels. Freeze it, change
only the preceding example on the same two-disc scene, and then exchange
the two incoming gains to see whether the forecast follows.
