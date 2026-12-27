# 00032 · Can the learner make the second branch by itself?

**2026-12-27** · [F00045](../00045-recruit-on-surprise/README.md)

F00041 started with two models that already knew their sources. F00036 froze a
useful average soon after an alarm, but the experimenter waited until the live
learner had finished its entire second block before using the two together.
Remove that wait. Can one model discover and learn the new skill while keeping
the old one under the same low-rate rule?

## Stream and recruitment

Start with the single S or G checkpoint and AdamW at 2,048 updates from F00033.
Use the disjoint F00040 material, in its fixed within-source order, with one
128-target excerpt per update. Use only the first 256 rows of the familiar source
before 512 rows from the other source. Then alternate 64 familiar and 64 other
rows four times, continuing each source's sequence. No example repeats.
Run separate controls on all 1,024 familiar rows with no switch.

The live rate is always 0.0001. Track an average of its parameters from the
start, with 32-update half-life. Use only the F00036 adjusted alarm on observed
scores at this smaller batch size. No clock signal, source ID or switch boundary.
Save the current average immediately after the first crossing, including the
triggering update. Begin mixing the two models with equal starting probabilities
on the next excerpt. Continue using F00041's causal mixture. Each byte is scored
before the observation can affect later predictions. No further branches or
replacements. The new optimizer on the saved copy has a 64-update warm-up.

## Three allocations

1. **Winner.** Both predict. Update only the predictor with higher likelihood
   on the completed excerpt, breaking exact ties in favor of the live learner.
2. **Fixed.** Always update the live branch and preserve the average unchanged.
3. **Labeled diagnostic.** Allocate updates by true source after the split,
   familiar to the saved branch, other to live. No labels during prediction.

Require no alarms on the uninterrupted controls and exactly one first crossing
within 32 new excerpts in both orders. If detection fails, flag the primary
as failed, stop the autonomous arm and test the same three allocations with
a privileged split immediately before the change to isolate the failure.
Report this explicitly as a diagnostic. Never present forced splits as autonomous.

## Decision and early stop

Use both earlier and new held-out tests. Record the old live learner just before
the switch and score the separate branches and the pair at 8, 128 and 512 novel
updates and on each 64-update return. At 512 novel updates stop any allocation
whose paired prediction failed to improve by at least 0.10 bits per byte over
the original live learner on **each** novel test. Record all omissions.

In each order the autonomous Winner must also meet all these limits.

* At 512 novel updates and after all returns, lose at most 0.03 bits per byte
  on each familiar probe versus the live model just before the change.
* At both endpoints, cost at most 0.03 on each novel probe versus the labeled
  diagnostic.
* Across the eight returns, save at least 0.03 overall versus Fixed.

Stop on nonfinite loss, reference or tensor mismatches. Use the same seed
and separate directions. Check whether the two branches lock onto opposite
roles, compete or collapse. In particular the saved average might predict
both texts better than live soon after the split and start learning the new
text. Report predictions and updates separately and keep adverse conclusions.
