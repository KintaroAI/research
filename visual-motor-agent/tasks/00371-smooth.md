# Task 00371 · Does local continuity fix the false release?

In [vm-00355](../00355-scramble/README.md) random order took the motion slot even sooner than chronological order. Test one extra condition for the distance exception of vm-00353. The original strict rule remains sufficient on its own.

## Admission rule

Use the last 32 observed raw images at a release opportunity. For each of the last 24 images measure the absolute pixel differences against the images one and eight ticks earlier. A block qualifies for the exception only if twice the sum of the one-tick differences is less than the sum of the eight-tick differences. Eight ticks matches the forecast horizon. Two is the existing separation factor. An identical stack cannot pass this exception. No changes to the consistency, separation or reader rules. Reuse the existing history, never examine future frames. No new persistent state, additional image encoder or labels.

## Test

Test the two vm-00355 recordings for 4,096 ticks. Also include a harder control. Reorder the same 512 consecutive groups of eight arriving frames with NumPy default RNG seed 371, preserving order inside each group. Local continuity may survive this control even when future motion across groups is unreliable. Start each run with the original E context and vm-00332 memory. Use frozen vision and reference errors. No training, rehearsal or closed exam.

Require the ordered path to release on the original pure block at tick 75, with identical proposed writes and assignments, and the individual permutation to avoid allocation throughout. For transfer, require no allocation on the eight-frame permutation either. Report failures separately, with the earliest counterexample, absolute changes, source neighbor counts, number of opportunities and actual release decisions. Stop at 4,096. Do not extrapolate the accuracy of the original model to changed paths. Do not equate refusal with learning.
