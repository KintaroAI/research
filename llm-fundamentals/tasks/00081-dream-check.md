# 00081 · Can a learner supply its own retention test?

**2026-12-27** · [F00094](../00094-dream-check/README.md)

In [F00085](../00085-second-window/README.md) a preserved parent
helped on the earlier skill even when two evolving learners followed
identical assignments. [F00093](../00093-accumulated-error/README.md)
found that a high error on new text can also mean a familiar return.
Try measuring what changed in earlier predictions using only text
sampled by the earlier learners. No training and no stored examples.

## A frozen diagnostic

Use F00064 and F00067 final Winner pairs in both orders as the
four starting points. At each, sample from each learner independently.
Start with an ASCII space, sample 128 characters at temperature one,
restricting sampling to space and lowercase letters. Generate 64 such
rows per learner with seed 2915. Repeat with seed 2916. Use the same
uniform draws across conditions. Score the sampled tokens with the
original full 256-way probabilities, including the space as context
only. All test text comes from pre-change checkpoints. No reading
of training texts or open probe text. Keep the closed exam sealed.

On each learner's generated rows measure the deployed pair's cost
before and after the first 512 updates of each available F00087 control and
exchange and the F00085 two-model controls. Use the existing
forecast filter, uniform at the beginning of each generated set
and carried between rows. Compare the larger of the two cost
increases with the archived largest increase on the four earlier
open tests. Never use the latter in the proxy computation.
Check a frozen unchanged pair gives zero. Never take an optimizer
step. Do not use sampled passages as training data.

## Decide before scoring

At 0.03 and 0.15 separately use a strict greater-than cutoff for
both scores. Require all 18 available paths correct in both draws for a
reliable replacement at that cutoff. For a narrower test, require
both i↔o paths and both n↔t paths flagged at 0.15, with the two available
plain paths quiet at that limit in both draws. Show all false
positives and misses, all outcomes at 0.03, and agreement between
draws. Stop on any input hash, finiteness, causal scoring or
reproduction failure. Check scores independently. No retuning.

These are endpoints with known earlier failures. A positive result
could justify checking earlier in a trial branch. It cannot establish
early detection, training benefit or generalization to other conflicts.

**Availability amendment before implementation and scoring.** F00087
stored the first 512 ordinary forecast errors from F00068 and the
measured test results. It did not archive those two sets of intermediate
weights. F00068 saved the final winner weights after 6,144 updates.
Omit the two unavailable ordinary 2701 cases, keeping both ordinary
2841 cases. This leaves 18 paths. Do not regenerate missing checkpoints
by training. The smaller number of ordinary controls limits this test.
