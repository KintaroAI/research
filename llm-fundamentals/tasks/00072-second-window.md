# 00072 · Does a new learner take over from a different start?

**2026-12-27** · [F00085](../00085-second-window/README.md)

In [F00081](../00081-third-branch/README.md) a winning learner
on one excerpt could be the wrong parent. F00082 chose by the
last four excerpts. SG already appeared to recover at 512. Check
the new rule only if both orders pass the full F00082 gates and
repeat exactly. Previously the signal and window were selected
using these stories and the errors of F00064's learners.

## Repeat without looking for an easier order

Use the [F00067](../00067-second-opening/README.md) checkpoints
trained from seed 2841 with independently shuffled Shakespeare
and GPT-4 TinyStories. These pairs were included in the earlier
false alarm screen on those two texts. They have never continued
on the third source in this series. For the third source also use
the standard rule of model seed plus two for the permutation,
so 2843. This checks the branch rule under a different learner and
order of evidence together. It cannot isolate which difference
explains a failure. Keep all raw text and open tests identical.
No closed exam, no external task ID, no replay and no oracle
initialization of the forecast weights.

1. From each of SG and GS, run two competitive two-learner controls
   for 512 excerpts each. H is ordinary GPT-3.5 stories and X exchanges
   a and e on the same excerpts and the third test. Restore separately
   from the same weights with the same optimizer ages. Compare new
   and old scores to the starting pair. Score updates online.
2. Initialize the four-consecutive-error alarm with the entire prior
   paired history. Require silence through the 512 H excerpts and
   a first alarm within 16 X excerpts in both orders. Stop if it
   fails. This is a limited false-alarm check on H. Only its first
   512 excerpts are covered. Check by independent window evaluation.
3. On X, repeat the [F00082 rule](00069-copy-window.md) without
   changes. At the alarm, copy the learner with the least total
   pre-update error over the last four excerpts. Verify that choice
   against the corresponding control losses. Do not override the parent
   or give the copy guaranteed updates. All three predict. Break exact
   training ties in favor of the new copy. Compare a copy to its parent
   and to the original two learners. Do not tune after seeing results.

## Decision

Check controls, limits and replication as in F00082. Stop an X order
at 512 or 2,048 if any old test worsens by more than 0.15 bits per
character or X loses more than 0.15 from the starting score. Require X
loss at 512 within 0.03 of continuing the original pair or better.
At 6,144 require at least 0.03 X gain against the starting pair and
at most 0.03 cost on every old test. Both orders must pass. Report
whether the copy actually learns and whether an alternative decision
using only the most recent excerpt would pick the same parent. Repeat
all controls and runs from their original checkpoints. Compare exact
loss traces, weights, update assignments, clocks, states and decisions.
