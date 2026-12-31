# F526 · Can one scalar written per mention replace the joint correction?

[F522](../00522-recsa-rerank/README.md) improved Hard Group from
126 hits to 150 of 384, but displacing the question in the extra
read still gave 148. Test a correction with no query input. The
original frozen locator continues to compare each key with the
actual question.

## Comparable training

Replay the exact F522 lists of one positive and seven distractors,
the random target slots, cosine logits, 65,536 training and 4,096
validation examples and two epoch schedules. Keep seed 5221,
AdamW, rate schedule, batch of 32 lists, clip and checkpoint
selection unchanged. Validate after 512, 2,048 and 4,096 updates
and choose the checkpoint with lowest validation cross entropy,
earliest on ties. Stop on nonfinite results or validation top-one
below 10% after 512 steps.

Initialize from the frozen F520 Hard locator as before. Use its
word table, copied projection, first 48 key positions and two
attention layers. Pool the 24 masked subwords before and after
the missing center separately. Concatenate the two means and
apply F522's scalar head, starting at zero. No query features or
labels enter this network. The original cosine divided by .07
stays in the loss. Keep the word table frozen.

## Fixed lists and full scan

Rebuild masked contexts from the F452 open 16K interruptions.
Precompute one float per eligible mention and reuse it in all
conditions. Use both Hard and Base locator scores. On the fixed
tree and scan lists from F522, add the scalar and pick the best
of eight. Count missing groups as misses. Also apply the scalar
to all eligible mentions before any shortlist, using the same
raw exhaustive dot products. No new tree splits. Ties preserve
the earlier order.

Include the original cosine-only choice and these diagnostics.

* Scalar alone drops the locator score. Fixed lists still depend
  on the question through their membership and order.
* Displace the scalar by a half rotation inside each scored pool
  of eight or inside each full bank, preserving the actual cosine.
* Replace each scalar with a mean fitted on the eight slots of
  every F522 training list. Use eight bins given by presence of
  a paragraph separator in the 24 earlier positions, a masked
  name in those positions and a masked name in the following 24.
  For missing bins use the overall training mean. Report the
  distribution and score of each bin. This tests one coarse
  explanation for the gain, not all forms of passage preference.

Check the archive chain, visibility, task support, joint baseline,
frozen words and objective before starting. Verify that permutation
of candidates merely permutes their scores. Stop on any broken
control. The correction must see no question, position or answer.

## Decision

Use Hard Group as primary. Require the corrected choice to add
at least ten hits over Original and retain at least 80% of
Joint's 24 net extra hits by count. The combined point threshold
is therefore 20. Require a positive lower 95% bound over Original
using F522's 5,000 paired draws of 192 exchange pairs, seed 5222.
A point miss is negative, uncertainty alone inconclusive.

Separately report how many original and joint hits were retained
by identity, the change against Joint, exact position, top-eight
coverage for full scans, F514 oracle overlap, recovered and lost
hits and controls. Include work at write time, added storage and
query overhead. Results concern previously used development
stories and one seed. No new reader or closed exam. Save model
states, logs and rankings. Replay from checkpoints and audit
decisions on CPU.
