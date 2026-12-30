# F362 · Can one record support copying, search and directional prediction?

[F354](../00354-subword-relative/README.md) improved the independent
direction score to 86.93%, but matching related words fell to 15.89%
and 19.01%. [F340](../00340-subword-fork/README.md) suggested
separating projection weights and preventing the teacher objective
from changing a working tree. Test these choices with the same
strong forecaster. Specify in advance which gains must coexist.

## Identical messages, distinct readouts

Replay F354 Split as reference. Keep the F314 Eight initialization,
8,192 batches of 32 passages at 64 subwords, reconstruction on eight
altered IDs, clean contrastive pairing, separate previous and following
MLPs, prediction against the moving target, correct two-sided binary
labels, EMA, optimizer, warmup and cosine schedule. Compare

* **Split**, where one 128-coordinate projection supplies search
  and both forecasts. Use its saved outputs after exact reproduction.
* **Private**, which clones that projection before training. Only
  the new projection receives the forecast gradients. Both losses
  still reach the shared tree.
* **Isolated**, which uses the same clone as Private but stops
  both prediction gradients at the shared tree. The clean search
  and copying losses still train the tree. The global gradient
  norm still includes both heads, so the amount of clipping can
  change. The EMA teacher still follows the student tree.

Also repeat all three on a second data order. Keep the same
initial tree. Independently initialize the projection and prediction
heads with torch seed 3621 and use seeds 3622 and 3623 for the
ordered batches and substitutions following F327. The extra binary
labels never flip. These two repetitions test repeatability from the
same pretrained copier, without a claim of independent pretraining.
Train the two new arms on the initial order, then all three on the
second order. Record and verify the separate training arrays.
No test or pilot texts are used to update the model.

## Fixed criteria

The **primary comparison is Isolated against Split**, separately
on both seeds. Require all of these in each repetition.

1. On each F313 and F328 eight-way panel, at least 20% opposite-set
   category accuracy and at least three percentage points better
   than Split. Require a positive paired 95% lower bound on each
   improvement using the fixed F332 paired gallery resampling.
2. At least 80% accuracy answering independent past and future
   requests and at least 85% on the joint assignment with both
   known neighbors. Each must be within five points of Split. On
   the eight-candidate task require at least 55%. Use the F354
   and F332 screens, including the query-displacement diagnostic.
3. At least 85% of entire fresh 64-ID pieces restored, no more than
   five points behind Split. Also disclose old message recovery.
4. No early stop. Retain F345's combined 2,048 and 4,096 validation
   token-accuracy floor and reject nonfinite results. Stop a training
   stage after 130 minutes. Run the complete second repetition unless
   setup or stability fails. The two repetitions and five fits are
   inside the same scheduled comparison.

A point miss makes the result negative. With all points met and
intervals uncertain, classify it inconclusive. Run the same checks
on Private independently. Report full panels, changes in both
directions and whole-record confidence intervals. This is an adaptive
reuse of the open text. It tests local direction separately from
semantic transfer. Do not change gates based on the F359 story
order or F358 vocabulary results.

## Qualification and audit

Require F354 Split to reproduce from its checkpoint. Check identical
inputs and predictor values within each repetition, gradient isolation
with and without a detached branch, matched losses before fitting and
teacher movement after a nonzero update. Rehearse threshold and
negative controls. Hash all schedules and checkpoints. Verify again
from the model weights, counters and archived outputs. Independently
recount decisions and primary intervals on CPU. Keep the exam closed.
