# F332 · Should a prediction objective also compare alternative branches?

**30 December · open probes · one start per arm**

[F327](../00327-subword-sibling/README.md)'s clean pairing recognized
a missing 16-token neighbor 35.06% of the time at update 4,096, versus
12.70% after displacing its target. We do not know yet how well the
key groups related words. A predictor can succeed by recognizing
features like punctuation, while keys useful for search must directly
organize similar messages. [F331](../00331-subword-neighborhood/README.md)
found a strong effect from explicitly comparing adjacent passages using
a small bag of words. Can a tree learn this relation while retaining
the source, and does predicting the teacher add anything to comparison?

## Pair the objectives

Use F327's exact 3090 setup, seed, F314 Eight checkpoint, model, initial
weights, 8,192 batches of 32 × 64, 8 random replacements per example,
four-level reconstruction, AdamW, LR schedule and moving teacher.
All comparisons use the clean view. For each 64-ID record form two
disjoint pairs of 16-ID siblings. The 128-coordinate search key from
each separately encoded child also feeds F327's directional predictor.
Take 64 left and 64 right keys per batch. Normalize the keys. Calculate
symmetric cross entropy by row and by column on their 64 × 64 cosine
similarities divided by 0.1. Neither the keys nor the predictor are given
the sibling, the parent, a category or a marker. Repeat the F327 teacher
calculation on all runs, even when its coefficient is zero.

* **Unpaired** trains on reconstruction plus 0.1 times contrastive
  loss. Displace the right-side keys by one complete 64-token record
  in the batch. This preserves positions and kills pairing.
* **Paired** changes only that displacement to zero.
* **Mixed** adds F327's teacher prediction loss with coefficient 1 to
  Paired. As in F327 the EMA teacher sees only one isolated span.

Scale contrastive loss by temperature to keep the derivative with
respect to the target similarity near that of F327's cosine loss.
No tuning. Also reopen F327 Copy and Sibling from disk as paired
controls. Verify the entire schedule and initial state. The real
pairing gives a two-by-two comparison of copying with or without
prediction and with or without contrastive loss. Unpaired diagnoses
the role of cross-span correspondence. Avoid a claim of equal wall time.

## Decisions

Score both the familiar F313 and fresh F328 galleries. All models use
the same contextual 128-dimensional key extracted from their FP16 16-ID
messages. Read the chosen target's original message to measure joint
success. Check F327's 2,048 full roots and old bytes. Score F328 pooled
precision excluding all same words, and report key variation and F327's
held-out eight-way local forecast. That forecast uses the predictor,
whose weights remain effectively random when it is disabled.

Primary test is Paired versus Unpaired, with F327 Copy as the retention
reference. On **each** gallery require at least 25% correct among eight,
at least 20% correct with all 16 IDs restored, both directions and six
groups above 12.50%, and no identical key for over 5% of cases.
Require positive paired lower 95% bounds over neutral contexts, Unpaired
and Copy on intact retrieval and over both trained controls for joint
success. Require at least 85% exact 64-ID reads and a loss of at most
five points versus Copy. Report negative if a point threshold fails,
inconclusive for an interval miss alone. Require all gates for success.
Report the same checks separately for Mixed. For adding teacher prediction,
call an improvement only if Mixed passes, beats Paired in local retrieval
with positive paired lower bounds on both galleries, and its exact 64-ID
rate is within two points of Paired. The two-point tolerance follows F324.
Report pooled neighborhoods descriptively. No selection among intermediate
checkpoints. Use whole galleries stratified by orientation or whole passages
for 5,000 paired draws as appropriate.

## Admission and limits

Require F327 admission and replay plus F328 exclusions, the F327 proof
of input and target separation, three exact prior root or key reproductions
(Start, Copy and Sibling), and correct synthetic retrieval with hard
negatives, shifts, constant embeddings, gradients, and mixed coefficients.
Check a captured update including fresh state, zero and nonzero LR and
teacher behavior. Recheck all panel layouts and decision logic. Stop each
arm at update 4,096 if token accuracy is below 90% on both 2,048 and
4,096. Any early stop makes the joint test negative. Stop on a failed
prerequisite, nonfinite statistic or a stage over 90 minutes. Verify from
serialized models and recount on CPU. Keep the closed exam sealed.
