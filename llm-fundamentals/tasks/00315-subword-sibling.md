# F327 · Can a missing sibling teach a tree to group words by meaning?

**30 December 2026 · one start per arm · open probes only**

[F314 Eight](../00314-subword-dose/README.md) copied 89.99% of passages exactly.
[F299](../00299-subword-adjacent/README.md) taught an index to use neighbors, but a
search-only tree lost its text. [F310](../00310-subword-breadth/README.md) found
that copy-only geometry recovered related words just above 12.5% chance.
Test whether predicting a continuous missing branch, alongside copying, keeps both
abilities. This adapts the [I-JEPA principle](https://arxiv.org/pdf/2301.08243)
to disjoint spans. The teacher sees the target span alone. This excludes the
visible span from that target, at the cost of contextual information.

## Three matched continuations

Use the F314 Eight checkpoint on the 3090. Use F257 training text only. Seed 3271
initializes a shared encoder projection and a directional predictor. For each
of 8,192 updates sample 32 contiguous blocks of 64 subwords with replacement
(seed 3272), without story metadata. Some boundaries can cross stories.
Seed 3273 draws eight distinct positions and uniform replacement IDs per
block. The altered text is also the reconstruction target. Use F263's tree
loss at all four depths. AdamW, clipping and BF16 attention follow F263.
Use a 256-step warmup to 0.00005 and a cosine decay to one tenth.

In a second view of the clean block, independently encode four spans of
16 IDs each. Their two 256-element FP16 vectors are sufficient to predict
a 128-element search key. From this key and a left or right indicator,
predict the 512 coordinates of the other child of the same 32-ID parent.
Use both orientations. The target is the teacher's normalized representation
of that other child, standardized per coordinate over the batch before
normalizing each row. The teacher starts at Eight and moves 0.004 toward
the live tree after each optimizer step, without gradients. Its targets never
enter the live encoder. Only the loss and post-update teacher use the pairing.
No label, synopsis or keyword position enters training.

* **Copy** computes the same branches with zero predictive weight.
* **Shift** adds one minus cosine to the objective, with target pairs
  shifted one whole 64-ID record around each batch.
* **Sibling** uses the same coefficient of one and the real pairing.

Report the starting point separately. Keep updates, inputs, initial weights,
teacher rule and example opportunities paired. Store intermediate training
losses, elapsed time, parameters, token counts and checkpoint hashes.
Read validation at the start, 512, 2,048, 4,096 and 8,192. Stop on nonfinite
statistics or a failed setup. If token accuracy falls below 90% on both
2,048 and 4,096 validation reads, stop that arm and declare the combined
test failed. No favorable interim selection.

## What must improve

Use [F313](../00313-subword-filtered/README.md)'s 768 excerpts in 48 balanced
eight-way galleries. The primary key is the projection of the saved 16-ID
packet centered on separate validation packets and scored by cosine.
Also measure the raw packet, a neutral replacement, moving the category word,
fixed contexts, distinct keys, and effective dimension. Use the same packet
to reopen the selected destination. Record whether the chosen excerpt and
all 16 restored IDs were correct. Compare fresh 64-ID reads on F263's 2,048
open reports against Copy and the initial Eight. Include initial byte
compatibility by reading the starting model's root with the changed reader.
Use paired 95% intervals from 5,000 resamples, by gallery stratified by
orientation or by entire passage. Ties split credit.

Require Sibling to reach 25% correct groups, exceed Shift, Copy and its
own neutral result with positive paired lower bounds, exceed chance in both
directions and at least six of eight categories, and never assign more than
5% of intact inputs an identical key. Require at least 20% correct locations
with exact return and a positive paired gain over both controls on that
measure. Require at least 85% exact passages from the new root and a loss
of at most five points relative to Copy. These are development gates from
F310 and F314. A gain in association must also be compared descriptively
with [F315](../00315-subword-countwords/README.md)'s 27.86% count reference,
which used a different sample. Uncertain differences are inconclusive.

Separately, for held-out groups of eight 32-ID excerpts, pair each first
16 with its real continuation and seven distractors. Compare predicted
vectors to the standardized EMA targets, in both directions. The candidate
bank includes the true target among the eight, with no ordering hint.
A positive Sibling minus Shift paired lower bound on this easier task
is evidence of local predictability only. This is a diagnostic with
batch-dependent normalization, unsuitable for pricing a deployable index.

## Qualification and reproduction

Require the exact F257, F314 and F313 inputs and source hashes. Test
that no target excerpt is in its paired visible span by construction,
and that changing a target leaves the visible encoding unchanged.
Require correct synthetic identity and failed displaced retrieval on
all 768 choices, correct edits and positions, and decision boundaries.
Require fresh optimizer state, identical initial trees, zero movement at
zero rate, motion at nonzero rate, EMA arithmetic and gradient isolation.
Require the actual Eight checkpoint to return at least 85% of the
2,048 report passages and within one percentage point of its archived
rate, over 95% exact single 16-ID excerpts, and at most 5% token
agreement when swapping unrelated roots. Check byte readback,
donor rotation and reversed order. Admit via the lab before fitting.
Repeat the terminal read from saved models and recount independently
on CPU. This is a transfer study using familiar words, one corpus and
repeated open tasks. It cannot establish language emergence, universal
semantic groupings, or reliable long-term storage. Keep the closed exam sealed.
