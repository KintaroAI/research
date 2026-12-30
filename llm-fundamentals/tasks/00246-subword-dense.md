# F258 · Does a subword model use earlier names?

Qualify a text reader before testing compression. Use [F257](../00257-subword-corpus/README.md)
on open F146 data, no closed exam. The [byte reader](../00248-path-deploy/README.md)
used different positions, capacities, text units and training.

## Training

Seed 2581 on the 4090. Four pre-norm causal layers, width 256 with
four 64-wide heads, rotary positions at base 10,000, RMS-normalized
queries and keys, GELU feed-forward width 1,024 and final LayerNorm.
Use one 14,098 by 256 embedding table. Tie text prediction to the
first 10,000 rows. Never consume or predict the two query or 4,096
code IDs. Keep those rows identical to initialization.

One pass over consecutive rows of 1,024 shifted targets. Shuffle
whole training rows with seed 2581, eight per step, excluding only
the incomplete row and minibatch. Mean cross-entropy, AdamW with
betas 0.9 and 0.95, decay 0.05 on matrix weights except the table.
Clip gradient norm at one. Warm up over 1,000 steps to 0.0005 then
cosine decay to 0.00005. Use BF16 autocast, Flash attention and FP32
weights. Log loss and norms. Check validation at steps 0, 500, 2k,
5k, 10k, 20k and the end. Stop at 2k for validation loss above uniform,
or on nonfinite values. No checkpoint selection. Save the final model.

## Paired evidence

Rebuild every open [F228](../00228-fold-scatter/README.md) and
[F242](../00242-path-transfer/README.md) prefix through each second
spelling from hash-pinned fixtures. Bind document and template identities.
Align spans in byte space including a leading space when the tokenizer
takes it. Verify full segmentation. Use one shared crop across four
variants per story to fit 1,024 IDs, cutting unrelated context only at
a valid text boundary. Right pad with an ordinary ID. Give the model
only text IDs. Score the complete candidate sums of causal log2
probabilities. Require strict preference for both corresponding spellings
to win. Influence is the median half-change in log odds in bits.

Require 128 F228 medium, 128 F228 far, 256 F242 and 16 separate pilots.
Count true subword distances. Test oracle, reversed and fixed preferences,
shared initial piece and unequal lengths. On pilots check first-answer
logits with a future edit, visible spelling edit and identical cues.
Check all four variants with a second reduction. Recount F242 at
gaps below 1,024 bytes and above or equal. Report equal token length
subsets to expose position and length confounds.

## Decision

Require at least 80 wins in each F228 cohort and 128 in F242 with
positive influence in each, conservative floors relative to the
byte comparators. Over 256 full report rows of 1,024 targets require
lower loss than add-one smoothed training frequencies. Report cost
per subword and target byte, top choice accuracy and training time.
Retokenization changes the exact window. Measure exposure afresh.

Before training require F257 success. Check changing inputs and rates,
a warm update against eager, tied projection and inactive reserved
rows, known answers, gradient flow, shifts and causality. Require a
fresh reload and independent recount of schedule, scores and decision.
Check alternate reductions within 1e−5 bits per spelling and 1e−5
bits per token on passages. A qualified miss is negative. A failed
setup, verification disagreement, missing evidence or a command over
45 minutes blocks use.

## Measurement repair after the initial verification stop

The original 3D FP32 evaluation reduction failed the prescribed
1e−5-bit passage tolerance. Preserve that attempt separately. Train
again with the same seed, schedule and optimizer after checking two
independent FP64 reporting reductions. Flatten the batch and position
axes for scoring. Exercise a confident 10,000-way prediction and
a uniform control before training. Evaluate the maximum difference
against the analytic log probabilities on both setups. The initial
admission, training and decision thresholds remain unchanged. Require
all original checks again. Use the same field for the plan digest
in the CPU audit as in the admission evidence.
