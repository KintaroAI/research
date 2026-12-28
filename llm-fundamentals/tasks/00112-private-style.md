# F00124 · How much of a writing specialist must be private?

**Plan · 28 December 2026** · [Report](../00124-private-style/README.md)

In the first [F122](00110-natural-practice.md) results two copies
learned natural styles almost as well as with source labels.
Their orientation was opposite across prior orders. Reproduction
is pending. A spelling table is unlikely to be enough here.
Do the copies need separate sets of all 562,176 weights?

## Hold assignment fixed

Use [F122 Winner](../00122-natural-practice/README.md) as the
full-capacity reference in each order. Pin its own initial
weights, moments and clocks, seed 2701. Give each candidate
exactly its recorded assignments, including mistakes. This is
an offline diagnostic requiring a previous run. The index
arrives after prediction and does not influence the forecast.
No learner receives a style or probe label. Each sees the
same 12,288 real passages once. No replay, returned examples,
test feedback or closed exam. Endpoints are F122's 506 unseen
Shakespeare passages and 506 unseen GPT-3.5 stories. The
second copy can specialize on either source.

Keep the same Transformer, AdamW moments on trainable weights,
effective rate of 0.0001, norm clip of 1, true prefixes,
equal-starting causal mixture on the last 96 targets and
one update on all 128 targets of the assigned learner. Use
the identical CPU implementation with one PyTorch thread per
worker. Freeze all shared weights for the whole comparison.
Remove their optimizer states and share storage between paths.
Do not choose rates by the probe results. A miss describes
this inherited training configuration only.

## Compare parameter groups

Use Full's archived forecasts, assignments and checkpoints.
Compare seven predeclared ways to economize, at one learning
rate each. In each group, only the named parameters have
separate values and moments for the two learners.

- **Vectors** takes every one-dimensional parameter, as in
  [F99](../00099-lock-map/README.md).
- **Interface** takes the tied character embedding, positions
  and final normalization.
- **First**, **Middle** and **Last** each take one complete
  block, including its attention, feedforward and norms.
- **Attention** takes all query, key, value and output
  projections across all three blocks.
- **Feedforward** takes the three feedforward modules,
  including their own biases.

Keep Single from F122 as the ordinary learning control. Charge
both active copies for initial weights and moments. If a path
has P private weights and the full model has W, shared weights
number W minus P. Count W plus P distinct weights at inference
and W plus 5P values with Adam moments. Report actual counts
and training times with their limitations. Neither frozen
weights nor smaller optimizer states eliminate the need for
two forecasts. Post-hoc selection from F122 also requires
paying for that separate reference.

## Decision before training

For each arm report deployed and individual loss after zero,
256, 2,048, 8,192 and 12,288 updates. Report live mixture,
each live source within it, the 4,096-story return, and first
and last 256 Shakespeare passages. Also count how often these
readers would have selected another winner. Do not let them
change their assignments.

In both orders separately require 0.03 bits per character
improvement or more on Shakespeare by 8,192, at most 0.03 lost
on it during the return, and stories within +0.03 of opening
at both endpoints. Require within +0.03 of Full on both tests
at both endpoints and on the mix, each source in the mix and
the return. Also require beating Single on final Shakespeare
by at least 0.03 at no more than +0.03 cost on final stories.
Check first and last 256 separately as speed diagnostics.
These thresholds match F122. Choose the smallest passing group
by deployed weights. If none passes, identify the smallest
worst cost versus Full and separate failed acquisition from
forgetting. A passing restricted path must still be tested
with its own update decisions.

Stop for changed starts, data or assignment drift, shared
weight updates, duplicated frozen storage, inconsistent clocks,
incomplete observations, nonfinite numbers or irreproducible
outputs. Verify independently and repeat from the reproduced
F122 trajectories. These histories, probes and schedules are
paired evidence from one seed.
