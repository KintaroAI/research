# F415 · Do learned summary keys restore dense attention in a small reader?

[RecSA](https://arxiv.org/html/2611.07232v1) §§3, A, E distills
summary keys before adapting the full language model. Test the
first stage in isolation on the open [F258](../00258-subword-dense/README.md)
reader. Leave whole-model adaptation to a separate test. A closer
match to the teacher's attention need not improve predictions.

## Only train the poolers

Use the same four layers, four heads per layer, rotary base 10,000,
1,024 inputs and checkpoint throughout. Dense is the unmodified
model. Mean and Learned use a chronological tree at every layer,
eight children per node, opening at most eight nodes per level
including the current one. Each query head has its own KV head.
Pool pre-rotation normalized keys and average values. Preserve
chronological order. Rotate with candidate-local positions independently
per level. Exclude the current branch from competition, always descend
into it and stop at the query. Use all remaining summaries and exact
tokens together with no size correction. No additional local window.
Include a latest-eight descent control with mean keys to test the
value of ranking. Test inference with no dense teacher.

For Learned, use one 64-wide pooler per layer shared over all heads
and levels, 32 hidden units, initialized as in Appendix A with input
width rescaled. Distill from the frozen dense model on 1,600 shuffled
training rows from F257, seed 4151. Use 400 updates of four rows on
the score and gate followed by 400 updates on the same rows for the
MLP only. AdamW, betas .9 and .95, no decay, gradient clip 1, rates
.01 then .003, 20 steps of warmup and linear decay to 1/60 over
the last 60 steps. Sample 32 shared positions per batch from 64–1,023.
Use k=4 during distillation. Match the dense attention mass on
the available candidates at each nonterminal level, renormalizing
across them. Include the current node for training only, whose dense
mass stops at the query. It never contributes a summary at inference.
No label or position supervision. Use ordinary text KL, weighting
it .1 in phase two with 10 times the shift penalty. Save both stages.

## Endpoints and stop

Score all 512 F258 name edits. Require strict paired preferences after
both substitutions. Report group and overall results, influence and
exact cue visibility. Measure bits per target on the first 64 complete
report rows. Use paired 95% percentile intervals with 5,000 draws at
story or row level, seed 4152. Read out teacher KL separately on
held text. Report actual candidate counts, parameter counts and
elapsed time. Dense attention is optimized and the gather reference
is not. Do not infer speed from attention counts.

A useful frozen replacement must keep at least 90% of the concurrent
dense wins in aggregate, pass all three F258 floors (80, 80, 128)
and cost at most .02 extra bits per token, about 1% of F258. Credit
distillation above Mean for a gain of at least 1% of all pairs
or .005 bits with a paired interval excluding zero, without losing
over .005 bits or 1% of pairs on the other measure. A point miss
is negative. A bound miss alone is inconclusive. Report effects
separately even if substitution fails.

Before admission verify the checkpoint and corpus. Check tiny
reference descent, exact partition, all-open equivalence, future
corruption invariance, planted and destroyed evidence, causal name
alignment, fixed backbone and stage-specific gradients. Reproduce
dense within two wins per band and .005 bits on corresponding text.
Stop on failed controls, nonfinite losses, audit failure or deadline.
Recompute from the saved terminal state in a fresh process and
recount the decision from saved per-example outcomes on CPU.
