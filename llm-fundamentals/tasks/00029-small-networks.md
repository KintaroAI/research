# 00029 · What if each tiny expert were a complete language model?

**2026-12-27** · [F00042](../00042-small-networks/README.md)

[F00023](../00023-wide-bank/README.md) tested 20,000 candidate units in one
shared Transformer layer. Here each predictor has its own input weights, hidden
layer, biases and output distribution. Can allocating 20,000 of these complete
models give useful retention when 200 would forget the earlier text?

## Single pilot

Use the normalized Shakespeare and GPT-4 TinyStories streams from F00033,
one seed 2742. Train four passes on S, then four on G with no S updates.
Shuffle all eligible positions once per pass in a common seeded order. Give
each target exactly eight preceding characters from its own split. Score both
frozen held-out tests before learning, after pass 1 and 4 of each stage.
Record pre-update prediction scores too. Use existing F00033 checks for
128-byte repeated text. Shorter passages and character contexts may recur.

Compare 1, 200 and 20,000 independent MLPs. Each sees eight 27-way one-hot
characters and predicts the next, with private 216 × 16 GELU and 16 × 27
affine layers. Start all from identical numbers in independent storage.
Every prediction activates one complete 3,931-parameter model. Use the last
four characters in base 27 to index a shuffled, fixed balanced table assigning
suffix types to the 20,000 models. Divide those IDs by 100 for the 200 version.
No task IDs, frequency fitting or target lookahead. Also report a simple suffix
count table with additive 0.1 smoothing using the same training exposures.

One common batch of 128 targets, including the short final batch. One Adam update
for each represented model on its own mean cross entropy per batch, rate 0.003,
betas 0.9 and 0.99, epsilon 1e-8, no decay, clipping or shared optimizer time.
All unused weights and moments remain unchanged. Verify against separate models
on a repeated-ID batch and test immobility. Compute per-branch sample counts,
unused models, single updates, overlap of active sets and unseen suffix rates.
Report the different numbers of local optimizer steps and total storage.
No assumption that smaller active cost means faster execution.

## Decision

Stop only the failing neural arm after the first pass of either stage if its
own held-out BPB is no better than the uniform 27-symbol code. Halt on nonfinite
loss or failure of isolation or data checks. For a growth win require 20,000 to
be within 0.05 BPB of 200 after S training and on G after the switch, then
better by at least 0.05 on final S. Report S damage from each model's own
starting point. Evaluate the final pair of scores even if a less accurate
starting model forgets less. Compare with the single predictor and suffix
counts for context. This tests a fixed dispatch rule on small neural predictors.
It cannot establish what a bank of 20,000 independent Transformers would do.
