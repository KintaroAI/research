# F536 · Make every candidate correct for a different question

[F533](../00533-recsa-branchread/README.md) gained 25 correct shortlists
but only three actual answers. [F522](../00522-recsa-rerank/README.md)
let a small Transformer read each candidate with the question. Its
advantage largely survived changing the question. A training shortcut
is possible when only the positive passage was ever used as a source.
Teach the same model in groups of eight where every passage is correct
exactly once. Does choosing between similar sources teach a useful
interaction, including on late introductions?

## Fit two copies on the same existing masked views

Use F522's 65,536 pairs and separate 4,096 validation pairs. Each
pair gives a masked 48-ID source, a masked 32-ID question and their
frozen F520 Hard vectors. Randomly permute pairs separately in each
split using seed 5361. Partition into banks of 512. Group each bank
into 64 sets of eight in two ways.

* **Random** takes consecutive sets of eight in the permutation.
* **Cluster** builds F444's balanced content tree on **keys only** and
  takes sets of eight from its final order. These keys tend to share
  features, making the identification harder without conditioning
  distractor selection on the question.

Each set gives eight training rows. Join each question to the same
set of keys, assigning the lone label to its own paired source.
The cross-encoder scores the eight options independently. There
are no row positions or labels in the network input. A key-only
score by itself selects exactly one correct identity per set under
a common tie order. No gradient from the report panel enters training.
Use F522's architecture, weights at initialization, additive correction
to cosine divided by .07, query order, training hyperparameters and
checkpoint rule. Two passes of 32 questions for 4,096 steps with AdamW,
peak .0001, 128 warmup steps and cosine decay, norm cap one. Take
the least validation cross entropy of 512, 2,048 and 4,096 updates.
Require at least 20% raw held-out accuracy per arm and 10% after 512
steps. Stop if nonfinite. Report validation results within each
design since the negatives differ.

## A real decision on an unaltered shortlist

Use F533's actual eight Residual finalists for every question in
the F528 matched panel at 16K. Count all 384 cases, including
misses. Keep the raw cosine intact for all interventions. Compare
Raw, F526 Key, F522's original Joint, Random and Cluster. For the
last three, exchange just the question read by the additional
scorer with a different question in the same stratum (rotate by
192 stories). Include separate diagnostic scores for the added
correction by itself. Also test adding the stored Key to Cluster,
with and without exchanging the question read by Cluster. A score
alone is no guarantee that the right memory reaches the reader.

For each proposed choice run F533's actual Age4 reader with one
group opened at apparent distance 128, the same across edits.
Cache identical story/address pairs. Score hits to the aligned
group, exact position and the original requirement that each of
two edits favors its own answer, with both edits ranking first
also reported. Evaluator supplies the question time.

Cluster must improve strict wins by at least eight over **both**
Raw and exchanged Cluster with positive paired 95% lower bounds
and no net loss for Later on either comparison. Apply the same
test with Key included against Key alone and that arm's exchange,
and to Random on its own. Compare Cluster and Random directly
on identical test questions. Credit deliberate clustering only
for a positive lower bound on their difference. Primary decision
uses Cluster alone. A point miss is negative, a bound-only miss
inconclusive. Use 5,000 paired resamples of 192 matched sets,
seed 5282, as in F528.

## Controls and limits

Reproduce F528's pilot, F533's frozen fallbacks, 235 correct
shortlists and eight raw sample forecasts. Bind source and model
hashes. Check separate splits, exact masked views, diagonal labels
and one-to-one membership, a planted-signal test, exchanged
questions and decision boundaries. Freeze the original model.
Require deterministic checkpoint replay, fresh reader replay and
independent CPU reconstruction of group assignment, learned score
application, rankings, statistics and decisions. Single tuning
seed. Reused open data. No inference on unseen tasks, no closed exam.
