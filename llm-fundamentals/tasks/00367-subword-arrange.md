# F379 · Do four messages need to interact to recover order?

[F359](../00359-subword-ordering/README.md) showed a large gap between
touching fragments and interrupted ones. Freeze the student from
[F354 Split](../00354-subword-relative/README.md). Learn to arrange
four of its existing messages using chronological text as the only
supervision. Do pairwise connections add predictive information
beyond cues in individual pieces about story position?

## Three readers of exactly the same fragments

Draw 262,144 distinct starting positions, PCG64 seed 3791, uniformly
on F257 training data. Each 112-ID window must be free of blank
lines, including across subword boundaries. Allow single newlines and
overlapping windows. Keep 16 IDs and skip 16 three times, then keep
the final 16. No start offsets, actual dates or cross-fragment
encoding. Store each isolated piece as F354's two FP16 vectors.

Apply LayerNorm and a shared 512 → 256 SiLU hidden layer to each
fragment. Produce four position scores and a query and key of width
64. Train on all 24 permutations of the same four inputs with one
correct order and softmax cross entropy. No language model or
order-dependent features in the readout. Use the same initialization.

* **Stage** sums the four assigned position scores. This can learn
  phrases more typical at particular parts of a story. Its queries
  and keys do no work.
* **Link** also adds the three adjacent query and key products,
  scaled by 1/8. This has the same hidden size as Stage, with
  32,896 more participating output weights and biases.
* **Random** is Link trained with a fixed random order per example
  (PCG64 seed 3792) as a negative control. It gets the same texts.

Use four passes over the training examples in newly shuffled order
with seed 3793. AdamW, batches of 256 examples, 128 warmup steps to
.001, cosine decay to .0001 and unit clipping. One initialization
seed 3794. Use the final checkpoint. No intermediate selection.
For diagnostics remove the link terms, remove the position terms,
and substitute keys from the following shuffled story in the
finished Link. These edits to a co-trained head can be disruptive.
Stage trained by itself is the main control.

## Frozen open tests

Use the original shuffled fragments from F359, and also gaps 8
and 32 from F366's design. Choose the highest sum of scores across
the 24 permutations. Report exact orders, correct directed links,
pairwise order, first and last positions and ties. Compare to the
unchanged F359 Split with student targets. Limit this claim to
these open stories, one fit and this simple readout. The original
order may be ambiguous. Factorial scoring is a small diagnostic.

On gap 16 require 12% exact and 32% links with Link. Require at
least two percentage points more exact than Stage and than Split,
positive lower 95% bounds on both paired differences, and positive
lower bounds against Random and wrong-story keys. Use F359's 5,000
story resamples. Call a point miss negative, a bound-only miss
inconclusive. Score changes at other distances and for sentence
openings are diagnostics. Also report how often the trained
head finds the exact order with all pieces touching.

## Check before fitting

Recover F359 Split scores and source panels. Require 99% of
individual test messages to decode exactly on each panel. Check
sampling, omitted text, permutation equivariance, known ordered
and tied examples, random target mix, Stage gradients, a rehearsal
update and checks on the decision rule. No fit if a control fails.
Check weights, saved scores and decisions by checkpoint replay,
plus independent CPU recomputation of the path scores from saved
projections and of the metrics. Fail on nonfinite data or unequal
replay. Use GPU 0, 60 minutes per command, 125 minutes overall.
Keep the closed exam sealed.
