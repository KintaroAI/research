# F393 · Separate the text target from the hidden target

[F387](../00387-subword-sidecue/README.md) trained a correction
head using the stored quote and two objectives. It improved on the
original decoder but had only a small advantage over a head
trained without the clean quote. Does matching the hidden answer
help beyond the ordinary text loss? Can alignment improve while
the words are lost, as [F335](../00335-subword-multistep/README.md)
warns?

## Change only the objective

Reuse the complete F387 Side setup. Same [F357](../00357-subword-bitdepth/README.md)
three-bit root, [F381](../00381-subword-traverse/README.md) sparse
router, quote, correction MLP, normalization, training starts,
order, initialization, optimizer and data. Rebuild the feature
archive and require its digest to match. Each example receives
a recovered parent and two generated leaves plus the true quote
encoded by the frozen writer. The answer encoding and
answer IDs are training targets only. Keep the writer, router,
decoder and target encoder frozen. No closed exam.

* Blend is F387 Side, reloaded and replayed from its final checkpoint.
  Use text cross-entropy plus half the cosine loss to the frozen
  encoding of the original eight-ID answer.
* Text removes the cosine loss.
* Wrong uses the Blend objective but rotates the hidden targets by
  half the training records. Keep the same position within the
  other record. The true subword IDs still supply text loss.
  This checks whether a generic regularizer could explain a gain.
* Latent optimizes only the cosine loss, averaged over two
  256-coordinate slots. Read out its results through the same
  decoder. This is a latent reconstruction target. The writer
  already included the hidden answer in the stored root.

Use the original uncorrected read for reference. Train each new
head from F387's initialization for four passes of 1,048,576
examples, in 16,384 updates of 256. Validate at 0, 500, 2k, 4k,
8k and the endpoint. Stop a fit that loses over 20 points of
known-address subword accuracy against step zero at both 2k and
4k. Allow a large drop because a pure embedding loss might lose
words early. Stop on nonfinite values. Bound each fit to 800 seconds
and the three together with training feature preparation to
3,000 seconds. An incomplete Text or Wrong makes the primary
comparison inconclusive. Keep Latent's stop result separately.

## Outputs and thresholds

Use the same 512 F348 pilot and 8,192 open report stories.
Keep all 65,536 questions. Recompute sparse reads from one root
and one exact eight-ID quote at a time. Repeat the reads at the
known address. Report location, fraction of subword IDs restored,
entire eight-ID answers, and joint location with entire answer.
Count recoveries and losses against the unchanged decoder.
Report all comparisons with no tuning. These are matched
differences on a reused panel, with one initialization.

For the primary claim that the true hidden objective improves
usable text, require these paired 95% lower bounds after sparse
routing.

* Blend over Text at least 0.25 percentage points for joint
  accuracy and 0.10 points for individual answer ID accuracy.
  A quarter point corresponds to about 164 complete answers here.
* Blend above Wrong on both scores.

Use 5,000 paired resamples by whole report story with seed 3931.
For each head also report the post-correction cosine against the
true hidden answer and against its sibling, the original quote.
Measure both at a given address and report the difference. The
true-minus-sibling margin checks for common movement of both
similarities. This diagnostic cannot substitute for the text gate.

## Setup and replay

Before fitting require verified F387 results, matching paths,
inputs, schedules and pilot readback, including 511 original and
597 Blend exact answers at the supplied address. Confirm that
new losses match their separate terms, the original Blend update
is reproduced, changing labels has no effect on the forward
result, changing the excluded target has no effect on each
single-objective update, and rotating donors changes the
supervision. Verify CPU accounting on an exact and a damaged
answer. Check gradients and frozen models. Recreate all training
features, final reads, corrected-answer diagnostics and gates in
a fresh process. Independently recount the schedules, donor order,
choices, latent cosine terms, scores and intervals on CPU.
