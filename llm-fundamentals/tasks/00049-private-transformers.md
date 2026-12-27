# 00049 · Can 20,000 tiny Transformers retain more than 200?

**2026-12-27** · [F00062](../00062-private-transformers/README.md)

[F00042](../00042-small-networks/README.md) gave every expert its own
feed-forward next-character predictor. Repeat its growth comparison
with a complete private decoder Transformer for each route. Keep the
same starting numbers across routes, independent parameter storage and
the same training and evaluation protocol.

## One change to the predictor

Use one causal block of width 16, one attention head and pre-normalization
before attention and before a width-52 GELU feed-forward layer. Include
both residual connections, final LayerNorm and an untied output projection.
Each model owns learned 27-symbol and eight-position embeddings, all
biases, and all other parameters. No dropout or shared learned weights.
Use the PyTorch embedding, linear and LayerNorm initializers, with a
single 16 to 48 affine projection for queries, keys and values. Each
active model has 3,935 parameters, versus 3,931 for F00042's MLP.

Only the last position predicts an answer. Compute its query against
the eight keys and values and evaluate the attention output, feed-forward
and head only at that position. With a single block, no later attention
needs the other output positions. Check against an independent PyTorch
decoder using all positions and a triangular causal mask, including
gradients, repeated IDs and local optimizer updates. Verify inactive
weights, moments and clocks remain unchanged.

## Match F00042

Train exactly two banks of 200 and 20,000. Use seed 2742, F00042's
normalized Tiny Shakespeare (S) and GPT-4 TinyStories (G), four passes
of S then four of G. Each pass shuffles its 786,425 eligible targets
in the original order for that pass. Use eight preceding characters
from the same split. Assign the final four characters through the
original fixed balanced shuffled table. Divide its 20,000-way IDs by
100 with integer division for the 200-way condition. Exactly one expert
predicts each target. No source information, replay, routing changes,
extra seeds or tuning.

Use float32 and the same local Adam as F00042. For every batch of 128
targets including a short final batch, update each represented model
once on its own mean cross-entropy. Learning rate 0.003, betas 0.9 and
0.99, epsilon 1e-8, no decay or clipping. Match F00042's data, assignment,
shuffles, traffic and local clocks. Record pre-update losses and both
frozen open tests before learning and after passes one and four of each
stage. Each test has 65,529 targets. Report starting scores, forgetting
from the switch, absolute final scores, active and total storage, usage
and overlap. Reuse F00042's one, 200 and 20,000 MLPs and cumulative
four-character counts with additive 0.1 as references.

## Same decision and checks

Stop a failing arm after the first pass on either text if its own
held-out loss is at least the uniform 27-symbol code. Stop on nonfinite
loss, data or optimizer mismatch, failure of causal equivalence or
isolation. Declare growth successful only if the 20,000 bank

* costs at most 0.05 bits per character against 200 on S at the switch,
* costs at most 0.05 on final G, and
* saves at least 0.05 on final S.

Keep this separate from comparisons with the older predictors. Verify
with a full second GPU pass using the identical seed, including model,
moment and counter hashes and held-out losses. Independently check saved
predictions on CPU with the full triangular decoder. Save inference
checkpoints at the switch and end, results, checksums and an offline
viewer. This tests a fixed routing table and short character histories.
More models also change stored capacity, local step counts and exposure.
