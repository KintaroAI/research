# F190 · Can one learned token describe eight text states?

**29 December 2026** · [User proposal](../../LEARNED_SUMMARIES.md) · [F189](../00189-search-transfer/README.md)

## Claim and scope

Compress eight consecutive states from a frozen text Transformer
to one vector of the same width. A separate Transformer decoder
receives only that vector and position queries. Test the ability to
restore the original vectors in order. Ask whether the original
frozen upper layers can use those restored states. This is a first
test of memory. No evidence here could by itself establish an
emergent language or a speedup.

Use F157 Dense 1461, input length 8192, the 256-dimensional residual
after layer two. Freeze all original weights. Use the first 128
training sequences of F146, a separate validation row and 16 open
report rows 320–335. Do not train the source on these records.
Standardize using training mean and global centered RMS. Keep a
separate copy of the source byte streams and verify their hashes.

## Controlled comparison

* Direct repeats the mean of eight states. No training.
* Mean trains a decoder from the same mean.
* Set applies a Transformer block before averaging without adding
  position embeddings inside the compressor. Source vectors may
  already contain order information.
* Ordered uses an identical block but adds positions before encoding.
  Learn positions and network weights jointly. Use identical decoder
  starts, optimizer, training order and lengths across fits.

One noncausal encoder block per learned summary, one decoder block
over the eight output positions and a readout. No bypass of the
single width-256 message, teacher forcing, or caches across groups.
Train three disposable models on the 4090 with normalized state
MSE only. Use 4000 deterministic AdamW updates of 128 groups, BF16
autocast with FP32 parameters, peak rate 0.0008, 100-step warmup
and cosine decay to a tenth. Check validation at 0, 500, 1000, 2000
and 4000. Keep the final versions. One start is a pilot.

## Evaluation and checks

Measure centered MSE relative to constant-mean prediction, including
per-slot errors, and compare reverse-input, erased and reassigned
messages. Assess native top-layer next-byte loss **only at completed
eight-byte boundaries**, where a summary sees nothing beyond the
prediction position. Compare agreement with the original predictor.
Do not use interior predictions for causal quality. Verify causal
invariance to edits beyond a boundary, signal sensitivity and byte
offsets, exact native split, correct dimensionality, decoder isolation
and permutation invariance of the Set control. Check optimizer
steps and gradients on disposable fixtures. Abort at admission
failure, nonfinite training or 12 minutes compute. No closed exam.

Pass if Ordered reduces report state error by at least 20% against
Mean and 10% against Set, reversal increases error by at least 10%,
and its causal boundary loss improves over Mean. Report remaining
loss against native separately. If only reconstruction passes,
inconclusive. Compare one summary vector's bits to latent and source
bytes. Keep the decoder weights and normalization cost visible.
