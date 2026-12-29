# F178 · Replay recorded attention without a Transformer

**29 December 2026** · [F174](../00174-search-routes/README.md) · [F177](../00177-search-groups/README.md)

## What this should make possible

Capture once. Give new algorithms a real next query and causal
access to original keys and values without invoking any model.
Reconstruct any requested rows of a causal attention matrix,
including entire small matrices, on demand. Compare the probability
row and the resulting vector. A previous attention matrix alone
cannot determine the new query. Store normalized projected inputs,
including the current self key. Never give the dense target to the
candidate. Keep the reference and candidate costs separate.

## Data and decision

Capture both pretrained F157 Dense readers at 8,192 bytes with
F151 normalization in FP32, TF32 off, RTX 4090. Use F146 validation
row zero for development and open report row 32 for a separate
check. These readers have been studied on the open report set.
Store post-projection Q, K, V, actual head outputs and input bytes
with source and content hashes. Include every position. Keep the
portable arrays and all outputs in the data folder.

Use only CPU NumPy and Python's standard library for candidate
replay. Score 128 query positions 4,111 through 8,175 in steps
of 32 per head across four layers and four heads on each case,
as in F174. Measure total variation of each reconstructed row
(half absolute probability error), relative RMS attention-output
error, fraction of remote probability read exactly, remote peak
block recall and actual numbers of index and payload reads.
Keep local reads separate. The reference may scan all keys. Index
construction is separate from routing, expand uniform summary
votes only in evaluation. Expose individual results and plug-in
examples. These are fixed full-model states, so testing completed
models on ordinary loss remains necessary.

Compare Full, Local, Recent with summaries, Mean dropping summaries,
Mean retaining summaries (Tree), and Tree keeping eight time groups
per skipped node in each tested head (Time8). Include a query-blind
control that uses the preceding query instead throughout a Tree
read of the current prefix. This is stricter than reusing previous
choices while rescoring with the actual query. Compare the relevant
layer-two outputs to F177 separately. These are descriptive diagnostics.
Require the practical framework to meet all of these conditions.

* Recreate full rows from saved Q and K. Their weighted output
  must agree with native attention to 0.0001 maximum absolute error
  on every scored position. All row probabilities must normalize.
* On validation row zero, match F174's Mean and Tree remote mass
  and relative RMS within 0.001 in aggregate on each start. Require
  concordant gains in output RMS from retaining skipped siblings.
* Replay with the system Python, no PyTorch or checkpoints. Rebuild
  and rescore recorded outputs independently. Require a damaged
  query or value control to move the results, and verify prefix-only
  access, malformed selections, disjoint groups, future edits and
  arbitrary requested matrix rows. Demonstrate an external plug-in.

Stop for bad captures, incorrect reference or missing groups. Limit
to 30 minutes of compute. Qualify with both seeds and both streams.
Use only open text. No training, no inference on a closed exam.
