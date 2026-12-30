# F247 · Can a streaming reader follow four paths online?

[F232](../00232-forest-stream/README.md) appended one byte
at a time but discarded old children. [F237](../00237-forest-archive/README.md)
retained them off-device. [F240](../00240-path-prefill/README.md)
searched at every byte with a complete prompt already available.
Test the actual append, retain and search cycle together. Keep
the fourth layer's merged children on the device. Only this
layer searches. Use the original F157 frozen weights, both
starts on the 3090 at batch one, 8,192 bytes, FP32.

## One implementation across readers

Use one incremental cache per layer and a single-query attention
kernel shared by Dense, Recent and Key4. All compute the complete
model including the next-byte logits every step. Reduce each
live page of 128 keys separately, then combine with the exact
normalization across pages. Use F232's page scheduling, occupancy
and log counts. Include one incomplete causal page. No scan over
padded future history. Store at most the current live pages in
layers one through three of the trees, with one exact preceding
block in each. The last layer keeps four preceding blocks exact.

Before a final-layer merge in Key4 copy both children to stable
heap addresses. Write each child's archived K/V once and leave
it unchanged. Retain the merged parent on the live frontier.
Rank the current eligible means by the query's unweighted dot
product. Reopen four per head to their original keys, at each
fork following the stronger child and retaining its sibling.
Charge for branch steps, gathers, corrections, device storage
and host scheduling. At fixed width and path count the number
of live scores and descent steps per query is logarithmic.
The addressable archive is linear in prompt length.

Use single-step CUDA graphs by occupied shape and warm them
without carrying any prompt into the measurement. Exclude graph
capture, static geometry, compiling, reset, input transfer and
scoring from timing. Retain inputs on device. Measure the full
forward time including cache maintenance and GPU synchronization.

## Gates and decisions

Use F146 report passage 256 for pilots on both starts and 257
for measurement. The same inputs anchor F232 and F240. Verify
their archived evidence, data and source hashes. Check every
page address against the chronological cover, including all
merges and archived children. Check the actual read with and
without opening against direct FP64 readouts on synthetic data.
Require that the opened paths change output. Check prefix
invariance and sensitivity to an edit on the live graph.
Test every output position against each arm's own independent
parallel read. Do not seed the cache from a parallel pass.

**Fidelity.** Use F232's 0.001 maximum logit error threshold
for Dense and Recent. A tiny rounding change in a top-four
selection can change the path discretely. For Key4 require
at least 99.9% of byte positions to meet that logit bound,
allowing at most eight exceptions in a passage. Report every
exception, the maximum discrepancy and argmax changes. On both
starts require absolute difference in passage bits per byte at
most 0.0001 for all arms. This permits one discrepancy of about
0.8 bits in 8,192. Require at most one merge per layer per
retirement, the F232 active allocation, no repeated archive
writes and at most 32 MiB extra final-layer K/V at 8K.

**Speed.** After warming all readers, use all six permutations
and compare each complete Key4 stream with its corresponding
Dense stream. Require median within-order gain of at least
1.25× on both starts. Also report absolute time per byte and
overhead versus Recent. The joint decision requires both
fidelity and speed. Reuse the same timing observations on
verification. Report persistent storage and temporary work.

The comparison is one timing and numerical check. It does
not estimate name recall or speed in generation with sampling.
Reload the models in a fresh process, recompute the streamed
logits and check scores, layouts and timings independently.
Stop before comparison on failed admission or as inconclusive
on verification failure, nonfinite values or over 15 GPU minutes.
Keep failures. No training or closed exam.
