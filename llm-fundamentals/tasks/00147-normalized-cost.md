# F159 · Which part of the normalized Transformer saves time?

**29 December 2026** · [F144 graph timing](../00144-graph/README.md) · [F156 normalized reader](00144-story-normalized.md) · [F157 native context](00145-story-normalized-long.md)

Should we test pooled history with full channel mixing on longer stories?
[F144](../00144-graph/README.md) measured a 1.66× speedup for Cross
over Dense on one 8,192-byte stream. It changed two things at once.
[F151](../00151-qk-scale/README.md) found that scaling queries and keys
added about a third to short-context step time. Find out whether pooling
alone clears F157's useful speed margin after paying that cost.

## Design

Use a single idle RTX 4090, the actual F156 normalized reader and F144
captured Step. Hold four layers, width 256 and heads of 64 fixed.
Compare the two channel choices at each history choice.

| Channels | Full causal history | Local attention and pooled history |
|---|---|---|
| Full | Dense | Tree |
| Two alternating groups | Exact | Cross |

Use 16,384 targets per update for 8 × 2,048, **2 × 8,192** and
1 × 16,384. Include 1 × 32,768 separately with twice the targets to
test scaling. Compare readers only within a shape. Use disposable updates
on GPU-resident random byte batches. No corpus, held text, trained weights
or closed examination. This measures training-step cost only. Neither
story quality, time to a given loss nor inference speed follows from it.

Use BF16 Flash attention, FP32 parameters and loss, pre-pooling Q/K
normalization with epsilon 1e-6, clipping at norm one and capturable
fused AdamW with weight decay .05 and betas .9 and .95. Include copying
the next byte batch and device rate, forward and backward, clipping,
optimizer and storing the loss and gradient norm on device. Exclude
loading, batch generation, capture, warmup and evaluation from step time.
Report synchronized graph startup separately and peak allocated GPU
memory over construction of the step and all updates with resident
model, inputs and optimizer. Discard weights after each job.

## Admission before timing

A faster reader may have silently skipped normalization, used the wrong
path or failed to update. Requalify on any input, code, device or setup
change. Check the F156 setup, sources, initial weights (1461) and all
100k scheduled rates against its independent formula. Check channel
groups, permutations, attention kind and projection hooks. For each arm
compare a 512-byte FP64 prefix with explicit normalized attention and
dense block matrices (maximum logit error below 1e-7). This small
reference crosses pooled block boundaries. It does not test every long
prefix. Show that disabling normalization changes logits by over .001.

For every arm and native shape require all four BF16 projections to match
the F151 transform, values unchanged, with the F156 bound at most 8.2
including pooled keys. Check suffix edits at 127, 128 and half the
context, with prefix logits changing by at most 1e-5. Test the clean graph
without extra instrumentation against eager for eight fresh batches.
Use the first eight F156 rates with rate four replaced by zero only in
this parity test. Require fresh input and rate, reset weights and
optimizer, correct optimizer counts, finite loss and gradient norms,
no movement at zero rate, and movement overall. Check stale first batch
and stale first rate separately on each later step. Require F144's
maximum absolute loss gap of .01 nats and final weight distance at most
2% of eager displacement. These short checks do not establish long-run
agreement. Stop before timing if any prerequisite fails.

## Timing and decision

Run four rounds with fresh initial weights, seeds 1461–1464, and CPU
byte seeds 1591–1594. Hold batches and rates identical across arms
within shape and round. Dense/Tree and Exact/Cross each share initial
weights. Rotate a fixed shuffled arm order so each runs once in each
position per shape. Use the first 88 F156 ramp rates, eight warmups then
five synchronized wall measurements of 16 consecutive updates per job.
Keep all samples. Verify all combinations, seeds and order, input and
rate digests, counters, finite measurements and the decision from raw
times. Use the median milliseconds within each round for paired ratios.
Report overall medians and targets per second as descriptive values.

**Primary** · Tree clears the useful speed margin if Dense time divided
by Tree time at 2 × 8,192 is at least 1.25 in every round. If every
round falls short, record a miss. Mixed rounds are inconclusive. Report
the other ratios descriptively. Exact/Cross also isolates pooling.
Dense/Exact and Tree/Cross isolate the combined effects of packed
projections, regrouping and fewer optimizer parameters. Dense/Cross is
the joint comparison. Do not infer that any effects are additive.

Stop on failed checks, nonfinite values, OOM or ten minutes of combined
preflight and benchmark execution, excluding topic tests and the wait
for lab admission. Incomplete timings are inconclusive. F144's 4090
measurements, doubling its 1 × 8,192 estimate for batch two, approximating
each control by the reader with matching history and allowing F151's 35%
overhead suggest about 150 seconds for 5,632 warmup and timed steps.
Allow extra time for parity checks, graph construction and synchronization.
