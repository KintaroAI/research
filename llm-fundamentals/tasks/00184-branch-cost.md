# F196 · Is a second attention entry affordable?

**29 December 2026** · [Study](../../TREE_RESEARCH.md) · [F159](../00159-normalized-cost/README.md)

Measure overhead before learning. Compare full training updates
on the RTX 4090 with 3,215,872 parameters and identical starting
weights in five arms. Use fixed synthetic byte batches to isolate
training costs. Learning and memory are separate experiments.

## Operator

Hold projections, normalized Q/K and training fixed. Use 128-byte
blocks. For each query block i, keep the current block causal and
the preceding one exact. For stride s = 1,2,4,... below the number
of blocks, the F161 older interval is [max(0,i−2s), max(0,i−s))
in blocks. Empty intervals get zero slots and the absent previous
block gets 128 zeros. Keep unit votes, including for zero entries,
as in F161. Use two slots per older interval in the three new arms.

* Tree2 sends means of the consecutive halves of the interval,
  splitting even a single 128-byte block into halves.
* TreeRandom sends one exact selected token and the mean of the
  rest. Draw one fixed location per interval and head from a
  dedicated reproducible pseudorandom stream. Keep those choices
  across layers, rows, seeds and steps.
* Key uses the same two slots. Each head chooses the key farthest
  in squared Euclidean distance from its 128-byte block mean. Then
  a range twice as wide compares the winners of its two halves
  against the actual mean of that larger range. For a truncated
  range skip any missing child, preserving the original halving
  boundaries. Ties choose the earlier token. Select the original
  paired value along with the key. Gradients pass to the selected
  token and to each remaining token through its mean. Treat the
  discrete winning index as fixed in backpropagation.

A fresh scan for the exact global outlier of every *sliding*
interval would be quadratic. Use one tournament state per head,
range length and possible right endpoint, built bottom up once.
The method is exact on single blocks and approximate above them.
Report the fraction of assignments matching a brute force global
scan and the retained squared distance on a few held inputs.
This brute force comparison runs only in diagnostics. Prefix sums
provide interval means. All selection, pooling, packing, attention
and gradients are O(T log T) at fixed channel width and block size.

Use unmodified F161 full-channel initialization, four layers,
four 64-wide heads, BF16 mixed precision Flash SDPA with the
right-aligned rectangular mask, fused AdamW and CUDA graphs.
Use the F146 row shape and F157 rate schedule (2 × 8,192,
100k-step horizon). Time complete updates on one GPU including
the backward pass. Record speed and memory versus Dense and Tree.

Operator checks include explicit FP64 values and gradients against
scalar recursion, short and clipped ranges, exact tie fixtures,
all heads and selected values, zeroed history, suffix edits and
readout under FP32 and BF16. Check the discrete selector on separated
scores and count ties. Compare graph and eager step records, inspect
updates and reject stale or unqualified data before training.

## Tests and limits

Use F159 timing windows of 16 synchronized updates after eight
warmups. Five windows per model, two matched starts 1461 and
1462, rotated or reversed order. Test the primary shape 2 × 8192
and descriptive shapes 8 × 2048 and 1 × 32768. Exclude startup,
record graph setup and peak allocated memory separately. Check
all trainable parameters, a zero rate and a subsequent nonzero
rate. Use identical inputs and initial states across arms per
start. Report one-step eager vs captured weight movement using
unchanged starts. Require relative norm gap ≤2% for a single
update and loss gap ≤0.01. Report longer eight-step divergence
separately because discontinuous routing can amplify small
roundoff. Confirm future edits leave prefix outputs unchanged,
the control is sensitive to changed input, and the operator
matches the independent fixtures. Check operator approximation
on held text separately from timing.

Require Key median throughput at least 1.25× Dense on both starts
at 8192. Fail fast at invalid setup, non-finite outputs or 20
minutes per command. A speed failure is informative. It permits
a controlled quality pilot if the code is valid and affordable.
No saved training state or closed exam.
