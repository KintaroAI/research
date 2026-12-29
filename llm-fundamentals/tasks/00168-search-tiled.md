# F180 · How well does a shared search work inside every layer?

**29 December 2026** · [F179](../00179-attention-sharing/README.md) · [F178](../00178-attention-replay/README.md) · [F175](../00175-search-reader/README.md)

## Decision

F179 retained at least half of the RMS advantage over recency when
using a single causal search for 32 bytes. Earlier states in that
test came from full attention. Measure the resulting language quality
and elapsed time when each policy creates its own prefix states.

Use both frozen F157 normalized Dense starts. Compare on 16 open
report sequences outside the earlier samples, F146 rows 48 through
63 at 8192 bytes. Each reader sees the same 131,072 targets. Use
one RTX 4090 with FP32 and TF32 off. No training or closed exam.

## Comparisons

Use the same current and previous 128-byte blocks and up to four
remote 32-byte leaves per query and head. Use F174 selection.
Give each skipped node one weighted mean (Tree) or eight consecutive
subgroups (Time) as in F179, now in every layer.

* Full is the native fused dense reader.
* Tree1 and Time1 repeat selection at every position using the
  unshared F175 and F177 code. These are reference implementations.
* Tree32 and Time32 search once using only the first query in each
  aligned tile. Reuse addresses and K,V for the tile, with fresh
  queries and the correct causal local mask at every byte.
* Recent32 and TimeRecent32 use the same tile implementation,
  grouping budget and summary weighting with fixed recency.

Report ordinary next-byte loss, errors, quarters, peak device
allocation and synchronized elapsed time per 16 rows. Include
index creation and scoring. Warm up each arm once and isolate the
device. These timings measure the actual implementations. The dense
control and gathered readers may use different kernels. Reserve
matched captured BF16 benchmarks and longer lengths for a separate
study. No speed projection from operation counts.

## Admission and interpretation

Check F179 result and exact F157 weights and F146 inputs, known
target shift, native Dense loss below 1 bit/byte on each validation
row zero, uniform compression and damaged-key sensitivity. Compare
the actual grouped CUDA output to a separate NumPy replay at real
8k positions including anchors and tile ends, all four policies
within 0.0001. Require earlier logits unchanged by future edits
(including the rest of a tile) to 0.0001, and an earlier edit to
move outputs. Check independent FP64 scoring. Repeat admission for
code, precision, model or input changes. Stop on failure, nonfinite
predictions or 25 minutes compute.

For either budget to pass on both starts require at most 0.05
bits/byte above Full (F175), at most 0.01 above the corresponding
per-query search and at least 0.005 better than its recency
control with a positive 95% lower bound. Use paired row bootstrap,
10,000 draws with seed 180. Keep split outcomes inconclusive.
Compare the cost of sharing to the roughly 0.006 effect of adding
subgroups in F177. Report timing separately. If either budget misses
by only a small amount, compare adaptation to recency or shorter
tiles before expanding the beam. Check actual distant memory
separately before any claim about long-term recall.
