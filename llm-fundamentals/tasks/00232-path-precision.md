# F244 · Does Key4 pay against BF16 FlashAttention?

**29 December 2026** · [F240 FP32](../00240-path-prefill/README.md)
· [F181 graph timing](../00181-search-speed/README.md)
· [F236 selective reference](../00236-forest-paths/README.md)

## Decision

F240 was faster than FP32 Dense. An optimized BF16 Dense baseline
can change that comparison. Measure full-prompt inference with
CUDA graphs for every arm and compare precision separately from
routing. Use both frozen F157 Dense starts on the RTX 3090. No
training, answer cues, changes to the policy, or closed exam.

* Dense uses PyTorch causal FlashAttention explicitly.
* Recent and Key4 share a Triton weighted attention implementation.
  Read chronological pages directly from a binary heap. Use a
  causal mask for the current 128-byte block. Preserve F230's
  exact windows and slot allocation. Key4 records only pooled
  ranking scores from the last layer and opens F240's four paths
  per eligible head and query. Keep the sibling at each split.
  The model computes every position. Never scan old leaves to
  choose a path.
* Use the same BF16 autocast projections throughout. Keep F157
  query and key normalization in FP32 before casting back.
  Store K/V and each level of means in BF16. Accumulate scores
  and softmax statistics in FP32. The tree kernel can cast the
  probabilities to BF16 for its matrix product with V. Retain
  FP32 scores for ranking, descent and corrections. Return BF16
  attention outputs. Preserve the model's residual precision.
  Report all departures from the FP32 implementation.

## Checks

Pin the F240 results, data, kernels and weights. Use the same
open F228 pilots and [prerequisite gates](00232-path-precision.json).
Check actual Flash dispatch and BF16 boundaries. Check geometry
and causal suffix edits on every timed length. Compare captured
graph outputs to eager execution. On 8K inputs check the actual
weighted attention outputs against direct FP64 softmax on the
same rounded BF16 pages. Require relative RMS error at most
1% in each checked layer and start. BF16 rounds about 0.4% at
unit scale and both probabilities and output can round.

For numerical path fidelity, separately reconstruct F236's
four starts and terminal leaves using FP32 dots on the identical
BF16 keys and queries. A start and its terminal leaf identify
the entire binary path. Check at least 99.9% path agreement
on eligible pilot heads and show that disabled opening is
detectable. Use untimed diagnostics only. Stop before comparison
on a failed gate. Requalify after changes to code, device or data.

## Decisions and outputs

1. **Path fidelity** requires at least 99.9% of the selected paths
   to match the independent reference per start across all scored
   queries on the 128 F228 far cases. This allows a small fraction
   of floating-point tie changes. Report disagreements.
2. **Quality** is measured only at 8,192 bytes. Report changes
   in individual preferences, paired decisions, spelling scores
   and ordinary bits per byte against each arm's FP32 F240 result.
   Keep F240's five percentage point gain over Recent with a
   positive lower 95% bound and at most 0.005 extra bits/byte on
   each start. Require Key4 within 0.005 bits/byte of its own
   FP32 result too. Use report windows 256–287 and 5,000 paired
   whole-story and whole-passage resamples with NumPy seed 244.
3. **Speed** requires at least 1.25× Flash Dense prompt throughput
   at 8K on each start, as in F240. Measure 2,048, 4,096, 8,192,
   16,384 and 32,768 bytes separately. Use the same resident
   262,144 open bytes reshaped to each length, batch two. Measure
   all six arm orders and report median within-order ratios,
   absolute time and GPU memory. Include a device input copy,
   all dynamic preparation, attention, path updates and logits.
   Exclude compilation, static geometry, graph capture, host
   transfer and scoring. Beyond training length judge speed only.

Independently recount timing, quality and routing results. Reload
weights and rescore with alternate FP64 reductions. Stop for
nonfinite values, incomplete coverage, verification disagreement
or 20 minutes total GPU time. Retain negative and inconclusive
outcomes. No incremental, training or generation speed claims.
