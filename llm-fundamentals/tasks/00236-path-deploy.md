# F248 · Can one trained BF16 reader deliver all four advantages at 8K?

[F245](../00245-path-combined/README.md) met the text and name
criteria in FP32 but needed over 1.2 GiB peak. [F244](../00244-path-precision/README.md)
tested a faster lower-memory implementation against BF16
FlashAttention on the original weights. Combine those studies
without changing training or the search algorithm.

## Joint decision

On each start separately, require all the following.

* **Recall.** Win at least 80% as many paired names as continued
  BF16 Dense, with positive median spelling influence. Gain at
  least five percentage points against BF16 Recent and require
  a strictly positive lower 95% bound. Preserve at least 99.9%
  agreement on selected paths with F244's independent calculation
  on the same BF16 projections.
* **Ordinary prediction.** Key4 may cost at most 0.005 extra
  bits per byte against each of BF16 continued Dense and the
  same Key4 weights in F245 FP32.
* **Speed.** Reach at least 1.25× BF16 Flash Dense throughput
  in 8,192-byte prompt processing, batch two. Use F244's
  median of within-order wall-time ratios on each start.
* **Memory.** Keep isolated eager peak allocation and the
  estimated standalone graph footprint each at or below half
  [F240](../00240-path-prefill/README.md)'s same-start FP32
  Key4 peak. Also cap the graph footprint at twice the matched
  BF16 Dense graph footprint.

Recall and text limits follow F245 and speed and numerical
limits follow F244. Halving peak is the target corresponding
to halving the precision of major representations. The
twofold guard limits tree-specific overhead relative to the
actual deployment comparator. These limits concern PyTorch
tensor memory. They exclude CUDA driver and process overhead.
Report every criterion separately. Failure after qualification
is a negative result. No retiming to replace a close miss.

## Matched inference

Pin F157, F231, F238, F240, F241, F242, F244 and F245 source and
result hashes, all four trained weights, packed inputs and the
F146 cache. Keep the closed exam sealed. Reuse both 1461 and
1462 at exactly 5,000 continuation updates. Dense takes F231's
continued Dense weights. Recent and Key4 take F238's continued
Recent weights. Use only full-prompt inference on the RTX 3090
at 8K. No training, alternate lengths or tuning.

Apply F244's unmodified BF16 kernels. Force FlashAttention for
Dense. Keep FP32 master weights, BF16 projection autocast,
FP32 query and key normalization, BF16 page means and values,
and FP32 score and softmax accumulation. Recent reads its
chronological cover directly with Triton. Key4 changes only
the last layer. For each eligible query and head open the
four highest-scoring pooled entries, keep each sibling and
descend to individual keys. Decisions see no task metadata.

Use all 256 [F242](../00242-path-transfer/README.md) name pairs
with 800–1,279 intervening bytes. Every earlier spelling byte
must begin pooled at every answer query. Sum both complete
candidate costs in each earlier spelling context. Require
strict matching preference in both for one win. Keep F245's
ordinary report windows 456–487, including the trailing target.
Use **the same captured graph per arm and start** for name
scores, ordinary loss and speed. Give each graph its own model,
loaded before capture. Never change weights under a graph.
Use eager paths only for diagnostics with graph-score checks.

## Prerequisites and reproduction

Apply the [registered gates](00236-path-deploy.json) before
comparing. Reuse F245 prompt, hidden-source, target alignment,
oracle and decision checks. Require both continued BF16 Dense
graphs to solve at least half of all name pairs with positive
median influence. Verify both against their F245 ordinary
loss within 0.005 bits per byte. On separate F242 pilots
check the actual BF16 boundaries, Flash-only dispatch, graph
agreement, causal suffix edits, and detection of omitted path
updates. Test both page geometries, direct FP64 attention on
rounded pages in each layer, and reconstructed paths. Exercise
the decision thresholds synthetically.

Report paired gains and losses, both F242 gap bands, median
influence, matching and alternative costs, changed decisions
versus F245 FP32 and average next-byte loss. Use 5,000 paired
whole-story and whole-passage draws with NumPy seed 248,
shared across readers and starts. Give 95% percentile intervals
for differences. F245 used a different GPU. Its differences
combine precision, implementation and device effects.
Separately audit every selected Key4 path at scored queries
against choices recomputed from the rounded projections.
Confirm graph and instrumented eager spelling scores agree
within 1e−6 bits. These checks do not enter timing.

## Time and footprint

Use three repetitions of all six arm orders per start to reduce
sensitivity to timing noise near F244's 8K threshold. In each
trial warm up, synchronize, process 32 resident prompts in pairs
with the device input copy, dynamic preparation, attention,
search and all logits, then synchronize again. Exclude capture,
compilation, static geometry, host transfer, scoring and checks.
Report median throughput ratios, range and separate repetition
medians. Time comparable BF16 graphs only.

Measure memory separately, one arm at a time with no other
graph or weights resident on the GPU. After warmup record
the absolute PyTorch eager peak including model, resident
inputs, geometry, temporaries and logits as in F240. Estimate
standalone captured footprint from resident model, inputs,
geometry, private input buffer and the graph's entire private
pool reservation, counting its output once. Report those
components. The graph pool includes allocator slack and differs
from eager peak. F240's FP32 reader used earlier weights on
this card. F245 used the same adapted weights on a 4090.
Show both reference footprints. No incremental decoding or
training speed claim.

Reload in a fresh process. Recompute all choices, path counts
and losses with alternate FP64 reductions within 1e−6 bits per
name and 1e−8 bits per byte per window. Retain original timing
and memory measurements and independently audit summaries,
decisions and intervals. Stop before main comparison on failed
admission. Record missing evidence, nonfinite scores, audit
failures or a command exceeding ten minutes as inconclusive.
