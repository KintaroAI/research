# F237 · Can a small active cache keep arbitrary older detail available?

**29 December 2026** · [F232 streaming reader](../00232-forest-stream/README.md)
· [F230 policy](../00230-forest-frontier/README.md)

## Question

F232 keeps 35 live K/V pages and discards both children at each
merge. Test whether copying those children to pinned host memory
preserves the entire history without changing the live reader or
substantially slowing the stream. Time arbitrary retrieval separately.
There is no content routing, learning or retrieval quality test here.

Use the frozen F157 Dense checkpoint, seed 1461, F232's Recent
policy in every layer, FP32 on the RTX 3090. Use the same two open
8,192-byte TinyStories report passages as F232, zero-based windows
256 for preflight and 257 for comparison. Start from empty caches.
Keep the closed exam sealed.

* **Active** runs F232 unchanged, including delayed merges.
* **Archive** uses the same captured single-byte graphs. Before
  consuming a sibling pair, queue both page copies on the same
  CUDA stream as the merge. Reuse GPU slots only after those copies.
  The host directory uses layer, interval and width. Keep duplicate
  values at separate addresses. Never read from the archive during
  ordinary streaming. Synchronize before fetching on demand.

Each layer has 64 original leaves of 128 positions. At the end there
are 221 delayed parents over all layers. The 442 consumed children
use 110.50 MiB of pinned host payload. The 35 active GPU pages use
8.75 MiB. Require the union to retain each leaf and every parent
that Recent actually created exactly once. Host storage grows
linearly. Count masks, temporary retrieval buffers and evaluator
storage separately. The backing store need only contain nodes
created by this schedule.

## Checks and decision

Use the [numerical gates](00225-forest-archive.json). Pin the F157
weights, input stream and F232 source and results. Confirm Active
against parallel Recent and reproduce F232's saved logit array on
the second passage. Compare all 256 logits at every byte of both
variants. Collect the original K/V pages and the final query in
a separate, untimed pass before any pooling. Check that recording
leaves the stream unchanged. This witness is never a source for
the archive or its reads.

After the last byte, retrieve all 256 original leaves, compare all
221 parents to the direct means over their original spans and walk
every path from its live root to its leaf. Check sibling boundaries,
coverage and unaligned token slices. Show that swapping two archived
leaves would be detectable in every layer. Rebuild all final-layer
K/V in order. Compare an actual full single-query attention read
to explicit FP64 softmax over the witness history in each head.
This checks exact recall of Recent's computed states. Earlier
compressed computations may differ from Dense.

Success requires bit-identical leaves and stream outputs, every
path correct, all direct parent means within 0.00001, full-read
attention error at most 0.0001 per coordinate, and the storage
limits above. Apply the same checks on both passages. Compare
every saved F232 logit within 0.001 using F232's tolerance.
Stop before timing on a failed gate. A change to code, inputs
or device requires fresh qualification. Recheck the main passage,
counts and timing reductions in a fresh process. Treat incomplete
coverage, nonfinite values, failed verification or exceeding ten
minutes of GPU time as inconclusive.

## Costs

Repeat F232's six warm, alternating runs per arm, three AB/BA
pairs. Time synchronized elapsed seconds including the directory,
copies, all merges and all logits. Exclude reservation, capture,
input loading, reset, scoring and optional reads. Record CUDA event
times around the 221 pairs of copies in an extra instrumented pass.
Report throughput and the median elapsed time ratio separately
from correctness. Call writing cheap only if Archive takes at most
1.01× Active wall time. F232's six Recent times varied by under
0.25% from fastest to slowest.

Measure warm synchronized latency with destination space reserved.
Include CPU address resolution and copies. Visit every archived
leaf in randomized order with seed 237. Also fetch both children
at each step along every final-layer path to an archived leaf.
Time 64 full final-layer gathers and 64 gathers plus a single
attention read. Give medians, 95th percentiles and transfer sizes.
These optional probes do not feed back into decoding.
