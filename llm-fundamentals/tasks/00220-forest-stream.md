# F232 · Can Recent stream with one merge per retired block?

**29 December 2026** · [Parallel policy](00218-forest-frontier.md)
· [F157](../00157-story-normalized-long/README.md)
· [Earlier cache](../dev/crossed_decode.py)

## Decision and construction

Can the fixed Recent policy in [F230](../dev/forest_attention.py)
drop both children permanently when it makes a parent? Test a real
one-byte-at-a-time reader against the parallel code. This tests the
implementation and costs, independently of F230's quality decision.

For n retired blocks the complete binary forest makes n minus popcount(n)
merges. Order these by right endpoint, smaller spans first on ties.
Recent opens the newest splittable node first. That undoes exactly the
last merges of this sequence until bit_length(n) ranges are live.
So the stream should perform only the first n minus bit_length(n) merges.
That count increases by one except at powers of two. Append one retired
leaf. If due, consume the next merge, replacing two slots by their 128
consecutive pair means. Reuse the freed slot. Retain log counts, preserve
unaltered nodes and discard consumed children. This deliberately loses
the ability to reopen an arbitrary branch later.

* Frozen F157 Dense, seed 1461, FP32, batch one, RTX 3090, capacity
  8,192. Use the first two 8K passages of F230's open TinyStories report
  slice (zero-based windows 256 for preflight, 257 for comparison).
  No training, new sampling, closed exam or cross-prompt state.
* Dense keeps all K/V. Recent keeps the causal current 128-byte block,
  the preceding 1, 1, 1 and 4 blocks by layer and the retired cover.
  Cache normalized K and original V. Match F230 positions and logits.
  Never run the parallel reader to seed a streaming cache.
* Capture a single-byte CUDA graph per occupied shape. Bound padding
  to the tail of the current page in each layer in both arms. Count
  live and padded attention slots and actual cache storage separately
  from graph and temporary memory. Include page updates in timing.

## Checks and gates

Use the [numerical limits](00220-forest-stream.json). Verify the source
checkpoint and stream hashes. Test each layer at every block boundary
against F230 coverage and original contiguous means, including all long
carries. Compare every logit of both graph streams to their own parallel
reference. Use F230's 0.001 numerical check as the absolute logit limit.
Alter a suffix in the real stream, require unchanged prefix and changed
later output after a cache reset. Remove log count bias in Recent and
require the lost weighting to be detectable. Stop before timing on any
failed gate. Requalify after any code, input or hardware change.

Primary success on the second passage requires all 8,192 by 256 logits
per arm within 0.001, absolute loss difference at most 0.00001 bits/byte
against each arm's parallel output, no more than one merge per layer
per retirement and at most 8.75 MiB of persistent Recent K/V (8, 8,
8 and 11 pages) versus 64 MiB Dense. Check all positions including
boundary tokens. Report argmax disagreements and maximum logit errors.
A fresh process checks saved outputs, scores and operation counts.
Missing coverage, nonfinite results, failed identity or audit, or
exceeding ten minutes GPU time makes the comparison inconclusive.

Report speed separately. Warm both streams and alternate three AB/BA
pairs on the same GPU. Synchronize for full elapsed time. Include
host scheduling, cache maintenance, all graph replays and logits. Use
resident inputs. Exclude capture, initial reset and scoring. Report
median elapsed microseconds per byte and per-block device times
including the 95th percentile. Claim a practical speedup only at
1.25× median throughput, the F230 threshold. One prompt and one
device give a timing check, not a population estimate of quality.
