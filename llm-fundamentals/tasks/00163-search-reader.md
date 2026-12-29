# F175 · Do summary votes and query-based reads preserve next-byte prediction?

**29 December 2026** · [F174](../00174-search-routes/README.md) · [F164](../00164-sparse-layers/README.md)

## Reason for the test

F174 searched frozen Dense histories. Its strongest result was a
large reduction in attention output error when skipped branches kept
one weighted mean each. Test propagation through all layers, and
separate the effect of keeping summaries from choosing exact detail.
This is a frozen inference experiment. A failure cannot establish
that training with the same layout would fail.

## Fixed comparison

Use both frozen F157 normalized Dense checkpoints and the first
16 full 8,192-byte rows of F146 report text, 131,072 next-byte
targets per reader. Keep row boundaries and input/target alignment
from the original long run. Use one 4090, FP32, TF32 off.
Each model generates its own hidden states at all four layers.
The ground truth preceding bytes are the common input. No new
training, closed data, generation or per-example fallback.

* Full uses the original dense computation.
* Mean and Recent both keep the previous 128-byte block and
  causal current block. Per query and head, open up to four remote
  32-byte blocks using F174 and drop everything else. Mean ranks
  children by query score. Recent ranks by descending position.
* Mean+ and Recent+ use the corresponding policy and additionally
  keep each rejected sibling mean with log(count) correction in
  the same softmax. Identical numbers of exact reads and summaries
  between searches for each position. No summary before completion.
  No dense attention in these four sparse readers.

Use average cross-entropy in bits per byte and top-one byte error,
both overall and by quarter. Pair by 8k row, 10,000 bootstrap
resamples with seed 175. Record elapsed evaluation time and peak
device allocation descriptively. These are reference PyTorch
implementations. Cost includes index formation and selection.
No wall-clock claim without matched optimized kernels.

## Checks

Bind F174 to its verified scores and search source, verify both
reader identities, report hash and label shift. Use a separate
validation row for admission. At 8,192 verify that native Dense
predictions agree with an all-open sparse read at selected positions
in every layer within 0.0001 absolute output error on both starts.
For every sparse configuration check logits under future edits
(including edits inside the same block) within 0.0001 and ensure
earlier edits can be detected. Verify clean and damaged scores
using known synthetic logits and independent FP64 recomputation.
Require Dense below 1 bit per byte on at least 8,192 validation
targets per start, a generous threshold relative to F157's 0.77.
Assert equality of the actual number of summary and leaf slots at
each position and check the full set of eligible queries. Recheck
on changes to the code, input, model, scoring or precision.

## Decision

Require Mean+ within 0.05 bits/byte of Full (F164 tolerance)
on each start. Require a gain of at least 0.005 bits/byte
over Recent+ on both with positive lower 95% bounds to
justify the additional selection work. This is a tenth of
the allowed loss increase and larger than F161's 0.00063
summary erasure effect. Both gates are required. Record a split
as inconclusive. Compare Mean+ against Mean and Recent+ against
Recent separately for the contribution of multiplicity-weighted
summaries, and keep the unadjusted scores even on failure.
Stop for failed checks, nonfinite scores, or 25 minutes of compute.
If Mean+ still loses, inspect the earliest failing layer before
adding search capacity. If it passes, test a controlled task with
balanced access to distant information before broader claims.
