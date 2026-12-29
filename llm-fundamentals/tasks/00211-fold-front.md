# F223 · Which older blocks deserve individual votes?

**29 December 2026** · [F220 age bands](../00220-fold-votes/README.md)
· [F215 counts](../00215-remote-votes/README.md)
· [Budget](../../TREE_RESEARCH.md)

F220's Fold64 came within 0.0456 and 0.0560 bits per byte of
Dense. It preserved 94 and 99 medium names but only 10 and 18 far
names. Does spending the same number of votes on finer detail at
the window boundary close the remaining ordinary loss gap? Would
it work just as well to shift those votes toward the oldest text?

## One change to the frozen reader

Reuse F220's frozen F157 readers at starts 1461 and 1462. Each
128-byte block sees the current causal prefix and one previous
complete block in layers 1–3, four in layer 4. Keep positions, Q/K
normalization, count-weighted attention, FP32 prefix sums and the
same padded kernel. From the exact window backward, take one older
block, then two, four and so on. Clip the last band at the beginning
of the sequence. A band of L positions with k votes uses adjacent
groups ending at floor(j L / k) for j from 1 through k. Average
keys and values within each group. Add the logarithm of the group's
actual length to its attention score. Empty padding gets no vote.

* **Fold64** gives each older band 64 votes. **Dense** retains the
  whole causal history. Reproduce both F220 references.
* **Front64** leaves one band at 64 and assigns two bands 96 and
  32. With b ≥ 3 bands, keep the newest band's 128 keys and values
  individually. Divide 64(b − 2) votes evenly among the b − 1 others,
  giving remainder votes to the nearer ones first. For six bands the
  counts are 128, 52, 51, 51, 51, 51.
* **Back64** reverses the entire Front64 count list. This reverses
  allocation across bands of unequal lengths. Its 128 oldest votes
  are individual positions only when that band is one block long.
* **Fold96** and **Fold128** keep F220's uniform count per age band
  and spend a larger budget. These two alternatives cannot decide
  the matched comparison.

No excluded blocks means no older votes. Check Front64 and Back64
against Fold64 for the same real and padded counts at **every**
query block and the same allocation and work at 2,048 and 8,192
bytes. Include allocated rectangles, scans, packing and shared
layouts. A one-position mean preserves the original token in exact
arithmetic. Its FP32 prefix subtraction can round. The operator
uses O(n log n) work at fixed widths, without scoring the full
history to choose positions. No new weights, training or closed exam.

## Primary comparison and practical test

On both starts use the same 32 consecutive F146 report passages of
8,192 bytes, rows 256–287. Compare Front64 with **both** Fold64 and
Back64. For each of these four comparisons require at least 0.005
bits per byte lower loss and a strictly positive lower 95% paired
bound. Share 5,000 bootstrap draws of 32 whole passages with
replacement, NumPy seed 223. A miss on any point estimate is
negative. If all point estimates pass but a lower bound fails,
call it inconclusive. Describe the larger budgets separately.

Independently, a reader is practical here only if **each start**
has loss no more than 0.05 bits per byte above Dense, at least 80%
of Dense's medium paired wins, and median paired forward throughput
at least 1.25 times Dense. Score both versions of each story at
2,048-byte capacity. Require the correct complete name to win
strictly in each version. Report 128 medium and 128 far stories
separately, including the raw change in far wins from Dense. Far
wins have no effect on either decision. The same open development
stories and passages have informed the design. These intervals
describe variation across those passages only.

## Timings

After F214's primary training, use an otherwise idle 4090. Measure
all six readers on each start including fresh Dense and Fold64 times
in four orders. Start with Dense, Fold64, Front64, Back64, Fold96,
Fold128. Reverse it, rotate the original by three places and reverse
the rotation. Clear layout caches and warm once per timed reader.
Synchronize before and after every set of 16 forwards of two passages
each, weights and inputs resident. Include building data-dependent
averages, packing, attention and logits. Exclude static layout
construction, loading and scoring. Report all four ratios of Dense
seconds to reader seconds in the same order, their median, and peak
allocated GPU memory. This tests batched prefill only. The timings
do not estimate training or single-token generation speed.

## Admission and verification

Pin F220's verified outputs and setup including its code, sources,
weights, report text, paired fixtures and hardware. Reproduce every
Dense and Fold64 paired outcome, all complete name scores and 32
passage losses on both starts within 0.000001. Check every group
against an independent mapping from original token positions. Check
the shared 256-byte Dense prefix within 0.0001. Edits after position
1040 must change later logits by at least 0.001 and earlier logits
by at most 0.00001. Recalculate pilot name scores within 0.000001.
Check a late query at position 8003 in layers one and four for
each new reader and start against direct FP64 means expanded once
per original token within 0.001. Test synthetic FP64 outputs and
gradients, uneven boundaries, causal edits and actual kernel shapes.

Stop on failed admission, nonfinite values, verification disagreement
or five minutes per command. Recompute each new reader's name scores
and passage losses from reloaded weights by independent calculations.
Run the CPU audit of source pins, costs, outcomes, confidence bounds
and timing arithmetic. Execution target is under five minutes total.
