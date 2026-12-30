# F231 · Can ordinary training rescue Fold128 recall?

Use two independent starts of [F157](../00157-story-normalized-long/README.md).
On each, change the attention rule in one copy and keep Dense
in the other. [F227](../00227-fold-placement/README.md) missed far
names by two and five pairs. Can a short continuation close that
gap and generalize to [F228](../00228-fold-scatter/README.md)?
The alternative is that training can compensate for compressed
context in ordinary text while still losing the earlier name.

## Matched continuation

* Load each final Dense checkpoint at 1461 and 1462. Keep its
  four layers, width 256 and F151 normalized queries and keys.
  Train all parameters. Fold128 replaces attention with [F223's
  policy](../00223-fold-front/README.md), leaving projections alone.
  Attend exactly to the current causal block and 1, 1, 1 and 4
  previous 128-byte blocks by layer. Form count-weighted key and
  value means over 128 adjacent groups per older age band.
* Reuse the F146 TinyStories training split seen in F157. From
  its 200,000 consecutive rows of 8,192 next-byte targets, take
  the first 10,000 rows after a NumPy default_rng permutation
  seeded by 231000 plus the start number. Pair consecutive
  shuffled rows without replacement. Use the same order for both
  policies per start. Give all 81,920,000 targets equal weight.
  Report passages, name stories and prefixes stay out of training.
  Check the exact stream hashes and source exclusions for data01
  and F228 against the earlier verified selection records.
* Run Dense then Fold128 at 1461, reversing the order at 1462 on
  one RTX 4090. Use a fresh F157 AdamW per fit, betas 0.9 and
  0.95, weight decay 0.05, gradient norm clipping at 1, BF16
  mixed precision, FP32 weights, normalization statistics, Fold
  prefix sums and loss. Ramp linearly from zero to F157's final
  rate of 0.00003 over 100 steps, then hold. Fixed 5,000 steps.
  No retrieval supervision, content labels, exam or model choice
  by checkpoint. Record training time and peak memory for planning.

## What counts as rescue?

At 0, 500, 2,000 and 5,000 steps score FP32 inference with
the F223 readers, on 32 ordinary 8K report rows 256–287 and
both separate open probes. F217's shifted stories and F228's
scattered stories each contribute 128 medium and 128 far cases.
Score both complete name spellings by summed conditional byte
log probabilities for each of two first mentions. Both strict
preferences must follow the changed first spelling. Report
correct spelling cost and median half change in log odds alongside
paired counts. Use the earlier open probes only for development.

Decide at 5,000 only. Require all of these on **each** start.

1. Fold128 averages at most 0.030 bits per byte above both
   the initial Dense and the continued Dense. A smaller loss is
   better. This guard allows the initial Fold128 text difference.
2. In both gaps on both placements, Fold128 reaches at least
   80% of each of those two Dense paired counts and has a positive
   median spelling effect. Dense must have at least 80 paired wins
   and positive median effect on every cell at start and end.
3. In each far cell where initial Fold128 missed the initial
   Dense threshold, it must improve in absolute paired count.

Report changes against continued Dense and initial Fold128,
including gained and lost pairs. Use shared 5,000 paired
resamples within each comparison for descriptive 95% intervals
over passages and whole stories, stratifying F228 stories by
page. These intervals describe the fixed models. Two starts
and a short continuation cannot establish long-run training
stability, new-data generalization or incremental decoding cost.

## Before training and on completion

Pin source hashes, archived scores and both fixture streams.
Reproduce the F223 losses, F227 preferences and F228 counts
within the [setup bounds](00219-fold-tune.json), allowing
small hardware differences against F228's RTX 3090. Test both
training paths on real 8K inputs for future leakage and visible
edits. Compare BF16 attention outputs and gradients on both Fold
windows with an explicit FP64 reference. Check sacrificial
optimizer steps, fresh moments and actual rates before any fit.
Abort on setup failure, nonfinite updates or a broken data
schedule. Save and independently rescore every checkpoint,
using the original inference kernels and CPU FP64 spelling
reduction. Require agreement within 0.000001 on every candidate
and passage and an independent CPU recount of the decision.
Limit training and scoring after admission to 40 minutes. A
timeout, failed control or verification failure is inconclusive.
A qualified miss is negative. No retries or additional fits.
