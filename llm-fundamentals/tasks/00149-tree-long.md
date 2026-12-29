# F161 · Full channels with pooled history at 8,192 bytes

**29 December 2026** · [F156](00144-story-normalized.md) · [F157](00145-story-normalized-long.md) · [F159](00147-normalized-cost.md)

On the first short-context start Tree scored 0.69064 bits/byte against
0.70454 for Dense. Can Tree retain competitive quality when the input
grows to 8,192 bytes? Keep the full channel projections and change only
history relative to the Dense architecture. Tree uses the current and
previous 128-byte blocks and logarithmically many pooled older keys and
values. At fixed width its attention work scales as T log T.

## Protocol

Train fresh normalized Tree on the RTX 4090 at 2 × 8,192 for **100,000**
updates (1,638,400,000 targets). Use F157 training bytes, document
splits, draw order, validation schedule and full report exactly. Start
with 1461. Use the same initialized weights as Dense, four layers,
width 256, 64-wide heads and pre-pooling unit RMS queries and keys.
Reuse the F157 BF16 Flash graph step, FP32 parameters and loss, clipping
at one and fused AdamW (.9, .95 and decay .05). Preserve all 100k F149
rates, warming to .0003 at 1k, holding through 70k then annealing to
.00003. No data changes, extra tuning or closed examination.

Before training, require the admitted F156 and F157 setups and a
complete stable F157 Dense-1461 record. Recheck source hashes, both
permutations, cache digests and every native shift. On the 4090 check
the full held oracle, rotated and uniform readouts and bigram control.
Recheck initial Tree and Dense identity and normalized 8k Tree against
independent FP64 softmax, plain and sequential controls. Check the
actual BF16 projections against F151 including the bound on pooled keys.
Test future edits at 127, 128, 1025, 4096 and 8191. Require finite
eight-step eager and graph updates with matched data, rates, counters
and relative weight discrepancy at most 2% of eager displacement.
Requalify on changes. Run no fit if a gate fails.

## Decision

Require F157 verified healthy primary pairs and final hashes before
comparison. Recover Tree from disk and independently recheck validation,
report and erased loss, accuracy, block edges, direct FP64 logits,
schedule, trace, data order and identity. Use the F157 verified report
scores and 128 aligned blocks of 65,536 targets per reader. Compare
**Tree minus Dense** at equal exposure over all 8,388,608 targets.
Keep the F157 +0.05 bits/byte margin. Report a lead only with a negative
upper 95% paired percentile limit. Use 2,000 block resamples, seed 146.
Also report Tree minus Cross and the cost of erasing Tree summaries.
Cross changes channel wiring and parameter count. Report each start
separately. A single start is preliminary. Require both starts to
meet a criterion for replication. Do not compare training speed across
the 4090 and 3090. Use F159 for within-device step cost. The hardware
difference also limits attribution of small loss differences. These
mixed-story windows do not establish long-range recall.

## Budget and stopping

Plan to launch around 11:15 UTC and finish training by 11:49 UTC.
Use 100,000 times F159's median 2 × 8,192 Tree step on the 4090 plus
10% before launch. Only start 1462 after healthy completion of 1461
and if 110% of the greater of the estimate before buffering and actual
first-fit wall time fits the remaining window. Otherwise omit it.
Retain normal intermediate checkpoints. Stop on nonfinite updates,
a 10k validation loss above the bigram, failed verification or exhausted
time. Do not shorten a fit and count it as complete. Require the
F157 health rule, with final validation and report at most 1.5 and no
regression of 0.5 after reaching 1.5 on validation. Record any unstable
first fit and stop before the second. Reserve the end for audit and
publication. No generation or matched-clock claim.
