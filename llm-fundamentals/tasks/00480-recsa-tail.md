# F492 · Does the fast long reader still predict ordinary words?

[F473](../00473-recsa-sampled/README.md) increased throughput
when generating at 16K to 262K positions. Those readers struggled
with clues across a break. A different failure would be **losing
ordinary prediction quality** even on a continuous stream. A
practical reader should compete with simply restricting Dense to
its trained length.

## Reader and text

Freeze all five terminal models of
[F435 Long](../00435-recsa-length/README.md) and
[F480](../00480-recsa-layerwise/README.md). Keep the original
F420 Dense and Learned as diagnostics for the weights used in
F473. Use full recomputation with F423's FP32 tree keys,
BF16 projections, unscaled rotary positions and batch one,
including the original two adjacent blocks in the local layers.
Use the existing F257 open report stream. Leave the first 65,536
positions for setup. Make **28** contiguous, disjoint blocks of
65,536 inputs after those, keeping the next ID for the last target.
The scored targets are the final **512** next IDs of each block.
For every reader, compare that exact suffix under 1,024, 4,096,
16,384 and 65,536 positions of input. The two longest lengths are
primary. Report 131,072 and 262,144 as diagnostics by taking every
second and fourth block end respectively. Recompute the reset
reference on the corresponding subsets. Longer contexts contain
many unrelated stories. Count support in blocks and targets.

## Two different reasons to struggle

For every 65K history also change the first 61,440 words to the
corresponding prefix from its partner 14 blocks away. Keep
the last 4,096 untouched. Contrast cost, changed top predictions
and individual changes in loss. A small average change can
hide cancellation. For each Long reader also run only the last
4,096 words at the absolute rotary positions of the 65K history.
A tree layer uses local ranks, so its table of 64 positions
must stay unshifted. In mixed readers shift only the local layers.
This last control estimates numerical sensitivity to absolute
positions in local and dense attention. Neither operation by itself
isolates the effect of a particular distant word. Confirm that
changing the earlier prefix cannot change the all-local forecast.

## Decisions

For each of Tree (primary), LocalFirst and TreeFirst independently
compare 16K and 65K against the same reader reset to 4K.
Require an upper paired 95% bound below **.03 extra bits per
subword** at both lengths for stability. Additionally test practical
parity against **Dense reset to 4K** with that same margin. Label
a reader competitive only if both tests pass. Also report the
change versus full Dense at each length, including a paired lower
bound on savings. Evaluate the same guards on Local to establish
how much global computation buys on ordinary text. Show F420
separately against its own 1K resets. A point miss is negative.
A miss only on uncertainty is inconclusive. Use 5,000 paired
bootstrap draws with seed 4921, resampling entire blocks and
keeping donor partners together when comparing the replaced
prefix. Treat secondary contrasts as exploratory. No change in
weights. These open texts are reused and short stories rarely
require evidence beyond 4K. Stability cannot establish use of
the distant material. F473 uses a lower precision cache, a
different schedule of inputs and self-generated words.

## Setup and replay

Before the run require intact F420, F435 and F480 sources and
terminal checkpoints. Reproduce historical 4K losses on the
first report window. Check target alignment, causal isolation of
earlier logits, same-length suffix invariance for Local, and the
rotary shift operation. Test ties and decision boundaries.
Stop on any unexpected digest, nonfinite costs, broken control or
input overlap among scored targets within one length. Recompute all
per-ID costs and choices in a fresh process. Independently audit
windows, counts, paired intervals and decisions on CPU.
