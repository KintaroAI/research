# 00082 · Does the order of imagined letters matter?

**2026-12-27** · [F00095](../00095-dream-order/README.md)

[F00094](../00094-dream-check/README.md) gave a useful warning for
large losses on older text. Would a bag of the same letters do as
well? Keep every row and its 128 targets. Fix the initial space.
Permute the remaining 128 positions with a different permutation
per row. Include spaces in that permutation. Use the same table
of 64 permutations, drawn once with seed 2917, in all cases.

Forecast these shuffled rows with the same frozen 22 pairs as
F00094. Use identical scoring, seeds for the source rows, thresholds
and 18 available paths. Compare at 0.03 and 0.15. Make no model
updates. No training text, probes or closed exam access.

Require all eight severe cases caught in each draw by the ordered
samples and strictly fewer wrong decisions than shuffled in both
draws at 0.15 for a classification benefit. Also check whether
the mean absolute discrepancy from the archived maximum damage is
smaller with the original order in both draws. Report independently,
including negative damage estimates and results at the stricter
limit. This tests a dependence on sequence order. It cannot isolate
word order, plausible spelling, meaning or a particular mechanism
for the benefit. Do not tune thresholds.

Stop on any mismatch of the inputs, counts, permutations, initial
space, model hashes, independent forecast checks or exact repeat.
