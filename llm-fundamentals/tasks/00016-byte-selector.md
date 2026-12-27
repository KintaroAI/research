# 00016 · Can a byte table replace the second forecast?

**2026-12-27** · [F00029](../00029-byte-selector/README.md) · CPU only

[F00025](../00025-two-paths/README.md) kept two frozen Transformers active. Try choosing
one of them before the next target using two cheap tables. This measures whether surface
cues suffice on these streams. It cannot identify features the original networks used.

## Fixed design

Use the two families, eight streams, exact cached per-byte losses and source order of F00025.
Count adjacent byte pairs separately on the actual 128-target blocks presented in each stage
of F00022, including repeated blocks. Include the preceding input of each target. Never join
shuffled blocks. Verify training and probe hashes, replay the original sampler, and keep
all validation bytes out of the counts. Add one to every possible successor count.

1. **Full** uses the 256 by 256 conditional table for each corpus.
2. **Letters** folds ASCII letters to lowercase. Count and score only pairs of letters
   originally adjacent, normalized over 26 successor classes. Other observations supply
   equal likelihood to the two sources. The hazard still advances on every byte.
3. **Layout** merges all lowercase ASCII letters and all uppercase ASCII letters into
   two distinct classes. Each other byte retains its own class. Count and score the
   resulting 206 by 206 tables. This removes letter identity while retaining word lengths,
   punctuation, line breaks and case patterns.

All three feed F00025's exact causal filter. Start at half, pick the larger prior for
the current forecast (ties to Shakespeare), consume the actual byte, then apply the
same 1/256 transition for the next forecast. Use the initial newline exactly once.
Keep the two networks' real inputs and targets unchanged in every condition. Use the
labels only in evaluation. Include the exact hard rule, exact mixture, fixed half
mixture, either fixed snapshot, and the source diagnostic. No parameter search.

## Decisions and safeguards

Apply the F00025 gate to Full for the individual-unit family in **both** 512-byte
orders. Require a gain of at least 0.05 bits per byte over the fixed mixture and
excess cost of at most 0.15 over source choice on each corpus. Also call it close
to exact hard only if Full costs at most 0.03 extra overall in each of these orders.
Report both gates for the controls and the dense family. The shorter schedules are
stress tests. Report each order, both corpora, uninterrupted streams, source match
by switch age and switches within visits.

Distinguish one requested forecast per byte from actual compute. For one live cache,
count the earlier positions within each fixed 128-byte block that must be recomputed
on a switch. Compare this total with keeping both models hot. These are accounting
estimates. Measure no runtime speedup from precomputed arrays.

Stop on an archive mismatch, split overlap, nonfinite cost, disagreement with F00025
or failure of a prefix causality test. Verify likelihoods, hard choices and losses
independently. Save a portable interactive comparison and a machine-readable summary.
Only one training seed and previously studied development streams are involved.
