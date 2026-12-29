# F202 · Can hierarchical training recover the right name?

[F201](../00201-branch-pilot/README.md) separates stable learning
from factual recall. Continue its five viable 8K readers, with
moments and counters intact, from 6,000 to 100,000 updates. Require
all five pilots to pass. Use the unchanged F157 stream and schedule,
training on 1,638,400,000 byte targets per reader, no repeated draws.
Seed 1461 runs on the same 4090. Test independent replication on
the 3090 with seed 1462 from scratch. Require Dense, Key and the
closest cost control TreeRandom for the second start. Add Tree2 and
Tree if the measured time budget permits, with no quality-based
selection. Compare timings within each device and seed only.

## Checks

Use deterministic operations, BF16 Flash training, F151 normalized
queries and keys. Recheck corpus hashes, row counts, starts, order,
rates, saved state and F201 verification, post-restore validation
scores on the 4090, identical initialization across arms on the
3090, causal edits and restored one-step updates. Check the F158
pairs and F195 Dense qualification. Stop at failed controls, failed
Adam counters, a nonfinite step, or an arm missing the training
bigram at 10k. Cap each arm at 85 minutes and stop scheduling work
that would exceed the study. Keep incomplete comparisons explicit.

## Metrics and decision

Track validation bits per byte at every 10k updates. Record synchronized
training seconds in 100-update windows, excluding graph startup,
checkpoint and evaluation work. At 100k evaluate the 1,024 report
rows, 8,388,608 target bytes, in native BF16, and check independently
by FP64 log normalization. Count block-edge error and byte accuracy.
Also re-evaluate without remote slots for the hierarchical variants.
Run the unchanged F195 complete-name task on the 128 medium-gap cases
with 256–511 intervening bytes, full capacity and FP32 projections.
For each hierarchical reader erase all remote entries in a separate
pass. Check scores independently from reloaded weights. Report
paired counts, balanced accuracy, median influence and the difference
in paired wins against erasure with a shared 5,000-draw per-story
bootstrap. Short (under 2K), reused stories cannot certify arbitrary
8K context access. The closed exam stays sealed.

Require at least 80 paired wins for Dense on each start. Primary Key
must reach 80% of that count, have positive median influence and
a positive lower 95% bootstrap bound against its own erasure, match
or beat Dense report loss and deliver at least 1.25× Dense throughput
on both starts. Require a positive lower bound against TreeRandom
on both starts to attribute a recall gain to the choice of key.
Report the same gates for other variants descriptively. One valid
failure of a primary requirement is negative. Missing controls or
incomplete confirmation make the corresponding claim inconclusive.
