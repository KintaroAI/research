# F214 · Will an affordable exact layer retain the name?

**29 December 2026** · [Pilot](00201-branch-bridge.md)
· [Long comparison](00190-branch-long.md) · [Access test](00198-span-probe.md)

Continue admitted F213 readers to 100,000 updates. Use the original
4090 seed 1461, two 8K rows per update, F157 examples and rates,
F151 normalized Q/K, deterministic algorithms and BF16 Flash CUDA
Graphs. Resume the optimizer and schedule exactly, including the
6,000 pilot updates in the final timing. Use F202 Dense and Key
on this same card and seed as controls.

## Order

Only continue models that passed both F213 pilot checks. Require
Bridge and Narrow for the comparison. Prioritize these two followed
by Local4 if qualified. If there is time for replication, start
Bridge again at 1462 with the full schedule on the 4090. Compare
quality against F202 seed 1462 on the 3090 with explicit device
caveat. Do not compare speed across cards. Add Narrow 1462 if
sufficient time remains. Decide by projected cost alone. Keep runs
one at a time on this GPU. Cap each at 45 minutes. Skip any extra
fit that cannot finish and be checked before the end of the study.
Stop on failed admission, a nonfinite metric, an incorrect Adam
counter or failure to beat the training bigram at 10k.

## Controls and measurements

Pin the F201 inputs, F210 choice, F213 weights and F202 individual
verified references. On each reader compare a post-restore update
including Adam buffers and a future edit. Verify uninterrupted
draws, validation loss on restore, movement and identical initial
weights across readers. Replay F202's scheduled checks, including
the score at 10k and independent FP64 report normalization. Time
synchronized 100-update windows. Count ordinary next-byte loss
across 1,024 report rows, edge loss, accuracy and peak allocation.
Replicate F202 medium complete-name scores and remote erasure.
Also count far (640+) complete pairs and, for Bridge, reevaluate
with the exact layer narrowed to its previous block. This ablation
keeps the remote summaries in other layers. Local4's remote
erasure should be an identity. Verify names independently on disk.

## Decision

Primary on seed 1461. Require Dense at least 80 strict medium
successes. Bridge must meet 80% of its paired count, have positive
median influence, achieve at least 1.25× Dense training throughput,
and match or beat its report loss. Require positive lower bounds
for paired recall gains versus trained Narrow and test-time
narrowing, using F202's 5,000 shared story draws. All conditions
must pass. Give a separate decision about the benefit of summaries
using a positive lower bound against their erasure. Count any gains
influence alone cannot explain. Report other comparisons separately.

The primary result uses development stories that influenced the
choice of layer. Even a full pass does not establish long-distance
retrieval beyond the exact window. Far evidence is descriptive. The
closed exam stays sealed.
