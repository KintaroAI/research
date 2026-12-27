# 00038 · Do two learners still help after retraining from scratch?

**2026-12-27** · [F00051](../00051-retrain-experts/README.md)

Repeat the favorable F00041 comparison and the harder single-model tests
of F00043 with a second initialization, independently shuffled pretraining
and fresh-excerpt order. The source material and open probes stay the same.
This is an independent training seed. It cannot test generalization to new
corpora or immediate recruitment of an untrained specialist.

## Build the starting states again

Use seed 2751 for model initialization and S pretraining order, 2752 for G.
For each direction do 2,048 updates on the first text then 2,048 on the
second, 16 × 128 targets per batch. A separate joint model sees the same
per-source batches in alternation, S first. Keep the earlier 0.001 AdamW
rule, 64-step warmup, architecture, clipping and normalized F00033 data.

For the blocked models keep the first average saved by the adjusted alarm
in F00036, tracking from the very first update with half-life 32. Require
the first crossing in updates 2,049–2,056, independently check its timing
from observed errors and halt that direction on failure. Begin using the
stored model only after all 4,096 batches. This is the same long pretraining
privilege as in F00041. If any model has loss above 4.5 bits per byte on
its trained sources at the end of pretraining, stop before the comparisons.

## Same online algorithm

Use F00040's two sets of 1,024 disjoint new excerpts. Permute the existing
rows with seed 2753 for S and 2754 for G. Use F00041's 32 alternating
64-excerpt visits in each direction. Retain the continuous causal mixture
across all 262,144 targets of a stream. Compare frozen, one random update
and one update for the better predictor after each complete excerpt.
Use a balanced shuffled tape with seed 2755 in both orders. Compare against
the final blocked learner by itself and the single joint learner. All
live learners keep their optimizer state. The average starts with a fresh
optimizer. All subsequent rates peak at 0.0001. The evaluation harness
knows the schedule. Learners only see the characters.

Keep the original F00041 and F00043 criteria and report them separately.

1. Winner must save at least 0.03 against Random, strictly beat Frozen
   overall and cost at most 0.03 against Frozen on each final probe.
2. Against each continued single, require a gain of 0.03 overall and no
   cost over 0.03 on either individual source or any final probe.

Each claim requires both directions. Stop a learning arm if down 0.25 or
more versus Frozen on both sources after 512 updates. Keep stopped arms
as failures. Verify exact initial conditions, clocks, assignments, outputs
and weights with a full independent rerun. No extra seeds or adjustments.
Report the branches' individual performance and changes on the stream.
