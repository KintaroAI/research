# 00042 · Can two skills emerge during a single pass?

**2026-12-27** · [F00055](../00055-cold-start/README.md)

F00045 and F00053 started from a Transformer trained for over five passes
on one text with batches of 16. That gave the first skill a large head
start. Can we recruit a second learner when none of that is available?

## One pass, one update at a time

Start from the original random initialization 2701. Use the same three
blocks, 256 output bytes and 0.0001 rate as F00053, including the same
64-update warmup per optimizer. Each example supplies 128 causal targets.
Use Shakespeare then TinyStories (SG), and the reverse (GS). Run once
through each F00033 training portion in its original first permutation,
6,144 updates per source. Follow with all 32 alternating 64-excerpt
visits from F00040, starting on the first source, one appearance per row.
No replay or reset of the learning state between sources. Use fixed
open F00040 probes for diagnostics only.

From the very first update maintain the average with 32-update half-life
and the adjusted error alarm of F00045. The alarm compares four recent
losses minus predictive entropies with the preceding 128. A crossing
requires an increase above the larger of 0.1 bits and three baseline
standard deviations. No source IDs. Demand silence throughout the first
6,144 updates and a crossing in the first 32 updates of the new text.
At the first crossing keep the then-current average, with a fresh optimizer,
and start using both branches on the next excerpt. There is only one split.
If detection fails, flag a failure and run a **diagnostic** using the
true boundary to split. Give this run no credit for autonomous success.
Keep the first model learning until the boundary for this diagnostic.

## Compare prediction and learning

Both branches predict before learning. A filter combines their probabilities
continuously from even odds at the split with switch probability 1/256.
Winner updates whichever predicted the entire observed excerpt better.
Fixed always updates the live model. Fixed Live also supplies the exact
single-learner control. Measure each model separately as well as the pair.
Test at 512, 2,048 and 6,144 steps into each source and after all returns.
Measure paired and single performance during visits and count branch use,
including which predictor takes over. Branch roles may reverse.

Stop a direction if either familiar test exceeds log2(27) at 512 first
updates or 4.5 bits per byte at 2,048 first updates. At 512 and 2,048 second
updates stop Winner if either familiar probe is more than 0.15 worse than
the original live learner or either novel one more than 0.15 behind Fixed's
pair. Stop if checks on finite loss, schedule or optimizer state fail.
A stopped arm fails. Require all of the following in **each** order.

* Correct autonomous timing. After the full absence and after all returns,
  Winner's pair costs at most 0.03 extra bits per byte on either familiar
  test versus Live just before the change and at most 0.03 on either new
  test versus Fixed's pair.
* At the end of the absence, Winner improves at least 0.10 on both new
  tests relative to the learner before the change.
* During the 32 visits Winner saves at least 0.03 over Fixed Live overall.
  Separately ask if learning in both branches saves 0.03 over Fixed's pair
  and report both source scores.

Run a second complete deterministic training pass for verification, checking
the trajectories, timing, weights, probes and optimizer states. This is a
single-seed test of two fixed text orders on open material. All comparisons
concern prediction. The goal is to see where the mechanism breaks.
