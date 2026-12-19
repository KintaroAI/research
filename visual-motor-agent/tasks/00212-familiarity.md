# Task 00212 · Does familiar input cause less consolidation?

**Supplement to [vm-00196](../00196-returns/README.md) · 2026-12-18.** Planned after the owner suggested that accurate slow predictions should let fast changes die away. The primary training schedule and all decisions in [00210](00210-returns.md) stay fixed. The first long passive run was in progress. Neither Feedback run had started.

## What the saved states show

Measure root mean square (RMS) per parameter across the full network. At the six saved Feedback phases per seed report the fast residual W − S relative to S. Also report the actual distance moved by S during each of the three captured 2,000-tick blocks. Each block runs from the end of the first phase to the end of the second. Its world depends on seed. These checkpoints can show how large a residual survives, but cannot isolate the effect of a new example.

## Controlled checks on copies

Use disposable CPU copies of each terminal Feedback model, including its float64 slow weights and both saved AdamW states. Leave all checkpoints untouched. Use the same objective and the 3k transfer and 7k additional decay. Use ordinary CPU AdamW for this diagnostic and verify restoration before stepping. No new life, optimizer reset or change to the GPU queue.

For each seed, compare the last world visited with the other world. Both have been visited 60 times. For each world compare sequences already seen during the run with previously unseen continuation from its pre-rendered stream. Use four pairs of adjacent 2,000-frame segments on either side of local frame 120,000. For pair j from 0 to 3 use zero-based starts 118000 − 2000j and 120000 + 2000j. Neither 00210 forecasts nor these checks use final recording 2001.

Restart every probe from the same terminal state for that seed. Draw 512 different 32-frame windows from the first 1,536 frames of each segment with a fixed permutation from NumPy default_rng([212, j]). Use the same relative offsets in each pair and world. Run 64 consecutive updates of eight windows, all from that segment to isolate exposure. This differs from ordinary online replay. Hold out the last 464 frames from these updates. Use 16 evenly spaced windows from those frames for checking prediction changes. The seen condition is familiar even in that region. The future condition has never appeared in the 240k run.

Measure the initial slow-only and live eight-frame forecast RMSE on the held-out windows in grey levels. Repeat at steps 1, 8, 32 and 64. Also measure RMS of the fast residual, new change in the slow weights and new change in the fast weights. Subtract the motion that would have occurred under transfer and decay with exactly zero optimizer displacements, starting from the same residual, including rounding to float32 on every live update. This separates old fast memory settling from new optimizer changes. Use the RMS of each vector difference. Do not subtract norms.

## Interpretation fixed before the check

The main comparison is unseen versus seen within a seed and world at 64 updates. Report the ratio of mean slow movement above the zero-displacement path, and initial slow prediction error. Look for both to rise by at least 10% in all four seed and world groups before calling this a consistent novelty effect. Also show pair counts, residual sizes, early changes and the change in held-out forecast error. Describe the difference between staying and switching separately. Seed, order and world are confounded. These are adjacent sequences under familiar dynamics. They cannot establish a response to an entirely unfamiliar world. Large displacements alone do not establish useful learning.

Before either Feedback run, an input audit found repeated Breakout clips across the 120k time boundary. Keep the fixed samples and count exact 32-frame matches to any training window for both updates and held-out checks. The terms seen and unseen refer to the time index. A future segment can contain previously observed images.
