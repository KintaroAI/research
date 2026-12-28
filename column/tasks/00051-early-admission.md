# 00051 · Can four slots discover the useful operations sooner?

**28 December 2026** · [C60](../00060-early-admission/README.md) · [C38](../00038-limited-memory/README.md)

[C38](00029-limited-memory.md) found that Merit kept every useful
candidate it admitted. One did not enter until trial 1,025. If the
problem is waiting for admission, spending the same opportunities
sooner should help. Shorter stays could also leave the scores too
noisy to protect a useful candidate. Ending search early could
exclude a missing operation for the rest of the run.

## Controlled comparison

Replay C37's 1,280 paths, hidden starts and success bits per cue on
seeds 0 and 1. Verify against the C38 archives. Separately test two
fresh draws of paths, hidden starts and window order (seeds 2 and 3)
using the same C37 and C38 generators. Reuse seed 0's frozen links,
tile order, buttons and cue assignments for 2 and seed 1's for 3.
These test variation in exploration only. All methods share inputs,
success bits and open test tiles within a seed. Use CPU only.

The first path fills four slots. Before the current bit, use
C38's shuffled window order to offer the first absent candidate
on each of 39 replacement trials. The schedules share the shuffle
when the trial coincides. Offerings can differ because both the
path and the residents matter.

| Method | Replacement trials | Slot to replace |
|---|---|---|
| Merit | 33, 65, …, 1,249 | Weakest correlation |
| Early | 17, 33, …, 625 | Weakest correlation |
| Clock | As Merit | Cyclic, starting at slot zero |
| Early clock | As Early | Same cyclic rule |
| Full | All first occurrences | Keep all 22 |

Early doubles the turnover rate while admission is active. Its
first replacement follows 16 bits, about four successes at the
C37 rate. After the last replacement the residents keep learning.
Keep C38's 21 windows per path, grouping by length and exact
frozen permutation. Keep its zero-variance rule, score tie breaks,
47-byte slot and reset on reentry. Only Full counts historical
absences before first sight. No retired statistics, extra probes
or previous episodes in the learner. Charge for admissions, slot
checks, windows and link compositions. Audit histories stay external.

## Measurements and decisions

- At 64, 256, 640 and 1,280 record exact effect and length out of
  four, presence, tied votes and effect alone. Use each winner as
  g on 192 frozen open tiles. Count actual gC answers, transfer
  answers in gAC and BgC, intermediate tiles and donor substitutions.
- For each target track first sight, each admission and eviction,
  and wins sampled every 16 trials. Distinguish losing the vote
  in memory from losing the slot. Count trials before first admission
  as admission trial minus one or 1,280 if never admitted. Sum the
  wait over four cues, reporting omissions explicitly.
- **Faster discovery.** C38's Full found all four by 256 when
  Merit found two per seed. At 256 require Early to win strictly
  more correct lengths and effects and more transfer answers than
  Merit, with a smaller summed wait for first admission across the
  run. Require all three on each seed of the pair. Show separately
  whether there is any loss at 640.
- **Safe to adopt.** Also require no drop against Merit in exact
  operations or transfer at 640 and the C38 noiseless standard at
  1,280 for Early and Full. All four unique winners must match
  length and effect with all 768 isolated answers, 1,536 transfers,
  2,304 intermediate tiles and 2,304 donor answers correct per seed.
  Early must beat Early clock on final transfer on each seed.
  Require these and faster discovery on both original and fresh
  pairs to recommend changing the interval. A final shortfall on
  either pair rules out adoption. Mixed speeds and ties on strict
  comparisons are inconclusive.

Stop on control drift, memory or feedback violations, mismatched
inputs or independent recount failure. No tuning, extra schedules
or additional seeds. Keep the closed exam sealed.
