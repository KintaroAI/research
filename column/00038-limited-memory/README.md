# c/00038 · Can four active candidates replace a bank of 22?

**Complete · 2026-12-27** · Source `c/00038` (`e3241812`) · [Plan](../tasks/00029-limited-memory.md) · [Learner](../dev/limited_memory.py) · [Reproduce](Makefile)

**Yes, with slower discovery.** Keeping four candidates per cue and replacing
the least correlated one recovered all four operations on both seeds by 1,280 trials
per cue. The full bank achieved that by 256. Both made 3,072/3,072
correct transfer predictions at the end. The four-slot cyclic control made
384. Both policies replaced the same number of candidates. The useful
difference was which candidates survived.

[Inspect the slots over time](/home/user/data/research/column/exp_00038/001_limited/comparison.html) · [Scores, costs and events](/home/user/data/research/column/exp_00038/001_limited/summary.json) · [Block records and final answers](/home/user/data/research/column/exp_00038/001_limited/evidence.json)

Try seed **0**, cue **v** at 1,024 in the viewer. Full stored AB on trial 1
and selected it by 64. Merit first stored it on trial 1,025 and selected
it by 1,056. For cue **u**, both Merit and Clock admitted the correct AAB on
trial 129. Clock discarded it at 257, acquired it again at 641 and lost it
at 769. Merit kept it through the end.

## One competition on the same evidence

Reuse both [C37](../00037-uneven-exploration/README.md) streams, including
each cue's recorded success bits. A is a clockwise quarter turn of a 6×6
tile, B mirrors it left to right and C reads a mark as a button. Given a
six-action A/B path, a trial succeeds if substituting a cue's intended
operation at a hidden location leaves the final button unchanged. Paths
and starts were drawn uniformly with replacement. The four cues share
paths within a seed. The learner gets the path, cue and one bit. The
intended operation and location remain hidden during learning.

Each path supplies 21 contiguous windows, counting overlaps. As in
[C36](../00036-discover-groups/README.md), equal lengths and equal pixel
permutations share a candidate. Its score is Pearson correlation between
its occurrence count and success, including trials with zero occurrences.
Zero variance scores zero. Ties favor shorter, then alphabetically earlier,
representatives. The frozen links compile each window on demand.

The three small banks start with the same four distinct candidates per seed.
On trials 33, 65 and so on through 1,249, the two replacement rules admit
the first absent candidate in the same shuffled window order **before**
the current bit arrives. Different residents can yield different arrivals.
Admitted candidates start with just that trial, even on reentry.

- **Merit** evicts the lowest ranked resident.
- **Clock** evicts successive slots in cyclic order.
- **Fixed** keeps the initial four.
- **Full** admits every distinct candidate, including earlier absences in
  its statistics. This reproduced C37 Pooled's counts, scores, ties and
  winners at every checkpoint and its final transfer answers.

## Discovery and retention

Each cell gives exact effect **and length** out of four, for seed 0 / seed 1.
Each selected winner was unique at these checkpoints.

| Trials per cue | Merit | Clock | Fixed | Full |
|---|---:|---:|---:|---:|
| 64 | 0 / 2 | 0 / 2 | 0 / 1 | 4 / 3 |
| 256 | 2 / 2 | 1 / 0 | 0 / 1 | 4 / 4 |
| 640 | 3 / 4 | 0 / 1 | 0 / 1 | 4 / 4 |
| 1,280 | 4 / 4 | 1 / 0 | 0 / 1 | 4 / 4 |

Merit contained the correct candidate in 2, 5, 7 and 8 of the eight cue
banks at these checkpoints. Only one stored target lost a checkpoint vote
(seed 1, w at 256). Across all 312 evictions Merit never removed a correct
candidate. Clock removed one 14 times and missed seed 0's v entirely.
At the end Clock held two targets, of which only one won. Fixed held
just one. Fixed also selected AAABB for seed 1's w at 640 and 1,280.
The two reflections cancel, so this matches AAA's effect with the wrong
length. All other checkpoint effect counts agree with the table.

## Frozen reuse

Each winner g compiles to one map. Test gC, gAC and BgC on the same 192
open return tiles per seed at each checkpoint. The table combines the
two longer contexts at 1,280. The 384 distinct tiles recur across cues,
controls and contexts.

| Policy | Seed 0 / 1,536 | Seed 1 / 1,536 | Both / 3,072 |
|---|---:|---:|---:|
| Merit | 1,536 | 1,536 | 3,072 |
| Clock | 384 | 0 | 384 |
| Fixed | 0 | 768 | 768 |
| Full | 1,536 | 1,536 | 3,072 |

Merit and Full also got all 1,536 gC answers and all 4,608 intermediate
tiles correct. Replacing g's output with the next tile's output gave all
4,608 expected donor answers. Both planned gates passed on each seed.
Merit matched Full at the endpoint and beat both small controls on transfer.

## Memory and cost

A packed slot uses one byte for an A/B spelling including a length sentinel,
36 source indices and five 16-bit counts for correlation. The largest possible
sum of squared counts here is 46,080. Only these records carry candidate
information forward. There is no dictionary of old scores or compiled
strings. The memory figure excludes frozen links, trial index, seed,
transient scratch, Python overhead and external audit logs.

| Policy | Packed bytes per cue | Admissions | Evictions | Leader changes | Slot checks |
|---|---:|---:|---:|---:|---:|
| Merit | 188 | 344 | 312 | 47 | 785,299 |
| Clock | 188 | 344 | 312 | 165 | 789,228 |
| Fixed | 188 | 32 | 0 | 19 | 773,748 |
| Full | 1,034 | 176 | 0 | 2 | 1,960,652 |

Event counts span both seeds. Changes compare effect and length at consecutive
32-trial endpoints. Checks count comparisons to resident slots. Four slots
cut persistent candidate storage by 81.8%, from 4,136 to 752 bytes for four
cues. Each policy still scanned 215,040 windows and composed 573,440
single-action maps across both seeds. Deployed calls were identical.
These counts establish no wall-time improvement.

## Limits and reproduction

This is a stationary, noiseless experiment on two shared streams with
cue-indexed memory, exact frozen transformations and supplied primitive
action boundaries. The 32-trial interval was fixed in advance. Whether
a strong resident blocks adaptation after a rule change remains open.
A useful next test would keep four slots and the same trial budget while
varying when a new candidate gets a chance to enter.

From this directory run `make test verify` on the archive or
`make run verify OUT=/tmp/c38-fresh` with a fresh output path and the
original C37 archive. CPU Python 3.12.3 and NumPy 2.4.2. Five unit tests
passed. The [independent recount](../dev/verify_limited_memory.py) used
geometry and exact signed squared correlations to check 1,280 block records,
all admission and eviction times for target operations, costs and 128 frozen
checks. A fresh rerun reproduced every file byte for byte. Chromium checked
224 viewer settings at each of three widths. No additional exploratory
trials or closed exam examples were used.
