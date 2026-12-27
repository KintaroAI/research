# 00027 · Can successful action sequences reveal useful groups?

**27 December 2026** · [C36](../00036-discover-groups/README.md)
· [Prerequisite](00026-balanced-groups.md)

Proceed only if [C35](../00035-balanced-groups/README.md) passes the balanced
choice and transfer gates on both seeds. C35 supplies candidate groups. Here
the learner gets a cue, its own six primitive actions and one bit after the
frozen reader answers. Can it discover a useful operation without being told
which actions mattered, their boundaries, their number or the list of groups?

## One discovery problem

Use the same two C33 sets of learned tile permutations and readers. Freeze
them. A scripted explorer tries every six-action string over rotation A and
reflection B 20 times in shuffled order, with a fresh asymmetric marked tile.
Use identical strings and tiles across four opaque cues. The learner never
receives the target tile, teaching program or simulated mark.

Only the simulator knows which part of the six actions to replace with the
cue's intended transformation before reading the target. For each string
balance the hidden start over all possible placements, independently of the
learner. Twenty trials cover five possible starts for a pair or four for
a triple. Randomize which cue means AB, BA, AAA or AAB per seed. Each string
still occurs equally often per cue. Off-diagonal marks distinguish the eight
square symmetries. Equivalent routes must earn the same feedback. Different
strings may thus solve the same problem. No credit for matching a spelling.

## What learns

After each six-call trial, update running counts per cue for every contiguous
sequence actually tried, lengths one through six. Count overlapping occurrences.
Score each candidate by Pearson correlation between its occurrence count and
final success over trials to date. Use zero for zero variance. A new candidate
has zero occurrences on earlier trials. Prefer shorter, then lexicographically
earlier candidates on ties. Report ambiguity separately.

- **Pooled** combines counts within each length when the frozen pixel links
  compose to exactly the same permutation. The learner gets no geometry.
- **Separate** scores each observed string independently, even for duplicate effects.
- **Fixed pairs** uses the same score with length restricted to two, including
  repeated actions. It tests the value of discovering length.
- **Shuffled** permutes the outcome bits per cue for an offline diagnostic on
  the same pooled candidates. It preserves the success counts and breaks credit.
  Keep a cue-blind constant choice and a supplied correct map for calibration.

Compile each winning sequence to one 36-link tile map. Compare to primitive
execution. Charge discovery, storage and inference separately. This is a
small enumerative mechanism. It does not learn to explore or choose which
primitive actions exist.

## Tests and stopping

Record selections after 64, 256, 640 and 1,280 trials per cue. Only the final
selection decides. No updates during evaluation. As in C35 use the same 192
new tiles for every condition per seed, eight for each mark off the diagonals.
Reject layouts related to a lesson, C33, C35 or another layout by any symmetry.
Score the learned group g alone and in both gAC and BgC. For each context
require four distinct target buttons on every tile. Intervene immediately
after the group by inserting another example's group output and require the
donor's answer. Check every intermediate tile against the simulator and
recheck the frozen primitives.

Require the pooled learner to choose a unique winning effect of the right
length for all four cues on both seeds. Require 100% exact answers on both
orders, all isolated groups and all donor checks, matching the noiseless C35
task. Require a strict advantage in average transfer per seed over constant,
shuffled and fixed pairs. Credit pooling separately only for a strict advantage
over Separate on each seed. Ties on alternatives with identical effects have
no functional significance. Show per-cue failures. Trial streams, positions
and effects are balanced by construction. These two seeds do not test new
environments. Stop after these tests, without retuning. Precondition, leakage,
archive or supplied-map failures make the comparison inconclusive.
