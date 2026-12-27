# 00026 · Which frozen group does each cue select?

**27 December 2026** · [C35](../00035-balanced-groups/README.md) · [Decision](../../DECISIONS.md#separate-using-a-group-from-discovering-it)

[C33](../00033-frozen-tiles/README.md) always rewarded the first of two
supplied groups. Can a selector bind a cue to either group from one bit of
feedback after each forecast and reuse the binding in unseen positions?

## Counterbalance two independent factors

Start with C33's exact frozen rotation A, reflection B, button reader C
and learned symbol assignments on seeds 0 and 1. Omit its extension.
Use two groups, AB and BA, which differ in order. Both transform the
tile. Cross both candidate orders with both assignments of new symbols
u and v to the two groups. Start each cell with empty scores. Hold the
lessons, test layouts and primitive assignments fixed across all four
cells per seed. No learner sees the answer key or cell ID. The simulator
compares the final one-hot button response and delivers one success bit.

For each cue, try each candidate once per mark position on fresh tiles
with the reader directly after the cue. Shuffle the 72 cue and position
blocks and alternate the candidate within each block. Score before the
update. Give credit only to the candidate that predicted. At 144 lessons
freeze the highest total per cue. A tie breaks toward the first candidate
but fails the learning criterion. No reward, fitting or selection on tests.

## Transfer and controls

Use 192 unseen tiles per seed as in C33, eight for each of 24 positions
off both diagonals. Exclude all C33 layouts and related symmetries. With
g standing for u or v, test gC, gAC and BgC on the same grids. The latter
two are new cue contexts. The four longer outcomes and two shorter ones
must give six distinct targets per tile. Check that flipping only the cue
changes the correct answer. Exchange the tile after the first callable
with the result from the next example and require the donor's answer.
Check full state before C, original frozen links and C33 symbol mapping.

Compare selecting the first candidate without evidence, constant AB,
fixed u→AB and v→BA, and redirecting earned votes to the other candidate.
Use identical calls and checks during training and identical primitive
call counts per forecast. Report costs of learning and diagnostic probes
separately. The constant controls need no training in deployment.

## Decision

C33 achieved exact answers on noiseless data. Require a unique correct
winner for both cues in all eight cells, exact answers and swaps at each
position in each seed and a strict lead over every control per seed and
position averaged over the balanced assignments. Report unpooled scores.
Distinct targets, disjoint layouts, frozen reuse and equal evaluation
budgets are prerequisites. Stop on violations as inconclusive. Stop after
the two seeds without retuning. No closed exam or new skills. This tests
selection among given groups. Inferring groups is a separate experiment.
