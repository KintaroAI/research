# 00075 · Can temporal changes replace every lower label?

**28 December 2026** · [C84](../00084-relative-messages/README.md) · [C83](../00083-learning-from-anchors/README.md)

C83 needed two directly taught anchors for propagation on
independent scenes. Test a stronger environmental assumption
instead. When only one raw input changes, at most one lower
truth changes in each learned cycle. Can the lower cells learn
from changes alone, then agree on signs using only the frozen
readers?

## What the environment supplies

Reuse the C80 Ready upper readers and message positions from
8001–8004 after verifying their original pairs and tables.
Reset every lower learner. Use four new permutations of 24
inputs and new random four-sender starts with seeds 8401–8404.
Each lower target is adjacent parity on a hidden eight-bit ring
with its own independently drawn, fixed XOR or XNOR sign.
Upper targets remain the XOR of the two corresponding lower
truths. Neither the new permutation, relative order nor signs
reach any learner.

Start from one fair raw vector. Flip one uniformly chosen
raw bit on each of 1,023 steps. Allow returns. Draw 16 fresh
distractors per scene. Predict the whole stack before supplying
the eight upper correctness bits. Give no direct lower feedback.
Reserve 512 independent recipient and 512 donor scenes with
fresh raw vectors outside this walk and its C80 history. No
test feedback or onset cues.

## Three matched runs

Each reader recovers its own answer from its prediction and
correctness. Send that first answer to both endpoints for later
use. Then send only whether the answer changed. A sender sets
its relative target to zero on the first scene. Toggle it when
both incident readers report a change. In this environment the
two lower truths affected by one ring bit lie on separate
cycles. Each should therefore recover the change exactly.

- **Change** ranks each of 24 raw inputs by the number of times
  it changed together with the inferred target. Compare current
  and previous observations locally. The learner never sees the
  index of the changed bit.
- **Ordinary** uses C80's ordinary adjusted association with the
  current relative target on the same walk.
- **Shuffled** uses Change on the exact same scenes. Hold the
  first fixed and shuffle the remaining 1,023 to disrupt the
  single-change condition without changing the sign reference.

Train eight lower cells with two checks among six pairs per
scene. Use C80 revisions every 128 through 896, with support
protection from 256. Keep the full fixed budget for all methods.
Record local C80 readiness before each revision and at 1,024
as a diagnostic. Count a false declaration if the leader lacks
the right raw pair or any of the four correct relative votes.

## Agreement and scoring

Only **after** the last update use two synchronous rounds over
the learned graph. Each slot starts with its own public address
and offset zero. Pass the current smallest address and its
relative offset to each neighbor via the learned reader. The
first upper answer gives the offset difference across that edge.
Adopt the lowest address, requiring equal offsets on ties. After
two rounds each four-cycle should agree on a root. Exchange
offsets once to check the edge differences. Use the resulting
offset to flip output bits, leaving all votes and connections
fixed. No lower truth or calibration labels.

Score the same frozen states before and after exchange. Either
common orientation per connected component is valid. Count
lower rules with the intended pair and full table under the
better of two common signs in each component. Also report the
two orientations, actual upper errors, exact paths, distractor
flips and message swap successes. Count live unaligned errors,
ties, false readiness, first and sustained correct readiness,
change and target inference errors, and learning trajectories.
Charge all reports, transmissions, raw input observations,
sorts, readiness checks, pair reads, CPU and inherited training.

1. Require no inferred toggle or relative target errors on
   Change, zero direct lower reports, consistent sign propagation
   and C83's frozen limits per layout. At least seven exact
   oriented lower rules, six complete paths, at most 10%
   oriented lower and actual upper errors, at least 1,800 donor
   disagreements with 80% joint successes, and at most 10%
   distractor flips. Evaluate early readiness separately.
2. Credit sign agreement if after exchange Change makes fewer
   aggregate upper test errors than before and loses on no
   layout. If no edge needed a correction, leave this open.
   Credit walk order only for fewer target errors and fewer
   aligned upper errors than Shuffled on each layout.
3. Credit the new ranking for accelerated acquisition only for
   more exact relative leaders at 256 on at least three layouts
   and no losses. Credit a final accuracy advantage separately
   for fewer aligned upper errors on at least three layouts and
   no losses. Report all negative or inconclusive comparisons.

CPU only. Pin C80. Stop for broken budgets, incompatible starts,
failed independent reconstruction or a nonidentical repeat of
histories, summary or viewer. No tuning.
