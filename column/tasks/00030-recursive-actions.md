# 00030 · Can learned groups themselves become the next actions?

**27 December 2026** · [C39](../00039-recursive-actions/README.md)
· [Prior experiment](../00037-uneven-exploration/README.md)

Take C37's final Pooled winners on both seeds. Require correct first-generation
maps, placements and isolated and transfer controls. Do not use C38 winners.
This isolates recursion from memory capacity.

## What changes

Promote the four discovered, frozen 36-link tile maps u,v,w,q to actions.
C37's winning strings are available for expansion but no target strings
reach the learner. Repeat its random schedule over this new alphabet.
Use six opaque cues shuffled per seed, one for each combination of a hidden
length (two or three promoted calls) and an effect (A, B or AA). These are
all nonidentity square symmetries missing from the four promoted actions.
The choice deliberately includes the original quarter turn and reflection.
Only the half turn is absent from both action lists. Repeated effects with
different hidden lengths distinguish correct answers from boundary recovery.

For each seed draw 1,280 six-action paths with replacement and fresh
asymmetric tiles. Each cue sees the same trials. A simulator replaces a
uniformly sampled hidden span by the intended effect, comparing the final
button with the explorer's predicted button. Each learner sees only a
sequence, cue and one bit. Use the same correlation, all contiguous windows,
pooling by identical effect at a given length and tie rules as C37. Record
after 64, 256, 640 and 1,280 trials. Only 1,280 determines the primary result.

- **Recursive** sees the six discovered calls. Freeze the winning sequence
  for each cue and compile it into one new reusable map.
- **Flat** expands the very same executions into primitive A and B strings,
  removing all group boundaries before scoring. Match trials and outcomes.
  Report windows, cache sizes, compiled prediction calls and expanded calls.
  No claim of equal discovery compute.
- **Shuffled** uses the same recursive method with reward bits shuffled
  offline per cue. **Given** uses a correct sequence of the target length
  as a positive control. Also count exact final maps reachable with any
  single inherited action.

## Test and stop

Hold out 192 asymmetric tiles per seed, eight per off-diagonal position.
Exclude previous layouts up to symmetry. Verify all historical C37 skills
again. Test each new function alone and on either side of a previously
learned call (g u C and w g C). Use identical inputs and compare the
entire grid and final button to an independent simulator. Change the input
to all but the first step of the chosen group by substituting the first
step's result from the next tile. The composed answer must follow that
donor. Compare unrolled execution with the new frozen lookup on every tile.

As in C37, require perfect transfer, intermediate and intervention scores,
correct length and effect with a unique winner for each cue, and a lead
over shuffled credit on both seeds. Report functional reuse separately
if the answers are exact but lengths fail. Credit retaining boundaries
over Flat only for a strict final transfer gain on each seed. Check any
advantage separately on the half turn. Stop if archive, old skills, given
route or overlap checks fail. No extra trials or retuning. The three
effects do not establish larger representational capacity or a general
hierarchy. All square symmetries are expressible in at most three primitives.
