# 00074 · Can one labeled cell teach its neighbors?

**28 December 2026** · [C83](../00083-learning-from-anchors/README.md) · [C80](../00080-local-readiness/README.md) · [C82](../00082-ambiguous-feedback/README.md)

C82 could restore two changed senders, starting with all lower
rules correct. Can six lower cells learn from empty histories
without their own labels? Preserve a learned upper network and
its message interface. Ask an upper reader for one correctness
bit only when needed. Count both kinds of supervision.

## What is inherited?

Reuse the learned C80 Ready upper pairs, tables and slot
assignment from 8001–8004. Verify exact starting readers.
Train no upper parameters. Discard all earlier lower rules,
inputs, counts and readiness. For each network choose a new
uniform permutation of 24 inputs and random four-sender starts
using seeds 8301–8304 respectively. As in C80, lower targets are
adjacent XORs on a hidden eight-bit ring. The upper targets are
the XOR of lower truths two slots apart in the original logical
order. Keep 16 fresh distractors. No intended roles, raw layout,
target table or evaluator decisions are visible to learners.

The experimenter can inspect the whole learned graph once
to choose direct labels. Treat each learned upper pair as
connecting two physical message slots. Sort connected components
by lowest slot, and slots within each component. Expect two
cycles of four. Use two paired placements on identical data.
These are paired comparisons, not additional independent seeds.

- **Split** gives direct lower correctness to one anchor in each
  component. Take the first slot in each on placement 1 and the
  second in each on placement 2.
- **Together** gives direct correctness to the first two slots
  of component 1 on placement 1 and component 2 on placement 2.
  This uses the same anchors and direct histories overall.
  The untouched component tests what happens with no anchor.
- **Early** has the same anchors as Split. Start every cell
  immediately. When no ready neighbor exists, use the first
  incident reader with its still-unreliable other prediction.
- **Direct** gives all eight lower cells their own feedback from
  scene one. Run once per network.

## Propagation without global timing

Anchor cells start immediately. An unlabeled cell in Split
or Together predicts zero and waits until a neighbor reports
readiness over a learned edge. Starting next scene, use a
reader with a ready other input. Break ties by lower reader ID.
Early uses the same preference. Ask only the selected reader.
Predict the entire stack first. If the other prediction is
correct, the learned XOR reader's correctness equals that of
the cell being taught. Recover an answer from its own guess
and that bit exactly as in C80. A requested upper report can
serve both ends of the same edge. Track unique external reports
and deliveries separately. No correctness to frozen or waiting
cells, no feedback from tests and no phase transition.

Use the C80 learner with two checks per active scene, six
histories and all 24 sender counts. At each multiple of 128
own updates, freeze and announce readiness if the current leader
has at least 32 checks, covers all four patterns and fits an
allowed two-input rule without contradiction. Otherwise use C80
ranking and protection. Never override a missed release. Stop
after 2,048 live scenes. Retain actual forecasts including
untrained zeros. Use fair independent inputs with distinct raw
vectors within each task, excluding the corresponding C80
history. Test frozen predictions on 512 fresh recipient scenes,
then substitute the eight messages from 512 fresh donor scenes
and separately substitute distractors only.

## Precommitted decisions

1. Require Direct to pass the following minimum per network
   before claiming successful transfer. At least seven exact
   lower pairs with all four votes, six complete upper paths,
   at most 10% errors on either lower or upper recipient tests
   and at most 20% upper errors over the final 512 live scenes.
   Require C80's 1,800 donor disagreements, at least 80% joint
   successes on those and at most 10% flips on distractor swaps.
2. Require the same for each Split placement, with at least
   five of six unlabeled rules exact, no incorrect readiness
   or wrong inferred targets and final upper error within ten
   points of Direct. Require at most half Direct's lower labels
   in aggregate per placement. Distinguish this from savings
   in total feedback and compute. Credit total label savings
   only for fewer unique external reports than Direct.
3. Credit component coverage only if Split beats Together on
   exact lower count and upper test errors in both placements
   in aggregate with identical direct anchor histories across
   the paired placements per network. Credit waiting only if
   Split uses fewer lower updates, makes fewer inferred target
   errors and wins on upper test errors versus Early for each
   placement in aggregate. Include live errors and losses even
   if final probes succeed. Inconclusive if Direct fails.

Report first activation, ready times, wrong releases, actual
local and upper labels, pair evaluations including frozen reads,
announcements, rankings, CPU and the inherited training cost.
Use CPU only and open probes. Stop on incompatible archive,
failed independent replay, unmatched anchor histories or
different repeated evidence, scores or viewer. No tuning.
