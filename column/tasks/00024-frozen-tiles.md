# 00024 · Can a selector reuse a frozen pair?

**27 December 2026** · [Column 33](../00033-frozen-tiles/README.md)
· [Composition plan](../../REUSABLE_PREDICTORS.md#4-recursive-composition)

[C7](../00007-composition-wiring/README.md) supplied the operation between
learners. [C21](../00021-wall-symbols/README.md) compared candidate gates
using one bit of feedback per trial. Can that feedback choose among learned
operations and carry a choice to a new order?

## Skills and gates

CPU. Use seeds 0 and 1, no tuning. Every 6×6 tile has one mark (2) and random
binary clutter. Reject repeated layouts up to rotation and reflection between
examples, including intermediate states of inputs. For each skill separately,
use four independent tiles per mark position at all 36 positions. At each
output pixel keep the input pixel and rule with the most exact agreements,
choosing between copying and testing for a mark. Freeze these 36 links per
skill. No gradient, saved-example replay or geometry inside the learners.

* A turns a tile 90° clockwise. B reflects it left to right.
* C maps a mark to one of 36 buttons using a hidden random permutation.
  An exact one-hot answer is required. A tile is an invalid answer.

Test on eight new layouts per position off both diagonals (24 positions,
192 tiles). The eight symmetries give eight distinct mark positions there.
Supply A, B, C individually and the chain ABC. Require exact full grids on all
four and both seeds before learning a selector. Stop if this fails. Check
the same skills and frozen state after routing. Use separate new evaluation
tiles for later stages and score matched routes on the same tiles.

## Route learning

Use an opaque symbol for each operation. Randomize the correspondence per
seed. Give only the ordered symbols and the original tile. The selector
tries all six bijections between the symbols and the frozen predictors. One
candidate per trial. Train on C, AC, BC, ABC and BBC only, one fresh tile
per position per string per candidate. Rotate through candidates and score
each exact final answer before updating its win count. The selector gets
a single correctness bit. No intermediate answers, route labels or held-out
feedback. Pick the most wins, resolving ties by candidate order. Require a
unique winner and exact familiar answers.

On new tiles score BAC (reversal) and AAC (repetition) separately. Compare
against the following at the same **forecast** cost in primitive calls.

1. Shuffle the two transform connections after learning, leaving the
   button reader intact. This breaks both held-out routes.
2. Give a direct learner the same skills and examples, with **full final
   labels** on each routing lesson. Fit the same 36-link predictor for each
   complete observed string, mapping the original tile directly to the
   final answer. Use one neighbor per available primitive call, nearest by
   edit distance, resolving ties in training order. Make all calls and vote
   by inverse distance, giving exact matches precedence. This control can
   memorize every familiar transformation. Report if the correct map is
   absent from the whole-string dictionary. It cannot create new geometric
   operations. Report the separate fit, lookup and storage costs. Do not
   equate matched forecast calls with identical running time.

Replace the first callable's output by that of another tile on the same
route, using a cyclic shift to a different mark. Require the answer to
follow the donor and disagree with the original on every swap. Also check
the entire transformed tile before C. Freeze all state during evaluation.

## Recursion and stopping

As the rules are noiseless and the [C19](../00019-stable-directions/README.md)
order tests reached 72/72, require 100% separately on each held-out order,
each seed, all intermediate checks, all swaps and constituent retests.
Require a strict lead on each order over both controls for evidence of
a comparative advantage. A tie leaves that advantage unresolved. An
incorrect learned route or failed causal check stops the extension.

Only after passing the functional checks, freeze the two learned subroutes
from ABC and BBC (AB and BB). For a fresh symbol M try each pair on MC, 36
new tiles per candidate, one candidate per trial, one bit after the answer.
M means AB. The earlier selector stays frozen. Require a unique winner
and correct MC. Test MAC and AMC on new tiles with both control families.
Exchange the two pair connections for the shuffled control. Charge two
primitive calls for either pair. Retest the earlier routes. Keep the same
gates. This tests reuse under a supplied decomposition into tokens and
available pairs. Automatic chunk discovery is a separate question.

Record exact counts, training wins, selected routes and candidate predictions,
swaps and frozen weights. Verify on saved evidence, reproduce in a temporary
directory, check hashes and include a self-contained interactive viewer.
Stop after these comparisons. No extra training or closed exam.
