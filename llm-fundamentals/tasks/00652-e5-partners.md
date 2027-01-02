# F664 · Practice more partners at the same exposure per person

[F660](../00660-e5-held/README.md) found zero complete panels for
unpracticed pairs of familiar people. Compare a single change to
[F648](../00648-e5-colors/README.md) at **1,024 updates**.
Use the same four-slot projection, frozen E5 and Qwen models,
initial weights, teacher states, loss, AdamW settings, four colors,
32 requests per update and 32,768 total presentations. One RTX 3090.
No fitting during evaluation. Budget 20 minutes or the remaining
campaign window, whichever is shorter. Keep the closed exam sealed.

## Preserve how often each person appears

Use only the 45 pairs of these 12 people inside the training split.
Keep the original eight for the first cycle of eight updates. Enumerate
all simple eight-pair graphs with the original participant counts.
Amy has three partners, Tim and Max two each and the other nine one
each. For the remaining cycles maximize coverage of unpracticed edges,
then minimize the sum of previous exposures with a fixed index tie
break. Shuffle the selected pair slots deterministically with seed 664.

Match the F648 schedule per person, color, question, verb and displayed
position over each cycle. Check per-update counts as well. All 45 pairs
are practiced, with different frequencies. Compare against the original
eight-pair model at the same step. More variety necessarily gives
less practice to some pairs. Both the number of encounters per pair
and their spacing can matter. Treat dose comparisons as descriptive.

## Admission

* Check the independent schedule, the 1,527 eligible graphs, all actor
  totals, 128 cycles, balanced positions and 1,440 distinct practiced
  requests. Exclude all 21 pairs outside F627 normalization.
* Pin F643, F648 and F660. Check the frozen teacher, reversed events,
  starting state and original endpoint. Require all F660 Varied1024
  top-two IDs and logits to replay on the full 4,224-request grid.
* Reproduce the first gradient with a disposable update and verify the
  first trained state agrees exactly with it. The first step must match
  F648 because the initial schedule is unchanged.
* After the last update, restore the saved checkpoint and reproduce
  all test outputs. Audit schedule, dose, answers, controls and paired
  changes independently. Verify the main counts from top-two scores.

## Decision

On **21 pairs entirely outside normalization** and four unused colors,
require more than 336/672 correct answers and at least four complete
panels out of 84 across at least three pairs and two colors. A complete
panel requires all eight combinations of order, verb and question,
ties wrong. Require a positive net panel gain over the original
Varied1024 after dropping each person in turn. Require more panels than
nearest practiced text, repeating one role or repeating the first
order. These are necessary conditions. No threshold tuning.

Report individual answers, wrong actors, other responses and complete
panels. Show the eight original pairs separately, the 37 extra pairs
and the 21 excluded pairs, including both color groups. Label past
normalization and probe exposures. This probes one frozen
reader and a very limited grammar with the event address given.
