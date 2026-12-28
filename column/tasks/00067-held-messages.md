# 00067 · Can the upper layer use unseen message vectors?

**28 December 2026** · [C76](../00076-held-messages/README.md) · [C74](../00074-frozen-messages/README.md)

C74 solved all 16 four-bit rules on new scenes, yet each upper
learner saw every possible eight-bit message vector during training.
Hold out half the vectors for the upper layer. Can the cells pick
a pair that still works when other messages combine differently?
Compare a uniquely identifiable route with two indistinguishable
routes that disagree on every new vector.

## Construction before training

Repeat C74's supervised lower training and freeze the eight leaders,
using the original seeds **7401, 7402** and fresh seeds **7601, 7602**.
Require the earlier layouts, lower rows and histories, slot mapping and
upper initial lists to match the pinned C74 evidence. No substitutions
for incorrect lower predictions. Lower experience can contain either
parity. The holdout applies to upper practice only.

Number messages 0 to 7. Message j is the XOR of adjacent ring bits j
and j+1 modulo eight. Upper receiver j predicts XOR of messages j
and j+2 using their true values. These four raw bits are distinct.
Across all messages parity is even. For each split train with even
parity on its subset and test with odd parity on that same subset.

| Split | Subset | Expected solutions for upper receiver j |
|---|---|---|
| Unique | 0, 1, 4, 5 | Only the intended pair |
| Ambiguous | 0, 2, 4, 6 | Intended pair and j+4 with j+6 |

Exhaust all 256 ring patterns before learning. Check 64 distinct
message vectors per half, four possible patterns equally common
for each message pair and no other predictive two-input tables,
including pairs of raw bits. Confirm the ambiguous alternative
reverses exactly on the holdout. Treat either solution as fully
correct on the training half. Report choices for paired receivers
j and j+4 that have identical practice labels there.

## Matched experience

Use separate upper learners per split and input type. Shuffle 1,024
practice scenes covering the 128 allowed raw rings eight times each.
Randomize the 16 other raw bits, generate independent distractors
and never repeat whole raw scenes. No subset membership, identity,
selection hints or split labels reach a learner. Do not signal when
a pattern last appeared. Use C74's hidden message positions, seeds
and starting lists across arms. For each split compare four inputs.

- Learned uses the frozen lower forecasts.
- Oracle uses the true messages, measuring feasibility.
- Resampled replaces all eight forecasts together using an independently
  shuffled balanced stream from the same half. Keep the target unchanged.
- Raw uses the original 24 raw inputs including all four relevant bits.

Train each level exactly as C74, 1,024 scenes with two pair updates
and one correctness bit per receiver after prediction. Hold upper
work fixed. Charge lower training and reads separately. Use fresh
frozen probes of 512 scenes each on the practice half and held half
with each allowed message vector eight times on its own half. On the
held half also draw 512 balanced independent donors and repeat C74's
message swap and distractor swap. No probe or donor feedback.

## Decision rules

Use C74's margins on **each layout**, with old and fresh outcomes
separate. Score all forecasts, including ties and demoted votes.
Compare late live (last 512), common untied late, fresh practice-half
and held-half errors. Keep late and frozen denominators at 4,096 each.
Report coverage, errors over time, exact pairs and tables, eligibility,
interventions and every failed path. A complete path must have the
right upper table and slots and both correct lower tables and slots.

1. Both controls must stay within five percentage points of half on
   late, practice-half and held-half error on each split. Require
   at least 1,800 target disagreements on each donor test. Otherwise
   call the affected comparison inconclusive.
2. Require at least seven exact lower leaders. On both splits
   require Oracle and Learned at least 80% correct late, 85% on
   the practice half and six of eight exact paths there. Allow the
   alternative on Ambiguous. Beat each control by 20 points on
   late, common untied late (at least half the predictions) and
   practice-half accuracy. Allow Learned to trail Oracle by at
   most ten points on late and practice-half accuracy.
3. Call Unique transferable only if both also reach 85% on held
   vectors, beat each control by 20 points there and Learned stays
   within ten points of Oracle on that score. On held disagreements
   require at least 80% jointly correct recipient and swapped donor
   answers and at least 20 points more than each control. Allow
   at most 10% of held answers to change on distractor substitution.
4. Separately call the ambiguity cost visible if the first two
   checks pass, both input methods on Ambiguous choose at least
   two complete alternative paths and both incur at least 20 points
   more held errors than their Unique versions. Require exact reversal
   on all alternative paths. If training fails distinguish unresolved
   learning from ambiguity. Identical labels cannot identify a route,
   regardless of which pair wins by chance.

Stop on a failed construction check, drift from C74, unequal upper
budgets, raw train/probe overlap, frozen changes or failed replay or
repeat. CPU only. Keep the closed exam sealed. Even success tests
joint contexts of supervised rules with a supplied decomposition.
