# Task 00206 · Can we preserve the first skill without slowing the second?

**Approved 2026-12-17.** [vm-00192](../00192-switch-gate/README.md) follows [vm-00191](../00191-gate/README.md). Use the original frozen model and its ordinary continuation with the same selector. Do not train, tune thresholds or open recording 2001.

## Hypothesis

In vm-00191 the selector always picked the frozen model on old starts and the model with decaying fast changes on new starts. That second model located only 10.20% of new balls at +16 after 20k ticks, against 63.95% with ordinary updates. Does removing the explicit decay allow the same choice rule to retain first-world accuracy and use the faster-learning model on the new world?

## Fixed comparison

Use the four switches from vm-00190. Use Before at the end of 120k ticks in the original world as **Frozen**, and its **Ordinary** AdamW continuation at 2k, 5k, 10k, 15k and 20k ticks in the other world. This is a two-model baseline. With F defined as the accumulated difference from Frozen, the two predictions correspond to S and S + F. No explicit decay or transfer applies. The continuation used seven current-world replay draws plus the newest window and no first-world replay.

For each model, predict the last eight observed frames s−7 through s from s−31 through s−8. Choose the model with the lower summed squared grey-level error. Give ties to Ordinary. The selector has no world identity, detector output or frames after s. Keep the choice fixed across the next 100 ticks. Use the last 24 observations ending at s and roll forward on predicted codes. Record decisions separately from scoring, then select each start's full archived measurements. Check a subset by generating the forecasts again. Compare **Gate** with Frozen, Ordinary and **Decay**, the selector with frozen slow weights and decaying fast changes from vm-00191. Match the two selectors' frozen-model errors exactly.

## Decision before scoring

Use both world orders and both original training seeds. Use all 256 regular starts on each open recording, 1001 and 3001–3003, in each world. Each recording has equal weight. Score food and fully visible active balls within two pixels of their actual position. A missing detection counts as a miss. Keep +8, +16, +32, +64 and +100, alternate food centre readings, secondary objects, missing rates, image RMSE and the proportion of starts choosing Ordinary.

At the 20k checkpoint, +16 is primary. A lead requires a gain of at least three percentage points on both seeds in at least three common recordings. A deficit uses the reverse rule. Unresolved comparisons cannot establish equivalence. Decide for each order separately.

1. **Does the selector use both skills?** Gate must beat Ordinary on the original task and Frozen on the new one, with no measured deficit against Frozen on the old task or Ordinary on the new task.
2. **Does removing decay help?** Gate must beat Decay on the new world with no measured deficit against Decay on the old one.

Show paired comparisons at +8 and +32 too. Report both seeds, the trajectory, the five-save mean and paired leave-one-save-out decisions as checks. These two seeds and visually distinct worlds support an exploratory result. This test does not measure online switching within a recording, gradual shifts or learning more than two worlds. Archive scores, choices, source hashes and matched videos in exp_00192. Independently check code and report before sharing results.
