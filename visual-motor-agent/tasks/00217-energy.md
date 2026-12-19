# Task 00217 · Can a training budget create two specialists?

**Approved for vm-00202 · 2026-12-19.** Test the six proposed ways of giving a losing path a chance to learn. Measure whether roles survive withdrawal of all help. Keep raw prediction error for inference throughout. No world labels, switch times or per-world memories enter any policy.

## Fixed protocol

Match [vm-00201](00216-learning-mask.md) in every other respect, including recordings, seed-211 disjoint random mask, latent Eight, optimizers, 2,000-tick visits, 31 initial observations, one fresh window plus seven draws from shared memory, and both start orders. Reuse its Auto and Known controls. Run the six rules for 60k ticks each from scratch, seeds 1 and 2. Follow the two most promising distinct rules from scratch with 24k ticks each on both vm-00199 240k states with their AdamW history, fresh replay and fresh policy state. Use the same diagnostic checkpoints as vm-00201. Disable every intervention for the final 12k ticks of each run, including on replay. Continue learning from plain competition. This leaves the earlier four cold checkpoints inside the intervention period and the last two outside. All warm checkpoints are after withdrawal.

Each observed window has two pre-update errors, the sum of squared byte differences over eight observed frames predicted from the preceding 24. Lower wins, ties to A. One mean-loss optimizer update per half with any examples. No gradients through choices. All numbers below are pilot settings, fixed before training.

- **A · fatigue.** Each half starts rested with debt 0. Select by error times (256 + debt) for all eight rows. Afterward add one unit per assigned row and subtract one per row assigned elsewhere, clipping each debt to [0, 256]. A full batch on one side for 32 ticks doubles its cost. Debt measures training examples, not optimizer steps.
- **B · hunger.** Count consecutive ticks with no assignment of the newest example to a half. After 500 such ticks give that half the next 100 newest examples at most. Stop as soon as it wins the newest example on raw error, even on the first opportunity. Each guaranteed assignment resets its inactivity. Never force a replay draw.
- **C · joint start.** For the first 500 updates train both halves on the same complete batch, then use plain competition. Count the extra examples and optimizer steps. In Warm this means a joint start to the continuation.
- **D · fatigue and hunger.** Use A and B together. Hunger overrides fatigue for the newest row. On an early stop give the natural winner that row. Update debt and inactivity from actual assignments.
- **E · protect replay expertise.** As D, but veto the start of a guarantee if the idle half won at least 10% of the last 100 batches' replay draws on raw error. Recheck each eligible tick. This protection only affects guarantees. It has no evidence from the past life when replay begins empty.
- **F · surprise and hunger.** As B, also allow a guarantee after 100 idle ticks if the smaller raw error on the newest window exceeds twice the mean of the preceding 100 such minima. No future data or switch signal. No fatigue.

## Decisions

Use the vm-00201 specialization rule over all 12k unaided ticks. For pure windows require at least 95% correct for each world separately on new and replayed examples with one mapping per seed. Allow either permutation from scratch. Warm must keep A for Breakout. Flag a 99% monopoly separately. Also measure raw choices and actual training exposure before withdrawal, including interventions and ties. Double training is recorded separately. Check that ineffective interventions do not count as independent successes.

Rank cold rules by the smaller of their two seeds' worst specialization rates across the four cells above, then mean of those two minima, then letter. Advance the top two even if weak, to test for damage to existing skills. Collapse exact duplicates with identical decisions, errors and training outcomes in both seeds for selection. If fewer than two distinct rules remain, advance only the distinct ones. Keep the selection separate from prediction accuracy.

Use vm-00201's skill test and recordings. On each seed, for each last world and target, compare +16 accuracy (within two pixels, missing counts as wrong) averaged equally across three cycles and four open recordings at 256 regular origins. Require at least Known minus 3 points. Also require 20% ball and 10% food from scratch or at least the 240k starting score minus 3 points when warm. Require both specialization and skill for full success. Report endpoint scores separately, +8 and +32, missing, food centre and area, and how often each frozen path wins on unseen recordings with adjustments disabled. Do not open 2001. Two seeds confound initialization with order.

Audit routing independently from the saved errors and verify clocks, checkpoints, source and grouped optimizer updates. Save videos and data outside git. Include the code, tests, figures, findings and reproduction instructions in the tagged experiment. No additional training arms.
