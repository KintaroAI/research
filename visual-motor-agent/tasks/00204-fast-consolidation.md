# Task 00204 · Which fast weight changes should become permanent?

**Approved 2026-12-17.** [vm-00190](../00190-fast-consolidation/README.md) is the 20k pilot following [the replay comparison](../00187-rehearsal/README.md).

## Start from the same switch

The single-pass Eight model kept almost none of its first-world accuracy at +16 without first-world replay. Its ball score fell from 84.90% to 0.02% and its food score from 34.23% to 0.00%. Using 10% of the seven replay slots for the first world raised those scores to 7.34% and 23.42% respectively. With Discs first even 1% gave 9.73%. The 10% setting cost accuracy on the new ball task at +32.

Use the four saved 120k switch states of vm-00187, both orders and seeds 1 and 2. Continue each for 20k ticks in the other world. Use **zero first-world replay**. Keep the latest window and seven current-world replay draws identical to Court0 or Discs0. This isolates the weight rule at a fixed data and update budget. Keep +16 primary. At +32 even the pre-switch food score is just 5.62%.

Run fresh ordinary 0% controls on the available RTX 3090 to match hardware on both seeds and obtain early scores at the same checkpoints. The original study used a different GPU for seed 2. Rates of 1%, 5% and 10% old-world replay from vm-00187 are context only. In each 32-frame window use the first 24 frames to predict eight and a single transformer pass. Retain the same loss routing, learning rate of 0.0003, optimizer moments and random states as the switch model.

[The memory intervention](../00185-memory-roll/README.md) and [forecast drift study](../00182-drift/README.md) concern the state within one forecast. Here we measure what is learned across optimizer steps. Score every new forecast from a fresh observation history.

## Working hypothesis

The agent predicts with the sum of slow weights S and temporary changes F. New evidence changes F rapidly. A small part of F moves into S on every update. Useful changes should survive longer. Earlier [fast weights for foraging](../00094-flexible-layer/README.md) and [fast weights with hidden observations](../00130-fast-weights-blind/README.md) learned S directly and let F decay. Neither tested explicit transfer from F to S.

Let S contain all trained tensors of the first-world encoder, transformer and decoder. Start F at zero. Preserve the two AdamW optimizers and use each parameter’s saved moments for its combined weight. Compute one optimizer displacement per update.

```text
W = S + F
update = AdamW_displacement(W, training_batch)
eligible = decay * F
transfer = rate * eligible
S_next = S + transfer
F_next = eligible - transfer + update
```

The one-step prediction made before this update can provide evidence about existing weights. The new displacement stays in F until the next tick. It could not have helped predict its own training target. The two assignments must use the same transfer tensor. Check that S_next + F_next equals S + decay × F + update. With decay disabled and identical optimizer states, varying the transfer rate alone should leave the combined predictor unchanged up to rounding. Test one update and a short sequence on CPU. Save both components and optimizer state and test resumption.

## Pilot comparison

Use Ordinary with the unchanged joint AdamW step, Decay with no transfer, and Constant with a small fixed transfer. Each runs for 20k ticks in the new world on the same four prefixes, 12 jobs and 240k new ticks total. Leave the second GPU disabled. End each run at exactly 19,969 updates after the initial window fills. Compare exact fingerprints of new frames and replay draws, starting tensors, AdamW step counts and switch hashes. Never train on or sample old images.

- **Ordinary** updates all weights normally.
- **Decay** sets the transfer rate to zero. The temporary component decays with a half-life of 1,000 updates, decay = 2^(−1/1000). The slow component stays frozen by construction.
- **Constant** uses the same decay and transfers 0.0001 of eligible changes per step. For an isolated displacement with no later displacements, the fraction that ends up in S is decay × rate / (1 − decay × (1 − rate)), about 12.6%. This checks the scale of the rule.

## Scoring and the decision to extend

Start each forecast from real history and roll forward on the model's own predictions with no online updates. Use four open recordings (1001, 3001, 3002, 3003) with 256 regular starts each. Leave exam 2001 closed. Hold the 120k switch score fixed on the old world. Score both worlds after 2k, 5k, 10k, 15k and 20k new ticks. Score the ordinary and combined models and the slow component of Constant separately. The unchanged slow component of Decay equals the switch model. Verify this directly and score the switch model on both worlds.

Use food and fully visible active balls detected within two pixels at +16 as primary. Count missing objects as misses. Keep +8, +32, +64 and +100, the centre reader, secondary objects, missing detections and grey-level RMSE. Show each seed, progress by save and the mean across the five saves with paired leave-one-out checks. Use the same three percentage point rule as [task 00201](00201-rehearsal.md) on both seeds in at least three common recordings for a lead. Reverse for a deficit. Treat unresolved differences as uncertain. Compare Decay and Constant with Ordinary and each other. Compare Constant's slow component to the switch model on each world. A frozen slow model alone cannot count as successful retention.

The **20k endpoint** is the pilot decision point. A split method is promising if its **combined weights** lead Ordinary on first-world +16 accuracy with no measured deficit on the new world and positive learning on the new world (a lead over the fixed switch model). Require this in at least one order. Report the two orders separately. Only expand qualifying methods to 120k new ticks in a follow-up using both orders and the original six-save paired rule. The five-save pilot averages are descriptive checks of when differences appeared. Two seeds are exploratory.

Before sharing results verify code, preserved optimizer states, saved components, score records and paired decisions independently. Report time, component changes, failures and paired videos. Archive outside Git in `exp_00190`.

## Follow-up ideas outside the pilot

A later timing test can compare constant transfer, faster transfer after improvements on incoming predictions, and a control with the same fractions shuffled within 1,000-update blocks. Score actual observations before learning from them. Compare the slow and combined predictor on the same real history. The reward-based version waits for a world with actions.

Separately, compare learning from just the latest window with one and seven replay draws. For a return-to-world test, measure recovery during relearning as well as zero-update retention. These comparisons would change the training stream and must remain separate from this weight test.
