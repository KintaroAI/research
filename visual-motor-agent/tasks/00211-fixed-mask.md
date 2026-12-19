# Task 00211 · Can two fixed learning masks protect a shared predictor?

**Approved for vm-00197 · 2026-12-18.** The owner confirmed that the mask limits learning only. Give each world permission to update a different random half of the same model. Both worlds use every weight on every forward pass. Can the model still predict one world after learning the other, while continuing to learn both?

## Three paired conditions

Use [vm-00193](../00193-cadence/README.md)'s Short schedule. It left room to improve retention while the live model could still predict each world immediately after training on it. Alternate every 2,000 ticks for 240,000 ticks. Seed 1 starts in Breakout and seed 2 in Discs. Reuse the same initialization, frames, replay draws and update order within each seed.

| Condition | Which scalars can change on a valid update? |
|---|---|
| Ordinary | All scalars. Reuse the two archived Short Live runs after checking model, initialization, stream, replay and schedule hashes. |
| Split | A in Breakout, B in Discs. The training loop selects the mask from the current world. |
| Alternating | A on odd optimizer steps, B on even steps, counting from 1 across the entire run. Each half learns both worlds. |

Run Split as vm-00197. Run Alternating separately in parallel as [vm-00198](00213-alternating-mask.md), with independent models, optimizers, processes and output folders. The two masked conditions require four new runs. Alternating matches Split in trainable scalars per update, total capacity and updates per scalar. Each half receives 59,985 updates from one world and 59,984 from the other. It changes masks more often, so a difference could also reflect switch frequency. Neither condition needs a world label, mask or selector at inference. Changes to either half can still affect both predictions.

## Fixed partition and optimizer

Flatten all 4,113,348 trainable scalars of [Eight](../dev/latent_wm.py) in `named_parameters()` order, including biases and normalization parameters. Use a separate `np.random.default_rng(211)` to permute the indices once. Assign the first 2,056,674 to A and the complement to B. Share this exact partition across both seeds and both masked conditions. Save the ordered names, shapes, mask bits and SHA-256 digest. Never redraw it.

Use the [cadence training objective](../dev/cadence.py) from scratch, AdamW at 0.0003, zero weight decay, no slow copies or reward modulation. Each world pauses during the other. After its first 31 frames, use its newest 32-frame window plus seven uniform draws from its observed windows on each tick. There are 239,938 updates and 119,969 per half in both masked conditions.

Compute full gradients. Gather the active coordinates, step AdamW on that half alone and scatter the result back. Keep first and second moments and a bias-correction clock per half. Inactive weights, moments and clock must stay bitwise unchanged. Zeroing gradients alone would let old momentum move them.

Before training, verify disjointness, coverage, exact counts and identical dense predictions at initialization. Compare several updates across switches and a checkpoint reload with an independent reference, including a return to a half with nonzero momentum. Test the all-active path against Ordinary. Check the update log, inactive state and mask digest at block boundaries.

## Decision before running

Score both worlds at 158k and 160k, 198k and 200k, 238k and 240k. Group by world trained last. Use [vm-00193's scorer](../dev/cadence_eval.py), all 256 starts on each of 1001 and 3001–3003, with 2001 closed. Measure fully visible active balls and food within two pixels at +16, counting missed detections as failures.

- **Retention** measures balls after Discs and food after Breakout.
- **Recent learning** measures balls after Breakout and food after Discs.

Average the three cycles equally per seed and recording. A lead requires at least three percentage points on both seeds in at least three common recordings. Reverse for a deficit. Otherwise call the comparison unresolved.

Pursue the idea if Split leads both controls on the same retention measure and shows no detected deficit against either control on any of the four measures. Report separately whether both retention measures pass. Show per-seed and per-cycle scores, leave each cycle out in turn, and check +8, +32, missed detections and the alternate food centre. Fix examples to vm-00193's seed 1 starts on recording 1001. Do not select runs on interim scores.

This pilot tests one random partition with starting order tied to seed. An unresolved gap cannot establish equal ability. If promising, first check another partition and reversed orders, then test whether past prediction errors can select which half learns without a hardcoded world switch.
