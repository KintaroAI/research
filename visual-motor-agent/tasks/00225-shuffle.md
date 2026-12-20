# Task 00225 · Do the chosen expert pairs matter?

The owner approved shuffling expert assignments on frozen models after vm-00209. Plan before implementation, 2026-12-20. No training, tuning, new seeds for training, or final exam.

## Intervention

Use both existing seeds of Coop (primary), Persist and Fixed at 35k, 40k, 45k, 50k, 55k and 60k. Verify the three source archives. Use the same regular 128 starts on each open recording (1001 and 3001–3003) and each unseen combination (3, 4 and 5). Compare normal inference, shuffled pairs and removal of both expert branches. All runs keep their shared path. Compare normal predictions and 60k removal with the earlier archives.

Record the complete normal routing decisions as the model predicts 32 frames in four blocks. Use only the 24 observed images and then the normal model's own predictions for these decisions. Replay the same route schedule in a separate forecast, shuffling whole expert pairs among active locations within each clip and each four-frame grid. Keep the shuffled forecast's own latent history. Inactive tiles stay fixed. For Fixed, activity means a nonconstant pooled tile. For Persist and Coop, use their existing change criterion. Use a random cycle on the active locations, moving every location when at least two are available. Equal pairs may remain equal. Use four fixed draws with common random priorities across models, seeds and saves. Reuse each grid's assignment across all overlapping windows and duplicate the last history grid at the two future slots.

Require exact preservation of the pair multiset, per-expert workload and active width per clip and grid, including blank slots. Verify an identity replay and report the fraction of active positions actually receiving a different unordered pair. The extra reference pass and permutation overhead are experimental costs. Model work per shuffled forecast matches the normal predictor. The fixed schedule isolates the assignments and prevents future dispatch counts drifting with changed predictions. It may give the shuffled forecast information from the normal rollout. No future real pixels enter either path.

## Readings

Primary score is normal minus shuffled individual correct-shade accuracy within two pixels at +16. Average equally over recordings, unseen combinations, draws and the six saves. A practically useful assignment should beat shuffling by at least two percentage points in both training seeds. Compare with branch removal to distinguish a penalty for mismatching experts from a gain over the shared path. Report each seed and save, draw sensitivity, +8 and +32, joint forecasts, crossing and nearby cases, losses and gains on the same individual targets and the effective intervention. A small net change can conceal individual reversals. An effect of shuffling can reflect broken spatial and temporal coordination. It would not prove specialization by motion law.
