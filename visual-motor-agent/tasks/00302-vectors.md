# Task 00302 · How little private storage can a new rule use?

The routing experiments keep complete independent copies. Test a much smaller context-dependent change using the same six-layer predictor, one shared frozen set of 2,699,200 weights, and an alternative value for a fixed subset. The aim is to preserve two choices for the selector in [vm-00279](../00279-suffix/README.md) without storing two complete predictors.

## One variable

Start from vm-00241 at 960k, shared frozen vm-00222 vision and the original optimizer clock. Keep a frozen view of the original. During one 96k visit to D, teach an alternative view using the identical 192 episodes as vm-00250 Standard. Update one fixed subset with inherited AdamW moments, the ordinary 0.00003 learning rate, one update per newly complete window and no replay. The model is never told which rule it sees. The experiment assigns every update to the alternative during this new visit. This tests storage and acquisition only. It does not discover which episodes need a new view.

- Full can update all parameters. Match vm-00250 Standard on every common checkpoint and training loss.
- Vectors can update only one-dimensional parameters, including biases, normalization scales and the blank vector. That is 15,808 of 2,699,200 weights. Matrix weights and position embeddings are shared.
- Random can update 15,808 entries anywhere, drawn without replacement once with seed 302. Count the cost of identifying that set.

Use the original comparison of latent and pixel prediction errors on observed frames 17–24 from frames 1–16 to select a view for forecasting. Break ties to the original. Score each view in isolation too. Keep the open histories with original timing, 128 paired boards at seven ages, four Discs recordings, joint conflicts and individual letters at +7 and food and poison at +8. Never open the closed exam. Record 0, 500, 3k, 6k, 12k, 24k, 48k and 96k. No early stop for weak learning given the small number of trainable values. Stop for bad clocks, mutation of the shared part, broken controls, invalid scores or nonfinite updates.

## Decision

A small view must achieve 60% joint, 80% D and 45% food simultaneously at 24k, 48k and 96k, and finish within ten points of Full on joint conflicts. Require ten points over the other small view at 96k to favor a specific placement. If neither passes, separate acquisition error from incorrect selection by looking at forced D. Check at least one update against a separate calculation and verify all masks and reconstructed views. Report private weight and optimizer storage apart from temporary execution buffers, and the cost of two comparisons plus deployment. No conclusion about online specialization or retention after more changes without a follow-up.
