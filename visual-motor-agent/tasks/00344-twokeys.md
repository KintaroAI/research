# Task 00344 · Can two visual centers train one familiar slot?

[The return stream](../00327-return/README.md) revealed that the joint A and Discs center admitted no pure motion examples. It still gave the correct visual readout. Use the same three sets of weights as [the buffered experiment](../00328-buffer/README.md), keeping two separate signatures for the familiar slot.

## One change

Keep the two familiar key sums separate when their predictors merge. For this controlled test reconstruct these sums from the vm-00317 handoff. Verify that their sum, high flags and counts match the familiar center used by Three and that neither had any writes during E. Retain the two other keys. Store the four sums as float32 instead of three float64 sums. This keeps total routing bytes below the earlier budget. Check individual decisions against the original four-key reader to measure any rounding effects.

Use one center per proposal. A switch between centers breaks the 32-proposal wait, even when both centers have the same destination. Map the resulting update into the same three private vectors. The shared survivor learns both familiar modes. Reuse the 32-update confirmation rule, frozen shared matrices and vision, AdamW rate 0.00030, vm-00327 recording and all previous score definitions. No supplied switches, world labels or replay during training.

## Decisions

Score at 0, 500, 1k, 2k, 3k and 6k. Continue to 12k, 24k and every 4k to 48k if at 6k both D and E reach 80%, paired A+D reaches 60% and food reaches 45%. Require all four floors at every late reading. Also require both familiar modes to receive at least one confirmed update per full visit, judge motion against the single-center and four-slot controls, and report declines over two points. A separate question is how accurate predictions are while a different world is actively training. Do not treat a 48k endpoint as the entire trajectory. Verify compact representation, proposals, updates, rollbacks, clocks, and forecasts. Keep the closed exam sealed.
