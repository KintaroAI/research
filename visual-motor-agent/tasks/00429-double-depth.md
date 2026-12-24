# Task 00429 · Does doubling a trained Transformer delay forgetting?

Start with the saved [vm-00411 Ordinary](../00411-cursor-squares/README.md) Transformer and Adam state at 100,000 cursor demonstrations. It clicked all 180 held targets with the five command squares. Keep the board, simulator, 24-frame history, eight-frame prediction, learning rate 0.00003, loss, frozen vision, data order and dense learning unchanged. Compare its original continuation with a single grown continuation.

## Intervention

Append six pre-normalization residual Transformer blocks before the final normalization. Keep residual width 192 and four attention heads. Use two new blocks with 800 hidden feedforward units and linear biases, then four with 776 and no linear biases. All have affine layer normalization. These sizes add exactly 2,699,200 trainable parameters including the difference due to the original model's input and output layers. Total 5,398,400. No padding parameters. Initialize the new blocks on CPU with seed 42901 and zero the two residual exits of each. Keep each old parameter, moment and clock by name. New weights start with zero Adam moments and zero elapsed steps.

Require identical starting forecasts and cursor behavior. Verify the old coordinates against the original after one update and verify that the new exits learn. Continue every step on the original 100k Discs and 100k Breakout stream with the same 31 carried frames at switches, no training replay or world labels. Use the original unscaled checkpoints, replaying the deterministic initial 500 updates of their training from the taught state to fill gaps in the early curve. Require exact agreement at shared checkpoints. Use one sequence per model and the open probes only.

## Decision

Test at 0, 1, 2, 4, 8, 12, 16, 20, 24, 28, 32, 64, 128, 256, 500, 10k, 100k and 200k updates away. Primary measure is the first sampled drop below 80% first-target clicks within 12 actions on the same 180 held starts. Report intervals between checks and later rebounds. Also compare first drops below 50%, average first-click retention through 500 updates using trapezoidal interpolation, paired changes, first moves, two-target success and final retention. Call growth promising for delaying forgetting only with a later first drop below 80% and higher early average. Check learning on the open motion probes at teaching, after Discs and after Breakout, including ball accuracy relative to the unchanged model, copying and the pre-Breakout score. Do not attribute a delay to useful retention if new learning fails.

This tests one depth expansion recipe with equal training data and updates. It does not match compute or the size of changes to outputs. Independently check training boundaries, predictions and scoring. Deliver an offline viewer and video. Review the result and reproduce the frozen assessments from the source tag before publication.
