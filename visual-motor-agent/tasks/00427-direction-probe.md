# Task 00427 · Can a linear classifier still read the next direction when cursor play fails?

Use only frozen vm-00411 square checkpoints and their original open cursor tests. Extract intermediate activations and fit small supervised diagnostics separately. No new Transformer training, no updates to vision, no controller, no training replay and no closed exam. This is a first-move test. It cannot establish that a model can navigate, click or use a feature on its own.

## Inputs and labels

Use the original 180 held-out ordered pairs of different cursor and target cells. Each starts with 24 identical unmarked 64 × 64 frames. Use the horizontal-first teacher to label Up, Down, Left or Right. All pairs require movement. Count native clicks and ties as errors. Fit on 57 different eligible pairs per direction using a single permutation per class in UDLR order from seed 42701, drawn from the sorted vm-00411 demonstration-eligible pairs. No test pair enters fitting, scaling or model selection. Check that training pairs were exposed and no test pair appeared during cursor practice. Order the held-out rows first to preserve vm-00411 batch boundaries. Use the same 228 fitting inputs, labels and 180 tests at every checkpoint.

Sample Ordinary, Lower LR, Random 10% and Random 30% at 0 (P1), 6k, 100k, then after 8, 16, 32, 500, 10k, 100k and 200k updates away, then 500, 2k, 6k and 12k return demonstrations. Sample the Fresh history branch at 100k and +8, +16, +32 and +500. The primary absence checkpoint is 300k total, after 100k each of Discs and Breakout. Compare first-move measurements with the actual held-out first-click scores in vm-00411.

## Probes

Capture the four top-row tokens of the first forecast grid after each of the six Transformer blocks, before output normalization. These 768 numbers span the area above the board occupied by commands. The prespecified primary readout is the last block, L6. Also inspect the final normalized tokens, the last complete frozen visual code and the five mean forecast square intensities. Include the unchanged native decision. Reproduce the first forecast command patches for the held-out boards exactly.

Fit four-output linear ridge classifiers to one-hot directions using only centered fitting features with an unpenalized intercept. Fix the penalty to 0.001 times the total centered feature energy (one if zero). Use the first maximum on exact ties. Include 32 permutations of the fitting labels with seed 42702 shared across comparisons. Use the argmax of four predictions for each held-out board.

- **Locked** uses the exact weights and intercept from 100k, even at P1. No fitting on later states or recentering.
- **Refit** trains a new reader at each snapshot. This uses labeled examples and can learn from the board representation even if a prior strategy has disappeared.

## Decision and reporting

Score macro recall across the four directions, giving each 25% weight. Also report exact counts, moves reducing distance, class confusions and native game performance. Report continuous differences even when a cutoff fails. At 300k call the original readout still useful only if its L6 balanced score reaches 80%, stays within ten percentage points of its taught score or better, and beats the same locked reader on P1 by at least ten points. Separately flag a refittable advantage if L6 exceeds both refitted P1 L6 and vision alone by at least ten points and beats its maximum shuffled-label score. These practical cutoffs are descriptive. A failed probe does not establish erasure. A successful one is a result about this feature and classifier, not evidence of a causal direction circuit.

Independently reconstruct features, compare with archived input and command data, verify fitted coefficients, scores, controls and frozen status. Use one sequence per setting. Prepare an offline viewer, chart and video. Review, document, commit, tag, reproduce from a clean export and push.
