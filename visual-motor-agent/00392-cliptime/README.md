# vm-00392 · One future frame per grid improved letter prediction

**Complete · 2026-12-22.** Source `exp/vm-00392` · [Plan](../tasks/00407-cliptime.md) · [Model](../dev/cliptime.py) · [Forecasts](../dev/cliptime_eval.py) · [Scoring](../dev/cliptime_scores.py) · [Images](../dev/cliptime_media.py) · [Makefile](Makefile)

**One frame per grid raised +7 letter accuracy from 86.28% to 95.36%.** Where the original four-frame group had to contain two different boards, it raised the score from 67.99% to 89.19%. Both smaller formats beat the four-frame reference on these cases at every late checkpoint. Only the one-frame version also improved the fraction of completely correct boards.

[Compare real forecasts and reconstructions](/home/user/data/research/visual-motor-agent/exp_00392/comparison.html) on the same letter boards at different points in the seven-tick cycle.

[Watch the forecasts](/home/user/data/research/visual-motor-agent/exp_00392/videos/forecast.mp4) · [Detailed results](/home/user/data/research/visual-motor-agent/exp_00392/summary.json)

![Letter accuracy by observation, with direct reconstructions and forecasts at different output group sizes](images/accuracy.png)

## The timing puzzle

In [vm-00391](../00391-tencontest/README.md), T4 saw each board for seven ticks before all 16 letters shifted one place right. Each row below uses the same 128 current boards and the same shifted answers at +7. The observation number counts how many frames of the current board are in the 24-frame history. Column 1 starts just as the board changes. Column 7 ends one tick before the next change.

| T4 before continued training | 1 | 2 | 3 | 4 | 5 | 6 | 7 | All |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 8.20 | 68.46 | 98.44 | 99.46 | 99.41 | 99.41 | 53.42 | 75.26 |

The pattern suggests an output timing problem. Each four-frame group shares a 4 × 4 grid of 64-channel vectors. The original grid for +5 through +8 contains a change on observations 1, 2 and 7. We call these **boundary views** and keep the definition fixed across treatments. Views 3–6 are steady. There are 6,144 boundary and 8,192 steady letter positions per check.

## Can vision alone preserve the answer?

Give the encoder the **true future** and decode it immediately. There is no prediction here. This measures the visual representation under each packing rule.

| Frames per grid | 1 | 2 | 3 | 4 | 5 | 6 | 7 | All |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 27.93 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 99.07 | 89.57 |
| 2 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 35.01 | 90.72 |
| 1 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |

On view 1 the four-frame output contains the old board twice and the new one twice. Just 27.93% of +7 letters survive the round trip. Using two frames protects view 1, but at view 7 the +7 and +8 frames differ. Packing those two together drops the reconstruction score to 35.01% on that view. With one frame per grid every +7 letter survives. This is a diagnostic, not a strict ceiling. A predictor can emit codes different from the ones the encoder would produce.

## Can the Transformer use the extra time positions?

We continued the same T4 checkpoint on the same 24,000 fresh A ticks for each output format. The score is the mean over 9k, 12k, 15k, 18k, 21k and 24k. Each forecast is a single joint pass over the next eight frames. At +7 the mean exact letter percentages by view were

| Frames per grid | 1 | 2 | 3 | 4 | 5 | 6 | 7 | All |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 10.51 | 94.18 | 100.00 | 100.00 | 100.00 | 100.00 | 99.27 | 86.28 |
| 2 | 84.06 | 97.41 | 99.99 | 100.00 | 100.00 | 100.00 | 60.00 | 91.64 |
| 1 | 72.98 | 94.61 | 99.96 | 100.00 | 100.00 | 100.00 | 99.98 | 95.36 |

| Frames per grid | Boundary | Steady | All | Whole boards | Clear hits | Pixel MAE | Boundary gain | Wins of 6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 67.99 | 100.00 | 86.28 | 75.50 | 84.37 | 8.75 | — | — |
| 2 | 80.49 | 100.00 | 91.64 | 68.04 | 88.65 | 6.43 | +12.50 | 6 |
| 1 | 89.19 | 99.99 | 95.36 | 77.36 | 94.83 | 4.22 | +21.20 | 6 |

Whole boards require all 16 letters correct. Clear hits require both the correct glyph and cell RMSE at most 20% of the ink-to-paper brightness difference. MAE is the mean absolute pixel error in gray levels out of 255. Gains are percentage points over four. Both alternatives met the planned requirement of at least five points on boundary views, at least four wins, and at most two points lost on steady views.

The two-frame version fixes much of the first-view problem but moves errors to the seventh view, which falls to 60.00%. It reads more letters than four while producing fewer perfect boards. One frame is the strongest overall compromise in this test. It still has difficulty on the first view, even though the true image passes through vision perfectly.

### Checkpoints

| Ticks | Boundary 4 | Boundary 2 | Boundary 1 | All 4 | All 2 | All 1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 43.36 | 42.22 | 41.08 | 75.26 | 75.05 | 74.20 |
| 500 | 67.19 | 68.62 | 70.33 | 85.89 | 86.14 | 86.34 |
| 3,000 | 63.90 | 75.29 | 76.07 | 84.53 | 89.40 | 89.70 |
| 6,000 | 65.87 | 74.02 | 81.01 | 85.37 | 88.86 | 91.85 |
| 9,000 | 67.01 | 75.90 | 84.98 | 85.86 | 89.67 | 93.56 |
| 12,000 | 67.56 | 80.49 | 87.08 | 86.10 | 91.63 | 94.45 |
| 15,000 | 67.14 | 77.13 | 87.22 | 85.92 | 90.20 | 94.50 |
| 18,000 | 68.16 | 81.40 | 90.28 | 86.36 | 92.03 | 95.84 |
| 21,000 | 67.38 | 85.04 | 92.68 | 86.02 | 93.59 | 96.86 |
| 24,000 | 70.67 | 82.99 | 92.92 | 87.43 | 92.71 | 96.97 |

At tick zero only the four-frame arm uses the original layout. The other two inherit T4 with expanded future positions. Their initial scores reflect that conversion. The one-frame mean across late checkpoints is 95.36%, compared with 96.97% at 24k alone.

### Where the differences came from

| Frames per grid | Boundary fixed | Boundary lost | Steady fixed | Steady lost | All fixed | All lost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 9,671 | 5,062 | 0 | 1 | 9,671 | 5,063 |
| 1 | 8,364 | 547 | 0 | 5 | 8,364 | 552 |

These counts pair each letter and save with the four-frame version. They repeat the same test boards six times. Boundary accuracy by open recording, in percent, was

| Frames per grid | 1001 | 3001 | 3002 | 3003 |
| --- | ---: | ---: | ---: | ---: |
| 4 | 67.15 | 68.28 | 67.99 | 68.52 |
| 2 | 80.13 | 81.12 | 80.41 | 80.30 |
| 1 | 89.10 | 89.20 | 89.72 | 88.75 |

Here is mean letter accuracy for all eight horizons, using all seven views.

| Frames per grid | +1 | +2 | +3 | +4 | +5 | +6 | +7 | +8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 81.00 | 93.40 | 87.54 | 79.55 | 80.87 | 92.39 | 86.28 | 76.10 |
| 2 | 94.59 | 90.63 | 94.35 | 90.97 | 93.55 | 90.04 | 91.64 | 84.70 |
| 1 | 99.99 | 99.96 | 99.97 | 99.97 | 99.95 | 99.07 | 95.36 | 84.88 |

The one-frame version improved the mean at every horizon. Two frames lost ground at +2 and +6. Later forecasts remain difficult. At +8 the one-frame score is 84.88%.

## Intervention and cost

Each model had six observed grids computed from the same 24 frames. The shared [vm-00222](../00222-duration/README.md) encoder and decoder were frozen. The original two output grids each represented four real time steps. For two frames per grid we presented each target pair to the visual system as `a a b b`. For one, each time step filled all four channels. The training objective was mean squared latent error plus mean squared pixel error on these expanded targets. We averaged repeated decoder channels **before** rounding, then scored the same eight real times. Forecasts never use future truth.

| Frames per grid | Future grids | Future tokens | Total tokens | Predictor parameters | Output KiB¹ |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4 | 2 | 32 | 128 | 2,699,200 | 8 |
| 2 | 4 | 64 | 160 | 2,699,584 | 16 |
| 1 | 8 | 128 | 224 | 2,700,352 | 32 |

¹ Eight-frame future vector storage in float32, excluding other activations. One frame per grid costs four times the output representation. The three runs took about 39, 54 and 72 seconds of training on a 4090, including checkpoint writes, without a dedicated timing benchmark. We copied the two future position embeddings for the finer layouts, with small centered offsets along their difference to break ties. All other predictor parameters started identically. The full predictor learned, including its input positions.

Each arm used a new AdamW state at 0.00003 without decay. We used every legal sliding 24+8 window on boards 20000–20047 once, giving 48 × 469 = 22,512 updates per arm. The 31 opening ticks per board had no update. The boards are disjoint from the original run and open boards even up to rotation. There was no replay, routing, additional refinement or closed exam.

## Limitations and verification

This test isolates a change on the output side. It changes the number of tokens, positional embeddings, target packing and averaging together. We cannot attribute all gains to any one of them. The first-view deficit may involve the input history, prior learning or the predictor. Continuing only on letters gives no evidence of motion quality or retention after another world. This is one starting model and one sequence.

We checked the initial embedding layout, identical frame hashes, frozen vision and parameter counts, and compared the first 24 optimizer updates of each format with ordinary AdamW. The original T4 reproduced every archived +7 forecast at initialization. Two independent glyph readers agreed on the stored images at all eight horizons. Two reviewers recounted the results from the recorded data.

From this directory with the project environments and archives for vm-00222 and vm-00391, run

```sh
export OUT="$(mktemp -d)"
make test run CARD=1
```

The original training used CARD=1 (4090) and evaluation EVAL_CARD=0 (3090) in PCI bus order. The `g4`, `g2` and `g1` folders contain the ten snapshots per model, final optimizer moments, losses, predictions and visual controls. The summary includes every score by view and horizon.

A clean export of `exp/vm-00392` matched the source manifest and passed 9 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Test the one-frame output on Discs and Breakout, keeping the same observed history. Compare object detection, misses and cost against four-frame outputs before changing the shared vision model. A separate control could give the four-frame predictor extra internal tokens to test whether extra computation explains the gain.
