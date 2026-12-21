# vm-00222 · Does more visual training sharpen the image?

**Complete · 2026-12-20.** Source `exp/vm-00222` · [Plan](../tasks/00237-visual-duration.md) · [Training](../dev/duration_train.py) · [Measurements](../dev/duration_eval.py) · [Recount](../dev/duration_check.py) · [Makefile](Makefile)

**More training helped, and the solid discs still look soft.** From 40k to 80k updates, mean edge error fell 8.79% and every recognition check passed. The solid food outlines recovered only 36.96% of their original contrast at 80k, up 2.57 percentage points. That missed our five-point goal for those boundaries. The same four-frame tracker got more precise, but straight-line projections were still far less accurate than with the original images.

[Open the gallery](/home/user/data/research/visual-motor-agent/exp_00222/comparison.html) · [Watch the comparison](/home/user/data/research/visual-motor-agent/exp_00222/videos/duration.mp4) · [All scores](/home/user/data/research/visual-motor-agent/exp_00222/duration.json)

![The same frames and details before and after more training](images/duration.png)

## What changed?

We extended the same 64-channel encoder and decoder from [vm-00219](../00219-print/README.md) for another 40k updates. The [previous comparison](../00221-width/README.md) varied the number of channels. Here the model stays at 1,414,148 parameters. A four-frame clip still occupies 4 KiB as a 4 × 4 grid of 64 float32 values. The ongoing Transformer comparison keeps its original frozen vision.

We set two thresholds before running. First, lower mean edge error by at least 5% from 40k to 80k while passing the original object and character checks. Second, recover at least five more percentage points of contrast on solid food boundaries. Each step in the tables below belongs to the same seed and training history. The endpoint comparison uses 80k even if another save scores better.

## Which images got sharper?

Each world has 1,024 four-frame clips. Each cell gives the full-frame RMSE, edge RMSE and contrast recovered in percent. Errors use grayscale units from 0 to 255. Edge RMSE counts both endpoints of every horizontal or vertical pair in the original that differs by at least 32 levels. The mean column averages the three edge RMSEs equally.

| Updates | Breakout | Discs | Text | Mean edge RMSE |
|---|---:|---:|---:|---:|
| 40k | 4.62 / 11.93 / 97.65 | 10.29 / 24.36 / 62.53 | 1.73 / 2.70 / 100.17 | 13.00 |
| 50k | 4.46 / 11.28 / 98.04 | 10.10 / 24.12 / 62.26 | 1.63 / 2.56 / 100.15 | 12.65 |
| 60k | 4.31 / 10.84 / 98.24 | 9.89 / 23.77 / 63.33 | 1.56 / 2.44 / 100.06 | 12.35 |
| 70k | 4.20 / 10.33 / 98.47 | 9.78 / 23.47 / 63.78 | 1.49 / 2.33 / 100.29 | 12.05 |
| 80k | 4.07 / 9.99 / 98.29 | 9.63 / 23.32 / 64.01 | 1.44 / 2.26 / 99.96 | 11.86 |

Contrast is the signed strength of each reconstructed transition along the original edge, summed and divided by the original total. Values above 100% indicate overshoot. The checks inside a checkered disc stay aligned to the screen even when the boundary moves. A dot touching an edge takes priority. Newly printed and older symbols are counted separately by the age of the ink pixel.

| Updates | Food outline (%) | Inside checks | Checker rim | Dots | New ink | Older ink |
|---|---:|---:|---:|---:|---:|---:|
| 40k | 34.39 | 92.77 | 49.39 | 31.74 | 100.33 | 100.15 |
| 50k | 35.33 | 91.12 | 48.80 | 33.68 | 100.25 | 100.14 |
| 60k | 35.75 | 92.59 | 50.20 | 34.55 | 100.04 | 100.07 |
| 70k | 36.71 | 92.21 | 50.69 | 36.65 | 100.43 | 100.27 |
| 80k | 36.96 | 92.32 | 50.64 | 37.48 | 100.00 | 99.95 |

Edge error fell at every saved step in all three worlds. Relative to 40k, the final drop was 16.32% for Breakout, 4.29% for Discs and 16.08% for printed text. Absolute errors on letters were already small. The largest remaining error is in Discs. Of the 2.57 points gained on solid food boundaries, only about a quarter of a point came in the last 10k steps. That interval alone cannot establish a plateau.

## Can we still recognize objects and letters?

| Updates | Ball (%) | Food (%) | Alphabet (%) | Passage (%) | Clear passage hits (%) | False marks |
|---|---:|---:|---:|---:|---:|---:|
| 40k | 99.60 | 100.00 | 99.42 | 99.96 | 99.64 | 0 |
| 50k | 99.21 | 100.00 | 99.69 | 99.98 | 99.80 | 0 |
| 60k | 99.80 | 100.00 | 99.83 | 99.99 | 99.95 | 0 |
| 70k | 99.90 | 100.00 | 99.90 | 100.00 | 99.99 | 0 |
| 80k | 99.70 | 100.00 | 99.93 | 100.00 | 99.99 | 0 |

We require at least 90% of balls and food discs detected within two pixels and 95% of both balanced and passage characters matched, with no false marks on blank paper. Moving objects are measured in the final reconstructed frame of the real +13 to +16 clip, using the reference shape and background. The four open recordings have equal weight. Balanced symbols and the first 4,096 training-split characters are scored at four clip alignments. The passage falls outside the actual visual training slice. Clear hits also require cell RMSE within 20% of the ink-to-paper brightness difference. All inputs contain the correct frames.

## How precise is recent motion?

We reused the [pixel tracker](../dev/width_motion.py) on the final four observed frames of the 1,024 Discs histories. It finds both solid food discs from pixels in the first and last frames and matches them by shortest total squared travel on the wrapping screen. The true starting centers assign identities for scoring only. We measure the error of the resulting three-tick movement vector over all 2,048 tracks.

Then we [extrapolate](../dev/width_projection.py) from each last observed center for 16 more ticks at the measured velocity. The straight subset uses true positions only after prediction to identify tracks where all 19 movements stayed constant. The remaining tracks can include bounces. Error columns are medians in pixels. Hit columns count estimates within two pixels.

| Input | Motion error | Motion hits | +16 error | +16 hits | Straight error | Straight +16 hits |
|---|---:|---:|---:|---:|---:|---:|
| Original | 0.12 | 2046/2048 (99.90%) | 12.96 | 526/2048 (25.68%) | 0.68 | 418/452 (92.48%) |
| 40k | 0.64 | 1979/2048 (96.63%) | 15.00 | 93/2048 (4.54%) | 3.32 | 74/452 (16.37%) |
| 50k | 0.62 | 1982/2048 (96.78%) | 14.97 | 86/2048 (4.20%) | 3.24 | 69/452 (15.27%) |
| 60k | 0.58 | 1993/2048 (97.31%) | 14.83 | 119/2048 (5.81%) | 3.05 | 91/452 (20.13%) |
| 70k | 0.60 | 1991/2048 (97.22%) | 14.99 | 97/2048 (4.74%) | 3.14 | 76/452 (16.81%) |
| 80k | 0.56 | 1995/2048 (97.41%) | 14.76 | 122/2048 (5.96%) | 3.04 | 94/452 (20.80%) |

With constant motion, the projected center was within two pixels 94 times at 80k and 74 times at 40k, compared with 418 on the original images. The improvement fluctuated between saves. Measuring a displacement more precisely helps a straight-line estimate, while bounces also affect scores on the full sample. These counts test one tracker on decoded pixels. They do not tell us how a Transformer would use the six encoded clips it observes or whether retraining with this visual system would improve forecasting.

## Reproduction

The original training saved weights and loss traces without the AdamW moments. We replayed it from the same initialization, matching the 10k, 20k, 30k and 40k parameters and all three loss traces exactly. The optimizer continued without a reset at 40k. Its rate was 0.0003 for 30k updates and 0.0001 thereafter, without weight decay. Each update still draws 16 clips per world and uses the same weighted squared error. Extending the original draw sequence gives 3,840,000 clips in all, sampled with replacement from the original three 32k-frame tapes. The 80k checkpoint includes a separate file with the optimizer state.

Use the vm-00219 visual artifacts and corpus, vm-00221 measurements including the follow-up files, vm-00196 tapes and vm-00186 exam references. Run from this directory with a new output folder.

```sh
export OUT="$(mktemp -d)"
make test prepare parity train score check media
```

The CPU recount compares the 40k results with the archived measurements, reconstructs the five checkpoints, independently locates solid discs and recomputes all scores. The browser check used desktop and phone widths. A separate [video check](/home/user/data/research/visual-motor-agent/exp_00222/src/check_video.py) compared all 576 frames to their source reconstructions.

## Default for new three-world runs

Use the frozen 80k pair with `from shared_vision import load` and `codec = load()` from `dev`. [The loader](../dev/shared_vision.py) checks the archived file and preserves the random state used to initialize new predictors. Keep each existing predictor paired with the vision weights it trained on. Further sharpness work is deferred in the [research plan](../ARCHITECTURE.md#shared-vision-for-new-three-world-experiments-2026-12-20).

A clean export of `exp/vm-00222` matched the recorded source and configuration hashes, passed all 79 tests and repeated all 80k training steps. All five checkpoints, loss traces and final AdamW state matched exactly. The comparison table, gallery, figure and video matched byte for byte.

## Next · deferred

When visual training resumes, test a small extra penalty on mismatches between neighboring pixel differences. Apply it to all three worlds and compare with this exact continuation from 40k at the same training budget. Count both contrast and edge error, since a brighter outline can also overshoot. Keep the motion test so that a cosmetic change alone cannot settle the choice.

The [frozen versus live vision plan](../ARCHITECTURE.md#deferred-test-of-forgetting-with-frozen-and-live-vision-2026-12-20) separately tests whether continued changes to the encoder and decoder contribute to catastrophic forgetting.
