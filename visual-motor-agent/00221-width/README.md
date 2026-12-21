# vm-00221 · How much space do crisp edges need?

**Complete · 2026-12-20.** Source `exp/vm-00221` · [Plan](../tasks/00236-visual-width.md) · [Training](../dev/width_train.py) · [Scoring](../dev/width_eval.py) · [Independent recount](../dev/width_check.py) · [Makefile](Makefile)

**32 values per location is the smallest option that met the quality target.** Each four-frame clip uses 2 KiB, half the 64-channel baseline. Mean error along edges rose 3.00% from the baseline. Doubling the baseline to 128 channels cut edge error 2.99%. The largest model had the lowest mean edge error. Disc edges still lost more than a third of their contrast.

[Video with enlarged details from the same inputs](/home/user/data/research/visual-motor-agent/exp_00221/videos/width.mp4)

## Where the space goes

The encoder converts four grayscale 64 × 64 frames into 16 spatial vectors. Each entry is float32. The original frames take 16 KiB in uint8. The table counts bytes in the code alone. All four encoders produce the same number of spatial tokens. Reducing channels does not reduce the number of attention positions. We did not test Transformer forecasting or runtime in this comparison.

| Channels | Values per clip | KiB | Raw / code | Encoder + decoder parameters | Mean edge RMSE | Above best (%) |
|---|---:|---:|---:|---:|---:|---:|
| 16 | 256 | 1 | 16× | 1,389,524 | 14.25 | 13.01 |
| 32 | 512 | 2 | 8× | 1,397,732 | 13.39 | 6.17 |
| 64 | 1024 | 4 | 4× | 1,414,148 | 13.00 | 3.08 |
| 128 | 2048 | 8 | 2× | 1,446,980 | 12.61 | 0.00 |

Our rule was to take the smallest representation passing all the original [vm-00219](../00219-print/README.md) reconstruction checks and within 10% of the best passing mean edge RMSE. All four passed the reconstruction checks. At 16 channels edge error was 13.01% above the best. At 32 it was 6.17% above the best. The encoders and decoders differ by only 57,456 parameters from the smallest to the largest. One training seed gives a first estimate of the tradeoff.

![Aligned examples and 16 by 16 crops from Breakout, Discs and printed Shakespeare](images/width.png)

The illustrations show frame 16 from each of the three training worlds, outside the vision training slice. The edge errors printed in the figure are for the individual full frames. The tables below use the complete evaluation samples.

## Which edges softened?

Each cell gives full-frame RMSE, edge RMSE and the percentage of original edge contrast recovered. Error is in grayscale levels from 0 to 255. Lower errors are better. Contrast closest to 100% preserves the strength of the original transitions.

| Channels | Breakout | Discs | Printed text |
|---|---:|---:|---:|
| 16 | 4.77 / 12.46 / 96.88% | 11.00 / 26.26 / 58.25% | 2.61 / 4.03 / 99.97% |
| 32 | 4.63 / 12.18 / 97.27% | 10.39 / 24.99 / 60.44% | 1.83 / 3.00 / 100.20% |
| 64 | 4.62 / 11.93 / 97.65% | 10.29 / 24.36 / 62.53% | 1.73 / 2.70 / 100.17% |
| 128 | 4.46 / 11.26 / 97.29% | 10.07 / 24.19 / 62.65% | 1.47 / 2.37 / 100.11% |

A reference edge is a horizontal or vertical pair of neighbors with a difference of at least 32 gray levels. Each pair contributes both endpoint errors, so corners can count multiple times. For contrast, orient the reconstructed difference in the original dark-to-light direction. Sum those differences and divide by the sum of the absolute original differences. Reversals subtract from the score and overshoot can push it above 100%. This checks the original edges. It can miss extra marks elsewhere, so we also report whole-frame error.

Each world contributes 1,024 clips. For Breakout and Discs we take the four **real** frames ending at +16 at each of 256 starts on each of the four open recordings. For text we take consecutive clips in the opening 4,096 training characters, outside the vision training slice. The edge counts are 898,798, 1,959,570 and 1,890,104 pairs respectively. The summary averages the three world-level edge RMSEs equally. The Breakout measure includes static court features. Its high contrast score does not imply that the moving ball alone is perfectly sharp.

## Are objects and letters still recognizable?

Rates are percentages. A visible object counts if localized within two pixels. The ball and food columns average four recording rates equally. The alphabet and passage columns count the exact newly printed character after reconstructing the true input clip, including whitespace. A clear hit also needs root mean squared error at most 20% of the ink-to-paper contrast. The four offsets used for characters give 4,160 balanced and 16,384 passage presentations.

| Channels | Ball | Food | Alphabet | Passage | Clear passage hits |
|---|---:|---:|---:|---:|---:|
| 16 | 99.70 | 99.71 | 99.50 | 99.97 | 99.80 |
| 32 | 100.00 | 99.90 | 99.54 | 99.95 | 99.74 |
| 64 | 99.60 | 100.00 | 99.42 | 99.96 | 99.64 |
| 128 | 100.00 | 99.90 | 98.82 | 99.79 | 99.24 |

The requirements were 90% object recovery per world, 95% for each character test and no false marks on blank paper. Even the 16-channel visual model preserved the object centers and letters. Character accuracy did not improve monotonically with channel count. A lower average pixel error does not guarantee a closer match on the particular cell being added.

### Do the smallest and largest versions read the same text?

After the main comparison the owner noticed little visual difference. A [paired recount](../dev/width_detail.py) on the same 16,384 passage presentations found 16,352 identical answers (99.80%). The two systems were both correct 16,348 times. On 31 presentations only the 16-channel system was correct and on one only the 128-channel system was correct. Both were wrong four times. The four alignments repeat the same 4,096 characters. These small differences do not establish which representation will forecast text better.

The final two columns below amplify the absolute difference from the original by four, clipping at white. They reveal softened strokes and boundaries in the same crops used in the main illustration.

![Same crops with amplified errors at 16 and 128 channels](images/detail.png)

## The original square example

![Enlarged crops from two square clips and the older visual system](images/squares.png)

The older [Dense model](../00207-composite/README.md) had learned on moving squares. The four new models trained only on Breakout, Discs and Text. We tested all five on 128 real square clips from recording 1001, assignment 3, ending at +16. This is a separate transfer test.

| Training and channels | Pixel RMSE | Edge RMSE | Contrast (%) |
|---|---:|---:|---:|
| Three worlds, 16 | 24.44 | 99.19 | 15.65 |
| Three worlds, 32 | 23.58 | 101.56 | 15.96 |
| Three worlds, 64 | 23.57 | 100.35 | 19.21 |
| Three worlds, 128 | 23.51 | 99.89 | 16.60 |
| Squares, 64 | 7.29 | 37.75 | 68.72 |

The old visual system preserved 68.72% of the square-edge contrast. None of the four new models reached 20%. Simply increasing the number of channels did little for unfamiliar squares. The two training recipes differ in several ways, including their data, so this cannot isolate why the old system does better. We still need a matched sweep trained on squares to answer how much extra capacity would sharpen that particular model.

## Would longer training help?

We revisited the existing 64-channel checkpoints after the owner asked about blur. This is a separate [follow-up](../dev/width_history.py). Using the same edge measurements at earlier checkpoints, we found that sharpness continued to improve at fixed width. The two series below have different training data, losses and update schedules. Read each series down its own column. The square model was trained jointly with a predictor and used windows of video. The shared visual model learned reconstruction on a mixture of four-frame clips.

| Updates to shared vision or ticks in square world | Mean edge RMSE, three worlds | Disc contrast (%) | Edge RMSE, square-trained model | Square contrast (%) |
|---|---:|---:|---:|---:|
| 10k | 19.03 | 47.57 | 61.17 | 37.81 |
| 20k | 15.61 | 58.07 | 49.46 | 52.92 |
| 30k | 13.89 | 60.86 | 44.07 | 62.19 |
| 40k | 13.00 | 62.53 | 41.48 | 64.03 |
| 50k | — | — | 39.94 | 66.00 |
| 60k | — | — | 37.75 | 68.72 |

The last 10k steps of shared visual training lowered mean edge error by 6.42%. The learning rate also dropped at 30k. The old square model's last 10k ticks lowered edge error by 5.48%. Neither curve establishes the benefit beyond the final save. Some blurring persists at every tested width and duration. The measurements do not isolate downsampling, the loss or the optimization budget as a unique cause.

## Does the soft outline obscure movement?

When the owner asked about sharp letters and blurry discs we revisited the 64-channel checkpoint at 40k. These follow-ups use the existing visual model, with no training. The [offline gallery](/home/user/data/research/visual-motor-agent/exp_00221/comparison.html) includes the enlarged examples and motion results.

### The same shades can produce very different edges

| Reference edge | Pairs | Contrast recovered (%) |
|---|---:|---:|
| Newly printed symbol | 222,256 | 100.33 |
| Already visible symbol | 1,667,848 | 100.15 |
| Checker pattern inside a disc | 939,891 | 92.77 |
| Checker pattern at the moving rim | 205,161 | 49.39 |
| Solid food disc against the background | 603,410 | 34.39 |
| Pairs involving a visible dot | 211,108 | 31.74 |

The [edge breakdown](../dev/width_split.py) uses the same pairs as the width table. At each Text edge the ink pixel determines the age. In Discs a visible dot at either endpoint takes priority. The remaining edges show a solid or checkered disc against plain background. The checker pattern is anchored to the screen. Its interior and moving rim have the same brightness step from 21 to 94, yet the contrast recovered differs by 43 points. Almost half of all Discs edges lie inside those checks. This explains how the whole scene can recover 62.53% when a solid food outline recovers just 34.39%.

Each of the 65 symbols repeats one 5 × 7 bitmap drawn at double scale in a fixed 16 × 16 cell. The brightness jump from 22 to 225 also makes each misplaced stroke expensive under the squared pixel loss. Food discs move continuously. The radius varies between discs and stays fixed along a track. Their curved edges fall in many positions relative to the 4 × 4 code grid, even though the simulator draws a hard edge. One plausible explanation is that when the four-frame code loses precise boundary locations, the decoder reduces squared error by spreading the transition across neighboring pixels. These observations cannot isolate the contributions of alignment, motion, contrast, data variety or the training objective.

### How much motion survives?

On each of 1,024 open histories from [vm-00220](../00220-pages/README.md) we took the final four real observations, ending at the last frame before the forecast. A [pixel tracker](../dev/width_motion.py) locates two solid discs in the first and last of these four frames. It uses a typical food radius, a brightness threshold, two separated peaks of circular correlation and local centroids. It connects the centers by minimum total squared travel on the wrapping screen. Simulator positions assign identities at the start for scoring only. We repeated the same measurement on the reconstructed frames. All 2,048 tracks count.

| Input | Median error in three-tick displacement (px) | Within 1 px | Within 2 px |
|---|---:|---:|---:|
| Assume no motion | 4.50 | 9 | 73 |
| Original frames | 0.12 | 2,004 | 2,046 |
| Reconstructed frames | 0.64 | 1,637 | 1,979 |

Most of the recent movement was readable, with appreciably less precision. We then [extended the measured motion](../dev/width_projection.py) from the last observed center for another 16 ticks at the same velocity. We used the true path only after prediction to separate tracks with constant increments over all 19 intervals. The table gives projected centers within two pixels of the simulator at +16 and the median miss.

| Tracks | Original frames | Median (px) | Reconstructed frames | Median (px) |
|---|---:|---:|---:|---:|
| All 2,048 | 526 (25.68%) | 12.96 | 93 (4.54%) | 15.00 |
| 452 with constant motion | 418 (92.48%) | 0.68 | 74 (16.37%) | 3.32 |
| 1,596 others | 108 (6.77%) | 18.05 | 19 (1.19%) | 20.53 |

Small errors in a three-tick movement estimate get multiplied by 16/3 when projected another 16 ticks. This simple check shows a way in which reconstruction errors can hurt prediction, even on straight tracks. It does not establish that blurry edges caused the learned model's errors. The Transformer reads 24 frames as codes, so it could use information the decoder omits. Its official test also scores rendered images with a different detector. An endpoint reconstruction with a true outline available to that detector is much easier than estimating movement from pixels alone.

## Reproduction

The four three-world models use seed 1 and the same 1,920,000 four-frame clip draws. Each of 40,000 AdamW steps takes 16 clips per world. The same weighted pixel loss emphasizes changes over time. The learning rate changes from 0.0003 to 0.0001 after step 30,000. The 64-channel reference uses the actual vm-00219 checkpoint. The new trainer reproduced its first 1,000 updates of all three losses exactly. The recorded losses and saved weights omit the per-step optimizer states. The learning rates are specified by the training source.

The [full measurements](/home/user/data/research/visual-motor-agent/exp_00221/width.json) include checkpoint digests and the following SHA-256 hashes of the training inputs, identical across widths.

| Input | SHA-256 |
|---|---|
| court | `ac2b22354af6834d264982e46d01315d630c93766dcfaa6f8500bc44a90c3c44` |
| discs | `3ec2dc53228419c39e7a5a12a7f3aed190cc28f76f736e81d02e684c9067886e` |
| text | `028f3173e7b9e9562077d1fcf6d6dadfb7152a5db3e8896eb126236e5aa7de62` |
| Clip starts | `585942ec6c089e6bd14252b9d91763c2cc8bbf02a99193c97cc71e2556429504` |

Use the three-world weights and corpus from vm-00219 and the archived inputs and references in the Makefile. Run the following commands from this directory with a fresh output folder.

```sh
export OUT="$(mktemp -d)"
make test prepare parity run score check media detail history
make split motion projection gallery
```

The CPU check rebuilds the measurements from the source frames and saved weights. It checks the sampling schedule and frame digests, verifies the initial loss with the supplied cache and compares the recorded interval means when logs are available. A separate [video check](/home/user/data/research/visual-motor-agent/exp_00221/src/check_video.py) matched individual frames and crops to the source data. Its [output](/home/user/data/research/visual-motor-agent/exp_00221/videos.log) is archived alongside the movie.

A clean export of `exp/vm-00221` matched the recorded source and configuration hashes, passed all 58 tests and repeated the complete training of the 16-, 32- and 128-channel models. All three new checkpoints and loss traces matched exactly. The original 64-channel model supplied the reference. The comparison table, edge breakdown, motion and projection checks, gallery, all three figures and video matched byte for byte.

## Next

Keep the 64-channel interface fixed in the ongoing prediction comparison. For a smaller predictor input, test 32 against 64 on the same held-out forecasts before adopting it. To target the remaining softness, compare spatial detail at equal total storage and include a matched square training set.
