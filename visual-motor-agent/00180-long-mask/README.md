# vm-00180 · Long training with and without masking

**Complete, pending tag · 2026-12-16.** Source pending · [Task 00194](../tasks/00194-long-mask.md) · [Makefile](Makefile)

**Masking raised late +32 ball accuracy from 66.8% to 72.7%. The lead disappeared when we omitted 160k. The +32 food and both +16 comparisons were unresolved.** At 240k alone the ball gap had narrowed to 2.4 percentage points. At +100 the disc forecasts looked different from one another but matched the wrong scene about as often as the right one.

![Position within two pixels at +32 across training on Discs and Breakout. The vertical scales differ.](images/reach.png)

## Question and method

In the [60k studies](../00177-court-regularization/README.md), hiding observed tokens during training improved clean +16 forecasts on both worlds. Would the advantage persist at four times the training budget? If masking mainly speeds up learning, the baseline should narrow the gap.

We trained eight fresh models for 240k ticks each, two seeds for each of two methods in each world. [Eight](../dev/latent_wm.py) encodes 24 frames into six 4 × 4 grids of 64 channels, one grid per four frames. A six-layer transformer predicts the next two grids jointly, eight frames per call. [Mask](../dev/regular_wm.py) independently zeros each of the 96 observed tokens with probability 1/16 in the predictor input and its residual path during training. Reconstruction, targets and inference stay clean. Each training pair saw identical world streams. We saved every 10k ticks and scored every second save.

Only grey 64 × 64 frames reach the model. The scripted court and the renewing disc world run separately. The exam starts with real observations. Thereafter the predictor uses its own latent grids without further observations, actions or online updates. The decoder renders the forecast deterministically.

We score 256 fixed starts in each of four open recordings (1001, 3001, 3002 and 3003) per world. The final exam, 2001, stays closed. Each start has two food targets. Only whole active balls at the forecast tick qualify. A hit requires detection within two pixels. A missing detection counts as a miss.

The primary comparison is at +32 and the secondary one at +16. Average the six scored saves from 140k through 240k at 20k intervals for each seed and recording. A lead requires at least three percentage points in the same direction on both seeds in at least three common recordings, using unrounded scores. Reverse for a deficit. Otherwise the result is unresolved. Each recording and seed has equal weight in the summary. Stable counts how many of six paired checkpoint omissions keep the original decision. Two seeds give an exploratory comparison.

## Results

At +32 on the court, Mask led in all four recordings by the paired rule. The advantage was largest early in the comparison period. Leaving out 160k reduced the number of qualifying recordings to two, even though the mean gaps remained positive. Dropping any other save preserved the decision. At 240k alone Mask led by 3.00 and 1.80 points rounded. The first gap was just below 3 before rounding.

At +16 the ball gap narrowed from 10.74 points at 60k to 0.89 at 240k. This pattern fits a head start. On Discs the two curves were already close by the first 60k checkpoint comparison. These individual saves and the earlier six-save experiments cover different training intervals.

### Position accuracy over the final six saves (%)

| World | Model | +8 | +16 | +32 | +64 | +100 |
|---|---|---|---|---|---|---|
| Discs | Eight | 78.93 | 38.80 | 6.48 | 0.65 | 0.58 |
| Discs | Mask | 79.31 | 39.11 | 6.79 | 0.70 | 0.51 |
| Breakout | Eight | 94.54 | 89.73 | 66.78 | 28.75 | 13.11 |
| Breakout | Mask | 94.97 | 91.71 | 72.71 | 32.77 | 15.08 |

### Paired differences in percentage points

| World | Comparison | Tick | Seed 1 | Seed 2 | Decision | Stable |
|---|---|---|---|---|---|---|
| Discs | Mask minus Eight | +16 | -0.81 | +1.43 | unresolved | 6/6 |
| Discs | Mask minus Eight | +32 | -0.13 | +0.75 | unresolved | 6/6 |
| Breakout | Mask minus Eight | +16 | +1.82 | +2.14 | unresolved | 6/6 |
| Breakout | Mask minus Eight | +32 | +5.50 | +6.35 | ahead | 5/6 |

### Position at individual checkpoints (%)

| World | Model | 60k +16 | 60k +32 | 120k +16 | 120k +32 | 240k +16 | 240k +32 |
|---|---|---|---|---|---|---|---|
| Discs | Eight | 26.51 | 3.69 | 33.69 | 5.74 | 42.04 | 6.67 |
| Discs | Mask | 27.20 | 4.10 | 34.99 | 5.98 | 41.89 | 7.47 |
| Breakout | Eight | 66.64 | 39.25 | 83.61 | 52.20 | 91.58 | 73.19 |
| Breakout | Mask | 77.37 | 43.18 | 86.83 | 55.68 | 92.47 | 75.59 |

### Position at +32 by seed (%)

| World | Model | Seed | 140k | 160k | 180k | 200k | 220k | 240k |
|---|---|---|---|---|---|---|---|---|
| Discs | Eight | 1 | 5.86 | 6.79 | 6.79 | 7.32 | 7.57 | 6.74 |
| Discs | Eight | 2 | 5.62 | 5.52 | 5.76 | 6.93 | 6.30 | 6.59 |
| Discs | Mask | 1 | 5.96 | 6.10 | 6.69 | 7.42 | 7.32 | 6.79 |
| Discs | Mask | 2 | 5.62 | 6.45 | 6.79 | 7.37 | 6.84 | 8.15 |
| Breakout | Eight | 1 | 60.30 | 55.60 | 71.05 | 76.84 | 72.36 | 71.26 |
| Breakout | Eight | 2 | 53.42 | 64.48 | 57.10 | 73.24 | 70.64 | 75.13 |
| Breakout | Mask | 1 | 72.83 | 71.66 | 72.46 | 75.15 | 74.04 | 74.26 |
| Breakout | Mask | 2 | 74.52 | 69.76 | 57.80 | 75.62 | 77.51 | 76.93 |

### Controls at +32

| World | Model | Missing (%) | Still (%) | Line (%) | RMSE | Still RMSE |
|---|---|---|---|---|---|---|
| Discs | Eight | 29.85 | 0.85 | 4.54 | 32.20 | 38.99 |
| Discs | Mask | 28.00 | 0.91 | 4.54 | 32.20 | 38.96 |
| Breakout | Eight | 9.33 | 0.48 | 0.21 | 9.44 | 20.05 |
| Breakout | Mask | 8.83 | 0.51 | 0.21 | 9.10 | 20.06 |

### Disc checks at +32

| Model | Centre (%) | Small (%) | Large (%) | Straight (%) | Turns (%) | Poison (%) | Area ratio |
|---|---|---|---|---|---|---|---|
| Eight | 6.40 | 6.53 | 6.40 | 23.77 | 4.88 | 16.11 | 0.99 |
| Mask | 6.72 | 7.03 | 6.42 | 26.70 | 4.97 | 16.85 | 0.99 |

Missing is the share with no detection. Still repeats each model's own reconstruction of the last frame. Line extrapolates per-object rendered positions from the last two observations, using the visible shapes and rounded coordinates. It needs a whole ball in both, leaving 977 of the 1,005 eligible ball targets at +32. Image RMSE uses grey levels from 0 to 255 across the whole frame. Centre uses the separate disc centre reader. Small means a radius under 9.5 pixels. Area ratio averages the median painted area relative to true area among detected food discs. Poison and paddle are secondary objects.

### Ball position by trajectory (%)

| Path | Offset | Targets | Eight | Mask |
|---|---|---|---|---|
| Straight | +32 | 129 | 64.45 | 70.64 |
| Changed | +32 | 804 | 73.11 | 79.51 |
| Pause | +32 | 72 | 0.52 | 0.46 |

Counts pool distinct eligible targets across the four exams. Percentages weight exams, seeds and the final six saves equally.

Straight keeps the velocity of the last observed step through the target. Changed includes other uninterrupted flights. Pause includes at least one inactive frame from the penultimate observation through the target. Only whole active balls at the target are scored.

The court gap at +32 appears both on straight flights and on uninterrupted flights that changed course. Both models almost always missed after a pause. On food discs, Mask reached 26.7% on straight paths and 5.0% on other paths. Small changes in the centre and size readings leave the overall result unresolved. Paddle accuracy at +32 was 90.0% for Eight and 91.6% for Mask.

### How much of the scene remains?

We repeated the final checkpoints on all open starts. For each prediction we compared pixel error against the true scene and against another scene at the same tick, counting ties as half. The paired scene is eight simulation copies away. At +32 the true scene won 82–83% of the time on Discs and about 96% on the court. At +100 this fell to 49.6–52.0% on Discs, versus 73.2–78.3% on the court. The court image check includes the moving paddle. Its score alone cannot establish ball tracking.

Each 256-start set still had 256 distinct images at both offsets, with no uniform frames or widespread white output. One case merits caution. For Eight on seed 2 at +100, 58 of 1,024 court images had no pixel above grey level 110. At +100 even the sign of the late mean ball gap reversed at the final checkpoint. The position curves and scene checks support much shorter useful forecasts for food than for the ball.

## Forecasts

![An early turn in the disc world and the forecasts from both training seeds.](images/discs.png)

![Forecasts of a paddle hit and a miss in Breakout.](images/court.png)

The strips show examples from recording 3001. Watch both sets of predictions in `discs/videos/clip_forecast.mp4` and `court/videos/clip_forecast.mp4` in the experiment archive.

## Cost and checks

Seed 1 ran on an RTX 3090 and seed 2 on an RTX 4090. Each card trained two models concurrently. Total minutes come from the training logs. Each row also gives the scored checkpoint nearest the shorter training budget for that seed and world. Checkpoint spacing and different loads limit the timing comparison.

| World | Arm | Seed | Total min | Tick | Min | +8 (%) | +16 (%) | +32 (%) |
|---|---|---|---|---|---|---|---|---|
| Discs | Eight | 1 | 108.1 | 240000 | 108.1 | 80.96 | 42.72 | 6.74 |
| Discs | Mask | 1 | 108.9 | 240000 | 108.9 | 81.20 | 41.16 | 6.79 |
| Discs | Eight | 2 | 105.5 | 240000 | 105.5 | 80.86 | 41.36 | 6.59 |
| Discs | Mask | 2 | 106.8 | 240000 | 106.8 | 81.20 | 42.63 | 8.15 |
| Breakout | Eight | 1 | 104.4 | 240000 | 104.4 | 95.02 | 91.28 | 71.26 |
| Breakout | Mask | 1 | 104.9 | 240000 | 104.9 | 95.42 | 92.67 | 74.26 |
| Breakout | Eight | 2 | 102.6 | 240000 | 102.6 | 95.02 | 91.88 | 75.13 |
| Breakout | Mask | 2 | 102.7 | 240000 | 102.7 | 95.42 | 92.27 | 76.93 |

We checked configurations, starting weights, input streams, final checkpoints, recording fingerprints, score hashes, summary values and every paired decision including omissions. The endpoint replay compares squared pixel errors at all five horizons and hit masks at +32 and +100 with the original scores. A second reader counted all 384 exam records, nine comparisons and 54 omissions. We replayed the final checkpoints, leaving the earlier predictions checked from their archived records. Both movies decoded to 576 frames at 12 fps.

## Next

Keep Eight and Mask as separate controls for four passes. Compare the first draft with the final one using the same trained weights. This can distinguish gains from the extra inference work from gains already present on the first pass.

## Reproduction

Train Eight and Mask for 240k ticks per seed per world, using the project's PyTorch environments. Use an absolute, fresh `OUT` directory and the original data archives under `DATA`. Recording fingerprints come from vm-00154 and vm-00170.

```sh
export DATA="$HOME/data/research/visual-motor-agent"
export OUT="$HOME/data/research/visual-motor-agent/recheck_00180"
make test
make -j4 train
make -j4 score
make tables
make check
make media
```

[The shared Makefile](../dev/rollout.mk) selects the training command and the reader for each world. Individual targets include `make discs/Eight_s1` and `make score/discs/Eight_s1`. Start a following scorer with `FOLLOW=1` once its run directory exists. The [summary and verification script](../dev/rollout_report.py) checks the training records and compares the scores with an independent count.

The original archive is `~/data/research/visual-motor-agent/exp_00180/`. Its `discs/` and `court/` subdirectories contain the run folders, logs, exam records, figures, `tables.md`, `decisions.json` and `videos/clip_forecast.mp4`. Checkpoints stay outside Git.

To reproduce the additional tables and images, continue in the same shell. The CPU settings match the scoring command. The last command recounts the saved endpoint images and requires no GPU.

```sh
cd ../dev
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1
./venv/bin/python -B rollout_display.py --id 00180 --out "$OUT" > "$OUT/comparison.md"
./venv/bin/python -B rollout_course.py --out "$OUT" --arms Eight Mask
./venv/bin/python -B rollout_sanity.py --id 00180 --out "$OUT" --workers 4
./venv/bin/python -B rollout_sanity.py --id 00180 --out "$OUT" --workers 4 --check
```

The figures here are `images/reach.png` and each world's `images/turn.png` under `OUT`. The trajectory counts are in `paths/court.npz`. The image checks are in `sanity/summary.md` with the source hashes and endpoint images alongside.
