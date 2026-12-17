# vm-00188 · Compression of older observations

**Complete, pending tag · 2026-12-17.** Source pending · [Task 00202](../tasks/00202-history.md) · [Makefile](Makefile)

**The older frames helped on the court within this architecture.** At +32, adding two summaries of older observations raised ball accuracy from 16.43% to 31.60% against the matched control. The comparison with ordinary Eight at 27.49% remained unresolved, as did the food comparison. One weak control run accounts for much of the gap, though the other seed also benefited.

![Position within two pixels at +32 across training on Discs and Breakout. The vertical scales differ.](images/reach.png)

## Question and method

Does a summary of 40 older frames help a predictor that already sees the latest 24? The matched comparison tests the value of providing the summaries throughout training and inference. A separate historical comparison asks whether the larger history justifies changing the original model.

[Pooled and RecentOnly](../dev/history_wm.py) encode 64 observed frames into 16 grids of 4 × 4 positions and 64 channels each. Six recent grids go into the transformer unchanged. Pooled averages the earlier ten in groups of five, preserving spatial position and channel. Each summary covers 20 frames. RecentOnly receives two zero grids in those positions. Both predict eight future frames jointly with a six-layer transformer.

After each block the model appends two predicted grids, retains the latest 16 and forms the summaries again. This compresses the input to the transformer. Each model still stores all 16 grids, and a 72-frame training window includes reconstruction of the 64 observations and eight targets. Both use identical initial weights, sampler and replay seed within each pair. We trained two seeds per world and model for 60k ticks with saves and scores every 5k.

The [Discs](../00161-forecast-length/README.md) and [Breakout](../00171-court-length/README.md) Eight references used 32-frame training windows with six input grids, fewer reconstruction targets and no extra positions. Both new models have 384 additional positional parameters. The movies display the latest 24 observed frames. Both new models receive 64 for inference.

Only grey 64 × 64 frames reach the model. The scripted court and the renewing disc world run separately. The exam starts with real observations. Thereafter the predictor uses its own latent grids without further observations, actions or online updates. The decoder renders the forecast deterministically.

We score 256 fixed starts in each of four open recordings (1001, 3001, 3002 and 3003) per world. The final exam, 2001, stays closed. Each Discs start has two food targets. Only whole active balls at the forecast tick qualify. A hit requires detection within two pixels. A missing detection counts as a miss.

The primary comparison is at +32 and the secondary one at +16. Average the six scored saves from 35k through 60k at 5k intervals for each seed and recording. A lead requires at least three percentage points in the same direction on both seeds in at least three common recordings, using unrounded scores. Reverse for a deficit. Otherwise the result is unresolved. Each recording and seed has equal weight in the summary. Stable counts how many of six paired checkpoint omissions keep the original decision. Two seeds give an exploratory comparison.

## Results

**Breakout.** Pooled led RecentOnly at +16 and +32 in all four recordings on both seeds. Both decisions survived every omission. At +32 the late averages were 40.92% versus 32.10% on seed 1 and 22.28% versus 0.76% on seed 2. The matched control barely located any balls on the second seed until the end. At 60k alone it reached 3.88% there, versus 41.58% for Pooled. This matters for the size of the effect. The +8 difference was unresolved, with a lead if we dropped either 40k or 60k.

**Against Eight.** On the ball, Pooled gained 10.04 points at +32 on one seed and lost 1.81 on the other. The endpoint looks better for Pooled, 49.20% versus 37.81% across the two seeds. Over six saves the evidence was mixed at both +16 and +32. The extra positions and longer training examples in the matched control make it a different baseline from Eight.

**Discs.** Pooled and RecentOnly remained below straight extrapolation at +32. At +16 the food changes were +4.73 and −0.13 points. RecentOnly trailed Eight at +8 on the primary reader, a decision that survived only three of six omissions and was unresolved on the centre reader. At +16 RecentOnly versus Eight was unresolved on the main reader, changing to a deficit when 50k or 55k was omitted.

### Position accuracy over the final six saves (%)

| World | Model | +8 | +16 | +32 | +64 | +100 |
|---|---|---|---|---|---|---|
| Discs | Eight | 60.31 | 19.91 | 2.50 | 0.37 | 0.29 |
| Discs | RecentOnly | 55.73 | 16.01 | 2.15 | 0.39 | 0.38 |
| Discs | Pooled | 58.38 | 18.31 | 2.39 | 0.50 | 0.31 |
| Breakout | Eight | 72.86 | 55.99 | 27.49 | 7.47 | 3.21 |
| Breakout | RecentOnly | 43.56 | 33.22 | 16.43 | 4.95 | 2.17 |
| Breakout | Pooled | 68.92 | 54.88 | 31.60 | 11.39 | 5.10 |

### Paired differences in percentage points

| World | Comparison | Tick | Seed 1 | Seed 2 | Decision | Stable |
|---|---|---|---|---|---|---|
| Discs | Pooled minus RecentOnly | +16 | +4.73 | -0.13 | unresolved | 6/6 |
| Discs | Pooled minus RecentOnly | +32 | +0.56 | -0.08 | unresolved | 6/6 |
| Discs | Pooled minus Eight | +16 | +1.97 | -5.16 | unresolved | 6/6 |
| Discs | Pooled minus Eight | +32 | +0.39 | -0.60 | unresolved | 6/6 |
| Discs | RecentOnly minus Eight | +16 | -2.76 | -5.03 | unresolved | 4/6 |
| Discs | RecentOnly minus Eight | +32 | -0.17 | -0.52 | unresolved | 6/6 |
| Breakout | Pooled minus RecentOnly | +16 | +6.60 | +36.73 | ahead | 6/6 |
| Breakout | Pooled minus RecentOnly | +32 | +8.82 | +21.52 | ahead | 6/6 |
| Breakout | Pooled minus Eight | +16 | +10.43 | -12.64 | unresolved | 6/6 |
| Breakout | Pooled minus Eight | +32 | +10.04 | -1.81 | unresolved | 6/6 |
| Breakout | RecentOnly minus Eight | +16 | +3.83 | -49.37 | unresolved | 6/6 |
| Breakout | RecentOnly minus Eight | +32 | +1.22 | -23.33 | unresolved | 6/6 |

### Position at individual checkpoints (%)

| World | Model | 15k +16 | 15k +32 | 30k +16 | 30k +32 | 60k +16 | 60k +32 |
|---|---|---|---|---|---|---|---|
| Discs | Eight | 3.42 | 0.34 | 10.96 | 1.25 | 23.41 | 2.66 |
| Discs | RecentOnly | 1.95 | 0.20 | 7.74 | 0.81 | 20.95 | 3.27 |
| Discs | Pooled | 4.54 | 0.56 | 10.99 | 1.51 | 24.76 | 3.52 |
| Breakout | Eight | 0.10 | 0.10 | 15.69 | 5.68 | 72.87 | 37.81 |
| Breakout | RecentOnly | 0.10 | 0.15 | 24.50 | 10.85 | 45.25 | 24.59 |
| Breakout | Pooled | 0.15 | 0.05 | 27.47 | 13.23 | 75.69 | 49.20 |

### Position at +32 by seed (%)

| World | Model | Seed | 35k | 40k | 45k | 50k | 55k | 60k |
|---|---|---|---|---|---|---|---|---|
| Discs | Eight | 1 | 2.49 | 2.73 | 2.49 | 2.88 | 3.86 | 3.08 |
| Discs | Eight | 2 | 0.93 | 1.90 | 1.51 | 2.59 | 3.27 | 2.25 |
| Discs | RecentOnly | 1 | 2.20 | 2.54 | 2.25 | 2.98 | 3.27 | 3.27 |
| Discs | RecentOnly | 2 | 0.00 | 1.03 | 1.37 | 1.56 | 2.10 | 3.27 |
| Discs | Pooled | 1 | 2.98 | 2.69 | 2.54 | 3.17 | 4.35 | 4.15 |
| Discs | Pooled | 2 | 0.00 | 0.54 | 1.46 | 1.66 | 2.29 | 2.88 |
| Breakout | Eight | 1 | 25.38 | 27.36 | 27.06 | 30.25 | 36.51 | 38.72 |
| Breakout | Eight | 2 | 3.78 | 19.81 | 19.50 | 25.38 | 39.20 | 36.91 |
| Breakout | RecentOnly | 1 | 27.95 | 26.16 | 25.95 | 31.62 | 35.63 | 45.29 |
| Breakout | RecentOnly | 2 | 0.20 | 0.10 | 0.10 | 0.20 | 0.10 | 3.88 |
| Breakout | Pooled | 1 | 40.07 | 21.09 | 42.38 | 48.55 | 36.63 | 56.82 |
| Breakout | Pooled | 2 | 0.70 | 6.96 | 17.81 | 30.05 | 36.61 | 41.58 |

### Controls at +32

| World | Model | Missing (%) | Still (%) | Line (%) | RMSE | Still RMSE |
|---|---|---|---|---|---|---|
| Discs | Eight | 51.08 | 0.95 | 4.54 | 32.40 | 38.65 |
| Discs | RecentOnly | 53.80 | 0.86 | 4.54 | 32.57 | 38.54 |
| Discs | Pooled | 53.25 | 0.94 | 4.54 | 32.41 | 38.56 |
| Breakout | Eight | 35.36 | 0.51 | 0.21 | 11.06 | 19.72 |
| Breakout | RecentOnly | 58.51 | 0.48 | 0.21 | 12.49 | 19.53 |
| Breakout | Pooled | 33.77 | 0.55 | 0.21 | 11.02 | 19.77 |

### Disc checks at +32

| Model | Centre (%) | Small (%) | Large (%) | Straight (%) | Turns (%) | Poison (%) | Area ratio |
|---|---|---|---|---|---|---|---|
| Eight | 2.41 | 2.61 | 2.34 | 8.98 | 1.88 | 6.46 | 0.90 |
| RecentOnly | 2.14 | 2.27 | 1.99 | 6.69 | 1.75 | 5.63 | — |
| Pooled | 2.36 | 2.41 | 2.42 | 8.60 | 1.80 | 5.78 | — |

Missing is the share with no detection. Still repeats each model's own reconstruction of the last frame. Line extrapolates per-object rendered positions from the last two observations, using the visible shapes and rounded coordinates. It needs a whole ball in both, leaving 977 of the 1,005 eligible ball targets at +32. Image RMSE uses grey levels from 0 to 255 across the whole frame. Centre uses the separate disc centre reader. Small means a radius under 9.5 pixels. Area ratio averages the median painted area relative to true area among detected food discs. Poison and paddle are secondary objects.

### Ball position by trajectory (%)

| Path | Offset | Targets | Eight | RecentOnly | Pooled |
|---|---|---|---|---|---|
| Straight | +32 | 129 | 28.46 | 16.26 | 32.00 |
| Changed | +32 | 804 | 29.83 | 17.92 | 34.39 |
| Pause | +32 | 72 | 0.00 | 0.00 | 0.34 |

Counts pool distinct eligible targets across the four exams. Percentages weight exams, seeds and the final six saves equally.

Straight keeps the velocity of the last observed step through the target. Changed includes other uninterrupted flights. Pause includes at least one inactive frame from the penultimate observation through the target. Only whole active balls at the target are scored.

At +32 the two new models missed about 53% of food discs entirely. The area column has a dash where one or more recording, seed and save combinations had no centre detections. The mean of the available median ratios was 0.91 in both cases, covering 45 of 48 combinations for RecentOnly and 44 for Pooled. All missing detections count as misses in the position score.

The court advantage of Pooled over RecentOnly was visible on both straight flights and turns. Both were near zero across a pause. At +32, Pooled placed 76.08% of paddles correctly, versus 56.20% for RecentOnly and 75.32% for Eight.

### Image checks

At 60k, for each model, seed and recording, all 256 starts gave distinct images at +32 and at +100. None were uniform. At +32 the RecentOnly court model on seed 2 was closer to the correct scene than to a different scene 88.5% of the time by whole-image error, counting ties as half. Yet it placed only 3.88% of balls correctly. Retaining the general appearance of a scene can coexist with losing a small object.

One early Discs forecast deserves caution. At +100, the Pooled model on seed 2 had image RMSE of 83.8 at 25k and 146.9 at 30k. We replayed the 30k checkpoint separately. Although no predicted pixel was exactly white, 92.2% of all pixels at +100 exceeded 57.5, halfway between the background and food intensities. Swapping entire forecasts between copies at the same tick produced 88 food hits out of 2,048, effectively tied with 87 before the swap. Neither early save enters the late comparison. One later start also had a large error on this seed at 55k (recording 3003, copy 5, tick 700). At +32 both detections were 11.3 pixels off. This example remained in the scores.

Reproduce the early check from `dev` with the CPU settings below using `./venv/bin/python -B rollout_probe.py --id 188 --out "$OUT" --world discs --arm Pooled --seed 2 --step 30000`. Repeat with `--check` for the recount. The brightness fraction uses the second image of each pair in `probe/discs/Pooled_s2_30000/sanity/discs/*/*.npz`.


## Forecasts

![An early turn in the disc world and the forecasts from both training seeds.](images/discs.png)

![Forecasts of a paddle hit and a miss in Breakout.](images/court.png)

The strips show examples from recording 3001. Watch both sets of predictions in `discs/videos/clip_forecast.mp4` and `court/videos/clip_forecast.mp4` in the experiment archive.

## Cost and checks

Seed 1 ran on an RTX 3090 and seed 2 on an RTX 4090. Each card trained two new models concurrently. The timing of the historical Eight runs reflects different GPU contention. Total minutes come from the training logs. Each row also gives the scored checkpoint nearest the shortest completed training time for that seed and world. Checkpoint spacing and different loads limit the timing comparison.

| World | Arm | Seed | Total min | Tick | Min | +8 (%) | +16 (%) | +32 (%) |
|---|---|---|---|---|---|---|---|---|
| Discs | Eight | 1 | 43.9 | 45000 | 31.4 | 62.16 | 22.61 | 2.49 |
| Discs | RecentOnly | 1 | 33.2 | 60000 | 33.2 | 60.84 | 20.90 | 3.27 |
| Discs | Pooled | 1 | 33.2 | 60000 | 33.2 | 69.14 | 27.39 | 4.15 |
| Discs | Eight | 2 | 40.2 | 50000 | 30.0 | 64.65 | 21.73 | 2.59 |
| Discs | RecentOnly | 2 | 27.9 | 60000 | 27.9 | 62.70 | 21.00 | 3.27 |
| Discs | Pooled | 2 | 28.3 | 60000 | 28.3 | 63.18 | 22.12 | 2.88 |
| Breakout | Eight | 1 | 33.7 | 60000 | 33.7 | 87.56 | 71.78 | 38.72 |
| Breakout | RecentOnly | 1 | 32.9 | 60000 | 32.9 | 88.85 | 75.54 | 45.29 |
| Breakout | Pooled | 1 | 32.9 | 60000 | 32.9 | 90.55 | 81.98 | 56.82 |
| Breakout | Eight | 2 | 27.0 | 60000 | 27.0 | 87.95 | 73.96 | 36.91 |
| Breakout | RecentOnly | 2 | 26.9 | 60000 | 26.9 | 30.74 | 14.95 | 3.88 |
| Breakout | Pooled | 2 | 26.8 | 60000 | 26.8 | 84.28 | 69.41 | 41.58 |

We checked configurations, starting weights, input streams, final checkpoints, recording fingerprints, score hashes, summary values and every paired decision including omissions. The endpoint replay compares squared pixel errors at all five horizons and hit masks at +32 and +100 with the original scores. An independent recount covered the 576 score records and 27 decisions, including 162 paired omissions. The eight-thread historical Eight scores and six-thread new forecasts were replayed with the corresponding thread counts.

## Next

Keep ordinary Eight as a reference. To ask whether the older frames carry useful information at inference, compare correct and swapped older histories on the same frozen Pooled checkpoints, holding the latest 24 frames fixed. That would separate the sensitivity to history at inference from the effect of training with it.

## Reproduction

Train RecentOnly and Pooled for 60k ticks per seed per world, using the project's PyTorch environments. Use an absolute, fresh `OUT` directory and the original data archives under `DATA`. Recording fingerprints come from vm-00154 and vm-00170.

The historical Eight comparisons use `DATA/exp_00161` for Discs and `DATA/exp_00171` for Breakout.

```sh
export DATA="$HOME/data/research/visual-motor-agent"
export OUT="$HOME/data/research/visual-motor-agent/recheck_00188"
make test
make -j4 train
make -j4 score
make tables
make check
make media
```

[The shared Makefile](../dev/rollout.mk) selects the training command and the reader for each world. Individual targets include `make discs/RecentOnly_s1` and `make score/discs/RecentOnly_s1`. Start a following scorer with `FOLLOW=1` once its run directory exists. The [summary and verification script](../dev/rollout_report.py) checks the training records and compares the scores with an independent count.

The original archive is `~/data/research/visual-motor-agent/exp_00188/`. Its `discs/` and `court/` subdirectories contain the run folders, logs, exam records, figures, `tables.md`, `decisions.json` and `videos/clip_forecast.mp4`. Checkpoints stay outside Git.

To reproduce the additional tables and images, continue in the same shell. The CPU settings match the scoring command. The last command recounts the saved endpoint images and requires no GPU.

```sh
cd ../dev
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1
./venv/bin/python -B rollout_display.py --id 00188 --out "$OUT" > "$OUT/comparison.md"
./venv/bin/python -B rollout_course.py --out "$OUT" --arms Eight="$DATA/exp_00171" RecentOnly Pooled
./venv/bin/python -B rollout_sanity.py --id 00188 --out "$OUT" --data "$DATA" --workers 4
./venv/bin/python -B rollout_sanity.py --id 00188 --out "$OUT" --data "$DATA" --workers 4 --check
```

The figures here are `images/reach.png` and each world's `images/turn.png` under `OUT`. The trajectory counts are in `paths/court.npz`. The image checks are in `sanity/summary.md` with the source hashes and endpoint images alongside.
