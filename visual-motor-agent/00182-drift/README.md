# vm-00182 — How much does an extra predicted block cost?

**Complete, pending tag · 2026-12-16.** Source pending · [Task 00196](../tasks/00196-drift.md) · [Makefile](Makefile) · [Evaluation](../dev/drift_forecast.py)

**Withholding eight more observations cost Mask 42.3 percentage points on food discs and 12.8 on the ball.** We asked for exactly the same target each time. With fresh observations, Mask placed 68.4% of food discs and 91.3% of balls within two pixels. Ending observations eight frames earlier lowered those scores to 26.1% and 78.6%.

**Does masking slow that first decline? The comparison was unresolved in both worlds.** At the 60k checkpoint, Mask scored 3.71 points above Eight on food and 3.59 on the ball before any predictions fed back. With one predicted block the differences reached 4.91 and 5.78 points. The change in that advantage was +1.86 and +0.54 points on the two Discs seeds, and +5.07 and −0.68 on Breakout. Neither world had even one exam with a three-point improvement on both seeds.

![Accuracy for fixed targets as the final context changes from entirely observed to entirely predicted](images/drift.png)

**Accuracy also fell on straight paths.** Even among the 192 food targets that stayed on the same course, Mask fell from 89.8% to 44.3% with the first missing block. At the longest gap it located 13.8% of those discs and 2.8% of the discs that changed course. On the court, it located 46.7% of balls on straight paths at that gap and 1.1% of balls whose trajectories included a pause.

**A missed position can still be a visible object.** With one predicted block, the reader found a food disc outside the two-pixel tolerance in 69.7% of Mask’s readings and failed to find one in 4.2%. At gap 24 those shares were 61.5% and 34.7%. The reader searches within eight pixels along each axis of the true location. A failed detection can mean displacement beyond that region, low contrast or disappearance.

## What stays fixed

At every regular start *s*, all four forecasts aim at ticks *s*+1 through *s*+8. We score the last frame. The **gap** counts how many of the 24 frames represented in the final transformer input came from the model itself.

| Gap | Last real frame | Observed in final input | Predicted in final input | Calls | Distance to target |
|---:|---:|---:|---:|---:|---:|
| 0 | s | 24 | 0 | 1 | 8 |
| 8 | s−8 | 16 | 8 | 2 | 16 |
| 16 | s−16 | 8 | 16 | 3 | 24 |
| 24 | s−24 | 0 | 24 | 4 | 32 |

Each run begins with 24 consecutive real frames ending at the time shown. The encoder converts every four frames into a grid of 16 tokens. Each transformer call reads six grids and predicts two. We drop the oldest two and append the predictions directly. Decoding uses the standard deterministic mode and rounds to 8-bit grey levels. Only the starting images enter the model.

We used the 60k weights of [Eight on Discs](../00161-forecast-length/README.md), [Mask on Discs](../00167-input-regularization/README.md), [Eight on Breakout](../00171-court-length/README.md) and [Mask on Breakout](../00177-court-regularization/README.md). Mask hid individual observed tokens with probability 1/16 during training. Both models received clean input here. We trained no new models.

For each of seeds 1 and 2 we reused all 256 regular starts on exams 1001 and 3001–3003. The final exam stayed closed. The [project reader](../dev/wm_measures.py) counts a target as correct when detected within two pixels. We score both food discs and only whole active balls. A failed detection counts as a miss. Every exam gets equal weight in the main comparisons. The eligible targets are identical across all conditions.

The original studies kept the **last observation** fixed and varied the target. Here we keep the **target** fixed and move the last observation. Only gap zero is directly comparable to the old +8 measurement. The gaps share a target, so the four readings of each example are paired.

## Reading the tables

The first four columns after Model show accuracy at gaps 0, 8, 16 and 24. Each cost is the previous accuracy minus the next one in percentage points. The planned comparison asks how much Mask’s advantage changed between gaps 0 and 8. Positive values indicate a smaller first loss for Mask. We require at least three percentage points in the same direction on both seeds in the same three or more exams before calling that difference. The decision uses unrounded counts.

Missing is the percentage of eligible targets without a detection. Still holds the last frame reconstructed by that model at its own cutoff. Position and missing scores are percentages. RMSE is per pixel in grey levels, calculated within each exam before averaging. On Discs, Centre averages nearly tied positions in the [stricter reader](../dev/twins.py). Area averages the ratio of nearby painted pixels to the true food area, including misses.

Motion groups use the same true trajectory at all gaps, measured only for analysis. Straight means the step into *s*−24 and every step through *s*+8 matched within the project’s tolerance, allowing screen wrap on Discs. Pause means the ball was inactive at least once from *s*−25 to *s*+8. Changed covers all remaining cases. We pool eligible targets across exams for these descriptive subsets and average both seeds. Counts refer to distinct target instances before repeating them for models and seeds.

## Discs

### Food accuracy (%) and cost of each additional block (pp)

| Seed | Model | 0 | 8 | 16 | 24 | 0 to 8 | 8 to 16 | 16 to 24 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Eight | 65.82 | 22.31 | 8.30 | 3.42 | +43.51 | +14.01 | +4.88 |
| 1 | Mask | 69.43 | 27.78 | 10.45 | 4.15 | +41.65 | +17.33 | +6.30 |
| 2 | Eight | 63.53 | 20.12 | 6.93 | 2.49 | +43.41 | +13.18 | +4.44 |
| 2 | Mask | 67.33 | 24.46 | 8.45 | 3.56 | +42.87 | +16.02 | +4.88 |

### Change in Mask’s advantage from 0 to 8 (pp)

| Exam | Eligible | Seed 1 | Seed 2 |
| --- | --- | --- | --- |
| 1001 | 512 | +2.54 | +3.12 |
| 3001 | 512 | -0.20 | -0.39 |
| 3002 | 512 | +3.71 | -2.54 |
| 3003 | 512 | +1.37 | +1.95 |

### Food and controls, both seeds

| Model | Gap | Food | Missing | Still | Poison | Centre | Area | RMSE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Eight | 0 | 64.67 | 0.22 | 1.03 | 75.07 | 64.67 | 1.010 | 16.12 |
| Eight | 8 | 21.22 | 6.67 | 0.88 | 37.21 | 21.09 | 0.950 | 23.59 |
| Eight | 16 | 7.62 | 23.90 | 0.88 | 16.99 | 7.47 | 0.800 | 29.57 |
| Eight | 24 | 2.95 | 42.09 | 0.78 | 7.96 | 2.95 | 0.647 | 32.97 |
| Mask | 0 | 68.38 | 0.24 | 1.03 | 79.35 | 68.41 | 1.018 | 15.59 |
| Mask | 8 | 26.12 | 4.20 | 0.90 | 42.63 | 26.15 | 0.980 | 22.99 |
| Mask | 16 | 9.45 | 17.48 | 0.88 | 20.92 | 9.38 | 0.858 | 29.46 |
| Mask | 24 | 3.86 | 34.69 | 0.85 | 10.06 | 3.64 | 0.713 | 33.42 |

### Food accuracy by motion (%)

| Motion | Targets | Model | 0 | 8 | 16 | 24 |
| --- | --- | --- | --- | --- | --- | --- |
| straight | 192 | Eight | 85.68 | 44.53 | 22.66 | 11.98 |
| straight | 192 | Mask | 89.84 | 44.27 | 23.18 | 13.80 |
| changed | 1856 | Eight | 62.50 | 18.80 | 6.06 | 2.02 |
| changed | 1856 | Mask | 66.16 | 24.25 | 8.03 | 2.83 |

## Breakout

### Ball accuracy (%) and cost of each additional block (pp)

| Seed | Model | 0 | 8 | 16 | 24 | 0 to 8 | 8 to 16 | 16 to 24 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Eight | 87.56 | 71.54 | 50.75 | 41.00 | +16.02 | +20.80 | +9.74 |
| 1 | Mask | 91.54 | 80.59 | 63.96 | 50.64 | +10.95 | +16.64 | +13.32 |
| 2 | Eight | 87.95 | 73.99 | 52.13 | 39.48 | +13.96 | +21.87 | +12.65 |
| 2 | Mask | 91.15 | 76.51 | 54.10 | 43.37 | +14.63 | +22.42 | +10.72 |

### Change in Mask’s advantage from 0 to 8 (pp)

| Exam | Eligible | Seed 1 | Seed 2 |
| --- | --- | --- | --- |
| 1001 | 251 | +3.59 | -3.59 |
| 3001 | 256 | +6.64 | -2.34 |
| 3002 | 249 | +7.23 | -3.61 |
| 3003 | 249 | +2.81 | +6.83 |

### Ball and controls, both seeds

| Model | Gap | Ball | Missing | Still | Paddle | RMSE |
| --- | --- | --- | --- | --- | --- | --- |
| Eight | 0 | 87.75 | 9.21 | 0.49 | 98.97 | 6.33 |
| Eight | 8 | 72.77 | 11.99 | 0.20 | 95.65 | 8.18 |
| Eight | 16 | 51.44 | 17.22 | 0.20 | 88.77 | 9.82 |
| Eight | 24 | 40.24 | 19.87 | 0.00 | 78.91 | 10.90 |
| Mask | 0 | 91.35 | 6.41 | 0.54 | 99.41 | 6.00 |
| Mask | 8 | 78.55 | 7.92 | 0.20 | 96.78 | 7.92 |
| Mask | 16 | 59.03 | 10.45 | 0.20 | 90.72 | 9.69 |
| Mask | 24 | 47.01 | 13.74 | 0.05 | 80.71 | 10.94 |

### Ball accuracy by motion (%)

| Motion | Targets | Model | 0 | 8 | 16 | 24 |
| --- | --- | --- | --- | --- | --- | --- |
| straight | 150 | Eight | 92.67 | 76.67 | 59.33 | 41.33 |
| straight | 150 | Mask | 95.33 | 84.67 | 63.67 | 46.67 |
| changed | 762 | Eight | 91.54 | 78.74 | 55.71 | 44.88 |
| changed | 762 | Mask | 94.49 | 83.46 | 64.37 | 52.69 |
| pause | 93 | Eight | 48.92 | 17.74 | 3.76 | 0.54 |
| pause | 93 | Mask | 59.14 | 28.49 | 8.06 | 1.08 |

## Limits and next test

Stopping observations earlier lengthens the rollout, replaces recent real grids with predictions and withholds information about the scene. The results measure their combined cost. They cannot identify whether errors came from estimating motion, feeding back imperfect codes, uncertain future events or decoding. The motion groups are descriptive and have different sizes. The reader uses the true target shape and can mistake a nearby mark for the target.

These are two seeds at one checkpoint. The earlier training comparisons averaged six checkpoints. A small difference near the floor, especially for food at gap 24, says little about which model will hold up longer.

A useful follow-up would measure signed position error along a straight path and the error across it after each block. Include failed detections alongside those distances, since trajectories can leave the reader’s search region.

## Verification and reproduction

A separate check re-read 32,768 saved forecast endpoints and the same number of still frames with `wm_measures.read_things`. It verified target eligibility, motion groups, missing detections, squared pixel errors, checkpoint hashes and the planned comparisons. The reader located every eligible target in the true frames. Gap zero matched all 32 original +8 records, including distances, detections and pixel errors. Twelve CPU tests cover time alignment, withholding future pixels, model feedback, scoring, paired decisions and movie timing.

The [movie generator](../dev/drift_forecast_media.py) uses the exact scored example at exam 3001, copy 0, start 200, in both worlds and both seeds. It shows ticks 177–208. A blue border marks observed images and an orange border marks predicted ones. The last eight ticks are the common forecast block. With gap 24, all 32 displayed frames are predictions because the 24 observations at ticks 153–176 precede the clip.

Run the [Makefile](Makefile) here with the CPU environment in `../dev/venv`. The [scoring code](../dev/drift_forecast.py) expects the original checkpoints, run metadata and per-exam +8 archives under `DATA`. The default root is `~/data/research/visual-motor-agent/`. To reproduce in a new folder, set `OUT` to a fresh absolute path.

```sh
export OUT="$HOME/data/research/visual-motor-agent/recheck_00182"
make test
make snapshot
make -j2 score
make check
make report
make media
make archive
```

The original archive at `~/data/research/visual-motor-agent/exp_00182/` holds `discs.npz`, `court.npz`, `summary.npz`, `decisions.json`, `tables.md`, the source snapshot and checksums, logs, `images/drift.png` and `videos/drift.mp4`. The [recount](../dev/drift_forecast_check.py) uses the archived images, and the [tables](../dev/drift_forecast_report.py) can be rebuilt without inference.
