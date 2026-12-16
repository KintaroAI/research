# vm-00171 — Breakout — Forecast length

**Complete, pending tag · 2026-12-16.** Source pending · [Task 00185](../tasks/00185-court-length.md) · [Makefile](Makefile) · [Model](../dev/latent_wm.py)

**Keep predicting eight frames at a time.** At +16, two eight-frame passes located **56.0%** of visible balls within two pixels. One sixteen-frame pass reached **8.5%**. Four shorter passes reached **53.7%**. These are means across four exams, two training seeds and the six saves from 35k through 60k.

Sixteen lost 47.3 and 47.7 percentage points against Eight on the two seeds at +16. The deficit held at +8 too, and survived every checkpoint omission at both offsets. On Discs, Sixteen also had a lower mean, but the difference there failed the two-seed test. Four versus Eight remained unresolved in both worlds. On the court, Four led by 9.7 points on one seed and trailed by 14.3 on the other at +16.

**The large difference is easy to miss in the image error.** Eight and Sixteen had similar +16 pixel RMSE, 8.44 and 8.55 grey levels. Sixteen still located 89.4% of paddles, but the reader could no longer detect 87.3% of eligible balls. Even Eight only placed 3.2% of balls correctly at +100.

The 60k models in the movies are further along than the six-save average. Eight alone reached 72.9% at +16 there. In `videos/eight_worlds.mp4`, the top row shows the court and the bottom row shows the discs. Each row has the real scene on the left and the two seeds beside it. Both rows use the same forecast offsets with different scenes. The [comparison across worlds](../notes/forecast-worlds.md) collects the effects of changing the model.

![Ball and paddle accuracy by model and seed](images/forecast.png)

## On the court

The [disc comparison](../00161-forecast-length/README.md) uses the same model changes and training budget. Here a script moves the paddle with a six-tick delay. The model watches the 64 × 64 grey images without acting. The encoder compresses each group of four frames into 1,024 values. The transformer reads 16 tokens per group. Each training sample includes 24 frames of direct context. The forecast continues from predicted grids, with no new images.

Four, Eight and Sixteen predict 4, 8 and 16 frames in one call. The corresponding training windows span 28, 32 and 40 frames. These windows change the first update, replay draws, the number of targets, some transformer weights at initialization and computation per pass. The primary test compares Sixteen with Eight at +16. The +8 score checks for a short-term cost. We also compare Four with Eight.

We use the 256 regular starts on each open exam (1001 and 3001–3003). The primary measurement asks whether the forecast locates a whole, active ball within two pixels. A missed detection is a miss. A ball during a pause or partly off-screen is excluded. The paddle is scored separately. The final exam stays closed. Two seeds make this an exploratory comparison.

Eight ran alongside the ongoing disc jobs. Four and Sixteen shared the cards after the two-world jobs finished. Their wall times include different contention.

![Two matched court forecasts around a paddle encounter](images/turn.png)

## Comparing the worlds

Each row measures the change from the second method to the first, in percentage points. The disc score tracks food. The court score tracks the ball. Differences are averaged over two seeds, four exams and the six paired checkpoints in each world. The decision tests the unrounded changes on each seed and exam. Parentheses count how many of the six omissions kept the same decision. The objects, backgrounds and visibility rules differ, so the raw levels have different meanings.

| Comparison | Offset | Food (pp) | Decision | Ball (pp) | Decision |
|---|---:|---:|---|---:|---|
| Sixteen minus Eight | +8 | -9.62 | unresolved (6/6) | -45.11 | behind (6/6) |
| Sixteen minus Eight | +16 | -9.60 | unresolved (6/6) | -47.51 | behind (6/6) |
| Four minus Eight | +8 | +1.23 | unresolved (6/6) | +1.72 | unresolved (6/6) |
| Four minus Eight | +16 | +1.04 | unresolved (6/6) | -2.31 | unresolved (6/6) |

## Court measurements

![Ball accuracy across checkpoints, separated by training seed](images/checkpoints.png)

### Ball within two pixels, 35k–60k (%)

| Forecast | +8 | +16 | +32 | +64 | +100 |
|---|---|---|---|---|---|
| Four | 74.6 | 53.7 | 25.2 | 6.9 | 2.4 |
| Eight | 72.9 | 56.0 | 27.5 | 7.5 | 3.2 |
| Sixteen | 27.7 | 8.5 | 5.9 | 1.6 | 1.3 |
| Straight line | 20.0 | 6.2 | 0.2 | 0.0 | 0.0 |

### Paddle within two pixels, 35k–60k (%)

| Forecast | +8 | +16 | +32 | +64 | +100 |
|---|---|---|---|---|---|
| Four | 98.4 | 93.1 | 66.9 | 32.0 | 18.4 |
| Eight | 98.2 | 94.2 | 75.3 | 38.2 | 21.2 |
| Sixteen | 96.5 | 89.4 | 68.0 | 35.8 | 19.3 |
| Straight line | 47.0 | 21.5 | 10.7 | 3.1 | 4.3 |

Each exam, training seed and checkpoint has equal weight. The straight line extends the motion measured in the last two observed frames.

### Eligible balls out of 256 starts per exam

| Exam | Method | +8 | +16 | +32 | +64 | +100 |
|---|---|---|---|---|---|---|
| 1001 | Forecast | 251 | 252 | 252 | 250 | 249 |
| 1001 | Straight line | 248 | 247 | 247 | 245 | 244 |
| 3001 | Forecast | 256 | 253 | 248 | 248 | 250 |
| 3001 | Straight line | 249 | 246 | 241 | 241 | 243 |
| 3002 | Forecast | 249 | 253 | 254 | 250 | 253 |
| 3002 | Straight line | 245 | 248 | 249 | 245 | 248 |
| 3003 | Forecast | 249 | 252 | 251 | 249 | 247 |
| 3003 | Straight line | 238 | 241 | 240 | 238 | 236 |

Inactive and partially clipped balls are excluded. The straight line also requires a whole ball in both observed frames. A missed detection counts as a miss.

### Ball accuracy by seed and at the 60k endpoint (%)

| Forecast | Seed | 35k–60k +8 | 35k–60k +16 | 60k +8 | 60k +16 |
|---|---|---|---|---|---|
| Four | 1 | 87.3 | 69.5 | 91.1 | 75.7 |
| Four | 2 | 61.8 | 37.9 | 81.4 | 52.9 |
| Eight | 1 | 77.4 | 59.7 | 87.6 | 71.8 |
| Eight | 2 | 68.3 | 52.2 | 87.9 | 74.0 |
| Sixteen | 1 | 39.9 | 12.4 | 54.2 | 16.2 |
| Sixteen | 2 | 15.6 | 4.5 | 48.4 | 19.0 |

### Paired ball accuracy differences in percentage points

| Comparison | Tick | Seed 1 | Seed 2 | Decision | Stable |
|---|---|---|---|---|---|
| Sixteen minus Eight | +8 | -37.6 | -52.7 | behind | 6/6 |
| Sixteen minus Eight | +16 | -47.3 | -47.7 | behind | 6/6 |
| Four minus Eight | +8 | +9.9 | -6.5 | unresolved | 6/6 |
| Four minus Eight | +16 | +9.7 | -14.3 | unresolved | 6/6 |

A lead requires at least three points on both seeds in the same three or more exams. Stable counts how often omitting one paired checkpoint preserved the decision.

### Ball accuracy at paired checkpoints (%)

| Forecast | Seed | Tick | 35k | 40k | 45k | 50k | 55k | 60k |
|---|---|---|---|---|---|---|---|---|
| Four | 1 | +8 | 83.5 | 85.5 | 84.3 | 89.6 | 90.1 | 91.1 |
| Four | 1 | +16 | 63.5 | 65.2 | 67.0 | 72.1 | 73.2 | 75.7 |
| Four | 2 | +8 | 19.1 | 56.6 | 57.1 | 74.5 | 82.2 | 81.4 |
| Four | 2 | +16 | 5.9 | 33.7 | 27.4 | 50.0 | 57.5 | 52.9 |
| Eight | 1 | +8 | 67.5 | 73.5 | 73.7 | 80.2 | 82.1 | 87.6 |
| Eight | 1 | +16 | 50.9 | 53.6 | 55.0 | 61.7 | 65.5 | 71.8 |
| Eight | 2 | +8 | 27.4 | 64.9 | 69.3 | 75.4 | 84.7 | 87.9 |
| Eight | 2 | +16 | 13.2 | 49.3 | 51.1 | 56.8 | 69.1 | 74.0 |
| Sixteen | 1 | +8 | 12.4 | 29.3 | 30.3 | 48.0 | 64.9 | 54.2 |
| Sixteen | 1 | +16 | 1.8 | 3.1 | 7.2 | 16.3 | 29.9 | 16.2 |
| Sixteen | 2 | +8 | 0.0 | 0.1 | 2.2 | 14.0 | 29.1 | 48.4 |
| Sixteen | 2 | +16 | 0.0 | 0.3 | 0.4 | 1.7 | 5.8 | 19.0 |

### Missed detections and fixed reconstructions, 35k–60k (%)

| Forecast | Measure | +8 | +16 | +32 | +64 | +100 |
|---|---|---|---|---|---|---|
| Four | Ball missing | 16.7 | 21.2 | 28.5 | 53.8 | 73.3 |
| Four | Paddle missing | 0.2 | 1.1 | 3.7 | 18.9 | 37.1 |
| Four | Still ball | 0.5 | 0.3 | 0.5 | 0.3 | 0.4 |
| Four | Still paddle | 26.5 | 12.0 | 9.7 | 5.8 | 12.0 |
| Eight | Ball missing | 22.8 | 27.7 | 35.4 | 56.9 | 73.6 |
| Eight | Paddle missing | 0.5 | 1.4 | 4.6 | 16.1 | 33.4 |
| Eight | Still ball | 0.5 | 0.3 | 0.5 | 0.3 | 0.4 |
| Eight | Still paddle | 26.6 | 12.0 | 9.7 | 5.8 | 12.0 |
| Sixteen | Ball missing | 69.1 | 87.3 | 85.9 | 89.3 | 86.3 |
| Sixteen | Paddle missing | 0.6 | 2.7 | 6.4 | 18.5 | 36.0 |
| Sixteen | Still ball | 0.5 | 0.3 | 0.5 | 0.2 | 0.4 |
| Sixteen | Still paddle | 26.5 | 12.0 | 9.7 | 5.9 | 12.0 |

Still gives accuracy within two pixels when each model holds its final reconstruction fixed.

### Pixel RMSE in grey levels, 35k–60k

| Forecast | Method | +8 | +16 | +32 | +64 | +100 |
|---|---|---|---|---|---|---|
| Four | Rollout | 7.02 | 9.06 | 12.10 | 15.98 | 17.95 |
| Four | Still | 15.84 | 18.76 | 19.70 | 20.16 | 19.29 |
| Eight | Rollout | 6.67 | 8.44 | 11.06 | 14.68 | 17.11 |
| Eight | Still | 15.84 | 18.77 | 19.72 | 20.18 | 19.31 |
| Sixteen | Rollout | 7.45 | 8.55 | 10.85 | 14.16 | 16.49 |
| Sixteen | Still | 15.78 | 18.73 | 19.69 | 20.14 | 19.27 |

Each RMSE pools the 256 frames at that offset within one exam, seed and checkpoint before averaging across exams, seeds and checkpoints.

### Distinct eight-frame clips across 256 starts on exam 1001

| Forecast | Seed | 5k | 10k | 15k | 20k | 25k | 30k | 60k | 60k spread |
|---|---|---|---|---|---|---|---|---|---|
| Four | 1 | 256 | 256 | 256 | 256 | 256 | 256 | 256 | 13.54 |
| Four | 2 | 1 | 2 | 1 | 1 | 256 | 256 | 256 | 13.48 |
| Eight | 1 | 256 | 256 | 256 | 256 | 256 | 256 | 256 | 13.38 |
| Eight | 2 | 1 | 2 | 1 | 256 | 256 | 256 | 256 | 13.43 |
| Sixteen | 1 | 256 | 256 | 256 | 256 | 256 | 256 | 256 | 12.94 |
| Sixteen | 2 | 4 | 2 | 1 | 1 | 256 | 256 | 256 | 12.95 |

Spread is the square root of the mean pixel variance across starts over the first eight forecast frames, in grey levels.

### New training runs

| Model | Seed | Parameters | Minutes | Ticks/s | Peak MiB |
|---|---|---|---|---|---|
| Four | 1 | 4,113,156 | 29.9 | 33.4 | 478 |
| Four | 2 | 4,113,156 | 25.6 | 39.0 | 484 |
| Eight | 1 | 4,113,348 | 33.7 | 29.7 | 502 |
| Eight | 2 | 4,113,348 | 27.0 | 37.0 | 504 |
| Sixteen | 1 | 4,113,732 | 29.9 | 33.5 | 558 |
| Sixteen | 2 | 4,113,732 | 26.1 | 38.4 | 562 |

## Verification

We checked initial weights, input streams and saved steps for all six runs. We recounted 288 records with the project reader and checked four comparisons and 24 omissions. There are 1,005 eligible balls at +8 and 1,010 at +16 across the four exams. At 15k, seed 2 of each model gave one distinct eight-frame clip across all 256 starts of exam 1001. At 25k all six runs gave 256 distinct clips. The last six saves are well past that early loss of variety.

An independent reader checked the implementation and another review covered the report. The decision uses the last six scheduled checkpoints. To call a difference in either direction requires at least three percentage points on both seeds in the same three or more exams. Each omission removes the same checkpoint from both sides.

## Next

Test whether the same transformer can improve an eight-frame forecast by revisiting it. Compare the first and last pass inside the same model, then compare the final result with a separately trained single pass.

## Reproduction

Use the [Makefile](Makefile) from this directory. Training uses CUDA PyTorch in `~/venvs/vm-gpu`. The CPU checks and scoring use `../dev/venv`. The run archive is `~/data/research/visual-motor-agent/exp_00171/`. Set `OUT` to a fresh absolute directory for another run.

1. Use a fresh absolute output path `OUT` and run `make test`, then `make -j6 train`. The seeds use separate cards. `make status` reads the latest training logs.
2. Run `make -j6 score`. Setting `FOLLOW=1` lets the CPU workers start during training and wait for each closed checkpoint.
3. Run `make tables`, then `make check` and `make media`.
4. Run `../dev/venv/bin/python -B ../dev/court_compare.py --court "$OUT" --discs "$HOME/data/research/visual-motor-agent/exp_00161"` to print the matched comparisons. The run directories are absolute, as in the Makefile.
5. Run `../dev/venv/bin/python -B ../dev/court_pair_media.py --court "$OUT" --discs "$HOME/data/research/visual-motor-agent/exp_00161" --output "$OUT/videos/eight_worlds.mp4"` for a second movie with the two independently trained Eight models per world at 60k.

The archive includes the source snapshots, checksums, logs, weights and both movies `videos/clip_forecast.mp4` and `videos/eight_worlds.mp4`. Only the small report figures are in Git.
