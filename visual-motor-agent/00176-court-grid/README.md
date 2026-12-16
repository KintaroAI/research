# vm-00176 — Breakout — Spatial compression

**Complete, pending tag · 2026-12-16.** Source pending · [Task 00190](../tasks/00190-court-grid.md) · [Makefile](Makefile) · [Model](../dev/grid_wm.py)

**The 2 × 2 representation lost ground in both worlds, even at fixed latent size.** At +16 on Breakout it placed **19.0%** of balls correctly. The original 4 × 4 grid reached **56.0%** and the 8 × 8 grid **54.4%**. These are six-save averages from 35k through 60k. Both larger grids beat the coarsest design on both seeds at +8 and +16. All six checkpoint omissions preserved those results, on Discs as well as Breakout.

**The loss was concentrated on the small moving target.** The reader missed 71.2% of balls at +16 for Coarse and 27.7% for the reference. Coarse still located 92.7% of paddles. Its forecasts varied across starts, and it improved over training. The 60k checkpoint alone placed 41.4% of balls correctly at +16.

Fine trailed the reference at +16 by 4.8 points on seed 1 and led by 1.7 on seed 2. At +100 it reached 5.1%, compared with 3.2% for the reference. That later difference is descriptive. Neither world showed a consistent benefit at the planned horizons from increasing the grid beyond 4 × 4.

![Ball and paddle accuracy by model and seed](images/forecast.png)

## On the court

The [disc comparison](../00166-spatial-compression/README.md) uses the same model changes and training budget. Here a script moves the paddle with a six-tick delay. The model watches the 64 × 64 grey images without acting. The encoder compresses each group of four frames into 1,024 values. The transformer reads 16 tokens per group. Each training sample includes 24 frames of direct context. The forecast continues from predicted grids, with no new images.

Coarse uses a 2 × 2 grid with 256 channels. Fine uses an 8 × 8 grid with 16 channels. Eight uses 4 × 4 × 64. Each arrangement passes 16 tokens of 64 values to the transformer. Changing the native grid also changes the convolutional depth and channel grouping. These runs compare the complete designs at fixed latent size.

We use the 256 regular starts on each open exam (1001 and 3001–3003). The primary measurement asks whether the forecast locates a whole, active ball within two pixels. A missed detection is a miss. A ball during a pause or partly off-screen is excluded. The paddle is scored separately. The final exam stays closed. Two seeds make this an exploratory comparison.

![Two matched court forecasts around a paddle encounter](images/turn.png)

## Comparing the worlds

Each row measures the change from the second method to the first, in percentage points. The disc score tracks food. The court score tracks the ball. Differences are averaged over two seeds, four exams and the six paired checkpoints in each world. The decision tests the unrounded changes on each seed and exam. Parentheses count how many of the six omissions kept the same decision. The objects, backgrounds and visibility rules differ, so the raw levels have different meanings.

| Comparison | Offset | Food (pp) | Decision | Ball (pp) | Decision |
|---|---:|---:|---|---:|---|
| Coarse minus Eight | +8 | -42.72 | behind (6/6) | -44.77 | behind (6/6) |
| Coarse minus Eight | +16 | -17.68 | behind (6/6) | -36.94 | behind (6/6) |
| Fine minus Eight | +8 | -4.85 | unresolved (6/6) | +3.16 | unresolved (6/6) |
| Fine minus Eight | +16 | -3.15 | unresolved (6/6) | -1.55 | unresolved (6/6) |
| Fine minus Coarse | +8 | +37.87 | ahead (6/6) | +47.93 | ahead (6/6) |
| Fine minus Coarse | +16 | +14.54 | ahead (6/6) | +35.39 | ahead (6/6) |

## Court measurements

![Ball accuracy across checkpoints, separated by training seed](images/checkpoints.png)

### Ball within two pixels, 35k–60k (%)

| Forecast | +8 | +16 | +32 | +64 | +100 |
|---|---|---|---|---|---|
| Eight | 72.9 | 56.0 | 27.5 | 7.5 | 3.2 |
| Coarse | 28.1 | 19.0 | 8.8 | 2.2 | 0.7 |
| Fine | 76.0 | 54.4 | 31.4 | 10.6 | 5.1 |
| Straight line | 20.0 | 6.2 | 0.2 | 0.0 | 0.0 |

### Paddle within two pixels, 35k–60k (%)

| Forecast | +8 | +16 | +32 | +64 | +100 |
|---|---|---|---|---|---|
| Eight | 98.2 | 94.2 | 75.3 | 38.2 | 21.2 |
| Coarse | 98.3 | 92.7 | 71.2 | 34.6 | 18.8 |
| Fine | 98.6 | 95.0 | 78.9 | 42.4 | 24.4 |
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
| Eight | 1 | 77.4 | 59.7 | 87.6 | 71.8 |
| Eight | 2 | 68.3 | 52.2 | 87.9 | 74.0 |
| Coarse | 1 | 37.8 | 26.3 | 68.4 | 52.3 |
| Coarse | 2 | 18.4 | 11.8 | 45.8 | 30.5 |
| Fine | 1 | 77.2 | 54.9 | 84.0 | 64.8 |
| Fine | 2 | 74.8 | 54.0 | 84.9 | 69.5 |

### Paired ball accuracy differences in percentage points

| Comparison | Tick | Seed 1 | Seed 2 | Decision | Stable |
|---|---|---|---|---|---|
| Coarse minus Eight | +8 | -39.6 | -49.9 | behind | 6/6 |
| Coarse minus Eight | +16 | -33.4 | -40.4 | behind | 6/6 |
| Fine minus Eight | +8 | -0.2 | +6.5 | unresolved | 6/6 |
| Fine minus Eight | +16 | -4.8 | +1.7 | unresolved | 6/6 |
| Fine minus Coarse | +8 | +39.4 | +56.4 | ahead | 6/6 |
| Fine minus Coarse | +16 | +28.6 | +42.2 | ahead | 6/6 |

A lead requires at least three points on both seeds in the same three or more exams. Stable counts how often omitting one paired checkpoint preserved the decision.

### Ball accuracy at paired checkpoints (%)

| Forecast | Seed | Tick | 35k | 40k | 45k | 50k | 55k | 60k |
|---|---|---|---|---|---|---|---|---|
| Eight | 1 | +8 | 67.5 | 73.5 | 73.7 | 80.2 | 82.1 | 87.6 |
| Eight | 1 | +16 | 50.9 | 53.6 | 55.0 | 61.7 | 65.5 | 71.8 |
| Eight | 2 | +8 | 27.4 | 64.9 | 69.3 | 75.4 | 84.7 | 87.9 |
| Eight | 2 | +16 | 13.2 | 49.3 | 51.1 | 56.8 | 69.1 | 74.0 |
| Coarse | 1 | +8 | 5.3 | 18.2 | 31.6 | 54.5 | 48.7 | 68.4 |
| Coarse | 1 | +16 | 3.0 | 10.3 | 20.5 | 37.9 | 33.9 | 52.3 |
| Coarse | 2 | +8 | 0.0 | 0.1 | 1.3 | 21.9 | 41.2 | 45.8 |
| Coarse | 2 | +16 | 0.1 | 0.0 | 0.5 | 10.5 | 29.2 | 30.5 |
| Fine | 1 | +8 | 65.8 | 71.7 | 75.6 | 83.1 | 83.1 | 84.0 |
| Fine | 1 | +16 | 33.7 | 47.1 | 52.1 | 64.2 | 67.5 | 64.8 |
| Fine | 2 | +8 | 57.7 | 76.2 | 74.3 | 72.0 | 83.8 | 84.9 |
| Fine | 2 | +16 | 32.2 | 52.2 | 52.2 | 50.7 | 67.1 | 69.5 |

### Missed detections and fixed reconstructions, 35k–60k (%)

| Forecast | Measure | +8 | +16 | +32 | +64 | +100 |
|---|---|---|---|---|---|---|
| Eight | Ball missing | 22.8 | 27.7 | 35.4 | 56.9 | 73.6 |
| Eight | Paddle missing | 0.5 | 1.4 | 4.6 | 16.1 | 33.4 |
| Eight | Still ball | 0.5 | 0.3 | 0.5 | 0.3 | 0.4 |
| Eight | Still paddle | 26.6 | 12.0 | 9.7 | 5.8 | 12.0 |
| Coarse | Ball missing | 68.7 | 71.2 | 73.0 | 82.9 | 90.3 |
| Coarse | Paddle missing | 0.1 | 1.5 | 5.4 | 17.1 | 37.4 |
| Coarse | Still ball | 0.2 | 0.2 | 0.4 | 0.2 | 0.3 |
| Coarse | Still paddle | 26.6 | 12.0 | 9.6 | 6.0 | 11.9 |
| Fine | Ball missing | 20.1 | 29.6 | 32.9 | 50.9 | 64.8 |
| Fine | Paddle missing | 0.1 | 1.1 | 4.3 | 13.1 | 28.1 |
| Fine | Still ball | 0.6 | 0.3 | 0.5 | 0.4 | 0.4 |
| Fine | Still paddle | 26.6 | 12.1 | 9.7 | 5.8 | 12.1 |

Still gives accuracy within two pixels when each model holds its final reconstruction fixed.

### Pixel RMSE in grey levels, 35k–60k

| Forecast | Method | +8 | +16 | +32 | +64 | +100 |
|---|---|---|---|---|---|---|
| Eight | Rollout | 6.67 | 8.44 | 11.06 | 14.68 | 17.11 |
| Eight | Still | 15.84 | 18.77 | 19.72 | 20.18 | 19.31 |
| Coarse | Rollout | 7.23 | 8.83 | 11.14 | 14.74 | 17.72 |
| Coarse | Still | 15.33 | 18.35 | 19.32 | 19.79 | 18.90 |
| Fine | Rollout | 6.34 | 8.20 | 10.78 | 14.36 | 16.86 |
| Fine | Still | 16.29 | 19.15 | 20.09 | 20.53 | 19.67 |

Each RMSE pools the 256 frames at that offset within one exam, seed and checkpoint before averaging across exams, seeds and checkpoints.

### Distinct eight-frame clips across 256 starts on exam 1001

| Forecast | Seed | 5k | 10k | 15k | 20k | 25k | 30k | 60k | 60k spread |
|---|---|---|---|---|---|---|---|---|---|
| Eight | 1 | 256 | 256 | 256 | 256 | 256 | 256 | 256 | 13.38 |
| Eight | 2 | 1 | 2 | 1 | 256 | 256 | 256 | 256 | 13.43 |
| Coarse | 1 | 256 | 256 | 256 | 256 | 256 | 256 | 256 | 13.09 |
| Coarse | 2 | 256 | 256 | 256 | 256 | 256 | 256 | 256 | 13.11 |
| Fine | 1 | 256 | 256 | 256 | 256 | 256 | 256 | 256 | 13.43 |
| Fine | 2 | 256 | 256 | 256 | 256 | 256 | 256 | 256 | 13.37 |

Spread is the square root of the mean pixel variance across starts over the first eight forecast frames, in grey levels.

### New training runs

| Model | Seed | Parameters | Minutes | Ticks/s | Peak MiB |
|---|---|---|---|---|---|
| Coarse | 1 | 4,115,572 | 29.8 | 33.5 | 477 |
| Coarse | 2 | 4,115,572 | 27.2 | 36.7 | 468 |
| Fine | 1 | 4,115,284 | 27.2 | 36.7 | 570 |
| Fine | 2 | 4,115,284 | 24.7 | 40.4 | 596 |

## Verification

The comparison covers six training runs, including the original Eight reference from vm-00171. The project reader verified 288 records across four exams. We checked all six paired comparisons and 36 omissions. On the working exam, Coarse produced 256 distinct eight-frame forecasts at all 12 saves for both seeds. The 2 × 2 and 8 × 8 models have 4,115,572 and 4,115,284 parameters respectively, compared with 4,113,348 in the reference.

An independent reader checked the implementation and another review covered the report. The decision uses the last six scheduled checkpoints. To call a difference in either direction requires at least three percentage points on both seeds in the same three or more exams. Each omission removes the same checkpoint from both sides.

## Next

Keep 4 × 4 as the reference for the next comparisons. A separate test could vary the routing between spatial positions and tokens while leaving the convolutions fixed.

## Reproduction

Use the [Makefile](Makefile) from this directory. Training uses CUDA PyTorch in `~/venvs/vm-gpu`. The CPU checks and scoring use `../dev/venv`. The run archive is `~/data/research/visual-motor-agent/exp_00176/`. Set `OUT` to a fresh absolute directory for another run.

1. Use a fresh absolute output path `OUT` and run `make test`, then `make -j4 train`. The seeds use separate cards. `make status` reads the latest training logs.
2. Run `make -j4 score`. Setting `FOLLOW=1` lets the CPU workers start during training and wait for each closed checkpoint.
3. Run `make tables`, then `make check` and `make media`. The Eight reference comes from vm-00171.
4. Run `../dev/venv/bin/python -B ../dev/court_compare.py --court "$OUT" --discs "$HOME/data/research/visual-motor-agent/exp_00166"` to print the matched comparisons. The run directories are absolute, as in the Makefile.

The archive includes the source snapshots, checksums, logs, weights and the movie `videos/clip_forecast.mp4`. Only the small report figures are in Git.
