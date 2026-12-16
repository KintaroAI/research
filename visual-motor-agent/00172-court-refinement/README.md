# vm-00172 — Breakout — Correcting the same forecast

**Complete, pending tag · 2026-12-16.** Source pending · [Task 00186](../tasks/00186-court-refinement.md) · [Makefile](Makefile) · [Model](../dev/refine_wm.py)

**On Breakout, training with four passes helped even when we stopped after one.** Across the six saves from 35k to 60k, Quad located **70.5%** of eligible balls within two pixels at +16. The single-pass reference reached **56.0%**. The gains were 7.3 and 21.7 percentage points by seed. Quad led at +8 as well, 85.5% versus 72.9%. Both leads for the full four passes survived every checkpoint omission. Training with two passes gave 58.3% at +16 and no consistent lead over the reference.

**Most of the difference was already present in the first draft.** With the same Quad weights and one pass per block, +16 accuracy was 70.8%. With two it was 71.3%, and with all four it was 70.5%. None of these differences met the [planned rule](../tasks/00186-court-refinement.md). Across two predicted blocks this means two, four or eight calls. The comparison of QuadFirst with Eight is descriptive. We did not preselect that test or establish that early stopping is equivalent in general.

On Discs the pattern was different. Taking all four passes improved +8 food accuracy by 22.0 points over the first draft. The final output still scored about the same as a separately trained single pass. The [cross-world table](../notes/forecast-worlds.md) separates the change in training from the change in execution.

Quad cost roughly 76 minutes per seed. The earlier Eight runs used the same parameter count and world ticks, with different compute costs and concurrent jobs. The advantage here is at equal exposure. At +100, even Quad only located 5.5% of balls.

![Ball and paddle accuracy by model and seed](images/forecast.png)

## On the court

The [disc comparison](../00162-iterative-refinement/README.md) uses the same model changes and training budget. Here a script moves the paddle with a six-tick delay. The model watches the 64 × 64 grey images without acting. The encoder compresses each group of four frames into 1,024 values. The transformer reads 16 tokens per group. Each training sample includes 24 frames of direct context. The forecast continues from predicted grids, with no new images.

Two makes two calls per eight-frame block. Quad makes four. Each call reuses the same transformer and observed grids. The first call starts from blank future positions. Each later call reads the previous draft and adds a correction to the same two future grids. Every draft contributes equally to both prediction losses. None of these models needs a noise schedule.

The primary comparison is with Eight, the single-pass model trained in [vm-00171](../00171-court-length/README.md). Sixteen from that experiment provides a second reference. TwoFirst and QuadFirst stop after the first pass, and QuadSecond after the second. These use their original model’s weights. We apply the same stopping rule to every eight-frame block, including the second block needed at +16.

We use the 256 regular starts on each open exam (1001 and 3001–3003). The primary measurement asks whether the forecast locates a whole, active ball within two pixels. A missed detection is a miss. A ball during a pause or partly off-screen is excluded. The paddle is scored separately. The final exam stays closed. Two seeds make this an exploratory comparison.

![Two matched court forecasts around a paddle encounter](images/turn.png)

### Three ways to stop the same model

The second movie in `quad_exits/videos/clip_forecast.mp4` uses these three exits on the same histories. The rows below show both seeds of Quad after one, two and four calls per block.

![Quad forecasts at one, two and four calls per block](images/passes.png)

## Comparing the worlds

Each row measures the change from the second method to the first, in percentage points. The disc score tracks food. The court score tracks the ball. Differences are averaged over two seeds, four exams and the six paired checkpoints in each world. The decision tests the unrounded changes on each seed and exam. Parentheses count how many of the six omissions kept the same decision. The objects, backgrounds and visibility rules differ, so the raw levels have different meanings.

| Comparison | Offset | Food (pp) | Decision | Ball (pp) | Decision |
|---|---:|---:|---|---:|---|
| Two minus Eight | +8 | -1.90 | unresolved (6/6) | +2.29 | unresolved (6/6) |
| Two minus Eight | +16 | -1.12 | unresolved (6/6) | +2.27 | unresolved (6/6) |
| Quad minus Eight | +8 | +0.03 | unresolved (6/6) | +12.68 | ahead (6/6) |
| Quad minus Eight | +16 | +0.06 | unresolved (6/6) | +14.50 | ahead (6/6) |
| Two minus Sixteen | +8 | +7.72 | unresolved (6/6) | +47.41 | ahead (6/6) |
| Two minus Sixteen | +16 | +8.48 | unresolved (4/6) | +49.78 | ahead (6/6) |
| Quad minus Sixteen | +8 | +9.64 | unresolved (6/6) | +57.80 | ahead (6/6) |
| Quad minus Sixteen | +16 | +9.66 | ahead (6/6) | +62.01 | ahead (6/6) |
| Two minus TwoFirst | +8 | +1.01 | unresolved (6/6) | -0.47 | unresolved (6/6) |
| Two minus TwoFirst | +16 | +0.81 | unresolved (6/6) | -0.75 | unresolved (6/6) |
| Quad minus QuadFirst | +8 | +22.03 | ahead (6/6) | +0.41 | unresolved (6/6) |
| Quad minus QuadFirst | +16 | +12.98 | ahead (6/6) | -0.35 | unresolved (6/6) |
| Quad minus QuadSecond | +8 | +0.31 | unresolved (6/6) | +0.07 | unresolved (6/6) |
| Quad minus QuadSecond | +16 | +1.33 | unresolved (6/6) | -0.83 | unresolved (6/6) |
| QuadSecond minus QuadFirst | +8 | +21.72 | ahead (6/6) | +0.34 | unresolved (6/6) |
| QuadSecond minus QuadFirst | +16 | +11.65 | ahead (6/6) | +0.49 | unresolved (6/6) |

## Court measurements

![Ball accuracy across checkpoints, separated by training seed](images/checkpoints.png)

### Ball within two pixels, 35k–60k (%)

| Forecast | +8 | +16 | +32 | +64 | +100 |
|---|---|---|---|---|---|
| Eight | 72.9 | 56.0 | 27.5 | 7.5 | 3.2 |
| Sixteen | 27.7 | 8.5 | 5.9 | 1.6 | 1.3 |
| Two | 75.2 | 58.3 | 31.5 | 10.0 | 4.3 |
| Quad | 85.5 | 70.5 | 39.7 | 13.4 | 5.5 |
| TwoFirst | 75.6 | 59.0 | 32.0 | 10.4 | 4.3 |
| QuadFirst | 85.1 | 70.8 | 39.6 | 12.9 | 5.6 |
| QuadSecond | 85.5 | 71.3 | 40.5 | 13.5 | 5.8 |
| Straight line | 20.0 | 6.2 | 0.2 | 0.0 | 0.0 |

### Paddle within two pixels, 35k–60k (%)

| Forecast | +8 | +16 | +32 | +64 | +100 |
|---|---|---|---|---|---|
| Eight | 98.2 | 94.2 | 75.3 | 38.2 | 21.2 |
| Sixteen | 96.5 | 89.4 | 68.0 | 35.8 | 19.3 |
| Two | 98.7 | 94.6 | 75.8 | 39.4 | 22.3 |
| Quad | 99.0 | 95.6 | 80.1 | 41.7 | 22.5 |
| TwoFirst | 98.7 | 94.6 | 75.8 | 39.9 | 22.4 |
| QuadFirst | 98.9 | 95.4 | 79.7 | 41.2 | 22.6 |
| QuadSecond | 99.0 | 95.6 | 80.1 | 41.7 | 22.9 |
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
| Sixteen | 1 | 39.9 | 12.4 | 54.2 | 16.2 |
| Sixteen | 2 | 15.6 | 4.5 | 48.4 | 19.0 |
| Two | 1 | 83.2 | 67.4 | 89.5 | 74.2 |
| Two | 2 | 67.1 | 49.1 | 84.1 | 68.2 |
| Quad | 1 | 83.1 | 67.0 | 91.9 | 80.7 |
| Quad | 2 | 88.0 | 74.0 | 91.5 | 81.1 |
| TwoFirst | 1 | 83.3 | 67.9 | 89.5 | 74.6 |
| TwoFirst | 2 | 67.9 | 50.1 | 84.2 | 68.6 |
| QuadFirst | 1 | 81.8 | 66.7 | 91.2 | 80.7 |
| QuadFirst | 2 | 88.5 | 75.0 | 91.6 | 81.5 |
| QuadSecond | 1 | 82.5 | 67.9 | 91.1 | 80.3 |
| QuadSecond | 2 | 88.4 | 74.8 | 91.6 | 81.5 |

### Paired ball accuracy differences in percentage points

| Comparison | Tick | Seed 1 | Seed 2 | Decision | Stable |
|---|---|---|---|---|---|
| Two minus Eight | +8 | +5.8 | -1.2 | unresolved | 6/6 |
| Two minus Eight | +16 | +7.7 | -3.1 | unresolved | 6/6 |
| Quad minus Eight | +8 | +5.7 | +19.7 | ahead | 6/6 |
| Quad minus Eight | +16 | +7.3 | +21.7 | ahead | 6/6 |
| Two minus Sixteen | +8 | +43.3 | +51.5 | ahead | 6/6 |
| Two minus Sixteen | +16 | +55.0 | +44.6 | ahead | 6/6 |
| Quad minus Sixteen | +8 | +43.2 | +72.4 | ahead | 6/6 |
| Quad minus Sixteen | +16 | +54.6 | +69.4 | ahead | 6/6 |
| Two minus TwoFirst | +8 | -0.2 | -0.8 | unresolved | 6/6 |
| Two minus TwoFirst | +16 | -0.5 | -1.0 | unresolved | 6/6 |
| Quad minus QuadFirst | +8 | +1.3 | -0.5 | unresolved | 6/6 |
| Quad minus QuadFirst | +16 | +0.3 | -1.0 | unresolved | 6/6 |
| Quad minus QuadSecond | +8 | +0.5 | -0.4 | unresolved | 6/6 |
| Quad minus QuadSecond | +16 | -0.8 | -0.8 | unresolved | 6/6 |
| QuadSecond minus QuadFirst | +8 | +0.8 | -0.1 | unresolved | 6/6 |
| QuadSecond minus QuadFirst | +16 | +1.1 | -0.2 | unresolved | 6/6 |

A lead requires at least three points on both seeds in the same three or more exams. Stable counts how often omitting one paired checkpoint preserved the decision.

### Ball accuracy at paired checkpoints (%)

| Forecast | Seed | Tick | 35k | 40k | 45k | 50k | 55k | 60k |
|---|---|---|---|---|---|---|---|---|
| Eight | 1 | +8 | 67.5 | 73.5 | 73.7 | 80.2 | 82.1 | 87.6 |
| Eight | 1 | +16 | 50.9 | 53.6 | 55.0 | 61.7 | 65.5 | 71.8 |
| Eight | 2 | +8 | 27.4 | 64.9 | 69.3 | 75.4 | 84.7 | 87.9 |
| Eight | 2 | +16 | 13.2 | 49.3 | 51.1 | 56.8 | 69.1 | 74.0 |
| Sixteen | 1 | +8 | 12.4 | 29.3 | 30.3 | 48.0 | 64.9 | 54.2 |
| Sixteen | 1 | +16 | 1.8 | 3.1 | 7.2 | 16.3 | 29.9 | 16.2 |
| Sixteen | 2 | +8 | 0.0 | 0.1 | 2.2 | 14.0 | 29.1 | 48.4 |
| Sixteen | 2 | +16 | 0.0 | 0.3 | 0.4 | 1.7 | 5.8 | 19.0 |
| Two | 1 | +8 | 79.6 | 80.1 | 77.1 | 86.3 | 86.6 | 89.5 |
| Two | 1 | +16 | 59.5 | 61.8 | 63.0 | 69.9 | 76.0 | 74.2 |
| Two | 2 | +8 | 36.0 | 64.2 | 60.5 | 74.5 | 83.4 | 84.1 |
| Two | 2 | +16 | 22.0 | 47.6 | 34.2 | 55.8 | 66.9 | 68.2 |
| Quad | 1 | +8 | 74.5 | 80.6 | 76.6 | 87.5 | 87.4 | 91.9 |
| Quad | 1 | +16 | 52.9 | 58.9 | 59.1 | 76.7 | 73.9 | 80.7 |
| Quad | 2 | +8 | 81.2 | 85.7 | 88.1 | 90.0 | 91.3 | 91.5 |
| Quad | 2 | +16 | 61.1 | 70.0 | 72.6 | 77.7 | 81.3 | 81.1 |
| TwoFirst | 1 | +8 | 80.0 | 80.2 | 77.4 | 86.2 | 86.8 | 89.5 |
| TwoFirst | 1 | +16 | 59.9 | 62.8 | 63.3 | 70.6 | 76.2 | 74.6 |
| TwoFirst | 2 | +8 | 39.0 | 64.5 | 61.6 | 74.8 | 83.4 | 84.2 |
| TwoFirst | 2 | +16 | 24.2 | 47.7 | 36.2 | 55.8 | 68.2 | 68.6 |
| QuadFirst | 1 | +8 | 72.8 | 79.8 | 76.8 | 84.5 | 85.5 | 91.2 |
| QuadFirst | 1 | +16 | 52.1 | 57.8 | 61.9 | 74.3 | 73.6 | 80.7 |
| QuadFirst | 2 | +8 | 82.1 | 86.7 | 88.4 | 90.3 | 91.7 | 91.6 |
| QuadFirst | 2 | +16 | 63.0 | 71.5 | 73.5 | 78.1 | 82.3 | 81.5 |
| QuadSecond | 1 | +8 | 74.1 | 80.6 | 76.6 | 86.4 | 86.5 | 91.1 |
| QuadSecond | 1 | +16 | 54.4 | 60.3 | 60.8 | 77.3 | 74.1 | 80.3 |
| QuadSecond | 2 | +8 | 82.0 | 86.5 | 88.3 | 90.3 | 91.5 | 91.6 |
| QuadSecond | 2 | +16 | 62.6 | 71.3 | 73.3 | 78.1 | 82.1 | 81.5 |

### Missed detections and fixed reconstructions, 35k–60k (%)

| Forecast | Measure | +8 | +16 | +32 | +64 | +100 |
|---|---|---|---|---|---|---|
| Eight | Ball missing | 22.8 | 27.7 | 35.4 | 56.9 | 73.6 |
| Eight | Paddle missing | 0.5 | 1.4 | 4.6 | 16.1 | 33.4 |
| Eight | Still ball | 0.5 | 0.3 | 0.5 | 0.3 | 0.4 |
| Eight | Still paddle | 26.6 | 12.0 | 9.7 | 5.8 | 12.0 |
| Sixteen | Ball missing | 69.1 | 87.3 | 85.9 | 89.3 | 86.3 |
| Sixteen | Paddle missing | 0.6 | 2.7 | 6.4 | 18.5 | 36.0 |
| Sixteen | Still ball | 0.5 | 0.3 | 0.5 | 0.2 | 0.4 |
| Sixteen | Still paddle | 26.5 | 12.0 | 9.7 | 5.9 | 12.0 |
| Two | Ball missing | 20.6 | 23.6 | 29.1 | 50.5 | 67.2 |
| Two | Paddle missing | 0.1 | 1.2 | 3.8 | 14.2 | 31.0 |
| Two | Still ball | 0.5 | 0.3 | 0.5 | 0.3 | 0.4 |
| Two | Still paddle | 26.5 | 12.0 | 9.7 | 5.8 | 12.0 |
| Quad | Ball missing | 10.8 | 13.5 | 17.8 | 38.1 | 60.1 |
| Quad | Paddle missing | 0.1 | 1.0 | 3.5 | 12.1 | 28.0 |
| Quad | Still ball | 0.6 | 0.3 | 0.6 | 0.3 | 0.4 |
| Quad | Still paddle | 26.5 | 12.0 | 9.6 | 5.8 | 12.0 |
| TwoFirst | Ball missing | 20.1 | 22.9 | 28.7 | 50.4 | 67.3 |
| TwoFirst | Paddle missing | 0.1 | 1.1 | 3.8 | 14.3 | 30.8 |
| TwoFirst | Still ball | 0.5 | 0.3 | 0.5 | 0.3 | 0.4 |
| TwoFirst | Still paddle | 26.5 | 12.0 | 9.7 | 5.8 | 12.0 |
| QuadFirst | Ball missing | 11.6 | 14.3 | 19.5 | 40.4 | 62.2 |
| QuadFirst | Paddle missing | 0.2 | 1.1 | 4.1 | 13.0 | 30.2 |
| QuadFirst | Still ball | 0.6 | 0.3 | 0.6 | 0.3 | 0.4 |
| QuadFirst | Still paddle | 26.5 | 12.0 | 9.6 | 5.8 | 12.0 |
| QuadSecond | Ball missing | 11.2 | 13.5 | 18.3 | 38.5 | 60.4 |
| QuadSecond | Paddle missing | 0.1 | 1.0 | 3.6 | 12.2 | 28.5 |
| QuadSecond | Still ball | 0.6 | 0.3 | 0.6 | 0.3 | 0.4 |
| QuadSecond | Still paddle | 26.5 | 12.0 | 9.6 | 5.8 | 12.0 |

Still gives accuracy within two pixels when each model holds its final reconstruction fixed.

### Pixel RMSE in grey levels, 35k–60k

| Forecast | Method | +8 | +16 | +32 | +64 | +100 |
|---|---|---|---|---|---|---|
| Eight | Rollout | 6.67 | 8.44 | 11.06 | 14.68 | 17.11 |
| Eight | Still | 15.84 | 18.77 | 19.72 | 20.18 | 19.31 |
| Sixteen | Rollout | 7.45 | 8.55 | 10.85 | 14.16 | 16.49 |
| Sixteen | Still | 15.78 | 18.73 | 19.69 | 20.14 | 19.27 |
| Two | Rollout | 6.55 | 8.39 | 11.07 | 14.82 | 17.23 |
| Two | Still | 15.82 | 18.77 | 19.72 | 20.17 | 19.30 |
| Quad | Rollout | 6.34 | 8.14 | 10.83 | 14.55 | 17.25 |
| Quad | Still | 15.93 | 18.86 | 19.81 | 20.26 | 19.39 |
| TwoFirst | Rollout | 6.55 | 8.40 | 11.07 | 14.82 | 17.34 |
| TwoFirst | Still | 15.82 | 18.77 | 19.72 | 20.17 | 19.30 |
| QuadFirst | Rollout | 6.31 | 8.12 | 10.78 | 14.45 | 17.07 |
| QuadFirst | Still | 15.93 | 18.86 | 19.81 | 20.26 | 19.39 |
| QuadSecond | Rollout | 6.30 | 8.11 | 10.78 | 14.48 | 17.17 |
| QuadSecond | Still | 15.93 | 18.86 | 19.81 | 20.26 | 19.39 |

Each RMSE pools the 256 frames at that offset within one exam, seed and checkpoint before averaging across exams, seeds and checkpoints.

### Distinct eight-frame clips across 256 starts on exam 1001

| Forecast | Seed | 5k | 10k | 15k | 20k | 25k | 30k | 60k | 60k spread |
|---|---|---|---|---|---|---|---|---|---|
| Eight | 1 | 256 | 256 | 256 | 256 | 256 | 256 | 256 | 13.38 |
| Eight | 2 | 1 | 2 | 1 | 256 | 256 | 256 | 256 | 13.43 |
| Sixteen | 1 | 256 | 256 | 256 | 256 | 256 | 256 | 256 | 12.94 |
| Sixteen | 2 | 4 | 2 | 1 | 1 | 256 | 256 | 256 | 12.95 |
| Two | 1 | 256 | 256 | 256 | 256 | 256 | 256 | 256 | 13.42 |
| Two | 2 | 9 | 1 | 1 | 256 | 256 | 256 | 256 | 13.29 |
| Quad | 1 | 3 | 1 | 256 | 256 | 256 | 256 | 256 | 13.45 |
| Quad | 2 | 4 | 2 | 256 | 256 | 256 | 256 | 256 | 13.53 |
| TwoFirst | 1 | 256 | 256 | 256 | 256 | 256 | 256 | 256 | 13.43 |
| TwoFirst | 2 | 2 | 1 | 1 | 256 | 256 | 256 | 256 | 13.31 |
| QuadFirst | 1 | 2 | 8 | 256 | 256 | 256 | 256 | 256 | 13.45 |
| QuadFirst | 2 | 2 | 2 | 256 | 256 | 256 | 256 | 256 | 13.55 |
| QuadSecond | 1 | 6 | 8 | 256 | 256 | 256 | 256 | 256 | 13.44 |
| QuadSecond | 2 | 1 | 1 | 256 | 256 | 256 | 256 | 256 | 13.54 |

Spread is the square root of the mean pixel variance across starts over the first eight forecast frames, in grey levels.

### New training runs

| Model | Seed | Parameters | Minutes | Ticks/s | Peak MiB |
|---|---|---|---|---|---|
| Two | 1 | 4,113,348 | 46.4 | 21.6 | 587 |
| Two | 2 | 4,113,348 | 44.6 | 22.4 | 589 |
| Quad | 1 | 4,113,348 | 76.2 | 13.1 | 756 |
| Quad | 2 | 4,113,348 | 76.3 | 13.1 | 761 |

## Verification

The project reader recounted 672 records across seven evaluation labels, two seeds, four exams and 12 checkpoints. We checked the initial weights and streams, the mapping of early exits to checkpoints and the 16 comparisons with 96 omissions. The four newly trained models and the four reference runs supplied all seven labels per seed. Both movies show the same four scenes at 60k.

An independent reader checked the implementation and another review covered the report. The decision uses the last six scheduled checkpoints. To call a difference in either direction requires at least three percentage points on both seeds in the same three or more exams. Each omission removes the same checkpoint from both sides.

## Next

Before paying for extra inference passes, test whether the strong first draft of the four-pass model persists in longer training. Compare equal training time as well as equal numbers of observed frames.

## Reproduction

Use the [Makefile](Makefile) from this directory. Training uses CUDA PyTorch in `~/venvs/vm-gpu`. The CPU checks and scoring use `../dev/venv`. The run archive is `~/data/research/visual-motor-agent/exp_00172/`. Set `OUT` to a fresh absolute directory for another run.

1. Use a fresh absolute output path `OUT` and run `make test`, then `make -j4 train`. The seeds use separate cards. `make status` reads the latest training logs.
2. Run `make -j10 score`. Setting `FOLLOW=1` lets the CPU workers start during training and wait for each closed checkpoint.
3. Run `make tables`, then `make check` and `make media`. The Eight and Sixteen references come from vm-00171.
4. Run `../dev/venv/bin/python -B ../dev/court_compare.py --court "$OUT" --discs "$HOME/data/research/visual-motor-agent/exp_00162"` to print the matched comparisons. The run directories are absolute, as in the Makefile.
5. To compare the exits of one model, run the following after `make tables`. The additional movie is `quad_exits/videos/clip_forecast.mp4`.

```sh
mkdir -p "$OUT/quad_exits"
cp "$OUT/court.npz" "$OUT/quad_exits/"
OMP_NUM_THREADS=6 ../dev/venv/bin/python -B ../dev/court_media.py \
  --out "$OUT/quad_exits" --arms QuadFirst="$OUT" QuadSecond="$OUT" Quad="$OUT" \
  --steps 35000 40000 45000 50000 55000 60000
```

The archive includes the source snapshots, checksums, logs, weights and the movie `videos/clip_forecast.mp4`. Only the small report figures are in Git.
