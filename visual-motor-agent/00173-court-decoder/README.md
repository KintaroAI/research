# vm-00173 — Breakout — A second decoder

**Complete, pending tag · 2026-12-16.** Source pending · [Task 00187](../tasks/00187-court-decoder.md) · [Makefile](Makefile) · [Model](../dev/decoder_wm.py)

**The extra decoder gave a promising average on Breakout, but the two seeds disagreed.** When a second decoder learned changes between consecutive images, the main decoder placed **63.5%** of balls within two pixels at +16. A second decoder trained to repeat the image gave **35.8%**. The original single decoder gave **56.0%**. We average six saves from 35k to 60k.

**One late start explains most of the gap between the two auxiliary targets.** On seed 1, Change led Repeat by 54.8 percentage points at +16. Repeat started the comparison at 0.0% and reached 56.3% by 60k. On seed 2, the six-save gap between these models was just 0.6 points. The +8 comparison had a similar split, 54.2 and 0.5 points.

Against the single decoder, Change gained 17.1 points at +16 on seed 1 and lost 2.1 on seed 2. It missed the two-seed threshold at +8 too. None of the six planned comparisons gave a lead or deficit over all six saves. On Discs the difference between the two auxiliary targets was only about one point in favor of Repeat at both horizons. Neither world establishes that the extra training work helps.

![Ball and paddle accuracy by model and seed](images/forecast.png)

## On the court

The [disc comparison](../00163-second-decoder/README.md) uses the same model changes and training budget. Here a script moves the paddle with a six-tick delay. The model watches the 64 × 64 grey images without acting. The encoder compresses each group of four frames into 1,024 values. The transformer reads 16 tokens per group. Each training sample includes 24 frames of direct context. The forecast continues from predicted grids, with no new images.

Change and Repeat add a second decoder of the same size. Change predicts the signed difference between each frame and its predecessor, shifted and scaled to [0, 1]. Repeat predicts the same image as the first decoder. The second decoder’s reconstruction and forecast losses each enter with weight 0.5. The first predicted change starts at the last observed image. The auxiliary decoder runs only during training for this comparison. We use the main decoder to score both models and compare them with Eight.

We use the 256 regular starts on each open exam (1001 and 3001–3003). The primary measurement asks whether the forecast locates a whole, active ball within two pixels. A missed detection is a miss. A ball during a pause or partly off-screen is excluded. The paddle is scored separately. The final exam stays closed. Two seeds make this an exploratory comparison.

![Two matched court forecasts around a paddle encounter](images/turn.png)

## Comparing the worlds

Each row measures the change from the second method to the first, in percentage points. The disc score tracks food. The court score tracks the ball. Differences are averaged over two seeds, four exams and the six paired checkpoints in each world. The decision tests the unrounded changes on each seed and exam. Parentheses count how many of the six omissions kept the same decision. The objects, backgrounds and visibility rules differ, so the raw levels have different meanings.

| Comparison | Offset | Food (pp) | Decision | Ball (pp) | Decision |
|---|---:|---:|---|---:|---|
| Change minus Repeat | +8 | -1.04 | unresolved (6/6) | +27.34 | unresolved (6/6) |
| Change minus Repeat | +16 | -1.04 | unresolved (6/6) | +27.69 | unresolved (6/6) |
| Change minus Eight | +8 | -0.03 | unresolved (6/6) | +5.56 | unresolved (6/6) |
| Change minus Eight | +16 | -0.37 | unresolved (6/6) | +7.52 | unresolved (6/6) |
| Repeat minus Eight | +8 | +1.01 | unresolved (6/6) | -21.78 | unresolved (6/6) |
| Repeat minus Eight | +16 | +0.67 | unresolved (6/6) | -20.17 | unresolved (5/6) |

## Court measurements

![Ball accuracy across checkpoints, separated by training seed](images/checkpoints.png)

### Ball within two pixels, 35k–60k (%)

| Forecast | +8 | +16 | +32 | +64 | +100 |
|---|---|---|---|---|---|
| Eight | 72.9 | 56.0 | 27.5 | 7.5 | 3.2 |
| Change | 78.4 | 63.5 | 38.5 | 13.9 | 6.3 |
| Repeat | 51.1 | 35.8 | 16.4 | 4.8 | 2.0 |
| Straight line | 20.0 | 6.2 | 0.2 | 0.0 | 0.0 |

### Paddle within two pixels, 35k–60k (%)

| Forecast | +8 | +16 | +32 | +64 | +100 |
|---|---|---|---|---|---|
| Eight | 98.2 | 94.2 | 75.3 | 38.2 | 21.2 |
| Change | 98.5 | 94.5 | 77.2 | 43.0 | 25.1 |
| Repeat | 97.1 | 89.8 | 64.1 | 30.2 | 16.0 |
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
| Change | 1 | 86.8 | 76.9 | 91.6 | 82.6 |
| Change | 2 | 70.1 | 50.1 | 87.7 | 72.1 |
| Repeat | 1 | 32.6 | 22.1 | 74.8 | 56.3 |
| Repeat | 2 | 69.6 | 49.5 | 85.1 | 70.2 |

### Paired ball accuracy differences in percentage points

| Comparison | Tick | Seed 1 | Seed 2 | Decision | Stable |
|---|---|---|---|---|---|
| Change minus Repeat | +8 | +54.2 | +0.5 | unresolved | 6/6 |
| Change minus Repeat | +16 | +54.8 | +0.6 | unresolved | 6/6 |
| Change minus Eight | +8 | +9.3 | +1.8 | unresolved | 6/6 |
| Change minus Eight | +16 | +17.1 | -2.1 | unresolved | 6/6 |
| Repeat minus Eight | +8 | -44.9 | +1.3 | unresolved | 6/6 |
| Repeat minus Eight | +16 | -37.6 | -2.7 | unresolved | 5/6 |

A lead requires at least three points on both seeds in the same three or more exams. Stable counts how often omitting one paired checkpoint preserved the decision.

### Ball accuracy at paired checkpoints (%)

| Forecast | Seed | Tick | 35k | 40k | 45k | 50k | 55k | 60k |
|---|---|---|---|---|---|---|---|---|
| Eight | 1 | +8 | 67.5 | 73.5 | 73.7 | 80.2 | 82.1 | 87.6 |
| Eight | 1 | +16 | 50.9 | 53.6 | 55.0 | 61.7 | 65.5 | 71.8 |
| Eight | 2 | +8 | 27.4 | 64.9 | 69.3 | 75.4 | 84.7 | 87.9 |
| Eight | 2 | +16 | 13.2 | 49.3 | 51.1 | 56.8 | 69.1 | 74.0 |
| Change | 1 | +8 | 82.4 | 83.9 | 84.1 | 88.0 | 90.6 | 91.6 |
| Change | 1 | +16 | 67.6 | 74.9 | 75.6 | 79.6 | 80.9 | 82.6 |
| Change | 2 | +8 | 39.8 | 67.8 | 68.3 | 76.4 | 80.5 | 87.7 |
| Change | 2 | +16 | 20.8 | 47.3 | 38.6 | 56.4 | 65.6 | 72.1 |
| Repeat | 1 | +8 | 0.0 | 0.0 | 15.9 | 41.5 | 63.1 | 74.8 |
| Repeat | 1 | +16 | 0.0 | 0.2 | 5.8 | 27.0 | 43.2 | 56.3 |
| Repeat | 2 | +8 | 47.1 | 70.0 | 59.2 | 74.4 | 81.8 | 85.1 |
| Repeat | 2 | +16 | 25.8 | 48.6 | 35.3 | 52.2 | 65.0 | 70.2 |

### Missed detections and fixed reconstructions, 35k–60k (%)

| Forecast | Measure | +8 | +16 | +32 | +64 | +100 |
|---|---|---|---|---|---|---|
| Eight | Ball missing | 22.8 | 27.7 | 35.4 | 56.9 | 73.6 |
| Eight | Paddle missing | 0.5 | 1.4 | 4.6 | 16.1 | 33.4 |
| Eight | Still ball | 0.5 | 0.3 | 0.5 | 0.3 | 0.4 |
| Eight | Still paddle | 26.6 | 12.0 | 9.7 | 5.8 | 12.0 |
| Change | Ball missing | 17.3 | 19.9 | 24.2 | 44.2 | 60.3 |
| Change | Paddle missing | 0.2 | 1.5 | 4.1 | 14.8 | 29.5 |
| Change | Still ball | 0.5 | 0.3 | 0.5 | 0.3 | 0.4 |
| Change | Still paddle | 26.6 | 11.9 | 9.6 | 5.8 | 12.0 |
| Repeat | Ball missing | 43.6 | 46.3 | 50.8 | 68.7 | 81.1 |
| Repeat | Paddle missing | 0.9 | 2.2 | 5.6 | 21.3 | 44.2 |
| Repeat | Still ball | 0.4 | 0.3 | 0.5 | 0.3 | 0.4 |
| Repeat | Still paddle | 26.6 | 11.9 | 9.7 | 5.9 | 12.0 |

Still gives accuracy within two pixels when each model holds its final reconstruction fixed.

### Pixel RMSE in grey levels, 35k–60k

| Forecast | Method | +8 | +16 | +32 | +64 | +100 |
|---|---|---|---|---|---|---|
| Eight | Rollout | 6.67 | 8.44 | 11.06 | 14.68 | 17.11 |
| Eight | Still | 15.84 | 18.77 | 19.72 | 20.18 | 19.31 |
| Change | Rollout | 6.49 | 8.24 | 10.86 | 14.46 | 17.10 |
| Change | Still | 15.90 | 18.81 | 19.75 | 20.20 | 19.34 |
| Repeat | Rollout | 7.33 | 9.09 | 11.76 | 15.38 | 17.74 |
| Repeat | Still | 15.67 | 18.62 | 19.58 | 20.03 | 19.16 |

Each RMSE pools the 256 frames at that offset within one exam, seed and checkpoint before averaging across exams, seeds and checkpoints.

### Distinct eight-frame clips across 256 starts on exam 1001

| Forecast | Seed | 5k | 10k | 15k | 20k | 25k | 30k | 60k | 60k spread |
|---|---|---|---|---|---|---|---|---|---|
| Eight | 1 | 256 | 256 | 256 | 256 | 256 | 256 | 256 | 13.38 |
| Eight | 2 | 1 | 2 | 1 | 256 | 256 | 256 | 256 | 13.43 |
| Change | 1 | 256 | 256 | 256 | 256 | 256 | 256 | 256 | 13.44 |
| Change | 2 | 1 | 1 | 1 | 256 | 256 | 256 | 256 | 13.37 |
| Repeat | 1 | 1 | 2 | 2 | 1 | 256 | 256 | 256 | 13.23 |
| Repeat | 2 | 2 | 1 | 1 | 256 | 256 | 256 | 256 | 13.36 |

Spread is the square root of the mean pixel variance across starts over the first eight forecast frames, in grey levels.

### New training runs

| Model | Seed | Parameters | Minutes | Ticks/s | Peak MiB |
|---|---|---|---|---|---|
| Change | 1 | 4,820,392 | 31.3 | 32.0 | 559 |
| Change | 2 | 4,820,392 | 31.1 | 32.2 | 563 |
| Repeat | 1 | 4,820,392 | 31.2 | 32.0 | 554 |
| Repeat | 2 | 4,820,392 | 31.2 | 32.1 | 560 |

## Verification

We checked six training runs including the two reference runs from vm-00171. Both additional decoders brought the parameter count to 4,820,392 per model. The project reader recounted 288 records. Of the 36 checkpoint omissions, 35 preserved the unresolved result. Leaving out 35k put Repeat behind Eight at +16. The slower seed 1 Repeat run produced 256 distinct clips across 256 starts on exam 1001 at 25k, even though it still struggled to place the ball later.

An independent reader checked the implementation and another review covered the report. The decision uses the last six scheduled checkpoints. To call a difference in either direction requires at least three percentage points on both seeds in the same three or more exams. Each omission removes the same checkpoint from both sides.

## Next

Keep the single decoder for the reference. To establish a benefit from an additional training target, check whether the difference persists after all runs learn to draw the moving ball.

## Reproduction

Use the [Makefile](Makefile) from this directory. Training uses CUDA PyTorch in `~/venvs/vm-gpu`. The CPU checks and scoring use `../dev/venv`. The run archive is `~/data/research/visual-motor-agent/exp_00173/`. Set `OUT` to a fresh absolute directory for another run.

1. Use a fresh absolute output path `OUT` and run `make test`, then `make -j4 train`. The seeds use separate cards. `make status` reads the latest training logs.
2. Run `make -j4 score`. Setting `FOLLOW=1` lets the CPU workers start during training and wait for each closed checkpoint.
3. Run `make tables`, then `make check` and `make media`. The Eight reference comes from vm-00171.
4. Run `../dev/venv/bin/python -B ../dev/court_compare.py --court "$OUT" --discs "$HOME/data/research/visual-motor-agent/exp_00163"` to print the matched comparisons. The run directories are absolute, as in the Makefile.

The archive includes the source snapshots, checksums, logs, weights and the movie `videos/clip_forecast.mp4`. Only the small report figures are in Git.
