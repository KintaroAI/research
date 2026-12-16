# vm-00177 — Breakout — Masking and noise

**Complete, pending tag · 2026-12-16.** Source pending · [Task 00191](../tasks/00191-court-regularization.md) · [Makefile](Makefile) · [Model](../dev/regular_wm.py)

**Masking helped in both worlds on clean video.** Hiding a random fraction of the transformer’s observed tokens during training improved Breakout ball accuracy from **72.9% to 84.9% at +8** and **56.0% to 72.1% at +16**. On [Discs](../00167-input-regularization/README.md), food accuracy rose from 60.3% to 65.6% at +8 and from 19.9% to 24.6% at +16. We use the six saves from 35k to 60k. The leads over Eight survived all six checkpoint omissions at both offsets in both worlds.

At +16 the two Breakout seeds improved by 14.4 and 17.7 percentage points. The reader missed 13.0% of eligible balls entirely, down from 27.7%. Mask also beat Jitter at both offsets on the court. Jitter alone gained 8.7 points over Eight at +16 on one seed and lost 37.7 on the other.

**The size of the gain changed with training.** At 60k alone, Mask reached 79.9% at +16 and Eight 72.9%. On seed 2, the gap at this last save was under three points. The six-save lead is evidence for this training budget. Whether it persists over longer runs is open. At +100 the six-save ball score was still just 6.0%.

![Ball and paddle accuracy by model and seed](images/forecast.png)

## On the court

The [disc comparison](../00167-input-regularization/README.md) uses the same model changes and training budget. Here a script moves the paddle with a six-tick delay. The model watches the 64 × 64 grey images without acting. The encoder compresses each group of four frames into 1,024 values. The transformer reads 16 tokens per group. Each training sample includes 24 frames of direct context. The forecast continues from predicted grids, with no new images.

Mask independently zeros each observed token with probability 1/16. Jitter adds Gaussian noise with standard deviation 0.05. We compare clean forecasts with Eight and with one another. A second check at 60k perturbs only the six initial grids of each model, with the same random draws for all three and the same draws as in the disc test. We check changes in position accuracy and pixel error at +8 and +16 compared with each model’s clean score.

We use the 256 regular starts on each open exam (1001 and 3001–3003). The primary measurement asks whether the forecast locates a whole, active ball within two pixels. A missed detection is a miss. A ball during a pause or partly off-screen is excluded. The paddle is scored separately. The final exam stays closed. Two seeds make this an exploratory comparison.

![Two matched court forecasts around a paddle encounter](images/turn.png)

## What happens when inputs are missing at test time

The training mask applies to the transformer’s input and the grid used as the starting point for its prediction. The reconstruction path and targets stay clean. Under the normal scoring procedure every method receives all the observed tokens.

As an additional test, we hid tokens at evaluation. At +16 the masked input reduced the reference model’s ball accuracy by 46.24 and 17.62 points on the two seeds. For the model trained with masking, the drops were **1.39 and 0.89 points**. These figures pool eligible balls across recordings at 60k. They can differ slightly from the main table’s equal-exam means.

### Court input tests at 60k

Each row pools four exams. Changes are relative to the clean input for the same model. The last column for each measure subtracts the corresponding change for Eight. Position changes are in percentage points. Pixel error is RMSE in grey levels.

| Model | Seed | Input | Tick | Balls | Ball | Change | vs Eight | Paddle | Change | vs Eight | RMSE | Change | vs Eight |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Eight | 1 | clean | +8 | 1005 | 87.56% | +0.00 | +0.00 | 98.83% | +0.00 | +0.00 | 6.364 | +0.000 | +0.000 |
| Eight | 1 | clean | +16 | 1010 | 71.78% | +0.00 | +0.00 | 95.41% | +0.00 | +0.00 | 8.167 | +0.000 | +0.000 |
| Eight | 1 | mask | +8 | 1005 | 38.21% | -49.35 | +0.00 | 92.29% | -6.54 | +0.00 | 8.893 | +2.529 | +0.000 |
| Eight | 1 | mask | +16 | 1010 | 25.54% | -46.24 | +0.00 | 83.11% | -12.30 | +0.00 | 10.347 | +2.179 | +0.000 |
| Eight | 1 | jitter | +8 | 1005 | 87.46% | -0.10 | +0.00 | 98.83% | +0.00 | +0.00 | 6.375 | +0.011 | +0.000 |
| Eight | 1 | jitter | +16 | 1010 | 71.58% | -0.20 | +0.00 | 95.31% | -0.10 | +0.00 | 8.166 | -0.001 | +0.000 |
| Eight | 2 | clean | +8 | 1005 | 87.96% | +0.00 | +0.00 | 99.12% | +0.00 | +0.00 | 6.300 | +0.000 | +0.000 |
| Eight | 2 | clean | +16 | 1010 | 73.96% | +0.00 | +0.00 | 95.61% | +0.00 | +0.00 | 8.149 | +0.000 | +0.000 |
| Eight | 2 | mask | +8 | 1005 | 71.84% | -16.12 | +0.00 | 96.68% | -2.44 | +0.00 | 7.311 | +1.011 | +0.000 |
| Eight | 2 | mask | +16 | 1010 | 56.34% | -17.62 | +0.00 | 90.72% | -4.88 | +0.00 | 9.288 | +1.139 | +0.000 |
| Eight | 2 | jitter | +8 | 1005 | 87.86% | -0.10 | +0.00 | 99.12% | +0.00 | +0.00 | 6.330 | +0.030 | +0.000 |
| Eight | 2 | jitter | +16 | 1010 | 73.37% | -0.59 | +0.00 | 95.51% | -0.10 | +0.00 | 8.169 | +0.020 | +0.000 |
| Mask | 1 | clean | +8 | 1005 | 91.54% | +0.00 | +0.00 | 99.51% | +0.00 | +0.00 | 5.887 | +0.000 | +0.000 |
| Mask | 1 | clean | +16 | 1010 | 82.97% | +0.00 | +0.00 | 96.97% | +0.00 | +0.00 | 7.632 | +0.000 | +0.000 |
| Mask | 1 | mask | +8 | 1005 | 90.15% | -1.39 | +47.96 | 99.61% | +0.10 | +6.64 | 6.023 | +0.136 | -2.393 |
| Mask | 1 | mask | +16 | 1010 | 81.58% | -1.39 | +44.85 | 96.68% | -0.29 | +12.01 | 7.741 | +0.108 | -2.071 |
| Mask | 1 | jitter | +8 | 1005 | 91.24% | -0.30 | -0.20 | 99.51% | +0.00 | +0.00 | 5.900 | +0.013 | +0.002 |
| Mask | 1 | jitter | +16 | 1010 | 82.28% | -0.69 | -0.50 | 96.97% | +0.00 | +0.10 | 7.628 | -0.004 | -0.003 |
| Mask | 2 | clean | +8 | 1005 | 91.14% | +0.00 | +0.00 | 99.32% | +0.00 | +0.00 | 6.119 | +0.000 | +0.000 |
| Mask | 2 | clean | +16 | 1010 | 76.83% | +0.00 | +0.00 | 95.80% | +0.00 | +0.00 | 8.165 | +0.000 | +0.000 |
| Mask | 2 | mask | +8 | 1005 | 89.85% | -1.29 | +14.83 | 99.32% | +0.00 | +2.44 | 6.210 | +0.092 | -0.919 |
| Mask | 2 | mask | +16 | 1010 | 75.94% | -0.89 | +16.73 | 95.61% | -0.20 | +4.69 | 8.266 | +0.101 | -1.038 |
| Mask | 2 | jitter | +8 | 1005 | 91.54% | +0.40 | +0.50 | 99.32% | +0.00 | +0.00 | 6.121 | +0.002 | -0.027 |
| Mask | 2 | jitter | +16 | 1010 | 76.63% | -0.20 | +0.40 | 95.61% | -0.20 | -0.10 | 8.170 | +0.006 | -0.014 |
| Jitter | 1 | clean | +8 | 1005 | 89.25% | +0.00 | +0.00 | 99.32% | +0.00 | +0.00 | 6.078 | +0.000 | +0.000 |
| Jitter | 1 | clean | +16 | 1010 | 78.02% | +0.00 | +0.00 | 95.90% | +0.00 | +0.00 | 7.853 | +0.000 | +0.000 |
| Jitter | 1 | mask | +8 | 1005 | 77.21% | -12.04 | +37.31 | 97.95% | -1.37 | +5.18 | 6.966 | +0.888 | -1.641 |
| Jitter | 1 | mask | +16 | 1010 | 63.27% | -14.75 | +31.49 | 94.43% | -1.46 | +10.84 | 8.737 | +0.884 | -1.296 |
| Jitter | 1 | jitter | +8 | 1005 | 90.05% | +0.80 | +0.90 | 99.32% | +0.00 | +0.00 | 6.093 | +0.014 | +0.003 |
| Jitter | 1 | jitter | +16 | 1010 | 78.02% | +0.00 | +0.20 | 96.00% | +0.10 | +0.20 | 7.857 | +0.004 | +0.005 |
| Jitter | 2 | clean | +8 | 1005 | 63.58% | +0.00 | +0.00 | 97.66% | +0.00 | +0.00 | 6.842 | +0.000 | +0.000 |
| Jitter | 2 | clean | +16 | 1010 | 46.04% | +0.00 | +0.00 | 94.63% | +0.00 | +0.00 | 8.382 | +0.000 | +0.000 |
| Jitter | 2 | mask | +8 | 1005 | 39.60% | -23.98 | -7.86 | 92.77% | -4.88 | -2.44 | 8.012 | +1.170 | +0.159 |
| Jitter | 2 | mask | +16 | 1010 | 26.14% | -19.90 | -2.28 | 84.96% | -9.67 | -4.79 | 9.550 | +1.168 | +0.030 |
| Jitter | 2 | jitter | +8 | 1005 | 62.69% | -0.90 | -0.80 | 97.56% | -0.10 | -0.10 | 6.860 | +0.017 | -0.013 |
| Jitter | 2 | jitter | +16 | 1010 | 46.93% | +0.89 | +1.49 | 94.24% | -0.39 | -0.29 | 8.404 | +0.022 | +0.002 |

## Comparing the worlds

Each row measures the change from the second method to the first, in percentage points. The disc score tracks food. The court score tracks the ball. Differences are averaged over two seeds, four exams and the six paired checkpoints in each world. The decision tests the unrounded changes on each seed and exam. Parentheses count how many of the six omissions kept the same decision. The objects, backgrounds and visibility rules differ, so the raw levels have different meanings.

| Comparison | Offset | Food (pp) | Decision | Ball (pp) | Decision |
|---|---:|---:|---|---:|---|
| Mask minus Eight | +8 | +5.24 | ahead (6/6) | +12.05 | ahead (6/6) |
| Mask minus Eight | +16 | +4.72 | ahead (6/6) | +16.06 | ahead (6/6) |
| Jitter minus Eight | +8 | +0.71 | unresolved (6/6) | -21.18 | unresolved (6/6) |
| Jitter minus Eight | +16 | +0.14 | unresolved (6/6) | -14.48 | unresolved (6/6) |
| Mask minus Jitter | +8 | +4.53 | unresolved (6/6) | +33.23 | ahead (6/6) |
| Mask minus Jitter | +16 | +4.58 | unresolved (6/6) | +30.54 | ahead (6/6) |

## Court measurements

![Ball accuracy across checkpoints, separated by training seed](images/checkpoints.png)

### Ball within two pixels, 35k–60k (%)

| Forecast | +8 | +16 | +32 | +64 | +100 |
|---|---|---|---|---|---|
| Eight | 72.9 | 56.0 | 27.5 | 7.5 | 3.2 |
| Mask | 84.9 | 72.1 | 41.0 | 13.7 | 6.0 |
| Jitter | 51.7 | 41.5 | 23.4 | 7.8 | 3.5 |
| Straight line | 20.0 | 6.2 | 0.2 | 0.0 | 0.0 |

### Paddle within two pixels, 35k–60k (%)

| Forecast | +8 | +16 | +32 | +64 | +100 |
|---|---|---|---|---|---|
| Eight | 98.2 | 94.2 | 75.3 | 38.2 | 21.2 |
| Mask | 99.2 | 95.7 | 81.4 | 42.0 | 22.9 |
| Jitter | 97.3 | 88.5 | 66.6 | 33.1 | 17.6 |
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
| Mask | 1 | 86.7 | 74.1 | 91.5 | 83.0 |
| Mask | 2 | 83.1 | 70.0 | 91.1 | 76.8 |
| Jitter | 1 | 81.6 | 68.4 | 89.3 | 78.0 |
| Jitter | 2 | 21.7 | 14.6 | 63.6 | 46.0 |

### Paired ball accuracy differences in percentage points

| Comparison | Tick | Seed 1 | Seed 2 | Decision | Stable |
|---|---|---|---|---|---|
| Mask minus Eight | +8 | +9.3 | +14.8 | ahead | 6/6 |
| Mask minus Eight | +16 | +14.4 | +17.7 | ahead | 6/6 |
| Jitter minus Eight | +8 | +4.2 | -46.6 | unresolved | 6/6 |
| Jitter minus Eight | +16 | +8.7 | -37.7 | unresolved | 6/6 |
| Mask minus Jitter | +8 | +5.1 | +61.4 | ahead | 6/6 |
| Mask minus Jitter | +16 | +5.7 | +55.4 | ahead | 6/6 |

A lead requires at least three points on both seeds in the same three or more exams. Stable counts how often omitting one paired checkpoint preserved the decision.

### Ball accuracy at paired checkpoints (%)

| Forecast | Seed | Tick | 35k | 40k | 45k | 50k | 55k | 60k |
|---|---|---|---|---|---|---|---|---|
| Eight | 1 | +8 | 67.5 | 73.5 | 73.7 | 80.2 | 82.1 | 87.6 |
| Eight | 1 | +16 | 50.9 | 53.6 | 55.0 | 61.7 | 65.5 | 71.8 |
| Eight | 2 | +8 | 27.4 | 64.9 | 69.3 | 75.4 | 84.7 | 87.9 |
| Eight | 2 | +16 | 13.2 | 49.3 | 51.1 | 56.8 | 69.1 | 74.0 |
| Mask | 1 | +8 | 79.9 | 84.7 | 85.1 | 87.8 | 91.4 | 91.5 |
| Mask | 1 | +16 | 60.8 | 71.7 | 71.1 | 75.2 | 83.0 | 83.0 |
| Mask | 2 | +8 | 73.9 | 78.6 | 79.4 | 85.8 | 89.7 | 91.1 |
| Mask | 2 | +16 | 59.2 | 62.7 | 68.7 | 73.2 | 79.3 | 76.8 |
| Jitter | 1 | +8 | 70.2 | 75.9 | 81.1 | 86.6 | 86.7 | 89.3 |
| Jitter | 1 | +16 | 54.5 | 62.8 | 68.4 | 72.3 | 74.6 | 78.0 |
| Jitter | 2 | +8 | 0.0 | 0.0 | 0.0 | 13.5 | 53.2 | 63.6 |
| Jitter | 2 | +16 | 0.0 | 0.0 | 0.1 | 6.1 | 35.2 | 46.0 |

### Missed detections and fixed reconstructions, 35k–60k (%)

| Forecast | Measure | +8 | +16 | +32 | +64 | +100 |
|---|---|---|---|---|---|---|
| Eight | Ball missing | 22.8 | 27.7 | 35.4 | 56.9 | 73.6 |
| Eight | Paddle missing | 0.5 | 1.4 | 4.6 | 16.1 | 33.4 |
| Eight | Still ball | 0.5 | 0.3 | 0.5 | 0.3 | 0.4 |
| Eight | Still paddle | 26.6 | 12.0 | 9.7 | 5.8 | 12.0 |
| Mask | Ball missing | 11.7 | 13.0 | 17.1 | 37.9 | 58.8 |
| Mask | Paddle missing | 0.0 | 0.9 | 3.2 | 11.5 | 27.5 |
| Mask | Still ball | 0.5 | 0.3 | 0.6 | 0.3 | 0.4 |
| Mask | Still paddle | 26.6 | 12.1 | 9.6 | 5.8 | 12.0 |
| Jitter | Ball missing | 45.1 | 46.2 | 50.4 | 64.9 | 75.8 |
| Jitter | Paddle missing | 0.7 | 2.1 | 6.0 | 24.7 | 43.8 |
| Jitter | Still ball | 0.5 | 0.3 | 0.5 | 0.3 | 0.4 |
| Jitter | Still paddle | 26.7 | 12.1 | 9.6 | 5.9 | 12.0 |

Still gives accuracy within two pixels when each model holds its final reconstruction fixed.

### Pixel RMSE in grey levels, 35k–60k

| Forecast | Method | +8 | +16 | +32 | +64 | +100 |
|---|---|---|---|---|---|---|
| Eight | Rollout | 6.67 | 8.44 | 11.06 | 14.68 | 17.11 |
| Eight | Still | 15.84 | 18.77 | 19.72 | 20.18 | 19.31 |
| Mask | Rollout | 6.28 | 8.09 | 10.77 | 14.61 | 17.29 |
| Mask | Still | 15.96 | 18.88 | 19.82 | 20.27 | 19.41 |
| Jitter | Rollout | 7.14 | 8.84 | 11.54 | 15.14 | 17.06 |
| Jitter | Still | 15.80 | 18.74 | 19.70 | 20.16 | 19.29 |

Each RMSE pools the 256 frames at that offset within one exam, seed and checkpoint before averaging across exams, seeds and checkpoints.

### Distinct eight-frame clips across 256 starts on exam 1001

| Forecast | Seed | 5k | 10k | 15k | 20k | 25k | 30k | 60k | 60k spread |
|---|---|---|---|---|---|---|---|---|---|
| Eight | 1 | 256 | 256 | 256 | 256 | 256 | 256 | 256 | 13.38 |
| Eight | 2 | 1 | 2 | 1 | 256 | 256 | 256 | 256 | 13.43 |
| Mask | 1 | 256 | 256 | 256 | 256 | 256 | 256 | 256 | 13.43 |
| Mask | 2 | 2 | 1 | 256 | 256 | 256 | 256 | 256 | 13.49 |
| Jitter | 1 | 256 | 256 | 256 | 256 | 256 | 256 | 256 | 13.42 |
| Jitter | 2 | 1 | 3 | 1 | 256 | 256 | 256 | 256 | 13.00 |

Spread is the square root of the mean pixel variance across starts over the first eight forecast frames, in grey levels.

### New training runs

| Model | Seed | Parameters | Minutes | Ticks/s | Peak MiB |
|---|---|---|---|---|---|
| Mask | 1 | 4,113,348 | 27.3 | 36.6 | 502 |
| Mask | 2 | 4,113,348 | 26.4 | 37.9 | 504 |
| Jitter | 1 | 4,113,348 | 27.3 | 36.6 | 502 |
| Jitter | 2 | 4,113,348 | 26.3 | 38.0 | 504 |

## Verification

We checked the starting weights, stream and checkpoints for both seeds and all three configurations. Recounting 288 records reproduced the six comparisons and 36 omissions. Mask beat Eight by over three points on both seeds in all four exams at both +8 and +16.

The 60k input test reproduced the ordinary clean readings. We checked the mask and noise draw hashes and recomputed scores from the saved detections and squared errors. All three models used the same draws within each exam. This test uses one draw set per condition.

An independent reader checked the implementation and another review covered the report. The decision uses the last six scheduled checkpoints. To call a difference in either direction requires at least three percentage points on both seeds in the same three or more exams. Each omission removes the same checkpoint from both sides.

## Next

Run a longer matched comparison between Mask and Eight in both worlds. Check whether masking mainly speeds up learning or also improves the final forecast. Keep the clean accuracy test separate from resistance to missing inputs.

## Reproduction

Use the [Makefile](Makefile) from this directory. Training uses CUDA PyTorch in `~/venvs/vm-gpu`. The CPU checks and scoring use `../dev/venv`. The run archive is `~/data/research/visual-motor-agent/exp_00177/`. Set `OUT` to a fresh absolute directory for another run.

1. Use a fresh absolute output path `OUT` and run `make test`, then `make -j4 train`. The seeds use separate cards. `make status` reads the latest training logs.
2. Run `make -j4 score`. Setting `FOLLOW=1` lets the CPU workers start during training and wait for each closed checkpoint.
3. Run `make tables`, then `make check` and `make media`. The Eight reference comes from vm-00171. Run `make probe` after scoring for the input tests.
4. Run `../dev/venv/bin/python -B ../dev/court_compare.py --court "$OUT" --discs "$HOME/data/research/visual-motor-agent/exp_00167"` to print the matched comparisons. The run directories are absolute, as in the Makefile.

The archive includes the source snapshots, checksums, logs, weights and the movie `videos/clip_forecast.mp4`. Only the small report figures are in Git.
