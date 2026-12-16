# vm-00174 — Breakout — Reconstruction before prediction

**Complete, pending tag · 2026-12-16.** Source pending · [Task 00188](../tasks/00188-court-pretrain.md) · [Makefile](Makefile) · [Model](../dev/pretrain_wm.py)

**Freezing after reconstruction training hurt both worlds.** The two frozen court models located **zero balls at +8** across all six saves from 35k to 60k. At +16 they scored four hits in 12,120 eligible readings. The ordinary jointly trained Eight model reached 72.9% at +8 and 56.0% at +16. The deficit for Freeze held at both offsets on both seeds and through every checkpoint omission. On Discs the same schedule also fell behind the ordinary model, though it retained some position accuracy.

**Starting joint training after pretraining worked on only one court seed.** At +16, Adapt reached 67.6% on seed 1 and 0.0% on seed 2. On seed 2 it produced a single distinct eight-frame forecast across 256 starts in each exam at every save from 10k through 55k. At 60k it produced 256 different clips per exam but still placed no balls correctly at +8 or +16. Freeze on seed 1 located 91.9% of paddles at +16 while getting almost none of the balls.

Matching world ticks gives each pretrained run 50,000 forecast updates versus 59,969 for Eight. The two-seed test left Adapt versus Freeze and Adapt versus Eight unresolved. The second seed hit a floor on both pretrained schedules. The [comparison across worlds](../notes/forecast-worlds.md) gives no reason to add a reconstruction-only phase to the default schedule.

![Ball and paddle accuracy by model and seed](images/forecast.png)

## On the court

The [disc comparison](../00164-pretrain/README.md) uses the same model changes and training budget. Here a script moves the paddle with a six-tick delay. The model watches the 64 × 64 grey images without acting. The encoder compresses each group of four frames into 1,024 values. The transformer reads 16 tokens per group. Each training sample includes 24 frames of direct context. The forecast continues from predicted grids, with no new images.

Adapt and Freeze train only on reconstruction through tick 10,000. Adapt then trains the whole model jointly. Freeze holds the encoder and decoder fixed, while gradients from future pixels can still reach the transformer through the fixed decoder. Both runs see the same stream for their seed. They pretrain independently, so we check their weights again at the switch. Eight trains on the full objective from the start.

We use the 256 regular starts on each open exam (1001 and 3001–3003). The primary measurement asks whether the forecast locates a whole, active ball within two pixels. A missed detection is a miss. A ball during a pause or partly off-screen is excluded. The paddle is scored separately. The final exam stays closed. Two seeds make this an exploratory comparison.

![Two matched court forecasts around a paddle encounter](images/turn.png)

## Comparing the worlds

Each row measures the change from the second method to the first, in percentage points. The disc score tracks food. The court score tracks the ball. Differences are averaged over two seeds, four exams and the six paired checkpoints in each world. The decision tests the unrounded changes on each seed and exam. Parentheses count how many of the six omissions kept the same decision. The objects, backgrounds and visibility rules differ, so the raw levels have different meanings.

| Comparison | Offset | Food (pp) | Decision | Ball (pp) | Decision |
|---|---:|---:|---|---:|---|
| Adapt minus Freeze | +8 | +17.63 | ahead (6/6) | +41.80 | unresolved (6/6) |
| Adapt minus Freeze | +16 | +8.17 | unresolved (6/6) | +33.77 | unresolved (6/6) |
| Adapt minus Eight | +8 | +0.11 | unresolved (6/6) | -31.06 | unresolved (6/6) |
| Adapt minus Eight | +16 | -0.57 | unresolved (6/6) | -22.19 | unresolved (6/6) |
| Freeze minus Eight | +8 | -17.52 | behind (6/6) | -72.86 | behind (6/6) |
| Freeze minus Eight | +16 | -8.74 | behind (4/6) | -55.96 | behind (6/6) |

## Court measurements

![Ball accuracy across checkpoints, separated by training seed](images/checkpoints.png)

### Ball within two pixels, 35k–60k (%)

| Forecast | +8 | +16 | +32 | +64 | +100 |
|---|---|---|---|---|---|
| Eight | 72.9 | 56.0 | 27.5 | 7.5 | 3.2 |
| Adapt | 41.8 | 33.8 | 18.4 | 5.8 | 3.0 |
| Freeze | 0.0 | 0.0 | 0.1 | 0.0 | 0.2 |
| Straight line | 20.0 | 6.2 | 0.2 | 0.0 | 0.0 |

### Paddle within two pixels, 35k–60k (%)

| Forecast | +8 | +16 | +32 | +64 | +100 |
|---|---|---|---|---|---|
| Eight | 98.2 | 94.2 | 75.3 | 38.2 | 21.2 |
| Adapt | 53.7 | 49.5 | 39.8 | 19.2 | 11.2 |
| Freeze | 48.8 | 46.0 | 34.3 | 16.5 | 9.3 |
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
| Adapt | 1 | 83.6 | 67.6 | 91.1 | 78.6 |
| Adapt | 2 | 0.0 | 0.0 | 0.0 | 0.0 |
| Freeze | 1 | 0.0 | 0.1 | 0.0 | 0.0 |
| Freeze | 2 | 0.0 | 0.0 | 0.0 | 0.0 |

### Paired ball accuracy differences in percentage points

| Comparison | Tick | Seed 1 | Seed 2 | Decision | Stable |
|---|---|---|---|---|---|
| Adapt minus Freeze | +8 | +83.6 | +0.0 | unresolved | 6/6 |
| Adapt minus Freeze | +16 | +67.5 | +0.0 | unresolved | 6/6 |
| Adapt minus Eight | +8 | +6.2 | -68.3 | unresolved | 6/6 |
| Adapt minus Eight | +16 | +7.9 | -52.2 | unresolved | 6/6 |
| Freeze minus Eight | +8 | -77.4 | -68.3 | behind | 6/6 |
| Freeze minus Eight | +16 | -59.7 | -52.2 | behind | 6/6 |

A lead requires at least three points on both seeds in the same three or more exams. Stable counts how often omitting one paired checkpoint preserved the decision.

### Ball accuracy at paired checkpoints (%)

| Forecast | Seed | Tick | 35k | 40k | 45k | 50k | 55k | 60k |
|---|---|---|---|---|---|---|---|---|
| Eight | 1 | +8 | 67.5 | 73.5 | 73.7 | 80.2 | 82.1 | 87.6 |
| Eight | 1 | +16 | 50.9 | 53.6 | 55.0 | 61.7 | 65.5 | 71.8 |
| Eight | 2 | +8 | 27.4 | 64.9 | 69.3 | 75.4 | 84.7 | 87.9 |
| Eight | 2 | +16 | 13.2 | 49.3 | 51.1 | 56.8 | 69.1 | 74.0 |
| Adapt | 1 | +8 | 75.4 | 82.4 | 76.2 | 88.9 | 87.6 | 91.1 |
| Adapt | 1 | +16 | 52.8 | 64.9 | 58.3 | 76.6 | 74.4 | 78.6 |
| Adapt | 2 | +8 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| Adapt | 2 | +16 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| Freeze | 1 | +8 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| Freeze | 1 | +16 | 0.1 | 0.0 | 0.1 | 0.1 | 0.1 | 0.0 |
| Freeze | 2 | +8 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| Freeze | 2 | +16 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

### Missed detections and fixed reconstructions, 35k–60k (%)

| Forecast | Measure | +8 | +16 | +32 | +64 | +100 |
|---|---|---|---|---|---|---|
| Eight | Ball missing | 22.8 | 27.7 | 35.4 | 56.9 | 73.6 |
| Eight | Paddle missing | 0.5 | 1.4 | 4.6 | 16.1 | 33.4 |
| Eight | Still ball | 0.5 | 0.3 | 0.5 | 0.3 | 0.4 |
| Eight | Still paddle | 26.6 | 12.0 | 9.7 | 5.8 | 12.0 |
| Adapt | Ball missing | 56.3 | 57.1 | 59.0 | 70.7 | 80.9 |
| Adapt | Paddle missing | 41.8 | 42.8 | 47.7 | 52.9 | 61.4 |
| Adapt | Still ball | 0.2 | 0.1 | 0.3 | 0.2 | 0.3 |
| Adapt | Still paddle | 15.7 | 7.0 | 5.7 | 3.5 | 7.1 |
| Freeze | Ball missing | 99.4 | 98.4 | 97.6 | 98.1 | 97.7 |
| Freeze | Paddle missing | 50.2 | 50.7 | 52.4 | 58.7 | 67.8 |
| Freeze | Still ball | 0.0 | 0.0 | 0.2 | 0.0 | 0.1 |
| Freeze | Still paddle | 13.1 | 6.0 | 4.7 | 2.9 | 5.9 |

Still gives accuracy within two pixels when each model holds its final reconstruction fixed.

### Pixel RMSE in grey levels, 35k–60k

| Forecast | Method | +8 | +16 | +32 | +64 | +100 |
|---|---|---|---|---|---|---|
| Eight | Rollout | 6.67 | 8.44 | 11.06 | 14.68 | 17.11 |
| Eight | Still | 15.84 | 18.77 | 19.72 | 20.18 | 19.31 |
| Adapt | Rollout | 10.04 | 11.33 | 12.84 | 15.83 | 18.31 |
| Adapt | Still | 14.94 | 16.73 | 17.32 | 17.59 | 17.07 |
| Freeze | Rollout | 11.11 | 11.64 | 12.75 | 14.61 | 15.73 |
| Freeze | Still | 14.64 | 16.21 | 16.71 | 16.94 | 16.49 |

Each RMSE pools the 256 frames at that offset within one exam, seed and checkpoint before averaging across exams, seeds and checkpoints.

### Distinct eight-frame clips across 256 starts on exam 1001

| Forecast | Seed | 5k | 10k | 15k | 20k | 25k | 30k | 60k | 60k spread |
|---|---|---|---|---|---|---|---|---|---|
| Eight | 1 | 256 | 256 | 256 | 256 | 256 | 256 | 256 | 13.38 |
| Eight | 2 | 1 | 2 | 1 | 256 | 256 | 256 | 256 | 13.43 |
| Adapt | 1 | 256 | 256 | 256 | 256 | 256 | 256 | 256 | 13.47 |
| Adapt | 2 | 2 | 1 | 1 | 1 | 1 | 1 | 256 | 10.59 |
| Freeze | 1 | 256 | 256 | 256 | 256 | 256 | 256 | 256 | 12.60 |
| Freeze | 2 | 1 | 1 | 2 | 2 | 1 | 1 | 1 | 0.00 |

Spread is the square root of the mean pixel variance across starts over the first eight forecast frames, in grey levels.

### New training runs

| Model | Seed | Parameters | Minutes | Ticks/s | Peak MiB |
|---|---|---|---|---|---|
| Adapt | 1 | 4,113,348 | 24.4 | 40.9 | 504 |
| Adapt | 2 | 4,113,348 | 24.6 | 40.6 | 508 |
| Freeze | 1 | 4,113,348 | 19.1 | 52.3 | 443 |
| Freeze | 2 | 4,113,348 | 19.0 | 52.7 | 443 |

## Verification

Training logs show the first reconstruction update at tick 32 and the switch at 10,001. At initialization the paired runs agreed on every parameter. At 10k, each of the ten encoder and ten decoder tensors differed between Adapt and Freeze for each seed. All 81 predictor tensors still matched. We checked the frozen weights at every later checkpoint and confirmed that Adapt had changed all three modules by 60k. This compares two independent schedules. It cannot isolate freezing from different pretrained image weights.

The project checks covered 288 records, six comparisons and 36 omissions. Hit counts reuse the same starts across checkpoints. We checked output variety per exam and save and counted hits from the eligible ball denominators.

An independent reader checked the implementation and another review covered the report. The decision uses the last six scheduled checkpoints. To call a difference in either direction requires at least three percentage points on both seeds in the same three or more exams. Each omission removes the same checkpoint from both sides.

## Next

Use joint training from the first complete window. A cleaner test of freezing would start both schedules from exactly the same saved image weights and optimizer state.

## Reproduction

Use the [Makefile](Makefile) from this directory. Training uses CUDA PyTorch in `~/venvs/vm-gpu`. The CPU checks and scoring use `../dev/venv`. The run archive is `~/data/research/visual-motor-agent/exp_00174/`. Set `OUT` to a fresh absolute directory for another run.

1. Use a fresh absolute output path `OUT` and run `make test`, then `make -j4 train`. The seeds use separate cards. `make status` reads the latest training logs.
2. Run `make -j4 score`. Setting `FOLLOW=1` lets the CPU workers start during training and wait for each closed checkpoint.
3. Run `make tables`, then `make check` and `make media`. The Eight reference comes from vm-00171.
4. Run `../dev/venv/bin/python -B ../dev/court_compare.py --court "$OUT" --discs "$HOME/data/research/visual-motor-agent/exp_00164"` to print the matched comparisons. The run directories are absolute, as in the Makefile.

The archive includes the source snapshots, checksums, logs, weights and the movie `videos/clip_forecast.mp4`. Only the small report figures are in Git.
