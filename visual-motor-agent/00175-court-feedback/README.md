# vm-00175 — Breakout — Gradual feedback

**Complete, pending tag · 2026-12-16.** Source pending · [Task 00189](../tasks/00189-court-feedback.md) · [Makefile](Makefile) · [Model](../dev/progressive_wm.py)

**Introducing feedback gradually beat immediate feedback at +8 in both worlds.** On Breakout, Ramp placed **91.8%** of balls correctly at +8, compared with **85.6%** for Always. At +8, both Ramp and ordinary single-block training beat immediate feedback on both seeds, including all checkpoint omissions. Discs gave the same pattern. In neither world did Ramp reliably improve on ordinary training at +8 or +16. Ramp also trained on far fewer feedback examples than Always, so the timing and amount of feedback both changed.

**At +16, the primary Breakout result was unresolved.** Ramp averaged **83.5%**, Always **76.7%** and Single **80.3%** over the six saves from 70k to 120k. Ramp led Always by 3.25 and 10.30 percentage points on the two training seeds. On seed 1 the four exam differences were 2.51, 3.36, 2.90 and 4.23 points. Only two of the four cleared the three-point threshold. Leaving out 80k, 100k or 120k individually gave a lead. On Discs this comparison passed with all six saves, but also changed in three of the six omissions.

At the 120k checkpoint shown in the movie, Single reached 86.4% at +16, Ramp 83.9% and Always 82.3%. The order changes with the checkpoint. Always had the lowest six-save pixel RMSE at +16, even though the ball was undetectable 16.9% of the time, versus 8.6% for Ramp and 7.8% for Single.

![Ball and paddle accuracy by model and seed](images/forecast.png)

## On the court

The [disc comparison](../00165-progressive/README.md) uses the same model changes and training budget. Here a script moves the paddle with a six-tick delay. The model watches the 64 × 64 grey images without acting. The encoder compresses each group of four frames into 1,024 values. The transformer reads 16 tokens per group. Each training sample includes 24 frames of direct context. The forecast continues from predicted grids, with no new images.

Ramp learns to predict a single block through 60k. Over the remaining 60k it introduces a second predicted block gradually for 30,000 feedback updates. Always uses two blocks from tick 40. The primary comparison is their ball accuracy at +16, with +8 as a check on the first block. Single, the court-only prefix of [vm-00170 Sequence](../00170-two-worlds/README.md), trains on one block and then feeds back its predictions at evaluation. Its saved states through 120k were rescored with the same court reader.

We use the 256 regular starts on each open exam (1001 and 3001–3003). The primary measurement asks whether the forecast locates a whole, active ball within two pixels. A missed detection is a miss. A ball during a pause or partly off-screen is excluded. The paddle is scored separately. The final exam stays closed. Two seeds make this an exploratory comparison.

![Two matched court forecasts around a paddle encounter](images/turn.png)

### What changes during training

A two-block update appends two predicted grids to the last four observed grids and predicts the following eight frames. The blocks carry equal loss weights. Gradients from the second pass flow through the first forecast. The change in window length also changes replay starts, the number of targets and update cost. At evaluation all three models feed back their own predictions.

The new runs preserve training state at 60k and 120k. The [trainer](../dev/progressive_wm.py) accepts `--resume` with a state file, matching seed, world and schedule, a fresh output directory and a higher target tick.

## Comparing the worlds

Each row measures the change from the second method to the first, in percentage points. The disc score tracks food. The court score tracks the ball. Differences are averaged over two seeds, four exams and the six paired checkpoints in each world. The decision tests the unrounded changes on each seed and exam. Parentheses count how many of the six omissions kept the same decision. The objects, backgrounds and visibility rules differ, so the raw levels have different meanings.

| Comparison | Offset | Food (pp) | Decision | Ball (pp) | Decision |
|---|---:|---:|---|---:|---|
| Ramp minus Always | +8 | +10.15 | ahead (6/6) | +6.17 | ahead (6/6) |
| Ramp minus Always | +16 | +8.34 | ahead (3/6) | +6.77 | unresolved (3/6) |
| Ramp minus Single | +8 | -0.87 | unresolved (6/6) | +0.90 | unresolved (6/6) |
| Ramp minus Single | +16 | -0.74 | unresolved (6/6) | +3.14 | unresolved (6/6) |
| Always minus Single | +8 | -11.02 | behind (6/6) | -5.27 | behind (6/6) |
| Always minus Single | +16 | -9.08 | behind (5/6) | -3.64 | unresolved (5/6) |

## Court measurements

![Ball accuracy across checkpoints, separated by training seed](images/checkpoints.png)

### Ball within two pixels, 70k–120k (%)

| Forecast | +8 | +16 | +32 | +64 | +100 |
|---|---|---|---|---|---|
| Single | 90.9 | 80.3 | 50.7 | 19.6 | 8.8 |
| Ramp | 91.8 | 83.5 | 55.4 | 21.4 | 9.2 |
| Always | 85.6 | 76.7 | 52.0 | 20.5 | 9.4 |
| Straight line | 20.0 | 6.2 | 0.2 | 0.0 | 0.0 |

### Paddle within two pixels, 70k–120k (%)

| Forecast | +8 | +16 | +32 | +64 | +100 |
|---|---|---|---|---|---|
| Single | 99.3 | 96.1 | 84.1 | 48.1 | 27.3 |
| Ramp | 99.4 | 96.4 | 86.4 | 51.3 | 28.3 |
| Always | 99.3 | 96.4 | 86.6 | 50.2 | 27.1 |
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

### Ball accuracy by seed and at the 120k endpoint (%)

| Forecast | Seed | 70k–120k +8 | 70k–120k +16 | 120k +8 | 120k +16 |
|---|---|---|---|---|---|
| Single | 1 | 92.7 | 84.2 | 93.7 | 87.7 |
| Single | 2 | 89.0 | 76.5 | 92.5 | 85.0 |
| Ramp | 1 | 92.3 | 85.0 | 90.9 | 85.8 |
| Ramp | 2 | 91.3 | 81.9 | 90.5 | 82.0 |
| Always | 1 | 88.0 | 81.7 | 90.8 | 85.8 |
| Always | 2 | 83.2 | 71.6 | 89.0 | 78.7 |

### Paired ball accuracy differences in percentage points

| Comparison | Tick | Seed 1 | Seed 2 | Decision | Stable |
|---|---|---|---|---|---|
| Ramp minus Always | +8 | +4.3 | +8.1 | ahead | 6/6 |
| Ramp minus Always | +16 | +3.3 | +10.3 | unresolved | 3/6 |
| Ramp minus Single | +8 | -0.5 | +2.3 | unresolved | 6/6 |
| Ramp minus Single | +16 | +0.8 | +5.4 | unresolved | 6/6 |
| Always minus Single | +8 | -4.8 | -5.8 | behind | 6/6 |
| Always minus Single | +16 | -2.4 | -4.9 | unresolved | 5/6 |

A lead requires at least three points on both seeds in the same three or more exams. Stable counts how often omitting one paired checkpoint preserved the decision.

### Ball accuracy at paired checkpoints (%)

| Forecast | Seed | Tick | 70k | 80k | 90k | 100k | 110k | 120k |
|---|---|---|---|---|---|---|---|---|
| Single | 1 | +8 | 92.2 | 89.5 | 93.4 | 93.9 | 93.4 | 93.7 |
| Single | 1 | +16 | 83.7 | 71.8 | 85.1 | 88.1 | 88.5 | 87.7 |
| Single | 2 | +8 | 83.1 | 88.6 | 90.5 | 90.7 | 88.7 | 92.5 |
| Single | 2 | +16 | 63.3 | 72.2 | 80.4 | 81.2 | 77.0 | 85.0 |
| Ramp | 1 | +8 | 93.4 | 92.1 | 93.0 | 91.5 | 92.4 | 90.9 |
| Ramp | 1 | +16 | 85.1 | 80.1 | 87.2 | 84.1 | 87.6 | 85.8 |
| Ramp | 2 | +8 | 90.2 | 90.5 | 92.7 | 91.9 | 91.6 | 90.5 |
| Ramp | 2 | +16 | 76.5 | 75.3 | 86.4 | 85.0 | 86.3 | 82.0 |
| Always | 1 | +8 | 86.6 | 86.6 | 86.7 | 89.0 | 88.1 | 90.8 |
| Always | 1 | +16 | 79.1 | 78.5 | 79.6 | 84.7 | 82.7 | 85.8 |
| Always | 2 | +8 | 71.0 | 84.6 | 82.8 | 84.0 | 88.0 | 89.0 |
| Always | 2 | +16 | 58.6 | 71.7 | 69.7 | 71.6 | 79.6 | 78.7 |

### Missed detections and fixed reconstructions, 70k–120k (%)

| Forecast | Measure | +8 | +16 | +32 | +64 | +100 |
|---|---|---|---|---|---|---|
| Single | Ball missing | 6.8 | 7.8 | 12.6 | 31.9 | 52.8 |
| Single | Paddle missing | 0.0 | 1.1 | 3.3 | 12.3 | 26.5 |
| Single | Still ball | 0.6 | 0.3 | 0.5 | 0.4 | 0.4 |
| Single | Still paddle | 26.5 | 12.0 | 9.6 | 5.8 | 12.0 |
| Ramp | Ball missing | 6.9 | 8.6 | 12.7 | 29.9 | 50.0 |
| Ramp | Paddle missing | 0.0 | 1.5 | 4.4 | 14.8 | 27.7 |
| Ramp | Still ball | 0.6 | 0.3 | 0.5 | 0.4 | 0.4 |
| Ramp | Still paddle | 26.5 | 12.1 | 9.6 | 5.8 | 12.1 |
| Always | Ball missing | 13.1 | 16.9 | 19.2 | 35.0 | 51.8 |
| Always | Paddle missing | 0.1 | 1.6 | 4.8 | 15.4 | 27.3 |
| Always | Still ball | 0.5 | 0.3 | 0.6 | 0.4 | 0.4 |
| Always | Still paddle | 26.5 | 12.0 | 9.6 | 5.8 | 12.1 |

Still gives accuracy within two pixels when each model holds its final reconstruction fixed.

### Pixel RMSE in grey levels, 70k–120k

| Forecast | Method | +8 | +16 | +32 | +64 | +100 |
|---|---|---|---|---|---|---|
| Single | Rollout | 5.90 | 7.69 | 10.32 | 13.90 | 16.55 |
| Single | Still | 16.08 | 18.96 | 19.90 | 20.35 | 19.48 |
| Ramp | Rollout | 5.66 | 7.28 | 9.82 | 13.25 | 15.97 |
| Ramp | Still | 16.08 | 18.96 | 19.91 | 20.35 | 19.49 |
| Always | Rollout | 5.70 | 7.03 | 9.47 | 12.99 | 15.91 |
| Always | Still | 16.16 | 19.04 | 19.98 | 20.42 | 19.56 |

Each RMSE pools the 256 frames at that offset within one exam, seed and checkpoint before averaging across exams, seeds and checkpoints.

### Distinct eight-frame clips across 256 starts on exam 1001

| Forecast | Seed | 10k | 20k | 30k | 40k | 50k | 60k | 120k | 120k spread |
|---|---|---|---|---|---|---|---|---|---|
| Single | 1 | 256 | 256 | 256 | 256 | 256 | 256 | 256 | 13.56 |
| Single | 2 | 1 | 4 | 256 | 256 | 256 | 256 | 256 | 13.52 |
| Ramp | 1 | 256 | 256 | 256 | 256 | 256 | 256 | 256 | 13.35 |
| Ramp | 2 | 1 | 256 | 256 | 256 | 256 | 256 | 256 | 13.41 |
| Always | 1 | 256 | 256 | 256 | 256 | 256 | 256 | 256 | 13.46 |
| Always | 2 | 1 | 256 | 256 | 256 | 256 | 256 | 256 | 13.31 |

Spread is the square root of the mean pixel variance across starts over the first eight forecast frames, in grey levels.

### New training runs

| Model | Seed | Parameters | Minutes | Ticks/s | Peak MiB |
|---|---|---|---|---|---|
| Ramp | 1 | 4,113,348 | 59.5 | 33.6 | 845 |
| Ramp | 2 | 4,113,348 | 57.8 | 34.6 | 852 |
| Always | 1 | 4,113,348 | 76.8 | 26.1 | 849 |
| Always | 2 | 4,113,348 | 75.9 | 26.3 | 853 |

## Verification

We recounted 288 records and checked six paired comparisons and 36 omissions. We checked replay and both optimizer step counts at 60k and 120k for each new model. At 120k the number of feedback updates was 30,000 for Ramp and 119,961 for Always. At 60k it was zero and 59,961 respectively. The two reference runs use only the first 120k of vm-00170 Sequence. None of the disc training entered these court scores.

Both schedules passed a small CPU restart test on the scripted world. Reloading after 48 ticks reproduced the uninterrupted run’s state at tick 96, including the optimizer, world and replay. We did not repeat the full GPU runs from a restart.

An independent reader checked the implementation and another review covered the report. The decision uses the last six scheduled checkpoints. To call a difference in either direction requires at least three percentage points on both seeds in the same three or more exams. Each omission removes the same checkpoint from both sides.

## Next

Use single-block training as the baseline for a new design. If the second predicted block is part of training, introduce it gradually and monitor the ball separately from pixel error.

## Reproduction

Use the [Makefile](Makefile) from this directory. Training uses CUDA PyTorch in `~/venvs/vm-gpu`. The CPU checks and scoring use `../dev/venv`. The run archive is `~/data/research/visual-motor-agent/exp_00175/`. Set `OUT` to a fresh absolute directory for another run.

1. Use a fresh absolute output path `OUT` and run `make test`, then `make -j4 train`. The seeds use separate cards. `make status` reads the latest training logs.
2. Run `make -j6 score`. Setting `FOLLOW=1` lets the CPU workers start during training and wait for each closed checkpoint.
3. Run `make tables`, then `make check` and `make media`. The reference target reads the court-only prefix of vm-00170 Sequence.
4. Run `../dev/venv/bin/python -B ../dev/court_compare.py --court "$OUT" --discs "$HOME/data/research/visual-motor-agent/exp_00165"` to print the matched comparisons. The run directories are absolute, as in the Makefile.

The archive includes the source snapshots, checksums, logs, weights and the movie `videos/clip_forecast.mp4`. Only the small report figures are in Git.
