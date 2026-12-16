# vm-00165 — Gradually increasing the forecast horizon

**Complete, pending tag · 2026-12-16.** Source pending · [Task 00179](../tasks/00179-progressive.md) · [Makefile](Makefile) · [Model](../dev/progressive_wm.py)

**Learn the first eight frames before adding feedback.** At +16, gradually introducing training on predicted grids placed **29.0%** of food discs within two pixels. Training on predicted grids from the start reached **20.7%**. Both seeds favored the gradual schedule under the [planned test](../tasks/00179-progressive.md), by 13.2 and 3.5 percentage points. The result was sensitive to checkpoint choice. Only three of the six omissions preserved that lead. At +8 the gradual schedule led 70.5% to 60.3% and passed all six checks.

**For position accuracy, one-block training remains a good default.** Single reached **29.8%** at +16. The comparison with Ramp was unresolved at both short horizons. Ramp did lower the mean pixel RMSE at +16 from 22.19 to 21.24 grey levels. It also lost track of more discs, 5.8% against 4.3%. Look at the solid discs at +32 in the matched example below. A diffuse image can have lower pixel error than a well-defined disc in the wrong location.

These figures average the six checkpoints from 70k to 120k. At 120k alone, Single, Ramp and Always reached 33.1%, 31.1% and 25.5% at +16. Ramp took about 58–60 minutes per run. Always took about 76 minutes.

![Food and poison position accuracy by model, training seed and forecast horizon](images/forecast.png)

## How the second block enters training

A single pass on the latest 24 frames predicts eight. A two-block update appends those predicted grids to the last four observed grids and predicts another eight frames. The second loss backpropagates through the first forecast. Both blocks have equal weight. At inference every method rolls forward on its own codes.

- **Single** reuses the first 120k ticks of Four in [vm-00159](../00159-long-clips/README.md). It always trains on one block. We scored its checkpoints again on CPU with the new evaluator.
- **Always** uses two blocks from the first 40-frame window, matching Feed in [vm-00160](../00160-two-blocks/README.md).
- **Ramp** uses one block through 60k. From 60k to 120k it increases the frequency of two-block updates linearly. After ramp tick `j`, the cumulative number of such updates is `floor(j(j+1)/120000)`. That gives 30,000 two-block updates.

The primary comparison is Ramp versus Always at +16. We use +8 to check the first block. Changing the forecast target count also changes sample length, replay starts and cost. A 32-frame sample starts updating at tick 32, a 40-frame sample at tick 40. The historical Single run used a different mix of jobs on each GPU.

### Continuing training

At 60k and 120k the archive includes the model, both optimizers, all replayed frames, replay starts, world state and random number generators in `state_NNNNNNNN.pt`. The [training script](../dev/progressive_wm.py) accepts `--resume` with one of those files, the same world, seed and schedule, a fresh output folder and a larger final `--steps` value. Ramp uses two blocks on every update after 120k.

![Matched frames from a world where a disc turns early](images/turn.png)

The [matched movie](#reproduction) follows the same four scenes from exam 3001 through 100 forecast frames. Both training seeds see the same scenes.

## Measurements

These are exploratory runs with two training seeds. Each of four open exam recordings contributes 256 starts. At each offset the position reader checks 512 food discs per exam and counts detections within two pixels of the true position. The tables give equal weight to the exams, seeds and indicated checkpoints. The same starts recur across saves. The straight-line reference uses known object masks to read the position of each disc in the last two frames. The models see only the images. The final exam remains closed.

![Food position accuracy at successive checkpoints, separated by training seed](images/checkpoints.png)

### Food discs within two pixels, 70k–120k (%)

| Forecast | +8 | +16 | +32 | +64 | +100 |
|---|---|---|---|---|---|
| Single | 71.4 | 29.8 | 4.5 | 0.6 | 0.4 |
| Ramp | 70.5 | 29.0 | 4.1 | 0.4 | 0.3 |
| Always | 60.3 | 20.7 | 2.8 | 0.4 | 0.3 |
| Straight line | 60.8 | 25.9 | 4.5 | 0.8 | 0.4 |

The straight line extends the motion measured from the last two real frames. Each model rolls forward on its own predictions.

### Both seeds and the 120k endpoint (%)

| Forecast | Seed | 70k–120k +8 | 70k–120k +16 | 120k +8 | 120k +16 |
|---|---|---|---|---|---|
| Single | 1 | 71.1 | 30.2 | 74.6 | 35.1 |
| Single | 2 | 71.6 | 29.3 | 73.1 | 31.2 |
| Ramp | 1 | 70.7 | 29.4 | 71.6 | 31.1 |
| Ramp | 2 | 70.3 | 28.7 | 72.6 | 31.2 |
| Always | 1 | 54.4 | 16.2 | 60.3 | 20.5 |
| Always | 2 | 66.3 | 25.2 | 71.2 | 30.5 |

### Paired differences in percentage points

| Comparison | Tick | Seed 1 | Seed 2 | Position | Stable | Centre |
|---|---|---|---|---|---|---|
| Ramp minus Always | +8 | +16.3 | +4.0 | ahead | 6/6 | ahead |
| Ramp minus Always | +16 | +13.2 | +3.5 | ahead | 3/6 | ahead |
| Ramp minus Single | +8 | -0.4 | -1.4 | unresolved | 6/6 | unresolved |
| Ramp minus Single | +16 | -0.9 | -0.6 | unresolved | 6/6 | unresolved |
| Always minus Single | +8 | -16.7 | -5.3 | behind | 6/6 | behind |
| Always minus Single | +16 | -14.0 | -4.1 | behind | 5/6 | behind |

The two gaps average the exams. The decision requires a difference of at least three points for both seeds on the same three or more exams, using unrounded scores. Stable counts how often the decision held when one paired checkpoint was left out. Centre uses the alternative reader that accounts for ties.

### Paired checkpoints, food within two pixels (%)

| Forecast | Seed | Tick | 70k | 80k | 90k | 100k | 110k | 120k |
|---|---|---|---|---|---|---|---|---|
| Single | 1 | +8 | 68.0 | 69.6 | 70.4 | 72.1 | 71.9 | 74.6 |
| Single | 1 | +16 | 26.6 | 28.0 | 29.5 | 30.0 | 32.1 | 35.1 |
| Single | 2 | +8 | 69.4 | 70.2 | 71.1 | 74.0 | 71.9 | 73.1 |
| Single | 2 | +16 | 26.1 | 28.0 | 28.6 | 31.0 | 31.0 | 31.2 |
| Ramp | 1 | +8 | 68.3 | 68.8 | 70.7 | 72.8 | 72.0 | 71.6 |
| Ramp | 1 | +16 | 26.8 | 25.3 | 30.2 | 31.2 | 31.5 | 31.1 |
| Ramp | 2 | +8 | 67.6 | 67.4 | 70.8 | 71.8 | 71.4 | 72.6 |
| Ramp | 2 | +16 | 26.3 | 25.1 | 26.8 | 30.9 | 31.9 | 31.2 |
| Always | 1 | +8 | 47.7 | 51.3 | 51.6 | 57.0 | 58.3 | 60.3 |
| Always | 1 | +16 | 13.5 | 14.6 | 13.0 | 17.5 | 17.9 | 20.5 |
| Always | 2 | +8 | 59.8 | 65.0 | 66.9 | 67.4 | 67.5 | 71.2 |
| Always | 2 | +16 | 20.5 | 23.5 | 23.9 | 26.2 | 26.4 | 30.5 |

### Pixel RMSE in grey levels

| Forecast | +8 | +16 | +32 | +64 | +100 |
|---|---|---|---|---|---|
| Single | 15.40 | 22.19 | 32.73 | 35.99 | 36.15 |
| Ramp | 15.39 | 21.24 | 29.94 | 32.08 | 32.29 |
| Always | 16.65 | 23.04 | 30.69 | 32.50 | 33.03 |

We compute one RMSE per checkpoint, seed, exam and offset, then average. Each offset measures one frame.

### Position checks at the two short horizons (%)

| Forecast | Tick | Food | Centre | Missing | Poison | Small | Large | Straight | Turn | Still |
|---|---|---|---|---|---|---|---|---|---|---|
| Single | +8 | 71.4 | 71.4 | 0.2 | 81.4 | 71.3 | 71.5 | 89.9 | 51.0 | 1.1 |
| Single | +16 | 29.8 | 29.6 | 4.3 | 45.6 | 30.0 | 29.5 | 57.1 | 20.0 | 0.8 |
| Ramp | +8 | 70.5 | 70.6 | 0.3 | 80.7 | 70.3 | 70.7 | 89.4 | 49.7 | 1.0 |
| Ramp | +16 | 29.0 | 28.6 | 5.8 | 44.6 | 28.8 | 29.5 | 56.4 | 19.2 | 0.8 |
| Always | +8 | 60.3 | 60.2 | 1.6 | 74.0 | 59.7 | 61.1 | 81.7 | 36.8 | 1.0 |
| Always | +16 | 20.7 | 20.5 | 12.0 | 37.6 | 20.6 | 20.8 | 42.9 | 12.7 | 0.7 |

Missing food counts as a miss. Small means radius below 9.5 px. Straight and Turn split food by whether it stayed on course. Still holds each model’s final reconstruction fixed.

### Detected food, area and motion

| Forecast | Tick | Area ratio | Along (px) | Across (px) |
|---|---|---|---|---|
| Single | +8 | 1.01 | -0.28 | 0.80 |
| Single | +16 | 1.00 | -0.59 | 1.94 |
| Ramp | +8 | 1.01 | -0.37 | 0.81 |
| Ramp | +16 | 0.98 | -0.72 | 1.93 |
| Always | +8 | 0.99 | -0.46 | 1.04 |
| Always | +16 | 0.96 | -1.03 | 2.42 |

Area is the mean of the median painted-to-true area ratios. Motion errors use detected food on straight paths only. Negative along means behind. Across is unsigned. A dash marks an undefined average, including any group with no detections.

### Distinct first eight frames across 256 starts on exam 1001

| Forecast | Seed | 10k | 20k | 30k | 40k | 50k | 60k | 120k |
|---|---|---|---|---|---|---|---|---|
| Single | 1 | 256 | 256 | 256 | 256 | 256 | 256 | 256 |
| Single | 2 | 2 | 256 | 256 | 256 | 256 | 256 | 256 |
| Ramp | 1 | 256 | 256 | 256 | 256 | 256 | 256 | 256 |
| Ramp | 2 | 1 | 256 | 256 | 256 | 256 | 256 | 256 |
| Always | 1 | 256 | 256 | 256 | 256 | 256 | 256 | 256 |
| Always | 2 | 2 | 1 | 256 | 256 | 256 | 256 | 256 |

One distinct clip means every start produced the same eight rounded images. Different clips can still have very small pixel differences.

### New training runs

| Model | Seed | Parameters | Minutes | Ticks/s | Peak MiB |
|---|---|---|---|---|---|
| Ramp | 1 | 4,113,348 | 59.5 | 33.6 | 845 |
| Ramp | 2 | 4,113,348 | 57.6 | 34.7 | 852 |
| Always | 1 | 4,113,348 | 76.5 | 26.2 | 849 |
| Always | 2 | 4,113,348 | 75.9 | 26.4 | 853 |

Seed 1 ran on the RTX 3090 and seed 2 on the RTX 4090. The figures use the final training log and PyTorch peak allocation. Models shared the card and CPU workers scored closed checkpoints. Timing includes that contention.

## Verification

The tests compared interrupted CPU training across the switch with an uninterrupted run. The code review checked both training paths and propagation of gradients through the first forecast. On each GPU run the schedule check verified the replay and optimizer counts at 60k and 120k. The final number of updates using feedback was 30,000 per seed for Ramp and 119,961 for Always. The saved training states are available for continuation. These tests do not establish bitwise reproducibility on CUDA.

An independent recount checked 288 records, 12 reader-specific decisions and 72 paired omissions. The Stable column uses the main reader. At +16, omitting 70k, 100k or 110k made Ramp versus Always unresolved on both readers. Omitting 100k made Always versus Single unresolved on the main reader. All other omissions preserved the corresponding decision.

## Next

Use one-block training as the baseline for changes to the model. If the goal is to reduce pixel error when feeding predictions back, Ramp is the more promising of the two feedback schedules here. Long forecasts still lose position quickly. At +32 the most accurate model, Single, placed just 4.5% of food discs within tolerance on average.

## Reproduction

Use the [Makefile](Makefile) from this directory. Training uses CUDA PyTorch in `~/venvs/vm-gpu`. The CPU checks and scoring use `../dev/venv`. The run archive is `~/data/research/visual-motor-agent/exp_00165/`. Set `OUT` to a fresh absolute directory for another run.

1. Run `make test`, then `make -j4 train` for two methods on two GPUs. Run `make status` to see the latest training logs.
2. Run `make -j6 score` for the CPU evaluation. Set `FOLLOW=1` to start during training and wait for closed checkpoints. The reference target links the existing vm-00159 Four runs read-only as Single and rescores their first 120k ticks.
3. Run `make tables` and `make check` to summarize and recount the measurements. Run `../dev/venv/bin/python ../dev/forecast_report.py --out "$OUT"` to print the common tables.
4. Run `make media` to reproduce the figures and video.

The archive includes the source snapshots, checksums, logs, weights and the movie `videos/clip_forecast.mp4`. Only the small report figures are in Git.
