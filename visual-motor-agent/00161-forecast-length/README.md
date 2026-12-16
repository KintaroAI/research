# vm-00161 — How far to predict in one pass

**Complete, pending tag · 2026-12-15.** Source pending · [Task 00175](../tasks/00175-forecast-length.md) · [Makefile](Makefile) · [Model](../dev/latent_wm.py)

**Keep forecasting eight frames at a time.** Asking for 16 frames in one call did not improve the position forecast at +16. Across the six saves from 35k to 60k, Sixteen placed **10.3%** of food discs within two pixels. Eight placed **19.9%** and Four **20.9%**.

The gap between Sixteen and Eight was 17.3 percentage points on seed 1 and 1.9 on seed 2, both favoring Eight. The smaller gap leaves the comparison unresolved under the [planned rule](../tasks/00175-forecast-length.md). Four and Eight also remain unresolved. Eight takes half as many calls as Four to reach +16 and had lower mean pixel error there.

**Pixel error alone can hide a missing disc.** At +16 the reader could no longer locate 31.2% of food discs for Sixteen, 10.5% for Eight and 6.4% for Four. By +32, every method placed fewer than 3% correctly. Sixteen had the lowest pixel RMSE at that point. The matched example below shows how a blurred forecast can score well on image error while losing track of individual objects.

On the working exam at 10k, all three seed 2 runs produced the same eight images for every start within a run. At 20k each produced 256 distinct clips from 256 starts. This early loss of variety was temporary.

![Food position accuracy for each forecast length](images/forecast.png)

## What changes with forecast length

A convolutional encoder reads four ordered 64 × 64 frames at once. It produces a 4 × 4 grid with 64 values per cell. A six-layer transformer sees six such grids, the same 24 observed frames for every method. It fills one, two or four blank grids in one pass. A decoder turns each predicted grid back into four frames. For longer forecasts the transformer consumes predicted grids without seeing the real future.

| Model | Frames per pass | Frames per training sample | Passes to reach +16 | Passes to reach +100 |
|---|---:|---:|---:|---:|
| Four | 4 | 28 | 4 | 25 |
| Eight | 8 | 32 | 2 | 13 |
| Sixteen | 16 | 40 | 1 | 7 |

Here **Eight** is the architecture called **Four** in [vm-00159](../00159-long-clips/README.md). That report named models by frames per encoded grid. Here every grid holds four frames and the names refer to the forecast length.

The renewal interval is 500 training ticks. Each update uses the newest complete window and seven replay windows. Image reconstruction and future pixel error train the encoder and decoder. The transformer learns from forecast pixel and code errors with detached code targets. Changing the window changes the first training tick, replay offsets, number of targets and temporal embeddings. The input stream and initial encoder and decoder weights are paired by seed. Some transformer weights differ at initialization.

The primary test compares Sixteen with Eight at +16. The +8 score checks for a short-term cost. We also compare Four with Eight. All methods use 60,000 training ticks. This compares equal exposure to the world, with different costs per forecast.

![Matched frames from a world where a disc turns early](images/turn.png)

The [matched movie](#reproduction) follows the same four scenes from exam 3001 through 100 forecast frames. Both training seeds see the same scenes.

## Measurements

These are exploratory runs with two training seeds. Each of four open exam recordings contributes 256 starts. At each offset the position reader checks 512 food discs per exam and counts detections within two pixels of the true position. The tables give equal weight to the exams, seeds and indicated checkpoints. The same starts recur across saves. The straight-line reference uses known object masks to read the position of each disc in the last two frames. The models see only the images. The final exam remains closed.

![Food position accuracy at successive checkpoints, separated by training seed](images/checkpoints.png)

### Food discs within two pixels, 35k–60k (%)

| Forecast | +8 | +16 | +32 | +64 | +100 |
|---|---|---|---|---|---|
| Four | 61.5 | 20.9 | 2.9 | 0.6 | 0.5 |
| Eight | 60.3 | 19.9 | 2.5 | 0.4 | 0.3 |
| Sixteen | 50.7 | 10.3 | 1.2 | 0.3 | 0.3 |
| Straight line | 60.8 | 25.9 | 4.5 | 0.8 | 0.4 |

The straight line extends the motion measured from the last two real frames. Each model rolls forward on its own predictions.

### Both seeds and the 60k endpoint (%)

| Forecast | Seed | 35k–60k +8 | 35k–60k +16 | 60k +8 | 60k +16 |
|---|---|---|---|---|---|
| Four | 1 | 62.2 | 21.6 | 62.1 | 21.7 |
| Four | 2 | 60.9 | 20.2 | 66.4 | 25.3 |
| Eight | 1 | 62.4 | 21.8 | 65.8 | 25.2 |
| Eight | 2 | 58.2 | 18.0 | 63.5 | 21.6 |
| Sixteen | 1 | 40.6 | 4.5 | 46.3 | 5.9 |
| Sixteen | 2 | 60.8 | 16.1 | 66.5 | 20.0 |

### Paired differences in percentage points

| Comparison | Tick | Seed 1 | Seed 2 | Position | Stable | Centre |
|---|---|---|---|---|---|---|
| Sixteen minus Eight | +8 | -21.8 | +2.6 | unresolved | 6/6 | unresolved |
| Sixteen minus Eight | +16 | -17.3 | -1.9 | unresolved | 6/6 | unresolved |
| Four minus Eight | +8 | -0.2 | +2.7 | unresolved | 6/6 | unresolved |
| Four minus Eight | +16 | -0.2 | +2.3 | unresolved | 6/6 | unresolved |

The two gaps average the exams. The decision requires a difference of at least three points for both seeds on the same three or more exams, using unrounded scores. Stable counts how often the decision held when one paired checkpoint was left out. Centre uses the alternative reader that accounts for ties.

### Paired checkpoints, food within two pixels (%)

| Forecast | Seed | Tick | 35k | 40k | 45k | 50k | 55k | 60k |
|---|---|---|---|---|---|---|---|---|
| Four | 1 | +8 | 57.1 | 61.1 | 62.3 | 65.8 | 64.6 | 62.1 |
| Four | 1 | +16 | 17.0 | 21.2 | 22.8 | 24.7 | 22.4 | 21.7 |
| Four | 2 | +8 | 49.6 | 58.3 | 61.2 | 63.8 | 66.2 | 66.4 |
| Four | 2 | +16 | 12.1 | 18.8 | 20.7 | 20.7 | 23.9 | 25.3 |
| Eight | 1 | +8 | 56.2 | 60.5 | 62.2 | 64.7 | 64.9 | 65.8 |
| Eight | 1 | +16 | 17.1 | 21.2 | 22.6 | 21.6 | 23.3 | 25.2 |
| Eight | 2 | +8 | 45.9 | 53.5 | 56.5 | 64.6 | 65.3 | 63.5 |
| Eight | 2 | +16 | 9.2 | 16.3 | 14.8 | 21.7 | 24.2 | 21.6 |
| Sixteen | 1 | +8 | 33.8 | 36.4 | 41.0 | 42.3 | 43.7 | 46.3 |
| Sixteen | 1 | +16 | 3.4 | 3.7 | 4.1 | 5.2 | 4.9 | 5.9 |
| Sixteen | 2 | +8 | 50.9 | 58.9 | 59.9 | 64.4 | 64.3 | 66.5 |
| Sixteen | 2 | +16 | 9.3 | 16.3 | 14.8 | 17.4 | 18.8 | 20.0 |

### Pixel RMSE in grey levels

| Forecast | +8 | +16 | +32 | +64 | +100 |
|---|---|---|---|---|---|
| Four | 17.12 | 25.18 | 34.77 | 37.11 | 37.26 |
| Eight | 16.66 | 23.96 | 32.40 | 34.14 | 34.06 |
| Sixteen | 18.02 | 25.80 | 30.74 | 31.56 | 32.49 |

We compute one RMSE per checkpoint, seed, exam and offset, then average. Each offset measures one frame.

### Position checks at the two short horizons (%)

| Forecast | Tick | Food | Centre | Missing | Poison | Small | Large | Straight | Turn | Still |
|---|---|---|---|---|---|---|---|---|---|---|
| Four | +8 | 61.5 | 61.6 | 0.3 | 69.6 | 61.3 | 61.9 | 81.3 | 39.9 | 1.0 |
| Four | +16 | 20.9 | 20.7 | 6.4 | 31.2 | 20.8 | 21.2 | 41.5 | 13.6 | 0.8 |
| Eight | +8 | 60.3 | 60.4 | 0.7 | 69.9 | 60.6 | 60.3 | 81.1 | 37.5 | 1.0 |
| Eight | +16 | 19.9 | 19.8 | 10.5 | 32.0 | 20.1 | 19.7 | 41.1 | 12.3 | 0.8 |
| Sixteen | +8 | 50.7 | 50.7 | 1.8 | 63.4 | 50.5 | 51.0 | 70.0 | 29.5 | 1.0 |
| Sixteen | +16 | 10.3 | 10.0 | 31.2 | 22.7 | 10.4 | 10.3 | 22.3 | 6.0 | 0.7 |

Missing food counts as a miss. Small means radius below 9.5 px. Straight and Turn split food by whether it stayed on course. Still holds each model’s final reconstruction fixed.

### Detected food, area and motion

| Forecast | Tick | Area ratio | Along (px) | Across (px) |
|---|---|---|---|---|
| Four | +8 | 1.01 | -0.43 | 1.06 |
| Four | +16 | 1.00 | -0.87 | 2.56 |
| Eight | +8 | 1.00 | -0.49 | 1.05 |
| Eight | +16 | 0.97 | -0.99 | 2.42 |
| Sixteen | +8 | 0.99 | -0.77 | 1.32 |
| Sixteen | +16 | 0.89 | -1.82 | 3.37 |

Area is the mean of the median painted-to-true area ratios. Motion errors use detected food on straight paths only. Negative along means behind. Across is unsigned. A dash marks an undefined average, including any group with no detections.

### Distinct first eight frames across 256 starts on exam 1001

| Forecast | Seed | 5k | 10k | 15k | 20k | 25k | 30k | 60k |
|---|---|---|---|---|---|---|---|---|
| Four | 1 | 256 | 256 | 256 | 256 | 256 | 256 | 256 |
| Four | 2 | 3 | 1 | 1 | 256 | 256 | 256 | 256 |
| Eight | 1 | 256 | 256 | 256 | 256 | 256 | 256 | 256 |
| Eight | 2 | 2 | 1 | 2 | 256 | 256 | 256 | 256 |
| Sixteen | 1 | 256 | 256 | 256 | 256 | 256 | 256 | 256 |
| Sixteen | 2 | 2 | 1 | 1 | 256 | 256 | 256 | 256 |

One distinct clip means every start produced the same eight rounded images. Different clips can still have very small pixel differences.

### New training runs

| Model | Seed | Parameters | Minutes | Ticks/s | Peak MiB |
|---|---|---|---|---|---|
| Four | 1 | 4,113,156 | 43.6 | 23.0 | 478 |
| Four | 2 | 4,113,156 | 40.0 | 25.0 | 484 |
| Eight | 1 | 4,113,348 | 43.9 | 22.8 | 502 |
| Eight | 2 | 4,113,348 | 40.2 | 24.9 | 504 |
| Sixteen | 1 | 4,113,732 | 44.1 | 22.7 | 558 |
| Sixteen | 2 | 4,113,732 | 40.0 | 25.0 | 562 |

Seed 1 ran on the RTX 3090 and seed 2 on the RTX 4090. The figures use the final training log and PyTorch peak allocation. Models shared the card and CPU workers scored closed checkpoints. Timing includes that contention.

## Verification

An independent review compared the joint gradients with explicit losses for all three lengths and verified the 100-frame feedback loop. The reader was checked against `wm_measures.read_things` on the same forecasts. A separate recount checked the 288 score files, eight decisions across the two readers and all 48 checkpoint omissions. The Stable column counts the main reader. All 24 of its omissions kept the comparisons unresolved. The centre reader gave one exception in 24 checks. Leaving out 40k put Sixteen behind Eight at +16. Both readers count a missing disc as a miss even if its candidate location is close. Centre and area checks help detect a model that paints oversized discs.

The CPU scoring batch was 64 throughout. Rounding can change a few pixels across devices or batch sizes. All three methods were scored in the same way. At +64 and +100, there were very few straight paths, so the motion breakdown is restricted to +8 and +16.

## Next

Keep Eight as the one-pass comparison for correcting drafts of the same eight frames. Check whether the corrections retain more discs and improve position on turns. In this experiment Eight located 41.1% of food discs on straight paths at +16 and 12.3% on paths that turned. The straight-line extrapolation from two real frames reached 25.9% overall, above every model’s six-save average.

## Reproduction

Use the [Makefile](Makefile) from this directory. Training uses CUDA PyTorch in `~/venvs/vm-gpu`. The CPU checks and scoring use `../dev/venv`. The run archive is `~/data/research/visual-motor-agent/exp_00161/`. Set `OUT` to a fresh absolute directory for another run.

1. Run `make test` followed by `make -j6 train`. The three methods for each seed share its GPU. Use `make status` to see training progress.
2. Run `make -j6 score` for the [CPU evaluation](../dev/forecast_eval.py). With `FOLLOW=1` the workers can start during training and wait for each closed checkpoint. The [vm-00154](../00154-frames-at-once/README.md) archive supplies the exam fingerprints.
3. Run `make tables` to produce `tables.md`, `forecast.npz` and `decisions.json`. Run `make check` for the [separate recount](../dev/forecast_check.py). It checks training inputs and initialization against the archive of [vm-00159](../00159-long-clips/README.md).
4. Run `make media` for the figures and movie. With the same absolute output directory, `../dev/venv/bin/python ../dev/forecast_report.py --out "$OUT"` prints the measurement tables used here.

The archive includes the source snapshots, checksums, logs, weights and the movie `videos/clip_forecast.mp4`. Only the small report figures are in Git.
