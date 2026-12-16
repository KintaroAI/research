# vm-00166 — Spatial compression at a fixed latent and token count

**Complete, pending tag · 2026-12-16.** Source pending · [Task 00180](../tasks/00180-spatial-compression.md) · [Makefile](Makefile) · [Model](../dev/grid_wm.py)

**Keep the 4 × 4 grid as the reference.** Packing the same number of latent values into a 2 × 2 grid gave much worse forecasts. At +16 it located **2.2%** of food discs within two pixels, compared with **19.9%** for the reference. The 8 × 8 grid reached **16.8%**. Both larger grids beat the coarsest design at +8 and +16 on both seeds under the [planned rule](../tasks/00180-spatial-compression.md).

Going from 4 × 4 to 8 × 8 had a different effect on each seed. At +16 Fine trailed by 10.3 points on seed 1 and led by 4.0 on seed 2. That comparison remains unresolved. These numbers average checkpoints from 35k through 60k.

Coarse often lost track of discs. At +16 the reader missed 45.0% of food discs entirely, compared with 10.5% for Eight and 19.1% for Fine. Even on straight paths, Coarse placed only 3.4% within tolerance. Its problem showed up before any need to predict turns.

![Food and poison position accuracy by model, training seed and forecast horizon](images/forecast.png)

## What fits in one clip

Each method compresses four 64 × 64 frames into 1,024 values. We keep the input to the transformer fixed at 16 tokens of 64 values. Changing the native spatial grid changes how much each cell represents.

| Model | Native shape | Downsampling stages | Encoder parameters | Decoder parameters |
|---|---|---:|---:|---:|
| Coarse | 2 × 2 × 256 | 5 | 708,312 | 708,060 |
| Eight | 4 × 4 × 64 | 4 | 707,104 | 707,044 |
| Fine | 8 × 8 × 16 | 3 | 708,048 | 708,036 |

Coarse distributes the 256 channels at one cell over four adjacent transformer tokens. Fine groups four adjacent cells into one token. The decoder reverses the permutation. No spatial interpolation is involved. The matched encoder and decoder budgets differ by less than 0.18% per component. Depth, receptive field and grouping also change, so these results compare whole codec designs.

Each model has the same initial transformer weights as [Eight](../00161-forecast-length/README.md). The transformer sees 24 frames and forecasts eight. Training uses 60k ticks per seed with the same joint losses. The primary comparisons are Coarse and Fine separately against Eight. We also report Fine versus Coarse.

![Matched frames from a world where a disc turns early](images/turn.png)

The [matched movie](#reproduction) follows the same four scenes from exam 3001 through 100 forecast frames. Both training seeds see the same scenes.

## Measurements

These are exploratory runs with two training seeds. Each of four open exam recordings contributes 256 starts. At each offset the position reader checks 512 food discs per exam and counts detections within two pixels of the true position. The tables give equal weight to the exams, seeds and indicated checkpoints. The same starts recur across saves. The straight-line reference uses known object masks to read the position of each disc in the last two frames. The models see only the images. The final exam remains closed.

![Food position accuracy at successive checkpoints, separated by training seed](images/checkpoints.png)

### Food discs within two pixels, 35k–60k (%)

| Forecast | +8 | +16 | +32 | +64 | +100 |
|---|---|---|---|---|---|
| Eight | 60.3 | 19.9 | 2.5 | 0.4 | 0.3 |
| Coarse | 17.6 | 2.2 | 0.5 | 0.3 | 0.4 |
| Fine | 55.5 | 16.8 | 2.0 | 0.3 | 0.2 |
| Straight line | 60.8 | 25.9 | 4.5 | 0.8 | 0.4 |

The straight line extends the motion measured from the last two real frames. Each model rolls forward on its own predictions.

### Both seeds and the 60k endpoint (%)

| Forecast | Seed | 35k–60k +8 | 35k–60k +16 | 60k +8 | 60k +16 |
|---|---|---|---|---|---|
| Eight | 1 | 62.4 | 21.8 | 65.8 | 25.2 |
| Eight | 2 | 58.2 | 18.0 | 63.5 | 21.6 |
| Coarse | 1 | 16.4 | 2.0 | 23.3 | 2.6 |
| Coarse | 2 | 18.8 | 2.4 | 22.9 | 3.7 |
| Fine | 1 | 48.2 | 11.5 | 53.8 | 15.2 |
| Fine | 2 | 62.7 | 22.0 | 67.1 | 26.0 |

### Paired differences in percentage points

| Comparison | Tick | Seed 1 | Seed 2 | Position | Stable | Centre |
|---|---|---|---|---|---|---|
| Coarse minus Eight | +8 | -46.0 | -39.5 | behind | 6/6 | behind |
| Coarse minus Eight | +16 | -19.8 | -15.5 | behind | 6/6 | behind |
| Fine minus Eight | +8 | -14.2 | +4.5 | unresolved | 6/6 | unresolved |
| Fine minus Eight | +16 | -10.3 | +4.0 | unresolved | 6/6 | unresolved |
| Fine minus Coarse | +8 | +31.8 | +43.9 | ahead | 6/6 | ahead |
| Fine minus Coarse | +16 | +9.5 | +19.6 | ahead | 6/6 | ahead |

The two gaps average the exams. The decision requires a difference of at least three points for both seeds on the same three or more exams, using unrounded scores. Stable counts how often the decision held when one paired checkpoint was left out. Centre uses the alternative reader that accounts for ties.

### Paired checkpoints, food within two pixels (%)

| Forecast | Seed | Tick | 35k | 40k | 45k | 50k | 55k | 60k |
|---|---|---|---|---|---|---|---|---|
| Eight | 1 | +8 | 56.2 | 60.5 | 62.2 | 64.7 | 64.9 | 65.8 |
| Eight | 1 | +16 | 17.1 | 21.2 | 22.6 | 21.6 | 23.3 | 25.2 |
| Eight | 2 | +8 | 45.9 | 53.5 | 56.5 | 64.6 | 65.3 | 63.5 |
| Eight | 2 | +16 | 9.2 | 16.3 | 14.8 | 21.7 | 24.2 | 21.6 |
| Coarse | 1 | +8 | 8.6 | 12.9 | 15.0 | 17.4 | 21.3 | 23.3 |
| Coarse | 1 | +16 | 1.3 | 1.6 | 1.7 | 2.3 | 2.4 | 2.6 |
| Coarse | 2 | +8 | 12.0 | 17.1 | 19.2 | 20.3 | 21.2 | 22.9 |
| Coarse | 2 | +16 | 1.4 | 2.4 | 2.1 | 2.6 | 2.6 | 3.7 |
| Fine | 1 | +8 | 39.2 | 47.9 | 46.1 | 49.8 | 52.6 | 53.8 |
| Fine | 1 | +16 | 6.7 | 11.1 | 11.5 | 12.1 | 12.4 | 15.2 |
| Fine | 2 | +8 | 57.0 | 60.6 | 61.6 | 64.0 | 65.9 | 67.1 |
| Fine | 2 | +16 | 17.0 | 19.8 | 21.8 | 24.6 | 22.7 | 26.0 |

### Pixel RMSE in grey levels

| Forecast | +8 | +16 | +32 | +64 | +100 |
|---|---|---|---|---|---|
| Eight | 16.66 | 23.96 | 32.40 | 34.14 | 34.06 |
| Coarse | 23.29 | 30.12 | 32.32 | 32.58 | 33.09 |
| Fine | 17.58 | 25.29 | 32.73 | 34.15 | 34.17 |

We compute one RMSE per checkpoint, seed, exam and offset, then average. Each offset measures one frame.

### Position checks at the two short horizons (%)

| Forecast | Tick | Food | Centre | Missing | Poison | Small | Large | Straight | Turn | Still |
|---|---|---|---|---|---|---|---|---|---|---|
| Eight | +8 | 60.3 | 60.4 | 0.7 | 69.9 | 60.6 | 60.3 | 81.1 | 37.5 | 1.0 |
| Eight | +16 | 19.9 | 19.8 | 10.5 | 32.0 | 20.1 | 19.7 | 41.1 | 12.3 | 0.8 |
| Coarse | +8 | 17.6 | 17.2 | 8.1 | 14.3 | 16.5 | 19.1 | 24.1 | 10.4 | 1.1 |
| Coarse | +16 | 2.2 | 2.2 | 45.0 | 2.9 | 2.1 | 2.3 | 3.4 | 1.8 | 0.7 |
| Fine | +8 | 55.5 | 55.4 | 2.6 | 71.0 | 55.5 | 55.5 | 77.9 | 30.8 | 1.0 |
| Fine | +16 | 16.8 | 16.6 | 19.1 | 31.3 | 17.1 | 16.5 | 35.3 | 10.1 | 0.8 |

Missing food counts as a miss. Small means radius below 9.5 px. Straight and Turn split food by whether it stayed on course. Still holds each model’s final reconstruction fixed.

### Detected food, area and motion

| Forecast | Tick | Area ratio | Along (px) | Across (px) |
|---|---|---|---|---|
| Eight | +8 | 1.00 | -0.49 | 1.05 |
| Eight | +16 | 0.97 | -0.99 | 2.42 |
| Coarse | +8 | 0.95 | -2.39 | 2.56 |
| Coarse | +16 | 0.86 | -3.04 | 4.87 |
| Fine | +8 | 1.00 | -0.68 | 1.08 |
| Fine | +16 | 0.98 | -1.36 | 2.73 |

Area is the mean of the median painted-to-true area ratios. Motion errors use detected food on straight paths only. Negative along means behind. Across is unsigned. A dash marks an undefined average, including any group with no detections.

### Distinct first eight frames across 256 starts on exam 1001

| Forecast | Seed | 5k | 10k | 15k | 20k | 25k | 30k | 60k |
|---|---|---|---|---|---|---|---|---|
| Eight | 1 | 256 | 256 | 256 | 256 | 256 | 256 | 256 |
| Eight | 2 | 2 | 1 | 2 | 256 | 256 | 256 | 256 |
| Coarse | 1 | 256 | 256 | 256 | 256 | 256 | 256 | 256 |
| Coarse | 2 | 256 | 256 | 256 | 256 | 256 | 256 | 256 |
| Fine | 1 | 256 | 256 | 256 | 256 | 256 | 256 | 256 |
| Fine | 2 | 256 | 256 | 256 | 256 | 256 | 256 | 256 |

One distinct clip means every start produced the same eight rounded images. Different clips can still have very small pixel differences.

### New training runs

| Model | Seed | Parameters | Minutes | Ticks/s | Peak MiB |
|---|---|---|---|---|---|
| Coarse | 1 | 4,115,572 | 30.1 | 33.2 | 477 |
| Coarse | 2 | 4,115,572 | 27.5 | 36.4 | 468 |
| Fine | 1 | 4,115,284 | 26.9 | 37.2 | 570 |
| Fine | 2 | 4,115,284 | 25.3 | 39.5 | 596 |

Seed 1 ran on the RTX 3090 and seed 2 on the RTX 4090. The figures use the final training log and PyTorch peak allocation. Models shared the card and CPU workers scored closed checkpoints. Timing includes that contention.

## Verification

The tests and independent review checked the two permutations and their inverses, matched transformer initialization, parameter budgets and gradient paths. The run checks confirmed the paired inputs and checkpoint sequences. An independent recount verified 288 score records, 12 decisions across the main and centre readers and 72 paired omissions. Both readers gave the same decisions. Every omission preserved the decision. The Stable column counts the main reader.

On the working exam both new designs produced 256 distinct clips from 256 starts on each seed at 5k, 10k and 15k. Coarse therefore did poorly despite producing varied forecasts.

## Next

Keep 4 × 4 for the rest of the batch. This comparison rules against the particular 2 × 2 design tested here. It leaves open whether a different way of allocating channels or grouping cells would help on a denser grid.

## Reproduction

Use the [Makefile](Makefile) from this directory. Training uses CUDA PyTorch in `~/venvs/vm-gpu`. The CPU checks and scoring use `../dev/venv`. The run archive is `~/data/research/visual-motor-agent/exp_00166/`. Set `OUT` to a fresh absolute directory for another run.

1. Run `make test`, then `make -j4 train` for two methods on two GPUs. Run `make status` to see the latest training logs.
2. Run `make -j4 score` for the CPU evaluation. Set `FOLLOW=1` to start during training and wait for closed checkpoints. The Eight reference readings come from vm-00161.
3. Run `make tables` and `make check` to summarize and recount the measurements. Run `../dev/venv/bin/python ../dev/forecast_report.py --out "$OUT"` to print the common tables.
4. Run `make media` to reproduce the figures and video.

The archive includes the source snapshots, checksums, logs, weights and the movie `videos/clip_forecast.mp4`. Only the small report figures are in Git.
