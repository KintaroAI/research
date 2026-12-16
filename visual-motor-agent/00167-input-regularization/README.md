# vm-00167 — Perturbing observations during training

**Complete, pending tag · 2026-12-16.** Source pending · [Task 00181](../tasks/00181-input-regularization.md) · [Makefile](Makefile) · [Model](../dev/regular_wm.py)

**Hiding some observed tokens during training improved forecasts on clean images.** Compared with the unmodified model, Mask raised food position accuracy from **60.3% to 65.6% at +8** and from **19.9% to 24.6% at +16**. These figures average the six saves from 35k through 60k. The gain met the [planned rule](../tasks/00181-input-regularization.md) on both seeds on all four exams at +8 and three of four at +16. It survived every paired checkpoint omission on both readers.

At +16 Mask lost track of 5.6% of food discs, down from 10.5%. It also placed more discs correctly on straight paths (48.5% versus 41.1%) and on turns (16.0% versus 12.3%). The gain still leaves a large problem at longer horizons. Only 3.6% were within tolerance at +32.

Adding small Gaussian offsets during training gave 61.0% at +8 and 20.0% at +16. Its comparison with Eight stayed unresolved. Mask versus Jitter also remained unresolved because the gains on seed 1 were below three points.

![Food and poison position accuracy by model, training seed and forecast horizon](images/forecast.png)

## Where training introduces noise

The encoder supplies six observed grids representing the latest 24 frames. In **Mask**, each of the 96 observed spatial tokens is independently set to zero with probability 1/16. An average of six tokens per sample are missing. In **Jitter**, each value receives independent Gaussian noise with standard deviation 0.05. Encoder outputs before perturbation lie between −1 and 1. We leave perturbed values unclipped.

Both the transformer input and the last grid used as the residual base receive this perturbation. The real reconstruction, future code targets and future pixel targets stay clean. The model never sees a noisy future target. There is a single deterministic pass per eight predicted frames at evaluation.

Use the same two training seeds and 60k real ticks as [Eight](../00161-forecast-length/README.md). The main question is whether this helps clean forecasts in unfamiliar worlds. The separate test below exposes the three trained models to the same damaged observations.

![Matched frames from a world where a disc turns early](images/turn.png)

The [matched movie](#reproduction) follows the same four scenes from exam 3001 through 100 forecast frames. Both training seeds see the same scenes.

## How much do missing inputs cost at 60k?

With the same initial tokens removed at test time, Mask lost an average of **1.3 points** at +8, versus **16.8 points** for Eight. At +16 it lost 1.2 points versus 9.4. Training with Gaussian jitter gave much less protection against missing tokens. These are descriptive tests on the final checkpoints.

For each exam we draw one set of masks and one set of Gaussian offsets shared across all models and seeds. Corrupt the six observed grids once. Predictions enter the next block unmodified. This table pools squared errors across the four exams before taking the square root. The ordinary forecast tables below average the four exam RMSEs.


Each seed pools four exams. Changes subtract the same model's clean result. The columns marked vs Eight subtract Eight's change for the same seed and input. Higher food accuracy and lower pixel RMSE are better.

| Model | Seed | Input | Tick | Food | Change (pp) | vs Eight (pp) | RMSE | Change | vs Eight |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eight | 1 | clean | 8 | 65.82% | +0.00 | +0.00 | 16.025 | +0.000 | +0.000 |
| Eight | 1 | clean | 16 | 25.24% | +0.00 | +0.00 | 23.309 | +0.000 | +0.000 |
| Eight | 1 | mask | 8 | 48.73% | -17.09 | +0.00 | 20.763 | +4.738 | +0.000 |
| Eight | 1 | mask | 16 | 15.48% | -9.77 | +0.00 | 27.814 | +4.505 | +0.000 |
| Eight | 1 | jitter | 8 | 65.14% | -0.68 | +0.00 | 16.175 | +0.150 | +0.000 |
| Eight | 1 | jitter | 16 | 23.68% | -1.56 | +0.00 | 23.451 | +0.142 | +0.000 |
| Eight | 2 | clean | 8 | 63.53% | +0.00 | +0.00 | 16.215 | +0.000 | +0.000 |
| Eight | 2 | clean | 16 | 21.58% | +0.00 | +0.00 | 23.266 | +0.000 | +0.000 |
| Eight | 2 | mask | 8 | 47.02% | -16.50 | +0.00 | 19.994 | +3.779 | +0.000 |
| Eight | 2 | mask | 16 | 12.60% | -8.98 | +0.00 | 27.465 | +4.199 | +0.000 |
| Eight | 2 | jitter | 8 | 61.72% | -1.81 | +0.00 | 16.368 | +0.153 | +0.000 |
| Eight | 2 | jitter | 16 | 20.56% | -1.03 | +0.00 | 23.418 | +0.151 | +0.000 |
| Mask | 1 | clean | 8 | 69.43% | +0.00 | +0.00 | 15.532 | +0.000 | +0.000 |
| Mask | 1 | clean | 16 | 29.00% | +0.00 | +0.00 | 22.772 | +0.000 | +0.000 |
| Mask | 1 | mask | 8 | 68.31% | -1.12 | +15.97 | 15.710 | +0.178 | -4.561 |
| Mask | 1 | mask | 16 | 27.73% | -1.27 | +8.50 | 22.986 | +0.214 | -4.291 |
| Mask | 1 | jitter | 8 | 68.51% | -0.93 | -0.24 | 15.641 | +0.109 | -0.041 |
| Mask | 1 | jitter | 16 | 28.08% | -0.93 | +0.63 | 22.859 | +0.087 | -0.055 |
| Mask | 2 | clean | 8 | 67.33% | +0.00 | +0.00 | 15.652 | +0.000 | +0.000 |
| Mask | 2 | clean | 16 | 25.29% | +0.00 | +0.00 | 22.855 | +0.000 | +0.000 |
| Mask | 2 | mask | 8 | 65.77% | -1.56 | +14.94 | 15.831 | +0.178 | -3.601 |
| Mask | 2 | mask | 16 | 24.17% | -1.12 | +7.86 | 23.038 | +0.183 | -4.016 |
| Mask | 2 | jitter | 8 | 65.77% | -1.56 | +0.24 | 15.775 | +0.123 | -0.030 |
| Mask | 2 | jitter | 16 | 25.15% | -0.15 | +0.88 | 22.969 | +0.114 | -0.037 |
| Jitter | 1 | clean | 8 | 66.75% | +0.00 | +0.00 | 15.753 | +0.000 | +0.000 |
| Jitter | 1 | clean | 16 | 27.39% | +0.00 | +0.00 | 22.907 | +0.000 | +0.000 |
| Jitter | 1 | mask | 8 | 51.17% | -15.58 | +1.51 | 21.212 | +5.460 | +0.721 |
| Jitter | 1 | mask | 16 | 17.38% | -10.01 | -0.24 | 27.575 | +4.668 | +0.163 |
| Jitter | 1 | jitter | 8 | 67.24% | +0.49 | +1.17 | 15.806 | +0.054 | -0.096 |
| Jitter | 1 | jitter | 16 | 27.00% | -0.39 | +1.17 | 22.972 | +0.065 | -0.078 |
| Jitter | 2 | clean | 8 | 65.58% | +0.00 | +0.00 | 15.942 | +0.000 | +0.000 |
| Jitter | 2 | clean | 16 | 24.32% | +0.00 | +0.00 | 23.052 | +0.000 | +0.000 |
| Jitter | 2 | mask | 8 | 50.54% | -15.04 | +1.46 | 20.900 | +4.958 | +1.179 |
| Jitter | 2 | mask | 16 | 16.41% | -7.91 | +1.07 | 27.522 | +4.471 | +0.272 |
| Jitter | 2 | jitter | 8 | 65.23% | -0.34 | +1.46 | 16.008 | +0.066 | -0.087 |
| Jitter | 2 | jitter | 16 | 25.15% | +0.83 | +1.86 | 23.132 | +0.080 | -0.071 |

## Measurements

These are exploratory runs with two training seeds. Each of four open exam recordings contributes 256 starts. At each offset the position reader checks 512 food discs per exam and counts detections within two pixels of the true position. The tables give equal weight to the exams, seeds and indicated checkpoints. The same starts recur across saves. The straight-line reference uses known object masks to read the position of each disc in the last two frames. The models see only the images. The final exam remains closed.

![Food position accuracy at successive checkpoints, separated by training seed](images/checkpoints.png)

### Food discs within two pixels, 35k–60k (%)

| Forecast | +8 | +16 | +32 | +64 | +100 |
|---|---|---|---|---|---|
| Eight | 60.3 | 19.9 | 2.5 | 0.4 | 0.3 |
| Mask | 65.6 | 24.6 | 3.6 | 0.5 | 0.4 |
| Jitter | 61.0 | 20.0 | 2.6 | 0.5 | 0.4 |
| Straight line | 60.8 | 25.9 | 4.5 | 0.8 | 0.4 |

The straight line extends the motion measured from the last two real frames. Each model rolls forward on its own predictions.

### Both seeds and the 60k endpoint (%)

| Forecast | Seed | 35k–60k +8 | 35k–60k +16 | 60k +8 | 60k +16 |
|---|---|---|---|---|---|
| Eight | 1 | 62.4 | 21.8 | 65.8 | 25.2 |
| Eight | 2 | 58.2 | 18.0 | 63.5 | 21.6 |
| Mask | 1 | 66.9 | 25.9 | 69.4 | 29.0 |
| Mask | 2 | 64.2 | 23.4 | 67.3 | 25.3 |
| Jitter | 1 | 65.3 | 24.4 | 66.7 | 27.4 |
| Jitter | 2 | 56.7 | 15.7 | 65.6 | 24.3 |

### Paired differences in percentage points

| Comparison | Tick | Seed 1 | Seed 2 | Position | Stable | Centre |
|---|---|---|---|---|---|---|
| Mask minus Eight | +8 | +4.5 | +6.0 | ahead | 6/6 | ahead |
| Mask minus Eight | +16 | +4.0 | +5.4 | ahead | 6/6 | ahead |
| Jitter minus Eight | +8 | +2.9 | -1.5 | unresolved | 6/6 | unresolved |
| Jitter minus Eight | +16 | +2.6 | -2.3 | unresolved | 6/6 | unresolved |
| Mask minus Jitter | +8 | +1.6 | +7.5 | unresolved | 6/6 | unresolved |
| Mask minus Jitter | +16 | +1.5 | +7.7 | unresolved | 6/6 | unresolved |

The two gaps average the exams. The decision requires a difference of at least three points for both seeds on the same three or more exams, using unrounded scores. Stable counts how often the decision held when one paired checkpoint was left out. Centre uses the alternative reader that accounts for ties.

### Paired checkpoints, food within two pixels (%)

| Forecast | Seed | Tick | 35k | 40k | 45k | 50k | 55k | 60k |
|---|---|---|---|---|---|---|---|---|
| Eight | 1 | +8 | 56.2 | 60.5 | 62.2 | 64.7 | 64.9 | 65.8 |
| Eight | 1 | +16 | 17.1 | 21.2 | 22.6 | 21.6 | 23.3 | 25.2 |
| Eight | 2 | +8 | 45.9 | 53.5 | 56.5 | 64.6 | 65.3 | 63.5 |
| Eight | 2 | +16 | 9.2 | 16.3 | 14.8 | 21.7 | 24.2 | 21.6 |
| Mask | 1 | +8 | 63.2 | 64.6 | 66.7 | 68.8 | 68.7 | 69.4 |
| Mask | 1 | +16 | 22.3 | 23.8 | 25.3 | 25.5 | 29.2 | 29.0 |
| Mask | 2 | +8 | 55.6 | 62.7 | 63.7 | 66.1 | 69.9 | 67.3 |
| Mask | 2 | +16 | 17.6 | 21.6 | 21.9 | 25.1 | 28.7 | 25.3 |
| Jitter | 1 | +8 | 62.5 | 63.1 | 66.5 | 65.4 | 67.5 | 66.7 |
| Jitter | 1 | +16 | 22.0 | 22.7 | 24.1 | 25.0 | 25.4 | 27.4 |
| Jitter | 2 | +8 | 41.3 | 50.0 | 59.0 | 59.8 | 64.8 | 65.6 |
| Jitter | 2 | +16 | 2.2 | 11.1 | 15.0 | 18.5 | 22.9 | 24.3 |

### Pixel RMSE in grey levels

| Forecast | +8 | +16 | +32 | +64 | +100 |
|---|---|---|---|---|---|
| Eight | 16.66 | 23.96 | 32.40 | 34.14 | 34.06 |
| Mask | 15.95 | 23.20 | 33.03 | 35.71 | 35.88 |
| Jitter | 16.61 | 23.98 | 32.49 | 34.81 | 35.31 |

We compute one RMSE per checkpoint, seed, exam and offset, then average. Each offset measures one frame.

### Position checks at the two short horizons (%)

| Forecast | Tick | Food | Centre | Missing | Poison | Small | Large | Straight | Turn | Still |
|---|---|---|---|---|---|---|---|---|---|---|
| Eight | +8 | 60.3 | 60.4 | 0.7 | 69.9 | 60.6 | 60.3 | 81.1 | 37.5 | 1.0 |
| Eight | +16 | 19.9 | 19.8 | 10.5 | 32.0 | 20.1 | 19.7 | 41.1 | 12.3 | 0.8 |
| Mask | +8 | 65.6 | 65.7 | 0.4 | 76.0 | 65.8 | 65.4 | 85.3 | 43.9 | 1.0 |
| Mask | +16 | 24.6 | 24.5 | 5.6 | 39.1 | 24.5 | 24.8 | 48.5 | 16.0 | 0.8 |
| Jitter | +8 | 61.0 | 61.1 | 0.9 | 70.6 | 61.1 | 61.1 | 81.3 | 38.8 | 1.0 |
| Jitter | +16 | 20.0 | 19.9 | 14.5 | 32.3 | 20.4 | 19.7 | 41.5 | 12.4 | 0.7 |

Missing food counts as a miss. Small means radius below 9.5 px. Straight and Turn split food by whether it stayed on course. Still holds each model’s final reconstruction fixed.

### Detected food, area and motion

| Forecast | Tick | Area ratio | Along (px) | Across (px) |
|---|---|---|---|---|
| Eight | +8 | 1.00 | -0.49 | 1.05 |
| Eight | +16 | 0.97 | -0.99 | 2.42 |
| Mask | +8 | 1.01 | -0.40 | 0.94 |
| Mask | +16 | 0.99 | -0.78 | 2.26 |
| Jitter | +8 | 0.99 | -0.51 | 1.02 |
| Jitter | +16 | 0.96 | -1.00 | 2.45 |

Area is the mean of the median painted-to-true area ratios. Motion errors use detected food on straight paths only. Negative along means behind. Across is unsigned. A dash marks an undefined average, including any group with no detections.

### Distinct first eight frames across 256 starts on exam 1001

| Forecast | Seed | 5k | 10k | 15k | 20k | 25k | 30k | 60k |
|---|---|---|---|---|---|---|---|---|
| Eight | 1 | 256 | 256 | 256 | 256 | 256 | 256 | 256 |
| Eight | 2 | 2 | 1 | 2 | 256 | 256 | 256 | 256 |
| Mask | 1 | 256 | 256 | 256 | 256 | 256 | 256 | 256 |
| Mask | 2 | 2 | 1 | 4 | 256 | 256 | 256 | 256 |
| Jitter | 1 | 256 | 256 | 256 | 256 | 256 | 256 | 256 |
| Jitter | 2 | 7 | 2 | 2 | 256 | 256 | 256 | 256 |

One distinct clip means every start produced the same eight rounded images. Different clips can still have very small pixel differences.

### New training runs

| Model | Seed | Parameters | Minutes | Ticks/s | Peak MiB |
|---|---|---|---|---|---|
| Mask | 1 | 4,113,348 | 27.2 | 36.7 | 502 |
| Mask | 2 | 4,113,348 | 27.0 | 37.0 | 504 |
| Jitter | 1 | 4,113,348 | 27.1 | 37.0 | 502 |
| Jitter | 2 | 4,113,348 | 26.9 | 37.2 | 504 |

Seed 1 ran on the RTX 3090 and seed 2 on the RTX 4090. The figures use the final training log and PyTorch peak allocation. Models shared the card and CPU workers scored closed checkpoints. Timing includes that contention.

## Verification

The code review and tests checked the distributions, isolation of prediction targets and clean evaluation path. The run checks matched the input streams, weights at initialization and checkpoints. An independent recount verified 288 clean score records, 12 decisions over both readers and 72 checkpoint omissions. Every omission preserved its decision. Stable counts the main reader.

At 10k on exam 1001, seed 2 of Mask produced one distinct clip from 256 starts. Jitter produced two. Both had recovered to 256 distinct clips by 20k. The clean food scores in the 60k input probe matched the ordinary endpoint at both horizons for each model and seed when pooled over exams.

## Next

The most useful next check is whether the masking advantage lasts at 120k and 240k under the same paired training budgets. This is a two-seed result at 60k. Keep the one-pass, four-frame encoder and the 4 × 4 grid fixed for that comparison. No change to inference is required.

## Reproduction

Use the [Makefile](Makefile) from this directory. Training uses CUDA PyTorch in `~/venvs/vm-gpu`. The CPU checks and scoring use `../dev/venv`. The run archive is `~/data/research/visual-motor-agent/exp_00167/`. Set `OUT` to a fresh absolute directory for another run.

1. Run `make test`, then `make -j4 train` for two methods on two GPUs. Run `make status` to see the latest training logs.
2. Run `make -j4 score` for the CPU evaluation. Set `FOLLOW=1` to start during training and wait for closed checkpoints. The Eight reference readings come from vm-00161.
3. Run `make tables` and `make check` to summarize and recount the measurements. Run `make probe` for the perturbed-input comparison. Run `../dev/venv/bin/python ../dev/forecast_report.py --out "$OUT"` to print the common tables.
4. Run `make media` to reproduce the figures and video.

The archive includes the source snapshots, checksums, logs, weights and the movie `videos/clip_forecast.mp4`. Only the small report figures are in Git.
