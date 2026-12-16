# vm-00163 — A second decoder for changes between frames

**Complete, pending tag · 2026-12-16.** Source pending · [Task 00177](../tasks/00177-second-decoder.md) · [Makefile](Makefile) · [Model](../dev/decoder_wm.py)

**Training a second decoder to predict motion gave no consistent improvement.** At +16 the main decoder put **19.5%** of food discs within two pixels when the second decoder learned frame differences. A second decoder learning the original image reached **20.6%**. The single-decoder reference reached **19.9%**. These are averages over the last six checkpoints from 35k to 60k.

The change target trailed the repeated image by 3.7 percentage points on seed 1 and led by 1.7 on seed 2. The order also switched at +8. All three paired comparisons at both horizons remained unresolved under the [planned rule](../tasks/00177-second-decoder.md).

There was little evidence of better motion tracking on paths that turned. At +16 Change reached 12.2% on turns, Repeat 12.8% and Eight 12.3%. At +32, averaged over both seeds, every model put fewer than 3% of food discs within tolerance.

![Food and poison position accuracy by model, training seed and forecast horizon](images/forecast.png)

## What the second decoder sees

Each sample contains 24 observed frames and eight future frames. Every four-frame clip becomes a 4 × 4 grid with 64 numbers per cell. A single transformer predicts the two future grids. The regular decoder converts them to images and a second, independently initialized decoder learns from the same grids.

**Change** learns the signed difference from the previous frame. On intensities scaled to [0, 1] its target is `(1 + x[t] - x[t-1]) / 2`, with no change at 0.5. **Repeat** learns to paint the image again. Both second decoders skip the first frame of the sample for reconstruction. They use all eight forecast frames, including the transition from the last observation.

We add half the auxiliary mean squared error to each image loss, reconstruction and forecast. Equal loss weights need not yield equal gradient magnitudes for the two targets. The main decoder, encoder and transformer start with the weights of [Eight](../00161-forecast-length/README.md). Both extra decoders start with the same additional weights for a given seed. Auxiliary forecast gradients reach the shared transformer and encoder. At evaluation, only the main decoder produces images.

Comparing Change with Repeat tests the choice of auxiliary target. Eight provides a one-decoder reference. All models use the same 60k online ticks and two training seeds.

![Matched frames from a world where a disc turns early](images/turn.png)

The [matched movie](#reproduction) follows the same four scenes from exam 3001 through 100 forecast frames. Both training seeds see the same scenes.

## Measurements

These are exploratory runs with two training seeds. Each of four open exam recordings contributes 256 starts. At each offset the position reader checks 512 food discs per exam and counts detections within two pixels of the true position. The tables give equal weight to the exams, seeds and indicated checkpoints. The same starts recur across saves. The straight-line reference uses known object masks to read the position of each disc in the last two frames. The models see only the images. The final exam remains closed.

![Food position accuracy at successive checkpoints, separated by training seed](images/checkpoints.png)

### Food discs within two pixels, 35k–60k (%)

| Forecast | +8 | +16 | +32 | +64 | +100 |
|---|---|---|---|---|---|
| Eight | 60.3 | 19.9 | 2.5 | 0.4 | 0.3 |
| Change | 60.3 | 19.5 | 2.5 | 0.4 | 0.3 |
| Repeat | 61.3 | 20.6 | 2.8 | 0.6 | 0.3 |
| Straight line | 60.8 | 25.9 | 4.5 | 0.8 | 0.4 |

The straight line extends the motion measured from the last two real frames. Each model rolls forward on its own predictions.

### Both seeds and the 60k endpoint (%)

| Forecast | Seed | 35k–60k +8 | 35k–60k +16 | 60k +8 | 60k +16 |
|---|---|---|---|---|---|
| Eight | 1 | 62.4 | 21.8 | 65.8 | 25.2 |
| Eight | 2 | 58.2 | 18.0 | 63.5 | 21.6 |
| Change | 1 | 60.1 | 19.8 | 63.8 | 22.2 |
| Change | 2 | 60.5 | 19.3 | 65.4 | 24.3 |
| Repeat | 1 | 64.5 | 23.5 | 68.6 | 27.1 |
| Repeat | 2 | 58.1 | 17.6 | 65.3 | 23.9 |

### Paired differences in percentage points

| Comparison | Tick | Seed 1 | Seed 2 | Position | Stable | Centre |
|---|---|---|---|---|---|---|
| Change minus Repeat | +8 | -4.5 | +2.4 | unresolved | 6/6 | unresolved |
| Change minus Repeat | +16 | -3.7 | +1.7 | unresolved | 6/6 | unresolved |
| Change minus Eight | +8 | -2.3 | +2.3 | unresolved | 6/6 | unresolved |
| Change minus Eight | +16 | -2.1 | +1.3 | unresolved | 6/6 | unresolved |
| Repeat minus Eight | +8 | +2.1 | -0.1 | unresolved | 6/6 | unresolved |
| Repeat minus Eight | +16 | +1.7 | -0.3 | unresolved | 6/6 | unresolved |

The two gaps average the exams. The decision requires a difference of at least three points for both seeds on the same three or more exams, using unrounded scores. Stable counts how often the decision held when one paired checkpoint was left out. Centre uses the alternative reader that accounts for ties.

### Paired checkpoints, food within two pixels (%)

| Forecast | Seed | Tick | 35k | 40k | 45k | 50k | 55k | 60k |
|---|---|---|---|---|---|---|---|---|
| Eight | 1 | +8 | 56.2 | 60.5 | 62.2 | 64.7 | 64.9 | 65.8 |
| Eight | 1 | +16 | 17.1 | 21.2 | 22.6 | 21.6 | 23.3 | 25.2 |
| Eight | 2 | +8 | 45.9 | 53.5 | 56.5 | 64.6 | 65.3 | 63.5 |
| Eight | 2 | +16 | 9.2 | 16.3 | 14.8 | 21.7 | 24.2 | 21.6 |
| Change | 1 | +8 | 53.5 | 59.3 | 59.3 | 61.0 | 63.4 | 63.8 |
| Change | 1 | +16 | 16.0 | 19.3 | 17.8 | 20.2 | 23.2 | 22.2 |
| Change | 2 | +8 | 46.0 | 58.6 | 60.3 | 64.8 | 67.9 | 65.4 |
| Change | 2 | +16 | 9.2 | 16.4 | 18.6 | 20.8 | 26.4 | 24.3 |
| Repeat | 1 | +8 | 60.9 | 61.9 | 63.2 | 65.2 | 67.2 | 68.6 |
| Repeat | 1 | +16 | 21.2 | 21.6 | 22.0 | 23.2 | 26.0 | 27.1 |
| Repeat | 2 | +8 | 43.0 | 54.2 | 59.0 | 62.9 | 64.3 | 65.3 |
| Repeat | 2 | +16 | 6.5 | 14.8 | 17.5 | 19.0 | 23.9 | 23.9 |

### Pixel RMSE in grey levels

| Forecast | +8 | +16 | +32 | +64 | +100 |
|---|---|---|---|---|---|
| Eight | 16.66 | 23.96 | 32.40 | 34.14 | 34.06 |
| Change | 16.69 | 24.01 | 32.57 | 34.35 | 34.29 |
| Repeat | 16.62 | 24.05 | 32.68 | 34.98 | 35.30 |

We compute one RMSE per checkpoint, seed, exam and offset, then average. Each offset measures one frame.

### Position checks at the two short horizons (%)

| Forecast | Tick | Food | Centre | Missing | Poison | Small | Large | Straight | Turn | Still |
|---|---|---|---|---|---|---|---|---|---|---|
| Eight | +8 | 60.3 | 60.4 | 0.7 | 69.9 | 60.6 | 60.3 | 81.1 | 37.5 | 1.0 |
| Eight | +16 | 19.9 | 19.8 | 10.5 | 32.0 | 20.1 | 19.7 | 41.1 | 12.3 | 0.8 |
| Change | +8 | 60.3 | 60.2 | 0.6 | 70.6 | 60.0 | 60.8 | 80.8 | 37.8 | 1.0 |
| Change | +16 | 19.5 | 19.3 | 10.8 | 32.6 | 19.6 | 19.6 | 40.0 | 12.2 | 0.7 |
| Repeat | +8 | 61.3 | 61.3 | 1.0 | 70.4 | 61.0 | 61.8 | 82.1 | 38.5 | 1.0 |
| Repeat | +16 | 20.6 | 20.5 | 11.4 | 33.0 | 20.7 | 20.6 | 42.2 | 12.8 | 0.8 |

Missing food counts as a miss. Small means radius below 9.5 px. Straight and Turn split food by whether it stayed on course. Still holds each model’s final reconstruction fixed.

### Detected food, area and motion

| Forecast | Tick | Area ratio | Along (px) | Across (px) |
|---|---|---|---|---|
| Eight | +8 | 1.00 | -0.49 | 1.05 |
| Eight | +16 | 0.97 | -0.99 | 2.42 |
| Change | +8 | 1.00 | -0.55 | 1.03 |
| Change | +16 | 0.98 | -1.05 | 2.49 |
| Repeat | +8 | 0.99 | -0.44 | 1.02 |
| Repeat | +16 | 0.97 | -0.91 | 2.47 |

Area is the mean of the median painted-to-true area ratios. Motion errors use detected food on straight paths only. Negative along means behind. Across is unsigned. A dash marks an undefined average, including any group with no detections.

### Distinct first eight frames across 256 starts on exam 1001

| Forecast | Seed | 5k | 10k | 15k | 20k | 25k | 30k | 60k |
|---|---|---|---|---|---|---|---|---|
| Eight | 1 | 256 | 256 | 256 | 256 | 256 | 256 | 256 |
| Eight | 2 | 2 | 1 | 2 | 256 | 256 | 256 | 256 |
| Change | 1 | 256 | 256 | 256 | 256 | 256 | 256 | 256 |
| Change | 2 | 7 | 2 | 2 | 256 | 256 | 256 | 256 |
| Repeat | 1 | 256 | 256 | 256 | 256 | 256 | 256 | 256 |
| Repeat | 2 | 1 | 2 | 2 | 256 | 256 | 256 | 256 |

One distinct clip means every start produced the same eight rounded images. Different clips can still have very small pixel differences.

### New training runs

| Model | Seed | Parameters | Minutes | Ticks/s | Peak MiB |
|---|---|---|---|---|---|
| Change | 1 | 4,820,392 | 30.8 | 32.5 | 559 |
| Change | 2 | 4,820,392 | 29.8 | 33.6 | 563 |
| Repeat | 1 | 4,820,392 | 30.8 | 32.5 | 554 |
| Repeat | 2 | 4,820,392 | 29.6 | 33.8 | 560 |

Seed 1 ran on the RTX 3090 and seed 2 on the RTX 4090. The figures use the final training log and PyTorch peak allocation. Models shared the card and CPU workers scored closed checkpoints. Timing includes that contention.

## Verification

The code review and tests checked the target at the observation boundary, gradients into the shared encoder and predictor, and the independence of inference from the extra decoder. The run checks matched the training inputs, initial weights and checkpoint sequences. A separate recount verified 288 records including the reference, 12 decisions across the two readers and 72 paired omissions. Every decision stayed unresolved. The Stable column counts the main reader.

On the working exam at 15k, each new seed 2 model returned just two distinct eight-frame clips over 256 starts. Both returned 256 distinct clips at 20k. The second decoder did not prevent this temporary loss of variation.

## Next

Keep the original image decoder. The second decoder adds 707,044 parameters in training and gave no reliable gain here. This result applies to the two targets, scaling and budget we tried. A separate question is whether giving the encoder and decoder time to learn reconstruction first makes the transformer easier to train.

## Reproduction

Use the [Makefile](Makefile) from this directory. Training uses CUDA PyTorch in `~/venvs/vm-gpu`. The CPU checks and scoring use `../dev/venv`. The run archive is `~/data/research/visual-motor-agent/exp_00163/`. Set `OUT` to a fresh absolute directory for another run.

1. Run `make test`, then `make -j4 train` for two methods on two GPUs. Run `make status` to see the latest training logs.
2. Run `make -j4 score` for the CPU evaluation. Set `FOLLOW=1` to start during training and wait for closed checkpoints. The Eight reference readings come from vm-00161.
3. Run `make tables` and `make check` to summarize and recount the measurements. Run `../dev/venv/bin/python ../dev/forecast_report.py --out "$OUT"` to print the common tables.
4. Run `make media` to reproduce the figures and video.

The archive includes the source snapshots, checksums, logs, weights and the movie `videos/clip_forecast.mp4`. Only the small report figures are in Git.
