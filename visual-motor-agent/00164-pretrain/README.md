# vm-00164 — Reconstructing before forecasting

**Complete, pending tag · 2026-12-16.** Source pending · [Task 00178](../tasks/00178-pretrain.md) · [Makefile](Makefile) · [Model](../dev/pretrain_wm.py)

**Keep training the encoder and decoder alongside the transformer.** Averaged over the six saves from 35k through 60k, joint training after 10k ticks of reconstruction placed **60.4%** of food discs within two pixels at +8. Freezing the encoder and decoder reached **42.8%**. The difference met the [planned criterion](../tasks/00178-pretrain.md) on both seeds. Training everything together from the start reached **60.3%**. Pretraining gave no consistent advantage over that simpler schedule.

At +16 the six-save means were 19.3% for Adapt, 11.2% for Freeze and 19.9% for Eight. Adapt led Freeze by 16.1 points on seed 1 and just 0.3 on seed 2, leaving that comparison unresolved. Freeze fell behind Eight on both horizons. At +16 that result was sensitive to which checkpoints we included.

Freezing finished faster in these paired runs, around 19 minutes against 25 for Adapt. At +16 it also lost track of 24.1% of food discs, compared with 13.7% for Adapt and 10.5% for Eight.

![Food and poison position accuracy by model, training seed and forecast horizon](images/forecast.png)

## Separating reconstruction and prediction

All methods use the same encoder, six-layer transformer and decoder. The encoder reads four frames per grid. Each update uses the newest 32-frame window and seven replay windows. The forecast takes six observed grids and predicts two more. The reference [Eight](../00161-forecast-length/README.md) trains all three components together from the first complete sample.

Adapt and Freeze train only the encoder and decoder through tick 10,000. That gives 9,969 reconstruction updates. The transformer still produces diagnostic predictions during this phase. Its first optimizer step is at tick 10,001.

- **Adapt** keeps the encoder and decoder optimizer state and continues with ordinary joint training.
- **Freeze** holds all encoder and decoder weights fixed. The future pixel loss passes through the fixed decoder to the transformer. The predictor also learns from the code loss.

Adapt and Freeze each have 50,000 forecast updates, compared with 59,969 for Eight. Both runs start from the same weights within a seed and train independently. Comparing either to Eight also changes how many forecast updates fit in 60,000 training ticks.

**A limit of this comparison.** The two runs for each seed already had different encoder and decoder weights at 5k. At 10k all 81 transformer tensors were identical between runs and all 20 encoder and decoder tensors differed. The training code selects Adapt or Freeze only at tick 10,001. GPU operations were free to vary numerically. We did not establish the cause. These results compare the two procedures including variation from pretraining. Isolating the switch itself would require branching twice from one saved training state.

![Matched frames from a world where a disc turns early](images/turn.png)

The [matched movie](#reproduction) follows the same four scenes from exam 3001 through 100 forecast frames. Both training seeds see the same scenes.

## Does reconstruction keep the forecasts distinct?

On the working exam the early forecasts for seed 2 of Eight became almost identical across starts. Both pretrained models gave 256 distinct clips out of 256 at 5k, 10k and 15k on both seeds. At 10k their transformers had yet to learn, and their +8 food accuracy averaged only 1.0–1.2% per seed across the four exams. Varied images alone tell us little about position accuracy.

The table shows spread in grey levels on exam 1001. For every pixel in the first eight forecast frames, compute the variance across starts after rounding to grey levels. Average these variances and take the square root.

| Model | Seed | 5k | 10k | 15k | 20k | 60k |
|---|---:|---:|---:|---:|---:|---:|
| Eight | 1 | 20.630 | 22.349 | 24.054 | 24.354 | 25.299 |
| Eight | 2 | 0.001 | 0.000 | 0.003 | 18.273 | 24.979 |
| Adapt | 1 | 24.436 | 25.540 | 22.320 | 23.870 | 25.337 |
| Adapt | 2 | 24.369 | 25.740 | 21.478 | 22.919 | 24.649 |
| Freeze | 1 | 24.484 | 25.684 | 22.168 | 22.042 | 24.700 |
| Freeze | 2 | 24.306 | 25.594 | 22.798 | 24.017 | 25.094 |

## Measurements

These are exploratory runs with two training seeds. Each of four open exam recordings contributes 256 starts. At each offset the position reader checks 512 food discs per exam and counts detections within two pixels of the true position. The tables give equal weight to the exams, seeds and indicated checkpoints. The same starts recur across saves. The straight-line reference uses known object masks to read the position of each disc in the last two frames. The models see only the images. The final exam remains closed.

![Food position accuracy at successive checkpoints, separated by training seed](images/checkpoints.png)

### Food discs within two pixels, 35k–60k (%)

| Forecast | +8 | +16 | +32 | +64 | +100 |
|---|---|---|---|---|---|
| Eight | 60.3 | 19.9 | 2.5 | 0.4 | 0.3 |
| Adapt | 60.4 | 19.3 | 2.5 | 0.5 | 0.5 |
| Freeze | 42.8 | 11.2 | 1.5 | 0.3 | 0.2 |
| Straight line | 60.8 | 25.9 | 4.5 | 0.8 | 0.4 |

The straight line extends the motion measured from the last two real frames. Each model rolls forward on its own predictions.

### Both seeds and the 60k endpoint (%)

| Forecast | Seed | 35k–60k +8 | 35k–60k +16 | 60k +8 | 60k +16 |
|---|---|---|---|---|---|
| Eight | 1 | 62.4 | 21.8 | 65.8 | 25.2 |
| Eight | 2 | 58.2 | 18.0 | 63.5 | 21.6 |
| Adapt | 1 | 64.5 | 23.8 | 67.6 | 27.6 |
| Adapt | 2 | 56.3 | 14.9 | 65.1 | 23.8 |
| Freeze | 1 | 37.0 | 7.8 | 44.8 | 12.7 |
| Freeze | 2 | 48.6 | 14.6 | 52.1 | 17.4 |

### Paired differences in percentage points

| Comparison | Tick | Seed 1 | Seed 2 | Position | Stable | Centre |
|---|---|---|---|---|---|---|
| Adapt minus Freeze | +8 | +27.5 | +7.8 | ahead | 6/6 | ahead |
| Adapt minus Freeze | +16 | +16.1 | +0.3 | unresolved | 6/6 | unresolved |
| Adapt minus Eight | +8 | +2.1 | -1.9 | unresolved | 6/6 | unresolved |
| Adapt minus Eight | +16 | +2.0 | -3.1 | unresolved | 6/6 | unresolved |
| Freeze minus Eight | +8 | -25.4 | -9.7 | behind | 6/6 | behind |
| Freeze minus Eight | +16 | -14.1 | -3.4 | behind | 4/6 | behind |

The two gaps average the exams. The decision requires a difference of at least three points for both seeds on the same three or more exams, using unrounded scores. Stable counts how often the decision held when one paired checkpoint was left out. Centre uses the alternative reader that accounts for ties.

### Paired checkpoints, food within two pixels (%)

| Forecast | Seed | Tick | 35k | 40k | 45k | 50k | 55k | 60k |
|---|---|---|---|---|---|---|---|---|
| Eight | 1 | +8 | 56.2 | 60.5 | 62.2 | 64.7 | 64.9 | 65.8 |
| Eight | 1 | +16 | 17.1 | 21.2 | 22.6 | 21.6 | 23.3 | 25.2 |
| Eight | 2 | +8 | 45.9 | 53.5 | 56.5 | 64.6 | 65.3 | 63.5 |
| Eight | 2 | +16 | 9.2 | 16.3 | 14.8 | 21.7 | 24.2 | 21.6 |
| Adapt | 1 | +8 | 60.4 | 62.8 | 62.8 | 65.8 | 67.7 | 67.6 |
| Adapt | 1 | +16 | 18.2 | 21.8 | 22.8 | 24.9 | 27.5 | 27.6 |
| Adapt | 2 | +8 | 42.4 | 50.9 | 55.6 | 59.5 | 64.5 | 65.1 |
| Adapt | 2 | +16 | 3.3 | 10.0 | 13.6 | 16.8 | 21.7 | 23.8 |
| Freeze | 1 | +8 | 22.9 | 31.7 | 38.4 | 42.4 | 41.9 | 44.8 |
| Freeze | 1 | +16 | 1.5 | 4.7 | 7.9 | 10.0 | 9.7 | 12.7 |
| Freeze | 2 | +8 | 43.1 | 45.4 | 48.1 | 50.4 | 52.2 | 52.1 |
| Freeze | 2 | +16 | 10.6 | 12.8 | 15.1 | 14.4 | 17.1 | 17.4 |

### Pixel RMSE in grey levels

| Forecast | +8 | +16 | +32 | +64 | +100 |
|---|---|---|---|---|---|
| Eight | 16.66 | 23.96 | 32.40 | 34.14 | 34.06 |
| Adapt | 16.78 | 24.32 | 33.36 | 42.95 | 44.31 |
| Freeze | 19.82 | 27.00 | 32.67 | 33.23 | 33.09 |

We compute one RMSE per checkpoint, seed, exam and offset, then average. Each offset measures one frame.

### Position checks at the two short horizons (%)

| Forecast | Tick | Food | Centre | Missing | Poison | Small | Large | Straight | Turn | Still |
|---|---|---|---|---|---|---|---|---|---|---|
| Eight | +8 | 60.3 | 60.4 | 0.7 | 69.9 | 60.6 | 60.3 | 81.1 | 37.5 | 1.0 |
| Eight | +16 | 19.9 | 19.8 | 10.5 | 32.0 | 20.1 | 19.7 | 41.1 | 12.3 | 0.8 |
| Adapt | +8 | 60.4 | 60.5 | 1.1 | 70.2 | 60.0 | 61.0 | 81.8 | 36.9 | 1.0 |
| Adapt | +16 | 19.3 | 19.2 | 13.7 | 30.9 | 19.3 | 19.5 | 39.6 | 12.1 | 0.8 |
| Freeze | +8 | 42.8 | 42.7 | 3.0 | 43.4 | 42.8 | 42.9 | 61.0 | 22.8 | 1.0 |
| Freeze | +16 | 11.2 | 11.1 | 24.1 | 15.1 | 11.0 | 11.3 | 24.1 | 6.5 | 0.8 |

Missing food counts as a miss. Small means radius below 9.5 px. Straight and Turn split food by whether it stayed on course. Still holds each model’s final reconstruction fixed.

### Detected food, area and motion

| Forecast | Tick | Area ratio | Along (px) | Across (px) |
|---|---|---|---|---|
| Eight | +8 | 1.00 | -0.49 | 1.05 |
| Eight | +16 | 0.97 | -0.99 | 2.42 |
| Adapt | +8 | 1.00 | -0.48 | 1.00 |
| Adapt | +16 | 0.97 | -1.08 | 2.55 |
| Freeze | +8 | 0.98 | -1.23 | 1.48 |
| Freeze | +16 | 0.93 | -2.02 | 3.03 |

Area is the mean of the median painted-to-true area ratios. Motion errors use detected food on straight paths only. Negative along means behind. Across is unsigned. A dash marks an undefined average, including any group with no detections.

### Distinct first eight frames across 256 starts on exam 1001

| Forecast | Seed | 5k | 10k | 15k | 20k | 25k | 30k | 60k |
|---|---|---|---|---|---|---|---|---|
| Eight | 1 | 256 | 256 | 256 | 256 | 256 | 256 | 256 |
| Eight | 2 | 2 | 1 | 2 | 256 | 256 | 256 | 256 |
| Adapt | 1 | 256 | 256 | 256 | 256 | 256 | 256 | 256 |
| Adapt | 2 | 256 | 256 | 256 | 256 | 256 | 256 | 256 |
| Freeze | 1 | 256 | 256 | 256 | 256 | 256 | 256 | 256 |
| Freeze | 2 | 256 | 256 | 256 | 256 | 256 | 256 | 256 |

One distinct clip means every start produced the same eight rounded images. Different clips can still have very small pixel differences.

### New training runs

| Model | Seed | Parameters | Minutes | Ticks/s | Peak MiB |
|---|---|---|---|---|---|
| Adapt | 1 | 4,113,348 | 24.5 | 40.8 | 504 |
| Adapt | 2 | 4,113,348 | 24.9 | 40.2 | 508 |
| Freeze | 1 | 4,113,348 | 19.4 | 51.7 | 443 |
| Freeze | 2 | 4,113,348 | 19.0 | 52.5 | 443 |

Seed 1 ran on the RTX 3090 and seed 2 on the RTX 4090. The figures use the final training log and PyTorch peak allocation. Models shared the card and CPU workers scored closed checkpoints. Timing includes that contention.

## Verification

The code review checked gradient flow through the fixed decoder and the first transformer update. The run checks matched inputs and initial weights against the reference, confirmed the predictor stayed fixed through 10k and checked the encoder and decoder at every subsequent Freeze checkpoint. A separate comparison of the 5k and 10k weights exposed the pretraining differences above.

A separate recount verified 288 score records, 12 decisions for the two readers and 72 paired omissions. Stable counts the main reader. Only Freeze versus Eight at +16 changed. Dropping 50k or 55k made the deficit unresolved on the main reader. Dropping 55k did so on the centre reader.

One checkpoint produced unusually high errors on long forecasts. On seed 2 at 35k, Adapt had a mean pixel RMSE of 150.91 at +100 across the four exams. The other eleven seed and checkpoint means were all below 36. The table includes the outlier. The movie shows the 60k endpoint.

## Next

Keep joint training from the first complete sample as the reference. If early collapse becomes a bottleneck, a shorter reconstruction phase could be worth testing. For the longer forecast, the next comparison gradually introduces a second block of predictions during training.

## Reproduction

Use the [Makefile](Makefile) from this directory. Training uses CUDA PyTorch in `~/venvs/vm-gpu`. The CPU checks and scoring use `../dev/venv`. The run archive is `~/data/research/visual-motor-agent/exp_00164/`. Set `OUT` to a fresh absolute directory for another run.

1. Run `make test`, then `make -j4 train` for two methods on two GPUs. Run `make status` to see the latest training logs.
2. Run `make -j4 score` for the CPU evaluation. Set `FOLLOW=1` to start during training and wait for closed checkpoints. The Eight reference readings come from vm-00161.
3. Run `make tables` and `make check` to summarize and recount the measurements. Run `../dev/venv/bin/python ../dev/forecast_report.py --out "$OUT"` to print the common tables.
4. Run `make media` to reproduce the figures and video.

The archive includes the source snapshots, checksums, logs, weights and the movie `videos/clip_forecast.mp4`. Only the small report figures are in Git.
