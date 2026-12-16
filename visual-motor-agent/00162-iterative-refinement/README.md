# vm-00162 — Refining the same forecast

**Complete, pending tag · 2026-12-16.** Source pending · [Task 00176](../tasks/00176-iterative-refinement.md) · [Makefile](Makefile) · [Model](../dev/refine_wm.py)

**The transformer learned to correct its own draft.** The model trained with four passes revisited the same eight future frames. Averaged over the six saves from 35k through 60k, its food position accuracy at +8 rose on pass two from **38.3% to 60.0%**. Using all four passes reached **60.3%**. Both seeds improved on the first correction. The last two passes added little on average.

**Keep the one-pass model as the reference.** Trained on its own, it also reached 60.3% at +8. At +16 the scores were 19.9% for one pass, 18.8% for two and 20.0% for four. The four-pass model fell 3.3 percentage points behind the one-pass model on seed 1 and led by 3.4 on seed 2. Neither new model met the [planned test](../tasks/00176-iterative-refinement.md) for an advantage over the one-pass model at either horizon.

The four-pass model did beat the direct 16-frame forecast at +16, by 14.0 and 5.3 points on the two seeds. It used eight transformer calls to get there. The direct model used one.

![Food and poison position accuracy by model, training seed and forecast horizon](images/forecast.png)

## Revisiting a forecast

At each training tick, six observed grids hold the last 24 frames. Each grid holds four ordered frames. The same transformer writes two future grids at once, forecasting eight frames.

1. **Draft.** Start with the same blank future positions as Eight in [vm-00161](../00161-forecast-length/README.md). Add the predicted changes to the last observed grid.
2. **Correct.** Keep the six observations and both future time positions fixed. Encode the previous draft with the existing input projection, add it to those future positions and predict a residual to add to the draft. No extra weights, random noise or real future frames enter this call.
3. **Advance.** Append the selected pair of predicted grids to the context, discard the oldest two and begin another forecast. This is the point at which time advances by eight frames.

Two trains with a draft and one correction. Quad trains with a draft and three corrections. Each reconstructs the observed and target clips once and averages pixel and code losses over all drafts. Gradients pass through earlier predictions. Pixel errors reach the encoder, transformer and decoder. Code errors use detached targets and train only the transformer.

TwoFirst and QuadFirst stop after the first pass of their respective trained model. QuadSecond stops after the first correction. The same exit is used for every block in a long forecast. These comparisons isolate the effect of extra calls with fixed weights. Comparing with Eight also changes training. Sixteen, the other reference from vm-00161, uses a single pass to reach +16.

Use two seeds, 60k training ticks and the vm-00161 input stream and replay procedure. Each new pair shared a GPU. The comparison fixes exposure to the world. The longer unrolls also cost additional work.

![Matched frames from a world where a disc turns early](images/turn.png)

The [matched movie](#reproduction) follows the same four scenes from exam 3001 through 100 forecast frames. Both training seeds see the same scenes.

## What each correction bought

For the same Quad checkpoint, the first correction accounted for most of the recovery at both horizons. By +16 a second eight-frame block has already consumed the first prediction. Changing the exit changes the history seen by this second block too.

| Exit from Quad | Calls to +16 | Food +8 | Food +16 | Missing at +16 | Pixel RMSE at +16 |
|---|---:|---:|---:|---:|---:|
| First draft | 2 | 38.3% | 7.0% | 48.6% | 29.76 |
| After one correction | 4 | 60.0% | 18.6% | 8.1% | 25.03 |
| After three corrections | 8 | 60.3% | 20.0% | 8.0% | 24.80 |

The improvement from pass one to pass two met the position criterion on both horizons. The change from pass two to pass four remained unresolved. In the separately trained Two model, the first draft was already at 57.4% at +8 and its correction reached 58.4%. The size of the gain depends on how the model was trained.

At 60k alone Quad reached 25.0% at +16, compared with 23.4% for Eight. The six-checkpoint comparison above includes earlier saves so that the last snapshot cannot decide the result.

![The same trained model stopped after one, two and four passes per block](images/drafts.png)

Look at seed 2 in this example. The first draft loses both solid discs by +16 and develops a checkerboard pattern by +32. Stopping at the second pass keeps the discs visible in these frames. Averaged over all four exams and the six saves from 35k to 60k, seed 2 located just 0.3% of food discs at +16 with the first draft and 19.4% using two passes. Seed 1 improved from 13.7% to 17.9%.

## Measurements

These are exploratory runs with two training seeds. Each of four open exam recordings contributes 256 starts. At each offset the position reader checks 512 food discs per exam and counts detections within two pixels of the true position. The tables give equal weight to the exams, seeds and indicated checkpoints. The same starts recur across saves. The straight-line reference uses known object masks to read the position of each disc in the last two frames. The models see only the images. The final exam remains closed.

![Food position accuracy at successive checkpoints, separated by training seed](images/checkpoints.png)

### Food discs within two pixels, 35k–60k (%)

| Forecast | +8 | +16 | +32 | +64 | +100 |
|---|---|---|---|---|---|
| Eight | 60.3 | 19.9 | 2.5 | 0.4 | 0.3 |
| Sixteen | 50.7 | 10.3 | 1.2 | 0.3 | 0.3 |
| Two | 58.4 | 18.8 | 2.4 | 0.4 | 0.3 |
| Quad | 60.3 | 20.0 | 2.8 | 0.6 | 0.5 |
| TwoFirst | 57.4 | 18.0 | 2.4 | 0.4 | 0.3 |
| QuadFirst | 38.3 | 7.0 | 1.4 | 0.9 | 0.9 |
| QuadSecond | 60.0 | 18.6 | 2.5 | 0.6 | 0.5 |
| Straight line | 60.8 | 25.9 | 4.5 | 0.8 | 0.4 |

The straight line extends the motion measured from the last two real frames. Each model rolls forward on its own predictions.

### Both seeds and the 60k endpoint (%)

| Forecast | Seed | 35k–60k +8 | 35k–60k +16 | 60k +8 | 60k +16 |
|---|---|---|---|---|---|
| Eight | 1 | 62.4 | 21.8 | 65.8 | 25.2 |
| Eight | 2 | 58.2 | 18.0 | 63.5 | 21.6 |
| Sixteen | 1 | 40.6 | 4.5 | 46.3 | 5.9 |
| Sixteen | 2 | 60.8 | 16.1 | 66.5 | 20.0 |
| Two | 1 | 57.1 | 18.0 | 62.2 | 20.8 |
| Two | 2 | 59.8 | 19.5 | 67.7 | 25.4 |
| Quad | 1 | 57.5 | 18.6 | 63.3 | 24.7 |
| Quad | 2 | 63.2 | 21.4 | 68.8 | 25.3 |
| TwoFirst | 1 | 57.0 | 17.9 | 62.0 | 20.9 |
| TwoFirst | 2 | 57.8 | 18.1 | 65.7 | 24.4 |
| QuadFirst | 1 | 51.3 | 13.7 | 58.3 | 18.1 |
| QuadFirst | 2 | 25.3 | 0.3 | 32.5 | 0.0 |
| QuadSecond | 1 | 56.8 | 17.9 | 63.0 | 23.5 |
| QuadSecond | 2 | 63.3 | 19.4 | 69.5 | 16.9 |

### Paired differences in percentage points

| Comparison | Tick | Seed 1 | Seed 2 | Position | Stable | Centre |
|---|---|---|---|---|---|---|
| Two minus Eight | +8 | -5.3 | +1.5 | unresolved | 6/6 | unresolved |
| Two minus Eight | +16 | -3.8 | +1.6 | unresolved | 6/6 | unresolved |
| Quad minus Eight | +8 | -4.9 | +5.0 | unresolved | 6/6 | unresolved |
| Quad minus Eight | +16 | -3.3 | +3.4 | unresolved | 6/6 | unresolved |
| Two minus Sixteen | +8 | +16.5 | -1.0 | unresolved | 6/6 | unresolved |
| Two minus Sixteen | +16 | +13.5 | +3.5 | unresolved | 4/6 | ahead |
| Quad minus Sixteen | +8 | +16.9 | +2.4 | unresolved | 6/6 | unresolved |
| Quad minus Sixteen | +16 | +14.0 | +5.3 | ahead | 6/6 | ahead |
| Two minus TwoFirst | +8 | +0.1 | +1.9 | unresolved | 6/6 | unresolved |
| Two minus TwoFirst | +16 | +0.2 | +1.4 | unresolved | 6/6 | unresolved |
| Quad minus QuadFirst | +8 | +6.2 | +37.9 | ahead | 6/6 | ahead |
| Quad minus QuadFirst | +16 | +4.9 | +21.1 | ahead | 6/6 | ahead |
| Quad minus QuadSecond | +8 | +0.7 | -0.1 | unresolved | 6/6 | unresolved |
| Quad minus QuadSecond | +16 | +0.7 | +2.0 | unresolved | 6/6 | unresolved |
| QuadSecond minus QuadFirst | +8 | +5.5 | +37.9 | ahead | 6/6 | ahead |
| QuadSecond minus QuadFirst | +16 | +4.2 | +19.1 | ahead | 6/6 | ahead |

The two gaps average the exams. The decision requires a difference of at least three points for both seeds on the same three or more exams, using unrounded scores. Stable counts how often the decision held when one paired checkpoint was left out. Centre uses the alternative reader that accounts for ties.

### Paired checkpoints, food within two pixels (%)

| Forecast | Seed | Tick | 35k | 40k | 45k | 50k | 55k | 60k |
|---|---|---|---|---|---|---|---|---|
| Eight | 1 | +8 | 56.2 | 60.5 | 62.2 | 64.7 | 64.9 | 65.8 |
| Eight | 1 | +16 | 17.1 | 21.2 | 22.6 | 21.6 | 23.3 | 25.2 |
| Eight | 2 | +8 | 45.9 | 53.5 | 56.5 | 64.6 | 65.3 | 63.5 |
| Eight | 2 | +16 | 9.2 | 16.3 | 14.8 | 21.7 | 24.2 | 21.6 |
| Sixteen | 1 | +8 | 33.8 | 36.4 | 41.0 | 42.3 | 43.7 | 46.3 |
| Sixteen | 1 | +16 | 3.4 | 3.7 | 4.1 | 5.2 | 4.9 | 5.9 |
| Sixteen | 2 | +8 | 50.9 | 58.9 | 59.9 | 64.4 | 64.3 | 66.5 |
| Sixteen | 2 | +16 | 9.3 | 16.3 | 14.8 | 17.4 | 18.8 | 20.0 |
| Two | 1 | +8 | 51.4 | 53.7 | 57.6 | 58.4 | 59.0 | 62.2 |
| Two | 1 | +16 | 15.1 | 16.0 | 18.1 | 19.4 | 18.8 | 20.8 |
| Two | 2 | +8 | 46.4 | 55.4 | 57.9 | 64.1 | 67.0 | 67.7 |
| Two | 2 | +16 | 10.2 | 15.5 | 18.8 | 21.2 | 26.1 | 25.4 |
| Quad | 1 | +8 | 50.1 | 54.2 | 56.8 | 60.0 | 60.4 | 63.3 |
| Quad | 1 | +16 | 13.5 | 15.7 | 18.1 | 19.8 | 19.6 | 24.7 |
| Quad | 2 | +8 | 54.2 | 61.6 | 61.2 | 65.1 | 68.4 | 68.8 |
| Quad | 2 | +16 | 14.3 | 20.4 | 20.5 | 22.8 | 24.9 | 25.3 |
| TwoFirst | 1 | +8 | 51.2 | 53.4 | 57.7 | 58.5 | 59.1 | 62.0 |
| TwoFirst | 1 | +16 | 14.9 | 15.5 | 17.9 | 19.0 | 18.8 | 20.9 |
| TwoFirst | 2 | +8 | 44.7 | 52.8 | 57.0 | 61.9 | 64.8 | 65.7 |
| TwoFirst | 2 | +16 | 8.7 | 13.5 | 17.3 | 21.1 | 23.7 | 24.4 |
| QuadFirst | 1 | +8 | 43.0 | 46.9 | 51.3 | 53.0 | 55.1 | 58.3 |
| QuadFirst | 1 | +16 | 8.7 | 10.7 | 13.7 | 14.8 | 16.1 | 18.1 |
| QuadFirst | 2 | +8 | 10.4 | 26.9 | 26.0 | 34.1 | 22.0 | 32.5 |
| QuadFirst | 2 | +16 | 0.8 | 0.5 | 0.0 | 0.1 | 0.1 | 0.0 |
| QuadSecond | 1 | +8 | 49.4 | 52.9 | 57.0 | 58.8 | 59.7 | 63.0 |
| QuadSecond | 1 | +16 | 12.2 | 15.0 | 17.6 | 19.4 | 19.6 | 23.5 |
| QuadSecond | 2 | +8 | 54.1 | 61.5 | 61.3 | 64.9 | 68.4 | 69.5 |
| QuadSecond | 2 | +16 | 13.6 | 18.2 | 20.0 | 22.7 | 25.0 | 16.9 |

### Pixel RMSE in grey levels

| Forecast | +8 | +16 | +32 | +64 | +100 |
|---|---|---|---|---|---|
| Eight | 16.66 | 23.96 | 32.40 | 34.14 | 34.06 |
| Sixteen | 18.02 | 25.80 | 30.74 | 31.56 | 32.49 |
| Two | 16.98 | 24.61 | 33.30 | 35.30 | 35.35 |
| Quad | 16.88 | 24.80 | 34.12 | 36.64 | 37.18 |
| TwoFirst | 17.09 | 24.35 | 32.43 | 34.17 | 34.21 |
| QuadFirst | 19.28 | 29.76 | 50.68 | 83.20 | 92.18 |
| QuadSecond | 16.89 | 25.03 | 34.01 | 36.25 | 37.11 |

We compute one RMSE per checkpoint, seed, exam and offset, then average. Each offset measures one frame.

### Position checks at the two short horizons (%)

| Forecast | Tick | Food | Centre | Missing | Poison | Small | Large | Straight | Turn | Still |
|---|---|---|---|---|---|---|---|---|---|---|
| Eight | +8 | 60.3 | 60.4 | 0.7 | 69.9 | 60.6 | 60.3 | 81.1 | 37.5 | 1.0 |
| Eight | +16 | 19.9 | 19.8 | 10.5 | 32.0 | 20.1 | 19.7 | 41.1 | 12.3 | 0.8 |
| Sixteen | +8 | 50.7 | 50.7 | 1.8 | 63.4 | 50.5 | 51.0 | 70.0 | 29.5 | 1.0 |
| Sixteen | +16 | 10.3 | 10.0 | 31.2 | 22.7 | 10.4 | 10.3 | 22.3 | 6.0 | 0.7 |
| Two | +8 | 58.4 | 58.4 | 0.9 | 69.4 | 58.1 | 58.8 | 79.3 | 35.5 | 1.0 |
| Two | +16 | 18.8 | 18.5 | 10.6 | 32.3 | 19.0 | 18.6 | 38.8 | 11.5 | 0.7 |
| Quad | +8 | 60.3 | 60.4 | 0.5 | 69.9 | 60.5 | 60.2 | 80.9 | 37.8 | 1.0 |
| Quad | +16 | 20.0 | 19.9 | 8.0 | 32.1 | 20.3 | 19.6 | 39.5 | 12.9 | 0.8 |
| TwoFirst | +8 | 57.4 | 57.3 | 1.1 | 69.3 | 57.1 | 57.7 | 79.0 | 33.8 | 1.0 |
| TwoFirst | +16 | 18.0 | 17.9 | 12.6 | 32.4 | 18.0 | 18.0 | 38.3 | 10.7 | 0.7 |
| QuadFirst | +8 | 38.3 | 37.9 | 6.1 | 54.5 | 37.0 | 39.9 | 53.7 | 21.4 | 1.0 |
| QuadFirst | +16 | 7.0 | 6.9 | 48.6 | 14.1 | 7.3 | 6.6 | 15.0 | 4.1 | 0.8 |
| QuadSecond | +8 | 60.0 | 59.9 | 0.6 | 70.0 | 60.1 | 60.0 | 80.9 | 37.1 | 1.0 |
| QuadSecond | +16 | 18.6 | 18.6 | 8.1 | 30.7 | 18.9 | 18.4 | 37.4 | 11.9 | 0.8 |

Missing food counts as a miss. Small means radius below 9.5 px. Straight and Turn split food by whether it stayed on course. Still holds each model’s final reconstruction fixed.

### Detected food, area and motion

| Forecast | Tick | Area ratio | Along (px) | Across (px) |
|---|---|---|---|---|
| Eight | +8 | 1.00 | -0.49 | 1.05 |
| Eight | +16 | 0.97 | -0.99 | 2.42 |
| Sixteen | +8 | 0.99 | -0.77 | 1.32 |
| Sixteen | +16 | 0.89 | -1.82 | 3.37 |
| Two | +8 | 1.00 | -0.48 | 1.11 |
| Two | +16 | 0.98 | -0.92 | 2.61 |
| Quad | +8 | 1.01 | -0.43 | 1.07 |
| Quad | +16 | 1.00 | -1.03 | 2.59 |
| TwoFirst | +8 | 1.00 | -0.64 | 1.08 |
| TwoFirst | +16 | 0.97 | -1.19 | 2.54 |
| QuadFirst | +8 | 0.96 | -1.56 | 1.14 |
| QuadFirst | +16 | 0.84 | -4.82 | 2.54 |
| QuadSecond | +8 | 1.01 | -0.47 | 1.07 |
| QuadSecond | +16 | 1.00 | -1.36 | 2.56 |

Area is the mean of the median painted-to-true area ratios. Motion errors use detected food on straight paths only. Negative along means behind. Across is unsigned. A dash marks an undefined average, including any group with no detections.

### Distinct first eight frames across 256 starts on exam 1001

| Forecast | Seed | 5k | 10k | 15k | 20k | 25k | 30k | 60k |
|---|---|---|---|---|---|---|---|---|
| Eight | 1 | 256 | 256 | 256 | 256 | 256 | 256 | 256 |
| Eight | 2 | 2 | 1 | 2 | 256 | 256 | 256 | 256 |
| Sixteen | 1 | 256 | 256 | 256 | 256 | 256 | 256 | 256 |
| Sixteen | 2 | 2 | 1 | 1 | 256 | 256 | 256 | 256 |
| Two | 1 | 256 | 256 | 256 | 256 | 256 | 256 | 256 |
| Two | 2 | 2 | 1 | 1 | 256 | 256 | 256 | 256 |
| Quad | 1 | 256 | 256 | 256 | 256 | 256 | 256 | 256 |
| Quad | 2 | 3 | 1 | 2 | 256 | 256 | 256 | 256 |
| TwoFirst | 1 | 256 | 256 | 256 | 256 | 256 | 256 | 256 |
| TwoFirst | 2 | 1 | 2 | 2 | 256 | 256 | 256 | 256 |
| QuadFirst | 1 | 256 | 256 | 256 | 256 | 256 | 256 | 256 |
| QuadFirst | 2 | 2 | 1 | 1 | 256 | 256 | 256 | 256 |
| QuadSecond | 1 | 256 | 256 | 256 | 256 | 256 | 256 | 256 |
| QuadSecond | 2 | 6 | 1 | 1 | 256 | 256 | 256 | 256 |

One distinct clip means every start produced the same eight rounded images. Different clips can still have very small pixel differences.

### New training runs

| Model | Seed | Parameters | Minutes | Ticks/s | Peak MiB |
|---|---|---|---|---|---|
| Two | 1 | 4,113,348 | 47.7 | 21.0 | 587 |
| Two | 2 | 4,113,348 | 47.3 | 21.1 | 589 |
| Quad | 1 | 4,113,348 | 76.8 | 13.0 | 756 |
| Quad | 2 | 4,113,348 | 77.1 | 13.0 | 761 |

Seed 1 ran on the RTX 3090 and seed 2 on the RTX 4090. The figures use the final training log and PyTorch peak allocation. Models shared the card and CPU workers scored closed checkpoints. Timing includes that contention.

## Verification

An independent code review checked the blank first pass, isolation of the forecast from the targets, gradients through earlier drafts and the rollout loop. The automated check matched the initial weights, input streams and checkpoints and recounted 672 records across four open exams, including the two references. It reproduced 32 reader-specific decisions and 192 paired omissions.

The Stable column is for the main position reader. Only Two versus Sixteen at +16 changed under omissions. For the main reader, omitting 35k or 40k turned an unresolved comparison into a lead. For the centre reader, dropping 45k, 55k or 60k removed the lead. All primary comparisons with Eight were stable on both readers.

## Next

The first correction is worth examining if the model needs multiple passes for another reason, such as combining different inputs. For our current image forecasts the extra calls cost time and still leave turns difficult. At +16 Quad reached 12.9% on turns and Eight reached 12.3%. The next experiment asks whether learning the change between frames gives the encoder a more useful motion signal.

## Reproduction

Use the [Makefile](Makefile) from this directory. Training uses CUDA PyTorch in `~/venvs/vm-gpu`. The CPU checks and scoring use `../dev/venv`. The run archive is `~/data/research/visual-motor-agent/exp_00162/`. Set `OUT` to a fresh absolute directory for another run.

1. Run `make test`, then `make -j4 train` for two methods on two GPUs. Run `make status` to see the latest training logs.
2. Run `make -j10 score` for the CPU evaluation. Set `FOLLOW=1` to start during training and wait for closed checkpoints. The Eight and Sixteen reference readings come from vm-00161.
3. Run `make tables` and `make check` to summarize and recount the measurements. Run `../dev/venv/bin/python ../dev/forecast_report.py --out "$OUT"` to print the common tables.
4. Run `make media` to reproduce the figures and video.
5. For the comparison of exits at fixed weights, set `OUT` to the absolute run directory. Then run the command below from the experiment directory. The additional still is `quad_exits/images/turn.png` (shown here as `drafts.png`) and the matched movie is `quad_exits/videos/clip_forecast.mp4`.

```bash
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=3 ../dev/venv/bin/python -B ../dev/forecast_media.py \
  --out "$OUT/quad_exits" --arms QuadFirst="$OUT" QuadSecond="$OUT" Quad="$OUT"
```

The archive includes the source snapshots, checksums, logs, weights and the movie `videos/clip_forecast.mp4`. Only the small report figures are in Git.
