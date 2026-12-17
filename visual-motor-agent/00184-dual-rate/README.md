# vm-00184 · Fast and slow transformers

**Complete, pending tag · 2026-12-17.** Source pending · [Task 00198](../tasks/00198-dual-rate.md) · [Makefile](Makefile)

**The two-transformer model with guidance beat the original model on the court. Whether the guidance itself caused the gain is unresolved.** Guide located 42.85% of balls at +32, ahead of Eight at 27.49%. Against the matched Parallel control at 33.95%, the gain varied from 2.40 to 15.40 points by seed and was unresolved. Neither new model beat Eight on food. At comparable training time the court ranking depended on the seed.

![Position within two pixels at +32 across training on Discs and Breakout. The vertical scales differ.](images/reach.png)

## Question and method

Can a transformer that drafts 16 future frames help a second transformer predict them four at a time? The primary comparison keeps both transformers, the training targets and the amount of computation nearly identical. The only switch is whether the fast branch reads the slow branch’s draft.

[Guide and Parallel](../dev/dual_rate_wm.py) each use two three-layer transformers, one encoder and one decoder. The last 24 observed frames become six 4 × 4 grids, each encoding four frames. The slow transformer predicts four future grids at once. The fast one produces a grid, appends it to the history, and repeats. Guide supplies the matching slow grid to the fast transformer at each step. Parallel leaves the input blank. After 16 frames the slow transformer starts another draft using the rolling six-grid history, which still contains two observed grids at the first restart. We score the fast outputs.

Each model trained on both worlds separately for 60k ticks per seed with 5k saves. Guide and Parallel share initial weights, replay sampling code and the replay seed within each pair. These runs did not log individual draws. Both reconstruct all 40 real frames and supervise both forecasts equally in latent and pixel space. In Guide the fast loss can also change the slow transformer through the guidance connection. In Parallel the two branches still share a codec.

The historical [Discs](../00161-forecast-length/README.md) and [Breakout](../00171-court-length/README.md) references use Eight. It has a single six-layer transformer, predicts eight frames at once and trains on 32-frame windows. The dual model has 2,729,408 predictor parameters versus 2,699,200 in Eight. The comparison with Eight changes depth, feedback, supervision horizon, replay window and compute at once. Fast and slow here describe forecast rates. Both sets of weights learn on every update.

Only grey 64 × 64 frames reach the model. The scripted court and the renewing disc world run separately. The exam starts with real observations. Thereafter the predictor uses its own latent grids without further observations, actions or online updates. The decoder renders the forecast deterministically.

We score 256 fixed starts in each of four open recordings (1001, 3001, 3002 and 3003) per world. The final exam, 2001, stays closed. Each Discs start has two food targets. Only whole active balls at the forecast tick qualify. A hit requires detection within two pixels. A missing detection counts as a miss.

The primary comparison is at +32 and the secondary one at +16. Average the six scored saves from 35k through 60k at 5k intervals for each seed and recording. A lead requires at least three percentage points in the same direction on both seeds in at least three common recordings, using unrounded scores. Reverse for a deficit. Otherwise the result is unresolved. Each recording and seed has equal weight in the summary. Stable counts how many of six paired checkpoint omissions keep the original decision. Two seeds give an exploratory comparison.

## Results

**Against the matched control.** The +32 ball result for Guide minus Parallel cleared the three-point threshold on both seeds in only one recording (3002). Seed 1 fell short in the other three. Dropping 45k gave a lead at +16 and +32. Dropping any other checkpoint kept both comparisons unresolved. At 60k alone, Guide reached 56.71% at +32 versus 44.54% for Parallel. The endpoint is one sample.

**Against the original model.** Guide led Eight at +16 and +32 on the ball in all four recordings. Both decisions survived every omission. At +32 Guide also missed fewer balls outright than Eight, 24.75% versus 35.36%. Paddle accuracy was 81.89% versus 75.32%. The improvement appeared both on straight flights and after turns. Forecasts across a pause were almost always wrong.

**Discs.** All three late mean +32 food scores were below the 4.54% straight-line reference. At +16 the Guide versus Parallel differences pointed in opposite directions. Parallel trailed Eight at +8 on both the main and centre readers, surviving every omission. At +16 the main reader gave an unresolved result that changed to a deficit without 45k or without 60k.

### Position accuracy over the final six saves (%)

| World | Model | +8 | +16 | +32 | +64 | +100 |
|---|---|---|---|---|---|---|
| Discs | Eight | 60.31 | 19.91 | 2.50 | 0.37 | 0.29 |
| Discs | Parallel | 50.58 | 12.68 | 1.39 | 0.31 | 0.22 |
| Discs | Guide | 54.11 | 15.62 | 2.07 | 0.42 | 0.36 |
| Breakout | Eight | 72.86 | 55.99 | 27.49 | 7.47 | 3.21 |
| Breakout | Parallel | 63.75 | 53.88 | 33.95 | 12.54 | 4.84 |
| Breakout | Guide | 78.87 | 68.28 | 42.85 | 15.47 | 6.28 |

### Paired differences in percentage points

| World | Comparison | Tick | Seed 1 | Seed 2 | Decision | Stable |
|---|---|---|---|---|---|---|
| Discs | Guide minus Parallel | +16 | -0.59 | +6.46 | unresolved | 6/6 |
| Discs | Guide minus Parallel | +32 | +0.15 | +1.21 | unresolved | 6/6 |
| Discs | Guide minus Eight | +16 | -12.44 | +3.87 | unresolved | 6/6 |
| Discs | Guide minus Eight | +32 | -1.66 | +0.81 | unresolved | 6/6 |
| Discs | Parallel minus Eight | +16 | -11.85 | -2.60 | unresolved | 4/6 |
| Discs | Parallel minus Eight | +32 | -1.81 | -0.41 | unresolved | 6/6 |
| Breakout | Guide minus Parallel | +16 | +2.84 | +25.97 | unresolved | 5/6 |
| Breakout | Guide minus Parallel | +32 | +2.40 | +15.40 | unresolved | 5/6 |
| Breakout | Guide minus Eight | +16 | +19.60 | +4.98 | ahead | 6/6 |
| Breakout | Guide minus Eight | +32 | +22.43 | +8.29 | ahead | 6/6 |
| Breakout | Parallel minus Eight | +16 | +16.76 | -20.99 | unresolved | 6/6 |
| Breakout | Parallel minus Eight | +32 | +20.03 | -7.11 | unresolved | 6/6 |

### Position at individual checkpoints (%)

| World | Model | 15k +16 | 15k +32 | 30k +16 | 30k +32 | 60k +16 | 60k +32 |
|---|---|---|---|---|---|---|---|
| Discs | Eight | 3.42 | 0.34 | 10.96 | 1.25 | 23.41 | 2.66 |
| Discs | Parallel | 0.59 | 0.29 | 2.66 | 0.42 | 17.53 | 2.20 |
| Discs | Guide | 0.56 | 0.07 | 6.98 | 0.61 | 20.34 | 2.73 |
| Breakout | Eight | 0.10 | 0.10 | 15.69 | 5.68 | 72.87 | 37.81 |
| Breakout | Parallel | 0.05 | 0.10 | 28.96 | 19.40 | 71.38 | 44.54 |
| Breakout | Guide | 0.30 | 0.20 | 37.52 | 24.63 | 82.08 | 56.71 |

### Position at +32 by seed (%)

| World | Model | Seed | 35k | 40k | 45k | 50k | 55k | 60k |
|---|---|---|---|---|---|---|---|---|
| Discs | Eight | 1 | 2.49 | 2.73 | 2.49 | 2.88 | 3.86 | 3.08 |
| Discs | Eight | 2 | 0.93 | 1.90 | 1.51 | 2.59 | 3.27 | 2.25 |
| Discs | Parallel | 1 | 0.78 | 0.68 | 1.07 | 1.37 | 1.46 | 1.27 |
| Discs | Parallel | 2 | 0.00 | 1.12 | 1.17 | 1.86 | 2.73 | 3.12 |
| Discs | Guide | 1 | 0.78 | 0.63 | 1.32 | 1.56 | 1.56 | 1.71 |
| Discs | Guide | 2 | 1.56 | 2.05 | 2.83 | 3.47 | 3.61 | 3.76 |
| Breakout | Eight | 1 | 25.38 | 27.36 | 27.06 | 30.25 | 36.51 | 38.72 |
| Breakout | Eight | 2 | 3.78 | 19.81 | 19.50 | 25.38 | 39.20 | 36.91 |
| Breakout | Parallel | 1 | 39.79 | 43.98 | 54.93 | 54.63 | 58.50 | 53.65 |
| Breakout | Parallel | 2 | 0.80 | 3.99 | 11.94 | 11.83 | 37.92 | 35.44 |
| Breakout | Guide | 1 | 43.36 | 48.17 | 48.17 | 56.82 | 58.99 | 64.37 |
| Breakout | Guide | 2 | 12.33 | 27.97 | 15.74 | 36.92 | 52.34 | 49.05 |

### Controls at +32

| World | Model | Missing (%) | Still (%) | Line (%) | RMSE | Still RMSE |
|---|---|---|---|---|---|---|
| Discs | Eight | 51.08 | 0.95 | 4.54 | 32.40 | 38.65 |
| Discs | Parallel | 63.26 | 0.86 | 4.54 | 31.47 | 38.52 |
| Discs | Guide | 52.28 | 0.95 | 4.54 | 32.30 | 38.56 |
| Breakout | Eight | 35.36 | 0.51 | 0.21 | 11.06 | 19.72 |
| Breakout | Parallel | 38.54 | 0.51 | 0.21 | 10.47 | 19.74 |
| Breakout | Guide | 24.75 | 0.47 | 0.21 | 10.19 | 19.76 |

### Disc checks at +32

| Model | Centre (%) | Small (%) | Large (%) | Straight (%) | Turns (%) | Poison (%) | Area ratio |
|---|---|---|---|---|---|---|---|
| Eight | 2.41 | 2.61 | 2.34 | 8.98 | 1.88 | 6.46 | 0.90 |
| Parallel | 1.39 | 1.45 | 1.29 | 5.10 | 1.04 | 3.82 | — |
| Guide | 1.98 | 2.20 | 1.91 | 6.01 | 1.71 | 5.48 | 0.86 |

Missing is the share with no detection. Still repeats each model's own reconstruction of the last frame. Line extrapolates per-object rendered positions from the last two observations, using the visible shapes and rounded coordinates. It needs a whole ball in both, leaving 977 of the 1,005 eligible ball targets at +32. Image RMSE uses grey levels from 0 to 255 across the whole frame. Centre uses the separate disc centre reader. Small means a radius under 9.5 pixels. Area ratio averages the median painted area relative to true area among detected food discs. Poison and paddle are secondary objects.

### Ball position by trajectory (%)

| Path | Offset | Targets | Eight | Parallel | Guide |
|---|---|---|---|---|---|
| Straight | +32 | 129 | 28.46 | 34.12 | 43.68 |
| Changed | +32 | 804 | 29.83 | 36.95 | 46.60 |
| Pause | +32 | 72 | 0.00 | 0.09 | 0.00 |

Counts pool distinct eligible targets across the four exams. Percentages weight exams, seeds and the final six saves equally.

Straight keeps the velocity of the last observed step through the target. Changed includes other uninterrupted flights. Pause includes at least one inactive frame from the penultimate observation through the target. Only whole active balls at the target are scored.

Parallel had no measured food area for three of the 48 late combinations of recording, seed and save. All three were on seed 2 at 35k. We show a dash for the missing full average. The mean over the 45 measured medians was 0.84. No position attempts were removed.

### Variation and cost

On seed 2 both new models sometimes produced only a few distinct rounded eight-frame clips early in training. From 25k on, each produced 256 distinct clips for the 256 starts per recording. At 60k, +32 and +100 also had 256 distinct images each and no uniform images. For Parallel seed 2 at +100, 151 of 1,024 disc images had no pixel brighter than 57.5 and 110 court images had no pixel brighter than 110. These are brightness checks. The +100 image was closer to its own future than to another copy’s future in 47.3–52.0% of cases on Discs and 66.1–75.4% on the court across models and seeds, with ties counting half.

The cost comparison below helps separate world exposure and training time. At the nearest scored saves on the court, Guide reached 48.17% versus 38.72% for Eight on seed 1, but 3.49% versus 36.91% on seed 2. In that second comparison Guide was still at 30k. The archive used for Eight was recorded under different contention. These times cannot establish an equal-time advantage.

## Forecasts

![An early turn in the disc world and the forecasts from both training seeds.](images/discs.png)

![Forecasts of a paddle hit and a miss in Breakout.](images/court.png)

The strips show examples from recording 3001. Watch both sets of predictions in `discs/videos/clip_forecast.mp4` and `court/videos/clip_forecast.mp4` in the experiment archive.

## Cost and checks

Seed 1 ran on an RTX 3090 and seed 2 on an RTX 4090. Each card trained two new models concurrently. The older Eight runs had different competition for the cards. Total minutes come from the training logs. Each row also gives the scored checkpoint nearest the shortest completed training time for that seed and world. Checkpoint spacing and different loads limit the timing comparison.

| World | Arm | Seed | Total min | Tick | Min | +8 (%) | +16 (%) | +32 (%) |
|---|---|---|---|---|---|---|---|---|
| Discs | Eight | 1 | 43.9 | 60000 | 43.9 | 65.82 | 25.24 | 3.08 |
| Discs | Parallel | 1 | 51.1 | 50000 | 43.0 | 50.15 | 12.11 | 1.37 |
| Discs | Guide | 1 | 51.8 | 50000 | 43.2 | 49.22 | 11.52 | 1.56 |
| Discs | Eight | 2 | 40.2 | 60000 | 40.2 | 63.53 | 21.58 | 2.25 |
| Discs | Parallel | 2 | 50.0 | 50000 | 41.9 | 58.74 | 18.95 | 1.86 |
| Discs | Guide | 2 | 50.9 | 45000 | 38.5 | 61.33 | 20.61 | 2.83 |
| Breakout | Eight | 1 | 33.7 | 60000 | 33.7 | 87.56 | 71.78 | 38.72 |
| Breakout | Parallel | 1 | 50.3 | 40000 | 33.8 | 83.07 | 69.60 | 43.98 |
| Breakout | Guide | 1 | 51.5 | 40000 | 34.7 | 87.25 | 77.42 | 48.17 |
| Breakout | Eight | 2 | 27.0 | 60000 | 27.0 | 87.95 | 73.96 | 36.91 |
| Breakout | Parallel | 2 | 48.3 | 35000 | 28.7 | 4.66 | 2.08 | 0.80 |
| Breakout | Guide | 2 | 49.9 | 30000 | 25.6 | 10.24 | 4.55 | 3.49 |

We checked configurations, starting weights, input streams, final checkpoints, recording fingerprints, score hashes, summary values and every paired decision including omissions. The endpoint replay compares squared pixel errors at all five horizons and hit masks at +32 and +100 with the original scores. An independent recount covered the 576 score records and 27 decisions with 162 omissions, including the historical references. The endpoint reader restores eight CPU threads for Eight to match the historical evaluation and uses six for the new models.

## Next

The court result warrants a closer look at when the two predictors start working. Keep the equally sized Parallel control. A study that removed the guidance connection only at evaluation could test whether an already trained model depends on the draft. That intervention would also give the model an unfamiliar input.

## Reproduction

Train Parallel and Guide for 60k ticks per seed per world, using the project's PyTorch environments. Use an absolute, fresh `OUT` directory and the original data archives under `DATA`. Recording fingerprints come from vm-00154 and vm-00170.

The historical Eight comparisons use `DATA/exp_00161` for Discs and `DATA/exp_00171` for Breakout.

```sh
export DATA="$HOME/data/research/visual-motor-agent"
export OUT="$HOME/data/research/visual-motor-agent/recheck_00184"
make test
make -j4 train
make -j4 score
make tables
make check
make media
```

[The shared Makefile](../dev/rollout.mk) selects the training command and the reader for each world. Individual targets include `make discs/Parallel_s1` and `make score/discs/Parallel_s1`. Start a following scorer with `FOLLOW=1` once its run directory exists. The [summary and verification script](../dev/rollout_report.py) checks the training records and compares the scores with an independent count.

The original archive is `~/data/research/visual-motor-agent/exp_00184/`. Its `discs/` and `court/` subdirectories contain the run folders, logs, exam records, figures, `tables.md`, `decisions.json` and `videos/clip_forecast.mp4`. Checkpoints stay outside Git.

To reproduce the additional tables and images, continue in the same shell. The CPU settings match the scoring command. The last command recounts the saved endpoint images and requires no GPU.

```sh
cd ../dev
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1
./venv/bin/python -B rollout_display.py --id 00184 --out "$OUT" > "$OUT/comparison.md"
./venv/bin/python -B rollout_course.py --out "$OUT" --arms Eight="$DATA/exp_00171" Parallel Guide
./venv/bin/python -B rollout_sanity.py --id 00184 --out "$OUT" --data "$DATA" --workers 4
./venv/bin/python -B rollout_sanity.py --id 00184 --out "$OUT" --data "$DATA" --workers 4 --check
```

The figures here are `images/reach.png` and each world's `images/turn.png` under `OUT`. The trajectory counts are in `paths/court.npz`. The image checks are in `sanity/summary.md` with the source hashes and endpoint images alongside.
