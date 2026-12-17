# vm-00183 · Consistency between two forecast paths

**Complete, pending tag · 2026-12-17.** Source pending · [Task 00197](../tasks/00197-consistency.md) · [Makefile](Makefile)

**Adding a consistency penalty did not reliably improve the forecast in either world.** At +32 the consistency term moved food accuracy from 0.96% to 1.31% and ball accuracy from 27.83% to 28.17%. The two seeds disagreed on the direction in both worlds. At +16 on Discs, a 6.76-point gain on one seed came with a 2.29-point loss on the other.

![Position within two pixels at +32 across training on Discs and Breakout. The vertical scales differ.](images/reach.png)

## Question and method

When the model sees eight more real frames it can often make a more accurate forecast of the eight that follow. Could the model learn to anticipate that better informed forecast when rolling forward from its own predictions? The later observations can also reveal changes that were unpredictable at the first cutoff.

Both models in [consistency_wm.py](../dev/consistency_wm.py) use a shared encoder, transformer and decoder. A 40-frame training window provides 24 observations and two blocks of eight future frames. Four frames encode to one 4 × 4 grid. The model predicts the first block, appends those predictions to its history, and predicts the second block. The second loss can change the first prediction through backpropagation. Both blocks receive code and pixel supervision, and the codec reconstructs all 40 frames.

Both models compute a second estimate of frames 33–40 from a history ending in the real frames 25–32. This reference uses the same weights with gradients disabled. Align adds half the mean squared distance between the two estimates in latent space to the predictor loss. Feed uses coefficient zero. No extra input or loss is available during evaluation. Each world has two seeds per model, trained for 60k ticks with the same stream and replay draws within a pair. We saved and scored every 5k.

Only grey 64 × 64 frames reach the model. The scripted court and the renewing disc world run separately. The exam starts with real observations. Thereafter the predictor uses its own latent grids without further observations, actions or online updates. The decoder renders the forecast deterministically.

We score 256 fixed starts in each of four open recordings (1001, 3001, 3002 and 3003) per world. The final exam, 2001, stays closed. Each Discs start has two food targets. Only whole active balls at the forecast tick qualify. A hit requires detection within two pixels. A missing detection counts as a miss.

The primary comparison is at +32 and the secondary one at +16. Average the six scored saves from 35k through 60k at 5k intervals for each seed and recording. A lead requires at least three percentage points in the same direction on both seeds in at least three common recordings, using unrounded scores. Reverse for a deficit. Otherwise the result is unresolved. Each recording and seed has equal weight in the summary. Stable counts how many of six paired checkpoint omissions keep the original decision. Two seeds give an exploratory comparison.

## Results

At +32 all four differences between Align and Feed were below one percentage point in magnitude after averaging over recordings for each seed and world. The +16 differences were larger for food. The gain for seed 2 came during a stretch when Feed frequently failed to produce any detectable food. At the final checkpoint alone, Feed located 16.04% and Align 15.28% of food targets at +16. For the ball at +32 the final averages were 43.72% and 44.93%, well above the six-save averages. All +16 and +32 decisions stayed unresolved after each omission.

The low food accuracy limits this test. Even straight extrapolation reached 4.54% at +32, above both models. Both models forecast the ball much better than extrapolation, with almost no success across a pause. Their +32 paddle scores were 78.99% for Feed and 79.40% for Align.

### Position accuracy over the final six saves (%)

| World | Model | +8 | +16 | +32 | +64 | +100 |
|---|---|---|---|---|---|---|
| Discs | Feed | 40.86 | 8.95 | 0.96 | 0.20 | 0.24 |
| Discs | Align | 43.30 | 11.19 | 1.31 | 0.26 | 0.28 |
| Breakout | Feed | 57.36 | 45.25 | 27.83 | 10.01 | 4.88 |
| Breakout | Align | 53.60 | 44.01 | 28.17 | 10.17 | 5.27 |

### Paired differences in percentage points

| World | Comparison | Tick | Seed 1 | Seed 2 | Decision | Stable |
|---|---|---|---|---|---|---|
| Discs | Align minus Feed | +16 | -2.29 | +6.76 | unresolved | 6/6 |
| Discs | Align minus Feed | +32 | -0.11 | +0.80 | unresolved | 6/6 |
| Breakout | Align minus Feed | +16 | -1.90 | -0.58 | unresolved | 6/6 |
| Breakout | Align minus Feed | +32 | -0.17 | +0.85 | unresolved | 6/6 |

### Position at individual checkpoints (%)

| World | Model | 15k +16 | 15k +32 | 30k +16 | 30k +32 | 60k +16 | 60k +32 |
|---|---|---|---|---|---|---|---|
| Discs | Feed | 0.95 | 0.20 | 2.69 | 0.27 | 16.04 | 2.17 |
| Discs | Align | 0.46 | 0.12 | 2.56 | 0.37 | 15.28 | 2.34 |
| Breakout | Feed | 0.20 | 0.20 | 10.20 | 6.07 | 68.07 | 43.72 |
| Breakout | Align | 0.05 | 0.10 | 4.16 | 2.24 | 68.46 | 44.93 |

### Position at +32 by seed (%)

| World | Model | Seed | 35k | 40k | 45k | 50k | 55k | 60k |
|---|---|---|---|---|---|---|---|---|
| Discs | Feed | 1 | 0.68 | 0.44 | 0.88 | 0.88 | 1.22 | 1.46 |
| Discs | Feed | 2 | 0.00 | 0.00 | 0.05 | 0.78 | 2.29 | 2.88 |
| Discs | Align | 1 | 0.59 | 0.59 | 0.93 | 0.83 | 0.73 | 1.27 |
| Discs | Align | 2 | 0.34 | 1.17 | 1.46 | 1.95 | 2.44 | 3.42 |
| Breakout | Feed | 1 | 16.75 | 18.40 | 28.65 | 34.44 | 31.74 | 39.10 |
| Breakout | Feed | 2 | 5.68 | 19.59 | 22.28 | 31.95 | 37.04 | 48.34 |
| Breakout | Align | 1 | 11.74 | 15.33 | 25.87 | 33.24 | 35.52 | 46.37 |
| Breakout | Align | 2 | 6.27 | 23.49 | 20.88 | 30.24 | 45.60 | 43.50 |

### Controls at +32

| World | Model | Missing (%) | Still (%) | Line (%) | RMSE | Still RMSE |
|---|---|---|---|---|---|---|
| Discs | Feed | 73.22 | 0.85 | 4.54 | 30.76 | 38.61 |
| Discs | Align | 67.76 | 0.95 | 4.54 | 30.85 | 38.58 |
| Breakout | Feed | 44.93 | 0.52 | 0.21 | 10.32 | 19.80 |
| Breakout | Align | 47.20 | 0.46 | 0.21 | 10.19 | 19.83 |

### Disc checks at +32

| Model | Centre (%) | Small (%) | Large (%) | Straight (%) | Turns (%) | Poison (%) | Area ratio |
|---|---|---|---|---|---|---|---|
| Feed | 0.97 | 0.99 | 0.93 | 2.85 | 0.79 | 3.01 | — |
| Align | 1.27 | 1.35 | 1.26 | 4.89 | 0.99 | 3.89 | 0.80 |

Missing is the share with no detection. Still repeats each model's own reconstruction of the last frame. Line extrapolates per-object rendered positions from the last two observations, using the visible shapes and rounded coordinates. It needs a whole ball in both, leaving 977 of the 1,005 eligible ball targets at +32. Image RMSE uses grey levels from 0 to 255 across the whole frame. Centre uses the separate disc centre reader. Small means a radius under 9.5 pixels. Area ratio averages the median painted area relative to true area among detected food discs. Poison and paddle are secondary objects.

### Ball position by trajectory (%)

| Path | Offset | Targets | Feed | Align |
|---|---|---|---|---|
| Straight | +32 | 129 | 29.29 | 30.17 |
| Changed | +32 | 804 | 30.03 | 30.36 |
| Pause | +32 | 72 | 0.12 | 0.00 |

Counts pool distinct eligible targets across the four exams. Percentages weight exams, seeds and the final six saves equally.

Straight keeps the velocity of the last observed step through the target. Changed includes other uninterrupted flights. Pause includes at least one inactive frame from the penultimate observation through the target. Only whole active balls at the target are scored.

### Checks for missing objects and repeated images

At +32 Feed on seed 2 missed every food target at 35k and 40k, and 99.76% at 45k. Nine of Feed’s 48 recording, seed and checkpoint combinations have no food area measurement from the centre reader. The dash in the table marks the unavailable full average. Over just the 39 defined medians the mean was 0.81. All 48 of Align’s medians were defined. Both centre scores count missing discs as misses.

On seed 2 the first eight predicted frames often repeated across unrelated starts early in training. Through 15k each recording had at most ten distinct rounded clips out of 256 on both worlds. By 25k every recording had 256 distinct clips in both models. On Discs this early recovery of variation coexisted with failures to locate food later in the same forecast.

**Early failure at +100.** On Discs, Feed seed 2 reached whole-frame RMSE of 138.5, 177.4 and 195.8 at 20k, 25k and 30k. We replayed 25k on all four recordings after seeing these errors. Pure white covered 29.0% of predicted pixels at +100 and none in the true images. The reader credited 15.53% of food targets. Swapping the forecasts between scenes at the same tick scored 16.85%. The apparent early accuracy is unreliable. This diagnostic falls outside the 35k–60k comparison period. We kept all scores.

At 60k we compared each forecast to its own scene and to the scene eight copies away at the same tick. Ties in pixel error count half. At +32 the correct scene won 60.3–78.7% on Discs and 93.0–94.7% on the court across models and seeds. At +100 these ranges fell to 50.9–52.9% and 65.9–73.7%. All 256 images per recording at each checked horizon were distinct, with no uniform or pure white frames. These are image comparisons and include the paddle.

## Forecasts

![An early turn in the disc world and the forecasts from both training seeds.](images/discs.png)

![Forecasts of a paddle hit and a miss in Breakout.](images/court.png)

The strips show examples from recording 3001. Watch both sets of predictions in `discs/videos/clip_forecast.mp4` and `court/videos/clip_forecast.mp4` in the experiment archive.

## Cost and checks

Seed 1 ran on an RTX 3090 and seed 2 on an RTX 4090. Each card trained two models concurrently. Total minutes come from the training logs. Each row also gives the scored checkpoint nearest the shorter training budget for that seed and world. Checkpoint spacing and different loads limit the timing comparison.

| World | Arm | Seed | Total min | Tick | Min | +8 (%) | +16 (%) | +32 (%) |
|---|---|---|---|---|---|---|---|---|
| Discs | Feed | 1 | 58.0 | 60000 | 58.0 | 41.70 | 9.42 | 1.46 |
| Discs | Align | 1 | 56.6 | 60000 | 56.6 | 36.38 | 6.40 | 1.27 |
| Discs | Feed | 2 | 56.8 | 60000 | 56.8 | 63.43 | 22.66 | 2.88 |
| Discs | Align | 2 | 57.5 | 60000 | 57.5 | 63.04 | 24.17 | 3.42 |
| Breakout | Feed | 1 | 42.4 | 60000 | 42.4 | 73.44 | 62.67 | 39.10 |
| Breakout | Align | 1 | 42.4 | 60000 | 42.4 | 81.20 | 70.00 | 46.37 |
| Breakout | Feed | 2 | 41.3 | 60000 | 41.3 | 82.88 | 73.46 | 48.34 |
| Breakout | Align | 2 | 41.3 | 60000 | 41.3 | 75.80 | 66.93 | 43.50 |

We checked configurations, starting weights, input streams, final checkpoints, recording fingerprints, score hashes, summary values and every paired decision including omissions. The endpoint replay compares squared pixel errors at all five horizons and hit masks at +32 and +100 with the original scores. An independent reader checked the 384 score records and all paired decisions. The training and score scripts match their snapshots apart from a table heading fix limited to the four-pass report in vm-00181.

## Next

Keep Feed as the simpler reference for this training schedule. The direct penalty did not justify an extra forecast during training. Both arms paid for that extra forecast here to match compute. The next comparison tests whether a longer draft can guide shorter predictions.

## Reproduction

Train Feed and Align for 60k ticks per seed per world, using the project's PyTorch environments. Use an absolute, fresh `OUT` directory and the original data archives under `DATA`. Recording fingerprints come from vm-00154 and vm-00170.

```sh
export DATA="$HOME/data/research/visual-motor-agent"
export OUT="$HOME/data/research/visual-motor-agent/recheck_00183"
make test
make -j4 train
make -j4 score
make tables
make check
make media
```

[The shared Makefile](../dev/rollout.mk) selects the training command and the reader for each world. Individual targets include `make discs/Feed_s1` and `make score/discs/Feed_s1`. Start a following scorer with `FOLLOW=1` once its run directory exists. The [summary and verification script](../dev/rollout_report.py) checks the training records and compares the scores with an independent count.

The original archive is `~/data/research/visual-motor-agent/exp_00183/`. Its `discs/` and `court/` subdirectories contain the run folders, logs, exam records, figures, `tables.md`, `decisions.json` and `videos/clip_forecast.mp4`. Checkpoints stay outside Git.

To reproduce the additional tables and images, continue in the same shell. The CPU settings match the scoring command. The last command recounts the saved endpoint images and requires no GPU.

```sh
cd ../dev
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1
./venv/bin/python -B rollout_display.py --id 00183 --out "$OUT" > "$OUT/comparison.md"
./venv/bin/python -B rollout_course.py --out "$OUT" --arms Feed Align
./venv/bin/python -B rollout_sanity.py --id 00183 --out "$OUT" --data "$DATA" --workers 4
./venv/bin/python -B rollout_sanity.py --id 00183 --out "$OUT" --data "$DATA" --workers 4 --check
```

The figures here are `images/reach.png` and each world's `images/turn.png` under `OUT`. The trajectory counts are in `paths/court.npz`. The image checks are in `sanity/summary.md` with the source hashes and endpoint images alongside.

To reproduce the post hoc check at 25k, run `./venv/bin/python -B rollout_probe.py --id 183 --out "$OUT" --world discs --arm Feed --seed 2 --step 25000` with the same CPU settings. Add `--check` to recount the saved images in `probe/discs/Feed_s2_25000/`.
