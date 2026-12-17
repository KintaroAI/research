# vm-00189 · Several possible futures

**Complete, pending tag · 2026-12-17.** Source pending · [Task 00203](../tasks/00203-futures.md) · [Makefile](Makefile)

**The three predictions became meaningfully different, and the distribution score improved on both worlds.** Whether the model could pick a more accurate future 32 frames ahead was unresolved. In the late saves Winner’s selected forecast located 26.90% of balls versus 21.07% for Average. The first seed lost 10.58 percentage points and the other gained 22.25.

![Position within two pixels at +32 across training on Discs and Breakout. The vertical scales differ.](images/reach.png)

## Question and method

Can a small predictor represent several plausible continuations? We separate the distribution of decoded images eight frames ahead from the accuracy of the single branch used to continue the scene. The first reading can improve even when the second does not.

[Average and Winner](../dev/futures_wm.py) each use the same encoder, six-layer transformer and decoder. They encode 24 observed frames into six grids. Three learned branch embeddings condition the two future grids, yielding three eight-frame predictions. A small network predicts three probabilities from the six current history grids. From the second block onward these include predicted grids. Both models have 3,093,251 predictor parameters, identical initialization within each seed and the same training schedule of 60k ticks with 5k saves.

Average gives each branch a third of the forecast loss. Winner assigns 90% to the branch with the smallest combined latent and pixel error, then distributes 10% equally across all three. The resulting weights are 93⅓%, 3⅓% and 3⅓%. Both models teach the probability network to predict the winning index, with the target detached and a cross-entropy weight of 0.01. That term updates only the probability network.

The standard forecast takes the highest-probability branch on every eight-frame block, advancing from its predicted grids. Neither world reveals future frames when choosing the branch. The separate distribution test below uses all three candidates from the first block.

Only grey 64 × 64 frames reach the model. The scripted court and the renewing disc world run separately. The exam starts with real observations. Thereafter the predictor uses its own latent grids without further observations, actions or online updates. The decoder renders the forecast deterministically.

We score 256 fixed starts in each of four open recordings (1001, 3001, 3002 and 3003) per world. The final exam, 2001, stays closed. Each Discs start has two food targets. Only whole active balls at the forecast tick qualify. A hit requires detection within two pixels. A missing detection counts as a miss.

The primary comparison is at +32 and the secondary one at +16. Average the six scored saves from 35k through 60k at 5k intervals for each seed and recording. A lead requires at least three percentage points in the same direction on both seeds in at least three common recordings, using unrounded scores. Reverse for a deficit. Otherwise the result is unresolved. Each recording and seed has equal weight in the summary. Stable counts how many of six paired checkpoint omissions keep the original decision. Two seeds give an exploratory comparison.

## Results

**Selected branch.** Both +32 and both +16 comparisons were unresolved and remained so under every omission. On the court the +32 ranking reversed even in the two-seed mean at the last save. Average reached 31.84% and Winner 23.22% at 60k. At +8, Winner led Average on the ball by 4.11 and 51.64 points. Omitting 55k removed that lead.

On Discs, at +16 Winner gained 7.87 and 2.84 points using the main reader. Only two recordings cleared the rule on both seeds. The disc centre reader did favor Winner at +16, a lead that disappeared when omitting 35k, 40k or 60k. Neither method reached the straight-line food reference at +32.

### Position accuracy over the final six saves (%)

| World | Model | +8 | +16 | +32 | +64 | +100 |
|---|---|---|---|---|---|---|
| Discs | Average | 59.72 | 18.88 | 2.62 | 0.40 | 0.42 |
| Discs | Winner | 64.12 | 24.24 | 3.53 | 0.57 | 0.42 |
| Breakout | Average | 52.89 | 40.60 | 21.07 | 6.00 | 2.26 |
| Breakout | Winner | 80.76 | 56.89 | 26.90 | 8.52 | 3.54 |

### Paired differences in percentage points

| World | Comparison | Tick | Seed 1 | Seed 2 | Decision | Stable |
|---|---|---|---|---|---|---|
| Discs | Winner minus Average | +16 | +7.87 | +2.84 | unresolved | 6/6 |
| Discs | Winner minus Average | +32 | +1.40 | +0.41 | unresolved | 6/6 |
| Breakout | Winner minus Average | +16 | -7.54 | +40.11 | unresolved | 6/6 |
| Breakout | Winner minus Average | +32 | -10.58 | +22.25 | unresolved | 6/6 |

### Position at individual checkpoints (%)

| World | Model | 15k +16 | 15k +32 | 30k +16 | 30k +32 | 60k +16 | 60k +32 |
|---|---|---|---|---|---|---|---|
| Discs | Average | 1.32 | 0.22 | 10.30 | 1.17 | 22.09 | 3.05 |
| Discs | Winner | 3.05 | 0.22 | 19.29 | 2.42 | 27.88 | 3.98 |
| Breakout | Average | 0.00 | 0.10 | 10.35 | 3.58 | 62.27 | 31.84 |
| Breakout | Winner | 0.05 | 0.05 | 36.83 | 15.12 | 57.97 | 23.22 |

### Position at +32 by seed (%)

| World | Model | Seed | 35k | 40k | 45k | 50k | 55k | 60k |
|---|---|---|---|---|---|---|---|---|
| Discs | Average | 1 | 1.32 | 1.81 | 2.05 | 2.29 | 2.44 | 2.54 |
| Discs | Average | 2 | 2.25 | 2.29 | 3.32 | 3.22 | 4.39 | 3.56 |
| Discs | Winner | 1 | 3.03 | 2.73 | 4.15 | 3.22 | 3.86 | 3.86 |
| Discs | Winner | 2 | 2.69 | 3.91 | 3.17 | 3.52 | 4.10 | 4.10 |
| Breakout | Average | 1 | 24.28 | 30.64 | 30.07 | 29.97 | 38.58 | 39.80 |
| Breakout | Average | 2 | 0.00 | 0.10 | 4.78 | 12.53 | 18.19 | 23.87 |
| Breakout | Winner | 1 | 15.42 | 23.09 | 25.39 | 20.79 | 29.35 | 15.81 |
| Breakout | Winner | 2 | 29.55 | 31.64 | 32.33 | 34.00 | 34.82 | 30.64 |

### Controls at +32

| World | Model | Missing (%) | Still (%) | Line (%) | RMSE | Still RMSE |
|---|---|---|---|---|---|---|
| Discs | Average | 47.68 | 0.92 | 4.54 | 33.01 | 38.65 |
| Discs | Winner | 42.34 | 0.92 | 4.54 | 33.23 | 38.70 |
| Breakout | Average | 48.42 | 0.56 | 0.21 | 11.38 | 19.81 |
| Breakout | Winner | 19.21 | 0.49 | 0.21 | 12.22 | 19.84 |

### Disc checks at +32

| Model | Centre (%) | Small (%) | Large (%) | Straight (%) | Turns (%) | Poison (%) | Area ratio |
|---|---|---|---|---|---|---|---|
| Average | 2.57 | 2.50 | 2.75 | 10.40 | 1.88 | 6.62 | 0.92 |
| Winner | 3.43 | 3.78 | 3.17 | 16.77 | 2.30 | 8.13 | 0.94 |

Missing is the share with no detection. Still repeats each model's own reconstruction of the last frame. Line extrapolates per-object rendered positions from the last two observations, using the visible shapes and rounded coordinates. It needs a whole ball in both, leaving 977 of the 1,005 eligible ball targets at +32. Image RMSE uses grey levels from 0 to 255 across the whole frame. Centre uses the separate disc centre reader. Small means a radius under 9.5 pixels. Area ratio averages the median painted area relative to true area among detected food discs. Poison and paddle are secondary objects.

### Ball position by trajectory (%)

| Path | Offset | Targets | Average | Winner |
|---|---|---|---|---|
| Straight | +32 | 129 | 24.12 | 27.48 |
| Changed | +32 | 804 | 22.45 | 29.15 |
| Pause | +32 | 72 | 0.12 | 1.27 |

Counts pool distinct eligible targets across the four exams. Percentages weight exams, seeds and the final six saves equally.

Straight keeps the velocity of the last observed step through the target. Changed includes other uninterrupted flights. Pause includes at least one inactive frame from the penultimate observation through the target. Only whole active balls at the target are scored.

At +32 Winner produced fewer missing ball detections, 19.21% against 48.42%, while whole-frame RMSE was higher. Paddle accuracy was 65.65% versus 68.68% for Average. At the same horizon Winner placed 16.77% of food on straight paths and 2.30% after a change of course.

## Did the three candidates represent useful alternatives?

### Distribution of the image eight frames ahead

For +8 we evaluated all three images with the predicted probabilities. The energy score is the expected distance to the real image minus half the expected distance between two independent draws. Distance is the Euclidean norm over the 64 × 64 pixels divided by 64, on grey levels from 0 to 255. We sum over all three choices and all nine pairs, including drawing the same candidate twice. All starts contribute, including pauses. Lower energy is better. The planned rule requires at least 3% lower mean energy on both seeds in at least three common recordings. It uses relative changes, unlike the percentage-point rule for positions.

| World | Model | Energy ↓ | Expected error | Distance between draws | Highest probability | Chosen hit (%) | Any branch hit (%) |
|---|---|---|---|---|---|---|---|
| Discs | Average | 16.474 | 16.533 | 0.118 | 0.345 | 59.72 | 59.87 |
| Discs | Winner | 14.134 | 16.345 | 4.422 | 0.401 | 64.12 | 77.77 |
| Breakout | Average | 6.763 | 6.800 | 0.073 | 0.351 | 52.89 | 53.31 |
| Breakout | Winner | 5.235 | 6.778 | 3.088 | 0.371 | 80.76 | 91.13 |

Winner reduced energy on all four recordings in each world. Averaging the four relative reductions per seed gives 16.28% and 11.99% on Discs and 17.12% and 27.45% on the court. Both decisions survived every omission. Here are the absolute scores by save.

| World | Model | Seed | 35k | 40k | 45k | 50k | 55k | 60k |
|---|---|---|---|---|---|---|---|---|
| discs | Average | 1 | 17.7327 | 17.4712 | 17.0779 | 16.7742 | 16.5490 | 16.3695 |
| discs | Average | 2 | 17.0664 | 16.1901 | 16.1030 | 15.5668 | 15.3218 | 15.4623 |
| discs | Winner | 1 | 14.9462 | 14.5448 | 14.1442 | 14.0754 | 13.9359 | 13.7265 |
| discs | Winner | 2 | 14.5243 | 14.1604 | 14.0877 | 13.8370 | 13.8589 | 13.7676 |
| court | Average | 1 | 6.7199 | 6.4182 | 6.3821 | 6.3620 | 6.0260 | 6.1145 |
| court | Average | 2 | 8.3735 | 7.8977 | 7.2462 | 6.7091 | 6.6179 | 6.2934 |
| court | Winner | 1 | 5.5259 | 5.6224 | 5.3420 | 5.0754 | 4.9609 | 4.9883 |
| court | Winner | 2 | 5.4690 | 5.2944 | 5.2679 | 5.1722 | 5.1238 | 4.9725 |

### How much of the gain is diversity?

On the court the expected error for a randomly drawn image changed by about 0.02 grey levels. The mean distance between draws rose from 0.073 to 3.088. On Discs the same distance rose from 0.118 to 4.422. Diversity accounts for most of the energy improvement. Expected error actually rose on Discs seed 2 and Breakout seed 1. Although the three decoded candidates in Average were never all identical at +8 in the measured recordings, they were very similar.

The final two columns use the ordinary food and ball position rules. Chosen uses the highest probability, which is available to the model. Any branch credits a target if **any** candidate covers it. It is an upper bound that uses hindsight and can choose a different candidate for each disc. It cannot be used as the accuracy of one forecast.

![The three eight-frame predictions, probabilities and actual image for matched examples.](images/candidates.png)

The example uses training seed 1 at 60k, recording 3001, copy 0 and last observation at tick 700 for both worlds. Candidate order follows the model. Teal marks the most probable branch. Use `./venv/bin/python -B futures_display.py --out "$OUT"` from `dev` after `make distribution` to render `images/candidates.png`.

Watch `videos/futures.mp4` in the experiment archive for the highest-probability path and three independently sampled paths per training seed. Every draw uses its own history, with a new branch chosen each eight frames. The video uses recording 3001, copy 0, ticks 200 and 700. We evaluated the exact distribution only at +8. The sampled paths illustrate how divergence can accumulate.

### Image checks

At 60k we compared each selected forecast to its true scene and to the scene eight copies away at the same tick, counting a tie in pixel error as half. At +32 the correct scene won 71.4–75.9% of the time on Discs and 87.4–91.4% on the court across models and seeds. At +100 the ranges fell to 48.0–52.3% and 50.9–67.1%. The full image includes the paddle. Each set of 256 predictions per recording was distinct at both horizons, with no uniform frames. On the court, 11 Average images across the two horizons and both seeds were too faint for even their brightest pixel to exceed the midpoint between paddle and background (110). This happened in none of Winner’s endpoint images at those two horizons.

At +100 three individual Average forecasts on the court exceeded an RMSE of 70, all on seed 2. Two occurred at 30k. The third, at 35k on recording 3002, copy 12, tick 575, placed the ball 4.24 pixels away and scored a miss. All results include those records where applicable. The +8 distribution scores had zero pure white pixels in the candidate images across the late saves.

## Forecasts

![An early turn in the disc world and the forecasts from both training seeds.](images/discs.png)

![Forecasts of a paddle hit and a miss in Breakout.](images/court.png)

The strips show examples from recording 3001. Watch both sets of predictions in `discs/videos/clip_forecast.mp4` and `court/videos/clip_forecast.mp4` in the experiment archive.

## Cost and checks

Seed 1 ran on an RTX 3090 and seed 2 on an RTX 4090. Each card trained two models concurrently. Total minutes come from the training logs. Each row also gives the scored checkpoint nearest the shorter training budget for that seed and world. Checkpoint spacing and different loads limit the timing comparison.

| World | Arm | Seed | Total min | Tick | Min | +8 (%) | +16 (%) | +32 (%) |
|---|---|---|---|---|---|---|---|---|
| Discs | Average | 1 | 40.5 | 60000 | 40.5 | 61.04 | 19.48 | 2.54 |
| Discs | Winner | 1 | 40.5 | 60000 | 40.5 | 67.53 | 27.88 | 3.86 |
| Discs | Average | 2 | 32.9 | 60000 | 32.9 | 66.50 | 24.71 | 3.56 |
| Discs | Winner | 2 | 32.8 | 60000 | 32.8 | 67.38 | 27.88 | 4.10 |
| Breakout | Average | 1 | 40.2 | 60000 | 40.2 | 86.06 | 69.21 | 39.80 |
| Breakout | Winner | 1 | 40.2 | 60000 | 40.2 | 85.39 | 51.09 | 15.81 |
| Breakout | Average | 2 | 32.1 | 60000 | 32.1 | 74.35 | 55.34 | 23.87 |
| Breakout | Winner | 2 | 32.3 | 60000 | 32.3 | 87.46 | 64.85 | 30.64 |

We checked configurations, starting weights, input streams, final checkpoints, recording fingerprints, score hashes, summary values and every paired decision including omissions. The endpoint replay compares squared pixel errors at all five horizons and hit masks at +32 and +100 with the original scores. An independent reader recounted all 384 selected-forecast records, nine comparisons and 54 omissions. The distribution check reads 192 additional records with saved branch images and logits from which we recompute the probabilities, independently sums the pairwise distances and recounts the target coverage. Both energy decisions and all 12 omissions were checked.

## Next

Keep the three-candidate option for questions about possible outcomes. To assess whether candidate selection is the limiting factor, measure how often the probability network ranks a useful branch first as the model advances through multiple blocks. A control with a single forecast would also be needed to justify the added cost over Eight.

## Reproduction

Train Average and Winner for 60k ticks per seed per world, using the project's PyTorch environments. Use an absolute, fresh `OUT` directory and the original data archives under `DATA`. Recording fingerprints come from vm-00154 and vm-00170.

```sh
export DATA="$HOME/data/research/visual-motor-agent"
export OUT="$HOME/data/research/visual-motor-agent/recheck_00189"
make test
make -j4 train
make -j4 score
make tables
make check
make media
make distribution
make distribution-check
```

[The shared Makefile](../dev/rollout.mk) selects the training command and the reader for each world. Individual targets include `make discs/Average_s1` and `make score/discs/Average_s1`. Start a following scorer with `FOLLOW=1` once its run directory exists. The [summary and verification script](../dev/rollout_report.py) checks the training records and compares the scores with an independent count.

The original archive is `~/data/research/visual-motor-agent/exp_00189/`. Its `discs/` and `court/` subdirectories contain the run folders, logs, exam records, figures, `tables.md`, `decisions.json` and `videos/clip_forecast.mp4`. Checkpoints stay outside Git.

To reproduce the additional tables and images, continue in the same shell. The CPU settings match the scoring command. The last command recounts the saved endpoint images and requires no GPU.

```sh
cd ../dev
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1
./venv/bin/python -B -m pytest -q -p no:cacheprovider tests/test_futures_display.py
./venv/bin/python -B futures_display.py --out "$OUT"
./venv/bin/python -B rollout_display.py --id 00189 --out "$OUT" > "$OUT/comparison.md"
./venv/bin/python -B rollout_course.py --out "$OUT" --arms Average Winner
./venv/bin/python -B rollout_sanity.py --id 00189 --out "$OUT" --data "$DATA" --workers 4
./venv/bin/python -B rollout_sanity.py --id 00189 --out "$OUT" --data "$DATA" --workers 4 --check
```

The figures here are `images/reach.png` and each world's `images/turn.png` under `OUT`. The trajectory counts are in `paths/court.npz`. The image checks are in `sanity/summary.md` with the source hashes and endpoint images alongside.
