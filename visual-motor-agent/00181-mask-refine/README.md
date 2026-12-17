# vm-00181 · Four passes with and without masking

**Complete, pending tag · 2026-12-17.** Source pending · [Task 00195](../tasks/00195-mask-refine.md) · [Makefile](Makefile)

**Without masking, four-pass training produced a better first draft on the court. Spending three more passes on that draft at inference showed no clear benefit there.** At +32 the first draft located 73.8% of balls, the fourth 73.3% and the standard one-pass model 66.8%. The masked four-pass model failed to establish the planned advantage over both masking alone and four passes alone in either world. Training took about 2.7 times as long as for a one-pass model.

![Position within two pixels at +32 across training on Discs and Breakout. The vertical scales differ.](images/reach.png)

## Question and method

In [shorter runs](../00172-court-refinement/README.md), the first draft already carried much of the court advantage. Would corrections add useful information after 240k ticks, especially when the model also learns with missing observations? We expected stronger first drafts on the court. We required MaskQuad to beat both Mask and Quad separately before recommending their combination.

[Quad](../dev/refine_wm.py) maps six observed grids to two future grids, then the same transformer corrects those two grids three times. Each 4 × 4 grid encodes four frames. The history stays fixed during corrections. All four drafts receive equal weight in training. [MaskQuad](../dev/mask_refine.py) first zeros a random 1/16 of observed tokens in expectation and reuses that mask for each correction. Targets and inference stay clean. Training uses one eight-frame block after 24 real frames, with joint training of the encoder, transformer and decoder.

We trained each model for 240k ticks with two seeds on each world. Eight and Mask are the matched [one-pass runs](../00180-long-mask/README.md). Each First row takes the corresponding four-pass checkpoint and stops after the initial draft **on every block**, including those reached through earlier forecasts. Its training cost is unchanged. All runs saved every 10k and we scored every 20k.

Only grey 64 × 64 frames reach the model. The scripted court and the renewing disc world run separately. The exam starts with real observations. Thereafter the predictor uses its own latent grids without further observations, actions or online updates. The decoder renders the forecast deterministically.

We score 256 fixed starts in each of four open recordings (1001, 3001, 3002 and 3003) per world. The final exam, 2001, stays closed. Each Discs start has two food targets. Only whole active balls at the forecast tick qualify. A hit requires detection within two pixels. A missing detection counts as a miss.

The primary comparison is at +32 and the secondary one at +16. Average the six scored saves from 140k through 240k at 20k intervals for each seed and recording. A lead requires at least three percentage points in the same direction on both seeds in at least three common recordings, using unrounded scores. Reverse for a deficit. Otherwise the result is unresolved. Each recording and seed has equal weight in the summary. Stable counts how many of six paired checkpoint omissions keep the original decision. Two seeds give an exploratory comparison.

## Results

**Breakout.** At +32, QuadFirst led Eight by 7.01 and 7.08 percentage points. This survived all six omissions. Quad also led Eight, but leaving out 140k changed its decision to unresolved. The final three corrections changed ball accuracy by −0.07 and −0.89 points for Quad and −0.05 and −0.26 for MaskQuad. None of those correction comparisons cleared the rule. There is no evidence here that continuing inference beyond the first draft accounts for the advantage of four-pass training.

**Discs.** The fourth Quad draft improved +16 food accuracy from 33.86% to 39.04%. This survived all omissions. Eight reached 38.80%. At +16 the masked revision gained 5.56 and 3.24 points on average by seed, yet only two recordings cleared the rule on both seeds. Omitting 220k yielded a lead. At +8 both models improved over their first drafts. At +32 the corrections gave no clear position gain.

**Combination.** The two primary comparisons were unresolved on each world, including all omissions. For context, subtract the masking effect in one pass from the masking effect with four passes. This difference at +32 was −0.46 and −0.82 points on Discs and −4.29 and −5.78 on the court. These are descriptive. Both interventions could help the same cases, but we did not test that mechanism.

### Position accuracy over the final six saves (%)

| World | Model | +8 | +16 | +32 | +64 | +100 |
|---|---|---|---|---|---|---|
| Discs | Eight | 78.93 | 38.80 | 6.48 | 0.65 | 0.58 |
| Discs | Mask | 79.31 | 39.11 | 6.79 | 0.70 | 0.51 |
| Discs | Quad | 79.79 | 39.04 | 6.40 | 0.76 | 0.58 |
| Discs | MaskQuad | 80.63 | 39.10 | 6.07 | 0.74 | 0.65 |
| Discs | QuadFirst | 74.61 | 33.86 | 5.29 | 0.48 | 0.29 |
| Discs | MaskQuadFirst | 75.60 | 34.70 | 5.50 | 0.62 | 0.31 |
| Breakout | Eight | 94.54 | 89.73 | 66.78 | 28.75 | 13.11 |
| Breakout | Mask | 94.97 | 91.71 | 72.71 | 32.77 | 15.08 |
| Breakout | Quad | 95.18 | 91.56 | 73.35 | 33.86 | 15.28 |
| Breakout | MaskQuad | 94.99 | 91.94 | 74.24 | 36.08 | 16.09 |
| Breakout | QuadFirst | 94.70 | 91.31 | 73.83 | 34.02 | 15.78 |
| Breakout | MaskQuadFirst | 94.75 | 92.03 | 74.40 | 36.79 | 17.01 |

### Paired differences in percentage points

| World | Comparison | Tick | Seed 1 | Seed 2 | Decision | Stable |
|---|---|---|---|---|---|---|
| Discs | MaskQuad minus Mask | +16 | -1.12 | +1.11 | unresolved | 6/6 |
| Discs | MaskQuad minus Mask | +32 | -0.94 | -0.50 | unresolved | 6/6 |
| Discs | MaskQuad minus Quad | +16 | -0.42 | +0.55 | unresolved | 6/6 |
| Discs | MaskQuad minus Quad | +32 | -0.59 | -0.07 | unresolved | 6/6 |
| Discs | Quad minus Eight | +16 | -1.51 | +1.99 | unresolved | 6/6 |
| Discs | Quad minus Eight | +32 | -0.47 | +0.32 | unresolved | 6/6 |
| Discs | Quad minus QuadFirst | +16 | +5.32 | +5.04 | ahead | 6/6 |
| Discs | Quad minus QuadFirst | +32 | +0.82 | +1.41 | unresolved | 6/6 |
| Discs | MaskQuad minus MaskQuadFirst | +16 | +5.56 | +3.24 | unresolved | 5/6 |
| Discs | MaskQuad minus MaskQuadFirst | +32 | +0.87 | +0.27 | unresolved | 6/6 |
| Discs | QuadFirst minus Eight | +16 | -6.84 | -3.05 | unresolved | 4/6 |
| Discs | QuadFirst minus Eight | +32 | -1.29 | -1.09 | unresolved | 6/6 |
| Discs | MaskQuadFirst minus Mask | +16 | -6.68 | -2.13 | unresolved | 6/6 |
| Discs | MaskQuadFirst minus Mask | +32 | -1.81 | -0.77 | unresolved | 6/6 |
| Discs | Mask minus Eight | +16 | -0.81 | +1.43 | unresolved | 6/6 |
| Discs | Mask minus Eight | +32 | -0.13 | +0.75 | unresolved | 6/6 |
| Breakout | MaskQuad minus Mask | +16 | +0.25 | +0.22 | unresolved | 6/6 |
| Breakout | MaskQuad minus Mask | +32 | +2.66 | +0.41 | unresolved | 6/6 |
| Breakout | MaskQuad minus Quad | +16 | +0.26 | +0.51 | unresolved | 6/6 |
| Breakout | MaskQuad minus Quad | +32 | +1.21 | +0.58 | unresolved | 6/6 |
| Breakout | Quad minus Eight | +16 | +1.80 | +1.85 | unresolved | 6/6 |
| Breakout | Quad minus Eight | +32 | +6.95 | +6.18 | ahead | 5/6 |
| Breakout | Quad minus QuadFirst | +16 | +0.03 | +0.46 | unresolved | 6/6 |
| Breakout | Quad minus QuadFirst | +32 | -0.07 | -0.89 | unresolved | 6/6 |
| Breakout | MaskQuad minus MaskQuadFirst | +16 | +0.03 | -0.20 | unresolved | 6/6 |
| Breakout | MaskQuad minus MaskQuadFirst | +32 | -0.05 | -0.26 | unresolved | 6/6 |
| Breakout | QuadFirst minus Eight | +16 | +1.77 | +1.39 | unresolved | 6/6 |
| Breakout | QuadFirst minus Eight | +32 | +7.01 | +7.08 | ahead | 6/6 |
| Breakout | MaskQuadFirst minus Mask | +16 | +0.21 | +0.41 | unresolved | 6/6 |
| Breakout | MaskQuadFirst minus Mask | +32 | +2.71 | +0.67 | unresolved | 6/6 |
| Breakout | Mask minus Eight | +16 | +1.82 | +2.14 | unresolved | 6/6 |
| Breakout | Mask minus Eight | +32 | +5.50 | +6.35 | ahead | 5/6 |

### Position at individual checkpoints (%)

| World | Model | 60k +16 | 60k +32 | 120k +16 | 120k +32 | 240k +16 | 240k +32 |
|---|---|---|---|---|---|---|---|
| Discs | Eight | 26.51 | 3.69 | 33.69 | 5.74 | 42.04 | 6.67 |
| Discs | Mask | 27.20 | 4.10 | 34.99 | 5.98 | 41.89 | 7.47 |
| Discs | Quad | 21.70 | 3.03 | 32.59 | 4.69 | 43.04 | 7.37 |
| Discs | MaskQuad | 25.17 | 3.17 | 33.54 | 5.35 | 43.14 | 7.30 |
| Discs | QuadFirst | 17.21 | 1.95 | 28.00 | 3.96 | 37.45 | 6.32 |
| Discs | MaskQuadFirst | 21.88 | 2.32 | 29.05 | 3.93 | 38.13 | 6.49 |
| Breakout | Eight | 66.64 | 39.25 | 83.61 | 52.20 | 91.58 | 73.19 |
| Breakout | Mask | 77.37 | 43.18 | 86.83 | 55.68 | 92.47 | 75.59 |
| Breakout | Quad | 83.36 | 55.33 | 90.39 | 63.69 | 92.72 | 80.15 |
| Breakout | MaskQuad | 82.18 | 46.56 | 88.26 | 60.90 | 92.72 | 77.87 |
| Breakout | QuadFirst | 81.04 | 52.71 | 89.65 | 63.34 | 92.67 | 81.00 |
| Breakout | MaskQuadFirst | 83.12 | 49.85 | 88.02 | 61.90 | 92.87 | 78.52 |

### Position at +32 by seed (%)

| World | Model | Seed | 140k | 160k | 180k | 200k | 220k | 240k |
|---|---|---|---|---|---|---|---|---|
| Discs | Eight | 1 | 5.86 | 6.79 | 6.79 | 7.32 | 7.57 | 6.74 |
| Discs | Eight | 2 | 5.62 | 5.52 | 5.76 | 6.93 | 6.30 | 6.59 |
| Discs | Mask | 1 | 5.96 | 6.10 | 6.69 | 7.42 | 7.32 | 6.79 |
| Discs | Mask | 2 | 5.62 | 6.45 | 6.79 | 7.37 | 6.84 | 8.15 |
| Discs | Quad | 1 | 6.20 | 5.52 | 6.01 | 7.47 | 5.62 | 7.42 |
| Discs | Quad | 2 | 5.91 | 5.76 | 5.57 | 6.15 | 7.91 | 7.32 |
| Discs | MaskQuad | 1 | 5.13 | 4.35 | 5.22 | 6.54 | 6.64 | 6.79 |
| Discs | MaskQuad | 2 | 5.91 | 6.30 | 6.25 | 5.71 | 6.20 | 7.81 |
| Discs | QuadFirst | 1 | 4.54 | 3.96 | 6.59 | 5.57 | 5.71 | 6.93 |
| Discs | QuadFirst | 2 | 4.83 | 4.54 | 4.59 | 5.03 | 5.47 | 5.71 |
| Discs | MaskQuadFirst | 1 | 4.79 | 4.35 | 5.03 | 4.59 | 5.27 | 5.42 |
| Discs | MaskQuadFirst | 2 | 6.35 | 6.15 | 5.22 | 5.76 | 5.52 | 7.57 |
| Breakout | Eight | 1 | 60.30 | 55.60 | 71.05 | 76.84 | 72.36 | 71.26 |
| Breakout | Eight | 2 | 53.42 | 64.48 | 57.10 | 73.24 | 70.64 | 75.13 |
| Breakout | Mask | 1 | 72.83 | 71.66 | 72.46 | 75.15 | 74.04 | 74.26 |
| Breakout | Mask | 2 | 74.52 | 69.76 | 57.80 | 75.62 | 77.51 | 76.93 |
| Breakout | Quad | 1 | 76.52 | 73.33 | 74.24 | 73.43 | 72.86 | 78.71 |
| Breakout | Quad | 2 | 74.24 | 65.08 | 51.84 | 77.23 | 81.12 | 81.59 |
| Breakout | MaskQuad | 1 | 75.62 | 72.15 | 73.83 | 75.73 | 80.50 | 78.52 |
| Breakout | MaskQuad | 2 | 76.63 | 73.74 | 61.59 | 76.03 | 69.36 | 77.22 |
| Breakout | QuadFirst | 1 | 76.02 | 73.33 | 74.05 | 74.42 | 71.56 | 80.10 |
| Breakout | QuadFirst | 2 | 74.13 | 65.78 | 54.32 | 79.22 | 81.11 | 81.90 |
| Breakout | MaskQuadFirst | 1 | 74.83 | 71.75 | 74.82 | 75.84 | 80.70 | 78.72 |
| Breakout | MaskQuadFirst | 2 | 75.53 | 75.54 | 60.09 | 76.83 | 69.85 | 78.32 |

### Controls at +32

| World | Model | Missing (%) | Still (%) | Line (%) | RMSE | Still RMSE |
|---|---|---|---|---|---|---|
| Discs | Eight | 29.85 | 0.85 | 4.54 | 32.20 | 38.99 |
| Discs | Mask | 28.00 | 0.91 | 4.54 | 32.20 | 38.96 |
| Discs | Quad | 27.38 | 0.87 | 4.54 | 32.97 | 39.03 |
| Discs | MaskQuad | 27.33 | 0.87 | 4.54 | 33.00 | 38.92 |
| Discs | QuadFirst | 38.37 | 0.87 | 4.54 | 30.89 | 39.03 |
| Discs | MaskQuadFirst | 35.75 | 0.87 | 4.54 | 31.08 | 38.92 |
| Breakout | Eight | 9.33 | 0.48 | 0.21 | 9.44 | 20.05 |
| Breakout | Mask | 8.83 | 0.51 | 0.21 | 9.10 | 20.06 |
| Breakout | Quad | 8.69 | 0.53 | 0.21 | 9.10 | 20.05 |
| Breakout | MaskQuad | 8.52 | 0.54 | 0.21 | 8.93 | 20.03 |
| Breakout | QuadFirst | 9.18 | 0.53 | 0.21 | 8.97 | 20.05 |
| Breakout | MaskQuadFirst | 8.82 | 0.54 | 0.21 | 8.85 | 20.03 |

### Disc checks at +32

| Model | Centre (%) | Small (%) | Large (%) | Straight (%) | Turns (%) | Poison (%) | Area ratio |
|---|---|---|---|---|---|---|---|
| Eight | 6.40 | 6.53 | 6.40 | 23.77 | 4.88 | 16.11 | 0.99 |
| Mask | 6.72 | 7.03 | 6.42 | 26.70 | 4.97 | 16.85 | 0.99 |
| Quad | 6.31 | 6.72 | 5.89 | 23.58 | 4.81 | 15.14 | 0.99 |
| MaskQuad | 6.03 | 6.18 | 5.89 | 21.01 | 4.73 | 14.73 | 0.97 |
| QuadFirst | 5.16 | 5.36 | 5.15 | 21.43 | 3.82 | 15.01 | 0.94 |
| MaskQuadFirst | 5.40 | 5.82 | 5.15 | 22.12 | 3.96 | 15.05 | 0.94 |

Missing is the share with no detection. Still repeats each model's own reconstruction of the last frame. Line extrapolates per-object rendered positions from the last two observations, using the visible shapes and rounded coordinates. It needs a whole ball in both, leaving 977 of the 1,005 eligible ball targets at +32. Image RMSE uses grey levels from 0 to 255 across the whole frame. Centre uses the separate disc centre reader. Small means a radius under 9.5 pixels. Area ratio averages the median painted area relative to true area among detected food discs. Poison and paddle are secondary objects.

### Ball position by trajectory (%)

| Path | Offset | Targets | Eight | Mask | Quad | MaskQuad | QuadFirst | MaskQuadFirst |
|---|---|---|---|---|---|---|---|---|
| Straight | +32 | 129 | 64.45 | 70.64 | 72.59 | 69.58 | 72.27 | 70.14 |
| Changed | +32 | 804 | 73.11 | 79.51 | 80.12 | 81.71 | 80.78 | 81.77 |
| Pause | +32 | 72 | 0.52 | 0.46 | 0.21 | 0.34 | 0.34 | 0.46 |

Counts pool distinct eligible targets across the four exams. Percentages weight exams, seeds and the final six saves equally.

Straight keeps the velocity of the last observed step through the target. Changed includes other uninterrupted flights. Pause includes at least one inactive frame from the penultimate observation through the target. Only whole active balls at the target are scored.

At +32 on Discs, QuadFirst missed 38.4% of the food discs entirely, versus 27.4% for Quad, despite lower whole-image RMSE for the first draft. The centre reader also penalized the first draft. Against Eight at +16 it put QuadFirst behind, though only three omissions kept that verdict. The primary position reader was unresolved on that comparison, with a deficit when either 180k or 220k was omitted. At +32 on the court, paddle scores lay between 90.0% and 92.1% across the six rows.

### Reconstruction and training time

The table below uses the reconstruction error on real training windows, including replay. We took the six 1,000-update intervals ending at the comparison saves, averaged `paint` in `metrics.jsonl` across intervals and seeds, then took the square root and multiplied by 255. Both exits use the same encoder and decoder. The strips and movies show the full models alongside Eight and Mask.

| Reconstruction RMSE | Eight | Mask | Quad | MaskQuad |
|---|---|---|---|---|
| Discs | 7.479 | 7.667 | 7.587 | 7.559 |
| Breakout | 2.034 | 1.966 | 2.080 | 1.980 |

The four-pass runs took 284–289 minutes against 103–109 for the one-pass runs. Using the nearest scored checkpoints in the regular 20k series, 80k for four passes fell below 240k for one pass on both seeds in both worlds at +16 and +32. The 80k saves landed about 6–12 minutes early. This is an approximate cost comparison. We did not measure inference latency separately.

The closest **available** saves included the unscored 90k checkpoints. We scored those separately without changing the 20k series. Each landed 0.49–5.91 minutes over the common budget. All four refinement exits scored below both controls on both seeds in both worlds at +8, +16 and +32. These single-save results help compare compute budgets. The chart above compares equal amounts of experience.

| +32 at nearest training time (%) | Eight 240k | Mask 240k | Quad 90k | MaskQuad 90k | QuadFirst 90k | MaskQuadFirst 90k |
|---|---|---|---|---|---|---|
| Food | 6.67 | 7.47 | 3.78 | 4.64 | 3.12 | 3.83 |
| Ball | 73.19 | 75.59 | 62.34 | 66.57 | 61.24 | 67.12 |

Run `./venv/bin/python -B rollout_time.py --out "$OUT" --data "$DATA" --workers 4` from `dev` with the settings below. Repeat with `--check` to verify all 96 records. The per-seed results are in `elapsed/tables.md`. Reproduction on other hardware can select different checkpoints.

### Image checks

At 240k all 256 forecasts in each recording, model, seed and horizon checked (+32 and +100) were distinct. None were uniform. At +100, 112 of the 1,024 QuadFirst court frames on seed 2 had no pixel above grey level 110, versus 15 with all passes. At that horizon the forecasts were closer in pixel error to the correct scene than to a paired scene in 73.2–81.6% of comparisons on the court, counting ties as half. This includes the paddle. Discs were at 49.6–52.9%, close to chance. The paired scene is the copy eight places away at the same tick.

**One early failure.** At 40k on Discs, QuadFirst on seed 2 had an unusually large +100 image error. We replayed the same checkpoint with one and four passes on all 1,024 open starts. Stopping after one pass produced stripes and large white patches. Pixels above grey level 57.5 covered 50.5% of the image on average, against 17.7% in the true frames. The reader detected something near 90.1% of food targets, yet only 1.95% were accurate to two pixels. RMSE was 107.8 with one pass and 35.0 with four. This diagnostic was prompted by a high image error. The 40k checkpoint was outside the comparison window, and no scores were discarded.

![At 40k the first draft develops bright stripes by tick 100. The fourth draft retains disc shapes.](images/stripes.png)

Reproduce this check with `./venv/bin/python -B rollout_early.py --out "$OUT"` from `dev` using the CPU settings in Reproduction. Repeat with `--check --figure "$OUT/early/stripes.png"` to recount the saved images and render the example.

## Forecasts

![An early turn in the disc world and the forecasts from both training seeds.](images/discs.png)

![Forecasts of a paddle hit and a miss in Breakout.](images/court.png)

The strips show examples from recording 3001. Watch both sets of predictions in `discs/videos/clip_forecast.mp4` and `court/videos/clip_forecast.mp4` in the experiment archive.

## Cost and checks

Seed 1 ran on an RTX 3090 and seed 2 on an RTX 4090. Each card trained two models concurrently. Total minutes come from the training logs. Each row also gives the scored checkpoint nearest the shorter training budget for that seed and world. Checkpoint spacing and different loads limit the timing comparison.

| World | Arm | Seed | Total min | Tick | Min | +8 (%) | +16 (%) | +32 (%) |
|---|---|---|---|---|---|---|---|---|
| Discs | Eight | 1 | 108.1 | 240000 | 108.1 | 80.96 | 42.72 | 6.74 |
| Discs | Mask | 1 | 108.9 | 240000 | 108.9 | 81.20 | 41.16 | 6.79 |
| Discs | Quad | 1 | 288.6 | 80000 | 96.5 | 66.26 | 25.83 | 3.27 |
| Discs | MaskQuad | 1 | 288.5 | 80000 | 96.2 | 72.56 | 30.86 | 4.39 |
| Discs | Eight | 2 | 105.5 | 240000 | 105.5 | 80.86 | 41.36 | 6.59 |
| Discs | Mask | 2 | 106.8 | 240000 | 106.8 | 81.20 | 42.63 | 8.15 |
| Discs | Quad | 2 | 286.3 | 80000 | 95.6 | 74.56 | 30.62 | 5.03 |
| Discs | MaskQuad | 2 | 286.7 | 80000 | 95.7 | 74.27 | 32.03 | 4.25 |
| Breakout | Eight | 1 | 104.4 | 240000 | 104.4 | 95.02 | 91.28 | 71.26 |
| Breakout | Mask | 1 | 104.9 | 240000 | 104.9 | 95.42 | 92.67 | 74.26 |
| Breakout | Quad | 1 | 286.5 | 80000 | 96.2 | 92.64 | 76.44 | 30.55 |
| Breakout | MaskQuad | 1 | 285.8 | 80000 | 95.7 | 92.74 | 81.78 | 35.12 |
| Breakout | Eight | 2 | 102.6 | 240000 | 102.6 | 95.02 | 91.88 | 75.13 |
| Breakout | Mask | 2 | 102.7 | 240000 | 102.7 | 95.42 | 92.27 | 76.93 |
| Breakout | Quad | 2 | 284.4 | 80000 | 94.9 | 91.54 | 87.03 | 63.39 |
| Breakout | MaskQuad | 2 | 287.2 | 80000 | 96.2 | 93.73 | 82.97 | 43.19 |

We checked configurations, starting weights, input streams, final checkpoints, recording fingerprints, score hashes, summary values and every paired decision including omissions. The endpoint replay compares squared pixel errors at all five horizons and hit masks at +32 and +100 with the original scores. The initial table command stopped on numeric column labels. We formatted the labels as strings, added a regression test and rebuilt the tables from the saved records. The original training and raw scores were unchanged. An independent reader recounted all 1,152 records, including the one-pass controls, 72 decisions and 432 omissions.

## Next

Use one pass as the reference when training time is limited. For a model already trained with four passes, keep the first draft as an inference option. The disc result argues against always stopping early. The next comparison tests whether training the model to predict from its own previous forecast reduces drift.

## Reproduction

Train Quad and MaskQuad for 240k ticks per seed per world, using the project's PyTorch environments. Use an absolute, fresh `OUT` directory and the original data archives under `DATA`. Recording fingerprints come from vm-00154 and vm-00170.

Make the [vm-00180](../00180-long-mask/Makefile) scores available under `DATA/exp_00180/` before making tables.

```sh
export DATA="$HOME/data/research/visual-motor-agent"
export OUT="$HOME/data/research/visual-motor-agent/recheck_00181"
make test
make -j4 train
make -j4 score
make tables
make check
make media
```

[The shared Makefile](../dev/rollout.mk) selects the training command and the reader for each world. Individual targets include `make discs/Quad_s1` and `make score/discs/Quad_s1`. Start a following scorer with `FOLLOW=1` once its run directory exists. The [summary and verification script](../dev/rollout_report.py) checks the training records and compares the scores with an independent count.

The original archive is `~/data/research/visual-motor-agent/exp_00181/`. Its `discs/` and `court/` subdirectories contain the run folders, logs, exam records, figures, `tables.md`, `decisions.json` and `videos/clip_forecast.mp4`. Checkpoints stay outside Git.

To reproduce the additional tables and images, continue in the same shell. The CPU settings match the scoring command. The last command recounts the saved endpoint images and requires no GPU.

```sh
cd ../dev
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1
./venv/bin/python -B rollout_display.py --id 00181 --out "$OUT" > "$OUT/comparison.md"
./venv/bin/python -B rollout_course.py --out "$OUT" --arms Eight="$DATA/exp_00180/court" Mask="$DATA/exp_00180/court" Quad MaskQuad QuadFirst MaskQuadFirst
./venv/bin/python -B rollout_sanity.py --id 00181 --out "$OUT" --data "$DATA" --workers 4
./venv/bin/python -B rollout_sanity.py --id 00181 --out "$OUT" --data "$DATA" --workers 4 --check
```

The figures here are `images/reach.png` and each world's `images/turn.png` under `OUT`. The trajectory counts are in `paths/court.npz`. The image checks are in `sanity/summary.md` with the source hashes and endpoint images alongside.
