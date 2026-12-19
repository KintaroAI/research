# vm-00200 · Can recent forecast errors pick the right half?

**Complete · 2026-12-19.** Source `exp/vm-00200` · [Task 00215](../tasks/00215-automatic-mask.md) · [Makefile](Makefile) · [Selector](../dev/auto_mask.py) · [Forecasts](../dev/auto_mask_forecast.py)

**Yes, for these two familiar worlds.** With no world label or switch signal, the model picked the right half on 97.26% of eligible observations. A string of eight correct choices typically began on the fourth new frame entering Discs and the fifth entering Breakout. At the regular forecast starts, automatic selection matched the supplied world on every one of 4,096 choices and gave the same +16 accuracy, **84.11% on balls and 31.20% on food**.

**Choosing the right half came before good forecasts.** Eight frames into Breakout, every choice was correct but only 20.96% of balls were predicted within two pixels at +16. Giving the model the world label produced the same score. After 24 observations, when the entire forecast input came from Breakout, accuracy was 85.44%.

All three planned tests passed. Each direction and seed reached 100% on observations 32–125 (target 99%) and every switch began an eight-choice run by observation 16 (target 95%). The largest drop in regular +16 accuracy for any recording or seed was zero percentage points (limit three). The inference cost more than doubled. Training still used world labels.

## How long did it take to switch?

We count the first observation in the new world as 1. A stable choice here means the start of eight consecutive correct choices. That start is only known seven observations later. Each direction and training seed has 992 switches.

| Destination | Seed | First correct, median / p95 | Stable, median / p95 | Stable by 8 | Stable by 16 | Correct at 32–125 |
|---|---:|---:|---:|---:|---:|---:|
| Breakout | 1 | 5 / 5 | 5 / 5 | 967 | 992 | 100% |
| Breakout | 2 | 5 / 5 | 5 / 6 | 948 | 992 | 100% |
| Discs | 1 | 4 / 5 | 4 / 5 | 992 | 992 | 100% |
| Discs | 2 | 4 / 4 | 4 / 4 | 992 | 992 | 100% |

![Correct choices and starts of eight consecutive correct choices by observation and direction](images/automatic.png)

The old path won on the first two observations of every switch. By observation 5 every switch into Discs was correct for the rest of that visit. On the return to Breakout, every choice was correct at observations 7 and 8. Then 69 of 1,984 returns briefly slipped back to Discs at observations 9–11. From observation 12 onward every choice in both directions was correct. All switches achieved an eight-choice run, the last of them confirmed by observation 19.

Across all eligible ticks the selector chose correctly **494,087 times out of 508,032 (97.26%)**. There were no ties. We excluded the first 31 frames of each stream, when no choice was available. All 12,032 eligible choices in initial visits were correct. The switched visits account for all 13,945 wrong choices.

## What happened to the forecasts?

Each row shows the percentage of correct choices and the percentage of targets hit at +16. The supplied path knows the current world immediately. Both forecasts still get the same observations.

| New frames | Breakout choice | Ball, auto | Ball, supplied | Discs choice | Food, auto | Food, supplied |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 0.00 | 0.00 | 0.05 | 0.00 | 0.03 | 0.28 |
| 4 | 4.54 | 0.62 | 7.54 | 95.82 | 27.12 | 28.02 |
| 8 | 100.00 | 20.96 | 20.96 | 100.00 | 28.45 | 28.45 |
| 16 | 100.00 | 65.08 | 65.08 | 100.00 | 30.92 | 30.92 |
| 24 | 100.00 | 85.44 | 85.44 | 100.00 | 30.52 | 30.52 |
| 32 | 100.00 | 85.57 | 85.57 | 100.00 | 30.44 | 30.44 |
| 64 | 100.00 | 84.11 | 84.11 | 100.00 | 31.20 | 31.20 |

At observation 4 in Breakout the supplied path scored 7.54% and automatic selection scored 0.62%. Food accuracy in Discs was already 27.12% with automatic selection and 28.02% with the supplied path. From observation 8 onward the selected paths match the supplied ones at all tested forecast origins. We did not probe forecast quality at observations 9–11. The rise in accuracy as the old world leaves the window is consistent with a cost from mixed history. Different probes also have different targets, so this comparison cannot isolate that effect.

### Regular starts, by training seed and recording

These are percentages at +16. Both methods gave identical results. The supplied path reproduced all 16 corresponding vm-00199 records, including the pixel errors at +8, +16 and +32. This comparison uses just the 240k checkpoint. The vm-00199 retention headline averaged three cycles.

| Target and seed | 1001 | 3001 | 3002 | 3003 | Mean |
|---|---:|---:|---:|---:|---:|
| Ball, seed 1 | 85.71 | 84.98 | 82.61 | 82.94 | 84.06 |
| Ball, seed 2 | 85.32 | 84.98 | 84.98 | 81.35 | 84.16 |
| Food, seed 1 | 27.93 | 27.93 | 31.25 | 31.45 | 29.64 |
| Food, seed 2 | 34.38 | 33.79 | 32.03 | 30.86 | 32.76 |

### Other horizons and detector checks

All values below use automatic selection. Misses at +16 count targets with no detection. Centre uses an alternate food position reader. Area is the mean of the median painted-to-true area ratios among detected food discs for each seed and recording. The dash marks an undefined mean. Seed 2 had no food detections at that horizon on recording 1001.

| New frames | Ball +8 | Ball +32 | Ball missed | Food +8 | Food +32 | Food missed | Centre +16 | Area +16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.00 | 0.00 | 100.00 | 0.00 | 0.05 | 98.59 | 0.03 | — |
| 4 | 0.77 | 0.26 | 98.10 | 66.41 | 4.71 | 8.47 | 26.61 | 0.98 |
| 8 | 25.70 | 11.98 | 31.09 | 72.83 | 4.59 | 4.49 | 28.55 | 0.98 |
| 16 | 72.92 | 38.44 | 10.38 | 72.48 | 4.89 | 3.68 | 30.80 | 0.99 |
| 24 | 92.09 | 61.89 | 9.81 | 72.43 | 4.66 | 4.18 | 30.65 | 0.99 |
| 32 | 91.74 | 61.44 | 9.70 | 72.08 | 4.56 | 4.36 | 30.54 | 0.99 |
| 64 | 91.59 | 62.20 | 10.50 | 73.27 | 4.61 | 3.64 | 30.86 | 0.99 |

At regular starts, always choosing the opposite half scored 0.00% on balls and 0.00% on food at +16. Across the seven probes the opposite half’s mean score never exceeded 0.03% on either target at +16. Even with the right mask, forecasting food at +32 remains difficult.

## Inference time

The [timing test](../dev/auto_mask_cost.py) measured a single +16 forecast with inputs and both models already on the RTX 3090. We warmed up each path, synchronized CUDA, alternated timing order and measured both methods on the same 500 inputs. These cover both seeds and the first switched visit in copies 0 and 1 of recording 1001.

| Method | Median | 95th percentile |
|---|---:|---:|
| Supplied world | 6.35 ms | 6.71 ms |
| Two eight-frame checks and one selected forecast | 13.86 ms | 14.63 ms |

Automatic selection took **2.18 times** the median latency. The measurements include the decision and exclude loading weights and uploading frames. All 500 single-stream choices agreed with the batched selector. This implementation keeps two dense masked copies resident and evaluates them sequentially. It makes no claim about sparse computation or optimal latency.

## What the selector sees

The two paths come from [vm-00199](../00199-routed-mask/README.md). Training assigned one fixed random half of the weights to Breakout (A) and the complementary half to Discs (B). The assignment covered the encoder, transformer and decoder. We loaded both effective checkpoints for each training seed at 240,000 ticks, after 120,000 ticks per world. Both stayed frozen.

After observing frame t, each path uses frames t−31 through t−8 to predict frames t−7 through t. Sum the squared differences from the eight real grayscale frames. Use the path with lower error, choosing A on a tie. The selector sees no labels, clock or switch signal. It makes its first choice on observation 32 and reconsiders on every subsequent tick. All choices were saved before scoring future forecasts.

The chosen path gets a **newer** window, the latest 24 observed frames ending at t. [Eight](../dev/latent_wm.py) encodes six four-frame clips and uses one transformer pass to predict each block of eight frames. It feeds its latent predictions back to reach +32. The path stays fixed for that forecast. Decoding uses deterministic `mode` with unrounded codes.

### Streams and scoring

- Each open recording (1001, 3001–3003) has 16 copies. For every regular start s we took frames s−63 through s+61 from each world. The worlds alternated in 125-frame visits, with Breakout first on even copies. Each world resumed where it paused. No history was reset at a switch. Recording 2001 stayed closed.
- Each seed saw the same 64 streams of 4,000 observations. Each stream had 31 switches. The repeated streams and overlapping histories make these counts descriptive. A single final checkpoint per seed, a single partition, fixed visit length and two visually distinct familiar worlds limit the result.
- At each probe we decoded both paths on exactly the same 24 frames, then looked up the saved choice. For observations 1 through 32 we excluded the initial visit. Each probe had 248 starts per world per recording. Observation 64 includes initial visits and matches the original 256 regular starts. Every +32 target stays within the current visit.
- The [object reader](../dev/wm_measures.py) scores a hit within two pixels. A missing detection counts as a miss. A ball absent from the real court is excluded. We average the percentages equally across training seeds and recordings.

## Video

`~/data/research/visual-motor-agent/exp_00200/videos/automatic.mp4` shows both directions at the first switch for copies 0 and 1 of recording 1001, seed 1. The top strip shows the actual 24-frame forecast input. The three panels show the real continuation, the supplied path and the selected path. Outlines mark true positions. Each four-second scene is a separate 32-frame forecast, with pauses at +16 and +32.

## Next

Test whether the same error signal can safely choose **which half learns**. Start from these trained weights and compare with a matched continuation that knows the world. Keep the replay window intact and log which world supplied each frame for evaluation only. Count how often a training window straddles a switch or goes to the wrong half, then measure both skills again. A 97% success rate at inference can still send thousands of updates to the wrong weights. Learning the initial specialization from scratch is a separate question.

## Reproduction

Use the vm-00199 archive including the mask, `info.json`, both effective 240k checkpoint files per seed and the original 240k scores. The recording fingerprints and regular target eligibility come from vm-00170 Mixed at 140k. The [Makefile](Makefile) defaults to the data folder for both inputs. Run from this experiment directory with the project's CUDA and CPU Python environments.

```sh
export OUT="$(mktemp -d)"
make test
make choices CARD=0
make cost CARD=0
make -j8 score THREADS=4
make tables
make check
make media
```

Use `PREVIOUS` and `MIXED` for local copies of those input archives. The [selector](../dev/auto_mask.py) runs on CUDA in batches of 128. The [forecast worker](../dev/auto_mask_forecast.py) scores on CPU in batches of 64. The [summary](../dev/auto_mask_eval.py) writes `decisions.json`. The [independent recount](../dev/auto_mask_recount.py) reads the raw errors and object detections. The [media script](../dev/auto_mask_media.py) checks the movie examples against the archived pixel errors at all three horizons.

The archive under `~/data/research/visual-motor-agent/exp_00200/` includes the raw choices, object readings and pixel errors for both paths and the selected forecasts, latency samples, source, manifests, logs and movie.
