# vm-00185 · What does memory add during a gap?

**Complete, pending tag · 2026-12-16.** Source pending · [Task 00199](../tasks/00199-memory-roll.md) · [Makefile](Makefile) · [Evaluation](../dev/memory_roll.py)

**The Breakout model relies heavily on its recurrent state.** After 32 missing frames and eight more forecast frames, continuing with the state intact put **30.4%** of balls within two pixels. Resetting it once at the start of the gap reduced accuracy to **0.7%**. The advantage was 31.38 percentage points on seed 1 and 28.01 on seed 2. It cleared the planned rule and survived all six checkpoint omissions.

**The same comparison on Discs was unresolved at +40.** The model located 1.89% of food discs with the state and 1.08% after the reset. At +16, keeping the state helped both seeds, averaging 27.64% versus 18.37%. At +40 the intact model itself scored below 3%, which limits what the three-point rule can distinguish.

![Position accuracy after gaps of different lengths on Discs and Breakout](images/memory.png)

**There are two separate effects on the court.** Even with the state intact, substituting flagged missing grids for predictions reduced ball accuracy from 30.4% to 1.1% at +40. The paddle remained visible enough to score 71.1% with missing grids, compared with 74.2% when predicting. Pixel error over the whole scene can obscure this difference for a small moving ball.

**The reset already has a large effect at the first forecast.** At +8, before any gap, ball accuracy fell from 80.30% to 0.28% after the reset. The latest 24 real frames were still available. This shows that the trained model depends on its recurrent input even for short forecasts. It leaves open how much useful information that state carries from *before* those 24 frames.

For perspective, the [earlier model without a recurrent grid](../00178-court-memory/README.md) reached 39.8% on the ball at +40 using its own predicted grids. The current intervention isolates the effect of a reset within Carry. It does not establish a benefit from adding a recurrent grid to a different model.

## Method

We use the same trained recurrent model in all four conditions. The original gap experiments on [Discs](../00168-persistent-tokens/README.md) and [Breakout](../00178-court-memory/README.md) compared models with different training schedules and input paths. Here the intervention happens at inference, with identical weights and starting observations.

Each forecast starts from 64 observed frames. The recurrent grid holds a summary and the transformer has direct access to the six most recent grids, representing 24 frames. Right after the last observation, either keep the recurrent grid or set it to zero once. The most recent six grids stay intact. Then choose what to feed back for the gap.

| Condition | State at gap onset | Input during gap |
|---|---|---|
| Roll | Keep | Predicted grids |
| ResetRoll | Zero once | Predicted grids |
| Missing | Keep | Zeros marked missing |
| ResetMissing | Zero once | Zeros marked missing |

The recurrent unit keeps updating in every condition. Roll advances in eight-frame blocks, feeding back two predicted grids at a time. Missing advances through flagged zero grids. No new real frames arrive. After the gap, the model predicts another eight frames. We score the last of these, so 0, 8, 16, 32 and 64 missing frames correspond to +8, +16, +24, +40 and +72 ticks from the last observation. The +8 check must match across input choices with the same initial state.

The primary comparison is Roll against ResetRoll at +40. Any advantage measures the value of the state as it stood at the start of the gap. ResetRoll can rebuild state from recent information. Clearing the state can itself put the model in an unfamiliar condition. Comparing Roll with Missing changes both the recurrent inputs and the direct transformer history. That comparison alone cannot establish how much the state adds.

Use all 256 regular starts on each of the four open recordings, 1001 and 3001–3003. Score both food discs and active balls fully inside the frame, counting missed detections as misses. Position accuracy means within two pixels of the true position. Give each recording, seed and checkpoint equal weight. On both seeds we use 70k through 120k every 10k. A lead requires at least three percentage points in the same direction on both seeds on the same three or more recordings. We repeat the decision with each paired checkpoint omitted. The held-out final exam stays closed.

The tables show accuracy, missed detections, performance on the other target and pixel measurements in 8-bit grey levels. Each paired row subtracts the second condition from the first in percentage points. Stable counts how many single-checkpoint omissions preserve the decision. The 64-frame gap exceeds the longest missing interval seen during training.

## Discs

### Food position (%)

| Condition | +8 | +16 | +24 | +40 | +72 |
|---|---|---|---|---|---|
| Roll | 70.08 | 27.64 | 9.97 | 1.89 | 0.53 |
| ResetRoll | 50.71 | 18.37 | 6.26 | 1.08 | 0.32 |
| Missing | 70.08 | 21.29 | 3.40 | 0.00 | 0.00 |
| ResetMissing | 50.71 | 8.26 | 0.70 | 0.00 | 0.00 |

### Missed detections (%)

| Condition | +8 | +16 | +24 | +40 | +72 |
|---|---|---|---|---|---|
| Roll | 0.20 | 4.03 | 17.74 | 48.22 | 62.34 |
| ResetRoll | 0.56 | 11.77 | 35.05 | 66.15 | 76.12 |
| Missing | 0.20 | 11.57 | 67.27 | 99.84 | 99.99 |
| ResetMissing | 0.56 | 56.65 | 95.93 | 100.00 | 100.00 |

### Poison (%)

| Condition | +8 | +16 | +24 | +40 | +72 |
|---|---|---|---|---|---|
| Roll | 80.45 | 43.66 | 22.18 | 5.33 | 1.39 |
| ResetRoll | 70.41 | 35.38 | 15.49 | 3.69 | 1.12 |
| Missing | 80.45 | 38.93 | 13.22 | 0.07 | 0.00 |
| ResetMissing | 70.41 | 17.19 | 2.98 | 0.00 | 0.00 |

### Pixel RMSE

| Condition | +8 | +16 | +24 | +40 | +72 |
|---|---|---|---|---|---|
| Roll | 15.40 | 22.36 | 28.81 | 35.00 | 36.42 |
| ResetRoll | 19.70 | 24.22 | 29.50 | 33.75 | 34.49 |
| Missing | 15.40 | 21.86 | 26.33 | 28.47 | 28.57 |
| ResetMissing | 19.70 | 24.92 | 27.65 | 28.45 | 28.47 |

### Mean intensity

| Condition | +8 | +16 | +24 | +40 | +72 |
|---|---|---|---|---|---|
| Roll | 33.91 | 33.79 | 33.66 | 33.38 | 32.99 |
| ResetRoll | 32.59 | 31.87 | 31.13 | 30.24 | 29.75 |
| Missing | 33.91 | 34.07 | 34.12 | 34.20 | 33.77 |
| ResetMissing | 32.59 | 33.86 | 34.24 | 34.32 | 34.13 |

### Paired differences in percentage points

| Contrast | Seed 1 | Seed 2 | Decision | Stable |
|---|---|---|---|---|
| Roll vs ResetRoll, +8 | +5.80 | +32.93 | ahead | 6/6 |
| Roll vs ResetRoll, +16 | +5.18 | +13.36 | ahead | 6/6 |
| Roll vs ResetRoll, +24 | +2.46 | +4.97 | unresolved | 6/6 |
| Roll vs ResetRoll, +40 | +0.46 | +1.16 | unresolved | 6/6 |
| Roll vs ResetRoll, +72 | +0.16 | +0.26 | unresolved | 6/6 |
| Roll vs Missing, +8 | +0.00 | +0.00 | unresolved | 6/6 |
| Roll vs Missing, +16 | +6.46 | +6.23 | ahead | 6/6 |
| Roll vs Missing, +24 | +7.23 | +5.92 | ahead | 6/6 |
| Roll vs Missing, +40 | +1.83 | +1.94 | unresolved | 6/6 |
| Roll vs Missing, +72 | +0.56 | +0.50 | unresolved | 6/6 |
| Missing vs ResetMissing, +8 | +5.80 | +32.93 | ahead | 6/6 |
| Missing vs ResetMissing, +16 | +4.16 | +21.90 | ahead | 6/6 |
| Missing vs ResetMissing, +24 | +1.49 | +3.92 | unresolved | 6/6 |
| Missing vs ResetMissing, +40 | +0.00 | +0.00 | unresolved | 6/6 |
| Missing vs ResetMissing, +72 | +0.00 | +0.00 | unresolved | 6/6 |
| ResetRoll vs ResetMissing, +8 | +0.00 | +0.00 | unresolved | 6/6 |
| ResetRoll vs ResetMissing, +16 | +5.44 | +14.77 | ahead | 6/6 |
| ResetRoll vs ResetMissing, +24 | +6.26 | +4.87 | ahead | 6/6 |
| ResetRoll vs ResetMissing, +40 | +1.37 | +0.79 | unresolved | 6/6 |
| ResetRoll vs ResetMissing, +72 | +0.40 | +0.24 | unresolved | 6/6 |

### Position at +40 (%)

| Condition | Seed | 70k | 80k | 90k | 100k | 110k | 120k |
|---|---|---|---|---|---|---|---|
| Roll | 1 | 2.00 | 1.86 | 1.46 | 1.76 | 1.71 | 2.20 |
| Roll | 2 | 1.12 | 2.20 | 1.71 | 2.34 | 2.15 | 2.15 |
| ResetRoll | 1 | 0.98 | 1.22 | 1.27 | 1.56 | 1.81 | 1.37 |
| ResetRoll | 2 | 0.88 | 0.54 | 0.73 | 0.88 | 0.68 | 1.03 |
| Missing | 1 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Missing | 2 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| ResetMissing | 1 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| ResetMissing | 2 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |


## Breakout

### Ball position (%)

| Condition | +8 | +16 | +24 | +40 | +72 |
|---|---|---|---|---|---|
| Roll | 80.30 | 70.89 | 53.64 | 30.37 | 9.56 |
| ResetRoll | 0.28 | 0.22 | 0.60 | 0.68 | 0.44 |
| Missing | 80.30 | 29.61 | 9.77 | 1.08 | 0.07 |
| ResetMissing | 0.28 | 0.01 | 0.00 | 0.00 | 0.06 |

### Missed detections (%)

| Condition | +8 | +16 | +24 | +40 | +72 |
|---|---|---|---|---|---|
| Roll | 17.63 | 16.49 | 18.96 | 22.26 | 41.27 |
| ResetRoll | 92.15 | 94.47 | 88.25 | 89.00 | 90.51 |
| Missing | 17.63 | 64.98 | 84.07 | 94.78 | 97.32 |
| ResetMissing | 92.15 | 99.60 | 100.00 | 100.00 | 99.10 |

### Paddle (%)

| Condition | +8 | +16 | +24 | +40 | +72 |
|---|---|---|---|---|---|
| Roll | 99.19 | 96.10 | 92.03 | 74.20 | 40.62 |
| ResetRoll | 32.53 | 24.20 | 16.86 | 12.46 | 9.24 |
| Missing | 99.19 | 95.45 | 91.24 | 71.09 | 13.95 |
| ResetMissing | 32.53 | 2.52 | 1.33 | 0.00 | 4.92 |

### Pixel RMSE

| Condition | +8 | +16 | +24 | +40 | +72 |
|---|---|---|---|---|---|
| Roll | 6.17 | 7.85 | 9.21 | 11.39 | 14.70 |
| ResetRoll | 14.02 | 15.08 | 17.30 | 18.82 | 20.08 |
| Missing | 6.17 | 7.68 | 8.47 | 10.16 | 14.25 |
| ResetMissing | 14.02 | 14.78 | 14.71 | 14.68 | 15.20 |

### Mean intensity

| Condition | +8 | +16 | +24 | +40 | +72 |
|---|---|---|---|---|---|
| Roll | 27.66 | 27.66 | 27.66 | 27.66 | 27.66 |
| ResetRoll | 27.32 | 27.23 | 27.16 | 27.28 | 27.54 |
| Missing | 27.66 | 27.69 | 27.70 | 27.70 | 27.68 |
| ResetMissing | 27.32 | 27.69 | 27.66 | 27.63 | 27.66 |

### Paired differences in percentage points

| Contrast | Seed 1 | Seed 2 | Decision | Stable |
|---|---|---|---|---|
| Roll vs ResetRoll, +8 | +75.24 | +84.79 | ahead | 6/6 |
| Roll vs ResetRoll, +16 | +67.51 | +73.83 | ahead | 6/6 |
| Roll vs ResetRoll, +24 | +52.49 | +53.60 | ahead | 6/6 |
| Roll vs ResetRoll, +40 | +31.38 | +28.01 | ahead | 6/6 |
| Roll vs ResetRoll, +72 | +10.35 | +7.89 | ahead | 6/6 |
| Roll vs Missing, +8 | +0.00 | +0.00 | unresolved | 6/6 |
| Roll vs Missing, +16 | +36.11 | +46.45 | ahead | 6/6 |
| Roll vs Missing, +24 | +43.95 | +43.79 | ahead | 6/6 |
| Roll vs Missing, +40 | +30.71 | +27.88 | ahead | 6/6 |
| Roll vs Missing, +72 | +10.68 | +8.28 | ahead | 6/6 |
| Missing vs ResetMissing, +8 | +75.24 | +84.79 | ahead | 6/6 |
| Missing vs ResetMissing, +16 | +31.53 | +27.67 | ahead | 6/6 |
| Missing vs ResetMissing, +24 | +9.09 | +10.46 | ahead | 6/6 |
| Missing vs ResetMissing, +40 | +0.97 | +1.19 | unresolved | 6/6 |
| Missing vs ResetMissing, +72 | +0.05 | -0.02 | unresolved | 6/6 |
| ResetRoll vs ResetMissing, +8 | +0.00 | +0.00 | unresolved | 6/6 |
| ResetRoll vs ResetMissing, +16 | +0.13 | +0.30 | unresolved | 6/6 |
| ResetRoll vs ResetMissing, +24 | +0.55 | +0.65 | unresolved | 6/6 |
| ResetRoll vs ResetMissing, +40 | +0.30 | +1.06 | unresolved | 6/6 |
| ResetRoll vs ResetMissing, +72 | +0.38 | +0.38 | unresolved | 6/6 |

### Position at +40 (%)

| Condition | Seed | 70k | 80k | 90k | 100k | 110k | 120k |
|---|---|---|---|---|---|---|---|
| Roll | 1 | 24.89 | 13.79 | 34.49 | 43.10 | 43.83 | 29.97 |
| Roll | 2 | 35.28 | 30.27 | 18.17 | 48.86 | 18.41 | 23.43 |
| ResetRoll | 1 | 0.10 | 0.10 | 0.30 | 0.30 | 0.50 | 0.50 |
| ResetRoll | 2 | 0.51 | 1.81 | 0.81 | 1.00 | 0.91 | 1.30 |
| Missing | 1 | 1.00 | 0.80 | 0.80 | 0.80 | 1.30 | 1.10 |
| Missing | 2 | 0.80 | 0.40 | 0.60 | 2.73 | 0.60 | 2.01 |
| ResetMissing | 1 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| ResetMissing | 2 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |


## Verification

The frozen forecasts use 24 distinct checkpoint files, two worlds, two training seeds, six saves and four open recordings. The 96 resulting records each hold all four conditions and all five gap lengths. The retained-state Missing readings matched the original archives for distances, detections and per-frame squared pixel errors. The two choices of input agreed exactly at zero gap for both starting states.

An initial check with six CPU threads found an image-error discrepancy in one of 1,280 frame readings in the first recording for each seed-1 model. We retained those partial outputs separately and repeated the full evaluation with the original eight CPU threads. No weights or decision thresholds changed. Use the Makefile thread count for exact comparisons of rounded pixels.

The checker verifies checkpoint hashes, rereads the recorded distances with the project reader and checks paired differences and all six omissions. A second calculation counts hits directly from the saved distances, excluding unavailable targets. The movie generator checks each displayed example against the saved squared errors at every scored offset.

## Next

Test how much forecast accuracy comes from the more distant observations by rebuilding the initial recurrent state from the latest 24 real frames, then comparing with the full 64-frame history on the same weights. Both states would have seen the same most recent clips. The zero reset here also removes the state’s representation of those recent observations.

## Reproduction

Use an absolute, fresh `OUT` and keep the original `exp_00168` and `exp_00178` archives under `DATA`. No new training is needed.

```sh
export OUT="$HOME/data/research/visual-motor-agent/recheck_00185"
make test
make -j4 score
make tables
make check
make media
```

The [summary script](../dev/memory_roll_report.py) produces tables, a chart and a movie. The original run stores results under `~/data/research/visual-motor-agent/exp_00185/`. Each world has its own folder, `discs` or `court`, with raw records, `summary.npz`, `decisions.json` and `tables.md`. The movie at `videos/memory.mp4` compares continuous prediction with and without the initial reset on two histories per world from exam 3001. It shows the last 24 of the 64 observations before the 72-frame forecast. The colored outlines indicate true positions.
