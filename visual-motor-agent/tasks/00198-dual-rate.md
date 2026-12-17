# Task 00198 — Two predictors at different rates

Experiment vm-00184 asks whether a forecast of the next 16 frames helps
a second transformer predict them four frames at a time. Both transformers
read and write the same latent representation. They share one video
encoder and one decoder.

## Training and controls

Keep the four-frame encoder, joint training and 4 × 4 grid of 64 channels
from Eight in [vm-00161](../00161-forecast-length/README.md) and
[vm-00171](../00171-court-length/README.md). Split the six transformer
layers equally between two predictors. Both use 16 tokens per grid,
width 192 and four heads. They have separate weights and temporal
positions. The extra input and output projections and position parameters
change the total parameter count slightly.

Start from 24 observed frames. The slow predictor estimates four future
grids in one call. The fast predictor estimates one grid at a time for
four steps. Each step adds a predicted change to the most recent grid
and appends the resulting grid to the six-grid history, dropping the
oldest. Both predictors start from the same history. Only fast outputs
advance the shared history.

- **Guide** adds the matching slow grid, projected by the fast predictor's
  ordinary input projection, to the blank future position at each step.
- **Parallel** leaves that position blank. It learns both forecasts with
  the same supervision, parameter count, initial weights and replay draws.
  The slow branch can still affect the shared encoder and decoder in
  training.

Use `dual_rate_wm.py` with `--dual guide` or `--dual parallel`,
`--clip 4 --window 28 --block 4 --wide 1 --tokens 16 --joint 1`.
The fast predictor takes 24 frames and predicts four. Each training
window spans 40 frames. Reconstruct all 40 real frames once. For each
branch supervise all 16 future frames and four codes. Average the two
branches equally for each loss. Real target codes are detached in the
forecast loss. Both transformers learn from code and pixel error.
The encoder and decoder learn from reconstruction and forecast pixel
error. Keep gradients through the fast feedback and Guide's slow inputs.

Train each model on both worlds separately for 60,000 ticks per seed.
Use seeds 1 and 2 on the RTX 3090 and 4090 respectively, with saves
every 5k. Use the newest complete window and seven replay windows.
Use `configs/W1_discs.json` with renewal every 500 ticks and
`configs/W1_breakout.json` with the scripted paddle. Only grey images
reach the models. Use the two existing Eight references at matched world
exposure. The primary comparison isolates the guidance path. Comparison
to Eight also changes depth, training horizon, feedback and compute.

## Reading set before training

Read the fast forecast. Every 16 ticks, predict another four slow grids
from the current six fast grids. No future observations enter the rollout.
Use the latest 24 of 64 frames at all 256 regular starts on exams 1001
and 3001–3003. Keep the final exam closed. Measure +8, +16, +32, +64
and +100, with no extra pass chosen after seeing results.

The primary comparison is Guide minus Parallel at +32. Check +16 as a
secondary horizon and compare each against Eight. For each world, read food
or ball position within two pixels. Count missing detections as misses
and exclude inactive or partly clipped balls. Average 35k through 60k
at 5k intervals per exam and seed. Require at least three percentage
points on both seeds in the same three or more exams without rounding.
Reverse for a deficit and otherwise call the comparison unresolved.
Drop each paired checkpoint in turn. Check the disc centre reading,
poison and paddle separately, missed detections, pixel RMSE, forecast
variation, the last reconstruction held still and straight motion.
Show checkpoint series, endpoints, matched forecasts and costs.

Verify paired initial weights, training inputs, isolated targets,
gradients across both paths, time alignment and rollout beyond one slow
forecast. Recount scores independently and obtain code and report review.
Two seeds are exploratory. Store runs, snapshots, scores and movies under
`~/data/research/visual-motor-agent/exp_00184/`.
