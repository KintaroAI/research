# Task 00202 — Compress older history and keep recent clips detailed

Experiment vm-00188 asks whether older observations improve a forecast
when the transformer receives a compressed view of them beside six
detailed recent grids.

## Training and controls

Use the four-frame encoder, eight-frame prediction block, 4 × 4 grid
of 64 channels, six transformer layers and joint training of Eight in
[vm-00161](../00161-forecast-length/README.md) and
[vm-00171](../00171-court-length/README.md). Every training window has
64 observed frames and eight targets. The encoder produces one grid
per four consecutive frames. The transformer reads eight history grids
and predicts two future grids from blank positions in a single pass.

- **Pooled** averages the first five observed grids together and the
  next five together, preserving spatial position and channel. These
  two older grids each summarize 20 frames. The latest six grids,
  covering 24 frames, remain unchanged.
- **RecentOnly** gives the same two older positions zero content. Its
  six recent grids, attention mask, parameter count, initialization,
  reconstruction targets and sampled windows match Pooled.

Use `history_wm.py` with `--history pooled` or `--history recent`,
`--clip 4 --window 72 --block 8 --wide 1 --tokens 16 --joint 1`.
Both models reconstruct all 72 frames from the individual grids.
The transformer learns from code and forecast pixel error, with
detached code targets. The encoder and decoder learn from reconstruction
and forecast pixel error. Send gradients through both temporal averages
in Pooled. The control still learns to reconstruct older clips.

On each eight-frame forecast append the two predicted grids, keep
the latest 16 grids and recompute the two summaries. Do not read new
pixels. At the beginning of a life align the clips to the latest frame
and fill unavailable older grid positions with zeros. Retaining the
individual grids makes this a test of compression at the transformer's
input. The system still stores 64 frames of history in grid form.

Train each model on both worlds separately for 60,000 ticks per seed.
Use seeds 1 and 2 on the RTX 3090 and 4090 respectively. Save every
5k. Use the newest complete window and seven replay windows. Observe
grey images alone on `configs/W1_discs.json` with renewal every 500
ticks and `configs/W1_breakout.json` with the scripted paddle.
Compare with Eight at the same world exposure. The comparison to Eight
also changes the replay window, number of reconstruction targets,
transformer sequence length and cost.

## Reading set before training

Use 64 observations at each of the 256 regular starts on exams 1001
and 3001–3003. Keep the final exam closed. Read +8, +16, +32, +64
and +100. The primary comparison is Pooled minus RecentOnly at +32.
Check +16 as a secondary horizon and compare each against Eight. For each world,
measure food or ball position within two pixels. Count missing detections
as misses and exclude inactive or partly clipped balls.

Average the six saves from 35k through 60k per exam and seed. Require
an unrounded difference of at least three percentage points on both
seeds in the same three or more exams to call a lead. Reverse for a
deficit and otherwise call the comparison unresolved. Omit each paired
checkpoint in turn. Check the disc centre reading, poison and paddle
separately, missed detections, pixel RMSE, variation, the last
reconstruction held still and straight motion. Show checkpoint series,
endpoints, matched forecasts and costs.

Verify paired weights and inputs, access to older observations only
in Pooled forecasts, target isolation, gradients and the moving summary
boundaries on long rollouts. Recount scores independently and obtain
code and report review. Treat two seeds as exploratory. Store runs,
snapshots, scores and movies under
`~/data/research/visual-motor-agent/exp_00188/`.
