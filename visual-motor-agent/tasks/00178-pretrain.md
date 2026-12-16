# Task 00178 — Learning to reconstruct before learning to forecast

[Experiment vm-00164](../00164-pretrain/README.md) asks whether a predictor
benefits from an encoder and decoder that can already reconstruct the
observed clips. It also tests whether the predictor needs those two
components to keep adapting once forecast training begins.

## Training

Use Eight from [vm-00161](../00161-forecast-length/README.md) as the
jointly trained reference. Keep its architecture, initialization, replay,
optimizers and renewing disc world. One disc comes up for replacement every
500 ticks. Each update uses the newest 32 real frames and seven replay
windows of the same length. The transformer takes six four-frame grids
and predicts two grids in a single pass. Run seeds 1 and 2 for 60,000
ticks per method and save every 5,000 ticks.

Through tick 10,000 inclusive, train only the encoder and decoder with
mean squared reconstruction error on all 32 frames. The first complete
window arrives at tick 32, giving 9,969 reconstruction updates. Record
prediction errors for the untouched transformer as diagnostics. Its
optimizer starts with empty state at tick 10,001.

- **Adapt** continues the encoder and decoder optimizer and starts normal
  joint training. The transformer learns from code and pixel errors.
  Reconstruction and forecast pixel errors train the encoder and decoder.
- **Freeze** keeps the encoder and decoder weights fixed from tick 10,000.
  The transformer learns from the same two forecast errors as Adapt. Pixel
  gradients pass through the fixed decoder into the predicted grids.

Both methods use detached code targets and exactly 50,000 forecast updates.
The Adapt versus Freeze comparison isolates continued adaptation after
reconstruction training. The comparison with Eight also changes how many
forecast updates fit into the same 60,000 ticks.

## Reading set before training

- Use all 256 regular starts from each open exam, seeds 1001 and
  3001–3003. Leave the final exam closed. Use the latest 24 of 64
  observations and then predict 100 frames from the model's own codes.
  Read offsets 8, 16, 32, 64 and 100.
- At +16 and +8 compare Adapt with Freeze and each with Eight on food
  discs found within two pixels. Missing discs count as misses. Average
  the six saves from 35k through 60k per training seed and exam. A lead
  requires an unrounded advantage of at least three percentage points
  on both seeds in the same three or more exams. Reverse for a deficit.
  Otherwise report an unresolved comparison. Repeat with centre readings
  and leave out each paired save in turn.
- Track early loss of variation with distinct rounded forecasts and their
  spread, especially at 5k, 10k and 15k. Show checkpoint series, 60k
  endpoints, longer forecasts, poison accuracy, missing discs, area, size,
  motion on straight and turning paths, pixel errors and training cost.
  Compare with straight motion and the repainted final observation.
- Verify initialization and inputs against Eight, unchanged predictor
  weights through 10k, the phase boundary, frozen weights thereafter and
  pixel gradients through the fixed decoder. Recount the measurements and
  seek independent readings of code and report. Keep checkpoints, scores,
  source snapshots and matched videos under
  `~/data/research/visual-motor-agent/exp_00164/`.
