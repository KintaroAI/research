# Task 00200 — Mask observed tokens in the shared forecast model

[vm-00186](../00186-shared-mask/README.md) asks whether the training
mask that helped on each world separately also helps a single model
trained on both worlds. Compare clean position forecasts in each world.

## Matched lives

Use the [vm-00170](00184-two-worlds.md) Mixed schedule on seeds 1 and 2.
Advance the scripted Breakout court first, then the renewing disc world,
alternating for 240,000 ticks. Each world advances 120,000 times. Both
produce 64 × 64 grey frames. Keep one encoder, predictor, decoder and
pair of AdamW optimizers. The model only watches and gets no world label.
Keep separate replay and image streams. In the active world, use the
latest 32-frame window and seven replay windows from that world.

- **Shared** uses the [Mask training rule](00181-input-regularization.md).
  Independently zero each of 96 observed spatial tokens with probability
  1/16 for the predictor and its residual input. Reconstruction and targets
  remain clean. Encode four frames per grid and predict eight jointly
  from the last 24 frames. Use a single pass with no masking at inference.
- **Mixed** uses the existing vm-00170 alternating runs without masking.
- **Mask** uses the first 120k ticks of the separate masked models from
  vm-00180 for the corresponding world and seed. Their parameters are independent.

Keep Eight's architecture, update and loss weights in all three methods.
Save every 10k. Compare Shared with Mixed first, then Shared with Mask.
The first comparison holds total updates fixed. The second holds exposure
to each tested world fixed. Shared has twice as many world ticks in total.
Check matching initial weights, input streams and replay draws for the
alternating models and match per-world exposure to the separate controls.

## Reading set before training

Compare global ticks 140k, 160k, 180k, 200k, 220k and 240k against the
corresponding 70k through 120k per world. Report the endpoint separately.
Use the same four open recordings per world as vm-00170, seeds 1001 and
3001–3003, each with 256 regular starts. Keep the final exam closed.
Use the last 24 frames of the 64-frame observation and continuously
forecast 100 ticks from predicted grids. Score food discs and fully
visible active balls within two pixels at +8, +16, +32, +64 and +100.
Count missing detections as misses. Also report poison, paddle, missing
detections and pixel RMSE. Repeat the disc comparison with the centre reader.

The primary comparison is +16 with +8 and +32 as additional checks. In each world
average the six paired saves for each seed and exam. Require at least
three percentage points on both seeds on the same three or more exams
for a lead. Reverse for a deficit, otherwise unresolved. Repeat leaving
out each paired save. Claim a shared masking benefit across worlds only
if Shared leads Mixed on both worlds at +16. Keep the two worlds separate
even when they disagree. These are two-seed exploratory results.

Store checkpoints, source, logs, raw scores and matched movies in
`exp_00186`. Recount the decisions, verify initialization and exposures,
and obtain independent code and report reviews before sharing findings.
