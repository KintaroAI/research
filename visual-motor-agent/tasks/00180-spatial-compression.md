# Task 00180 — Spatial compression at a fixed latent and token count

[Experiment vm-00166](../00166-spatial-compression/README.md) asks how
the resolution of the encoder's grid affects an eight-frame forecast.
Use Eight from [vm-00161](../00161-forecast-length/README.md) as the
reference. Every grid represents four consecutive 64 × 64 frames using
1,024 values. The transformer always receives 16 tokens of 64 values.

## Model and controls

| Model | Encoder widths in order | Grid before rearrangement | Encoder parameters | Decoder parameters |
| --- | --- | --- | ---: | ---: |
| Coarse | 16, 32, 64, 128, 232 | 2 × 2 × 256 | 708,312 | 708,060 |
| Eight | 32, 64, 128, 256 | 4 × 4 × 64 | 707,104 | 707,044 |
| Fine | 48, 144, 256 | 8 × 8 × 16 | 708,048 | 708,036 |

Each encoder stage uses a stride-two 4 × 4 convolution followed by SiLU.
A 1 × 1 projection and tanh produce the latent grid. Coarse uses a fixed
pixel shuffle to spread each cell's 256 channels over four neighboring
positions. Fine uses pixel unshuffle to group each 2 × 2 neighborhood
into one 64-channel position. Both give 4 × 4 × 64 to the same transformer.
Apply the inverse permutation before decoding and mirror the convolution
stages with transposed convolutions. No interpolation is involved.

Initialize the complete Eight model from each training seed, then replace
only its encoder and decoder. This matches the predictor weights at
initialization. Each new encoder and decoder differs in parameter count
from Eight by less than 0.18%. Stage count, receptive field, channel
widths, computation and how values are grouped also change. Interpret
the result as a comparison of these encoder and decoder designs.

## Training and reading set before training

Train both new models for 60,000 ticks, on seeds 1 and 2. Save every
5,000 ticks. Use Eight's disc stream with one disc up for replacement
every 500 ticks. Sample the newest 32-frame window and seven replay
windows. Keep the joint image and detached-target code losses. Predict
two future grids in one pass from the six observed grids. Use the model's
own grids for all subsequent blocks without new observations.

- Use the latest 24 of 64 observations at each of the same 256 starts
  in exams 1001 and 3001–3003. Leave the final exam closed. Score
  offsets 8, 16, 32, 64 and 100.
- Compare Coarse and Fine separately with Eight at ticks 8 and 16.
  Include Fine versus Coarse as a secondary comparison.
  Measure food positions within two pixels, counting missed detections
  as misses. Average 35k–60k at 5k intervals separately per seed and
  exam. A lead requires at least three percentage points on both seeds
  on the same three or more exams using unrounded scores. Reverse for
  a deficit. Otherwise report an unresolved comparison. Repeat with
  the centre reader and omit one paired save at a time.
- Show the series, 60k endpoints, long rollouts, pixel errors, poison,
  missing discs, area, size, straight paths and turns, signed progress
  and the repainted last frame. Check early variation, runtime and
  memory. Verify the permutations, initialization and gradient routes.
  Recount with the project reader and seek independent code and report
  review. Keep run sources, data, weights and video under
  `~/data/research/visual-motor-agent/exp_00166/`.
