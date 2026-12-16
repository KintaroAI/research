# Task 00177 — A second decoder for changes between successive frames

[Experiment vm-00163](../00163-second-decoder/README.md) asks whether
learning to decode temporal changes from the same grids improves the
ordinary image forecast. The comparison is between two training targets
for an independent second decoder of identical size and initialization.

## Training

Use Eight from [vm-00161](../00161-forecast-length/README.md) as the
one-decoder reference. Initialize its encoder, decoder and transformer
first. Add another equally sized image decoder with independent weights.
Both decoders see the same grids. The transformer reads six observed
four-frame grids and predicts two future grids in one pass from blanks.

Use only the 32 real frames of each sample. For a pixel intensity
`x[t]` normalized to [0, 1], choose the second decoder's target as follows.

- **Change** uses `(1 + x[t] - x[t-1]) / 2`. The signed difference
  spans −1 to +1. The scaling fits both extremes into the decoder's
  sigmoid output range [0, 1] and maps no change to 0.5.
- **Repeat** uses `x[t]`. This control measures what a second image
  reconstruction and prediction loss can add by themselves.

Keep the original image reconstruction on all 32 frames and add 0.5
times the second decoder's mean squared error on frames 2–32. Both
methods skip frame 1 for the second decoder because its predecessor
lies outside the sample. For predicted grids use all eight targets,
including the difference between the last observation and the first
future frame for Change. Again weight the auxiliary mean squared error
by 0.5 in addition to the original image loss. The same nominal weights
can give different gradient magnitudes because the targets differ.

Code matching uses detached future targets and updates the transformer.
Prediction errors from both decoders reach their own weights, the shared
transformer and the encoder of the observed history. During evaluation
only the original decoder supplies frames. Subsequent blocks use the
predicted grids, with no additional observations or auxiliary output.

Use the same renewing disc stream, replay sampling, optimizer and seeds
as Eight. One disc comes up for replacement every 500 ticks. Each update
uses the latest window and seven replay windows. Train both models on
seeds 1 and 2 for 60,000 ticks, saving every 5,000.

## Reading set before training

- Evaluate the same 256 regular starts on each of exams 1001 and
  3001–3003. Keep the final exam closed. Use the latest 24 of 64
  observations to forecast 100 frames. Read offsets 8, 16, 32, 64 and 100.
- Compare Change with Repeat and each with Eight at ticks 8 and 16.
  Average food accuracy within two pixels over the six saves at 35k–60k
  separately per seed and exam. Missing discs count as misses. A lead
  requires an unrounded improvement of at least three percentage points
  on both seeds on the same three or more exams. Reverse for a deficit.
  Otherwise report an unresolved comparison. Repeat with centre readings
  and omit one paired save at a time.
- Show the 60k endpoint, longer rollouts, pixel error, poison positions,
  area, missing discs and training cost. Check for early loss of variation.
  Confirm the matched initialization, target indexing, gradient routes and
  independence of the inference path from the additional decoder.
  Recount the results and seek independent review of the code and report.
  Keep recordings, checkpoints, measurements, snapshots and video under
  `~/data/research/visual-motor-agent/exp_00163/`.
