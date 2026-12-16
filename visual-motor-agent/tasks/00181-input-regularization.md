# Task 00181 — Perturbing the observed latent inputs

[Experiment vm-00167](../00167-input-regularization/README.md) asks whether
training with missing or imperfect observed codes helps prediction on clean
histories. A separate test asks how much the trained models lose when their
observations are perturbed at evaluation.

## Training

Match the Eight model from [vm-00161](../00161-forecast-length/README.md).
Keep the same initial weights, six observed four-frame grids, two future
grids, 16 tokens per grid and one transformer call per eight predicted
frames. Each observed grid has 16 spatial positions of 64 values each.
Change only the input to the predictor during training.

- **Mask** independently zeroes a whole vector with probability 1/16
  at each observed time and spatial position in each sample. This masks
  six of the 96 observed tokens per window in expectation. Leave the
  remaining values at their original scale.
- **Jitter** adds independent zero-mean Gaussian noise with standard
  deviation 0.05 to each observed value, without clipping.

Use the perturbed history for both the transformer's input tokens and the
last grid from which it predicts changes. Reconstruct all 32 real frames
from the original codes. Keep the detached target codes and the eight
future image targets clean. Use the same joint gradients as Eight.

Run both methods on training seeds 1 and 2 for 60,000 ticks, saving every
5,000. Each update uses the latest window and seven replay samples from
the 64 × 64 moving-disc stream with one disc up for replacement every
500 ticks.

## Reading set before training

- For the main evaluation give all three models clean inputs and use
  their own predictions for future blocks. Forecast 100 ticks from the
  latest 24 of 64 observations at the 256 regular starts in each of
  exams 1001 and 3001–3003. Keep the final exam closed.
- Compare each new model with Eight on food positions within two pixels
  of truth at +8 and +16. Count missing detections as misses. Average
  the six checkpoints at 35k–60k separately per seed and exam. Require
  at least three percentage points of improvement on both seeds on the
  same three or more exams using unrounded scores. Reverse for a deficit.
  Otherwise report an unresolved comparison. Repeat with centre readings
  and leave out each paired save in turn.
- Show the series and 60k endpoints, longer offsets +32, +64 and +100,
  pixel errors, poison, missing discs, area, size and motion by trajectory.
  Check for early loss of variation and report training cost.

## Paired input probe

Using only the 60k weights, evaluate each model on clean, masked and
jittered histories at the same starts on all four exams. Generate one
fixed set of masks and one of Gaussian offsets per exam, shared across
all models and training seeds. Apply each perturbation once to the six
initial grids. Carry the surviving observations into the next context as
supplied. Never perturb the predicted grids or draw again during rollout.

At +8 and +16 use the project reader for food positions and calculate
pixel RMSE in grey levels, pooling squared errors before taking the root.
Report the change from each model's clean result and compare these
changes with Eight. A smaller loss under perturbation can coexist with
worse clean accuracy. Treat these paired changes as descriptive.

Verify target isolation, perturbation distributions, matched weights
and the clean evaluation path. Recount the results and seek independent
review of code and report. Keep outputs, source snapshots and video under
`~/data/research/visual-motor-agent/exp_00167/`.
