# Task 00179 — Gradually increasing the forecast horizon

[vm-00165](../00165-progressive/README.md) tests whether learning the first
eight frames before training on predicted feedback improves the second
eight. Start from the same randomly initialized eight-frame joint model as
vm-00161. Draw the newest window and seven replay windows on each tick of
the renewing disc stream. Use seeds 1 and 2, 120k ticks and 10k saves.

- **Ramp** uses a 32-frame sample for its first 60k ticks. In the next
  60k, increase the frequency of two-block updates linearly from zero to
  one. At ramp tick j, the cumulative count should reach the integer part
  of j(j+1)/(2 × 60000). This gives 30k two-block updates and avoids an
  extra random stream. Continue with two blocks at every tick thereafter
  if training is extended.
- **Always** uses 40-frame samples and two blocks from the beginning,
  as Feed did in vm-00160. Each such update observes six four-frame grids
  and predicts two grids. It then appends the predicted grids to the
  last four observed grids and predicts the next two. The losses average
  both blocks equally. Backpropagate through the intermediate forecasts.
- **Single** reuses the first 120k ticks of vm-00159 Four, rescored with
  the current CPU reader. This is a historical one-block reference. The
  different window lengths change when training starts and which frames
  each sampled replay starts on. The comparison tests a schedule at equal
  elapsed world ticks. The number of prediction targets and compute differ.

Save resumable training state at 60k and 120k including the world, replay
frames and draws, both optimizers, RNG and tick. Test interruption across
the schedule transition against uninterrupted CPU training and check the
actual draws. Retain the small evaluation checkpoints separately.

Use the 256 regular starts from each open exam 1001 and 3001–3003, the
last 24 observed frames, the project's two-pixel food position reader and
forecasts to +8, +16, +32, +64 and +100. The final exam stays closed.
Primary test is Ramp minus Always at +16 with +8 as a cost check. Compare
each against Single as well. Average 70k through 120k at 10k intervals
per exam and seed. Require at least three percentage points on both seeds
on the same three or more exams, reversed for a deficit, else unresolved.
Check the centre reader and paired leave-one-save-out results. Show
checkpoint series, position and pixel readings, missing discs, motion,
runtime and matched scenes. Request independent review and recount before
reporting. Archive data and sources under exp_00165.
