# Task 00173 — Four and eight frames per grid over 240k ticks

Approved 2026-12-15 for [vm-00159](../00159-long-clips/README.md). The owner
asked how both joint models handle 240,000 ticks of training.

## Runs

Run Four and Eight on seeds 1 and 2, four fresh runs. Pair both models on the
same card for each seed, RTX 3090 for seed 1 and RTX 4090 for seed 2. This keeps
the assignments of vm-00158's Eight. Use the unchanged latent_wm.py model and
train from initialization. The existing weights omit the optimizer, world and
replay state needed to continue training exactly.

Use the same 64 × 64 moving discs with one disc replaced every 500 ticks, batch
of eight 32-frame windows, 16 tokens per grid, wide embeddings, one transformer,
joint pixel training, no noise. The models see 24 frames and predict eight in a
single pass, two grids for Four or one for Eight. Save every 10k through 240k.
Match initial weights and input checks against the earlier 60k runs. Keep logs,
weights, per-disc measurements, source snapshots and video under
`~/data/research/visual-motor-agent/exp_00159/`.

## Reading set before training

Score every saved 10k checkpoint on the 256 regular starts on each of the
working exam (1001) and spares 3001–3003. Verify the recordings against vm-00154.
Keep the final exam closed. From 64 real frames predict 16 without seeing the
future, using the predicted grids for the second block.

- Primary comparison is Eight minus Four on the fraction of food discs within
  two pixels at tick 8. Average the six checkpoints at 190k through 240k per
  seed and exam. A lead requires at least three percentage points on both
  seeds on the same three or more exams. Reverse for a deficit. All other
  comparisons are unresolved. Repeat at tick 16.
- To measure learning over time, use the same rule within each model for the
  last quarter against the first (10k–60k) and the third (130k–180k). Show
  the series and compare 60k with 240k in these runs directly. A small change
  over a quarter does not by itself establish a plateau.
- Check the centre rule, leave out each checkpoint in turn, and show poison,
  area, missing discs, food size, straight paths and turns, first-frame skill,
  direction, reconstruction and the last-clip control. Check for the early
  loss of variation seen in vm-00158. Include training costs and compare
  examples from the same four scenes on exam 3001 in a video. Use the
  project reader to recount the results and ask for independent review.
