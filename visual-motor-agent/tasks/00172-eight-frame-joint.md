# Task 00172 — Swap the GPUs and train eight frames per grid

Approved 2026-12-15 for [vm-00158](../00158-eight-frame-joint/README.md).
The owner asked to swap GPUs as proposed in vm-00157 and use eight frames for the
joint model in place of four.

## Questions

1. Does the weak one-frame result on seed 1 recur on the other GPU?
2. Can the model encode the most recent 24 frames into three grids, predict one
   grid and decode all eight future frames together? How well does this continue?

## Runs

| Run | Frames per grid | Seed | Card | Earlier assignment for this seed |
|---|---:|---:|---|---|
| Swap_s1 | 1 | 1 | RTX 3090 | RTX 4090 |
| Eight_s1 | 8 | 1 | RTX 3090 | RTX 4090 |
| Swap_s2 | 1 | 2 | RTX 4090 | RTX 3090 |
| Eight_s2 | 8 | 2 | RTX 4090 | RTX 3090 |

Run all four concurrently, two per card. Use vm-00157's training code, joint
training, one transformer, 16 tokens per grid, 24 observed frames and 8 predicted
frames per pass. Keep the 32-frame window, batch of eight, wide position embeddings,
disc replacement every 500 ticks, 60,000 training ticks and saves every 5,000.
Check initial weights on the one-frame repeats and compare the input logs. Save
the raw data under `~/data/research/visual-motor-agent/exp_00158/`.

Reuse [vm-00157](../00157-one-frame-joint/README.md)'s Frame and
[vm-00156](../00156-video-prediction/README.md)'s Joint scores for one and four
frames on the original cards. There is no four-frame rerun or earlier eight-frame
run. Only the one-frame model is tested on both cards. Seed includes both starting
weights and the training world. A repeat also changes GPU sharing and can differ
through ordinary training variation.

## Reading set before training

Use the working exam (1001) and spares 3001–3003, verified by recording hash, with
256 starts each. Keep the final set closed. Give the model 64 real frames and score
16 unobserved frames, with the second block using its own first predicted grids.
Average the six checkpoints from 35k to 60k per seed and exam. The main score is
the share of food discs within two pixels at tick 8. Repeat at tick 16.

- Compare seed 2 minus seed 1 for each assignment of the one-frame model. A gap of
  at least three percentage points on at least three exams in the same direction
  on both assignments supports a recurring seed difference. Reversal on that
  rule would be consistent with a difference between cards. Otherwise leave the
  split unresolved. Show each seed's own change too. No causal claim from one
  run per seed and card.
- Compare Eight minus Swap on the same card for each seed. A lead requires at
  least three percentage points on both seeds on the same three or more exams.
  Reverse for a deficit, otherwise unresolved. Show Eight minus the old four-frame
  Joint as a descriptive comparison across assignments. Use unrounded differences.

Report the checkpoint series, centre rule, checkpoint omissions, painted area,
missing discs, disc sizes, turns and straight paths, poison, first-frame skill,
reconstructions, opposite trajectories with matching last frames and 16-tick
curves. For Eight, replay the last reconstructed eight frames as its initial
prediction control. Compare with holding the final reconstruction and extrapolating
visible movement. Record parameter count, throughput and peak tensor memory.
Recount with the project tools and render the same examples as vm-00157.
Put small report figures in Git and the video in the data folder.
