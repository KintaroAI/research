# Task 00174 — Training on two predicted blocks

The owner asked on 2026-12-15 to try feeding Four its own prediction during
training for 60k ticks, as proposed in [vm-00159](../00159-long-clips/README.md).
The question is whether this helps the second block without losing the first.
[Experiment vm-00160](../00160-two-blocks/README.md).

## Paired comparison

Use Four's architecture, initial weights, world with renew 500 and GPU per
seed from vm-00159. Use seeds 1 and 2, RTX 3090 and 4090 respectively. Run
two training methods per card at once. Save every 5k through 60k. In each
update sample the newest 40 frames and seven replay windows of 40. As before
the transformer uses six four-frame grids (24 frames) to predict two grids
(eight frames) in a single pass. Both methods use the same one transformer
twice. They use the same 40 real frames for reconstruction and the same
16 targets for code and pixel loss, averaged equally over both blocks.
The code targets are detached. Joint pixel gradients reach all three parts.

- Feed (`--two_blocks 1`) uses the last four observed grids followed by
  its two predictions to forecast frames 9–16. Backpropagate through both
  calls including the first predictions. No intermediate pixel feedback.
- Teacher (`--two_blocks 2`) is the matched control. It uses the last four
  observed grids followed by the two real grids for frames 1–8 for that
  second call in training only. This isolates the training context and its
  gradient path from simply doubling the number of forecast targets.

Compare also with the existing one-block Four runs in vm-00159 at 10k intervals.
These runs used 32-frame samples, different replay starts and GPU sharing,
and one forecast loss, so the comparison with them is descriptive.
No noise, refinement, new transformer, or change to inference.

## Reading set before training

Use the same four open exams as vm-00159 (1001 and 3001–3003), verified against
vm-00154. Keep the final exam closed. From each of the 256 regular starts in
an exam, use the latest 24 of 64 observed frames, then generate 16 without
more observations. Both methods use their predicted grids for block two.

- Primary comparison is Feed minus Teacher in food discs within two pixels
  at tick 16. Average the six 35k–60k checkpoints per seed and exam. A lead
  requires at least three percentage points on both seeds on the same three
  or more exams. Reverse for a deficit. Otherwise unresolved. Repeat at
  tick 8. Look for a lead at tick 16 and check for any cost at tick 8.
  Use unrounded differences, repeat with the centre reader and omit each
  paired checkpoint in turn.
- Show the series and the 60k endpoints. Include both methods and Four at
  shared checkpoints, first-frame skill, straight paths and turns, poison,
  size, missing discs, area, reconstruction, motion direction and the last
  reconstructed clip control. Show changes in pixel error by block and
  how often a disc correct at tick 8 is still correct at 16. Check for
  early loss of variation. Include cost per tick and peak memory.
- Check target isolation, gradients through the prediction, matching initial
  weights, replay and inputs. Use the project reader for a separate recount.
  Seek independent review of the code and report. Use the same four scenes
  from exam 3001 as vm-00159 for the video. Keep outputs and snapshots in
  `~/data/research/visual-motor-agent/exp_00160/` and report figures in Git.
