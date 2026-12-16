# Task 00176 — Iterative refinement of one forecast block

[Experiment vm-00162](../00162-iterative-refinement/README.md) tests whether
the same transformer can improve its first draft by revisiting the same
future positions before advancing time.

## Training

Use the four-frame encoder, transformer, decoder and initialization of
[Four](../00159-long-clips/README.md). Match the eight-frame forecast
baseline from vm-00161. Each update uses the newest 32-frame window and
seven replay windows from the same online stream of 64 × 64 moving discs
with one disc up for replacement every 500 ticks. The first 24 frames
give six observed grids. The last eight supply two target grids.

Train for 60,000 ticks with two or four passes per block, each on seeds 1
and 2. Save every 5,000 ticks. A pass counts one transformer call.

1. The first call predicts changes from the last observed grid at two
   blank future positions, exactly as in the one-pass baseline.
2. On each additional call, keep the same observed grids, attention mask
   and time positions. Add the projected draft to the two blank future
   inputs using the same input projection as for observed grids. Add the
   transformer's output to the draft to obtain the next draft. All calls
   share the same weights. There is no noise or intermediate pixel input.
3. Reconstruct all 32 real frames once. Average the predicted code and
   pixel losses equally over all drafts against the same eight targets.
   Code matching trains only the transformer, with detached targets.
   Pixel error trains all three components. Backpropagate through the
   corrections and earlier drafts without detaching predictions.

At inference, advance by eight frames only after the selected number of
passes. Append the two resulting grids to history and keep the latest six.
Repeat without new observations. Evaluate earlier exits separately, at one
pass for both models and at two passes for the four-pass model. Each exit
uses the same pass count for every block in its rollout.

## Reading set before training

- Use the working exam (1001) and spares 3001–3003, with the same 256
  starts and latest 24 of 64 observed frames as vm-00161. Keep the final
  exam closed. Evaluate offsets 8, 16, 32, 64 and 100. Compare with both
  vm-00161 baselines, the eight-frame model and the direct 16-frame model.
- At ticks 8 and 16, compare each full-depth model with vm-00161's Eight
  on the share of food discs within two pixels, counting missing discs as
  misses. Average the six saves at 35k–60k per training seed and exam.
  A lead requires at least three percentage points on both seeds on the
  same three or more exams using unrounded scores. Reverse for a deficit.
  Otherwise the result is unresolved. Report each horizon separately,
  repeat with the centre reader and omit each paired save in turn.
- Show the 60k scores, longer rollouts and earlier exits separately.
  Check how pixel error, poison accuracy, missing discs and area change.
  Distinguish the effect of extra computation on a fixed trained model
  from differences between training runs. Include runtime and memory.
- Test the blank draft against the baseline, target isolation, the
  gradient through each correction, early exits and multi-block rollout.
  Verify initial weights and inputs, recount the scores with the project
  reader and seek independent code and report review. Keep checkpoints,
  readings, snapshots and video under
  `~/data/research/visual-motor-agent/exp_00162/`.
