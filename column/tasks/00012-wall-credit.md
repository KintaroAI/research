# 00012 — Can delayed binary feedback allocate a scarce channel?

**Date** 2026-12-27

## Question

In [Column 20](../00020-wall-symbols/README.md) a sender given three bits sometimes
spent its entire channel on the irrelevant bit. Does a local competition among input
subsets, driven only by correctness of a downstream prediction, preserve useful
information and avoid dependencies on the wrong tile?

## Learners and signal budget

Use a 3×3 board with the cursor at the center. The left and right neighbors can block
a move. The top row and bottom center vary independently of the two walls. Use all
eight even-parity decorations in training and the other eight for frozen evaluation.
Each sweep crosses every decoration with all four wall pairs and both commands.
Use seeds 0 and 1 to shuffle each sweep independently, as in Column 20.

Give the sender left, right and top center as before. For a channel of two IDs use
three gates, each reading a different single coordinate. For four IDs use the three
possible pairs. Only the active gate learns and sends. Each gate has Column 20's
competitive prototypes, with IDs assigned by discovery order. No meanings are
assigned to IDs. Keep the receiver's separate majority decisions for restoring walls
and predicting movement. One ID arrives before the command. The simulator supplies
the receiver with clean targets after prediction.

- Let each gate run for one 64-episode sweep. Randomize their trial order per seed,
  independent of the example shuffle. The only feedback available to the sender
  is one bit per trial episode indicating whether the predicted move was correct.
  No command, target or receiver state crosses back. No test episodes supply feedback.
- After three sweeps, credit each gate with its sum of correct decisions. Commit
  to the largest sum for 13 further sweeps, with ties favoring the first gate tried.
  Reuse its learned prototypes. Stop feedback on commitment. Total budget per path
  is 1,024 messages, 192 return bits and 1,024 receiver updates.
- For a matched control compute every permutation of the three feedback streams
  before credit assignment. Include identity in the uniform permutation mean.
  Run each distinct selected gate once on the identical remaining examples. The
  permutation is independent of any testing and never changes a trial prediction.
- In the primary comparison clear receiver counts on each gate trial and once after
  selection, on a fixed clock independent of the chosen gate. For a separate stress
  test keep a single receiver continuously from episode 1. The receiver never gets
  the gate index. Use the unfiltered sender from Column 20 as reference.

## Decision and controls

Freeze after sweeps 4, 8 and 16. Score all 32 unseen boards with both commands.
Measure exact wall pairs, move accuracy, and how often a move prediction flips under
a message from an otherwise identical board with either the requested wall reversed
or only the other wall reversed. Also flip just the top input at the sender. Silence,
independent donor messages and masking both walls must yield 50% moves and 25%
exact pairs. Stop on a broken control, mutation, leakage or an exceeded bound.

For the primary claim require both seeds at sweep 16 to reach 48/64 moves and
32/64 exact pairs with two IDs and 64/64 on both measures with four IDs. Require
32/64 and 64/64 requested flips respectively, with zero other-wall and top-tile
flips. Require strictly better average move accuracy than uniform feedback
permutation at each capacity. Apply the same gate separately with the continuous
receiver. Report ties, failures and dependence on explicit resets. No tuning.
