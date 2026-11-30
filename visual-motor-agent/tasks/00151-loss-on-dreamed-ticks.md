# Task 00151: A Loss on Dreamed Ticks (experiment vm-00138)

**Date:** 2026-11-29
**Status:** Running (the owner's word of 2026-11-29: "yes please, that sounds good for #1 and #2 and queue #3 after it")

## Context

Step 3 of the three steps the owner took on 2026-11-29 (task 00150 has the first two). My words for it then: "In the code model, put the loss on dreamed ticks 2 to 8 as well, with the gradient passed back through the dream, two runs an arm."

What vm-00137 found (existing weights, seed 1):

- A dreamed disc is not lost, it is misplaced. Every model's food disc is off its heading by .30 to .39 px a tick and goes .78 to .94 of its true way; a ruler through the last two frames is off by .08.
- The code keeps the place: a ruler through two frames painted back from the code is off by .04 to .06 px a tick. The predictor does not use it: its first dreamed tick from a wholly real history is already .24 to .49 px to the side.
- In the dream every tick adds more than the one before (the eighth .55 to .80 px).
- A longer history does not help.
- Training on its own dreamed steps (vm-00121's self-forcing on patches) is the one thing that moved the exam's course.

My reading: the predictor learns from the next frame alone, and there a third of a pixel costs almost nothing. Eight dreamed ticks later the same error is eight times as large. If the loss sees those ticks, and its gradient reaches back to the first of them, the first tick is asked for the precision the dream needs.

## The change (`dev/latent_wm.py`, `--ahead K`; 0: as before)

vm-00134's model with the unrounded code (AD16: 16 tokens a frame, the code error and the picture error on the next frame). With `--ahead K`:

- In every window of a learning step the last K frames are also predicted as a dream. The first of them is the usual prediction from real frames. Each further one is predicted from the real frames before and the predictor's own predicted codes of the dreamed frames so far, as the exam's dream does it.
- **The loss of dreamed ticks 2 to K:** the dreamed code against the eye's code of the real frame (no gradient into the eye), and the frame the hand paints from the dreamed code against the real frame (gradient to the predictor only), the mean over those ticks; with the weight `--ahead_w` (1) beside the usual loss, the picture error weighed by `--pix` as there.
- **The gradient passes back through the dream:** a dreamed code that is fed in again carries its gradient to the tick that made it.
- **`--ahead_cut 1` (mine, the control):** the dreamed codes are fed in again without their gradient. The predictor still learns on its own dreamed codes, but an error at tick 8 no longer reaches the tick that began it.
- The eye and the hand learn from the painting error alone, as before. The dream at the exam is unchanged.

**How the dream is made cheaply.** A frame's tokens see only earlier frames and their own, so what the predictor computed for the real frames does not change when a dreamed frame is added. `Predictor.more` computes only the new frame's 16 tokens against the keys and values kept from the usual pass (`forward(..., keep=)`); 7 more frames cost a fraction of one pass. A test holds it to the plain way (every dreamed frame from a whole new pass), in the values and in the gradients.

**Refused when a life starts:** `--ahead` with `--levels` (a pick of levels passes no gradient; a rounded code would need its own way), `--ahead 1` (nothing is dreamed), `--ahead` of the window or more, `--ahead_cut` without `--ahead`.

## What is run

Seed 1, 60,000 ticks, the disc world (`configs/W1_discs.json`), 16 tokens a frame, K = 8, everything else as vm-00134's AD16.

| Arm | The loss on dreamed ticks 2 to 8 | Runs |
|---|---|---|
| FD8, YFD8 | with the gradient through the dream (what was agreed) | 2 |
| CD8, YCD8 | the dreamed codes fed in without their gradient (mine: the control) | 2 |

**Why the control.** The universal model's dream passes through a decoding of pixels, which carries no gradient. If the gain needs the gradient through the dream, bringing it home to the universal model needs a way to pass one; if the control gains as much, training on dreamed steps is enough, and the universal model has that already (self-forcing).

**Beside them, from their files:** vm-00134's AD16 and its second run YAD16 (vm-00136), and for the patches vm-00120's OD and vm-00121's SD3.

## How it is seen

`wm_measures.py` through `latent_wm.Latent`, on the RTX 4090, the dream with `mode`:
- the exam's working set: the regular part, the course, the drift part and its warm-ups (vm-00137), the long dreams;
- the life's own world after its end on 64 starts: the regular part, the course, the drift part;
- `latent_wm.py place` (what the code keeps);
- the life's log: the two errors of the dreamed ticks beside the usual ones.

## Readings, set before the results

Two runs an arm; two runs of one life differ by up to .058 of the food's heading error, .033 of its pace, .119 of the share held on its course, .014 of next-frame skill (vm-00136, vm-00137). The two runs of AD16: the food's heading off by .354 and .321 px a tick on the exam (.366 and .354 on its own discs), its pace .879 and .877, the first dreamed tick .257 and .235 px to the side, held on its course at tick 8 in .364 and .483.

- **A gain:** the food's heading error under .26 px a tick on the exam in both runs (the better run of AD16 less the largest difference between two runs).
- **A clear success:** under .18 (halfway to the ruler through two frames, .078), with the pace at .93 or more.
- **Guards:** next-frame skill on new discs not under .515 (AD16: .529 and .541); a disc still found at tick 8 in .93 or more of the dreams; the dreamed discs not fading faster (bright pixels at dreamed tick 32: AD16 575 and 594, the world 695).
- **Home against the exam:** if the heading gets finer on the life's own discs and not on the exam, the next thing is variety in the watched world.
- **The control against the arm:** if both gain alike, the gradient through the dream is not what does it.

**My expectations (written 2026-11-29, before any life):**
- FD8: a gain at the edge on the exam (the food's heading .22 to .26 px a tick), more at home (about .20); the pace up to .93 or more; the first dreamed tick finer (about .20 px to the side).
- The far ticks' squared error favours a blur where the course is not known, so I expect the dreamed discs to fade faster than AD16's (fewer bright pixels at tick 32), and next-frame skill to pay a little.
- CD8, the control: about half of FD8's gain.
- Speed: a life at 15 ticks a second or more with two on a card (AD16 ran at 22 to 33).

## What follows

If it gains: the same in the court as a guard (the ball's 12 ticks must stay), K 16, and how to bring it home to the universal model. If it gains at home only: variety in the watched world. If it does not gain: what the far ticks' loss did instead (blur, a slower dream), and whether a loss that does not reward a blur is needed.
