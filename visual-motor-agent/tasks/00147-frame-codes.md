# Task 00147: A Transformer on Frame Codes (experiment vm-00134)

**Date:** 2026-11-29
**Status:** Complete (2026-11-29), pending tag `exp/vm-00134` (the owner's word of 2026-11-28: "yes lets do this"): with a token a cell of the code the transformer on codes is level with the one on patches at the next frame and dreams longer (the court's ball held longer, things at their true pace, long dreams that serve balls); it is not exact (in the court fewer valid frames, in the disc world the dreamed discs fade); one token a frame works only in the court. One seed an arm: a look.

## Context

The owner, 2026-11-28, after I described DreamerV3 (a CNN is only its eye; its state is a compact code that the dream carries forward without painting a frame): "can we use CNN to create "description of one frame" - 4000 numbers. And then accumulate these frames and use it to train transformer? So transformer sees these numbers only and predicts next frame - so transformer works only with these abstract numbers".

It is the Dreamer family with a transformer in place of the recurrent network (TransDreamer, IRIS, TWM, STORM), and it is where this project began (vm-00001 to vm-00009: a CNN encoder, one vector a frame, a transformer). Two things from those experiments stand:

- **The encoder must not be trained by the predictor.** Matching predicted to encoded codes with gradients into the encoder collapsed it (vm-00002). Here the CNN is trained by painting the frame back, and by nothing else.
- **One vector for the whole frame loses small things** unless something keeps their place (the cursor then; the court's ball is 4 pixels of 4,096). The code here keeps a grid.

And one tension: the owner has put the universal model first, and a CNN is made for images. This is a look at what a state of abstract numbers buys, in PyTorch, beside the model; it changes nothing in the C++/CUDA model.

**Why now** (vm-00133): a dream of the token model passes on pixels. Its discs go too slowly, and in the life that is made up with news the dream does not have. A code can carry what a pixel cannot (where a disc is between two pixels, how fast it goes), and the dream never leaves the code.

## The model (`dev/latent_wm.py`, new; PyTorch)

- **The eye and the hand:** a CNN of 4 layers takes the 64 × 64 frame to a grid of 4 × 4 cells with C numbers each (C = 64: 1,024 numbers a frame, each between −1 and 1); a mirrored CNN paints the frame back. Both learn from the painting error alone.
- **The predictor:** a causal transformer over the codes of the last frames (a window of 32 ticks). It never sees a pixel. It predicts the change of the code from one frame to the next; its target is the next real frame's code (no gradient into the CNN), and besides the frame that the hand paints from the predicted code is held against the real one (the gradient goes to the predictor only).
  - **One token a frame** (the owner's words: the frame's whole description is one input), or
  - **16 tokens a frame** (a token a cell of the grid, mine: the place of a thing stays in the token's place; a frame's tokens see each other and all earlier frames, and all of the next frame is predicted at once).
- **The dream:** from the codes of the last 31 real frames the predictor goes on by itself, code after code; frames are painted only to be looked at.
- **The life,** as the others: one world, one life, a step of learning after every tick on the newest window and 7 windows drawn from all the life so far (real frames are kept, not codes: the eye changes).

## What is run

Seed 1, 60,000 ticks, the two watched worlds (`configs/W1_discs.json`, `configs/W1_breakout.json`).

| Arm | World | Tokens a frame |
|---|---|---|
| AD1, AB1 | the discs, the court | 1 |
| AD16, AB16 | the discs, the court | 16 |

**Beside them, from their files:** vm-00120's OD and OB of seed 1 (the one transformer on patches, 8 ticks of 87 tokens, 2.17M parameters) and that experiment's floors.

## How it is seen

`wm_measures.py` takes a model through three calls (`reset`, `observe`, `dream`); an adapter for this model gives them (`latent_wm.Latent`), and `wm_measures.score(..., model=)` writes the same files as for the token model, so `compare` sets the two side by side:

- on the exam (16 other worlds, seed 1001: the working set; the final set stays unopened): next-frame skill, the dream curve and its horizon, the things held by dreamed tick, the course (the way gone);
- on the life's own world after its end (`home64`).

In the life: the picture of every frame before the model learns from it (the predictor's next code, painted), as the other lives' `pred_err`.

## Readings, set before the results

One seed an arm: a look.

1. Does a transformer that sees only codes predict the next frame, and how well beside the one on patches?
2. Its dream: are the things held longer, and do they keep their pace?
3. One token a frame against 16.
4. The small things: the court's ball, the disc world's dots.

**What I expect** (written before any life ran):

- **It works:** both arms learn both worlds; next-frame skill in the range of the token model's (court .759, discs' own world about .69 at 60,000 ticks, vm-00120 and vm-00122).
- **The dream keeps its pace better than the token model's,** because the code is not rounded to pixels: the way gone nearer 1. Whether things are held longer I am less sure of: a code that drifts is painted as a smeared thing, where the token model's sharp decoding keeps a thing a thing.
- **16 tokens a frame do better than 1** on the small things and on new discs (the exam), since a cell's content stays in its place; 1 token a frame may lose the court's ball.
- **The court's serve will blur:** the predictor's target is one code, and where the world rolls dice (the serve's column) the mean of the possible codes is no frame. The token model's bins do not have that fault.
- **New discs (the exam) are harder for this model than its own:** the eye has seen only its life's discs.

## Two more disc lives (added 2026-11-29, when AD1 and AB1 were scored; mine)

AB1 (the court, one token a frame) dreams as expected: its things keep their pace (the ball goes 1.00 of the true way by dreamed tick 8, the token model's .924) and its dream beats copy for 29 ticks against 23, though it holds the small ball less often. AD1 (the discs, one token a frame) does not: its picture stalls near 13.6 (copy 16.7) and its dreamed discs go at about .6 of the true speed.

My reading: the code of a frame is 1,024 numbers and enters the predictor through one linear map to 192. In the court two things are to be kept; in the disc world four discs and eight dots, and where a disc is cannot be read off a grid code by one linear map. With 16 tokens a frame nothing is squeezed (64 numbers into 192).

| Arm | What is changed |
|---|---|
| AD1s | the code has 12 numbers a cell: 192 numbers a frame, as wide as the predictor, so nothing is lost where the code enters |
| AD1w | the predictor twice as wide (384), the code as it was |

**What I expect** (written before either had a row): AD1s follows the disc world much better than AD1 (the picture well under 13) at the price of a blurrier painting, in which the dots may go; AD1w gains less than AD1s and than AD16.

## Results (2026-11-29)

Six lives of 60k ticks (seed 1) and vm-00120's OD and OB of seed 1 beside them; the README has the tables and the pictures.

- **1. Does a transformer that sees only codes predict the next frame?** With a token a cell, as well as the one on patches in the court (skill .783 against .775) and better on new discs (.529 against .355); on the lives' own worlds a little behind (.723 against .743, .623 against .656).
- **2. Its dream.** Longer in the court: above copy for 32 ticks against 23, the ball held in most dreams for 12 ticks against 9, at their pace (the ball .975 of its way by tick 8 against .924); long dreams serve 17 balls (the world 12). About level in the disc world (the food held at tick 4 in .695 against .676, at tick 8 in .271 against .324; the poison better paced).
- **3. One token a frame against 16.** One token works in the court (next-frame skill .676, the ball lost sooner) and poorly in the disc world: next-frame skill .293 and the food held at dreamed tick 4 in .164 of the dreams; with a code of 192 numbers .276 and .133, with a predictor twice as wide .235 and .123.
- **4. The small things.** With 16 tokens the court's ball is held longer than by the token model; in the court fewer frames are exactly valid (.648 against .723 at tick 8: the paddle's rows, not the ball's zone). The disc world's dots are gone from both models' dreams within the first ticks (the README's picture; not counted), and the code model's dreamed discs fade (the bright pixels of a frame from 690 to 575 in 32 dreamed ticks, the world 695; the token model's grow to 802).
- **My expectations:** right for 16 tokens against 1, for the pace in the court and for new discs against its own; wrong for the serve (it does not stay a blur), for one token a frame in the disc world (it learns it poorly) and for the two added lives (no better).
- **Not an equal budget:** 4,114,689 parameters against 2,166,178, a window of 32 frames against 8.
- **Changed from the plan:** `wm_measures.py compare` pairs seeds and needs two, so the lives are set side by side by `latent_wm.py beside`. Two disc lives with one token a frame were added (AD1s, AD1w; the section above). vm-00120's two lives were scored again on their own worlds with 64 starts (their summaries there held the course only) and OB's long dreams for the count of balls, into this experiment's folder.

## Verification

- A later frame changes no earlier prediction (both kinds of tokens).
- A dream leaves what the model carries untouched; the same dream twice is the same.
- A short life runs, keeps its files, and is scored through the adapter with the measures' own code.
- The whole dev suite.
- Done: `tests/test_latent_wm.py` (7), the whole dev suite 2,255 passed, 34 skipped; 55 checks on the six lives' files (`exp_00134/scratch/vm134_check.py`), none failed.
