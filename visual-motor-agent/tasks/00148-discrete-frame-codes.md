# Task 00148: Discrete Frame Codes (experiment vm-00135)

**Date:** 2026-11-29
**Status:** Complete (2026-11-29), pending tag `exp/vm-00135` (the owner's word of 2026-11-29: "lets do descreete codes then"): in the court a code rounded to a few levels is a clear gain (the ball held half as long again and more, more valid frames than the token model's, a long dream that serves with hardly a stray ball); in the disc world it dreams as well as vm-00134's code and more cleanly (the discs held as often, the next frame worse, some of the pace lost), and far better than the control without the painted frame in the predictor's loss. One seed an arm: a look.

## Context

vm-00134 (task 00147): a transformer that sees only a CNN's frame codes is level with the transformer on patches at the next frame and dreams longer and at the true pace. It is not exact. In the court fewer of its frames are exactly valid (the paddle's pixels) and its long dreams make balls where none is served; in the disc world its dreamed discs fade (the bright pixels of a frame fall from 690 to 575 in 32 dreamed ticks, the world 695).

Its code is 64 numbers a cell, any value between −1 and 1, and the predictor's next code is a regression: where the future is uncertain the predicted code is a mean of codes, and a dream that feeds on its own codes can drift to codes the hand was never taught to paint.

Asked how the Dreamer we ported predicts, I said its state holds a sampled code of 32 picks among 32 classes each, so that its dream rolls dice in the state and stays sharp, and that a discrete code is what the "discrete codes" item of vm-00134's next steps would add to ours. The owner: "lets do descreete codes then".

## The change (`dev/latent_wm.py`, `--levels L`; 0: the code as it was)

- **The code.** Every number of the code is rounded to one of L levels, evenly spaced from −1 to 1 (L = 8: −1, −.71, −.43, ..., 1; L = 2: every number is a bit). The rounding passes the gradient straight through, so the eye learns as before (finite scalar quantization, Mentzer et al. 2023). The hand paints from the rounded code. Eye and hand still learn from the painting error alone.
- **The predictor** reads the rounded codes and gives, for every number of every cell of the next frame, the chances of its L levels. Its error is the cross-entropy against the level the eye gives the next real frame (no gradient into the eye), as the token model's bins are learnt. No painted frame is in its loss any more (vm-00134's second term: a rounded code passes no gradient, and the token model has no such term either).
- **At birth** the predictor says "the level this number has now" (a learned weight on the present level, 3 at the start), as vm-00134's started from "no change".
- **The dream.** Every number takes its most probable level (`mode`: the reference, as `pair` is the token model's), so a dreamed code is always one the hand knows. Or the dream rolls dice (`draw`, `draw0.7`: each number's level drawn by its chances raised to 1 / temperature): a look at whether dice in the code serve the court's ball better than vm-00125's dice in the pixels did.

Mine: the kind of discrete code (levels of each number; Dreamer's classes without an order and a codebook were the other ways), the two numbers of levels, the dice.

## What is run

Seed 1, 60,000 ticks, the two watched worlds, 16 tokens a frame (a token a cell), everything else as vm-00134's AB16 and AD16.

| Arm | World | Levels of a number |
|---|---|---|
| QB8, QD8 | the court, the discs | 8 |
| QB2, QD2 | the court, the discs | 2 |

**Beside them, from their files:** vm-00134's AB16 and AD16 (the code not rounded) and vm-00120's OB and OD of seed 1 (the one transformer on patches).

## How it is seen

`wm_measures.py` through the adapter `latent_wm.Latent`, as in vm-00134:

- the exam (the working set; the final set stays unopened), the regular part and the course, with `mode`;
- the life's own world after its end, 64 starts;
- 32 long dreams of 200 ticks (the free part) with `mode` and with dice: the court's balls served and stray, and in the disc world whether the dream keeps its stuff (for AD16 too, scored into this experiment's folder).

In the life: the painting error, the cross-entropy, the share of the next code's numbers whose most probable level is wrong, and the share that change their level from one frame to the next.

## Readings, set before the results

One seed an arm: a look. Two runs of one seed differ by up to 2 ticks of the ball's horizon, .025 of next-frame skill and .06 of the food held at tick 8 (vm-00122): a difference of that size says nothing.

1. Does the eye still paint as well through a rounded code?
2. The next frame: skill beside the unrounded code's.
3. Is the dream exact? Valid frames (the court: by zone), the bright pixels of the disc world's dream by dreamed tick, the things held at ticks 8 and 16.
4. Does it keep what the code bought in vm-00134: the pace, the ball's horizon, the dream above copy?
5. The long dream: balls served and stray, with `mode` and with dice.

**What I expect** (written before any life ran):

- **Painting:** a little worse with 8 levels, clearly worse with 2.
- **The next frame:** next-frame skill a little under the unrounded code's (a sharp guess pays more in squared error than a blur does), by less than .05 with 8 levels; the things held at the first ticks as often.
- **Exactness, with `mode`:** the dreamed discs no longer fade (the bright pixels at tick 32 within 5% of the world's), and the food is held at tick 8 more often than AD16's .271; in the court the paddle's rows have a real frame's count in at least .95 of the frames at tick 8 (AB16 .863).
- **The pace:** a little under the unrounded code's (the poison's way gone by tick 8 between the token model's .663 and AD16's .812), since a rounded code has less room for where a thing is between two pixels.
- **The long dream with `mode`:** no ball served (as the token model with `pair`: each number's most probable level is "no ball"), and under 10 balls where none is served (AB16: 56). **With dice:** balls served, and stray ones too; I am not sure which wins.
- **2 levels against 8:** 8 better at the next frame; 2 at least as exact in the dream.

## A control (added 2026-11-29, when the four lives were scored; mine)

The rounded lives differ from AB16 and AD16 in two things: the code is rounded, and the predictor's loss is the code's alone (vm-00134's second term, the frame painted from the predicted code held against the real one, is gone). To tell the two apart:

| Arm | World | The code | The predictor's loss |
|---|---|---|---|
| QB0, QD0 | the court, the discs | not rounded (as AB16, AD16) | the code's squared error alone (`--pix 0`) |

**What I expect** (written before either ran): about as AB16 and AD16. The rounding, not the loss, is what holds the court's ball longer and keeps the frames valid; without the painted frame in its loss the unrounded code may hold the small ball a little less, since the ball is a small part of the code's squared error.

## Results (2026-11-29)

Four lives of 60k ticks (seed 1) and, added, two control lives; beside them vm-00134's AB16 and AD16 and vm-00120's OB and OD. The README has the tables and the pictures.

- **1. Does the eye still paint as well through a rounded code?** With 8 levels yes (2.6 grey levels a pixel in the disc world against the unrounded code's 2.5); with 2 levels twice as coarsely there (5.5); in the court all under 1.
- **2. The next frame.** The court: kept (skill .781 and .798 against .783). New discs: lower (.446 and .400 against .529).
- **3. Is the dream exact?** The court: yes. Valid frames at tick 8 .820 and .918 against .648 (patches .723); the ball held at tick 16 in .599 and .698 of the dreams against .409. The discs: cleaner, not longer. The bright pixels at tick 32 are 634 and 665 against 575 (the world 695); the food held at tick 8 in .268 and .291 against .271.
- **4. What the code bought.** The court keeps it all (the ball held in most dreams for 18 and 22 ticks against 12; the ball's way by tick 8 .984 and .994). The disc world loses pace (the poison's way by tick 8 .714 and .678 against .812).
- **5. The long dream.** With `mode`: 12 balls served with 8 levels and 5 with 2 (the world 12), 2 and 1 where none is served (AB16 56), a ball at tick 200 in .844 and .625 of the dreams. With dice at .7: 11 and 16 served, a ball at tick 200 in .875 and .844. The discs' long dream stays a clean world that loses things (554 and 562 bright pixels at tick 200 of the world's 693); the unrounded code's falls apart.
- **The control:** in the court about as AB16 (the ball held in most dreams for 14 ticks, valid frames at tick 8 .617), as expected: the gain is the rounding's. In the disc world as AD16 at the next frame (.526) and far worse in the dream (the food at tick 8 in .186 of the dreams, the poison in .170, the poison's way by tick 8 .576, 405 bright pixels at tick 32): not as expected. The painted frame in the loss holds the unrounded code's discs, and the rounded code holds them without it.
- **My expectations:** right for the painting, the paddle's rows, the pace in the disc world, few stray balls with `mode`, dice that serve, 2 levels as exact as 8; wrong for the control in the disc world, for `mode` (it serves), for next-frame skill (lost on new discs by more than .05, not lost in the court), for the food at tick 8 (not held more often), for the fading with 8 levels (still more than 5% under the world's at tick 32) and for 8 levels against 2 at the court's next frame.
- **Found in the logs:** the court life with 2 levels stood still from tick 2,000 to tick 14,000 (no number of its code changed its level; its painting and its picture were the mean frame), was under copy by tick 17,000 and still ended ahead of the others.
- **Corrected 2026-11-29, after the reviews run with vm-00136** (the README has the corrected text): the poison is held a little less often by the rounded code than by AD16, the food as often (I had written "the discs are held as often"); the control in the court is as AB16 for the ball and the next frame and has fewer valid frames late in the dream; with 2 levels the court's long dream with `mode` serves fewer balls than with 8; the served balls' columns were one too low; the disc pictures are one dream of many; and the run-to-run yardstick was the token model's (for this model the food held at tick 8 differs by up to .08 between two runs of one life: vm-00136, section 7).
- **Found on the way:** vm-00134's README counted any bright pixel of the ball's zone as a ball in the long dream; corrected there (a ball at tick 200 in .406 of AB16's dreams, not .688).

## Verification

- A rounded code lies on its levels; the painting error's gradient still reaches the eye.
- No later frame reaches an earlier prediction; at birth the most probable next code is the present one.
- The eye takes nothing of the predictor's error; a step changes all three parts.
- A dream with `mode` is the same twice and all its codes lie on the levels; with dice the same dice give the same dream.
- A checkpoint of vm-00134 dreams as it did (the unrounded path is unchanged).
- A short life runs, keeps its files, and is scored through the adapter with both decodings.
- The whole dev suite.
- Done: `tests/test_latent_wm.py` (17), the whole dev suite 2,265 passed, 34 skipped; 84 checks on the six lives' files (`exp_00135/scratch/vm135_check.py`), none failed; vm-00134's checkpoints dream and score exactly as before under the new code (three lives, the dream and the three losses equal).
