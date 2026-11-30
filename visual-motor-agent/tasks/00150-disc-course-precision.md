# Task 00150: Where a Dreamed Disc Goes Wrong (experiment vm-00137)

**Date:** 2026-11-29
**Status:** Complete, tagged `exp/vm-00137` (2026-11-29; the owner's word of 2026-11-29: "yes please, that sounds good for #1 and #2 and queue #3 after it"): a dreamed disc is not lost but misplaced (every model off its heading by .30 to .39 px a tick, a ruler through the last two frames by .08); the code keeps the place to .03 px and the predictor does not use it; the error is there at the first dreamed tick and grows; a longer history does not help; new discs cost pace and the heading is the dream's own; the pixel numbers are not a quieter yardstick than the share held (two runs of one life differ by up to .058 of the heading's error). Existing weights, seed 1, no new life.

## Context

The owner, 2026-11-29: "lets think - can you estimate what we need to do (concentrate our effort) in the first plast with our research to move forward?"

My estimate was one thing: the precision of motion in the dream. Since vm-00119 nothing has moved the disc world's dream: one transformer, self-forcing, a life of 200k ticks, frame codes, rounding and the picture error all leave a food disc held for 5 or 6 dreamed ticks, where a ruler laid through the last two frames holds it for 10. (Not exact, found by a review of vm-00138 on 2026-11-29: one transformer in place of four had lengthened it, vm-00120; by seed and run the food is held for 3 to 7 ticks, and with dreamed steps seed 1 holds it for 7, the only one of vm-00121's six seeds to gain on the exam.)

Before answering I read the score files we already have (the course part, a reader in whole pixels; one seed; in no report yet). At dreamed tick 8 a food disc on a straight course is still in the dream in .94 to 1.00 of the dreams of every model; it is in the wrong place, about 1.5 px behind and about 2.4 px to the side:

| Model (seed 1, the exam, tick 8, the food) | Still in the dream | Behind, px | To the side, px |
|---|---|---|---|
| patches, 60k (vm-00120's OD) | .997 | 1.5 | 2.5 |
| patches, 200k (vm-00122's OD) | .997 | 1.3 | 2.4 |
| codes (AD16; run again) | .95; .97 | 1.6; 1.6 | 2.4; 2.1 |
| rounded codes (QD8) | .97 | 1.7 | 2.4 |
| rounded, with the picture error (XD8h) | .94 | 1.3 | 2.3 |

The sideways error grows by about a third of a pixel a tick. My reading, untested: training on the next frame alone never asks for the precision a dream of 8 ticks needs.

I proposed three steps and the owner took them:

1. **Change the yardstick.** Pixels behind and to the side beside "held within 2 px": the 2 px line sits where the error is, so the share held flips with noise.
2. **A probe on existing weights, no new life.** Can a disc's place and speed be read from the code, or from the patch tokens, to a tenth of a pixel? This separates "the eye loses it" from "the predictor does not use it".
3. **One experiment** (queued after this task; its own plan, task 00151): in the code model the loss on dreamed ticks 2 to 8 as well, the gradient passed back through the dream, two runs an arm.

This task is steps 1 and 2. No life is run.

## What is built

**A finer reader (`wm_measures.locate_fine`; the disc world only).** The reader of task 00132 places a thing to the whole pixel. The finer one starts from that place and tries the disc drawn, as the world draws it, at centres a fraction of a pixel away (within 1 px in steps of .25, then within .3 px of the best in steps of .05); the place is where the same gain is largest (the middle of those places if several are equal). A disc's own radius is used; nothing of the model. It must read a real frame's disc to a few hundredths of a pixel (a test), and a disc drawn a known fraction of a pixel off within a tenth.

**A new part of the measures, `drift` (`score --parts drift`; any model, through its dream alone).** On the regular starts, for every thing that keeps the course of the last two real frames (as the course part: no turn, no push, not standing), the finer reader's shift of the dreamed thing from the true one at dreamed ticks 1 to 16, kept by stretch (`step_<N>_<decode>_<set>_drift.npz`). From them, per kind of thing:
- by dreamed tick: how many are on course, found, held (within 2 px); the median distance; the mean px behind; the mean px to the side;
- **the steady error** of the first 8 dreamed ticks, in px a tick: the straight line through a thing's 8 shifts (from no shift at the last real frame). Along the course it is the pace (the mean, and its spread); across it is the heading (the root mean square, and as an angle);
- **what is left** around that line (the root mean square, px): jitter and the reader's own noise;
- **is the error kept:** the correlation, over the things, between the sideways error made in dreamed ticks 1 to 4 and that made in ticks 5 to 8 (1: one wrong heading kept; 0: a new error every tick);
- **the first dreamed tick:** the shift after one tick from a real history (the mean behind, the root mean square to the side): the model's error of speed and heading while everything it is given is real.
- The floors in the same numbers: the rulers through the last 2 and 4 frames as seen (the centroid of the disc's pixels, task 00132), and the last real frame held still.

**The same after a short warm-up (`score --parts driftwarm`):** the steady error of 8 dreamed ticks when the model is shown only the last 2, 3, 4, 8 or 32 real ticks, for the things that were on their course through the 8 real ticks before the start as well. Does a longer history make the heading finer?

**What the code keeps (`latent_wm.py place RUN`; the code model only, a diagnosis of one kind of model).** The real frames of ticks s − 3 to s of every regular start, taken through the eye and painted back by the hand; the finer reader on the repainted frames:
- the place: how far the repainted disc is from the true one (the median and the root mean square, px);
- the speed: the ruler laid through the disc as repainted in the last 2 frames, and in the last 4: its error in px a tick, along and across, and how long it holds the disc within 2 px.
This is a lower bound: what the hand shows of what the code holds. If the repaint keeps the place to about a tenth of a pixel, the code holds it and the question is answered; if not, a readout trained on the code itself decides whether the eye or the hand loses it (run only then).

The patch tokens of the universal model are the frame itself (every pixel's grey level as two neighbouring bins, exact): the place is in them by construction. For the token model the reading is therefore the first dreamed tick and the steady error.

**Reading tools.** `wm_measures.py drift RUN[=FOLDER][:LABEL] ... [--set work] [-o PNG]`: Markdown tables, a column a life (the numbers above, the floors beside them); `--pairs A B ...`: two runs of one life side by side with their difference, for each number; `-o`: a picture (the px behind and to the side by dreamed tick, a line a life, the rulers beside them).

**Docs.** `visual-motor-agent/CLAUDE.md`: the part, the reader, the yardstick (which numbers to read in the disc world and how far two runs of one life differ on each). `ARCHITECTURE.md` section 15: the board's disc numbers. `README.md`: the row and the current state.

## What is scored (existing weights, seed 1, the exam's working set; `pair` and `mode`)

| Life | From | What it is |
|---|---|---|
| OD at 60k, two runs | vm-00120, vm-00122 | one transformer on patches |
| OD at 200k | vm-00122 | the same life, longer |
| SD3 at 60k | vm-00121 | patches with up to 3 dreamed steps in training |
| AD16, two runs | vm-00134, vm-00136 | frame codes, 16 tokens a frame |
| QD0 | vm-00135 | codes without the painted frame in the predictor's loss |
| QD8, two runs | vm-00135, vm-00136 | codes rounded to 8 levels |
| XD8, two runs | vm-00136 | rounded, the picture error of the expected code |
| XD8h, two runs | vm-00136 | rounded, the picture error of the picked code |

All scored on the RTX 4090 (a rounded code's dream differs with the card, vm-00136).

## Readings, set before the results

One seed, existing weights: a look.

**The yardstick.** For each number: how far the two runs of a life differ (five pairs), beside how far the lives differ from each other and from the ruler. A number is a good yardstick if two runs of one life differ by much less than what it has to tell apart.

**Where the error enters.** Three numbers in px a tick, side by side:
- the ruler through two repainted frames (what the code keeps of the speed);
- the first dreamed tick (what the predictor makes of a real history);
- the steady error of the dream's 8 ticks.

If the first is already as large as the third, the eye loses the place. If the first is small and the second as large as the third, the predictor reads the speed coarsely even from real frames. If the second is small and the third large, the error builds while the model feeds on its own dream.

**My expectations (written 2026-11-29, before any of this was scored):**
- The finer reader reads a real frame's disc within .05 px.
- The unrounded code keeps the place: the repainted disc within about .1 px, and the ruler through two repaints holds a food disc for 8 ticks or more (the ruler through the real frames' centroids: 10). With 8 levels somewhat worse, but still better than the dream.
- The first dreamed tick is already off: to the side by .2 px or more (root mean square), so the error is there with a real history; and it is kept (a correlation above .5 between the first and the second four ticks).
- A longer history does not help beyond 4 real frames (vm-00119 found half of the window unused).
- Between two runs of one life the px numbers differ by less than a fifth of what separates the lives from the ruler; the shares held at tick 8 do not (vm-00136: .08).

## What follows

Step 3 (task 00151, to be written when this one is read): the loss on dreamed ticks in the code model. What this task finds decides where that loss is put (in the code, in the picture, or both) and what it is judged by.

## What was done differently from this plan

- **The lives' own world was scored too** (`make score-home`: 64 starts after each life's end), added after a first look at the exam's numbers: there the food discs of the sizes the life knows keep their pace and the smaller ones do not, so the exam mixes the dream with the meeting of new discs.
- **More checkpoints:** the second runs of the two lives of vm-00122 at 60k and both at 200k (fifteen checkpoints in all), so that six lives have two runs.
- **The finer reader has three passes** (to .01 px), not two.
- **The readout trained on the code itself was not needed:** the hand's repaint already keeps the place at the reader's own precision.
- **Scratch counts beside the tools** (`exp_00137/scratch/`): the pace by disc size and by the gap to the nearest disc (`heading137.py`), the exam's size in the difference between two runs (`noise137.py`).

## Results

`00137-disc-course-precision/README.md`. My expectations: right for the code keeping the place, the first dreamed tick already off, the wrong heading kept and the history not used; wrong for the pixel numbers as a quieter yardstick; the finer reader within .05 px for the food (.032) and not for the poison (.089).
