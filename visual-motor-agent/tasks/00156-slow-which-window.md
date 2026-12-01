# Task 00156: Which Window a Slowed World Needs (experiment vm-00143)

**Date:** 2026-12-01
**Status:** Complete, tagged `exp/vm-00143` (2026-12-01; the owner's word of 2026-12-01: "do #1 and lest do #2"; #1 was committing vm-00142, #2 this step, proposed at the end of vm-00142; the report: `../00143-slow-which-window/README.md`)

## Context

vm-00142 (task 00155): in the disc world slowed 4 times the CNN that sees, given a window of 32 ticks and a life of 240,000 ticks, dreams the exam's food as the life not slowed does (held for 8.2 dreamed ticks against 7.8). With a window of 8 ticks it levels off at about 5 ticks however long it lives. That is two windows. What it could not say, and named in its limits:

1. **Whether the cost of a window of 32 is needed.** A window between 8 and 32 ticks was not tried.
2. **Whether the same world time can be shown in fewer frames.** vm-00141's spread window (8 frames 4 ticks apart: the cost of a window of 8 over 29 ticks) was level with the window of 32 for the poison at 60,000 ticks and not for the food, on one run, and was never run long.

In the CNN a window of 32 costs nothing (a life runs as fast with either). In the transformer it ran 9.4 times slower than a window of 8 (vm-00141). So which of the two counts, the ticks a window spans or the frames it holds, decides what the next step of the owner's dial costs in the universal model.

I proposed: "running the spread window (8 frames, 4 ticks apart, same cost as a window of 8) and a window of 16 for 240k ticks each: about 76 minutes, no new code. It tells us whether the full cost of a 32-tick window is needed, which is what will bind in the transformer." The owner: "do #1 and lest do #2".

## What is run

No new code. The CNN that sees (vm-00140's CS: `dream_cnn.py --tok 0 --extra 0 --sees 1`), the disc world slowed 4 times (`--set env.slow=4`), seed 1, 240,000 ticks, all four lives together on the RTX 4090, as vm-00142's lives ran.

| Life | Options | Frames in the window | Ticks the window spans | Whose |
|---|---|---|---|---|
| CS4wx | `--stride 4` | 8, 4 ticks apart | 29 | the owner's word (vm-00141's CS4w run long) |
| CS4Mx | `--window 16` | 16, every tick | 16 | the owner's word |
| CS4hx | `--stride 2` | 8, 2 ticks apart | 15 | mine |
| CS4Mhx | `--window 16 --stride 2` | 16, 2 ticks apart | 31 | mine |

Beside them, already run and scored at every checkpoint (vm-00142): CS4x (8 frames, every tick: 8 ticks), CS4Lx (32 frames, every tick: 32 ticks), and vm-00140's CS not slowed in its two runs.

**Why two more lives than the two I named (mine).** The two named lives differ in two things at once: the spread window has 8 frames over 29 ticks, the window of 16 has 16 frames over 16 ticks. With the two more, every number of frames stands at two or three spans: 8 frames over 8, 15 and 29 ticks; 16 frames over 16 and 31 ticks; 32 frames over 32 ticks. So the report can say which of the two counts whatever the two named lives do. Four lives together on one card take the time two take (vm-00142 ran four: 76 minutes).

With a stride the net still gives the next tick's frame; the frames between the window's are carried and not read (`dream_cnn.py`, `Model.L`, `Model.idx`). In the dream a dreamed frame joins the frames carried and is read when its place comes.

A long life's first 60,000 ticks are a second run of the short one (the same seed, the same world, a constant learning rate): CS4wx's are a second run of vm-00141's CS4w.

**Scored** (the exam's working set of the world slowed 4 times, the sharp dream, 16 dreamed ticks of the world not slowed, the parts regular, course and drift; on the RTX 4090):

- the four lives at every checkpoint (10,000 ticks apart: 24 each), as vm-00142's, and each life's own world (64 starts) at 240,000 ticks;
- vm-00141's CS4w at 10,000, 30,000 and 50,000 ticks into this experiment's folder (it scored 20,000, 40,000 and 60,000), so that the spread window's first 60,000 ticks have two runs at six checkpoints.

Counts on the scored files, as vm-00142 made them (scratch): the error for every tick a dream rolls, and the drift that the dreamed discs of a kind share, by quarters of each life.

## Readings, set before any life

**The stretch read:** the 12 checkpoints from 130,000 to 240,000 ticks, the second half of the life, where both of vm-00142's lives are level for the food. Over it (counted from vm-00142's files, `exp_00143/scratch/ref143.py`):

| The 12 checkpoints from 130,000 to 240,000 ticks (the exam) | CS4x, 8 ticks | CS4Lx, 32 ticks | one checkpoint's spread (standard deviation), CS4x and CS4Lx | the standard error of the difference between two lives' means |
|---|---|---|---|---|
| The food held in most dreams for, ticks | 5.25 | 8.33 | 1.06 and 0.98 | 0.42 |
| The food held at dreamed tick 8 | .276 | .560 | .093 and .066 | .033 |
| The food: share of the true way gone | .807 | .946 | .052 and .021 | .016 |
| The food off its heading by, px a tick | .370 | .212 | .070 and .031 | .022 |
| The poison held in most dreams for, ticks | 3.67 | 7.33 | 0.49 and 1.30 | 0.40 |
| The poison held at dreamed tick 8 | .148 | .487 | .020 and .098 | .029 |

For each new life, by its means over that stretch:

- **As good as the window of 32** (the food): held for 7.5 ticks or more and off its heading by .256 px a tick or less (each within two standard errors of CS4Lx).
- **No better than the window of 8** (the food): held for 6.1 ticks or fewer and off its heading by .326 px a tick or more (each within two standard errors of CS4x).
- **Between:** anything else.
- **The poison**, read by itself the same way: as good as the window of 32 at 6.5 ticks or more, no better than the window of 8 at 4.5 or fewer. In CS4Lx the poison fell in the last quarter (8.2 ticks and then 6.5), which is not explained; the poison's reading is the weaker one.
- **Still rising:** a life whose last six checkpoints are better than the six before by more than two standard errors (by the checkpoints' own spread) in the food's ticks or heading. Then the report says so and the reading above is given for the last six alone as well.

Beside the means: the difference from CS4Lx and from CS4x at the same 12 checkpoints, checkpoint by checkpoint, with its standard error (the lives share their world and its moments; vm-00142 found a part of a checkpoint's swing to be the moment's). The readings above stay on the plain means.

**Which of the two counts** (the ticks a window spans, or its frames):

- **The span counts:** the two lives with about 30 ticks in fewer frames (CS4wx, CS4Mhx) are both as good as the window of 32, and the two with about 16 ticks (CS4Mx, CS4hx) are alike.
- **The frames count:** the lives order by their frames at an equal span (CS4wx behind CS4Mhx behind CS4Lx by more than two standard errors each step, in the food's ticks or heading).
- Anything else is told as it is.

## My expectations (written before any life)

- **The span counts for more than the frames.** A disc's velocity is read over the window's span, and 8 places over 29 ticks fix it nearly as well as 32 places over 32. I expect the lives to order by their span: 8 ticks, then 15 and 16, then 29, 31 and 32.
- **CS4wx (8 frames over 29 ticks): the food held for 7.5 ticks (6.5 to 8.5), off its heading by .23 to .29 px a tick; the poison for 6.5 to 7.5 ticks.** As good as the window of 32 by the reading above: one chance in two. Otherwise between. At 60,000 ticks it holds the food for 4 ticks (3 to 5) as vm-00141's run did.
- **CS4Mhx (16 frames over 31 ticks): as good as the window of 32, two chances in three.**
- **CS4Mx (16 frames, 16 ticks): between.** The food held for 6.5 to 7.5 ticks, off its heading by .26 to .31 px a tick; the poison for 5 to 6 ticks. As good as the window of 32: one chance in four.
- **CS4hx (8 frames over 15 ticks): as CS4Mx or a little behind** (the food 6 to 7 ticks).
- I was wrong about this CNN in vm-00142 (I gave the window of 32 one chance in six to catch up), so I hold these loosely.

## What it decides

- **If the span counts and 8 frames over 29 ticks do it:** a slowed world can be shown at the cost of a window of 8. Then the dial's next step is cheap in the CNN (slowed 16 times with 8 frames 16 ticks apart, where vm-00141's CS16w held the food for 2 ticks at 60,000 ticks of a life that would need 960,000), and the universal model can be tried in the slowed world without a window of 32 (a stride in its window is new code: for the owner's word).
- **If the frames count:** the cost of the window binds, and the transformer in a slowed world needs another way (fewer tokens a frame, a code model, or a state that carries the motion).
- **If half the span is enough:** the need grows more slowly than the slowing, which is the first sign of how the dial's cost grows.

## Added on the way (2026-12-01, after the lives had ended)

- **The lives' own world at six checkpoints** (mine, after the first tables were seen): the same own world dreamed by the checkpoints from 190,000 to 240,000 ticks of all six lives (`make homes`).
- **The food by the size of the disc, and two exams of chosen sizes** (after the independent reading, whose finding it is): the working exam's 32 food discs set apart at 9 px from the stored arrays, and the six lives at 190,000 to 240,000 ticks on two exams of the spare seed 3001 with every food radius between 8.0 and 8.8 px or between 9.3 and 11.0 px (a scratch script: `wm_measures.score` with a ready exam). No life was added.

## What came of it (2026-12-01)

The report: `../00143-slow-which-window/README.md`. Seed 1, one run of each life; means over the 12 checkpoints from 130,000 to 240,000 ticks on the exam.

- **By the readings:** 16 frames over 16 ticks are "as good as the window of 32" for the food (8.25 ticks, .204 px a tick); 8 frames over 29 ticks are "no better than the window of 8" (5.25, .361); my two lives are "between" (8 frames over 15 ticks: 5.50, .311; 16 frames over 31 ticks: 6.58, .300); no life is still rising. The poison: 5.50, 6.08, 6.33 and 6.50 ticks ("between", and the 16 frames over 31 ticks "as good", on the line), against 3.67 and 7.33.
- **"The span counts": no** for the food. **"The frames count": yes by the letter** (at about 30 ticks 8 frames behind 16 behind 32), and not the whole of it: 16 frames every tick do as well as 32, and 16 frames 2 ticks apart do not.
- **My expectations were wrong for the food** (the lives ordering by their span; the spread window at 7.5 ticks; the window of 16 ticks between) and right only in that the poison's means order by the span, which decides nothing among the four in the middle.
- **What decides it, found by the independent reader:** the loss is on food discs smaller than the life's own two (9.5 and 10.9 px). On the exam's 14 food discs under 9 px only the two lives with 16 or more consecutive frames hold the food (8.3 and 8.6 ticks against 3.7 to 5.6); on the 18 of 9 px or more 8 frames 2 ticks apart hold it for 7.2 ticks against 5.5 with 8 every tick. Two exams of chosen sizes on a spare seed say the same. My own first reading ("the meeting with new discs", from the lives' own world set beside the exam) was wrong, and I had sent it to the owner as a lead.
- **For "what it decides":** the cheap window does not do it on this exam; half the span, with a frame every tick, is enough for the food. Whether a spread window would do in a world whose discs change is open (small or unseen sizes are not told apart on this seed).
- 124 quoted numbers counted again, none failed; the experiment's 45 tests and the whole dev suite pass (2,309 passed, 34 skipped). The rewritten report was not read again.

## Deliverables

- `visual-motor-agent/00143-slow-which-window/`: `README.md` (the report), `Makefile` (lives, score, home, first, test), `images/`.
- The row in the topic README, the current state, `CLAUDE.md`, `ARCHITECTURE.md` section 15, the root tables.
- Outputs: `~/data/research/visual-motor-agent/exp_00143/`.

## Limits known beforehand

- One seed, one world, one run of each long life; the CNN only; slowed 4 times only.
- The four new lives and vm-00142's two share their world and its moments: they are not independent samples, and a standard error from the checkpoints' spread takes them as if they were.
- A checkpoint of this CNN swings by up to 4 ticks of the food's reach (vm-00142); the readings are means of 12.
- The exam of the slowed world is one draw; by a ruler it is a little harder than the exam not slowed.
- In the CNN every window costs the same time; what a window would cost in the transformer is not measured here.
- This plan is written before the lives start and is not committed before them (commits wait for the owner's word); a copy with its time on disk is kept beside the lives' logs (`exp_00143/plan_before_lives.md`).
