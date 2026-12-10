# Task 00162: One Net Both Ways, a Bottleneck State Formed by Backprop (experiment vm-00149)

**Date:** 2026-12-09
**Status:** Complete (2026-12-10; the owner's idea and word of 2026-12-09: "yes lets do this - agree with the plan - and lets use normal speed worlds - in slow worlds it is too slow"). Never given a frame, a net's 768 numbers come into step with the world by backprop alone; as built they do not stay in step, and why is not settled (units that shut are the likely cause, shown with the weights frozen and not for a life); with learning off a sound state goes on encoding real frames, and nothing moves it forward in time. The report: `../00149-one-net-both-ways/README.md` ("Against the readings set before any life" and "My expectations" there hold the outcome against this plan). Changed on the way, each in a dated note below: the picture side holds 5 frames; the pilot extended, and opened again after the lives first started collapsed; the exam's fast steps and a reading on the life's own world, after an independent reading of the code; a look with leaky units; after the report's independent reading, its findings counted again (frozen weights, shut units, the court's floors, a stale score) and the report rewritten.

## Context

The owner, 2026-12-09, after vm-00148:

- "rememeber we had cnn that learns to predict next frame by just using backprop (abd backprop was also affecting bottleneck values fater than weights) - so model never saw the actual image?" That was vm-00140. Its corrected state was an offset on the model's own dreamed frames, picture-sized, and its net went from frames to a frame with no bottleneck.
- "in notmal cnn with bottleneck it looks like frame(t)->[encoder]->[bottleneck state]->[decoder]->predicted_frame(t+1) and backprop goes back on an error between predicted_frame(t+1) and frame(t+1) in our case it should be something like frame(t)->[encoder]->[bottleneck state] and backprop bounce back to reduce the error - so the whole idea was to form this bottleneck state so we can use [bottleneck state]->[reversed encoder]->predicted_frame(t+1)".
- Asked what goes into the encoder ((a) the real frame, (b) the model's own predicted frame, (c) nothing: the state is carried over from the last tick and changed only by backprop): "yes I was thinking about (c) option and the idea was to see if model learns to dream using real frame->[encode]->bottleneck-[reverse encode]->frame+1 with learning off - I think every other idea is simpler and interesting part is to make this thing to work - basically we want to encode whole image into some vector for example like in llms 768 numbers would be great - and then be able to decode it back into the next frame (probably for the next frame decode we need to train it no a few frames in, right?)".
- To my proposal of a first look (the scheme as drawn, and a control: the same net used both ways, trained the ordinary way; seed 1, 60,000 ticks, the court and the discs; read: in step while it lives, the next frame with learning off, the dream on the usual exam): "yes lets do this - agree with the plan - and lets use normal speed worlds - in slow worlds it is too slow".

So: one net with one set of weights, run one way from pictures to 768 numbers and the other way from 768 numbers to pictures. In the owner's scheme the net is never given a real frame: the 768 numbers are carried from tick to tick and changed only by the gradient of the painting's error (many small fast steps), while the weights learn slowly. The question is whether, with learning off, real frames can then be turned into the 768 numbers and those into the next frame, and so on: a dream.

Prior art (no claim of novelty): Gradient Origin Networks (the gradient of the painting's error at an empty state serves as the encoder), predictive coding, Active Tuning. With one set of weights the gradient at the state is those weights run toward the state on the error.

## The model (`dev/both_ways.py`, new; PyTorch, beside the universal model)

**One net, two directions, one set of weights.**

- The picture side holds 5 frames of 64 x 64 (grey / 255): the last 4 frames and the one after them.
- Down: four convolutions (4 x 4, stride 2: 64 to 32, 16, 8, 4; 5 to 32, 64, 128, 256 channels), then one matrix from the 4,096 numbers to the state of 768.
- Up: the same matrix and the same convolution kernels, each used as its exact transpose, in the opposite order. Each direction has its own biases; the nonlinearity between layers is the same.
- Padding wraps round in the disc world (a torus), as in vm-00140; zeros in the court.

**Why 5 frames and not "4 in, the same 4 moved on by a tick out" (what I told the owner).** In the scheme that never sees, the state is corrected against the frames known so far, and one painting cannot be both "the frames the state was corrected on" and "the frames one tick later": the state would always paint the window it was last corrected on, a tick late. So the up pass paints the 4 frames the state stands for and, as a fifth picture, the frame after them. The window moved on by a tick is pictures 2 to 5. It also takes away a doubt I had named: with real frames going in, a net run there and back with one set of weights is then a plain repainting of its 4 frames, which such a net can do, and the next frame is one more picture read from the same state.

**N: never given a frame (the owner's scheme, option (c)).** The state is 768 numbers, zero at the life's first tick, carried for the whole life. At tick t:

1. The up pass paints 5 pictures from the state. The fifth is the model's picture of frame t, made before frame t is used for anything (it is what the life's log scores).
2. Frame t arrives. The weights take one slow step (AdamW, 3e-4) on the squared error of the 5 pictures against frames t − 4 to t.
3. The state takes `bounces` fast steps against the squared error of pictures 1 to 4 against frames t − 3 to t (the fifth frame is not yet known): each step is `eta` x clamp(g / s, ±30) with s the gradient's usual size (vm-00131's rule; kept as the life left it when the weights are frozen: vm-00140's lesson).

The down pass is never run in this life, and no real frame is ever an input.

**S: sees (the control).** No state is carried. At tick t the down pass is given frames t − 4 to t − 1 (the fifth picture empty) and gives the state; the up pass paints 5 pictures; the weights take the same slow step on the same error. It learns from the newest tick only, as N must (vm-00140's net that sees learnt that way too).

**With learning off** a window of 4 frames becomes a state in one of two ways, in either arm:

- `bounce`: the state, zero at a reset, takes its fast steps against each new window (N's way);
- `down`: the down pass is given the window (S's way).

A dream: the fifth picture is the next frame; it joins the window (unrounded), the oldest frame leaves, the window becomes a state again, and so on. This is the owner's "real frame->[encode]->bottleneck-[reverse encode]->frame+1", repeated. Each arm is read with its own way (the reference) and with the other's: N with `down` asks whether the net run forward is an encoder though only its reverse was ever trained (the owner's question as written); S with `bounce` asks the same the other way round.

## Lives

`configs/W1_discs.json` (the discs) and `configs/W1_breakout.json` (the court), both at full speed as they stand, 60,000 ticks, a checkpoint every 5,000 ticks, seed 1, one run a life: ND, NB, SD, SB. A look on one seed (the owner's rule: few seeds first).

**The pilot (before the lives).** `eta` and `bounces` are not known beforehand. Lives of N of 10,000 ticks in both worlds with `eta` .03, .1, .3, 1 and `bounces` 1 and 4 (16 short lives). The setting taken for the lives is the one with the highest mean over the two worlds of the picture's skill against copy over ticks 8,001 to 10,000 (the life's own log; nothing of the exam's dream enters the choice). One setting for both worlds. The pilot's table goes into the report.

**The pilot extended (2026-12-09 21:40, after its 16 short lives, before any life of 60,000 ticks; the readings below are unchanged).** The best of the grid lies at its edge: the smallest step with the most fast steps (eta .03 with 4: skill against copy −.096 in the court and −1.547 in the discs, where the picture is still near the mean frame and the state paints even its own 4 frames no better than 24 grey levels a pixel). More fast steps help in every pair but one. So, with the same rule of choice: 16 fast steps a tick (eta .01, .03); and a second form of the step, `--each 1`, in which the gradient's usual size is kept for each of the 768 numbers by itself and not as one size for all (eta .01, .03, .1 with 4 and 16 fast steps): a state of 768 numbers may have numbers whose gradients differ by orders of size, which one step size for all serves badly. Beside them, as a mark and not for the choice, two short lives of S. The table of all the short lives goes into the report.

**The pilot's outcome (2026-12-09 21:50; the table is in the report).** By the rule: 16 fast steps a tick of .03 with a usual size for each number (mean skill against copy −.253; the court +.006, the discs −.513), level with one usual size for all at .03 and .01 with 16 steps (−.263, −.275): the lives run with `--eta 0.03 --bounces 16 --each 1`. 16 steps are again the grid's edge; I stop there for the cost (a life of 60,000 ticks with 16 steps takes most of an hour), and "more fast steps" stays a named follow-up. Seen in the pilot and not part of the choice: at 10,000 ticks the short life of S paints the disc world worse than N with 16 steps does (its own frames 22.9 grey levels against 16.5 to 17.9), and some settings of N are still at the mean frame in the disc world at 10,000 ticks while their neighbours are not (when a disc life leaves the scenery varies, as in vm-00131).

**The lives as first started collapse, and the pilot is opened again (2026-12-09 22:05; ND and NB had run for 5,000 and 12,000 ticks; the readings below are unchanged).** ND, with the setting the pilot's rule took, paints the discs for 3,000 ticks (its own 4 frames to 17.6 grey levels) and is back at the mean frame by tick 5,000, while the state's numbers grow (their rms from .5 to 2.0); NB's picture goes from 9.4 to 11.0 as its state grows from 1.1 to 1.4. The pilot's own logs show the same in most disc settings (alive in the first thousands of ticks, then the state grows and the picture falls to the mean frame), which I had read from their last ticks alone as "not alive yet". The short life of the chosen setting happened to hold for its 10,000 ticks. **My reading of the pilot was at fault: its rule looked at one stretch and not at whether a life holds.** The two lives are left to run and are reported as they are. What is added, before any other life of 60,000 ticks:

- the rule now asks that a setting holds: lives of 20,000 ticks in both worlds, and a setting counts only if in neither world its skill against the mean frame over ticks 18,001 to 20,000 is lower than over ticks 2,001 to 4,000 by more than .05; among those, the highest mean skill against copy over ticks 18,001 to 20,000;
- the candidates: one usual size for all with 16 fast steps of .03 and of .01 (in the first pilot their state did not grow), and a state that forgets a little at every tick (`--leak` .01: the state is multiplied by .99 before its fast steps), with one usual size and with one for each number; and the collapsed setting once more in the disc world, to see whether it collapses again.

The N lives are then run again with the setting taken; S is not touched.

**The second pilot's outcome (2026-12-09 22:35; the table is in the report).** Of the four settings run for 20,000 ticks in both worlds one holds in both: one usual size for all with 16 fast steps of .01 (the court: skill against the mean frame +.508 early and +.501 late; the discs +.470 and +.533; the state's rms steady at .35 to .53; mean skill against copy −.224). The same with .03 falls in the disc world (+.391 to +.055) as its state grows; forgetting .01 a tick does not save the setting with a usual size for each number in the disc world (+.533 to +.264, with a steady state: so the fall is not only the state's growth) and loses ground in the court with one usual size. The setting that collapsed in ND held this time for its 20,000 ticks in the disc world: whether a life falls is in part chance. **The N lives run again with `--eta 0.01 --bounces 16` (one usual size, no forgetting).** The first lives are kept in `exp_00149/first/` (NB to its end; ND stopped at 34,000 ticks, at the mean frame since tick 5,000), and S's reading with the fast steps is made again with the setting taken. A life of 20,000 ticks that holds is no promise for 60,000.

**After an independent reading of the code (2026-12-09 23:00; beside the lives; `exp_00149/review_code/report.md`).** The reader found the code doing what this plan says (no frame of the answer reaches a picture in either arm, no real frame is an input in N, the transposes exact, the log's numbers what they are named) and found faults on the reading side. What is changed, before any N life is scored:

- **The exam's fast steps.** At the exam N's state starts empty and is given 64 real ticks; measured against the life's small usual gradient size, an empty state's first steps all sit at the clamp and throw it far off, and for a life that sees (which has no usual size) the size set anew at each start made the steps stall. Now, with learning off, a copy's steps of a window are measured against the life's usual size or, if larger, the copy's own first gradient of that window: a state in step takes the life's steps, a state far out of step moves a number by about eta a step. The lives themselves are not touched.
- **A reading added: the life going on with learning off from where it stood** (`after149.py`). The exam grows N's state from an empty one, which is not the state the life had. So each life's own world is made again and run on past its last tick with the weights frozen: the pictures from the life's own carried state, and dreams from it, beside the same starts read the exam's way. This is the nearest thing to the owner's question for N; it is on the life's own world, not on new discs.
- **A collapsed life is a dead state, not dead weights** (the reader: at the first ND life's state the gradient is exactly zero, a layer's units all shut): the plan's sentence "N not in step: the fast steps do not carry the world into 768 numbers" would be the wrong reading of such a life. Counted again for the report.
- **Tests:** none could see timing; one is added (two worlds that differ from a tick on: the pictures differ from the next tick on and not before), and the two the Verification section named and the file lacked are covered by it and by the count of down passes.
- **The court's ball** is painted by no arm (4 pixels under a squared error): reading 3 is reported for the paddle beside the ball, which the plan named.
- The scores now say how a state was made (`state_made`).

**A look added while the N lives run (2026-12-09 22:55; no reading below is changed, and nothing of it enters them).** The N lives run again with the calm setting are losing ground too (the disc life's own 4 frames from 18.9 grey levels at 10,000 ticks to 22.8 at 17,000), and their checkpoints show the same shutting of units on its way (the up pass's second layer: 4% of its units give exactly nothing at 5,000 ticks, 26% at 10,000, 85% at 15,000). So the question behind the collapse is the nonlinearity: a GELU far below zero gives nothing and passes no gradient. A look of two lives of 20,000 ticks (the discs, the court; the lives' setting) with a nonlinearity that shuts no unit (`--act leaky`: a leaky ReLU of slope .2) is run beside them, to say whether that is the cause. Whatever it shows, lives of 60,000 ticks with it are a named next step for the owner's word, not part of this look.

**After the report's independent reading (2026-12-10, 01:25 to 02:05; `exp_00149/review/report.md`; no reading below is changed, no life was run).** The reader found the plan's readings applied as written and every table it recounted right but for one stale score, and found a number of my conclusions wrong or too strong. Each finding was counted again with code of my own before the report was rewritten:

- **The cause of the slide** ("why is known" in my first report): `shut149.py` (every checkpoint of ten lives, the life's own window: the units that give exactly 0, the state's gradient, the pictures' answer to the state) and `cont149.py` (25 runs of a checkpoint going on in its own world with the weights frozen, from its carried state or an empty one; 2,300 to 10,000 ticks; both cards; no weight learns in them, so they are readings of existing checkpoints and not new lives). The reader's test was in the disc world; I added the court.
- **The look with leaky units:** set beside the second pilot's GELU run of the same setting, which my first report had left out.
- **The court's floor:** `floor149.py` (the last frame without its ball, a perfect paddle with no ball, beside copy).
- **The control's dream of the paddle:** `spare149.py` (the six checkpoints on the spare exams 3001 to 3003 and on the life's own court, the project's scoring; the final set stays unopened).
- **A stale score:** the disc control at 35,000 ticks by the fast steps had been made by the exam code as it stood before the change of 23:00 and kept by the Makefile's "skip if the file is there"; moved to `first/SD_cross_stale3/` and made again. Four stored scores were made a second time to see how far they repeat.
- **The tests:** two broken versions of the code that the reader found passing (the fast steps a tick late; a dream that never moves the state on) now fail a test each (24 tests).
- **The reader's control** (N with a state that never moves, three lives of 20,000 ticks of its own) is read from its logs, not run again.
- **What comes after, changed:** the lives with leaky units are proposed with two runs an arm (two GELU runs of one setting differ by more than the look could read); still for the owner's word.

**Videos (2026-12-10, 07:05 to 07:10; the owner: "is there a video?"; no life was run).** `make video`: the four lives as kept (`pred_show.py video`, N beside S) and learning off (`exp_00149/scratch/video149.py`: the look's leaky checkpoints at 20,000 ticks going on with the weights frozen as `cont149.py` runs them, 64 ticks of following and a dream of 16, four times over), in `exp_00149/videos/`.

## Readings, set before any life

One run a life gives no yardstick for what two runs differ by, so only plain, large things are read; every number is reported beside the floors.

1. **Does N come into step with the world while it lives?** Its picture's error over the last 10,000 ticks against the mean frame's and against copying the last real frame (the log: `pred_err`, `pred_mean`, `pred_copy`): "the scenery" if it is not under the mean frame's; "follows the world" if it is under the mean frame's and not under copy's; "predicts" if it is under copy's. Beside it the things held in the kept pictures (`pred_show.py things`).
2. **The next frame with learning off**, on the exam (new discs, new courts), the mean over the six checkpoints of the second half: next-frame skill against copy above 0 is "predicts the next frame of a new world". For N with `bounce` and with `down`; for S with `down` and with `bounce`.
3. **The dream with learning off**, the same checkpoints: the share of the exam's balls (the court) and food discs (the discs) held at dreamed ticks 4 and 8, beside the last real frame held still and the rulers; "the dream moves things" if at dreamed tick 4 the thing is held in more of the cases than the still frame holds it, by more than .10. The whole ticks held in most dreams beside it, and the earlier models' numbers on the same exam (vm-00135's code model, vm-00120's transformer on patches, vm-00140's CNN).

**The owner's question** ("to see if model learns to dream using real frame->[encode]->bottleneck-[reverse encode]->frame+1 with learning off") is answered by readings 2 and 3 of the N lives, with the bounce as the encoder (the way N lived) and with the net run forward (the encoder as written); S says what the same net does when it is trained with real frames going in.

## My expectations

- N comes into step while it lives ("follows" or "predicts"): the court 2 chances in 3, the discs 1 in 2; "predicts" (under copy): 1 in 3 in either.
- N with learning off and the bounce: next-frame skill above 0 on the exam: 1 in 3; its dream moves a ball: 1 in 4.
- N with the net run forward as the encoder (never trained that way): works: 1 in 10. In a net with no nonlinearity the two encoders agree only if the weights' rows are orthonormal, and nothing here asks for that.
- S: next-frame skill above 0 in both worlds: 9 in 10; its dream moves the ball: 2 in 3; the disc world's food: 1 in 3 (a whole frame as one vector did poorly there in vm-00134).
- S with the bounce as the encoder: works about as well as with `down`: 1 in 3.

## What it decides, and what comes after (named beforehand; none is run without the owner's word)

- **N in step and dreaming with the bounce:** the owner's scheme works as a world model in a bottleneck; next would be the forward encoder if it does not come by itself, and a longer life.
- **N in step, no dream:** what is missing is a way for the state to move on without real frames. Named: the round trip trained on the model's own painted windows (still never given a real frame); a small step on the 768 numbers (the owner has agreed to it "only if the plain version fails").
- **N not in step:** the fast steps do not carry the world into 768 numbers at this size; named: more bounces a tick, the state formed anew from nothing every few frames ("a few frames in"), a smaller world.
- **The forward encoder does nothing in N:** named: the down pass taught to give the state the bounces form, or weights held near orthonormal.
- **S fails:** the both-ways net with a state of 768 numbers is the limit, not the training without seeing; named: a state of a vector a cell, untied weights.

## Verification

- `tests/test_both_ways.py` (the CPU): the up pass's layers are the exact transposes of the down pass's (zeros and wrapped padding); in N's life the down pass is never called and the pictures do not depend on the frames given as inputs (there are none: two worlds with the same states paint the same pictures); the state changes only by its fast steps; with the weights frozen nothing of the weights changes; a dream leaves the carried state and window as they were; a short life writes its files; a checkpoint loads to the same pictures.
- The exam through `wm_measures.py`'s three calls (an adapter), on the RTX 3090 for all lives.
- The report read independently before any finding goes to the owner; every table counted again by a second script.

## Deliverables

- `dev/both_ways.py`, `dev/tests/test_both_ways.py`.
- `00149-one-net-both-ways/` (`README.md`, `Makefile`, `images/`), outputs in `~/data/research/visual-motor-agent/exp_00149/`.
- `README.md` (the row, the current state), `CLAUDE.md` (the tool, the result, pitfalls), `ARCHITECTURE.md` section 15, the root tables.
