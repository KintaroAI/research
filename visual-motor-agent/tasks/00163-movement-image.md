# Task 00163: One Frame and One Movement Image in Place of a Window of Frames (experiment vm-00150)

**Date:** 2026-12-10
**Status:** Complete (2026-12-11; the owner's idea and word of 2026-12-10). One frame and its trail holds the slow discs in a dream far better than one frame and its difference and a little under 8 frames; for the fast discs and in the court the 8 frames are not replaced; the net can paint the next movement image too, but a dream must be fed the computed one. The report: `../00150-movement-image/README.md` (sections 4 and 11 there hold the outcome against this plan's rule and expectations). Changed on the way, each in a dated note below: the real frames each arm's input holds in a dream (my statements were wrong); seed 2 and a rule that asks both seeds, after the independent reading of the code; after the report's independent reading, its findings counted again (two more exams, the lives' own worlds, finer looks) and the report rewritten.

## Context

The owner, 2026-12-10 (after vm-00149; the RTX 4090 was taken out that day, one card is left): "is there a way to have one frame and one movement image of a size of a frame that somehow shows the movement of the objects - you know how edge detector detects edges - is there a way to make some sort of gradient or something to show where things moving?"

I answered with a look (`~/data/research/visual-motor-agent/movement_image/`: `strip.png`, `movement_court.mp4`, `movement_discs.mp4`; real frames kept by vm-00149's videos, fixed arithmetic, nothing learnt): three movement images, the difference of two frames, a trail (the frame less a fading average of the past frames) and the flow (two numbers a pixel), and proposed a first test in the CNN that sees (vm-00140's `dream_cnn.py --sees 1`, the best dreamer of the disc world with 8 frames): one frame and one movement image in place of its window. The owner: "I think it worth to start with CNN as you suggested - for one frame plus one movement - we predict next frame and next movement right?"

The owner had named movement as an input before (2026-11-30: "to give model idea where each part of image is heading"). vm-00147 and vm-00148 tried a learnt movement code beside a frame code; here the movement image is fixed arithmetic on the frames, like an edge detector.

## The movement image

One picture of the frame's size, signed, in −1 .. 1 (a frame is grey / 255):

    A(t) = fade x A(t−1) + (1 − fade) x I(t)        a fading average of the frames so far, A(0) = I(1)
    M(t) = I(t) − A(t−1)                             the movement image of tick t; M(1) = 0

- **fade 0: the difference**, M(t) = I(t) − I(t−1). Bright where brightness arrived, dark where it left. The frame and its difference hold exactly the last two frames (the earlier frame is the frame less the difference): no information is added, the movement is only made explicit.
- **fade .8: the trail** (the fading the look showed; a past frame counts .8 times less every tick, about 5 ticks). A thing is brightest at its front and has a dark tail behind; the slope across it points where it goes. It holds more than two frames.

Both follow one recursion, which needs only the frame before and its movement image:

    M(t+1) = I(t+1) − I(t) + fade x M(t)

So a net that paints the next frame from one frame and one movement image has the next movement image by arithmetic, and a dream goes on from (frame, movement image) alone.

**The owner's question ("we predict next frame and next movement right?").** Both come out at every step and both go back in. Because of the recursion one of the two is free: with the next frame painted, the next movement image follows exactly. If the net paints both, the two can contradict each other in a dream. Both forms are run:

- **computed (mine):** the net paints the next frame; the next movement image is computed from it, the frame before and the movement image before.
- **painted (the owner's words):** the net paints the next frame and the next movement image (a second output, taught by the real next movement image); in a dream both are fed back as painted.

The flow (two numbers a pixel, solved over a neighbourhood) is not run: it is two pictures, needs settings (the neighbourhood, the scales) and in the look it painted only the rims of the flat discs. It stays for later.

## The model

`dev/dream_cnn.py` as vm-00143 left it, the net that sees (`--sees 1 --tok 0 --extra 0`): a small U-shaped CNN from the window's frames to the chances of the next frame's 32 grey bins, the two-hot cross-entropy, the picture decoded with `pair`, one AdamW step a tick on the newest tick alone, no memory in the update.

New options (with `--sees 1 --window 1` only; an option that would do nothing is refused):

- `--move_img 1`: the net is given two pictures, the movement image and the frame. In the life the movement image is made from the real frames by the recursion (the first tick's is 0). In a dream the next movement image is computed from the dreamed frame, the frame before as the net was given it, and the movement image before (never rounded to grey levels).
- `--fade F` (0 the difference; 0 < F < 1 a trail).
- `--move_out 1`: a second output, the chances of the next movement image's 33 bins over −1 .. 1 (33, so that "nothing moved" is a bin's centre: `pair` favours values that sit on a bin, vm-00125), with the two-hot cross-entropy against the real next movement image beside the frame's (`--move_w`, 1); in a dream the painted movement image is fed back as painted.
- `--save_every N` on the command line (the function had it): a checkpoint every 5,000 ticks.

The exam's adapter (`Watcher`): `observe` makes the movement image from the observed frames as the life does; `dream` as above. With the options off nothing changes (a checkpoint of vm-00140 loads and paints as before: a test).

## Lives

`configs/W1_discs.json` (the discs, a torus: circular padding) and `configs/W1_breakout.json` (the court played by a script: zero padding), both at full speed, 60,000 ticks, `--save_every 5000`, seed 1, two runs an arm (the second run's name begins with Y).

| Arm | The net is given | The next movement image | Options beside `--sees 1 --tok 0 --extra 0` | Discs | Court |
|---|---|---|---|---|---|
| F8 | the last 8 frames (vm-00140's CS: the baseline) | none | `--window 8` | F8D | F8B |
| F2 | the last 2 frames (what the frame and its difference hold) | none | `--window 2` | F2D | F2B |
| FD | one frame and its difference | computed | `--window 1 --move_img 1` | FDD | FDB |
| FT | one frame and its trail | computed | `--window 1 --move_img 1 --fade 0.8` | FTD | FTB |
| FP | one frame and its trail | painted by the net | `--window 1 --move_img 1 --fade 0.8 --move_out 1` | FPD | FPB |

20 lives on the RTX 3090, the only card (and, added at 22:52 before any arm was scored, one life of every arm on seed 2: 30 lives; see the rule below). Two runs an arm because two runs of one life differ by more than small gains (vm-00136, vm-00142); one seed because this is a first look (few seeds first).

**Before them, a pilot:** every arm for 2,000 ticks in both worlds, to see that it runs, what a life costs on this card and that the picture's error falls under the mean frame's. Nothing of it is scored on the exam.

**Scored:** every checkpoint 5,000 ticks apart on the exam (`dream_cnn.py score RUN --step N`, `pair`, 32 dreamed ticks; the discs `--parts regular course drift`, the court `--parts regular course`), all on the one card, at most four scoring processes at once.

## Readings, set before any life

For each world apart.

- **The number.** The discs: the share of the exam's new food discs held (within 2 px) at dreamed tick 8 (`regular.hold.food.held[7]`). Checked beforehand on vm-00140's baseline (`exp_00142/CS_s1`, `YCS_s1`, scored at 40,000, 50,000 and 60,000 ticks): .355, .549 and .613, and .340, .584 and .668, where a frame held still has .008 and a ruler through the last two frames as seen .635: inside its range. The court: the share of the exam's balls held at dreamed tick 16. No CNN of this kind has lived in the court, so the tick is fixed from the baseline's two runs alone (F8B and YF8B, the mean over the checkpoints of the second half), before any other court life is scored: tick 16 if both lie between .10 and .90 there, else tick 8, else tick 4; if none, the court has no number and is reported without a verdict. A life's number is the mean over its six checkpoints of the second half (35,000 to 60,000 ticks).
  - **The court's tick, fixed 2026-12-10 at 22:45 from the baseline's two runs alone** (F8B and YF8B scored at every checkpoint; no other court life had ended): this CNN paints the ball. At dreamed tick 16 the ball is held in .133 and .114 of the cases over the second half (by checkpoint .119, .151, .179, .163, .111, .075 and .095, .151, .131, .127, .119, .063), both between .10 and .90: **the court's number is the ball held at dreamed tick 16**, as written. It is near the lower end: a frame held still has .000, a ruler through the last two frames as seen .088 and through the last eight .292. At dreamed ticks 4 and 8 the baseline holds the ball in .558 and .286, and .539 and .278, of the cases (the rulers: .398 and .206 through two frames, .763 and .649 through eight); these are reported beside the rule's number, named here before any other court life is scored.
- **The yardstick:** what the two runs of one arm differ by in that number, the largest over the five arms, and not less than .03.
- **A against B:** "A is ahead" if the mean of A's two runs is above the mean of B's two by more than the yardstick and both runs of A are above both runs of B; "A is behind" the same below; otherwise "not told apart".
  - **Changed 2026-12-10 at 22:52, on the finding of the independent reader of the code, before any life but the court's baseline was scored: a second seed, and the rule asks both seeds.** The reader found that two runs of one arm are near-copies: a life seeds its weights with the life's seed, so both runs are born with the same weights in the same world and part only by the card's rounding (the baseline's two disc runs of vm-00142 differ by .025 in the rule's number while each moves by .26 between checkpoints, together); and that F2, FD and FT are born with the same weights (FP too but for its head). So "both runs of A above both runs of B" is close to one comparison made twice (vm-00144 had said it: another seed says more than a second run). **Added: every arm on seed 2, one run** (10 more lives: F8D, F2D, FDD, FTD, FPD, F8B, F2B, FDB, FTB, FPB with `SEED=2`; within "1 to 2 seeds an arm"). **The rule as it now stands:** "A is ahead" if on seed 1 the mean of A's two runs is above the mean of B's two by more than the yardstick and both runs of A are above both runs of B, and on seed 2 A is above B by more than the yardstick; "A is behind" the same below on both seeds; otherwise "not told apart", and the report says what each seed said. The yardstick is unchanged (two runs of seed 1, the largest over the arms, at least .03); it measures the card's rounding and no more, which the report says beside every verdict.
- **The questions, each read by that rule:**
  1. One frame and one movement image in place of 8 frames: FT against F8, and FD against F8.
  2. Does making the movement explicit matter at equal information: FD against F2.
  3. Does the fading memory matter: FT against FD.
  4. Painted or computed: FP against FT.
- **Read beside it whatever the verdicts (no rule; named here so that none is chosen afterwards).** The share held at dreamed tick 16, where no arm's window holds a real frame (F8's window still holds real frames up to dreamed tick 7; **corrected 2026-12-10 at 22:52 by the independent reader of the code, who caught every net's input in a dream:** the picture of dreamed tick 8, the discs' rule number, is painted by F8 from 7 dreamed frames and the last real one, and dreamed tick 9 is its first with none; F2 and FD hold a real frame up to dreamed tick 2; FT's trail holds the real fading average at every dreamed tick, never rounded, at the weight .8^(k − 2): .262 at dreamed tick 8, .044 at tick 16, .001 at tick 32; FP holds nothing real from dreamed tick 2 on. None of this is a leak, every such frame is from before the dream; the rule's numbers stay, and the report reads question 1 at dreamed tick 8 and question 3 and the court's number at tick 16 with this said beside them); the dreamed ticks a thing is held (the shares held summed over the first 16 dreamed ticks) and the whole ticks in most dreams; the things lost outright at the rule's tick; next-frame skill on the exam (the first dreamed tick: every arm's input is wholly real there); the life's own picture against copying the last frame, by its ticks; the first 30,000 ticks apart from the second half. The discs: the poison at dreamed ticks 8 and 16; the way a food disc on its course has gone by dreamed tick 8 as a share of the true way and its heading in px a tick; where two arms differ, the food by the centre rule, which does not forgive a repainted disc (`exp_00145/scratch/centre145.py`), and the split by the size of the exam's discs. The court: the paddle; valid frames at dreamed tick 8. For FP: how far the painted movement image is from the one its own dreamed frames give by arithmetic, by dreamed tick. The cost: parameters and ticks a second.
- A split of the exam's cases is read only against what the two runs of one arm differ by in it. A reading not named here is reported as found afterwards.

**My expectations, before any life.**

- Question 1, the discs: "behind" one chance in two, "not told apart" two in five, "ahead" one in ten. What two frames hold is enough in principle (a ruler through the last two frames as seen holds the food at dreamed tick 8 in .635 of the cases, above the baseline's .34 to .67), but the baseline's window still holds real frames up to dreamed tick 7, and from dreamed tick 2 on a net with one frame sees only what it painted itself. At dreamed tick 16 I expect less of a difference than at tick 8.
- Question 2: "not told apart" three chances in four (a CNN's first layer can take a difference of two frames by itself).
- Question 3: "not told apart" one chance in two, the trail ahead one in three, behind one in six. The trail remembers real frames for some ticks into a dream; it also keeps a dreamed frame's error for as long.
- Question 4: "not told apart" one chance in two, painted behind one in three (two outputs that can contradict; a movement image in 33 bins is coarse), ahead one in six.
- The court: I do not know whether this CNN paints the ball at all (two chances in three that it does: its loss is a cross-entropy over grey bins and its picture is decoded with `pair`, unlike vm-00149's net). If it does, every arm "not told apart" from the baseline (the ball's speed is in two frames).

## Independent readings

- Of the code, beside the lives and before any score is read (done 2026-12-10, between 22:25 and 22:50; `exp_00150/review_code/report.md`: no error in the code the lives run; found: the real information each arm's input still holds in a dream, two runs of an arm as near-copies, and tests that could not see the second output's target or a changed default path): a reviewer who has not seen my reasoning reads `dream_cnn.py`'s new paths and the tests (does a real frame of the answer reach a picture; is the dream's movement image what the plan says; does the exam's adapter give the net what the life gives it).
- Of the report, before any finding goes to the owner: a reader who counts the tables again from the files and tries to break the conclusions.

## Deliverables

- `dev/dream_cnn.py` (the options), `dev/tests/test_dream_cnn.py` (their tests).
- `00150-movement-image/README.md`, `Makefile`, `images/`.
- Videos of dreams beside the world, the movement image shown beside the frame (the owner looks for a video).
- The topic README's row and current state, `CLAUDE.md` (the options, the result, pitfalls), `ARCHITECTURE.md` section 15, the root tables.

## Verification

- `tests/test_dream_cnn.py`: the recursion against the definition; a frame and its difference hold the last two frames; the first tick's movement image is 0; a dream's movement image is the arithmetic of its own frames (computed) or the painted one (painted); the picture of a tick does not depend on that tick's frame; the adapter gives what the life gives; options that would do nothing are refused; an old checkpoint loads and paints as before.
- The numbers the report's tables quote counted again from the files by a second script.

## After the report's independent reading (2026-12-11)

- **A time in this plan is not exact.** The note of 22:52 says the rule was changed "before any life but the court's baseline was scored". By the files' times this plan was last written at 22:52:38; by then the court's baseline was scored in full and five checkpoints of the disc baseline's first 15,000 ticks as well (22:51:13 to 22:52:32). No checkpoint of the rule's second half of a disc life existed before 22:54:42, and no arm but the 8-frame baseline was scored before 22:58:12. Found by the report's independent reader.
- **Read afterwards, not set here:** the leave-one-out, the exams of other discs and courts (spare seeds 3001, 3002, 3003), the lives' own worlds, the poison's pace and heading, the food by dreamed tick and by three sizes, and the looks at the painted arm and at the trail. The report names them as such (its section 10).
- **The outcome** is in the report: its sections 4 (the rule), 5 (read beside it), 6 (the owner's question), 7 (why the trail holds the slow discs: not settled) and 9 (what the two independent readings found).
