# vm-00150: One Frame and One Movement Image in Place of a Window of Frames

**Date:** 2026-12-11 (the lives ran in the night of 2026-12-10)
**Status:** Complete (2026-12-11; 30 lives, seed 1 in two runs an arm and seed 2 in one: a look, not a measurement); read independently and rewritten after that reading (the rewritten parts were not read again).
**Source:** `exp/vm-00150` (code: `visual-motor-agent/dev/`; the lives ran `dev/dream_cnn.py` as the tag holds it but for three small faults in options not used here, mended after the lives: section 9)
**Outputs:** `~/data/research/visual-motor-agent/exp_00150/`
**Task plan:** [`../tasks/00163-movement-image.md`](../tasks/00163-movement-image.md)

## Goal

The owner's idea (2026-12-10, after vm-00149), in their words:

- "is there a way to have one frame and one movement image of a size of a frame that somehow shows the movement of the objects - you know how edge detector detects edges - is there a way to make some sort of gradient or something to show where things moving?"
- To my proposal of a first test: "I think it worth to start with CNN as you suggested - for one frame plus one movement - we predict next frame and next movement right?"

So: a net that today is given a window of frames is given two pictures instead, the present frame and one movement image of the same size, made from the frames by fixed arithmetic (nothing learnt, as an edge detector is fixed arithmetic). The questions: does that stand in for the window; does it matter which movement image; and, the owner's question, should the net paint the next movement image too.

The owner had named movement as an input before (2026-11-30: "to give model idea where each part of image is heading"). vm-00147 and vm-00148 tried a learnt movement code beside a frame code. This is the first experiment with a movement image that is not learnt.

## In short

Thirty lives of 60,000 ticks of the small CNN that sees (vm-00140's net: frames in, the next frame out), in the disc world and the court at full speed. Five arms: the last 8 frames (the baseline), the last 2 frames, one frame and its **difference** (this frame less the one before), one frame and its **trail** (this frame less a fading average of the frames before), and one frame and its trail with the next trail **painted** by the net too. A look, not a measurement.

- **One frame and its trail holds the slow discs in a dream far better than one frame and its difference, and a little under 8 frames.** The exam's poison discs (.75 px a tick) are held at dreamed tick 8 in .636, .639 and .608 of the cases with the trail (seed 1 twice, seed 2) against .285, .253 and .305 with the difference (.235, .236 and .313 with 2 plain frames) and .685, .674 and .726 with 8 frames. On four exams and on the lives' own worlds the trail is above the difference by .28 to .42 and under the 8 frames by .03 to .06 on seed 1 and by .09 to .15 on seed 2. With the trail a dreamed poison disc keeps its pace (.90, .89 and .89 of its true way by dreamed tick 8) where with the difference it slows (.60, .57 and .68). This was read beside the rule, on a number named before the lives.
- **For the fast discs the window of 8 frames is not replaced.** By the rule set beforehand (the food held at dreamed tick 8) the trail reads "not told apart" from 8 frames and the difference "behind" them; on three exams of other discs, read afterwards, both read "behind". On all four exams both are under the 8 frames, by a few hundredths on seed 1 (.025 to .081) and by much on seed 2 (.15 to .21). On seed 1 the trail's lag is largest at dreamed tick 8, the last tick at which the 8 frames' input still holds a real frame, and is gone by dreamed tick 16.
- **Making the movement explicit gave this CNN nothing on the rule's number.** One frame and its difference holds exactly what two frames hold, and the two arms are not told apart in either world, on four exams. Beside the rule's number there are small leans both ways (in the court the next frame is a little better with the explicit difference in every life, and the ball is held for fewer whole ticks).
- **The owner's question: the net can paint the next movement image, but a dream must not feed the painted one back.** Dreamed as it lived, the arm that paints its trail is behind in both worlds, on every exam (the food at dreamed tick 8 in .388, .376 and .335 of the cases against .507, .493 and .388; the court's ball at dreamed tick 8 in .074, .068 and .041 against .237, .230 and .220). The same weights, dreamed with the trail computed from the dreamed frames by arithmetic, do as well as the arm that never painted one (.481, .481 and .398; the ball .246, .235 and .220). Where things move, the painted trail is off from the arithmetic one by about a quarter of the trail's size there in the disc world and by over a third in the court, at every step.
- **In the court the 8 frames are ahead too.** This CNN is a weak court dreamer with any input (with 8 frames the ball is held for 4 dreamed ticks in most dreams, where the transformers hold it for 9 and more). The 8 frames are ahead at dreamed ticks 1 to 8 on all four exams; at the first dreamed tick the nets with two pictures leave the ball out of their frame in .06 to .20 of the cases. At the rule's dreamed tick 16 the number sits at its floor and the verdict changes with the exam: the trail reads "behind" the 8 frames on two exams of four and the difference on one.
- **Why the trail holds the slow discs is not settled (looks afterwards, no new life).** The trail needs the last four real frames and no more: built from those alone it dreams the poison as with its whole past (.632, .620 and .589 against .636, .639 and .608); from three .578, .584 and .527; from two, an input the net has hardly met, .458, .462 and .368. Rounding the trail to whole grey levels changes nothing, which does not test whether the trail's graded values are the place where a part of a pixel is kept: rounded to 8 and 16 grey levels the slow discs give way and the fast ones do not. The first report's account ("not the rounding; in good part the real past it carries") said more than its two looks showed; the independent reader found that.

## 1. The movement image

One picture of the frame's size, signed, in −1 .. 1 (a frame is grey / 255):

    A(t) = fade x A(t−1) + (1 − fade) x I(t)        a fading average of the frames so far, A(0) = I(1)
    M(t) = I(t) − A(t−1)                             the movement image of tick t; M(1) = 0

- **fade 0, the difference:** M(t) = I(t) − I(t−1). Bright where brightness arrived, dark where it left. A frame and its difference hold exactly the last two frames (the earlier one is the frame less the difference).
- **fade .8, the trail:** a past frame counts .8 times less every tick (about 5 ticks). A moving disc is brightest at its front and fades to its back, with a dark tail behind: the "gradient" of the owner's question. It holds more than two frames.

One step needs only the pair before:

    M(t+1) = I(t+1) − I(t) + fade x M(t)

So a net that paints the next frame from (movement image, frame) has the next movement image by arithmetic, and a dream goes on from the pair alone.

**The look that came first** (`~/data/research/visual-motor-agent/movement_image/`: `strip.png`, `movement_court.mp4`, `movement_discs.mp4`; real frames, no model): the difference, the trail and a third kind, the flow (two numbers a pixel, px a tick right and down, solved from the edge detector's two pictures and the difference). The flow was not run: it is two pictures, it needs settings, and in the look it painted only the rims of the flat discs.

## 2. The model and the arms

`dev/dream_cnn.py`, the net that sees (`--sees 1 --tok 0 --extra 0`), as vm-00140 to vm-00143 ran it: a small U-shaped CNN from its input pictures to the chances of the next frame's 32 grey bins, the two-hot cross-entropy, the picture decoded with `pair`, one AdamW step a tick on the newest tick alone (no memory in the update).

| Arm | The net is given | The next movement image in a dream | Options | Parameters |
|---|---|---|---|---|
| 8 frames | the last 8 frames (vm-00140's CS: the baseline) | none | `--window 8` | 964,896 |
| 2 frames | the last 2 frames | none | `--window 2` | 963,168 |
| frame + difference | one frame and its difference | computed from the dreamed frame | `--window 1 --move_img 1` | 963,168 |
| frame + trail | one frame and its trail | computed from the dreamed frame | `--window 1 --move_img 1 --fade 0.8` | 963,168 |
| frame + trail, painted | one frame and its trail | painted by the net and fed back as painted | `--window 1 --move_img 1 --fade 0.8 --move_out 1` | 964,257 |

**Computed and painted (the owner's question).** In every arm with a movement image both a next frame and a next movement image come out at a step and both go back in. In the computed arms the net paints the next frame and the next movement image follows by the one step above (never rounded to grey levels). In the painted arm the net has a second output, the chances of the next movement image's 33 bins over −1 .. 1 (33, so that "nothing moved" is a bin's centre), taught by the real next movement image with the same kind of loss beside the frame's; in a dream it is fed back as painted.

**What each arm's input still holds of the real frames in a dream** (found by the independent reader of the code, who caught every net's input; I had it wrong in the plan):

| Arm | Real frames in the input at dreamed tick k |
|---|---|
| 8 frames | 9 − k of them: the last real frame is still there at dreamed tick 8, none from tick 9 |
| 2 frames, frame + difference | the last real frame at dreamed tick 2, none from tick 3 |
| frame + trail | the real fading average at the weight .8^(k − 2), never rounded: .262 at dreamed tick 8, .044 at tick 16, .001 at tick 32 |
| frame + trail, painted | none from dreamed tick 2 (what it is given is its own two paintings) |

None of this is a leak: every such frame is from before the dream.

## 3. The lives, the exam and the rule

- **Worlds:** `configs/W1_discs.json` (two food discs at 1.5 px a tick and two chequered poison discs at .75 px a tick on a torus) and `configs/W1_breakout.json` (the court played by a script), both at full speed.
- **Lives:** 60,000 ticks, a checkpoint every 5,000 ticks; seed 1 in two runs an arm, seed 2 in one: 30 lives on the one card (the RTX 3090).
- **The exam** (`wm_measures.py`, the working set, seed 1001): 16 worlds none of the lives has seen, 256 starts, 64 real ticks shown, then a dream of 32 ticks. A thing is "held" at a dreamed tick if the reader finds it within 2 px of its true place. Every checkpoint of every life was scored (360 scores).

**The rule, set in the plan before any life:**

- **The number.** The discs: the share of the exam's food discs held at dreamed tick 8. The court: the share of the exam's balls held at dreamed tick 16 (fixed from the baseline's two runs alone, before any other court life was scored; it is near its lower end, see section 4). A life's number is the mean over its six checkpoints of the second half (35,000 to 60,000 ticks).
- **The yardstick:** what the two runs of seed 1 of one arm differ by, the largest over the five arms, at least .03.
- **A against B:** "ahead" if on seed 1 the mean of A's two runs is above the mean of B's two by more than the yardstick with both runs of A above both of B, and on seed 2 A is above B by more than the yardstick; "behind" the same below; otherwise "not told apart".

**Changed before any arm but the 8-frame baseline was scored, and before any checkpoint of the rule's second half of a disc life:** the second seed and the rule's second half. By the files' times the plan was changed at 22:52:38. The court's baseline was then scored in full, and the scoring of the disc baseline had begun (five checkpoints of its first 15,000 ticks). The first checkpoint of the second half of a disc life was scored at 22:54:42 and the first checkpoint of any other arm at 22:58:12. (The first report and the plan say "before any arm but the court's baseline was scored", which is not exact: the report's independent reader found it.)

Why it was changed: the independent reader of the code found that two runs of one arm are near-copies. A life seeds its weights with its seed, so both runs are born with the same weights in the same world and part only by the card's rounding. **The yardstick therefore measures the card's rounding and no more, and seed 2 is the one independent second look.** The reader also found that the arms with 2 pictures as input (2 frames, the difference, the trail) are born with the same weights (the painted arm too, but for its last layer), and the 8 frames with others. So on each seed question 1 below sets one net's birth against another's, and questions 2 to 4 compare nets born alike.

## 4. Results by the rule

### The discs: the food held at dreamed tick 8

| Arm | Seed 1, run 1 | Seed 1, run 2 | Seed 1, mean | Its two runs differ by | Seed 2 |
|---|---|---|---|---|---|
| 8 frames | .507 | .544 | .525 | .036 | .592 |
| 2 frames | .474 | .447 | .460 | .027 | .416 |
| frame + difference | .497 | .453 | .475 | .044 | .394 |
| frame + trail | .507 | .493 | .500 | .014 | .388 |
| frame + trail, painted | .388 | .376 | .382 | .012 | .335 |

The yardstick: .044 (the card's rounding in one life, not a seed's spread). The floors: a frame held still .008, a ruler through the last two frames as seen .635, through the true places .641.

| Question (A against B) | Seed 1: A less B | Seed 1, against the yardstick | Seed 2: A less B | Seed 2, against the yardstick | By the rule, A is |
|---|---|---|---|---|---|
| 1. one frame and its trail against 8 frames | −.025 | inside | −.204 | below | **not told apart** |
| 1. one frame and its difference against 8 frames | −.050 | below | −.199 | below | **behind** |
| 2. the difference made explicit against 2 plain frames | +.015 | inside | −.022 | inside | **not told apart** |
| 3. the trail against the difference | +.025 | inside | −.005 | inside | **not told apart** |
| 4. the next trail painted against computed | −.118 | below | −.054 | below | **behind** |

- **Questions 2 and 3** are "not told apart" on both seeds.
- **Question 1 is two verdicts that differ by a hair here; on the other exams both read "behind"** (below). On seed 1 the trail is under the 8 frames by .025 (inside the yardstick of .044) and the difference by .050 (outside it by .006); with one checkpoint left out, in turn, the trail's lag is between .059 and −.001 and the difference's between .085 and .023. On seed 2 both are far under the 8 frames (−.204 and −.199), with any checkpoint left out, and so are the 2 plain frames (.416 against .592).
- **What the inputs hold at this tick** (section 2): at dreamed tick 8 the 8 frames' input still holds one real frame, the last; the arms with two pictures have held none since dreamed tick 3, and the trail holds the real past at a weight of .26.
- **Question 4:** the painted arm is behind on both seeds (on seed 2 by .054, which is .043 with one checkpoint left out: at the yardstick). Section 6 says where its loss lies.

### The court: the ball held at dreamed tick 16

| Arm | Seed 1, run 1 | Seed 1, run 2 | Seed 1, mean | Its two runs differ by | Seed 2 |
|---|---|---|---|---|---|
| 8 frames | .133 | .114 | .124 | .019 | .128 |
| 2 frames | .125 | .096 | .110 | .029 | .091 |
| frame + difference | .093 | .110 | .101 | .017 | .068 |
| frame + trail | .089 | .098 | .094 | .009 | .088 |
| frame + trail, painted | .027 | .017 | .022 | .011 | .015 |

The yardstick: .030 (the plan's floor: no arm's two runs differ by more). The floors: a frame held still .000, a ruler through the last two frames as seen .088, through the last eight .292.

| Question (A against B) | Seed 1: A less B | Seed 1, against the yardstick | Seed 2: A less B | Seed 2, against the yardstick | By the rule, A is |
|---|---|---|---|---|---|
| 1. one frame and its trail against 8 frames | −.030 | below | −.040 | below | **behind** |
| 1. one frame and its difference against 8 frames | −.022 | inside | −.060 | below | **not told apart** |
| 2. the difference made explicit against 2 plain frames | −.009 | inside | −.022 | inside | **not told apart** |
| 3. the trail against the difference | −.008 | inside | +.020 | inside | **not told apart** |
| 4. the next trail painted against computed | −.072 | below | −.073 | below | **behind** |

- **The number sits at its floor.** The baseline's .124 and .128 are little above what a ruler through the last two frames as seen holds (.088), the computed arms with two pictures are at that ruler's level (.07 to .13), and the 8 frames are far under a ruler through the last eight (.292). The plan fixed dreamed tick 16 by a rule that the baseline just met; dreamed ticks 4 and 8, named in the plan before any other court life was scored, are in section 5. At dreamed tick 16 no arm's input holds a real frame (the trail holds the real past at a weight of .04).
- **Question 1:** the trail reads "behind" the 8 frames, on seed 1 by .0301 against a yardstick of .0300 (between .024 and .036 with one checkpoint left out): a near tie by the letter; the difference reads "not told apart" (.022 under on seed 1, .060 on seed 2). On other exams these verdicts change (below). At the earlier dreamed ticks the 8 frames' lead is plain (section 5).
- **Question 4:** the painted arm is behind on both seeds, by more than twice the yardstick.

### With one checkpoint left out, on exams of other discs and courts, and on the lives' own worlds

A verdict within .01 of the yardstick is a near tie (vm-00148), so each was read again three ways:

- with each of the six checkpoints left out in turn;
- on three exams of other discs and other courts (the spare seeds 3001, 3002 and 3003; the final set stays unopened);
- in the disc world, on each life's own world after its last tick (64 starts).

**None of these is the plan's rule.** The leave-one-out and exam 3001 were my choice after the first results; exams 3002 and 3003 and the lives' own worlds were the independent reader's, scored again here with the project's scoring. The rule's logic is put to each with that exam's own yardstick, as a way of sizing a difference.

| Question (A against B) | Seed 1: A less B, each checkpoint left out in turn | Seed 2: the same | The yardstick |
|---|---|---|---|
| the discs: 1. one frame and its trail against 8 frames | −.059 to +.001 | −.237 to −.156 | .044 |
| the discs: 1. one frame and its difference against 8 frames | −.085 to −.023 | −.223 to −.188 | .044 |
| the discs: 2. the difference made explicit against 2 plain frames | −.012 to +.043 | −.036 to +.005 | .044 |
| the discs: 3. the trail against the difference | −.022 to +.062 | −.048 to +.033 | .044 |
| the discs: 4. the next trail painted against computed | −.140 to −.095 | −.066 to −.043 | .044 |
| the court: 1. one frame and its trail against 8 frames | −.036 to −.024 | −.048 to −.034 | .030 |
| the court: 1. one frame and its difference against 8 frames | −.028 to −.020 | −.067 to −.047 | .030 |
| the court: 2. the difference made explicit against 2 plain frames | −.015 to −.002 | −.033 to −.013 | .030 |
| the court: 3. the trail against the difference | −.014 to −.004 | +.013 to +.026 | .030 |
| the court: 4. the next trail painted against computed | −.077 to −.066 | −.081 to −.069 | .030 |

**Question 1 on every exam, the discs** (the food at dreamed tick 8; a cell: seed 1, seed 2):

| Exam | Its yardstick | The trail less the 8 frames: seed 1, seed 2 | By the rule's logic | The difference less the 8 frames: seed 1, seed 2 | By the rule's logic |
|---|---|---|---|---|---|
| 1001 (the working exam) | .044 | −.025, −.204 | not told apart | −.050, −.199 | behind |
| 3001 | .043 | −.054, −.150 | behind | −.081, −.195 | behind |
| 3002 | .035 | −.042, −.171 | behind | −.050, −.196 | behind |
| 3003 | .032 | −.063, −.150 | behind | −.058, −.211 | behind |
| the lives' own worlds | .076 | −.105, −.318 | behind | −.066, −.262 | not told apart |

**Questions 2 to 4, the discs:**

| Exam | Its yardstick | The difference less the 2 frames: seed 1, seed 2 | By the rule's logic | The trail less the difference: seed 1, seed 2 | By the rule's logic | The painted less the trail: seed 1, seed 2 | By the rule's logic |
|---|---|---|---|---|---|---|---|
| 1001 (the working exam) | .044 | +.015, −.022 | not told apart | +.025, −.005 | not told apart | −.118, −.054 | behind |
| 3001 | .043 | +.008, −.027 | not told apart | +.027, +.045 | not told apart | −.103, −.057 | behind |
| 3002 | .035 | +.026, −.032 | not told apart | +.008, +.024 | not told apart | −.116, −.094 | behind |
| 3003 | .032 | +.024, −.048 | not told apart | −.005, +.061 | not told apart | −.105, −.077 | behind |
| the lives' own worlds | .076 | +.040, −.047 | not told apart | −.038, −.056 | not told apart | −.068, −.035 | not told apart |

**Question 1, the court** (the ball at dreamed tick 16):

| Exam | Its yardstick | The trail less the 8 frames: seed 1, seed 2 | By the rule's logic | The difference less the 8 frames: seed 1, seed 2 | By the rule's logic |
|---|---|---|---|---|---|
| 1001 (the working exam) | .030 | −.030, −.040 | behind | −.022, −.060 | not told apart |
| 3001 | .030 | −.038, −.042 | behind | −.031, −.050 | behind |
| 3002 | .030 | −.025, −.037 | not told apart | −.029, −.060 | not told apart |
| 3003 | .035 | −.017, −.040 | not told apart | +.000, −.058 | not told apart |

**Questions 2 to 4, the court:**

| Exam | Its yardstick | The difference less the 2 frames: seed 1, seed 2 | By the rule's logic | The trail less the difference: seed 1, seed 2 | By the rule's logic | The painted less the trail: seed 1, seed 2 | By the rule's logic |
|---|---|---|---|---|---|---|---|
| 1001 (the working exam) | .030 | −.009, −.022 | not told apart | −.008, +.020 | not told apart | −.072, −.073 | behind |
| 3001 | .030 | −.007, −.000 | not told apart | −.007, +.009 | not told apart | −.074, −.069 | behind |
| 3002 | .030 | +.000, −.017 | not told apart | +.004, +.023 | not told apart | −.079, −.080 | behind |
| 3003 | .035 | −.001, −.004 | not told apart | −.017, +.019 | not told apart | −.077, −.076 | behind |

- **The fast discs: the working exam's "not told apart" for the trail is the outlier.** On the three other exams both arms with one frame and a movement image read "behind" the 8 frames: the trail by .042 to .063 on seed 1 and .150 to .171 on seed 2, the difference by .050 to .081 and .195 to .211. On the lives' own worlds the trail reads "behind" as well (.105 and .318) and the difference "not told apart" (.066 and .262, with a yardstick of .076 there).
- **The court: at dreamed tick 16 the verdict changes with the exam.** The trail reads "behind" on two exams and "not told apart" on two; the difference "behind" on one (exam 3001, by .0306 against .0300) and "not told apart" on three. On three of the four exams the yardstick is the plan's floor of .03, not a measured difference. What holds on all four: on seed 2 both arms are .04 to .06 under the 8 frames.
- **Questions 2 and 3 read "not told apart" on every exam and at home.** Question 3 leans to the trail on seed 2 on the other exams (+.024 to +.061; on seed 1 +.027 to −.005).
- **Question 4 reads "behind" on every exam in both worlds.** On the lives' own worlds the painted arm is under the computed one by .068 and .035, inside the yardstick of .076 there.

## 5. Read beside the rule

All of these were named in the plan before the lives unless said otherwise. A cell holds seed 1's two runs, then seed 2; the mean over the six checkpoints of the second half.

### The slow discs: the poison

| Number | 8 frames | 2 frames | frame + difference | frame + trail | frame + trail, painted |
|---|---|---|---|---|---|
| poison held at dreamed tick 4 | .938, .932; .950 | .673, .694; .767 | .730, .715; .792 | .928, .927; .919 | .919, .932; .901 |
| poison held at dreamed tick 8 | .685, .674; .726 | .235, .236; .313 | .285, .253; .305 | .636, .639; .608 | .507, .530; .450 |
| poison held at dreamed tick 16 | .250, .260; .278 | .072, .064; .079 | .090, .067; .085 | .224, .235; .214 | .114, .126; .086 |
| poison: dreamed ticks held, of the first 16 | 10.30, 10.31; 10.79 | 5.92, 5.91; 6.73 | 6.46, 6.09; 6.72 | 9.99, 9.97; 9.65 | 8.40, 8.71; 7.83 |
| poison: whole ticks held in most dreams | 10.50, 10.17; 11.00 | 4.50, 4.67; 5.50 | 5.17, 4.50; 5.50 | 9.67, 9.50; 9.00 | 7.50, 7.67; 7.00 |
| poison: the way gone by dreamed tick 8, of the true way | .878, .882; .923 | .547, .547; .667 | .604, .567; .680 | .896, .885; .894 | .813, .838; .740 |
| poison: off its heading, px a tick | .173, .176; .163 | .354, .348; .326 | .328, .330; .321 | .193, .191; .205 | .203, .207; .190 |
| poison not found at all at dreamed tick 16 | .010, .007; .015 | .133, .135; .102 | .107, .116; .099 | .009, .011; .027 | .125, .063; .067 |

The floors at dreamed tick 8: a frame held still .023, a ruler through the last two frames as seen .750, through the last eight .668.

- **The trail holds the poison far better than the difference or 2 frames, and a little under the 8 frames.** At dreamed tick 8 the trail is .351, .386 and .303 above the difference and .049, .035 and .118 under the 8 frames. The trail is above the difference at every one of the six checkpoints of the second half in all three lives (by .19 to .49), and under the 8 frames at 14 of the 18.
- **The same on every exam and on the lives' own worlds** (a cell: seed 1, seed 2; the rule's logic with that exam's own yardstick for the poison):

| Exam | Its yardstick | The trail less the 8 frames: seed 1, seed 2 | By the rule's logic | The trail less the difference: seed 1, seed 2 | By the rule's logic | The difference less the 2 frames: seed 1, seed 2 | By the rule's logic |
|---|---|---|---|---|---|---|---|
| 1001 (the working exam) | .033 | −.042, −.118 | behind | +.369, +.303 | ahead | +.034, −.008 | not told apart |
| 3001 | .041 | −.031, −.108 | not told apart | +.382, +.293 | ahead | +.019, +.004 | not told apart |
| 3002 | .035 | −.052, −.114 | behind | +.381, +.311 | ahead | +.034, −.002 | not told apart |
| 3003 | .032 | −.045, −.092 | behind | +.377, +.317 | ahead | +.014, +.004 | not told apart |
| the lives' own worlds | .042 | −.060, −.150 | behind | +.423, +.279 | ahead | +.022, −.021 | not told apart |

- In every reading the trail is above the difference by .28 to .42, and under the 8 frames by .03 to .06 on seed 1 and by .09 to .15 on seed 2. At dreamed tick 16 the trail's lag behind the 8 frames is .004 to .026 on seed 1 and .06 to .10 on seed 2 on the four exams (.036 and .112 on the lives' own worlds).
- **What the difference loses is the pace, the heading, and discs outright.** With the difference or 2 frames a dreamed poison disc on its course has gone .55 to .68 of its true way by dreamed tick 8 and is off its heading by .32 to .35 px a tick; with the trail .89 to .90 and .19 to .21, as with 8 frames (.88 to .92 and .16 to .18). At dreamed tick 16 a poison disc is not found at all in .107, .116 and .099 of the cases with the difference, against .009, .011 and .027 with the trail.
- **Further readings by the independent reader, not made again here:** by a centre rule the poison is held at dreamed tick 8 in .620, .610 and .594 of the cases with the trail against .268, .231 and .290 with the difference; in each third of the exam's poison sizes in each life the trail is ahead by .28 at least; and without the project's reader (the dream's bright pixels near the disc's true place against the disc's own) .604, .601 and .597 against .271, .232 and .288 (the 8 frames .656, .635 and .708).
- The rule's number is the food, and by it question 3 (the trail against the difference) reads "not told apart". The poison at dreamed ticks 8 and 16 was named in the plan as a number to read beside; the pace, the heading and the discs not found were not, and are reported as found afterwards.
- Two frames do hold a slow disc's course for a reader that knows the disc: a ruler through the last two frames as seen holds the poison at dreamed tick 8 in .750 of the cases. The nets with 2 pictures of the present do not get it out, or do not keep it in a dream; section 7 looks at why the trail does.

### The fast discs

| Number | 8 frames | 2 frames | frame + difference | frame + trail | frame + trail, painted |
|---|---|---|---|---|---|
| food held at dreamed tick 16 | .138, .140; .189 | .116, .107; .081 | .122, .115; .082 | .151, .133; .105 | .096, .088; .076 |
| food: dreamed ticks held, of the first 16 | 8.37, 8.75; 8.98 | 8.08, 7.92; 7.15 | 8.27, 8.02; 6.90 | 8.55, 8.35; 7.27 | 7.29, 7.18; 6.54 |
| food: whole ticks held in most dreams | 7.67, 8.17; 9.17 | 7.33, 7.00; 6.50 | 7.67, 7.00; 6.33 | 7.67, 7.67; 6.33 | 6.17, 6.00; 5.67 |
| food lost outright at dreamed tick 8 | .001, .001; .014 | .001, .002; .015 | .001, .001; .023 | .002, .001; .014 | .003, .008; .019 |
| food: the way gone by dreamed tick 8, of the true way | .907, .928; .921 | .904, .900; .874 | .906, .897; .863 | .936, .931; .920 | .875, .879; .853 |
| food: off its heading, px a tick | .249, .234; .192 | .264, .268; .272 | .256, .269; .282 | .264, .275; .309 | .306, .310; .339 |
| next-frame skill (the first dreamed tick) | .295, .315; .352 | .291, .287; .347 | .318, .298; .327 | .376, .365; .348 | .418, .434; .377 |

**By dreamed tick, the trail less the 8 frames, on every exam** (a cell: seed 1, seed 2, and what the rule's logic makes of it at that tick):

| Exam | Dreamed tick 4 | Dreamed tick 8 | Dreamed tick 12 | Dreamed tick 16 |
|---|---|---|---|---|
| 1001 (the working exam) | +.003, −.026: not told apart | −.025, −.204: not told apart | −.003, −.151: not told apart | +.003, −.085: not told apart |
| 3001 | −.024, −.003: not told apart | −.054, −.150: behind | −.010, −.118: not told apart | +.003, −.064: not told apart |
| 3002 | −.026, −.023: not told apart | −.042, −.171: behind | −.013, −.149: not told apart | −.008, −.079: not told apart |
| 3003 | −.045, −.027: not told apart | −.063, −.150: behind | −.022, −.092: not told apart | −.011, −.059: not told apart |
| the lives' own worlds | −.066, −.057: behind | −.105, −.318: behind | −.044, −.210: not told apart | −.027, −.113: not told apart |

- **On seed 1 the trail's lag is at dreamed ticks 4 to 8 and gone by tick 16.** On the four exams it is +.003 to −.045 at dreamed tick 4, −.025 to −.063 at tick 8, −.003 to −.022 at tick 12 and +.003 to −.011 at tick 16. The 8 frames' input holds real frames up to dreamed tick 8 and none after (section 2): on seed 1 the lag lies where the window still shows the dream a real frame. For question 3 at dreamed tick 16, which the plan asked to be read: the trail is .02 to .03 above the difference for the food on both seeds on all four exams, inside the plan's floor of .03 but for one exam.
- **On seed 2 the gap is large and it is not steady.** The food at dreamed tick 8 by checkpoint:

| Seed 2: food held at dreamed tick 8 | 35k | 40k | 45k | 50k | 55k | 60k |
|---|---|---|---|---|---|---|
| the working exam, 8 frames | .619 | .561 | .613 | .619 | .529 | .613 |
| the working exam, 2 frames | .396 | .402 | .371 | .357 | .443 | .523 |
| the working exam, frame + difference | .445 | .369 | .359 | .373 | .449 | .365 |
| the working exam, frame + trail | .275 | .344 | .482 | .580 | .480 | .168 |
| the working exam, frame + trail, painted | .244 | .248 | .436 | .473 | .488 | .119 |
| exam 3001, 8 frames | .520 | .502 | .543 | .523 | .432 | .543 |
| exam 3001, 2 frames | .369 | .326 | .322 | .270 | .359 | .408 |
| exam 3001, frame + difference | .377 | .279 | .314 | .291 | .350 | .283 |
| exam 3001, frame + trail | .256 | .291 | .512 | .512 | .439 | .152 |
| exam 3001, frame + trail, painted | .209 | .223 | .428 | .432 | .439 | .092 |

- The trail's life is near the 8 frames' at 50,000 and 55,000 ticks (on exam 3001 at 45,000 too) and far under them at 35,000, 40,000 and 60,000. The painted arm, born with the same weights and given the same trail, moves with it. At the last checkpoint the difference arm falls as well (.449 to .365), while the 2 frames and the 8 frames rise.
- **Seed 2's gap is not on every size of disc.** The exam's food discs in three groups of size (the project's reader, from the stored arrays; seed 1's own food discs are 9.5 and 10.9 px, seed 2's 8.8 and 8.9 px):

| Arm | Food discs under 9 px (224 of the exam's 512) | Food discs of 9 to under 10.5 px (224 of the exam's 512) | Food discs of 10.5 px and more (64 of the exam's 512) |
|---|---|---|---|
| 8 frames | .449, .502; .709 | .558, .582; .615 | .534, .555; .107 |
| 2 frames | .447, .420; .517 | .494, .470; .410 | .497, .458; .081 |
| frame + difference | .475, .438; .520 | .505, .447; .366 | .547, .526; .047 |
| frame + trail | .488, .475; .411 | .524, .507; .397 | .516, .508; .279 |
| frame + trail, painted | .353, .331; .358 | .422, .407; .356 | .391, .424; .177 |

- No life of seed 2 holds the exam's largest food discs well. Its 8-frame life holds them in .107 of the cases, where its trail arm has .279; the 8 frames' lead on seed 2 lies on the discs under 10.5 px (.709 and .615 against .411 and .397). One run a life, and no cause is known.
- **Is seed 2's gap the 8 frames doing well or the others doing badly?** On the lives' own worlds it is the 8 frames:

| Number, on the life's own world after its last tick | 8 frames | 2 frames | frame + difference | frame + trail | frame + trail, painted |
|---|---|---|---|---|---|
| food held at dreamed tick 8 | .548, .540; .767 | .436, .440; .552 | .516, .440; .505 | .448, .431; .449 | .350, .393; .414 |
| poison held at dreamed tick 8 | .786, .784; .803 | .283, .277; .396 | .323, .281; .375 | .720, .730; .654 | .556, .585; .514 |
| next-frame skill | .831, .829; .859 | .764, .766; .784 | .777, .776; .793 | .791, .786; .820 | .771, .774; .813 |

- Seed 2's 8-frame life holds its own food at dreamed tick 8 in .767 of the cases where seed 1's two runs have .548 and .540, while the computed arms with two pictures are alike on both seeds (.43 to .52 on seed 1, .45 to .55 on seed 2). On the exam it is both (the 8 frames .592 against .507 and .544; the others .39 to .42 against .45 to .51).
- **vm-00140's life of seed 2 cannot settle it:** it is the same life again (the same net, seed and birth: its own picture is within .002 of this life's at every stretch looked at, and it holds the exam's food at dreamed tick 8 in .631 of the cases at 60,000 ticks where this life has .613). A third seed would.

### The next frame

Next-frame skill is the first dreamed tick, where every arm's input is wholly real.

- **It does not go with the dream.** On the working exam, seed 1, the trail's is above the 8 frames' (.376 and .365 against .295 and .315) and the painted arm's is the highest of all (.418 and .434); on seed 2 they are level but for the painted arm (.377 against .348 to .352).
- **It falls through the life on seed 1 in the arms without a trail, and nowhere else** (the first report said "in every arm"):

| Arm | The discs: next-frame skill on the exam, the first six checkpoints to the last six | The court: the same |
|---|---|---|
| 8 frames | .387 to .295, .394 to .315; .366 to .352 | .416 to .568, .398 to .562; .359 to .561 |
| 2 frames | .369 to .291, .369 to .287; .321 to .347 | .278 to .370, .291 to .373; .248 to .349 |
| frame + difference | .363 to .318, .357 to .298; .347 to .327 | .272 to .414, .292 to .438; .234 to .384 |
| frame + trail | .370 to .376, .372 to .365; .366 to .348 | .428 to .423, .446 to .468; .345 to .461 |
| frame + trail, painted | .394 to .418, .386 to .434; .406 to .377 | .396 to .429, .417 to .452; .365 to .433 |

- **On every exam the trail arm's next frame of new discs is above the difference arm's on both seeds** (+.02 to +.06), and above the 8 frames' on both seeds on three exams of four. On the lives' own worlds the 8 frames are ahead by .04 (a cell: seed 1, seed 2):

| Exam | Its yardstick | The trail less the 8 frames: seed 1, seed 2 | By the rule's logic | The trail less the difference: seed 1, seed 2 | By the rule's logic | The painted less the trail: seed 1, seed 2 | By the rule's logic |
|---|---|---|---|---|---|---|---|
| 1001 (the working exam) | .030 | +.066, −.004 | not told apart | +.062, +.022 | not told apart | +.055, +.029 | not told apart |
| 3001 | .030 | +.050, +.026 | not told apart | +.045, +.038 | ahead | +.038, +.025 | not told apart |
| 3002 | .030 | +.054, +.027 | not told apart | +.054, +.037 | ahead | +.041, +.033 | ahead |
| 3003 | .030 | +.039, +.016 | not told apart | +.021, +.030 | not told apart | +.035, +.037 | ahead |
| the lives' own worlds | .030 | −.042, −.039 | behind | +.012, +.026 | not told apart | −.015, −.007 | not told apart |

- This CNN's next-frame skill on new discs is low in every arm (.29 to .43, where on its own world it is .76 to .86): it repaints a new disc toward the size of its own (vm-00140). So on the exam this number measures the meeting with new discs more than the first step.

### The court

| Number | 8 frames | 2 frames | frame + difference | frame + trail | frame + trail, painted |
|---|---|---|---|---|---|
| ball held at dreamed tick 1 | .951, .951; .960 | .865, .867; .825 | .871, .866; .782 | .902, .882; .902 | .906, .912; .909 |
| ball held at dreamed tick 4 | .558, .539; .563 | .483, .472; .394 | .468, .460; .369 | .466, .501; .470 | .288, .261; .229 |
| ball held at dreamed tick 8 | .286, .278; .288 | .260, .214; .175 | .231, .235; .174 | .237, .230; .220 | .074, .068; .041 |
| ball: dreamed ticks held, of the first 16 | 5.93, 5.79; 6.01 | 5.23, 4.81; 4.23 | 4.94, 4.98; 3.91 | 5.02, 5.14; 4.87 | 3.06, 2.87; 2.62 |
| ball: whole ticks held in most dreams | 4.00, 3.83; 4.00 | 3.50, 3.50; 2.67 | 3.17, 3.17; 2.17 | 3.17, 3.17; 3.33 | 2.17, 2.00; 1.83 |
| ball lost outright at dreamed tick 16 | .332, .355; .357 | .459, .489; .541 | .464, .450; .608 | .403, .396; .437 | .792, .829; .875 |
| ball: the way gone by dreamed tick 8, of the true way | .934, .932; .938 | .911, .918; .912 | .906, .919; .922 | .929, .923; .949 | .918, .951; .954 |
| paddle held at dreamed tick 8 | .663, .719; .702 | .617, .570; .536 | .505, .598; .568 | .559, .560; .666 | .625, .605; .544 |
| paddle held at dreamed tick 16 | .424, .444; .439 | .436, .389; .347 | .309, .405; .408 | .366, .376; .483 | .467, .414; .305 |
| valid frames at dreamed tick 8 | .579, .551; .449 | .258, .175; .240 | .292, .383; .349 | .351, .449; .376 | .413, .444; .554 |
| next-frame skill (the first dreamed tick) | .568, .562; .561 | .370, .373; .349 | .414, .438; .384 | .423, .468; .461 | .429, .452; .433 |

**By dreamed tick, the trail less the 8 frames, on every exam** (a cell: seed 1, seed 2, and what the rule's logic makes of it at that tick):

| Exam | Dreamed tick 1 | Dreamed tick 2 | Dreamed tick 4 | Dreamed tick 8 |
|---|---|---|---|---|
| 1001 (the working exam) | −.059, −.058: behind | −.110, −.121: behind | −.065, −.093: behind | −.048, −.068: behind |
| 3001 | −.056, −.034: not told apart | −.102, −.109: behind | −.064, −.097: behind | −.034, −.070: behind |
| 3002 | −.057, −.039: behind | −.098, −.102: behind | −.066, −.096: behind | −.034, −.068: behind |
| 3003 | −.057, −.043: behind | −.090, −.104: behind | −.054, −.080: behind | −.032, −.031: behind |

- **The 8 frames are ahead from the first dreamed tick to the eighth, on every exam.** The difference is further behind than the trail at every one of these ticks (by .07 to .09 on seed 1 and .15 to .21 on seed 2 at dreamed tick 1, by .15 to .18 and .25 to .27 at tick 2). Next-frame skill is .56 with 8 frames against .35 to .47.
- **At the first dreamed tick the gap is balls not painted at all:**

| The court, dreamed tick 1 | 8 frames | 2 frames | frame + difference | frame + trail | frame + trail, painted |
|---|---|---|---|---|---|
| ball not painted at all | .041, .042; .030 | .114, .110; .137 | .104, .107; .201 | .074, .094; .068 | .064, .061; .064 |
| ball painted but more than 2 px off | .009, .007; .010 | .021, .023; .038 | .025, .027; .017 | .024, .023; .031 | .030, .027; .027 |

- A frame held still holds every ball at that tick (1.000), so there a prediction with two pictures does worse than none: the net leaves the ball out of its first dreamed frame in .06 to .20 of the cases (with 8 frames .03 to .04) and paints it more than 2 px off in .02 to .04 (.01).
- **Among the arms with 2 pictures the trail is ahead of the difference early in the dream.** At dreamed tick 2 on both seeds on all four exams (+.05 to +.08 on seed 1, +.14 to +.17 on seed 2); at dreamed ticks 4 and 8 on seed 2 (+.10 to +.13 and +.05 to +.07), where on seed 1 it is +.02 to +.04 and level.
- **The floors** (named in the plan): a ruler through the last two frames as seen holds the ball in .206 of the cases at dreamed tick 8 and .088 at tick 16, a ruler through the last eight in .649 and .292. The computed arms with two pictures sit at the ruler through two frames at dreamed ticks 8 and 16 (.17 to .26 and .07 to .13); the 8 frames are far under the ruler through eight (.28 to .29 and .11 to .13).
- **The paddle** is held at dreamed tick 8 in .66 to .72 of the cases with 8 frames and in .51 to .67 with two pictures, with no order among those arms that both seeds share.
- **The explicit difference against 2 plain frames, beside the rule's number.** The court's next frame is a little better with the explicit difference in all three lives on all four exams (about +.05 on seed 1 and +.03 on seed 2). That is inside the yardstick only because the trail arm's two runs differ by .045 there; two runs of the 2-frame arm differ by .003. Valid frames at dreamed tick 8 are more with the difference on both seeds on every exam (+.08 to +.12; over the exam's own yardstick on the working exam only). The other way: the ball is held for fewer whole ticks (3.17, 3.17 and 2.17 against 3.50, 3.50 and 2.67). In the disc world the poison at dreamed tick 4 is a little higher with the difference on both seeds on every exam (+.01 to +.04). None of it is large, and the plan had expected none: a CNN's first layer can take a difference by itself.
- **No arm dreams the court well.** With 8 frames the ball is held in most dreams for 4 whole ticks, where the transformer on patches holds it for 9 to 11 (vm-00120) and the rounded frame code for 18 (vm-00135). A CNN that learns from the newest tick alone had not lived in the court before.

### The first 30,000 ticks, and each life's own picture

| Arm | The discs: food at dreamed tick 8 | The court: ball at dreamed tick 16 |
|---|---|---|
| 8 frames | .377, .397; .293 | .083, .087; .089 |
| 2 frames | .364, .376; .233 | .072, .063; .061 |
| frame + difference | .408, .363; .234 | .086, .075; .089 |
| frame + trail | .312, .317; .293 | .082, .069; .087 |
| frame + trail, painted | .150, .167; .201 | .019, .014; .003 |

In the first half of the disc lives the trail arm is a little behind the other arms on seed 1 and level with the 8 frames on seed 2; the painted arm is far behind on both.

| Arm | The discs: own picture against copy, ticks 30k to 60k | The court: the same | Parameters | Minutes a life (discs and court, five at once) |
|---|---|---|---|---|
| 8 frames | .831, .831; .848 | .734, .734; .734 | 964,896 | 23 and 13 |
| 2 frames | .780, .780; .777 | .674, .674; .677 | 963,168 | 23 and 13 |
| frame + difference | .780, .779; .780 | .677, .678; .668 | 963,168 | 23 and 13 |
| frame + trail | .793, .793; .817 | .693, .695; .701 | 963,168 | 23 and 14 |
| frame + trail, painted | .790, .790; .815 | .746, .744; .740 | 964,257 | 25 and 15 |

The life's own picture is its picture of each tick's frame on its own world, made from real inputs before it learns from the frame (skill against copying the last frame: 1 is perfect, 0 is copy).

- In the disc world the 8 frames are ahead.
- In the court the painted arm's own picture is the highest of all (.746, .744 and .740; the 8 frames .734), and .05 above the computed trail's (.693, .695 and .701).
- Among the computed arms with 2 pictures the trail is a little ahead of the difference and of 2 frames, which are level.
- All arms cost the same to run: the net is the same but for its first layer (and the painted arm's last).

By the life's ticks (named in the plan):

| The life's own picture against copy | Ticks 1 to 5,000 | Ticks 5,001 to 10,000 | Ticks 10,001 to 30,000 | Ticks 30,001 to 60,000 |
|---|---|---|---|---|
| the discs, 8 frames | .543, .543; .591 | .734, .733; .774 | .798, .797; .820 | .831, .831; .848 |
| the discs, 2 frames | .494, .494; .370 | .687, .686; .710 | .746, .746; .751 | .780, .780; .777 |
| the discs, frame + difference | .500, .500; .368 | .689, .688; .718 | .746, .746; .755 | .780, .779; .780 |
| the discs, frame + trail | .404, .405; .280 | .628, .627; .671 | .734, .735; .767 | .793, .793; .817 |
| the discs, frame + trail, painted | .413, .413; .212 | .657, .658; .693 | .741, .742; .766 | .790, .790; .815 |
| the court, 8 frames | .424, .424; .435 | .636, .635; .650 | .693, .690; .686 | .734, .734; .734 |
| the court, 2 frames | .432, .432; .238 | .642, .639; .635 | .664, .664; .668 | .674, .674; .677 |
| the court, frame + difference | .430, .431; .269 | .633, .632; .640 | .656, .663; .677 | .677, .678; .668 |
| the court, frame + trail | .300, .301; .209 | .585, .580; .623 | .666, .664; .666 | .693, .695; .701 |
| the court, frame + trail, painted | −.949, −.949; −.123 | .660, .664; .670 | .707, .708; .712 | .746, .744; .740 |

Every arm is far above copy on its own world within the first 10,000 ticks. The arms with a trail start more slowly, the painted one in the court far under copy in its first 5,000 ticks; they catch up between 10,000 and 30,000 ticks and are ahead of the other arms with 2 pictures in the second half.

### By dreamed tick

![The share held by dreamed tick](images/held_by_tick.png)

The share held within 2 px by dreamed tick, the mean over the checkpoints of the second half; left seed 1 (the mean of its two runs), right seed 2. The dotted line is a ruler through the last two frames as seen.

| Thing and arm | Tick 1 | Tick 2 | Tick 4 | Tick 8 | Tick 12 | Tick 16 | Tick 24 | Tick 32 |
|---|---|---|---|---|---|---|---|---|
| food, 8 frames | 1.00; .99 | .97; .91 | .87; .81 | .53; .59 | .26; .35 | .14; .19 | .06; .07 | .03; .02 |
| food, 2 frames | 1.00; .99 | .98; .90 | .87; .76 | .46; .42 | .22; .18 | .11; .08 | .04; .03 | .02; .01 |
| food, frame + difference | .99; .99 | .97; .88 | .87; .74 | .47; .39 | .24; .17 | .12; .08 | .04; .03 | .02; .01 |
| food, frame + trail | 1.00; .99 | .99; .93 | .87; .78 | .50; .39 | .26; .20 | .14; .10 | .06; .04 | .03; .02 |
| food, frame + trail, painted | .99; .99 | .97; .92 | .81; .71 | .38; .33 | .18; .16 | .09; .08 | .03; .03 | .02; .01 |
| poison, 8 frames | 1.00; 1.00 | 1.00; 1.00 | .93; .95 | .68; .73 | .42; .46 | .26; .28 | .10; .12 | .05; .06 |
| poison, 2 frames | 1.00; 1.00 | .99; .99 | .68; .77 | .24; .31 | .11; .16 | .07; .08 | .04; .04 | .04; .03 |
| poison, frame + difference | 1.00; 1.00 | .99; 1.00 | .72; .79 | .27; .31 | .14; .15 | .08; .08 | .04; .05 | .04; .04 |
| poison, frame + trail | 1.00; 1.00 | 1.00; 1.00 | .93; .92 | .64; .61 | .39; .36 | .23; .21 | .09; .08 | .05; .05 |
| poison, frame + trail, painted | 1.00; 1.00 | 1.00; .99 | .93; .90 | .52; .45 | .24; .18 | .12; .09 | .05; .04 | .03; .03 |
| ball, 8 frames | .95; .96 | .84; .85 | .55; .56 | .28; .29 | .18; .18 | .12; .13 | .07; .08 | .04; .05 |
| ball, 2 frames | .87; .82 | .69; .64 | .48; .39 | .24; .18 | .15; .12 | .11; .09 | .06; .04 | .04; .03 |
| ball, frame + difference | .87; .78 | .68; .59 | .46; .37 | .23; .17 | .16; .11 | .10; .07 | .05; .03 | .03; .02 |
| ball, frame + trail | .89; .90 | .73; .72 | .48; .47 | .23; .22 | .15; .14 | .09; .09 | .05; .04 | .03; .02 |
| ball, frame + trail, painted | .91; .91 | .61; .60 | .27; .23 | .07; .04 | .04; .03 | .02; .02 | .01; .00 | .00; .00 |

A cell: seed 1 (the mean of its two runs); seed 2.

![The rule's number by the life's ticks](images/by_life.png)

One checkpoint is a sample (vm-00142): every arm's number swings by its ticks. On seed 2 the trail's two arms fall at the last checkpoint (.168 and .119 at 60,000 ticks from .480 and .488 at 55,000), and the difference arm falls there too (.365 from .449). With that checkpoint left out the trail is still .156 under the 8 frames on seed 2.

## 6. Painted or computed (the owner's question)

By the rule the painted arm is behind the computed one in both worlds, on every exam. Two looks at its checkpoints say where the loss lies (the first found afterwards; the second named in the plan).

**The same weights, dreamed with the trail computed** (`exp_00150/scratch/painted150.py feed`: the second output is not used in the dream; the next trail is made from the dreamed frame by the arithmetic, as in the computed arm):

| Number | Painted, dreamed as it lived (its painted trail fed back) | The same weights, the trail computed in the dream | The computed arm (frame + trail) |
|---|---|---|---|
| the discs: food held at dreamed tick 8 | .388, .376; .335 | .481, .481; .398 | .507, .493; .388 |
| the discs: poison held at dreamed tick 8 | .507, .530; .450 | .654, .663; .624 | .636, .639; .608 |
| the court: ball held at dreamed tick 4 | .288, .261; .229 | .503, .502; .459 | .466, .501; .470 |
| the court: ball held at dreamed tick 8 | .074, .068; .041 | .246, .235; .220 | .237, .230; .220 |
| the court: ball held at dreamed tick 16 | .027, .017; .015 | .117, .124; .093 | .089, .098; .088 |
| the discs: next-frame skill | .418, .434; .377 | .418, .434; .377 | .376, .365; .348 |
| the court: next-frame skill | .429, .452; .433 | .429, .452; .433 | .423, .468; .461 |

- **The loss is in feeding the painted trail back, not in the net's picture of the next frame.** With the trail computed in the dream the painted arm's weights hold the food, the poison and the ball as well as the arm that never painted a trail.
- **Painting the trail goes with a better next frame of new discs, not with a better first step as such.** Its next-frame skill on new discs is above the computed arm's in all three lives on the working exam (by .042, .069 and .029) and on the three other exams (+.035 to +.041 on seed 1, +.025 to +.037 on seed 2; the table in section 5). It is the same number with either dream, since the first dreamed frame is painted from real inputs. But on the lives' own discs, with the same frozen weights, it is the other way (−.015 and −.007), and the life's own picture is level (.790, .790 and .815 against .793, .793 and .817). So the lead lies in the meeting with new discs. The first report read it as a help to "the net's first step", which the lives' own worlds do not bear out.
- **The court is the mirror:** no lead on the exam (−.005 and −.028), and the life's own picture .05 higher with the second output in every life (section 5).

**How far the painted trail is from the arithmetic one** (`painted150.py gap`; rms over the frame in grey levels, a movement image's 1 being 255 grey levels; the exam's 256 starts):

| Life | Painted against one step of the arithmetic, dreamed tick 1 | tick 8 | tick 16 | tick 32 | Against the trail computed all the way, tick 8 | tick 32 | The computed trail's own size, tick 1 | tick 8 | tick 32 |
|---|---|---|---|---|---|---|---|---|---|
| the discs, seed 1 | 5.5 | 5.6 | 5.7 | 5.9 | 7.3 | 7.8 | 20.7 | 20.1 | 19.3 |
| the discs, seed 1, second run | 5.3 | 5.5 | 5.5 | 5.7 | 7.1 | 7.7 | 20.7 | 20.0 | 19.1 |
| the discs, seed 2 | 5.3 | 4.2 | 4.1 | 3.9 | 5.4 | 5.4 | 19.8 | 18.5 | 18.2 |
| the court, seed 1 | 3.8 | 3.4 | 2.7 | 2.4 | 3.9 | 3.6 | 10.9 | 8.7 | 6.1 |
| the court, seed 1, second run | 3.8 | 3.1 | 2.7 | 2.0 | 3.5 | 3.0 | 10.8 | 8.2 | 5.5 |
| the court, seed 2 | 4.0 | 3.0 | 2.2 | 1.7 | 3.3 | 2.3 | 10.6 | 7.9 | 5.3 |

In the disc world the painted trail is off from one step of the arithmetic by 5.3 to 5.5 grey levels at the first dreamed tick. On seed 1 it stays there (5.3 to 5.9 up to dreamed tick 32; 7 to 8 against the trail computed all the way); on seed 2 it shrinks (4.2 at dreamed tick 8, 3.9 at tick 32; 5.4 all the way).

**The gap is where things move** (counted after the independent reading, `recount150_run.py gap`; a pixel is "still" where one step of the arithmetic gives under half a grey level):

| Life | Share of the pixels where the computed trail is nothing, dreamed tick 1 | The painted trail's gap there, grey levels rms (dreamed ticks 1 and 8) | Its gap where the trail is something | The computed trail's own size there | The still pixels' share of the squared gap |
|---|---|---|---|---|---|
| the discs, seed 1 | .492 | 1.3 and 1.8 | 7.6 and 7.5 | 29.0 and 28.1 | .027 and .047 |
| the discs, seed 1, second run | .492 | 1.3 and 1.7 | 7.4 and 7.4 | 29.0 and 28.0 | .029 and .045 |
| the discs, seed 2 | .496 | 1.6 and 1.0 | 7.3 and 6.2 | 28.0 and 27.8 | .044 and .034 |
| the court, seed 1 | .970 | 0.6 and 1.0 | 21.8 and 18.5 | 62.5 and 50.1 | .031 and .076 |
| the court, seed 1, second run | .970 | 0.4 and 0.6 | 21.8 and 18.1 | 62.0 and 48.9 | .012 and .042 |
| the court, seed 2 | .970 | 0.7 and 0.7 | 22.5 and 17.4 | 61.3 and 46.9 | .035 and .050 |

- Where the computed trail is nothing (half of the disc world's pixels, .97 of the court's) the painted one is off by 1 to 2 grey levels in the disc world and by 1 at most in the court. Those pixels carry 1 to 8 hundredths of the squared gap.
- Where the trail is something the painted one is off by 6 to 8 grey levels of the trail's own 28 to 29 there in the disc world (about a quarter), and by 17 to 23 of 47 to 63 in the court (over a third).
- The first report took a part of the gap to be the 33 bins' decoding in the still parts of the frame, from a measurement of the code's reader on the pilot's young weights (3.8 grey levels where the real image is 0). At the scored checkpoints that part is small.

**So, to the owner's question:** yes, the net can predict the next frame and the next movement image, and it costs the next frame nothing; but in a dream the movement image that goes back in should be the one the arithmetic gives from the dreamed frames, not the one the net painted.

## 7. Why the trail holds the slow discs (looks found afterwards, no new life)

The first report gave an account here that said more than its looks showed ("not the rounding, either way"; "in good part the real past"). The independent reader took both looks further. Its sweeps were made again with the project's scoring (`exp_00150/scratch/mech150.py`, `recount150_run.py`; the checkpoints of the second half, the working exam), and what follows is the account that the looks bear.

### The past the trail needs is the last four real frames

The trail arm dreamed from a trail built from its last N real frames only. N = 2 is the first report's "trail with no past": the plain difference of the last two real frames, which is what the difference arm is given.

| Real frames the trail is built from at the dream's start | Poison held at dreamed tick 8 | Poison: the way gone by dreamed tick 8 | Food held at dreamed tick 8 | Next-frame skill |
|---|---|---|---|---|
| 2 (the first report's look) | .458, .462; .368 | .830, .825; .745 | .525, .537; .376 | .305, .298; .276 |
| 3 | .578, .584; .527 | .908, .897; .884 | .529, .510; .408 | .324, .323; .316 |
| 4 | .632, .620; .589 | .918, .907; .923 | .530, .512; .400 | .336, .335; .318 |
| 6 | .635, .640; .614 | .911, .901; .926 | .519, .505; .389 | .375, .368; .338 |
| 8 | .640, .652; .619 | .904, .895; .919 | .532, .514; .401 | .377, .367; .347 |
| 64 (as scored) | .636, .639; .608 | .896, .885; .894 | .507, .493; .388 | .376, .365; .348 |
| the difference arm as scored (its input holds 2 frames) | .285, .253; .305 | .604, .567; .680 | .497, .453; .394 | .318, .298; .327 |

- **With the last four real frames the trail arm dreams the poison as with its whole past;** with three it has about two thirds of the loss back.
- The food does not move with N. The next frame does: a trail of few frames is an input the net has hardly met, and its first dreamed frame is as the lives' only with six frames and more.

### The look with two frames costs more than the past gives, where that can be checked

| The court | Frame + trail as scored | Its trail built from the last 2 real frames only | Frame + difference as scored |
|---|---|---|---|
| ball not painted at all at dreamed tick 1 | .074, .094; .068 | .352, .313; .256 | .104, .107; .201 |
| ball held at dreamed tick 1 | .902, .882; .902 | .589, .624; .665 | .871, .866; .782 |
| ball held at dreamed tick 4 | .466, .501; .470 | .349, .384; .343 | .468, .460; .369 |
| next-frame skill | .423, .468; .461 | .216, .249; .185 | .414, .438; .384 |

- In the court on seed 1 the trail gives nothing over the difference at dreamed tick 4 (.466 and .501 against .468 and .460), yet the look with two frames takes .12 away (.349 and .384).
- At the first dreamed tick the trail arm with a trail of two frames does not paint the ball at all in .352, .313 and .256 of the cases. With its past that is .074, .094 and .068, and the difference arm, which is given exactly that input in its life, has .104, .107 and .201.
- So the first report's "in good part the real past" rested on an input that by itself breaks the dream; its own caveat ("an upper bound") was not a formality. What the sweep does show: the trail's lead needs no more of the past than four frames.

### Rounding the trail to whole grey levels tests only fractions of a grey level

A trail's own steps are tens of grey levels (a disc's contrast is 73, and each tick back counts .8 times less). The trail arm dreamed with its trail rounded at every dreamed tick, more and more coarsely:

| The trail rounded at every dreamed tick to multiples of | Poison held at dreamed tick 8 | Poison at dreamed tick 16 | Poison: the way gone by dreamed tick 8 | Food held at dreamed tick 8 | Food at dreamed tick 16 |
|---|---|---|---|---|---|
| not rounded (as scored) | .636, .639; .608 | .224, .235; .214 | .896, .885; .894 | .507, .493; .388 | .151, .133; .105 |
| 1 grey level (the first report's look) | .644, .638; .608 | .224, .237; .215 | .897, .885; .895 | .515, .494; .386 | .150, .135; .104 |
| 8 grey levels | .616, .610; .558 | .174, .171; .116 | .861, .851; .833 | .495, .480; .361 | .144, .124; .081 |
| 16 grey levels | .578, .572; .536 | .064, .048; .034 | .800, .788; .781 | .491, .480; .365 | .110, .105; .036 |
| 32 grey levels | .261, .220; .222 | .021, .018; .018 | .595, .578; .577 | .056, .041; .124 | .010, .013; .012 |

- Rounded to whole grey levels the trail dreams as unrounded (the first report's look).
- **Rounded to 8 and 16 grey levels the slow discs give way first.** The poison at dreamed tick 16 falls from .22, .24 and .21 to .17, .17 and .12 and to .06, .05 and .03, and its pace falls with it; the food at dreamed tick 8 stays (.51, .49 and .39; .50, .48 and .36; .49, .48 and .37). At 32 grey levels both are lost.
- So "a place to keep a part of a pixel" (vm-00141) is not ruled out, as the first report had it: the trail's graded values may be that place, and whole grey levels are fine enough to keep it.

### The soft dream does not bring the slow discs back to the arms without a trail

Every dreamed pixel fed back as its expected value, not rounded (`dream_cnn.py score --decode mean`):

| Arm (seed 1's first run; seed 2) | Poison held at dreamed tick 8: sharp dream to soft dream | Poison: the way gone by dreamed tick 8 | Food held at dreamed tick 8 |
|---|---|---|---|
| 8 frames | .685 to .688; .726 to .745 | .878 to .876; .923 to .929 | .507 to .468; .592 to .570 |
| 2 frames | .235 to .236; .313 to .348 | .547 to .573; .667 to .707 | .474 to .433; .416 to .385 |
| frame + difference | .285 to .320; .305 to .340 | .604 to .656; .680 to .756 | .497 to .456; .394 to .368 |
| frame + trail | .636 to .634; .608 to .616 | .896 to .876; .894 to .901 | .507 to .408; .388 to .324 |

The poison at dreamed tick 8 goes from .235 to .236 and from .285 to .320 on seed 1, and from .313 to .348 and from .305 to .340 on seed 2.

### What none of these looks separates, and what was tried and not borne out

- A trail of few frames, or a coarse one, is also an input the net has hardly met. That holds for the reader's sweeps as for the first report's looks.
- A trail's real past is both a longer look at a slow disc's speed (5 ticks of a disc at .75 px a tick are 3.75 px, two frames are .75 px) and real information that stays in the input during the dream (section 2). The 8 frames have both as well.
- **Tried by the reader and not borne out** (its count, not made again here): that a dreamed slow disc stalls for the arms with two frames because nothing changes between two dreamed frames. Near a poison disc on its course no pixel changes in about 1% of the dreamed steps with 2 frames or the difference, as in the world itself.

## 8. The food by the centre rule and by the size of the exam's discs

The project's reader forgives a disc repainted at another size (vm-00145); the centre rule does not. Both were named in the plan for where two arms differ. The food at dreamed tick 8, the dreams made again (the reader's shares equal the stored ones in all 90 checkpoints); the exam has 224 and 288 food discs under 9 px and of 9 px and more.

| Arm | The project's reader | The centre rule | The reader: discs under 9 px | The reader: discs of 9 px and more | The centre rule: under 9 px | The centre rule: 9 px and more |
|---|---|---|---|---|---|---|
| 8 frames | .507, .544; .592 | .414, .438; .554 | .449, .502; .709 | .553, .576; .502 | .266, .302; .682 | .530, .543; .454 |
| 2 frames | .474, .447; .416 | .360, .338; .371 | .447, .420; .517 | .495, .468; .337 | .242, .228; .483 | .451, .424; .284 |
| frame + difference | .497, .453; .394 | .397, .361; .353 | .475, .438; .520 | .514, .465; .295 | .295, .262; .467 | .476, .438; .263 |
| frame + trail | .507, .493; .388 | .407, .389; .341 | .488, .475; .411 | .522, .507; .371 | .310, .298; .382 | .482, .461; .310 |
| frame + trail, painted | .388, .376; .335 | .325, .326; .298 | .353, .331; .358 | .415, .411; .317 | .231, .246; .341 | .397, .388; .264 |

- **The centre rule lowers every arm and changes no reading.** By it the trail is .028 under the 8 frames on seed 1 and .212 on seed 2 (the reader: .025 and .204), the difference .047 and .201 (.050 and .199), and the painted arm .073 and .044 under the computed one (.118 and .054).
- **Every life holds the sizes near its own better** (vm-00145): seed 1's lives (own food discs of 9.5 and 10.9 px) the discs of 9 px and more, seed 2's (8.8 and 8.9 px) the discs under 9 px.
- The first report said the 8 frames' lead on seed 2 "is on both groups". In three groups (section 5) it is not: the largest discs are held least by seed 2's 8-frame life. Seed 2 is one run an arm, so no split of it is read further.

## 9. What the independent readings found

**Of the code, beside the lives** (`exp_00150/review_code/report.md`): no error in the code the lives run. No frame of the answer reaches a picture (in the life, the exam's adapter or the dream); the movement image is the plan's in all three places to the last bits; the second output is taught the real next movement image; with the options off the file gives bit for bit what the committed file gave (12 short lives and 6 older checkpoints). It found:

- the real information each arm's input still holds in a dream, which the plan had wrong (section 2);
- two runs of an arm as near-copies and the 2-picture arms born alike (section 3): seed 2 was added and the rule changed on it;
- two tests that could not see what they were named for (what the second output is taught; whether the default path is as before): both written, with the reader's mutants as their check;
- three small faults in options not used here (`--save_every 0`, an odd `--bins` with the second output, a stale line in the file's head): mended.

**Of the report:** (`exp_00150/review/report.md`, with the reader's scripts; read between 01:15 and 02:27 on 2026-12-11, against the report as it stood at 01:12) every table is right, and the rule is applied as the plan wrote it. The reader dreamed all 360 checkpoints again through the adapter with a loop and a reader of its own: distances, found flags and pixel errors equal the stored ones in 360 of 360 files, the looks in 96 of 96, the second exam in 60 of 60 sampled. Two conclusions survived everything it tried: the trail far ahead of the difference for the slow discs, and painted behind computed. It found:

- **my account of why the trail holds the slow discs saying more than its looks showed, in both halves** (section 7): the "trail with no past" is one end of a sweep in which four real frames are enough, that look by itself costs the court its ball at the first dreamed tick, and rounding to whole grey levels does not test whether the trail keeps a part of a pixel;
- **"nearly as 8 frames do" too kind for the slow discs** (.03 to .06 under them on seed 1, .09 to .15 on seed 2, in every reading), and "far better than the difference" holding however read;
- **"adds nothing ... on any number read beside it" wider than the files** (the court's next frame and valid frames lean to the explicit difference, the whole ticks held the other way);
- **three sentences about the next frame and the painted trail wrong or too strong:** "falls through the life in every arm"; painting the trail as a help to "the net's first step"; the still pixels' part in the painted trail's gap;
- **the court's verdicts at dreamed tick 16 changing with the exam,** so that the second exam's "both behind" was one reading of four;
- **"the 8 frames are not replaced for the fast discs" firmer than I had it** (three exams of four and the lives' own worlds), with the trail's lag on seed 1 at dreamed ticks 4 to 8 only, seed 2's gap unsteady by checkpoint and absent on the largest discs, and vm-00140's life of seed 2 the same life again;
- **the time of the rule's change not exact** (section 3), readings chosen afterwards not all named as such (section 10), a status line ahead of the facts, and promises of the plan thin in the text (the life's own picture by its ticks, the paddle, the court's floors, what each input holds beside each verdict, question 3 at dreamed tick 16).

Each finding was counted again before the report was rewritten: with the project's scoring on exams 3002 and 3003 and on the lives' own worlds (450 scores), with the trail built from 3 to 8 real frames and rounded to 8, 16 and 32 grey levels (126 scores), with the painted trail's gap set apart for the still pixels, the exam's food discs in three groups of size, and the files' times. My numbers equal the reader's in every cell I compared. Where a count of the reader's was not made again, the text names it as the reader's. The rewritten parts were not read again.

## 10. Limits

- **One net, one size, 60,000 ticks.** A small CNN that learns from the newest tick alone, with no memory in its update. Nothing here says what a transformer makes of a movement image, where two pictures in place of a window of 8 or 16 would save the most.
- **Seeds.** Seed 1 twice (near-copies) and seed 2 once. The two seeds disagree on the size of the 8 frames' lead for the food (on the four exams .025 to .081 on seed 1, .15 to .21 on seed 2); a third seed would say which is usual.
- **One birth against another.** The arms with two pictures share their birth weights on a seed and the 8 frames have others, so on each seed question 1 is one net's birth against another's.
- **One fading (.8) and full speed only.** A slower world needs a slower fading by the same arithmetic (a trail of 5 ticks covers what 20 ticks cover in a world slowed 4 times); not run.
- **The baseline is 8 frames.** vm-00143 found 16 consecutive frames ahead of 8 in the slowed world; at full speed no longer window was run. No window of 4 frames was run either, which section 7 would now ask for.
- **The court's number is at its floor,** and this CNN dreams the court poorly with any input.
- **Chosen afterwards.** The plan set the rule's number, the numbers of section 5's tables and the gap of section 6. Chosen after results were seen: the leave-one-out, the exams of other discs and courts and the lives' own worlds (what they "read" is the rule's logic put to them, not the plan's rule), the poison's pace, heading and discs not found, the food by dreamed tick and by three sizes, and the looks of sections 6 to 8 (but for the gap and the two readings named in the plan). Each was run on all six checkpoints of the second half.
- **The exam's next frame** is low for this CNN in every arm and does not rank the dreams.
- **The parts rewritten after the independent reading were not read again.**

## 11. My expectations against the results

Written in the plan before any life.

| Question | I expected | It read |
|---|---|---|
| 1. One frame and one movement image against 8 frames, the discs | "behind" one chance in two, "not told apart" two in five | the difference "behind", the trail "not told apart", a hair apart; on three exams of other discs both "behind" |
| 2. The difference against 2 plain frames | "not told apart" three chances in four | "not told apart" in both worlds, on every exam |
| 3. The trail against the difference | "not told apart" one chance in two, the trail ahead one in three | "not told apart" by the rule's number in both worlds, on every exam; for the slow discs the trail is far ahead, which I had not foreseen |
| 4. Painted against computed | "not told apart" one chance in two, painted behind one in three | painted "behind" in both worlds, on every exam |
| The court | every arm "not told apart" from the baseline if this CNN paints the ball at all (two chances in three that it does) | it paints the ball; at dreamed tick 16 the verdict changes with the exam (the trail "behind" on two of four, the difference on one); at dreamed ticks 1 to 8 the 8 frames are plainly ahead |

I had expected less of a difference at dreamed tick 16 than at tick 8; for the poison the order of the arms is the same at both.

## 12. Cost

A life of 60,000 ticks, five at once on the RTX 3090: 23 to 25 minutes in the disc world (circular padding) and 13 to 15 in the court, the same in every arm but for the painted one's two minutes more. A score of one checkpoint: 15 to 40 seconds. All 30 lives and their 360 scores: about two and a quarter hours; the looks of sections 4 and 6 to 8 another half hour; the scores made after the independent reading (582 on the checkpoints at hand, four processes at once) 27 minutes.

## Reproduction

```bash
make pilot                      # every arm for 2,000 ticks in both worlds
make lives                      # seed 1: 20 lives, five at once
make lives SEED=2 ARMS="F8D F2D FDD FTD FPD F8B F2B FDB FTB FPB"
make scores                     # every checkpoint on the exam (and again with SEED=2 and the ARMS above)
make looks                      # sections 4 to 8: three exams of other discs and courts, the lives' own worlds, painted
                                # against computed and its gap, the trail built from few frames and rounded, the soft
                                # dream, the centre rule, the sizes
make tables                     # the report's tables, and the recount from the arrays
make images video
make test                       # tests/test_dream_cnn.py (no GPU)
```

## Files

- **Code:** `dev/dream_cnn.py` (`--move_img`, `--fade`, `--move_out`, `--move_w`, `--save_every`), `dev/tests/test_dream_cnn.py` (29 tests).
- **Lives:** `exp_00150/<ARM>_s<SEED>/` (F8, F2, FD, FT, FP; the world's letter D or B; a second run's name begins with Y), each with `wm/step_<N>_pair_work.json`.
- **Looks:** `exp_00150/spare3001/`, `spare3002/`, `spare3003/`, `home/`, `fp_computed/`, `gap_split/`, `mech/rounded/`, `mech/round<Q>/`, `mech/cut/`, `mech/warm<N>/`, `mech/soft/`, `centre/`, `size/`; the scripts in `exp_00150/scratch/` (`read150.py`, `tables150.py`, `check150.py`, `painted150.py`, `mech150.py`, `recount150_run.py`, `centre150.py`, `size150.py`, `spare150.py`, `images150.py`, `video150.py`).
- **The readers' reports:** `exp_00150/review_code/report.md`, `exp_00150/review/report.md` (with the reader's scripts). The report's text as the reader had it: `exp_00150/scratch/readme150_before_reading.md`.
- **Checks:** `exp_00150/scratch/check150.py` counts the shares held and lost of every thing at every dreamed tick and next-frame skill again from the arrays the scores kept (990 score files on the four exams and the lives' own worlds, 127,710 numbers, none differ from the summaries) and builds the rule's tables and the tables across the exams from that recount alone (62 lines, all as printed here). The numbers of the pace, the heading, the centre rule and the looks are read from their own files once.
- **Videos** (`exp_00150/videos/`; stretches of worlds no life has seen, spare seed 3001; every net at 60,000 ticks of seed 1's first run; made on the CPU, where a near tie can fall otherwise than on the card):
  - `movement_discs.mp4`, `movement_court.mp4`: 16 watched ticks, then the real frames stop and each arm dreams 32 ticks; top row the world and each arm's dream, bottom row the world's own trail and the movement image each net is given at that tick (the difference, the computed trail, the painted trail). Four stretches each.
  - The look before the experiment: `~/data/research/visual-motor-agent/movement_image/strip.png`, `movement_court.mp4`, `movement_discs.mp4`.

## Next, for the owner's word

1. **The trail where the window was the problem: the disc world slowed 4 times** (the owner's time model). There 8 frames lost the food and 16 consecutive frames held it (vm-00143), and a long window is what costs. One frame and a trail with a slower fading (.95, about 20 ticks) beside the windows of 8 and of 16 frames, this CNN, 240,000 ticks, seeds 1 and 2: six lives, no new code, about three and a half hours on the one card. My recommendation: it is the direct test of a trail in place of a long window, on slow things, which is where the trail did well here.
2. **A window of 4 plain frames beside the trail** (the disc world at full speed, seed 1 twice and seed 2: three lives, no new code, half an hour). Section 7 found that the trail's lead needs only the last four real frames; this asks whether four plain frames do as well as one frame and its trail, or whether the trail's graded picture adds something. It could run before 1.
3. **Two trails, a fast and a slow one** (fadings of .5 and .95, say): three pictures in place of 8 frames. It asks whether the fast discs' gap closes when each speed has its own trail. A few lines of code.
4. **A third seed of this experiment** (10 lives, 45 minutes): the two seeds disagree on how far the 8 frames are ahead for the fast discs, and vm-00140's seed 2 is the same life again.
5. **The trail in the transformer on patches,** where the saving would be: a frame and its trail are two frames' worth of tokens in place of 8 or 16, and an update's cost grows with the square of the window. It needs a second picture a tick in the C++/CUDA model's input: the larger step, to be taken if the trail holds up in 1.
6. **The flow** (two numbers a pixel) as the movement image, and the painted second output kept as a teacher that is never fed back.
7. Still open from vm-00149: the lives of 60,000 ticks with units that cannot shut.
