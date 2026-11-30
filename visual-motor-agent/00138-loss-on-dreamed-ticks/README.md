# vm-00138: A Loss on Dreamed Ticks

**Date:** 2026-11-29
**Status:** Complete (seed 1 in two runs an arm and seed 2 in one: a look, not a measurement)
**Source:** `exp/vm-00138` (code: `visual-motor-agent/dev/`)
**Outputs:** `~/data/research/visual-motor-agent/exp_00138/`
**Task plan:** [`../tasks/00151-loss-on-dreamed-ticks.md`](../tasks/00151-loss-on-dreamed-ticks.md)

## Goal

Step 3 of the three steps the owner took on 2026-11-29 ("yes please, that sounds good for #1 and #2 and queue #3 after it"). On the disc world's exam a food disc was held for about 5 dreamed ticks by the models on patches and on codes alike (3 to 7 by seed and run), where a ruler laid through the last two frames holds it for 10.

vm-00137 (steps 1 and 2) found where the error is. A dreamed disc is not lost but misplaced. The frame code keeps a disc's place to .03 px and the predictor does not use it. The error is there at the first dreamed tick and grows in the dream. My reading was that training on the next frame alone never asks for the precision a dream of 8 ticks needs: a third of a pixel costs almost nothing at the next frame and is eight times as large eight ticks later.

Here the code model's predictor also learns from dreamed ticks 2 to 8 (`dev/latent_wm.py --ahead 8`), with the gradient passed back through the dream. A control (mine) feeds the dreamed codes in again without their gradient. Two runs an arm on seed 1, the disc world, 60,000 ticks. After an independent review of this report (below), one run an arm on a second seed.

## In short

- **With the gradient through the dream the loss gives the largest gain so far in how long a dreamed food disc is held, on both seeds and on discs the lives have never seen.** On the exam the food is held in most dreams for 9 ticks in all three lives (seed 1 twice, seed 2 once), against 5, 5 and 6 without the new loss; a ruler through the last two frames holds it for 10. At dreamed tick 8 the food is held in .600 and .584 of the dreams on seed 1 against .271 and .320, and in .551 on seed 2 against .371 (the ruler .635); the poison in .604 and .623 against .396 and .387, and in .654 against .439 (the ruler .750).
- **The dreamed disc is nearer its course.** A food disc that flies straight is off its heading by .182 and .207 px a tick against .354 and .321 on seed 1, and by .223 against .357 on seed 2 (the ruler .078). On seed 1 it goes .927 and .931 of its true way against .879 and .877 (seed 2's pace is .963 against .945, no more than two runs differ by) and is within 2 px at tick 8 in .772 and .735 of the cases against .364 and .483 (seed 2: .694 against .514).
- **Against the lines set before the lives** (for seed 1): a gain in both runs (under .26 px a tick), and seed 2 is under that line too. The line for a clear success (under .18 with the pace at .93 or more) is missed: narrowly in one run (.182 with .927), not in the others (.207 with .931; seed 2 .223).
- **Next-frame skill on the exam did not pay** (I had expected it to): .582 and .583 against .529 and .541 on seed 1, .531 against .506 on seed 2.
- **How much of the gain needs the gradient through the dream is not settled.** The control learns on the same dreamed ticks with the dreamed codes fed in without their gradient. On seed 1 it takes the food's heading to .245 and .217 px a tick (three quarters of the gain by the means of two runs, .55 to .93 by which runs are paired) and holds the food for 8 ticks. On seed 2's one run it takes the heading to .307 (.38 of the gain) and holds the food for 7 ticks where the arm holds it for 9; the arm leads by .083 px a tick, more than two runs of one life have differed by (.058), but one more run of the control could close most of that. The poison is held as long without the gradient as with it (9 and 9 ticks on seed 1, 10 on seed 2).
- **In a long dream the lives with the gradient keep their food discs, on both seeds.** At the end of a dream of 200 ticks a frame has 1.81, 2.00 and 1.94 patches like a food disc (the world 1.97) and its things are not ragged; the poison discs are partly lost in two of the three (1.91, 1.25 and 1.12 patches like one; the world 1.97). Without the gradient a frame has .25, .00 and 1.34 patches like a food disc: on seed 1 fewer than with no such loss at all (.66 and .38), on seed 2 more (.81) (a scratch count; `images/long200.png`, `images/long200_s2.png`).
- **The gain does not stay with the lives' own discs.** The food's heading on seed 1: .189 and .188 px a tick at home, .182 and .207 on the exam. On seed 2: .223 against .357 on the exam (at home .133 against .240, on a set too small for one run to say much). In vm-00121 seed 1 was the only one of six seeds where training on dreamed steps gained on the exam; here seed 2 gains too.
- **Whether the dream stops fading is open.** On seed 1 both runs with the gradient keep the world's amount of bright pixels at dreamed tick 32 (720 and 779 against 575 and 594; the world 695); seed 2's one run does not (600 against 568); and the control's two runs on seed 1 are 177 apart (755 and 578).
- **What it costs:** a life runs at 11 to 12 ticks a second, a half to a fifth of the speed without the loss (never timed like for like); with the gradient the food's first dreamed tick falls further behind (.216 and .208 px against .163 and .165; seed 2 .249 against .143); and the dots, which none of these lives dreams past a few ticks, go a little sooner.
- **What is left:** the ruler is still 2.3 to 2.8 times finer in the food's heading (1.7 to 1.9 times in the poison's), and from dreamed tick 8 on it still holds more discs.

## What was built

**`dev/latent_wm.py --ahead K`** (0: as before). vm-00134's model with the unrounded code (16 tokens a frame, the code error and the picture error of the next frame). With `--ahead K`:

- In every window of a learning step the last K frames are also predicted as a dream. The first of them is the usual prediction from real frames. Each further one is predicted from the real frames before it and the predictor's own predicted codes of the dreamed frames so far, as the exam's dream does it. With a window of 32 frames and K = 8 the dream has 24 real frames behind it.
- **The loss of dreamed ticks 2 to K:** the dreamed code against the eye's code of the real frame (no gradient into the eye), and the frame the hand paints from the dreamed code against the real frame (the gradient to the predictor only; weighed by `--pix` as the next frame's picture error is); the mean over those ticks, with the weight `--ahead_w` (1) beside the usual loss.
- **The gradient passes back through the dream:** a dreamed code that is fed in again carries its gradient to the tick that made it.
- **`--ahead_cut 1` (mine, the control):** the dreamed codes are fed in again without their gradient. The predictor still learns on its own dreamed codes, but an error at tick 8 no longer reaches the tick that began it.
- The eye and the hand learn from the painting error alone, as before. The dream at the exam is unchanged.

**Why the control.** The universal model's dream passes through a decoding of pixels, which carries no gradient. If the gain needed the gradient through the dream, bringing it home to the universal model would need a way to pass one. If the control gains as much, training on dreamed steps is enough, and the universal model has that already (self-forcing, vm-00121).

**How the dream is made cheaply.** A frame's tokens see only earlier frames and their own, so what the predictor computed for the real frames does not change when a dreamed frame is added. `Predictor.more` computes only the new frame's 16 tokens against the keys and values kept from the usual pass. A test holds `Model.ahead` to the plain way (every dreamed frame from a whole new pass), in the values and in the gradients.

**Refused when a life starts:** `--ahead` with `--levels` (a rounded code would need its own way), `--ahead 1`, `--ahead` of the window or more, `--ahead_cut` or `--ahead_w` without `--ahead`.

## What was run

60,000 ticks, the disc world (`configs/W1_discs.json`: 2 food discs at 1.5 px a tick, 2 poison discs at .75, 8 dots), 16 tokens a frame, K = 8, everything else as vm-00134's AD16.

| Name here | Life | What it is |
|---|---|---|
| patches | OD of vm-00120, seed 1 | one transformer on patches (the universal model, watching) |
| patches, dreamed steps | SD3 of vm-00121, seed 1 | the same with up to 3 dreamed steps in 2 of its 7 replayed windows |
| codes; codes, again | AD16 of vm-00134; YAD16 of vm-00136 | the transformer on frame codes, seed 1 run twice |
| dreamed ticks; dreamed ticks, again | FD8; YFD8 | the same with `--ahead 8`: the loss on dreamed ticks 2 to 8, the gradient through the dream; seed 1 run twice |
| no gradient; no gradient, again | CD8; YCD8 | the same with `--ahead 8 --ahead_cut 1`: the control; seed 1 run twice |
| seed 2: codes, dreamed ticks, no gradient | AD16_s2, FD8_s2, CD8_s2 | the three kinds of life on a second seed, one run each (mine, added after the review) |

FD8 and CD8 learned on the RTX 3090, YFD8 and YCD8 on the RTX 4090, so the two runs of an arm differ in their card as well.

Scored with `wm_measures.py` through `latent_wm.Latent`, all on the RTX 4090, the dream with `mode` (`pair` for the patches): the exam's working set (16 worlds whose discs and dots are new to every life; 256 starts, 64 real ticks before each dream) and each life's own world after its end (64 starts). The parts: the regular one, the course, vm-00137's drift part and its warm-ups, the long dreams; and `latent_wm.py place`. The first four columns are from their own files (vm-00137 scored their drift part).

Two runs of one life differ: by up to .058 of the food's heading error, .119 of the share held on its course and .033 of the pace (vm-00137), and by up to .014 of next-frame skill (vm-00136). Among the three pairs here the largest differences are .034, .119, .007 and .012. On a life's own world (64 starts) the yardstick is wider: up to .149 of the food's heading error (vm-00137). The bright pixels of a frame at dreamed tick 32 differ far more here than vm-00136 found (52): the control's two runs have 755 and 578.

**An independent review** read this report against its files before it was closed (one reviewer; every number matched). It found sentences that said more than the numbers, which are rewritten, and one thing that changed the plan: in vm-00121 seed 1 was the only one of six seeds where training on dreamed steps gained on the exam (the food held at tick 8: +.139 on seed 1, −.053 to +.002 on seeds 2 to 6). Hence the second seed (section 8). A second review read the report with seed 2 in it (every number matched again; ten places where a sentence said more than one run of a seed can carry, rewritten).

## Results

Sections 1 to 7 are seed 1.

### 1. The dream holds a disc longer

| The usual numbers (the exam; 256 starts, every disc) | patches | patches, dreamed steps | codes | codes, again | dreamed ticks | dreamed ticks, again | no gradient | no gradient, again | a ruler through the last 2 frames |
|---|---|---|---|---|---|---|---|---|---|
| Next frame: skill against copy | .355 | .461 | .529 | .541 | .582 | .583 | .591 | .603 | – |
| Next frame: skill on the dots' pixels | .264 | .268 | .400 | .407 | .416 | .415 | .438 | .447 | – |
| The food held at dreamed tick 4, every disc | .676 | .773 | .695 | .705 | .863 | .873 | .854 | .857 | .807 |
| The food held at dreamed tick 8, every disc | .324 | .463 | .271 | .320 | .600 | .584 | .527 | .531 | .635 |
| The food held at dreamed tick 16, every disc | .084 | .113 | .055 | .061 | .189 | .189 | .176 | .160 | .297 |
| The food held in most dreams for, ticks | 5 | 7 | 5 | 5 | 9 | 9 | 8 | 8 | 10 |
| The poison held at dreamed tick 4, every disc | .734 | .824 | .791 | .781 | .924 | .936 | .895 | .906 | .904 |
| The poison held at dreamed tick 8, every disc | .336 | .428 | .396 | .387 | .604 | .623 | .598 | .619 | .750 |
| The poison held at dreamed tick 16, every disc | .096 | .135 | .066 | .082 | .168 | .197 | .232 | .244 | .369 |
| The poison held in most dreams for, ticks | 5 | 6 | 6 | 6 | 9 | 9 | 9 | 9 | 13 |
| The dream beats copy and the mean frame for, ticks | 9 | 12 | 10 | 10 | 16 | 16 | 15 | 16 | – |
| The dream at tick 8: skill against copy | .453 | .587 | .531 | .539 | .726 | .722 | .689 | .697 | – |
| The dream at tick 16: skill against copy | .247 | .361 | .338 | .342 | .541 | .533 | .506 | .534 | – |
| Bright pixels at dreamed tick 8 (the world 695) | 791 | 740 | 658 | 672 | 694 | 710 | 730 | 709 | – |
| Bright pixels at dreamed tick 32 (the world 695) | 802 | 771 | 575 | 594 | 720 | 779 | 755 | 578 | – |
| Valid frames at tick 8 | .121 | .277 | .223 | .328 | .484 | .418 | .328 | .391 | – |

- **The food is held for 9 dreamed ticks in both runs, where it was 5,** and the ruler through the last two frames holds it for 10. The poison is held for 9 against 6 (the ruler 13). With up to 3 dreamed steps the model on patches holds the food for 7 on this seed.
- **Up to dreamed tick 4 the dream now holds more discs than the ruler** (the food in .863 and .873 of the dreams against the ruler's .807, the poison in .924 and .936 against .904): the ruler knows no bounce. From tick 8 on the ruler is ahead (.635 against .600 and .584; at tick 16 .297 against .189 and .189).
- **The gain reaches past the 8 ticks the loss sees:** at tick 16 the food is held in .189 and .189 of the dreams against .055 and .061, and the dream beats copy and the mean frame for 16 ticks against 10. By tick 32 nothing is left of it (.018 and .029 against .010 and .014).
- **Next-frame skill rose too** (.582 and .583 against .529 and .541), and the frames do not fade: 694 and 710 bright pixels at tick 8 and 720 and 779 at tick 32 (the world 695), where vm-00134's code has 575 and 594. The second run ends above the world's amount (section 6).

![The dreams by dreamed tick](images/strip_discs.png)

*One stretch of the exam: the world, and under it the dreams of vm-00134's code, of the two lives with the loss on dreamed ticks and of the two without the gradient. One stretch is an example, not a measure.*

### 2. Where the dreamed disc is now

Of the discs that keep their course (vm-00137's drift part), read to a fraction of a pixel:

| A disc on its course (the exam; at tick 8: food 294, poison 342) | patches | patches, dreamed steps | codes | codes, again | dreamed ticks | dreamed ticks, again | no gradient | no gradient, again | a ruler through the last 2 frames |
|---|---|---|---|---|---|---|---|---|---|
| The food: off its heading by, px a tick (rms) | .391 | .297 | .354 | .321 | .182 | .207 | .245 | .217 | .078 |
| The food: off its heading by, degrees (rms) | 18.6 | 12.9 | 18.0 | 16.4 | 8.4 | 11.0 | 10.7 | 9.3 | 3.0 |
| The food: share of the true way gone | .872 | .925 | .879 | .877 | .927 | .931 | .929 | .937 | .999 |
| The food: to the side at the first dreamed tick, px (rms) | .426 | .257 | .257 | .235 | .209 | .225 | .211 | .203 | .113 |
| The food: behind at the first dreamed tick, px | .176 | .096 | .163 | .165 | .216 | .208 | .130 | .141 | −.001 |
| The food: what dreamed tick 8 adds to the side, px (rms) | .774 | .549 | .688 | .579 | .387 | .454 | .502 | .464 | .071 |
| The food: held within 2 px at dreamed tick 8 | .344 | .565 | .364 | .483 | .772 | .735 | .633 | .701 | .986 |
| The food: px behind at tick 8 | 1.66 | 0.98 | 1.61 | 1.62 | 0.90 | 0.83 | 0.93 | 0.79 | 0.01 |
| The food: px to the side at tick 8 | 2.64 | 1.97 | 2.46 | 2.10 | 1.13 | 1.33 | 1.54 | 1.42 | 0.48 |
| The food: still in the dream at tick 8 | .997 | 1.000 | .952 | .966 | 1.000 | 1.000 | 1.000 | .997 | – |
| The food: the sideways error of ticks 1 to 4 kept in ticks 5 to 8 (correlation) | 0.61 | 0.68 | 0.73 | 0.66 | 0.60 | 0.72 | 0.77 | 0.62 | 0.99 |
| The poison: off its heading by, px a tick (rms) | .292 | .288 | .251 | .244 | .181 | .179 | .197 | .189 | .098 |
| The poison: off its heading by, degrees (rms) | 41.7 | 33.7 | 28.2 | 29.7 | 20.9 | 20.2 | 22.2 | 20.0 | 7.5 |
| The poison: share of the true way gone | .687 | .759 | .819 | .798 | .807 | .848 | .870 | .901 | 1.001 |
| The poison: to the side at the first dreamed tick, px (rms) | .366 | .308 | .259 | .279 | .232 | .250 | .252 | .251 | .139 |
| The poison: behind at the first dreamed tick, px | .159 | .144 | .190 | .208 | .212 | .194 | .117 | .112 | .000 |
| The poison: what dreamed tick 8 adds to the side, px (rms) | .877 | .812 | 1.045 | 1.116 | .415 | .409 | .438 | .453 | .089 |
| The poison: held within 2 px at dreamed tick 8 | .377 | .427 | .465 | .468 | .667 | .673 | .673 | .702 | .950 |
| The poison: px behind at tick 8 | 2.04 | 1.56 | 1.12 | 1.22 | 1.19 | 0.95 | 0.82 | 0.62 | 0.00 |
| The poison: px to the side at tick 8 | 1.97 | 1.96 | 1.77 | 1.77 | 1.23 | 1.22 | 1.29 | 1.27 | 0.58 |
| The poison: still in the dream at tick 8 | 1.000 | 1.000 | .947 | .950 | 1.000 | 1.000 | .997 | 1.000 | – |
| The poison: the sideways error of ticks 1 to 4 kept in ticks 5 to 8 (correlation) | 0.44 | 0.56 | 0.37 | 0.40 | 0.57 | 0.63 | 0.58 | 0.54 | 0.99 |

- **The heading's error falls by about two fifths for the food and a quarter for the poison:** the food's .182 and .207 px a tick against .354 and .321, the poison's .181 and .179 against .251 and .244. The ruler is at .078 and .098. As an angle the food's is 8 and 11 degrees against 18 and 16.
- **The food keeps its pace better** (.927 and .931 of its true way against .879 and .877; .9 and .8 px behind at tick 8 against 1.6 and 1.6). **The poison's pace is not clearly moved by the arm** (.807 and .848 against .819 and .798, where two runs differ by up to .041).
- **The error still grows in the dream, more slowly:** dreamed tick 8 adds .387 and .454 px to the food's sideways error against .688 and .579, and .415 and .409 to the poison's against 1.045 and 1.116. The ruler adds .07 to .09 at a tick from the second on.
- **The first dreamed tick is hardly finer to the side** (the food .209 and .225 px against .257 and .235, where two runs differ by up to .043 in vm-00137), **and the food's is further behind** (.216 and .208 px against .163 and .165; the poison's is not, .212 and .194 against .190 and .208). What the new loss changed is what the dream does with its own frames, not the first step from real ones.
- **A wrong heading is still one heading kept** (the food's sideways error of ticks 1 to 4 against that of ticks 5 to 8: a correlation of .60 and .72).
- **A disc is found in the dream at tick 8** in every case but one of each kind among the four lives (1.000, 1.000, 1.000 and .997 for the food).

![The drift by dreamed tick](images/drift.png)

*How far behind and how far to the side a disc on its course is, by dreamed tick (the exam). A line a life; the dashed line is the ruler through the last two frames.*

### 3. The control: the same loss without the gradient through the dream

- **On this seed it takes most of the gain** (on seed 2's one run less: section 8). The food's heading: .245 and .217 px a tick, against .182 and .207 with the gradient and .354 and .321 without the loss. By the means of two runs that is .107 of the arm's .143; by which runs are paired, .55 to .93 of it. The food is held for 8 ticks in both runs (the arm 9 and 9), at tick 8 in .527 and .531 of the dreams (.600 and .584).
- **For the food's course the gradient may add something.** The arm's two runs are both on the better side of the control's two in the heading in px a tick, in the share held on its course (.772 and .735 against .633 and .701), in what tick 8 adds (.387 and .454 against .502 and .464) and in the dream's skill at tick 8 (.726 and .722 against .689 and .697). But the two arms' means differ by less than two runs of one life can (.036 in the heading against .058; .087 in the share held against .119), the heading as an angle does not order them (8.4 and 11.0 degrees against 10.7 and 9.3), and the pace is the same (.927 and .931 against .929 and .937). I read it as possible, not as shown; on seed 2's one run the arm's lead is larger (section 8).
- **For the poison the control is level or a little ahead,** by the same weak test: held on its course at tick 8 in .673 and .702 of the cases against the arm's .667 and .673, its pace .870 and .901 against .807 and .848, held at tick 16 in .232 and .244 of the dreams against .168 and .197; the arm's heading is the finer by a little (.181 and .179 against .197 and .189). None of these is beyond what two runs differ by.
- **At the next frame the control is ahead on the lives' own world** (skill .696 and .706 against .644 and .643) **and not clearly on the exam** (.591 and .603 against .582 and .583, the nearest runs .007 apart). Its first dreamed tick is the least behind of the code lives (.130 and .141 px for the food; the arm .216 and .208, without the loss .163 and .165). My reading, not tested: with the gradient the first predicted code is shaped by what the dream makes of it later as well as by the next frame, and the next frame gives a little for that. (On seed 2 the control's first tick is further behind too, section 8, so this reading does not stand as it is.)
- **In a long dream the two part** (section 6).

### 4. A life's own discs and new ones

| A disc on its course (the lives' own world after their end; at tick 8: food 46, poison 80) | patches | patches, dreamed steps | codes | codes, again | dreamed ticks | dreamed ticks, again | no gradient | no gradient, again | a ruler through the last 2 frames |
|---|---|---|---|---|---|---|---|---|---|
| The food: off its heading by, px a tick (rms) | .337 | .203 | .366 | .354 | .189 | .188 | .205 | .242 | .071 |
| The food: off its heading by, degrees (rms) | 14.8 | 8.1 | 18.4 | 17.1 | 8.2 | 7.7 | 8.4 | 10.6 | 2.8 |
| The food: share of the true way gone | .928 | .962 | .897 | .927 | .937 | .955 | .962 | .950 | .993 |
| The food: to the side at the first dreamed tick, px (rms) | .239 | .201 | .247 | .237 | .188 | .200 | .188 | .191 | .096 |
| The food: behind at the first dreamed tick, px | .064 | .059 | .118 | .121 | .208 | .162 | .085 | .107 | .004 |
| The food: what dreamed tick 8 adds to the side, px (rms) | .669 | .438 | .592 | .746 | .356 | .367 | .370 | .398 | .066 |
| The food: held within 2 px at dreamed tick 8 | .522 | .696 | .543 | .370 | .826 | .783 | .761 | .652 | .978 |
| The food: px behind at tick 8 | 1.07 | 0.55 | 1.34 | 1.02 | 0.86 | 0.60 | 0.56 | 0.71 | 0.08 |
| The food: px to the side at tick 8 | 2.29 | 1.46 | 2.13 | 2.58 | 1.16 | 1.21 | 1.45 | 1.60 | 0.37 |
| The food: still in the dream at tick 8 | 1.000 | 1.000 | 1.000 | .978 | 1.000 | 1.000 | 1.000 | 1.000 | – |
| The food: the sideways error of ticks 1 to 4 kept in ticks 5 to 8 (correlation) | 0.62 | 0.54 | 0.69 | 0.75 | 0.80 | 0.76 | 0.52 | 0.75 | 0.99 |
| The poison: off its heading by, px a tick (rms) | .267 | .223 | .280 | .265 | .174 | .201 | .174 | .211 | .084 |
| The poison: off its heading by, degrees (rms) | 42.1 | 23.9 | 27.3 | 29.5 | 18.2 | 19.1 | 16.4 | 21.6 | 6.7 |
| The poison: share of the true way gone | .704 | .825 | .825 | .791 | .813 | .895 | .879 | .876 | 1.005 |
| The poison: to the side at the first dreamed tick, px (rms) | .291 | .233 | .239 | .224 | .254 | .209 | .221 | .244 | .114 |
| The poison: behind at the first dreamed tick, px | .099 | .114 | .213 | .196 | .234 | .157 | .138 | .138 | −.007 |
| The poison: what dreamed tick 8 adds to the side, px (rms) | .417 | .414 | .605 | 1.204 | .329 | .470 | .380 | .406 | .077 |
| The poison: held within 2 px at dreamed tick 8 | .362 | .512 | .412 | .425 | .713 | .637 | .725 | .688 | .988 |
| The poison: px behind at tick 8 | 2.09 | 1.19 | 1.04 | 1.45 | 1.14 | 0.64 | 0.74 | 0.79 | −0.03 |
| The poison: px to the side at tick 8 | 1.79 | 1.53 | 2.12 | 2.01 | 1.13 | 1.39 | 1.15 | 1.33 | 0.52 |
| The poison: still in the dream at tick 8 | 1.000 | 1.000 | .938 | .950 | .988 | 1.000 | 1.000 | 1.000 | – |
| The poison: the sideways error of ticks 1 to 4 kept in ticks 5 to 8 (correlation) | 0.63 | 0.66 | 0.56 | 0.52 | 0.47 | 0.75 | 0.52 | 0.64 | 1.00 |

| The usual numbers (the lives' own world after their end; 64 starts, every disc) | codes | codes, again | dreamed ticks | dreamed ticks, again | no gradient | no gradient, again | a ruler through the last 2 frames |
|---|---|---|---|---|---|---|---|
| Next frame: skill against copy | .623 | .615 | .644 | .643 | .696 | .706 | – |
| Next frame: skill on the dots' pixels | .515 | .527 | .545 | .508 | .629 | .633 | – |
| The food held at dreamed tick 4, every disc | .742 | .719 | .867 | .875 | .891 | .812 | .766 |
| The food held at dreamed tick 8, every disc | .312 | .250 | .578 | .523 | .500 | .508 | .469 |
| The food held at dreamed tick 16, every disc | .070 | .039 | .188 | .203 | .086 | .188 | .156 |
| The food held in most dreams for, ticks | 5 | 6 | 9 | 8 | 8 | 8 | 7 |
| The poison held at dreamed tick 4, every disc | .836 | .797 | .906 | .914 | .945 | .898 | .914 |
| The poison held at dreamed tick 8, every disc | .398 | .375 | .656 | .594 | .656 | .641 | .727 |
| The poison held at dreamed tick 16, every disc | .078 | .070 | .141 | .172 | .227 | .281 | .367 |
| The poison held in most dreams for, ticks | 6 | 7 | 9 | 9 | 10 | 10 | 12 |
| The dream beats copy and the mean frame for, ticks | 11 | 10 | 17 | 17 | 16 | 16 | – |
| The dream at tick 8: skill against copy | .514 | .518 | .717 | .723 | .717 | .697 | – |
| The dream at tick 16: skill against copy | .309 | .280 | .535 | .529 | .498 | .506 | – |
| Bright pixels at dreamed tick 8 (the world 823) | 770 | 780 | 787 | 807 | 810 | 799 | – |
| Bright pixels at dreamed tick 32 (the world 823) | 619 | 712 | 750 | 810 | 773 | 594 | – |
| Valid frames at tick 8 | .188 | .344 | .297 | .609 | .609 | .484 | – |

- **On this seed the heading is as fine on new discs as on the life's own:** .189 and .188 px a tick at home, .182 and .207 on the exam (vm-00134's code: .366 and .354, and .354 and .321). vm-00137 had found a long life learning a finer heading for its own four discs only; here the exam gains as much. (At home two runs of one life have differed by up to .149; the gain there is .17 to .18 by any pairing of the runs.)
- **This is where seed 1's history counts.** With vm-00121's dreamed steps the model on patches is also better on this seed's exam (the food's heading .297 and .329 px a tick in its two runs against .391 and .370; at home .203 and .351 against .337 and .365), and over six seeds that gain on the exam was not there. Whether the present gain on new discs is the loss's or the seed's is what section 8 looks at.
- At home the food is held at tick 8 in more dreams than the ruler holds it (.578 and .523 against .469), the poison in fewer (.656 and .594 against .727). The set is small (64 starts, so a difference of 7 to 14 discs of 128; 46 food discs on their course at tick 8).

### 5. Is a longer history used?

The model is shown only the last 2, 3, 4, 8 or 32 real ticks and dreams 8 (the discs with a straight past):

| Off its heading by, px a tick, by the real ticks shown before the dream (the exam; a straight past) | patches | patches, dreamed steps | codes | codes, again | dreamed ticks | dreamed ticks, again | no gradient | no gradient, again | a ruler through those frames |
|---|---|---|---|---|---|---|---|---|---|
| The food, shown 2 real ticks | .451 | .366 | .310 | .317 | .185 | .227 | .249 | .249 | .076 |
| The food, shown 3 real ticks | .395 | .320 | .291 | .277 | .162 | .193 | .223 | .202 | .046 |
| The food, shown 4 real ticks | .394 | .304 | .289 | .299 | .157 | .188 | .218 | .189 | .029 |
| The food, shown 8 real ticks | .390 | .276 | .294 | .296 | .154 | .172 | .211 | .173 | .017 |
| The food, shown 32 real ticks | .390 | .276 | .308 | .309 | .156 | .156 | .231 | .189 | – |
| The poison, shown 2 real ticks | .326 | .312 | .322 | .291 | .272 | .254 | .276 | .303 | .099 |
| The poison, shown 3 real ticks | .293 | .289 | .275 | .253 | .233 | .218 | .235 | .244 | .051 |
| The poison, shown 4 real ticks | .285 | .271 | .261 | .250 | .218 | .204 | .216 | .217 | .037 |
| The poison, shown 8 real ticks | .289 | .280 | .247 | .236 | .188 | .186 | .200 | .187 | .022 |
| The poison, shown 32 real ticks | .289 | .280 | .252 | .238 | .165 | .169 | .187 | .181 | – |

- **For the poison, on this seed, frames beyond the eighth are used by the lives with the loss and not by the code without it** (on seed 2 the life without the loss gains as much from them: section 8)**:** from 8 real frames to 32 the arm goes from .188 and .186 px a tick to .165 and .169, the control from .200 and .187 to .187 and .181, vm-00134's code from .247 and .236 to .252 and .238.
- **For the food one run gains beyond 3 frames and one does not** (.162, .157, .154, .156 with 3, 4, 8 and 32 frames; the other run .193, .188, .172, .156). The step from 2 frames to 3 is there in every life, on patches too, and vm-00137 did not count it as a longer history.
- **It is far from what the frames hold:** a ruler through the same frames goes from .076 to .017.

![The heading by the history shown](images/history.png)

### 6. The long dream

The exam's 32 long dreams of 200 ticks, counted by a scratch script (`exp_00138/scratch/long138.py`; the world's own continuation of the same stretches beside them):

| The long dreams (the exam, 32 dreams of 200 ticks) | codes | codes, again | dreamed ticks | dreamed ticks, again | no gradient | no gradient, again | the world |
|---|---|---|---|---|---|---|---|
| Tick 1: bright pixels | 688 | 691 | 684 | 685 | 694 | 689 | 694 |
| Tick 32: bright pixels | 528 | 623 | 719 | 777 | 743 | 593 | 694 |
| Tick 64: bright pixels | 511 | 604 | 718 | 823 | 617 | 220 | 694 |
| Tick 100: bright pixels | 489 | 511 | 714 | 823 | 477 | 132 | 695 |
| Tick 200: bright pixels | 898 | 464 | 721 | 807 | 433 | 237 | 693 |
| Tick 1: of them at an edge | .363 | .364 | .360 | .361 | .363 | .362 | .364 |
| Tick 32: of them at an edge | .386 | .320 | .342 | .320 | .424 | .408 | .365 |
| Tick 64: of them at an edge | .406 | .298 | .346 | .304 | .611 | .851 | .363 |
| Tick 100: of them at an edge | .513 | .309 | .341 | .289 | .760 | .995 | .365 |
| Tick 200: of them at an edge | .691 | .792 | .339 | .263 | .729 | .994 | .364 |
| Tick 1: patches like a food disc | 1.97 | 1.97 | 1.97 | 1.97 | 1.97 | 1.97 | 1.97 |
| Tick 32: patches like a food disc | 1.28 | 1.56 | 1.94 | 1.97 | 1.72 | 1.69 | 2.00 |
| Tick 64: patches like a food disc | 1.22 | 1.53 | 1.88 | 2.00 | 1.06 | 0.31 | 2.00 |
| Tick 100: patches like a food disc | 0.94 | 1.31 | 1.81 | 1.94 | 0.44 | 0.00 | 2.00 |
| Tick 200: patches like a food disc | 0.66 | 0.38 | 1.81 | 2.00 | 0.25 | 0.00 | 1.97 |
| Tick 1: patches like a poison disc | 1.97 | 1.97 | 1.97 | 1.97 | 1.97 | 1.97 | 2.00 |
| Tick 32: patches like a poison disc | 1.72 | 1.06 | 1.91 | 1.84 | 2.19 | 2.03 | 1.97 |
| Tick 64: patches like a poison disc | 1.53 | 0.72 | 1.91 | 1.84 | 2.97 | 2.38 | 2.00 |
| Tick 100: patches like a poison disc | 1.84 | 0.47 | 1.84 | 1.78 | 3.66 | 2.25 | 1.97 |
| Tick 200: patches like a poison disc | 6.47 | 3.47 | 1.91 | 1.25 | 2.97 | 3.38 | 1.97 |
| Tick 1: the size of a patch like a food disc, px | 267 | 266 | 265 | 266 | 270 | 268 | 265 |
| Tick 32: the size of a patch like a food disc, px | 291 | 312 | 286 | 315 | 292 | 242 | 261 |
| Tick 64: the size of a patch like a food disc, px | 286 | 325 | 294 | 334 | 274 | 217 | 262 |
| Tick 100: the size of a patch like a food disc, px | 280 | 324 | 306 | 351 | 269 | 0 | 262 |
| Tick 200: the size of a patch like a food disc, px | 187 | 258 | 311 | 345 | 276 | 0 | 266 |

- **With the gradient through the dream the long dream is still a disc world at its end, in both runs:** at tick 200 a frame has 1.81 and 2.00 patches like a food disc (the world 1.97) and 1.91 and 1.25 like a poison disc (the world 1.97), and its things are not ragged (the share of their pixels at an edge .339 and .263; the world .364, its dots among them).
- **Its discs grow, as those of every life of this seed do.** A patch like a food disc has 311 and 345 px at tick 200 where the exam's have 266. By tick 32 the patches are larger than the exam's without the loss too (291 and 312 px; with the gradient 286 and 315). The food discs these lives lived with have 286 and 370 px, and the second run ends with 807 bright pixels a frame where the exam's world has 693 and the life's own world 823. My reading, not tested: a dream turns the discs slowly into the ones the life knows, and with the gradient it lasts long enough to show it (seed 2: section 8).
- **Without the gradient it does not last, and on this seed it does worse than with no such loss** (not so on seed 2: section 8)**:** patches like a food disc at tick 100 are .44 and .00 a frame, where vm-00134's code still has .94 and 1.31, and from tick 64 on both control runs have fewer than both runs of that code. What is left frays (.760 and .995 of the pixels at an edge at tick 100).
- **vm-00134's code falls apart,** as vm-00135 reported: ragged patches (.691 and .792 at an edge at tick 200) and few discs.
- The dream is a disc world, not the world's course: at dreamed tick 32 the two lives hold a disc within 2 px of its true place in .018 to .041 of the dreams. The dots are gone from it (section 7).

![The long dreams at tick 200](images/long200.png)

*Dreamed tick 200 of 11 of the exam's 32 long dreams, a row a life, the world's own continuation in the first row. `images/long_discs.png` shows one stretch at ticks 8 to 200.*

Why the gradient matters here is not tested. My reading: without it nothing asks a dreamed code to be a good thing to dream on from, only to be near the real frame's code, and past the 8 ticks the loss sees the small differences add up. With it every dreamed code is also judged by what the dream makes of it.

### 7. What it costs, and what it does not change

| The lives' logs at 60,000 ticks | codes | codes, again | dreamed ticks | dreamed ticks, again | no gradient | no gradient, again |
|---|---|---|---|---|---|---|
| The picture of the next frame as the life meets it, rms a pixel (the last 1,000 ticks) | 10.2 | 10.1 | 9.7 | 9.8 | 8.9 | 8.9 |
| The picture error of the next frame, the replayed windows | 0.00100 | 0.00099 | 0.00141 | 0.00144 | 0.00104 | 0.00104 |
| The picture error of dreamed ticks 2 to 8, the replayed windows | – | – | 0.00259 | 0.00273 | 0.00238 | 0.00240 |
| Ticks a second over the life | 22.0 | 33.5 | 11.4 | 12.1 | 11.4 | 12.2 |

- **Time:** a life with `--ahead 8` ran at 11.4 to 12.2 ticks a second, two on a card. vm-00134's two runs made 22.0 and 33.5, and seed 2's plain life 50.4 alone on the RTX 4090: a half to a fifth of the speed, with no like-for-like timing logged. I had expected 15 or more.
- **The first dreamed tick, with the gradient:** the food's is further behind on the exam (section 2), and on the lives' own replayed windows the picture error of the next frame is higher (.00141 and .00144 against .00100 and .00099; the control .00104 and .00104). As the life meets a new frame its picture is still better than without the loss (9.7 and 9.8 grey levels a pixel against 10.2 and 10.1; the control 8.9 and 8.9). These are the lives' own numbers on their own world, not a yardstick.

**The dots.** A dot is a square of 2 px that flies straight at .5 to 2 px a tick. None of the six lives dreams the dots past a few ticks (a scratch count: how much of a dot's own brightness the dream shows within 1 px of its true place, 0 to 1; beside it the same count at places where no dot is):

| The dots in the dream (the exam, 256 starts; of a dot's own brightness, 0 to 1, at the best place within 1 px) | codes | codes, again | dreamed ticks | dreamed ticks, again | no gradient | no gradient, again |
|---|---|---|---|---|---|---|
| Dreamed tick 1, at the dots' true places | .643 | .630 | .525 | .533 | .584 | .576 |
| Dreamed tick 2, at the dots' true places | .323 | .324 | .234 | .230 | .334 | .333 |
| Dreamed tick 4, at the dots' true places | .111 | .109 | .075 | .078 | .155 | .153 |
| Dreamed tick 8, at the dots' true places | .053 | .056 | .026 | .024 | .062 | .064 |
| Dreamed tick 1, at places where no dot is | .023 | .031 | .020 | .019 | .026 | .022 |
| Dreamed tick 2, at places where no dot is | .023 | .030 | .017 | .017 | .024 | .020 |
| Dreamed tick 4, at places where no dot is | .025 | .031 | .016 | .011 | .026 | .023 |
| Dreamed tick 8, at places where no dot is | .031 | .045 | .015 | .015 | .033 | .029 |

At dreamed tick 4 a dot shows .075 to .155 of its brightness at its place, where places without a dot show .011 to .031; at tick 8 .024 to .064 against .015 to .045, hardly more. With the gradient the dots go a little sooner (at tick 2 .234 and .230 against .323 and .324 without the loss; the control .334 and .333). At the next frame the dots' pixels are predicted no worse (skill .416 and .415 against .400 and .407; the control .438 and .447).

**What the code keeps is unchanged,** as it should be (the eye and the hand learn as before):

| What the code keeps of a disc | codes | codes, again | dreamed ticks | dreamed ticks, again | no gradient | no gradient, again |
|---|---|---|---|---|---|---|
| The food as repainted: from its true place, px (median) | .025 | .026 | .026 | .026 | .026 | .027 |
| The food: a ruler through 2 repainted frames, off its heading by, px a tick (rms) | .042 | .044 | .047 | .051 | .045 | .053 |
| The poison as repainted: from its true place, px (median) | .065 | .066 | .065 | .066 | .066 | .066 |
| The poison: a ruler through 2 repainted frames, off its heading by, px a tick (rms) | .112 | .112 | .110 | .109 | .111 | .112 |

### 8. A second seed

Mine, added after the review. Seed 2 has its own world (food discs with radii of 8.8 and 8.9 px, poison discs of 7.4 and 5.3; seed 1: 9.5 and 10.9, 5.4 and 7.8) and the same exam. One run of each kind of life: without the loss (vm-00134's AD16 with seed 2), with it, and the control. There is no second run on this seed, so the yardsticks are seed 1's: two runs of one life have differed by up to .058 of the food's heading error, .119 of the share held on its course, .080 of the food held at tick 8, .043 of the poison and .014 of next-frame skill (vm-00136, vm-00137).

| Seed 2, the exam (256 starts; on their course at tick 8: food 294, poison 342) | codes | dreamed ticks | no gradient | a ruler through the last 2 frames |
|---|---|---|---|---|
| Next frame: skill against copy | .506 | .531 | .510 | – |
| The food held at dreamed tick 4, every disc | .715 | .830 | .781 | .807 |
| The food held at dreamed tick 8, every disc | .371 | .551 | .477 | .635 |
| The food held at dreamed tick 16, every disc | .105 | .213 | .168 | .297 |
| The food held in most dreams for, ticks | 6 | 9 | 7 | 10 |
| The poison held at dreamed tick 4, every disc | .814 | .926 | .904 | .904 |
| The poison held at dreamed tick 8, every disc | .439 | .654 | .607 | .750 |
| The poison held at dreamed tick 16, every disc | .109 | .244 | .225 | .369 |
| The poison held in most dreams for, ticks | 7 | 10 | 10 | 13 |
| The dream beats copy and the mean frame for, ticks | 11 | 17 | 15 | – |
| The dream at tick 8: skill against copy | .552 | .701 | .645 | – |
| The food on its course: off its heading by, px a tick (rms) | .357 | .223 | .307 | .078 |
| The food on its course: share of the true way gone | .945 | .963 | .951 | .999 |
| The food on its course: held within 2 px at dreamed tick 8 | .514 | .694 | .612 | .986 |
| The food on its course: to the side at the first dreamed tick, px (rms) | .290 | .243 | .282 | .113 |
| The food on its course: what dreamed tick 8 adds to the side, px (rms) | .682 | .563 | .569 | .071 |
| The poison on its course: off its heading by, px a tick (rms) | .241 | .163 | .198 | .098 |
| The poison on its course: share of the true way gone | .865 | .850 | .875 | 1.001 |
| The poison on its course: held within 2 px at dreamed tick 8 | .532 | .725 | .716 | .950 |
| The poison on its course: to the side at the first dreamed tick, px (rms) | .263 | .236 | .260 | .139 |
| The poison on its course: what dreamed tick 8 adds to the side, px (rms) | .726 | .649 | .409 | .089 |
| Bright pixels at dreamed tick 32 (the world 695) | 568 | 600 | 526 | – |

- **With the gradient the gain is there again, on new discs.** The food is held in most dreams for 9 ticks against 6 (the ruler 10), at dreamed tick 8 in .551 of the dreams against .371; the poison for 10 ticks against 7, at tick 8 in .654 against .439. A food disc on its course is off its heading by .223 px a tick against .357, a fall of .38 (seed 1: .42); the poison's by .163 against .241, a fall of .32 (seed 1: .27). In vm-00121 this seed's exam gained nothing from dreamed steps on patches (the food held at tick 8 in .250 of the dreams against .264).
- **Without the gradient the food gains less than on seed 1.** The control's heading is .307 px a tick: .051 of the arm's .134, and no more than two runs of one life can differ by. It holds the food for 7 ticks (the arm 9, without the loss 6), at tick 8 in .477 of the dreams (.105 of the arm's gain of .180), on its course within 2 px in .612 of the cases (the arm .694, without the loss .514). The arm leads the control by .083 px a tick in the food's heading, where two runs have differed by up to .058. That is one run of each: a second run of the control .058 better would bring its share to .81, inside seed 1's .55 to .93. In the shares of the food held the arm's lead (.074 and .082) is inside what two runs differ by.
- **The poison:** the control holds it for 10 ticks as the arm does, at tick 8 in .607 of the dreams against .654 (.047 apart, where two runs have differed by up to .043); its heading is .198 px a tick against .163 (without the loss .241).
- **The next frame did not pay:** skill .531 with the gradient against .506, the control .510 (the arm .021 ahead of it, where two runs have differed by up to .014).
- **The pace** was good on this seed without the loss (.945 of the true way) and is .963 with it; the poison's is not moved (.850 against .865), as on seed 1.
- **The first dreamed tick** is a little finer to the side (.243 px against .290; the control .282) and further behind (.249 px against .143), as on seed 1 with the gradient. Here the control's is further behind too (.194), where on seed 1 it was the least behind.
- **Two things seed 1 showed are not seen in this one run.** The dream fades nearly as without the loss (600 bright pixels at dreamed tick 32 against 568, the control 526; the world 695). Seed 1's two control runs are 177 apart in this count, so one run says little. And fewer discs are found in the dream at tick 8, not more: a food disc on its course in 285 of 294 cases with the gradient and 275 without it, against 290 without the loss (seed 1: 294 and 294, 294 and 293, against 280 and 284).
- **A longer history:** from 8 real frames shown to 32 the poison's heading goes from .175 to .158 px a tick with the gradient and from .188 to .173 without it, and from .260 to .232 in the life without the loss. That life gains as much, so what section 5 read for the poison is seed 1's alone.

| Seed 2, the lives' own world after their end (64 starts; on their course at tick 8: food 71, poison 80) | codes | dreamed ticks | no gradient | a ruler through the last 2 frames |
|---|---|---|---|---|
| Next frame: skill against copy | .660 | .690 | .751 | – |
| The food held at dreamed tick 4, every disc | .844 | .938 | .930 | .852 |
| The food held at dreamed tick 8, every disc | .422 | .750 | .711 | .641 |
| The food held at dreamed tick 16, every disc | .133 | .289 | .273 | .281 |
| The food held in most dreams for, ticks | 7 | 11 | 11 | 10 |
| The poison held at dreamed tick 4, every disc | .820 | .953 | .938 | .938 |
| The poison held at dreamed tick 8, every disc | .453 | .641 | .695 | .789 |
| The poison held at dreamed tick 16, every disc | .109 | .219 | .273 | .383 |
| The poison held in most dreams for, ticks | 7 | 10 | 11 | 14 |
| The dream beats copy and the mean frame for, ticks | 12 | 19 | 18 | – |
| The dream at tick 8: skill against copy | .612 | .781 | .781 | – |
| The food on its course: off its heading by, px a tick (rms) | .240 | .133 | .185 | .058 |
| The food on its course: share of the true way gone | .969 | .971 | .970 | .987 |
| The food on its course: held within 2 px at dreamed tick 8 | .563 | .887 | .859 | 1.000 |
| The food on its course: to the side at the first dreamed tick, px (rms) | .203 | .199 | .182 | .091 |
| The food on its course: what dreamed tick 8 adds to the side, px (rms) | .431 | .294 | .288 | .053 |
| The poison on its course: off its heading by, px a tick (rms) | .275 | .159 | .157 | .086 |
| The poison on its course: share of the true way gone | .846 | .846 | .925 | .989 |
| The poison on its course: held within 2 px at dreamed tick 8 | .525 | .738 | .825 | 1.000 |
| The poison on its course: to the side at the first dreamed tick, px (rms) | .292 | .217 | .226 | .118 |
| The poison on its course: what dreamed tick 8 adds to the side, px (rms) | .615 | .395 | .423 | .080 |
| Bright pixels at dreamed tick 32 (the world 648) | 552 | 607 | 570 | – |

- **On its own food discs every life of seed 2 dreams finer than on the exam,** the one without the loss too (.240 px a tick against .357; the poison's heading is not finer at home, .275 against .241), **and the loss gains on both:** .133 against .240 at home, .223 against .357 on the exam. The home set is small: two runs of one life have differed there by up to .149 of the food's heading error (vm-00137), more than this gain of .107. What this seed adds is the exam's gain; how its home compares is not measured by one run.
- At home the control is nearer the arm: the food is held for 11 ticks by both (without the loss 7; the ruler 10), at tick 8 in .750 and .711 of the dreams against .422; the heading is .185 against the arm's .133. The poison is held a little longer by the control (11 ticks against 10; at tick 8 in .695 of the dreams against .641). The set is small (64 starts).
- **At the next frame the control is ahead on its own world, as on seed 1** (.751 against .690; without the loss .660), and not on the exam.

The long dreams and the dots, by the scratch counts of sections 6 and 7:

| Seed 2: the long dreams (the exam, 32 dreams of 200 ticks) | codes | dreamed ticks | no gradient | the world |
|---|---|---|---|---|
| Tick 1: bright pixels | 678 | 672 | 673 | 694 |
| Tick 32: bright pixels | 554 | 603 | 522 | 694 |
| Tick 64: bright pixels | 530 | 587 | 443 | 694 |
| Tick 100: bright pixels | 488 | 582 | 406 | 695 |
| Tick 200: bright pixels | 327 | 569 | 341 | 693 |
| Tick 1: of them at an edge | .370 | .363 | .367 | .364 |
| Tick 32: of them at an edge | .347 | .349 | .367 | .365 |
| Tick 64: of them at an edge | .312 | .327 | .346 | .363 |
| Tick 100: of them at an edge | .367 | .314 | .320 | .365 |
| Tick 200: of them at an edge | .612 | .303 | .296 | .364 |
| Tick 1: patches like a food disc | 1.97 | 1.97 | 2.00 | 1.97 |
| Tick 32: patches like a food disc | 1.75 | 1.94 | 1.75 | 2.00 |
| Tick 64: patches like a food disc | 1.62 | 1.94 | 1.56 | 2.00 |
| Tick 100: patches like a food disc | 1.66 | 1.91 | 1.50 | 2.00 |
| Tick 200: patches like a food disc | 0.81 | 1.94 | 1.34 | 1.97 |
| Tick 1: patches like a poison disc | 1.97 | 1.97 | 1.97 | 2.00 |
| Tick 32: patches like a poison disc | 1.22 | 1.88 | 1.81 | 1.97 |
| Tick 64: patches like a poison disc | 0.91 | 1.62 | 1.59 | 2.00 |
| Tick 100: patches like a poison disc | 0.72 | 1.50 | 1.12 | 1.97 |
| Tick 200: patches like a poison disc | 1.56 | 1.12 | 0.56 | 1.97 |
| Tick 1: the size of a patch like a food disc, px | 261 | 260 | 252 | 265 |
| Tick 32: the size of a patch like a food disc, px | 240 | 241 | 226 | 261 |
| Tick 64: the size of a patch like a food disc, px | 259 | 242 | 220 | 262 |
| Tick 100: the size of a patch like a food disc, px | 235 | 248 | 227 | 262 |
| Tick 200: the size of a patch like a food disc, px | 219 | 243 | 214 | 266 |

- **With the gradient the long dream is a disc world to its end on this seed too:** 1.94 patches like a food disc a frame at tick 200 (the world 1.97), clean (.303 of the pixels at an edge; the world .364). It keeps fewer poison discs (1.12 patches like one against the world's 1.97) and less stuff (569 bright pixels against 693).
- **The dreamed food discs are smaller than the exam's:** a patch like a food disc has 243 px at tick 200, where the exam's have 266. This life's own food discs have 242 and 249 px, which fits the reading of section 6. But all three lives of this seed, the one without the loss too, are at 226 to 241 px by tick 32, and fading alone would look the same.
- **Without the gradient the long dream is clean and loses things:** 1.34 patches like a food disc and .56 like a poison disc at tick 200, 341 bright pixels. The life without the loss has .81 patches like a food disc, frays (.612 of its pixels at an edge; its ragged patches count as poison discs) and has 327 bright pixels. So on this seed the control's long dream is not worse than with no such loss, as it was on seed 1; the life with the gradient keeps the most food discs here too (1.94 against 1.34 and .81; one run each).

![The second seed's long dreams at tick 200](images/long200_s2.png)

*Dreamed tick 200 of 11 of the exam's 32 long dreams, the three lives of seed 2 under the world's own continuation.*

| Seed 2: the dots in the dream (the exam, 256 starts; of a dot's own brightness, 0 to 1, at the best place within 1 px) | codes | dreamed ticks | no gradient |
|---|---|---|---|
| Dreamed tick 1, at the dots' true places | .683 | .508 | .567 |
| Dreamed tick 2, at the dots' true places | .365 | .214 | .289 |
| Dreamed tick 4, at the dots' true places | .155 | .068 | .122 |
| Dreamed tick 8, at the dots' true places | .068 | .024 | .058 |
| Dreamed tick 1, at places where no dot is | .028 | .022 | .021 |
| Dreamed tick 2, at places where no dot is | .027 | .020 | .022 |
| Dreamed tick 4, at places where no dot is | .024 | .013 | .017 |
| Dreamed tick 8, at places where no dot is | .042 | .017 | .027 |

- **The dots go sooner with the gradient, as on seed 1:** at dreamed tick 2 a dot shows .214 of its brightness at its place against .365 without the loss (the control .289), at tick 4 .068 against .155 (places without a dot: .013 to .024).

**Read together.** On both seeds, in every run: the loss with the gradient lengthens the food's reach on new discs to 9 ticks of the ruler's 10 and the poison's to 9 or 10 of its 13, with a fall of about two fifths in the food's heading error; next-frame skill on the exam does not pay; the food's first dreamed tick falls further behind; a dream of 200 ticks keeps its food discs; the dots go sooner. Not settled, because seed 2 has one run and the seeds differ: how much of the food's gain comes without the gradient (three quarters of the heading's on seed 1, .38 on seed 2's one run), whether the dream stops fading, whether more discs are found, and whether the control's long dream is worse than with no such loss.

## Against the readings set before the lives

The lines were set for seed 1; seed 2 is beside them.

| Reading (task 00151) | Result |
|---|---|
| A gain: the food's heading error under .26 px a tick on the exam in both runs | Yes: .182 and .207. The control too: .245 and .217. Seed 2: .223 with the gradient, .307 without it (its life without the loss: .357) |
| A clear success: under .18, with the pace at .93 or more | No: .182 with .927 (narrowly), and .207 with .931 |
| Guard: next-frame skill on new discs not under .515 | Held: .582 and .583 (the control .591 and .603). Seed 2, whose life without the loss has .506: .531 (the control .510) |
| Guard: a disc still found at tick 8 in .93 or more of the dreams | Held: .997 to 1.000 in the four lives of seed 1, both kinds. Seed 2: .969 with the gradient and .935 without for the food (without the loss .986), .991 and .997 for the poison |
| Guard: the dreamed discs not fading faster (bright pixels at tick 32: 575 and 594 without the loss, the world 695) | Held for the arm: 720 and 779. The control: 755 and 578. Seed 2 (without the loss 568): 600, and the control 526 |
| Home against the exam: finer at home only would mean variety next | Finer on both alike on seed 1 (.189 and .188 at home, .182 and .207 on the exam). On seed 2 the food's heading is finer at home than on the exam in every life, the one without the loss too, and the loss gains on both (.223 against .357 on the exam; .133 against .240 at home, where two runs differ by up to .149) |
| The control against the arm: both alike would mean the gradient is not what does it | Not settled: the control takes three quarters of the heading's gain on seed 1 (by the means; the arm's lead inside what two runs differ by) and .38 on seed 2's one run (the lead .083, outside it). In the long dream the lives with the gradient keep their food discs; without it most are lost on seed 1 and a third on seed 2 |

## My expectations (written in the task plan before any life)

- **Right:** a gain; about .20 px a tick on the life's own discs (.189 and .188).
- **About right:** the pace "up to .93 or more" (.927 and .931); the first dreamed tick "about .20 px to the side" (.209 and .225), though I had expected it to get finer and it hardly did.
- **Better than expected on seed 1:** the heading on the exam (.182 and .207; I had said .22 to .26, and seed 2's .223 is inside that), and the exam as good as home.
- **Not right on either seed:** the control taking about half of the gain (three quarters on seed 1, .38 on seed 2's one run; near half only in their mean).
- **Wrong:** the discs fading faster (they fade less on seed 1 and no faster on seed 2), next-frame skill paying a little (it rose), the speed (11 to 12 ticks a second, not 15).
- **Not foreseen:** that the long dream is still a world with the gradient (and on seed 1 worse than before without it); that the food's first dreamed tick falls further behind with the gradient; the dots.

## What it says about the next step

- **It fits vm-00137's reading in its outcome, not in its mechanism.** I had expected the gradient to reach the first dreamed tick and make it precise. The first tick got hardly finer to the side (.209 and .225 px against .257 and .235; seed 2 .243 against .290) and fell further behind; the dream's error grows more slowly, and a part of that comes without the gradient (three quarters of the heading's gain on seed 1, .38 on seed 2's one run). What the loss teaches is to go on from its own dreamed codes.
- **The universal model may be able to have a part of it,** since the control needs no gradient through the dream and self-forcing is such a training. How large a part is open: three quarters of the heading's gain on seed 1, .38 on seed 2's one run. On seed 1 the universal model's self-forcing already took the food's heading from .391 and .370 px a tick to .297 and .329 in its two runs (by the means a gain of .068; the control here .107); over six seeds it gained nothing on the exam (vm-00121), and on seed 2, where it held the food at tick 8 in .250 of the dreams against .264, the control here holds it in .477 against .371. Among the differences here: every window has dreamed ticks (there 2 of 7), 7 of them (there up to 3; up to 7 harmed), 24 real frames stand before them (there the window is 8 frames), the dreamed ticks are learned beside the real ones and not in their place, and codes are fed back as they are where pixels are decoded with `pair`. Which of these matters is not known.
- **The long dream is the code model's matter.** In these lives the ones with the gradient through the dream keep their food discs for 200 ticks. The universal model's long dream of the disc world already keeps its discs without any of this (vm-00122, by eye and a scratch count: every one of 16 dreams of a life of 200k still shows its solid discs at ticks 901 to 1,000), so nothing is read from the control's long dream for it.
- **The focus's line** was a dreamed disc held as long as the ruler holds it: on both seeds the food is at 9 ticks where the ruler has 10, the poison at 9 and 10 where the ruler has 13, and on a straight course the ruler is still 2.3 to 2.8 times finer in the food's heading.

## Next, for the owner's word

1. **The same loss in the universal model** (what I would do next): dreamed steps in every replayed window, learned beside the real ones, with real frames enough before them (a longer window or fewer tokens a frame). The control says a part of the gain needs no gradient through the dream; how large a part is what this would show. One or two seeds an arm.
2. **Two guards in the code model:** the court (the ball's 12 ticks must stay), and K = 16.
3. **A life without the loss given the same time,** so that the gain is not the longer learning's.
4. **Whether moves come back** once a dreamed disc is held as long as the ruler holds it (the food is at 9 of 10 ticks): the owner's decision.

## Limits

- Two seeds: seed 1 in two runs an arm, seed 2 in one. What the seeds differ in (the control's share, the fading, the discs found, the control's long dream) cannot be told from what a second run of seed 2 would differ by, which was not run.
- In vm-00121 seed 1 was the only one of six seeds where training on dreamed steps gained on the exam. Seed 2 gains here; seeds 3 to 6 were not run.
- The gain with the gradient is two to four times what two runs of one life differ by (the food's heading: .13 to .14 px a tick against .06; the food held at tick 8: .18 to .30 against .08). The difference between the arm and the control in the short dream is not beyond it on seed 1. On seed 2's one run it is in the food's heading (.083 px a tick against .058) and a little in next-frame skill and the poison held at tick 8 (.021 against .014; .047 against .043), not in the shares of the food held.
- The bright pixels at dreamed tick 32 differ by up to 177 between two runs of one life here, so nothing is read from one run's fading. On a life's own world (64 starts) two runs differ by up to .149 of the food's heading error (vm-00137).
- The lives with the new loss took two to four and a half times the time a tick and had a second loss term of equal weight. No plain life with that much learning was run.
- K = 8 only, the unrounded code only, 60,000 ticks only. The court was not run.
- The exam's dream slides its window (31 real frames, then its own); the dream in the loss stands at the end of a window with 24 real frames before it. With the window not yet full the lives keep their pace better (the food too slow by .063 and .045 px a tick when shown 8 real frames, .108 and .101 when shown 32; vm-00134's code .158 and .155 against .182 and .180). I have not looked into why.
- The long dreams and the dots are scratch counts. A patch "like a food disc" is a solid bright patch that a square of 7 px fits into; "like a poison disc" is what is left of the bright pixels, with gaps of 1 px filled, that a square of 5 px fits into: nothing tests for a round shape or a checker.
- The drift part reads only discs that keep their course (294 food and 342 poison discs at tick 8 on the exam; 46 and 80 on seed 1's own world, 71 and 80 on seed 2's).
- The dreams were made on the RTX 4090. An unrounded code's dream of one stretch differs with the card late in the dream (vm-00136); a strip or a video shows a sample.

## Reproduction

```bash
cd visual-motor-agent/00138-loss-on-dreamed-ticks
make runs CARD=0 ARMS="FD8 CD8"     # two lives together on a card, about 90 minutes
make runs CARD=1 ARMS="YFD8 YCD8"
make score CARD=1                   # the exam, the life's own world, what the code keeps (about 2 minutes a life)
make runs CARD=0 ARMS="FD8 CD8" SEED=2; make runs CARD=1 ARMS="AD16" SEED=2; make score CARD=1 ARMS="AD16 FD8 CD8" SEED=2
make table                          # the lives side by side, the drift part's tables; SET=home64: the lives' own world
make table2                         # the same for the second seed
make images                         # images/drift.png, history.png, strip_discs.png, long_discs.png
make video                          # exp_00138/videos/ahead_discs.mp4, ahead_long.mp4
make test                           # tests/test_latent_wm.py (28), tests/test_drift.py (7)
```

Scratch (not reproduced by the Makefile): `exp_00138/scratch/long138.py` (the long dreams' shapes, the dots, `images/long200.png`, `images/long200_s2.png`), `gen138.py` (these tables from the scored files), `check138.py` (the numbers this report quotes, counted again from the files: 187 checks, none failed).

The whole dev suite with this experiment's code: 2,283 passed, 34 skipped.

Videos: `exp_00138/videos/ahead_discs.mp4` (four stretches of the exam, 32 dreamed ticks: the world, vm-00134's code, the loss on dreamed ticks, the control; the true places outlined), `ahead_long.mp4` (three stretches, 200 dreamed ticks, both runs of each arm).

## Files

- `dev/latent_wm.py`: `--ahead`, `--ahead_cut`, `--ahead_w`; `Predictor.forward(keep=)`, `Predictor.more`, `Block.more`, `Model.ahead`, `Model.ahead_plain`, `Model.far`; the log's `ahead_code` and `ahead_pix`.
- `dev/tests/test_latent_wm.py` (28).
- `00138-loss-on-dreamed-ticks/Makefile`, `images/`.
