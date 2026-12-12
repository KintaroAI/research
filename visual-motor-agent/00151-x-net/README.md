# vm-00151: An X-Shaped Net, a Frame and a Movement Image Through One Shared Layer

**Date:** 2026-12-11
**Status:** Complete (2026-12-11; 20 lives, seeds 1 and 2, one run each: a look, not a measurement); the code read independently beside the lives, the report read independently and rewritten after that reading (the rewritten parts were not read again)
**Source:** `exp/vm-00151` (code: `visual-motor-agent/dev/`; the lives ran `dev/x_net.py` as kept in `exp_00151/src/x_net_lives.py`; everything a life runs is the same text in the tagged file, and only the scoring was changed after, section 7)
**Outputs:** `~/data/research/visual-motor-agent/exp_00151/`
**Task plan:** [`../tasks/00164-x-net.md`](../tasks/00164-x-net.md)

## Goal

The owner's idea (2026-12-11, after vm-00150), in their words: "we need to have X type of network - where we have 2 inputs and 2 outputs for the model but one layer should be shared - the idea is to have some layer that encodes both - frame and movement - the question would be then - will it be able to restore movement if only frame is fed or vice versa".

Two inputs, the frame and vm-00150's movement image (the trail), each through its own eye; one shared layer that everything must pass; two hands that paint a frame and a movement image from that layer alone. What does the shared layer give back of the input that is missing? To my proposal of five arms the owner answered "All five arms" (the net taught with every feeding; taught with both inputs only; two controls that only ever get one input; the first again, painting the next tick).

## In short

A look, not a measurement: two seeds, one run each. Numbers in pairs are seed 1 and seed 2, on worlds the lives have not seen, the mean over the six checkpoints of the second half.

- **Given the movement image alone, the net gives the frame back.** Every disc is found within 2 px in the frame it paints (none of 13,440 food discs and 13,440 poison discs missed at any checkpoint), and in the court all but 1 to 3 balls and up to 5 paddles of some 6,600 a checkpoint. The arithmetic lets expect much of it: what has moved in the last ticks is in a movement image, and the scenery is the same in every frame. Without any net, the movement image laid on the mean frame already has .805 of the food discs and .639 of the poison discs within 2 px, in a picture off by 19.4 grey levels a pixel. What the net adds is the picture (off by 9.1 and 8.0) and the things that have faded: a paddle whose picture has not changed for 12 ticks and more is still held, because the net reads the few grey levels that are left of it.
- **Given the frame alone, it gives back where things move and not which way.** In the disc world the way reads +.011 and +.010 for the food discs and +.008 and +.005 for the poison discs, on a number where 1 is the right way and 0 is none: it paints a ring round each disc where the world has a trail. So it is on four exams and on the lives' own worlds after their end (all within .04 of 0), at every checkpoint, and in a net that only ever gets the frame (+.003 and +.002). Of where the movement is, it gives most of what one frame holds: .762 and .772 for the food and .727 and .707 for the poison, where a painter without a net that knows the frame and no way reads .868 and .745. One frame does not hold the way, and the shared layer cannot make it.
- **On ticks its life has lived the same net does paint the way: from memory, not from the frame.** The weights hold the whole life. With the last weights the food's way reads +.761 and +.837 on the life's first ticks (each drawn again about 27 times in its learning), +.541 and +.686 at ticks 55,201 to 57,300 (drawn again less than once) and +.016 and −.035 on the same world after the life's end. The net learns from a batch of 8 ticks, 7 of them drawn from all its life, and in the disc world no frame of a life comes twice, so a frame tells the tick.
- **In the court one frame does tell much of the way, because the script's paddle runs after the ball:** +.898 and +.898 for the paddle and +.299 and +.306 for the ball. A painter without a net that knows only which side of the paddle the ball is on gets +.815 and +.194. This is the court's rule read off one frame, not a way restored by the shared layer.
- **A shared layer is not enough by itself.** The net taught with both inputs only gives back nothing of a missing input in the disc world: given the movement image alone, no disc is held in its frame (.000 and .000); given the frame alone, its movement image has .097 and .209 of where the food is; and run with both eyes and one picture blank, each of its pictures follows its own input and nothing crosses. What restores is being taught with an input missing.
- **Sharing the layer costs in the pictures, not in the plan's numbers.** By the plan's rule the net taught every feeding is not told apart from the nets that only ever get one input; but six of those twelve numbers stand at a ceiling or at the measure's zero in both arms. In the pictures it costs: from the movement image alone it paints the frame at 9.15 and 7.96 grey levels where the net that only ever gets the movement image has 7.46 and 6.04 (at all six checkpoints on both seeds), and with both given it copies at 8.93 and 7.65 where the net taught with both only has 5.22 and 4.38. Against the net that only ever gets the frame nothing is lost.
- **Painting the next tick (the same net, predicting).** Given the movement image alone it predicts as well as with both, and its dream is the same with either. From the frame alone its sharp next frame of new discs is worse than copying the last (−.290 and −.203) and as expected values a little better (+.071 and +.111); in the court it is better either way (+.367 and +.367 sharp), by the paddle. Its dream holds the exam's food discs at dreamed tick 8 in .638 and .584 of the cases over the second half (.719 and .637 at its end, still rising; a ruler through the last two frames .635) and the court's ball at dreamed tick 16 in .485 and .464 (between .329 and .611 by the checkpoint; the ruler .088). vm-00150's small CNN stood at .133, .114 and .128 for the ball; the project's transformers on frame codes stand at .409 to .698 on the same exam. So this is new for a small CNN on pixels and not a new level for the project, and what makes it (the memory in its learning, the shared layer, the size) was not set apart.
- **The readings.** An independent reading of the code beside the lives found the lives right and found the next-tick arm's way without a zero, two readings without yardsticks, the life's own log flattered by memory, and twelve wrong versions of the code that passed the tests: all mended before any score was read. An independent reading of the report found every table right by a recount of its own (1,630 numbers from the arrays; 573 numbers of nine checkpoints painted and scored again by its own loop) and the owner's question answered as the report answers it by two measures of its own, and found five statements worded past their evidence or wrong (what sharing costs, the next frame "worse than copying", the account of the memory, the paddle that has stood, "where" without a yardstick) and smaller ones: each counted again with the project's scoring and rewritten; the rewritten parts were not read again.

![The way the painted movement image tells](images/way.png)

*The way (1: the right way; 0: none) by what the net is given, on the working exam. Given the frame alone a disc's way is not there; the court's is, in part, by the script's rule.*

![One tick of a disc world the life has not seen](images/restored_discs.png)

*A disc world the life has not seen (spare seed 3001, tick 260; fixed beforehand). Top: the frame. Bottom: the movement image (mid grey: nothing moved). Given the frame only, the net paints a ring round each disc; given the movement only, it paints the frame.*

![One tick of a court the life has not seen](images/restored_court.png)

*The court (the same seed and tick). Given the frame only, the ball's trail is painted two ways it could have come, the paddle's the way the paddle did come.*

## 1. The net

`dev/x_net.py` (PyTorch, beside the universal model; it uses `dream_cnn.py`'s blocks, losses and decoding).

- **Two inputs.** The frame I(t), 64 x 64 grey levels, and vm-00150's movement image M(t) of the same size: the frame less a fading average of the frames before, signed, in −1 .. 1 (the trail, fade .8; one step: M(t) = I(t) − I(t−1) + .8 x M(t−1)).
- **Two eyes.** A CNN each, its picture down to 8 x 8 places (128 channels). The two outputs are added.
- **The shared layer.** One block on the sum, then the code: 32 numbers a place, in −1 .. 1 (2,048 numbers). Nothing goes round it: no skip from an eye to a hand.
- **Two hands.** A mirrored CNN each, from the code alone to the chances of a frame's 32 grey bins and of a movement image's 33 bins over −1 .. 1.
- **A feeding** is which inputs are given: both; the frame alone (the movement eye is not run, so nothing of a movement image can reach the code); the movement image alone (the frame eye is not run).
- **Learning.** One AdamW step a tick on a batch of 8 ticks: the newest tick and 7 drawn from all the life so far (mine: the question is what a layer can hold, so the net is given its memory to learn from; vm-00150's CNN learnt from the newest tick alone). For every feeding the arm is taught, the frame's two-hot cross-entropy and the movement image's are added.
- **What is painted:** the same tick's two pictures (`--ahead 0`: to restore), or the next tick's (`--ahead 1`: to predict).
- 2,252,801 parameters. A picture is decoded sharp (`pair`, the project's decoding) or as every pixel's expected value (`mean`).

With both inputs given and the same tick painted the task is copying through the code: it shows what passes the shared layer at all. The owner's question is the two other feedings.

## 2. The lives

The disc world (`configs/W1_discs.json`: 2 food discs at 1.5 px a tick, 2 chequered poison discs at .75, on a torus, with drifting dots) and the Breakout court played by a script (`configs/W1_breakout.json`: the paddle runs after the ball as it was 6 ticks ago), both at full speed. 60,000 ticks a life, a checkpoint every 5,000 ticks, seeds 1 and 2, one run each: 20 lives, all on the RTX 3090.

| Arm | Taught with | Paints | What it is for |
|---|---|---|---|
| X3 | both, the frame alone, the movement image alone | the same tick | the owner's net: every feeding taught |
| X1 | both only | the same tick | is a shared layer enough by itself? It is never taught a missing input, and is tested with one |
| XF | the frame alone | the same tick | a control: a net that only ever gets the frame |
| XM | the movement image alone | the same tick | a control: a net that only ever gets the movement image |
| XP | both, the frame alone, the movement image alone | the next tick | the same net predicting |

A life's name is its arm, its world's letter (D the discs, B the court) and its seed (`X3D_s1`). A life seeds its weights with its seed, so every arm of a seed is born with the same weights in the same world, and a second run of a seed would be a near-copy (vm-00150): the second seed is the only yardstick here.

## 3. The measures

Everything is read with the weights as they are, on worlds the life has not seen: the working exam (seed 1001: 16 copies of the world, every 5th tick from tick 200 on, 6,720 ticks), at the six checkpoints of the second half (35,000 to 60,000 ticks); at 60,000 ticks also three exams of other discs and courts (spare seeds 3001 to 3003), the life's own world after its end, and stretches of the ticks the life has lived (each 2,100 ticks, every 5th: 420 ticks). No part of the net enters a measure.

- **The painted frame:** its skill against the exam's mean frame, and **the things the project's reader finds and holds within 2 px** (`wm_measures.locate`), by kind.
- **The painted movement image:** its skill against an empty one, and **the way.**

**The way.** A movement image says two things of a thing: where it is, and which side it came from. To read the second apart, the image the thing would have had coming the other way round is made from the exam's own frames: the thing's path of the last 30 ticks is turned half round about its place in the frame the net is given, each of those frames is painted again with the thing at its other place, and everything else is left as it was. The painted image is then written as the nearest

    a x (the true image) + b x (the other way's image)

within 8 px of the thing's rim, by least squares over all things of a kind. **The way is a − b:** 1 for the true image, −1 for the other way's, 0 for a picture that tells no way (half of each, or neither). **Where is a + b:** 1 if what the two images share is there (it is not a share of anything and has no ceiling at 1: it grows with whatever near the thing is the same in both images, the trails of dots among it; section 4 sets a painter without a net beside it). Both are read with the expected value (what the net knows; a sharp decoding paints a pixel the net is unsure of at its most probable value), with the sharp one beside it.

Only things that fly free are read for the way: a thing is left out if it has stood still, if another thing lies within the reach of its image, or if its path turned round would lead through a wall. On the working exam that leaves 3,490 of the 13,440 food discs of a checkpoint, 4,227 of the 13,440 poison discs, 3,928 of the 6,590 balls and 2,884 of the 6,720 paddles.

Checked where the answer is known (`tests/test_x_net.py`):

- the true image reads 1 and 0, the other way's 0 and 1, half of each .5 and .5, an empty one 0 and 0;
- put back where it was, every thing gives the true movement image again from the world's own frames, in both worlds, for the same tick and for the next;
- a picture made of the frame given alone (no way can be in it) reads a way within .05 of 0 in the disc world and within .1 in the court, for the same tick and for the next; the code's independent reader found .01 and, for the court's ball, .04 on exams of the lives' size.

Two forms of this measure were wrong and were caught by such checks before any score was read: turning only the last 8 ticks of a path (a picture with no way read −.10 to −.17; mine, caught by a synthetic disc), and, for the next-tick arm, turning the path about the thing's place at the painted tick in place of its place in the frame given (a picture with no way read −.15 to −1.7; the code reader's find).

## 4. Results by the plan's readings

The readings and their words were set in the plan before any life, and changed where the code's independent reader found them wanting, before any score was read (section 7). Every cell is seed 1 / seed 2: the mean over the six checkpoints of the second half on the working exam, with the weights as they are. A word needs both seeds. A frame's numbers are the sharp picture's; a movement image's are the expected value's unless a table says otherwise.

### The disc world: the test of the owner's question

**Reading 1. Given the frame alone, the movement image it paints** (arm X3):

| Thing | Of the true image (a) | Of the other way's (b) | The way (a − b) | By the plan's words | Where (a + b) | The way, decoded sharp | Things read a checkpoint |
|---|---|---|---|---|---|---|---|
| the food | .386 / .391 | .375 / .381 | +.011 / +.010 | not restored | .762 / .772 | +.011 / +.011 | 3490 / 3490 |
| the poison | .367 / .356 | .360 / .351 | +.008 / +.005 | not restored | .727 / .707 | +.007 / +.004 | 4227 / 4227 |

By the plan's words the way is **not restored** and where is **there**, on both seeds, for both kinds of disc. The painted image is nearly half the true image and half the image of the disc come from the other side (seed 1's food discs: .386 and .375): a ring, the two trails laid over each other.

"Where" is a + b and not a share of anything, so it needs a yardstick (the report's reader, made again with the project's scoring: `scratch/floors151_discs.py`). Two painters without a net that know the frame and no way: the ring (every disc's movement image had it come straight to its place from each of 24 directions, averaged), and the ring with a dot's mean movement image round every dot the frame shows. "Explained" is one less the squared error over the true image's squares, near a disc:

| Painter | The food: a | The food: b | The food: the way | The food: where | The poison: a | The poison: b | The poison: the way | The poison: where | The food: explained | The poison: explained |
|---|---|---|---|---|---|---|---|---|---|---|
| no net: the ring | .389 | .385 | +.004 | .774 | .244 | .240 | +.004 | .483 | .491 | .336 |
| no net: the ring and the dots | .436 | .432 | +.004 | .868 | .376 | .370 | +.006 | .745 | .550 | .510 |
| X3 given the frame alone, at 60,000 ticks | .395 / .405 | .382 / .389 | +.013 / +.015 | .776 / .794 | .372 / .371 | .361 / .362 | +.011 / +.008 | .733 / .733 | .414 / .337 | .472 / .455 |
| XF, the net only ever given the frame, at 60,000 ticks | .384 / .394 | .378 / .389 | +.006 / +.005 | .761 / .783 | .330 / .359 | .331 / .352 | −.002 / +.007 | .661 / .711 | .359 / .345 | .392 / .452 |

- **The ring is what the net paints:** the ring's a and b for the food (.389 and .385) are about the net's.
- **The net gives most of what one frame holds of where the movement is, not all:** where .776 and .794 for the food against the painter's .868, .733 and .733 for the poison against .745; as a picture it explains .414 and .337 of the true image near a food disc where the painter explains .550.
- **"Where" is not only where the disc is:** everything near the disc that is the same in both images counts. For the slow poison disc the ring alone reads .483 and with the dots .745: a third of its "where" is the trails of dots. The way is not touched by this.

**Reading 2. Given the movement image alone, the frame it paints:**

| Thing | Held within 2 px | By the plan's words | Not found at all |
|---|---|---|---|
| the food | 1.000 / 1.000 | restored | .000 / .000 |
| the poison | 1.000 / 1.000 | restored | .000 / .000 |

**Restored**, both kinds, both seeds. Not one disc is missed at any checkpoint:

| Ticks of life | The food not held, given the movement image alone | The poison not held, given the movement image alone | The food not held, given both | The poison not held, given both |
|---|---|---|---|---|
| 35,000 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| 40,000 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| 45,000 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| 50,000 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| 55,000 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| 60,000 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| of (a checkpoint) | 13,440 | 13,440 | 13,440 | 13,440 |

How much of that is the net's? The plan said beforehand that a movement image holds most of the frame (M(t) = I(t) − A(t−1): what has moved in the last ticks is in it, and the scenery is the same in every frame), and in the disc world nothing rests. A painter without a net, the movement image laid on the exam's mean frame, beside the net (the reader's count, made again):

| Given the movement image alone | The food held | The poison held | The frame off by (rms a pixel, grey levels) |
|---|---|---|---|
| no net: the movement image laid on the exam's mean frame | .805 | .639 | 19.4 |
| X3 (the six checkpoints) | 1.000 / 1.000 | 1.000 / 1.000 | 9.1 / 8.0 |

So the reader's share alone does not carry "restored"; the picture does (9.1 and 8.0 grey levels against 19.4). Two counts of the report's reader that I did not make again: by a centre rule of its own the painted food disc's middle is within half a pixel of the true one in .992 and .989 of the cases with nothing near (the real frames read .998 by that rule); and a new disc is painted toward the life's own sizes (1.06 times its pixels on seed 1, whose own food discs are 9.5 and 10.9 px, and .96 times on seed 2, whose own are 8.8 and 8.9 px), which the project's reader forgives. The dots are painted too.

**Reading 3. What passes the shared layer at all.** The pictures' errors by what the net is given:

| X3 is given | The frame, decoded sharp: off by (rms a pixel, grey levels) | Its skill against the mean frame | The movement image, as expected values: off by | Its skill against an empty one | The movement image, decoded sharp: off by | Its skill against an empty one (sharp) |
|---|---|---|---|---|---|---|
| both | 8.9 / 7.6 | .898 / .925 | 4.2 / 5.3 | .960 / .937 | 4.6 / 5.9 | .951 / .920 |
| the frame alone | 8.5 / 7.8 | .908 / .923 | 15.6 / 16.1 | .443 / .402 | 17.8 / 18.1 | .274 / .248 |
| the movement image alone | 9.1 / 8.0 | .893 / .919 | 4.4 / 5.4 | .955 / .932 | 4.9 / 6.1 | .945 / .914 |
| no net: the mean frame; an empty movement image | 28.0 / 28.0 | .000 / .000 | 20.9 / 20.9 | .000 / .000 | 20.9 / 20.9 | .000 / .000 |

With both inputs given the net is copying through the code. On worlds it has not seen its frame is then off by 8.9 and 7.6 grey levels a pixel, and with one input missing by no more (8.5 and 7.8; 9.1 and 8.0): what the frame loses is not lost for want of an input. The movement image is a different matter: 4.2 and 5.3 with both, 4.4 and 5.4 from the movement image alone, 15.6 and 16.1 from the frame alone (as expected values under half-way from an empty image to the true one, skill .443 and .402; decoded sharp a quarter of the way, .274 and .248).

Where the frame's error lies (a look with the weights of 60,000 ticks on 1,344 ticks of the working exam, `scratch/looks151.py`; my first look took the discs' rims for the scenery, which the reader caught):

| X3 is given, at 60,000 ticks | The frame off by (rms a pixel, grey levels) | Off by, far from every disc and dot | Of the squared error: far from every disc and dot | Of the squared error: within 4 px outside a disc's rim | Of the squared error: inside the discs | Of the squared error: the dots |
|---|---|---|---|---|---|---|
| both | 9.0 / 7.8 | 0.00 / 0.00 | .00 / .00 | .69 / .09 | .27 / .80 | .04 / .10 |
| the frame alone | 8.5 / 7.7 | 0.00 / 0.00 | .00 / .00 | .64 / .17 | .28 / .76 | .05 / .06 |
| the movement image alone | 9.1 / 8.1 | 0.03 / 0.13 | .00 / .00 | .69 / .08 | .25 / .79 | .05 / .13 |
| (of the pixels) | – | – | .55 | .22 | .19 | .01 |

The scenery away from discs and dots is exact (.00 to .13 grey levels). The error is at the discs, by their size: seed 1's net paints new discs too large (two thirds of its squared error lie within 4 px outside the rims), seed 2's too small (four fifths lie inside the discs), with every feeding alike. Whether that is lost in the code, the eyes or the hands was not looked at; the same layer in a net taught with both inputs only carries the same new frames at 5.2 and 4.4 grey levels (reading 5).

### The court

**Reading 1. Given the frame alone:**

| Thing | Of the true image (a) | Of the other way's (b) | The way (a − b) | By the plan's words | Where (a + b) | The way, decoded sharp | Things read a checkpoint |
|---|---|---|---|---|---|---|---|
| the ball | .627 / .632 | .328 / .325 | +.299 / +.306 | in part | .956 / .957 | +.095 / +.112 | 3928 / 3928 |
| the paddle | .925 / .929 | .027 / .030 | +.898 / +.898 | restored | .952 / .959 | +.932 / +.924 | 2884 / 2884 |

The paddle's way is **restored** by the plan's word and the ball's is there **in part**. The code's independent reader asked what one frame of this court can tell without any net, since the script's paddle runs after the ball as it was 6 ticks ago; made again on the working exam (`scratch/floors151.py`: painters that are functions of the frame alone, the mean movement image over 570,240 ticks of 96 other courts):

| A painter that knows only the frame (no net) | Thing | Of the true image (a) | Of the other way's (b) | The way (a − b) | Where (a + b) | Things read |
|---|---|---|---|---|---|---|
| the mean movement image of other courts, given the ball's place alone | the ball | .479 | .470 | +.009 | .949 | 3,928 |
| the mean movement image of other courts, given the ball's place and the side of the paddle it is on | the ball | .574 | .380 | +.194 | .954 | 3,928 |
| the mean movement image of other courts, given the paddle's place alone | the paddle | .415 | .414 | +.001 | .829 | 2,884 |
| the mean movement image of other courts, given the paddle's place and the side the ball is on | the paddle | .844 | .029 | +.815 | .873 | 2,884 |

A thing's place alone tells no way (+.009, +.001). The side of the paddle the ball is on tells the paddle's way to +.815 and the ball's to +.194. The net reads +.898 and +.299: a little more than that one rule, and of the same kind (the report's reader made a fuller painter, which also knows how far the ball is from the paddle's middle, how high it is and whether the paddle stands at a wall: +.874 and +.265). The way "restored" here is the court's rule read off one frame. Decoded sharp the ball's way falls to +.095 and +.112: where the net holds two ways possible, the sharp picture keeps the more probable of the two at each pixel and loses most of both.

**Reading 2. Given the movement image alone:**

| Thing | Held within 2 px | By the plan's words | Not found at all |
|---|---|---|---|
| the ball | 1.000 / 1.000 | restored | .000 / .000 |
| the paddle | 1.000 / 1.000 | restored | .000 / .000 |

**Restored**, ball and paddle, and the pictures are nearly exact with any feeding but the movement image from the frame alone:

| X3 is given | The frame, decoded sharp: off by (rms a pixel, grey levels) | Its skill against the mean frame | The movement image, as expected values: off by | Its skill against an empty one | The movement image, decoded sharp: off by | Its skill against an empty one (sharp) |
|---|---|---|---|---|---|---|
| both | .3 / .6 | .999 / .997 | .7 / .8 | .995 / .994 | .8 / .9 | .994 / .993 |
| the frame alone | .2 / .4 | 1.000 / .999 | 3.3 / 3.3 | .903 / .902 | 3.8 / 3.8 | .867 / .868 |
| the movement image alone | .6 / .8 | .998 / .996 | .9 / .9 | .993 / .993 | 1.0 / 1.0 | .991 / .991 |
| no net: the mean frame; an empty movement image | 14.3 / 14.3 | .000 / .000 | 10.5 / 10.5 | .000 / .000 | 10.5 / 10.5 | .000 / .000 |

Not every thing is held; counted:

| Ticks of life | The ball not held, given the movement image alone | The paddle not held, given the movement image alone | The ball not held, given both | The paddle not held, given both |
|---|---|---|---|---|
| 35,000 | 1 / 3 | 2 / 0 | 1 / 2 | 0 / 0 |
| 40,000 | 2 / 1 | 0 / 3 | 2 / 1 | 0 / 0 |
| 45,000 | 1 / 1 | 0 / 5 | 1 / 1 | 0 / 0 |
| 50,000 | 1 / 1 | 0 / 0 | 1 / 1 | 0 / 0 |
| 55,000 | 1 / 1 | 1 / 0 | 1 / 1 | 0 / 0 |
| 60,000 | 1 / 2 | 0 / 0 | 1 / 0 | 0 / 0 |
| of (a checkpoint) | 6,590 | 6,720 | 6,590 | 6,720 |

At least one ball is not held at every checkpoint (the reader: one ball in the paddle's rows at the left wall accounts for 11 of the 12), and paddles at four of the twelve.

**The paddle that has stood.** The plan asked what becomes of a paddle that has stood still and faded from the movement image. The code's reader found that it needs yardsticks; the report's reader found my split wrong: I had counted the ticks the paddle's place, a real number, had not changed, and the court draws at whole pixels, so a paddle creeping by hundredths of a pixel under a ball that goes straight up and down counted as moving while its picture stood for tens of ticks. By the ticks the paddle's picture has not changed, beside three painters that are given the movement image and never look for the paddle in it:

| The paddle | Cases a checkpoint | Left of it in the movement image (grey levels: the middle case, the most) | X3 fed the movement image: held | Not held, of the six checkpoints' cases | X3 fed both: held | No net: a paddle always at the right wall | No net: a paddle at the wall on the ball's side | No net: a paddle under the ball |
|---|---|---|---|---|---|---|---|---|
| moved in this tick | 3,976 | 180.0, 235 | 1.0000 / 1.0000 | 0 / 0 of 23,856 | 1.0000 / 1.0000 | .054 | .107 | .124 |
| its picture has stood 1 to 7 ticks | 1,983 | 115.2, 144 | 1.0000 / 1.0000 | 0 / 0 of 11,898 | 1.0000 / 1.0000 | .189 | .360 | .478 |
| 8 to 11 ticks | 272 | 24.2, 30 | 1.0000 / 1.0000 | 0 / 0 of 1,632 | 1.0000 / 1.0000 | .445 | .820 | .452 |
| 12 ticks or more, at a wall | 349 | 1.3, 12 | 1.0000 / 1.0000 | 0 / 0 of 2,094 | 1.0000 / 1.0000 | .487 | .980 | .739 |
| 12 ticks or more, not at a wall | 140 | 0.1, 12 | .9964 / .9905 | 3 / 8 of 840 | 1.0000 / 1.0000 | .029 | .100 | 1.000 |
| of those: 40 ticks or more | 65 | 0.0, 0 | 1.0000 / .9974 | 0 / 1 of 390 | 1.0000 / 1.0000 | .000 | .015 | 1.000 |

- A paddle whose picture has not changed for 12 ticks or more stands at a wall in 349 of 489 cases a checkpoint and under a ball that goes straight up and down in the other 140.
- The net holds all of the first kind and .9964 and .9905 of the second (3 and 8 of 840 not held: all the paddles it misses anywhere are of this kind).
- **It reads what is left of the paddle.** After 12 ticks at a wall a median of 1.3 grey levels is left of the paddle in the movement image: nothing for the eye, something for a net that is given real numbers. With the small values of the movement image set to nothing (X3's weights of 60,000 ticks; an input the net has not met, so a fall may be partly that; the paddles that move and the ball are untouched by it):

| Values of the movement image set to nothing | The paddle: moved in this tick | The paddle: its picture has stood 1 to 7 ticks | The paddle: 8 to 11 ticks | The paddle: 12 ticks or more, at a wall | The paddle: 12 ticks or more, not at a wall | The ball |
|---|---|---|---|---|---|---|
| none | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | .9998 / .9997 |
| under 2 grey levels | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | .997 / .991 | .993 / .986 | .9998 / .9998 |
| under 4 grey levels | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | .983 / .960 | .993 / .986 | .9998 / .9997 |
| under 8 grey levels | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / .996 | .963 / .926 | .943 / .914 | .9998 / .9992 |
| under 16 grey levels | 1.000 / 1.000 | 1.000 / 1.000 | .978 / .960 | .914 / .862 | .907 / .857 | .9998 / .9998 |

- Without the values under 4 grey levels it holds .983 and .960 of the paddles long at a wall, and without those under 8, .963 and .926: fewer than the painter that knows only "the wall on the ball's side" (.980). So the net is not using that rule; it reads the trace.
- Where nothing at all is left (the picture has stood 40 ticks and more, not at a wall: 65 cases a checkpoint) it holds 1.0000 and .9974, as a paddle painted under the ball does (1.000).

No word is put on it.

### Every arm, every feeding (readings 3, 4 and 5)

The disc world, with the frame alone given, with the movement image alone, and with both:

| Arm | The frame: skill against the mean frame | The food held | The poison held | The movement image: skill against an empty one | The food's way | The poison's way | The food's where | The poison's where |
|---|---|---|---|---|---|---|---|---|
| X3 (taught every feeding) | .908 / .923 | 1.000 / 1.000 | 1.000 / 1.000 | .443 / .402 | +.011 / +.010 | +.008 / +.005 | .762 / .772 | .727 / .707 |
| X1 (taught with both only) | .950 / .943 | 1.000 / 1.000 | 1.000 / 1.000 | .105 / .208 | +.000 / +.002 | +.001 / +.003 | .097 / .209 | .153 / .252 |
| XF (only ever the frame) | .890 / .925 | 1.000 / 1.000 | 1.000 / 1.000 | .400 / .395 | +.003 / +.002 | +.005 / +.002 | .739 / .772 | .668 / .688 |
| XM (only ever the movement image) | −.523 / −.663 | .000 / .026 | .001 / .010 | −.044 / −.019 | +.000 / −.000 | +.000 / +.000 | −.001 / −.009 | −.000 / .001 |

| Arm | The frame: skill against the mean frame | The food held | The poison held | The movement image: skill against an empty one | The food's way | The poison's way | The food's where | The poison's where |
|---|---|---|---|---|---|---|---|---|
| X3 (taught every feeding) | .893 / .919 | 1.000 / 1.000 | 1.000 / 1.000 | .955 / .932 | +.996 / +.990 | +.986 / +.991 | .966 / .932 | .933 / .912 |
| X1 (taught with both only) | −.251 / −.217 | .000 / .000 | .000 / .000 | −.006 / .045 | +.820 / +1.135 | +.551 / +.718 | .273 / .347 | .284 / .250 |
| XF (only ever the frame) | −.335 / −.214 | .004 / .000 | .002 / .000 | −.143 / −.067 | +.014 / −.007 | +.014 / −.002 | −.011 / −.005 | .021 / .011 |
| XM (only ever the movement image) | .929 / .953 | 1.000 / 1.000 | 1.000 / 1.000 | .973 / .961 | +.999 / +.990 | +1.006 / +.989 | .980 / .957 | .962 / .934 |

| Arm | The frame: skill against the mean frame | The food held | The poison held | The movement image: skill against an empty one | The food's way | The poison's way | The food's where | The poison's where |
|---|---|---|---|---|---|---|---|---|
| X3 (taught every feeding) | .898 / .925 | 1.000 / 1.000 | 1.000 / 1.000 | .960 / .937 | +.996 / +.986 | +.987 / +.986 | .971 / .935 | .939 / .917 |
| X1 (taught with both only) | .965 / .975 | 1.000 / 1.000 | 1.000 / 1.000 | .960 / .974 | +.999 / +.991 | +.993 / +.984 | .956 / .977 | .927 / .949 |
| XF (only ever the frame) | .889 / .920 | 1.000 / 1.000 | 1.000 / 1.000 | .397 / .384 | +.004 / −.005 | +.004 / +.002 | .732 / .766 | .671 / .678 |
| XM (only ever the movement image) | .929 / .949 | 1.000 / 1.000 | 1.000 / 1.000 | .972 / .956 | +1.001 / +.986 | +1.008 / +.986 | .982 / .949 | .965 / .927 |

The court:

| Arm | The frame: skill against the mean frame | The ball held | The paddle held | The movement image: skill against an empty one | The ball's way | The paddle's way | The ball's where | The paddle's where |
|---|---|---|---|---|---|---|---|---|
| X3 (taught every feeding) | 1.000 / .999 | 1.000 / 1.000 | 1.000 / 1.000 | .903 / .902 | +.299 / +.306 | +.898 / +.898 | .956 / .957 | .952 / .959 |
| X1 (taught with both only) | .997 / .995 | 1.000 / .997 | 1.000 / 1.000 | .447 / .436 | +.003 / −.001 | +.007 / +.002 | .914 / .973 | .086 / .038 |
| XF (only ever the frame) | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | .903 / .902 | +.302 / +.306 | +.891 / +.898 | .957 / .958 | .953 / .963 |
| XM (only ever the movement image) | −.416 / −.661 | .002 / .001 | .169 / .108 | .000 / −.001 | +.000 / −.000 | +.000 / +.000 | .000 / −.000 | .000 / −.001 |

| Arm | The frame: skill against the mean frame | The ball held | The paddle held | The movement image: skill against an empty one | The ball's way | The paddle's way | The ball's where | The paddle's where |
|---|---|---|---|---|---|---|---|---|
| X3 (taught every feeding) | .998 / .996 | 1.000 / 1.000 | 1.000 / 1.000 | .993 / .993 | +.987 / +.986 | +.999 / +.999 | .995 / .997 | .998 / .997 |
| X1 (taught with both only) | .170 / .044 | .051 / .420 | .345 / .074 | .512 / .658 | +.788 / +.906 | +1.014 / +1.040 | .042 / .311 | .942 / .970 |
| XF (only ever the frame) | −.218 / −.194 | .000 / .000 | .004 / .001 | −.000 / −.004 | −.000 / +.000 | −.000 / −.005 | −.000 / −.000 | −.000 / −.002 |
| XM (only ever the movement image) | .998 / .998 | 1.000 / 1.000 | 1.000 / 1.000 | .994 / .995 | +.991 / +.989 | +.997 / +.999 | .997 / .997 | .998 / .995 |

| Arm | The frame: skill against the mean frame | The ball held | The paddle held | The movement image: skill against an empty one | The ball's way | The paddle's way | The ball's where | The paddle's where |
|---|---|---|---|---|---|---|---|---|
| X3 (taught every feeding) | .999 / .997 | 1.000 / 1.000 | 1.000 / 1.000 | .995 / .994 | +.987 / +.986 | +.999 / +.999 | .998 / .998 | .999 / .998 |
| X1 (taught with both only) | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | .996 / .995 | +.988 / +.996 | +.996 / +.998 | .997 / .998 | .995 / .996 |
| XF (only ever the frame) | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | .902 / .902 | +.302 / +.306 | +.890 / +.897 | .957 / .958 | .955 / .963 |
| XM (only ever the movement image) | .998 / .998 | 1.000 / 1.000 | 1.000 / 1.000 | .994 / .995 | +.993 / +.990 | +.997 / +.999 | .997 / .997 | .998 / .995 |

- **Reading 4. A shared layer is not enough by itself (X1).** Taught with both inputs only, the net copies as well as any (the food held 1.000 and 1.000, the way +.999 and +.991 with both given). Given the movement image alone in the disc world it paints no frame (skill −.251 and −.217; no disc held), and given the frame alone its movement image has little even of where the discs are (.097 and .209; .153 and .252): **not restored** in the disc world. In the court its way from the frame alone is **not restored** either (+.003 and −.001 for the ball, +.007 and +.002 for the paddle: the net taught with both only does not read the court's rule off the frame at all, where X3 reads +.898), and its frame from the movement image alone is **not settled** (the ball held in .051 and .420 of the frames, the paddle in .345 and .074).
- **Asked nearer to what it knows, X1 says the same** (the report's reader's test, made again): this arm never ran with one eye silent, but it can be run with both eyes and one picture blank.

| X1 is given (both eyes run), at 60,000 ticks | The frame: skill | The food held | The poison held | The movement image: skill | The food's where |
|---|---|---|---|---|---|
| the frame and its movement image | .975 / .978 | 1.000 / 1.000 | 1.000 / 1.000 | .969 / .976 | .960 / .984 |
| the frame and an empty movement image | .946 / .911 | 1.000 / 1.000 | 1.000 / 1.000 | −.008 / −.001 | .016 / −.000 |
| a black frame and the movement image | −.209 / −.205 | .000 / .000 | .000 / .000 | .136 / .207 | .360 / .257 |
| the exam's mean frame and the movement image | −.294 / −.191 | .000 / .000 | .000 / .000 | .119 / .076 | .315 / .261 |

  Each picture follows its own input and nothing crosses: with an empty movement image the frame is still painted and the movement image is empty; with a blank frame no disc is held. These are inputs it has not met either, but nearer ones.
- **The controls behave as built:** a net that only ever gets the frame gives nearly the same movement image whatever else it is handed (the unfed eye's output, as born, is added), and nothing from the movement image alone; the other way round for the net that only ever gets the movement image.

**Reading 5. Does sharing the layer cost or help?** X3 against the net that only ever gets the same one input, by the plan's rule:

| Number | X3 | The control | X3 less the control | By the plan's rule |
|---|---|---|---|---|
| the food's way, fed the frame | .011 / .010 | XF: .003 / .002 | +.008 / +.008 | not told apart |
| the food's where, fed the frame | .762 / .772 | XF: .739 / .772 | +.023 / −.000 | not told apart |
| the food held, fed the movement image | 1.000 / 1.000 | XM: 1.000 / 1.000 | +.000 / +.000 | not told apart |
| the poison's way, fed the frame | .008 / .005 | XF: .005 / .002 | +.003 / +.003 | not told apart |
| the poison's where, fed the frame | .727 / .707 | XF: .668 / .688 | +.059 / +.019 | not told apart |
| the poison held, fed the movement image | 1.000 / 1.000 | XM: 1.000 / 1.000 | +.000 / +.000 | not told apart |

| Number | X3 | The control | X3 less the control | By the plan's rule |
|---|---|---|---|---|
| the ball's way, fed the frame | .299 / .306 | XF: .302 / .306 | −.003 / +.000 | not told apart |
| the ball's where, fed the frame | .956 / .957 | XF: .957 / .958 | −.001 / −.001 | not told apart |
| the ball held, fed the movement image | 1.000 / 1.000 | XM: 1.000 / 1.000 | +.000 / −.000 | not told apart |
| the paddle's way, fed the frame | .898 / .898 | XF: .891 / .898 | +.007 / +.001 | not told apart |
| the paddle's where, fed the frame | .952 / .959 | XF: .953 / .963 | −.001 / −.004 | not told apart |
| the paddle held, fed the movement image | 1.000 / 1.000 | XM: 1.000 / 1.000 | −.000 / −.000 | not told apart |

**Not told apart** on every number in both worlds. But four of these numbers are shares held at 1.000 in both arms and two are the disc world's way at the measure's zero in both arms: in half the rows no cost could show. The pictures' errors, which the plan did not name for this reading, tell the arms apart (the report's reader's find, counted again):

| Picture (rms a pixel, grey levels) | X3 | The net beside it | X3 the worse at (checkpoints; seed 1 and seed 2) |
|---|---|---|---|
| the frame, given the movement image alone | 9.15 / 7.96 | XM: 7.46 / 6.04 | 6 of 6 and 6 of 6 |
| the movement image, given the movement image alone | 4.44 / 5.43 | XM: 3.44 / 4.11 | 6 of 6 and 6 of 6 |
| the frame, given both | 8.93 / 7.65 | X1: 5.22 / 4.38 | 6 of 6 and 6 of 6 |
| the movement image, given both | 4.19 / 5.25 | X1: 4.15 / 3.34 | 3 of 6 and 6 of 6 |
| the frame, given the frame alone | 8.49 / 7.76 | XF: 9.28 / 7.65 | 0 of 6 and 3 of 6 |
| the movement image, given the frame alone | 15.57 / 16.13 | XF: 16.16 / 16.23 | 0 of 6 and 3 of 6 |

| Picture (rms a pixel, grey levels) | X3 | The net beside it | X3 the worse at (checkpoints; seed 1 and seed 2) |
|---|---|---|---|
| the frame, given the movement image alone | .62 / .84 | XM: .61 / .59 | 5 of 6 and 5 of 6 |
| the movement image, given the movement image alone | .86 / .88 | XM: .79 / .75 | 2 of 6 and 5 of 6 |
| the frame, given both | .32 / .59 | X1: .19 / .25 | 6 of 6 and 6 of 6 |
| the movement image, given both | .75 / .78 | X1: .67 / .70 | 6 of 6 and 5 of 6 |
| the frame, given the frame alone | .20 / .43 | XF: .24 / .23 | 3 of 6 and 4 of 6 |
| the movement image, given the frame alone | 3.27 / 3.29 | XF: 3.27 / 3.28 | 4 of 6 and 5 of 6 |

- **Sharing costs the net that is taught every feeding.** In the disc world it paints the frame from the movement image alone with a quarter to a third more error than the net that only ever gets the movement image (9.15 and 7.96 against 7.46 and 6.04), at all six checkpoints on both seeds, and with both given it copies with 1.7 times the error of the net taught with both only (8.93 and 7.65 against 5.22 and 4.38).
- **Against the net that only ever gets the frame nothing is lost** (0 of 6 and 3 of 6 checkpoints).
- In the court the same holds against the net taught with both only (.32 and .59 against .19 and .25); the rest is small or unsteady.

## 5. Read beside the readings

Named in the plan before any life (the checkpoints one by one, the other exams, the lives' own worlds, the sharp decoding, the log), added on the code reader's findings before any score was read (the ticks a life has lived), or counted after the report's reading (the stretches all through a life).

**The six checkpoints one by one:**

| Ticks of life | The food's way, fed the frame | The poison's way, fed the frame | The food held, fed the movement image | The poison held, fed the movement image | The food's way, fed both | The poison's way, fed both |
|---|---|---|---|---|---|---|
| 35,000 | +.011 / +.004 | +.011 / −.001 | 1.000 / 1.000 | 1.000 / 1.000 | +1.011 / +1.004 | +.994 / +.999 |
| 40,000 | +.013 / +.006 | +.002 / −.003 | 1.000 / 1.000 | 1.000 / 1.000 | +.991 / +.985 | +.985 / +.979 |
| 45,000 | +.005 / +.012 | +.009 / +.007 | 1.000 / 1.000 | 1.000 / 1.000 | +1.001 / +.976 | +.986 / +.974 |
| 50,000 | +.016 / +.010 | +.004 / +.010 | 1.000 / 1.000 | 1.000 / 1.000 | +.988 / +.981 | +.987 / +.986 |
| 55,000 | +.007 / +.016 | +.010 / +.011 | 1.000 / 1.000 | 1.000 / 1.000 | +.990 / +.985 | +.979 / +.986 |
| 60,000 | +.013 / +.015 | +.011 / +.008 | 1.000 / 1.000 | 1.000 / 1.000 | +.992 / +.982 | +.989 / +.992 |

| Ticks of life | The ball's way, fed the frame | The paddle's way, fed the frame | The ball held, fed the movement image | The paddle held, fed the movement image | The ball's way, fed both | The paddle's way, fed both |
|---|---|---|---|---|---|---|
| 35,000 | +.295 / +.319 | +.891 / +.868 | 1.000 / 1.000 | 1.000 / 1.000 | +.986 / +.977 | +.998 / +.995 |
| 40,000 | +.331 / +.278 | +.902 / +.918 | 1.000 / 1.000 | 1.000 / 1.000 | +.978 / +.983 | +.994 / +.999 |
| 45,000 | +.274 / +.294 | +.899 / +.912 | 1.000 / 1.000 | 1.000 / .999 | +.986 / +.987 | +.999 / +.997 |
| 50,000 | +.289 / +.325 | +.884 / +.912 | 1.000 / 1.000 | 1.000 / 1.000 | +1.002 / +1.001 | +1.007 / +1.004 |
| 55,000 | +.315 / +.329 | +.913 / +.886 | 1.000 / 1.000 | 1.000 / 1.000 | +.986 / +.984 | +1.000 / +.997 |
| 60,000 | +.288 / +.293 | +.898 / +.895 | 1.000 / 1.000 | 1.000 / 1.000 | +.984 / +.984 | +.997 / +1.001 |

Nothing of the readings moves through the second half: the disc world's way from the frame is between −.003 and +.016 at every checkpoint on both seeds.

**Other exams and the lives' own worlds** (at 60,000 ticks):

| At 60,000 ticks, on | The food's way, fed the frame | The poison's way, fed the frame | The food's where, fed the frame | The poison's where, fed the frame | The food held, fed the movement image | The poison held, fed the movement image | The frame's skill, fed the movement image | The movement image's skill, fed the frame |
|---|---|---|---|---|---|---|---|---|
| the working exam | +.013 / +.015 | +.011 / +.008 | .776 / .794 | .733 / .733 | 1.000 / 1.000 | 1.000 / 1.000 | .894 / .916 | .460 / .394 |
| exam 3001 | +.004 / +.002 | +.007 / +.004 | .790 / .793 | .736 / .717 | 1.000 / 1.000 | 1.000 / 1.000 | .920 / .894 | .454 / .373 |
| exam 3002 | +.008 / +.013 | +.001 / +.004 | .784 / .790 | .739 / .728 | 1.000 / 1.000 | 1.000 / 1.000 | .915 / .903 | .454 / .380 |
| exam 3003 | +.003 / +.001 | +.009 / +.013 | .798 / .796 | .737 / .720 | 1.000 / 1.000 | 1.000 / 1.000 | .936 / .894 | .454 / .370 |
| the life's own world after its end | +.016 / −.035 | +.031 / −.001 | .842 / .831 | .772 / .784 | 1.000 / 1.000 | 1.000 / 1.000 | .996 / .996 | .478 / .457 |
| the last 2,100 ticks the life has lived | +.664 / +.683 | +.182 / +.199 | .895 / .888 | .796 / .800 | 1.000 / 1.000 | 1.000 / 1.000 | .997 / .996 | .767 / .767 |

| At 60,000 ticks, on | The ball's way, fed the frame | The paddle's way, fed the frame | The ball's where, fed the frame | The paddle's where, fed the frame | The ball held, fed the movement image | The paddle held, fed the movement image | The frame's skill, fed the movement image | The movement image's skill, fed the frame |
|---|---|---|---|---|---|---|---|---|
| the working exam | +.288 / +.293 | +.898 / +.895 | .952 / .963 | .949 / .940 | 1.000 / 1.000 | 1.000 / 1.000 | .998 / .999 | .904 / .905 |
| exam 3001 | +.285 / +.291 | +.877 / +.872 | .951 / .961 | .937 / .929 | 1.000 / 1.000 | 1.000 / 1.000 | .999 / .999 | .902 / .901 |
| exam 3002 | +.291 / +.297 | +.891 / +.888 | .952 / .962 | .952 / .945 | 1.000 / 1.000 | 1.000 / 1.000 | .999 / .999 | .903 / .903 |
| exam 3003 | +.291 / +.296 | +.884 / +.876 | .952 / .962 | .943 / .934 | 1.000 / 1.000 | 1.000 / 1.000 | .999 / .999 | .901 / .901 |
| the life's own world after its end | +.223 / +.301 | +.878 / +.910 | .956 / .957 | .931 / .949 | 1.000 / 1.000 | 1.000 / 1.000 | .993 / 1.000 | .879 / .910 |
| the last 2,100 ticks the life has lived | +.171 / +.315 | +.920 / +.873 | .962 / .964 | .943 / .934 | 1.000 / 1.000 | 1.000 / 1.000 | .996 / 1.000 | .871 / .906 |

The readings hold on the three exams of other discs and courts (the report's reader added a spare exam of its own, seed 3777: the way from the frame +.010 and −.003 for the food). On the life's own world after its end the frame painted from the movement image alone is nearly exact in the disc world (skill .996 and .996 against .894 to .936 on the exams): the net knows its own four discs.

**What the weights know of their own life by heart.** The code's reader found that a net taught from its memory paints a lived tick's movement image from its frame far better than a tick it has not lived. With the weights of 60,000 ticks, given the frame alone, on stretches all through the life (each cell is one stretch of one life, 420 ticks: read the column, not a cell):

| Ticks of the life (every 5th) | Each drawn again, about (times) | The food's way, X3 | The food's way, XF | The food's way, XP | The poison's way, X3 | The poison's way, XF | The movement image's skill, X3 |
|---|---|---|---|---|---|---|---|
| 201 to 2,300 | 27.1 | +.761 / +.837 | +.824 / +.850 | +.833 / +.839 | +.357 / +.393 | +.285 / +.380 | .845 / .849 |
| 5,201 to 7,300 | 15.8 | +.782 / +.854 | +.799 / +.862 | +.787 / +.855 | +.318 / +.440 | +.272 / +.410 | .832 / .851 |
| 10,201 to 12,300 | 11.7 | +.772 / +.840 | +.809 / +.846 | +.831 / +.845 | +.303 / +.397 | +.236 / +.393 | .827 / .850 |
| 20,201 to 22,300 | 7.3 | +.756 / +.823 | +.789 / +.807 | +.794 / +.852 | +.262 / +.380 | +.215 / +.347 | .824 / .839 |
| 30,201 to 32,300 | 4.6 | +.737 / +.799 | +.715 / +.797 | +.793 / +.818 | +.225 / +.299 | +.173 / +.269 | .804 / .823 |
| 40,201 to 42,300 | 2.6 | +.688 / +.748 | +.659 / +.720 | +.740 / +.769 | +.181 / +.241 | +.160 / +.231 | .775 / .803 |
| 50,201 to 52,300 | 1.1 | +.583 / +.675 | +.596 / +.654 | +.630 / +.695 | +.113 / +.192 | +.132 / +.160 | .750 / .767 |
| 55,201 to 57,300 | 0.5 | +.541 / +.686 | +.547 / +.666 | +.623 / +.728 | +.101 / +.192 | +.087 / +.219 | .744 / .765 |
| 57,901 to 60,000 | 0.1 | +.664 / +.683 | +.714 / +.719 | +.761 / +.732 | +.182 / +.199 | +.143 / +.217 | .767 / .767 |
| 60,201 to 62,300 (not lived) | – | +.016 / −.035 | +.015 / −.042 | +.052 / −.065 | +.031 / −.001 | +.014 / −.003 | .478 / .457 |

- **The weights hold the whole life, its oldest ticks best:** the food's way reads +.761 to +.862 on the first 12,000 ticks, falls to +.541 to +.728 at ticks 55,201 to 57,300, and is +.664 to +.761 on the last 2,100 (the report's reader, tick by tick: the last hundred ticks read +.87 to +.92).
- **One showing is enough for a good half of it:** a tick is in a batch once as the newest and afterwards by 7 draws a tick from all the life so far; a tick near 56,000 is drawn again half a time on average and still reads +.54 to +.73.
- **On the same world after the life's end it is gone** (−.065 to +.052).
- **The poison's way is remembered far less than the food's** (+.087 to +.440 on the lived stretches); why was not looked at.
- **It is memory of a life, not the way read from a frame,** and it would be taken for the latter by anyone who looked at pictures of ticks the life has lived. In the disc world no frame of the 60,000 comes twice (the report's reader's count), so a frame tells the tick.

The court shows no such thing:

| Ticks of the life (every 5th) | Each drawn again, about (times) | The ball's way, X3 | The paddle's way, X3 | The movement image's skill, X3 |
|---|---|---|---|---|
| 201 to 2,300 | 27.1 | +.311 / +.295 | +.892 / +.833 | .907 / .905 |
| 5,201 to 7,300 | 15.8 | +.293 / +.308 | +.901 / +.901 | .915 / .916 |
| 10,201 to 12,300 | 11.7 | +.334 / +.354 | +.889 / +.921 | .917 / .923 |
| 20,201 to 22,300 | 7.3 | +.353 / +.285 | +.942 / +.900 | .926 / .907 |
| 30,201 to 32,300 | 4.6 | +.320 / +.326 | +.905 / +.882 | .913 / .910 |
| 40,201 to 42,300 | 2.6 | +.330 / +.281 | +.852 / +.918 | .911 / .913 |
| 50,201 to 52,300 | 1.1 | +.342 / +.270 | +.886 / +.908 | .919 / .905 |
| 55,201 to 57,300 | 0.5 | +.301 / +.340 | +.907 / +.913 | .914 / .919 |
| 57,901 to 60,000 | 0.1 | +.171 / +.315 | +.920 / +.873 | .871 / .906 |
| 60,201 to 62,300 (not lived) | – | +.223 / +.301 | +.878 / +.910 | .879 / .910 |

There about half of the life's frames come again (31,421 and 32,672 different frames in 60,000 ticks, by the report's reader's count), and where a ball is in play it had gone another way at an earlier showing of the same frame in about seven cases of ten. That accounts for a part of it; the court's lived stretches are one copy of 420 ticks each and cannot carry more.

The same three sets side by side, at 60,000 ticks:

| Arm, fed the frame alone, at 60,000 ticks | On | The movement image's skill against an empty one | The food's way | The poison's way | The food's where | The poison's where |
|---|---|---|---|---|---|---|
| X3 (taught every feeding) | the last 2,100 ticks it has lived | .767 / .767 | +.664 / +.683 | +.182 / +.199 | .895 / .888 | .796 / .800 |
| X3 (taught every feeding) | its own world after its end | .478 / .457 | +.016 / −.035 | +.031 / −.001 | .842 / .831 | .772 / .784 |
| X3 (taught every feeding) | the working exam | .460 / .394 | +.013 / +.015 | +.011 / +.008 | .776 / .794 | .733 / .733 |
| XF (only ever the frame) | the last 2,100 ticks it has lived | .757 / .778 | +.714 / +.719 | +.143 / +.217 | .871 / .883 | .758 / .785 |
| XF (only ever the frame) | its own world after its end | .449 / .464 | +.015 / −.042 | +.014 / −.003 | .813 / .819 | .731 / .764 |
| XF (only ever the frame) | the working exam | .406 / .404 | +.006 / +.005 | −.002 / +.007 | .761 / .783 | .661 / .711 |
| XP (paints the next tick) | the last 2,100 ticks it has lived | .542 / .572 | +.761 / +.732 | +.189 / +.198 | .671 / .726 | .415 / .526 |
| XP (paints the next tick) | its own world after its end | −.038 / −.046 | +.052 / −.065 | +.039 / −.030 | .563 / .605 | .352 / .516 |
| XP (paints the next tick) | the working exam | −.150 / −.186 | −.008 / −.001 | +.004 / +.008 | .472 / .492 | .252 / .273 |

| Arm, fed the frame alone, at 60,000 ticks | On | The movement image's skill against an empty one | The ball's way | The paddle's way | The ball's where | The paddle's where |
|---|---|---|---|---|---|---|
| X3 (taught every feeding) | the last 2,100 ticks it has lived | .871 / .906 | +.171 / +.315 | +.920 / +.873 | .962 / .964 | .943 / .934 |
| X3 (taught every feeding) | its own world after its end | .879 / .910 | +.223 / +.301 | +.878 / +.910 | .956 / .957 | .931 / .949 |
| X3 (taught every feeding) | the working exam | .904 / .905 | +.288 / +.293 | +.898 / +.895 | .952 / .963 | .949 / .940 |
| XF (only ever the frame) | the last 2,100 ticks it has lived | .875 / .908 | +.184 / +.322 | +.912 / +.876 | .964 / .962 | .941 / .943 |
| XF (only ever the frame) | its own world after its end | .880 / .911 | +.222 / +.320 | +.887 / +.915 | .957 / .959 | .936 / .958 |
| XF (only ever the frame) | the working exam | .903 / .905 | +.296 / +.308 | +.896 / +.897 | .952 / .963 | .950 / .948 |
| XP (paints the next tick) | the last 2,100 ticks it has lived | .358 / .541 | +.140 / +.242 | +.799 / +.877 | .418 / .374 | .798 / .789 |
| XP (paints the next tick) | its own world after its end | .428 / .547 | +.160 / +.251 | +.782 / +.860 | .347 / .358 | .806 / .823 |
| XP (paints the next tick) | the working exam | .536 / .541 | +.259 / +.250 | +.832 / +.874 | .338 / .360 | .850 / .823 |

**The lives' own logs** (each newest tick's pictures, made before the net learns from that tick, all decoded sharp; the mean over the first 5,000 ticks, then over the last 10,000, of the rms a pixel of each 1,000 ticks, in grey levels):

| Life (its own newest tick, while it learns) | The frame, fed both | The frame, fed the frame | The frame, fed the movement image | The movement image, fed both | The movement image, fed the frame | The movement image, fed the movement image | The mean frame | An empty movement image |
|---|---|---|---|---|---|---|---|---|
| X3, seed 1 | 9.4, then 1.9 | 9.9, then 2.8 | 10.4, then 2.1 | 11.7, then 3.3 | 17.1, then 16.1 | 11.9, then 3.5 | 29.8 | 21.7 |
| X3, seed 2 | 9.5, then 1.8 | 10.2, then 2.9 | 10.1, then 1.9 | 10.8, then 3.2 | 16.2, then 14.9 | 11.1, then 3.3 | 27.4 | 20.7 |
| X1, seed 1 | 8.4, then 1.0 | 9.2, then 3.5 | 34.2, then 34.2 | 10.8, then 2.4 | 20.1, then 20.3 | 21.2, then 22.5 | 29.8 | 21.7 |
| X1, seed 2 | 8.4, then 1.0 | 9.5, then 5.4 | 29.1, then 29.7 | 9.9, then 2.3 | 18.4, then 18.7 | 19.8, then 22.0 | 27.4 | 20.7 |
| XF, seed 1 | 10.7, then 3.4 | 10.3, then 3.1 | 35.5, then 35.0 | 17.7, then 16.4 | 17.4, then 16.3 | 22.2, then 22.6 | 29.8 | 21.7 |
| XF, seed 2 | 10.6, then 3.9 | 10.1, then 3.0 | 30.6, then 30.0 | 16.9, then 15.3 | 16.4, then 15.0 | 22.0, then 21.2 | 27.4 | 20.7 |
| XM, seed 1 | 11.3, then 1.9 | 38.1, then 36.1 | 10.8, then 1.8 | 12.2, then 2.8 | 22.7, then 22.2 | 11.6, then 2.7 | 29.8 | 21.7 |
| XM, seed 2 | 11.4, then 1.8 | 36.0, then 33.9 | 10.4, then 1.6 | 11.5, then 2.7 | 21.2, then 21.0 | 10.5, then 2.5 | 27.4 | 20.7 |
| XP, seed 1 | 13.4, then 7.8 | 16.8, then 15.6 | 13.7, then 7.8 | 14.1, then 8.8 | 20.7, then 23.3 | 14.0, then 8.9 | 29.8 | 21.7 |
| XP, seed 2 | 12.9, then 7.4 | 16.2, then 14.4 | 13.0, then 7.4 | 13.3, then 8.3 | 19.9, then 21.6 | 13.2, then 8.4 | 27.4 | 20.7 |

| Life (its own newest tick, while it learns) | The frame, fed both | The frame, fed the frame | The frame, fed the movement image | The movement image, fed both | The movement image, fed the frame | The movement image, fed the movement image | The mean frame | An empty movement image |
|---|---|---|---|---|---|---|---|---|
| X3, seed 1 | 4.2, then 0.3 | 4.4, then 0.2 | 4.9, then 0.4 | 6.9, then 0.7 | 8.1, then 3.6 | 7.1, then 0.8 | 14.3 | 10.2 |
| X3, seed 2 | 4.1, then 0.3 | 4.3, then 0.2 | 4.7, then 0.4 | 6.4, then 0.7 | 7.6, then 3.7 | 6.7, then 0.8 | 14.3 | 10.3 |
| X1, seed 1 | 3.9, then 0.3 | 4.2, then 0.9 | 14.9, then 12.6 | 6.8, then 0.7 | 11.5, then 7.6 | 9.7, then 7.4 | 14.3 | 10.2 |
| X1, seed 2 | 3.8, then 0.3 | 5.0, then 1.0 | 14.6, then 14.1 | 6.4, then 0.6 | 9.4, then 7.6 | 8.9, then 6.7 | 14.3 | 10.3 |
| XF, seed 1 | 4.6, then 0.2 | 4.4, then 0.2 | 16.1, then 15.7 | 8.5, then 3.7 | 8.4, then 3.7 | 11.2, then 10.2 | 14.3 | 10.2 |
| XF, seed 2 | 4.8, then 0.3 | 4.3, then 0.3 | 15.8, then 15.6 | 7.9, then 3.7 | 7.9, then 3.7 | 10.4, then 10.3 | 14.3 | 10.3 |
| XM, seed 1 | 5.0, then 0.5 | 18.5, then 16.6 | 4.6, then 0.5 | 6.8, then 0.7 | 11.1, then 10.2 | 6.8, then 0.7 | 14.3 | 10.2 |
| XM, seed 2 | 4.9, then 0.4 | 17.0, then 18.4 | 4.5, then 0.4 | 6.3, then 0.7 | 10.4, then 10.3 | 6.2, then 0.7 | 14.3 | 10.3 |
| XP, seed 1 | 8.0, then 4.3 | 9.2, then 7.8 | 8.1, then 4.3 | 8.8, then 4.5 | 9.9, then 8.2 | 8.8, then 4.5 | 14.3 | 10.2 |
| XP, seed 2 | 8.1, then 4.5 | 9.4, then 7.9 | 8.2, then 4.5 | 8.4, then 4.5 | 9.5, then 8.2 | 8.4, then 4.6 | 14.3 | 10.3 |

The log's "movement image, fed the frame" (16.1 and 14.9 for X3 in the disc world) sits between a lived tick's and a new tick's, read the same sharp way (12.1 and 11.3 on the last ticks of the life, 18.1 and 17.3 on its own world after the end, by the report's reader's count; an empty image 21.7 and 20.7): the newest tick has not been lived, but the tick before it has, and the two are nearly the same picture. No word is read from the log.

**The working exam's floors,** and how alike a thing's true movement image and the other way's are (the nearer 1, the less the image tells the way: the ball's way hangs on a faint trail behind 4 bright pixels, and the measure's own zero for it is good to about .04):

| The working exam's floors (rms a pixel, grey levels) | Value |
|---|---|
| the mean frame against the real frame | 28.0 |
| the frame before against the real frame | 16.3 |
| an empty movement image against the real one | 20.9 |
| how alike the food's true image and the other way's are (cosine) | .334 |
| how alike the poison's true image and the other way's are (cosine) | .461 |

| The working exam's floors (rms a pixel, grey levels) | Value |
|---|---|
| the mean frame against the real frame | 14.3 |
| the frame before against the real frame | 10.2 |
| an empty movement image against the real one | 10.5 |
| how alike the ball's true image and the other way's are (cosine) | .869 |
| how alike the paddle's true image and the other way's are (cosine) | .174 |

**The measure of the way against another** (the report's reader): a dipole of its own, which needs no other way's image (the painted image times each pixel's distance from the disc's middle along the disc's last step, over the same for the true image), reads +.008 and +.011 for the food discs from the frame alone and +1.021 and +.982 with both given, and +.325 and +.332 for the ball and +.931 and +.920 for the paddle in the court. On the three quarters of the discs that the way leaves out (another disc near) it reads +.073 and +.060 for the food and +.001 and −.035 for the poison from the frame alone.

## 6. Painting the next tick (arm XP)

The same net with the next tick's frame and movement image to paint. Two of the plan's numbers cannot carry a word here (the code reader's findings, section 7): the things held, because a net that paints the frame it is given as the next frame already holds nearly all of them, and the way as first coded. So every number stands beside what a net that predicts nothing gives.

| XP is given | The next frame: skill against the mean frame | Skill against copying the last frame | The food held in the next frame | The poison held in the next frame | The next movement image: skill against an empty one | The food's way | The poison's way |
|---|---|---|---|---|---|---|---|
| both | .724 / .758 | .189 / .291 | .997 / .986 | 1.000 / 1.000 | .699 / .683 | +.936 / +.877 | +.908 / +.892 |
| the frame alone | .560 / .590 | −.290 / −.203 | .740 / .667 | .993 / .997 | −.122 / −.131 | −.003 / −.003 | +.001 / +.007 |
| the movement image alone | .722 / .760 | .184 / .297 | .997 / .985 | 1.000 / 1.000 | .705 / .690 | +.936 / +.877 | +.911 / +.897 |
| no net: what it is given, painted again (nothing predicted) | .659 / .659 | .000 / .000 | .986 / .986 | 1.000 / 1.000 | .283 / .283 | +.631 / +.631 | +.673 / +.673 |

| XP is given | The next frame: skill against the mean frame | Skill against copying the last frame | The ball held in the next frame | The paddle held in the next frame | The next movement image: skill against an empty one | The ball's way | The paddle's way |
|---|---|---|---|---|---|---|---|
| both | .896 / .890 | .794 / .784 | .996 / .997 | .999 / .999 | .852 / .847 | +.817 / +.826 | +.959 / +.970 |
| the frame alone | .678 / .678 | .367 / .367 | .575 / .479 | .996 / .996 | .534 / .531 | +.248 / +.249 | +.842 / +.870 |
| the movement image alone | .894 / .889 | .792 / .782 | .996 / .996 | .999 / .999 | .851 / .847 | +.817 / +.824 | +.956 / +.968 |
| no net: what it is given, painted again (nothing predicted) | .492 / .492 | .000 / .000 | .828 / .828 | .991 / .991 | −.126 / −.126 | +.232 / +.232 | +.676 / +.676 |

- **From the movement image alone it predicts as with both,** in both worlds (the next frame's skill against copy .184 and .297 against .189 and .291; .792 and .782 against .794 and .784). The frame adds nothing that is read to a trail.
- **It does move the trail on:** the next movement image's way is +.936 and +.877 for the food discs, where the movement image given, painted again, reads +.631.
- **From the frame alone** the next movement image is worse than an empty one in the disc world (−.122 and −.131 as expected values), with no way in it (−.003 and −.003; +.001 and +.007). The next frame, by the decoding:

| XP's next frame against copying the last frame | Given the frame alone, decoded sharp | Given the frame alone, as expected values | Given both, decoded sharp | Given both, as expected values |
|---|---|---|---|---|
| the working exam, the six checkpoints | −.290 / −.203 | +.071 / +.111 | +.189 / +.291 | +.311 / +.407 |
| the working exam at 60,000 ticks | −.276 / −.220 | +.078 / +.097 | +.181 / +.273 | +.292 / +.391 |
| exam 3001 at 60,000 | −.224 / −.300 | +.115 / +.031 | +.270 / +.191 | +.380 / +.321 |
| exam 3002 at 60,000 | −.232 / −.275 | +.112 / +.056 | +.233 / +.223 | +.347 / +.345 |
| exam 3003 at 60,000 | −.188 / −.278 | +.150 / +.056 | +.337 / +.178 | +.446 / +.310 |
| its own world after its end, at 60,000 | +.042 / +.099 | +.328 / +.368 | +.782 / +.804 | +.840 / +.857 |

| XP's next frame against copying the last frame | Given the frame alone, decoded sharp | Given the frame alone, as expected values | Given both, decoded sharp | Given both, as expected values |
|---|---|---|---|---|
| the working exam, the six checkpoints | +.367 / +.367 | +.604 / +.601 | +.794 / +.784 | +.856 / +.849 |
| the working exam at 60,000 ticks | +.373 / +.358 | +.605 / +.605 | +.782 / +.811 | +.848 / +.868 |
| exam 3001 at 60,000 | +.378 / +.356 | +.606 / +.602 | +.781 / +.801 | +.846 / +.861 |
| exam 3002 at 60,000 | +.390 / +.370 | +.610 / +.607 | +.787 / +.806 | +.852 / +.864 |
| exam 3003 at 60,000 | +.385 / +.368 | +.610 / +.608 | +.789 / +.807 | +.852 / +.865 |
| its own world after its end, at 60,000 | +.298 / +.348 | +.552 / +.590 | +.758 / +.821 | +.828 / +.870 |

  The sharp next frame of new discs is worse than copying the last (−.290 and −.203); as expected values it is a little better (+.071 and +.111), on the three spare exams too. My first report read the sharp number as "a net that cannot know which way a disc goes does worse to guess than to stand still"; the reader showed that this does not hold: what the net knows of the next frame is better than standing still, and the sharp picture loses by the decoding of a prediction that hedges between ways and by new discs passing the code (the reader: X3's same-tick picture from the frame, read against the next frame, already scores −.097 and −.018 against copying). On its own discs after its end the sharp one is not worse than copying either (+.042 and +.099). In the court it is better than copying both ways (+.367 and +.367 sharp), by the paddle (way +.842 and +.870).

**Its dream on the exam** (64 real ticks, then 32 dreamed; the painted frame joins and the next movement image is computed from it, as vm-00150 found it must be; `wm_measures.py`'s numbers, the mean over the six checkpoints):

| The dream is fed | Next-frame skill (against copy) | The food held at dreamed tick 4 | The food held at dreamed tick 8 | The food held at dreamed tick 16 | The poison held at dreamed tick 4 | The poison held at dreamed tick 8 | The poison held at dreamed tick 16 |
|---|---|---|---|---|---|---|---|
| both | .191 / .291 | .899 / .846 | .638 / .584 | .220 / .179 | .934 / .937 | .676 / .717 | .306 / .321 |
| the movement image alone | .188 / .298 | .898 / .841 | .634 / .567 | .219 / .171 | .936 / .934 | .679 / .712 | .308 / .310 |
| no net: a ruler through the last two frames | – | .807 / .807 | .635 / .635 | .297 / .297 | .904 / .904 | .750 / .750 | .369 / .369 |
| no net: the last frame held still | – | .020 / .020 | .008 / .008 | .006 / .006 | .043 / .043 | .023 / .023 | .006 / .006 |

| The dream is fed | Next-frame skill (against copy) | The ball held at dreamed tick 4 | The ball held at dreamed tick 8 | The ball held at dreamed tick 16 | The paddle held at dreamed tick 4 | The paddle held at dreamed tick 8 | The paddle held at dreamed tick 16 |
|---|---|---|---|---|---|---|---|
| both | .797 / .794 | .949 / .958 | .835 / .839 | .485 / .464 | .995 / .992 | .992 / .986 | .937 / .937 |
| the movement image alone | .790 / .794 | .945 / .957 | .829 / .846 | .450 / .486 | .995 / .992 | .992 / .984 | .944 / .939 |
| no net: a ruler through the last two frames | – | .398 / .398 | .206 / .206 | .088 / .088 | .734 / .734 | .453 / .453 | .219 / .219 |
| no net: the last frame held still | – | .008 / .008 | .000 / .000 | .000 / .000 | .406 / .406 | .230 / .230 | .109 / .109 |

By checkpoint:

| XP's dream, held | 35,000 | 40,000 | 45,000 | 50,000 | 55,000 | 60,000 |
|---|---|---|---|---|---|---|
| the food at dreamed tick 8, given both | .572 / .553 | .609 / .543 | .557 / .527 | .684 / .639 | .688 / .607 | .719 / .637 |
| the food at dreamed tick 8, given the movement image alone | .527 / .545 | .611 / .523 | .588 / .482 | .670 / .635 | .697 / .590 | .713 / .625 |
| the food at dreamed tick 16, given both | .141 / .133 | .209 / .160 | .154 / .133 | .256 / .195 | .291 / .197 | .268 / .258 |
| the food at dreamed tick 16, given the movement image alone | .125 / .125 | .217 / .139 | .154 / .135 | .271 / .176 | .279 / .189 | .270 / .264 |
| the poison at dreamed tick 8, given both | .605 / .684 | .660 / .707 | .713 / .703 | .713 / .740 | .719 / .697 | .648 / .773 |
| the poison at dreamed tick 8, given the movement image alone | .631 / .660 | .658 / .709 | .713 / .691 | .707 / .734 | .732 / .701 | .635 / .773 |

| XP's dream, held | 35,000 | 40,000 | 45,000 | 50,000 | 55,000 | 60,000 |
|---|---|---|---|---|---|---|
| the ball at dreamed tick 8, given both | .829 / .769 | .845 / .865 | .837 / .869 | .829 / .801 | .892 / .841 | .777 / .892 |
| the ball at dreamed tick 8, given the movement image alone | .849 / .777 | .821 / .837 | .865 / .876 | .845 / .829 | .853 / .845 | .745 / .912 |
| the ball at dreamed tick 16, given both | .480 / .329 | .440 / .496 | .544 / .556 | .480 / .337 | .611 / .488 | .353 / .575 |
| the ball at dreamed tick 16, given the movement image alone | .448 / .385 | .429 / .480 | .488 / .560 | .484 / .397 | .516 / .480 | .337 / .615 |

- **Fed the movement image alone the dream is as with both** (the food at dreamed tick 8: .634 and .567 against .638 and .584; the ball at dreamed tick 16: .450 and .486 against .485 and .464). The plan set no line for this; by reading 5's line it is not told apart, and it could not be read finer: the ball's number swings between .329 and .611 from one checkpoint to the next.
- **The food's number was still rising:** .719 and .637 at 60,000 ticks, above the means of the second half.
- **In the disc world the dream is at the ruler, not above it:** the food at dreamed tick 8 against a ruler through the last two frames' .635, at dreamed tick 16 .220 and .179 against .297; the poison .676 and .717 against .750.
- **The court's ball is held far beyond its ruler** (.088 at dreamed tick 16), which the code's reader had doubted from vm-00150's numbers.
- **Beside the project's other models on the same exam** (the working exam, the ball at dreamed tick 16): vm-00150's small CNN on pixels .133, .114 and .128 with 8 frames and .089, .098 and .088 with one frame and its trail; the transformer on patches .230; the transformer on frame codes .409 (vm-00134), .599 and .698 rounded (vm-00135), .507, .509 and .567 (vm-00148). For the food at dreamed tick 8, vm-00150's CNN had .507, .544 and .592 with 8 frames and .507, .493 and .388 with the trail. So this arm is far above the other small CNN on pixels in the court and about level with the code models, not above them. It has the trail arm's input, one frame and its trail, and differs from vm-00150's CNN in three things that were not set apart: it learns from a batch of 8 ticks, 7 of them drawn from all its life (that one from the newest tick alone); everything passes a code of 2,048 numbers with no skip (that one is U-shaped with skips); it has 2,252,801 parameters (that one 963,168). **A lead, not a comparison.**

## 7. What the independent readings found

**Of the code, beside the lives and before any score was read** (2026-12-11, 15:00 to 15:45; `exp_00151/review_code/report.md`, its scripts beside it). The reader read the code the lives ran and the code that scores them, and tried both with stand-ins of its own.

- **The lives: found right.** A feeding reads only what it is given (after 40,000 ticks the control lives' unfed eyes were bit for bit as born); every arm of a seed is born with the same weights; the logged loss is the sum over the taught feedings of both cross-entropies on the batch the life drew, by the weights before the step; no tick not yet lived can be drawn. Nothing asked for a life to be stopped or run again.
- **The next-tick arm's way had no zero** (section 3): fixed before any score was read; pictures made of the frame given alone now read no way at both ticks.
- **The next-tick arm's things held sit at a ceiling:** a net that paints the frame it is given as the next frame holds .83 to 1.00 of the things within 2 px. No word of the plan is put on those shares; what a net that predicts nothing gives stands beside every number of XP (section 5).
- **The life's own log with the frame alone is helped by the weights' memory of the life** (section 5): no word is read from the log, and the ticks a life has lived are scored apart.
- **"The paddle that has stood still" and the court's way from one frame lacked yardsticks:** painters that never look for the paddle hold a resting paddle in .38 to .74 of the cases, and "which side of the paddle the ball is on" alone gives the paddle's way .8 (section 4, the court). Both are printed beside the nets, and the plan's word for the resting paddle is dropped.
- **A paddle put back where it was was painted over a ball lying on it** (24 of 6,720 ticks): the ball is drawn over the paddle now, as the world draws them.
- **Twelve wrong versions of the code passed all 13 tests.** There are 21 tests now, and sixteen wrong versions (the reader's twelve and four of mine) are each seen by one of them (`scratch/mutants151.py`).

The scoring code was changed in a copy while the lives ran and moved into `dev/` after the last life had ended, so all 20 lives ran one file (kept as `exp_00151/src/x_net_lives.py`). Everything a life runs is the same text in both files, and ten short lives end with the same weights under both, bit for bit (`scratch/samelife151.py`).

**Of the report:** (2026-12-11, 17:45 to 18:20; `exp_00151/review/report.md`, its scripts and their output beside it.) The reader counted 1,630 numbers of 29 tables again from the kept arrays (all equal as printed), painted and scored nine disc checkpoints, three court checkpoints and three dreams again from the weights with a loop of its own (573 numbers of the disc checkpoints, equal to four decimals), made the court's painters again from donor courts of another seed, and found the plan's readings and words applied as written. Two measures of its own say what the report's say: a dipole along a thing's course (section 5) and a centre rule for the discs (section 4, reading 2). What it found worded past its evidence or wrong; each was counted again with the project's scoring (`scratch/looks151.py`, `scratch/floors151_discs.py`, 64 scores on stretches of the lives' own ticks) and rewritten:

- **"Sharing the layer costs nothing that is read":** it costs in the pictures, at every checkpoint on both seeds (section 4, reading 5).
- **"From the frame alone its next frame of new discs is worse than copying":** only as decoded sharp, and the sentence I had explained it with does not hold (section 6).
- **The memory:** the weights hold the whole life, its first ticks best; I had scored one stretch, the last, and written that its ticks were seen "many times" (section 5).
- **The paddle that has stood:** my split counted the ticks of the paddle's place and not of its picture, and missed 140 cases a checkpoint that have stood and are not at a wall; and the faded paddle is not gone for a net, which reads what is left of it (section 4, the court).
- **"Where" had no yardstick in the disc world** (section 4, reading 1).
- Smaller ones: "restored" leaned on the reader's share alone, which a painter without a net nearly reaches; "the scenery painted 6 to 7 grey levels off" was the discs' rims; "every thing held" was not counted; the dream's food number was still rising and stood beside one earlier model only; which decoding a number is read with was not always named.

It also made three tests of things the report had only hedged, which bear them out: the net taught with both only, run with one picture blank (nothing crosses); the court's frames do come again; a fuller painter without a net reaches the net's way in the court. The rewritten parts were not read again.

## 8. Limits

- **Two seeds, one run each.** Every arm of a seed is born with the same weights in the same world. The two seeds agree closely on every reading; what two runs of one seed would differ by was not run (for this kind of net a second run is a near-copy, vm-00150).
- **One net.** One size, one shared layer (8 x 8 x 32 numbers in −1 .. 1, not rounded), one fading (.8), one way of learning (a batch of 8 ticks with memory). Nothing here says what another shared layer would give back.
- **No state is carried between ticks.** That is the thing that would let a net given only frames know the way; it was not built. "The way is not restored from the frame" is a statement about one frame, which the arithmetic already said; what the lives add is that the shared layer makes nothing of it, that it gives most of "where", and that a net with memory in its learning will seem to know the way on its own life.
- **The way is read on things that fly free** (about a quarter to a third of the discs, three fifths of the balls, two fifths of the paddles), within 8 px of the thing. The report's reader read the discs left out with a measure of its own and found no way there either, with a small lean for food discs near another disc (+.06 to +.07) that was not followed up.
- **The court's way is the script's rule.** Another court, or a paddle played otherwise, would give other numbers.
- **"Restored" means found within 2 px by the project's reader,** which forgives a disc painted at another size, and which a movement image laid on the mean frame nearly satisfies. The picture itself is off by 8 to 9 grey levels a pixel on worlds not seen, at the discs (their size). The centre rule and the sizes are the report's reader's counts, not made again.
- **A net that learns from its memory knows its life by heart.** Every number of the readings is from worlds or ticks the life has not met; pictures of lived ticks would mislead (section 5).
- **Looks that hand a net an input it has not met measure that too:** the movement image with its small values set to nothing, and the net taught with both only given a blank picture or a silent eye.
- **The next-tick arm's dream** swings by the checkpoint (the ball at dreamed tick 16 between .329 and .611), its food number was still rising at the end of the lives, and beside the other models it is not a comparison (section 6).
- The measure of the way took three forms before it had a zero for every arm (section 3); the first two were caught by checks, the second of them by the code's reader and not by me. The report's first version had five statements past their evidence (section 7); the rewritten parts were not read again.

## 9. My expectations, written in the plan before any life

- **Reading 1, the discs:** the way "not restored" (nine chances in ten) and where "there" (four in five): as expected.
- **Reading 1, the court:** the paddle's way at least "in part" (two in three): it is "restored". The ball's above .1 (one in two): +.299 and +.306. Neither "restored" (three in four): **wrong for the paddle;** I had not thought through how much of the paddle's way the script puts into one frame (the painters show it).
- **Reading 2:** the food, the poison and the ball "restored" (nine in ten, three in four, two in three): as expected, though a good part of it is the arithmetic's. The paddle that has stood still "in part" or "not restored" (nine in ten together): **wrong;** the word was dropped before any score was read, and the net holds nearly all of them, by reading what is left of the paddle.
- **Reading 3:** "restored" with both inputs given (nine in ten): as expected.
- **Reading 4:** with one input missing X1 restores nothing (four in five): so in the disc world and for the court's way; its frame from the movement image in the court is "not settled".
- **Reading 5:** "not told apart" (two in three): so by the plan's rule, which could not see the cost the pictures show.
- **Reading 6:** from the frame alone the next frame of a moving thing is worse than copying (two in three): **so only for the sharp next frame of new discs;** not as expected values, and not in the court. The dream fed the movement image alone not told from the dream fed both (one in two): as expected. I had no expectation for how well this net dreams.

## 10. Cost

2,252,801 parameters. With the learning step compiled by PyTorch (`--compiled reduce-overhead`: the same arithmetic) a disc life of 60,000 ticks took 34 to 42 minutes and a court life 28 to 31, five at once on the RTX 3090 (alone a disc life runs 99 ticks a second compiled and 24 as written: on this card most of an uncompiled step's time is the calls, not the sums). The 20 lives took two and a quarter hours. A scoring of one checkpoint takes about a minute; the exam's other-way images are made once an exam and kept (`--keep`). After the report's reading: 64 scores on stretches of the lives' own ticks (4 minutes) and the looks and painters (about 15 minutes).

## Reproduction

```bash
make pilot                      # every arm for 2,000 ticks in both worlds
make lives                      # seed 1: ten lives, five at once
make lives SEED=2
make scores                     # the working exam at the six checkpoints of the second half (and again with SEED=2)
make spares                     # at 60,000 ticks: three spare exams, the life's own world, the ticks it has lived
make dreams                     # the arm that predicts: its dream on the exam, fed both and fed the movement image alone
make lived                      # the last weights on stretches all through the lives' own ticks
make floors looks               # the yardsticks without a net (the court; the disc world) and the looks
make tables                     # the report's tables, the recount from the arrays, and the report built
make images video
make test                       # tests/test_x_net.py (no GPU)
```

## Files

- **Code:** `dev/x_net.py` (`life`, `score`, `dream`), `dev/tests/test_x_net.py` (21 tests).
- **Outputs:** `~/data/research/visual-motor-agent/exp_00151/`: a folder a life (`<ARM><D or B>_s<seed>`: `info.json`, `metrics.jsonl`, `ckpt_<tick>.pt`, `wm/step_<tick>_restore_<exam>.json` and `.npz`, the arm that predicts also `wm/step_<tick>_pair_work[_move].json`), `floors/court_floors.json`, `videos/`, `review_code/`, `review/`, `src/x_net_lives.py`, `scratch/` (the scripts of the tables, the recount, the yardsticks, the looks, the pictures and the film; `mutants151.py`, `samelife151.py`).

## Next

For the owner's word:

1. **What makes the next-tick arm dream as it does** (my recommendation: it bears on the project's main line, and the first step is cheap). The same arm taught from the newest tick alone (`--batch 1`: no new code; the two worlds, seeds 1 and 2: four lives, about three quarters of an hour) says whether it is the memory in its learning; vm-00150's CNN taught from a batch with memory (a small option in `dream_cnn.py`) says it from the other side. The court's number is new for a small CNN on pixels, not for the project (the transformers on frame codes are there already).
2. **A state carried between ticks,** so that a net given only frames can know the way: the shared layer of the tick before as a third input to the X (new code). This is the owner's "layer that encodes both" used as the model's state.
3. **The shared layer as the transformer's tokens** (vm-00134's line): a code that holds the frame and its movement, predicted and fed back.
4. Still open from before: the trail with a slower fading in the disc world slowed 4 times (vm-00150); lives with units that cannot shut (vm-00149).
