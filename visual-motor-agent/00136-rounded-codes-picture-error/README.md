# vm-00136: The Picture Error for a Rounded Code

**Date:** 2026-11-29
**Status:** Complete (one seed an arm: a look, not a measurement)
**Source:** `exp/vm-00136` (code: `visual-motor-agent/dev/`)
**Outputs:** `~/data/research/visual-motor-agent/exp_00136/`
**Task plan:** [`../tasks/00149-rounded-codes-picture-error.md`](../tasks/00149-rounded-codes-picture-error.md)

## Goal

vm-00135 left one cell of a two-by-two empty. vm-00134's predictor learnt from two errors: its next code against the eye's code of the real next frame (the code error), and the frame the hand paints from its next code against the real next frame (the picture error). The rounded codes of vm-00135 learnt from the first alone, since a pick of levels passes no gradient. The control there showed that in the disc world each of the two things holds the dream on its own: the rounding, and the picture error. No life had both.

I proposed to fill the cell; asked what I meant, I explained it, and the owner, 2026-11-29: "yes please".

Do the two gains add: does a rounded code whose predictor also learns from the picture hold the discs longer than either?

## Method

vm-00135's model (`dev/latent_wm.py --levels L`) with one option, `--soft W`:

- **The picture error of the expected code.** For every number of the next code the predictor gives the chances of its levels. The expected code is each number's levels weighed by those chances (chances of .7 for the level .43 and .3 for the level .71 give .51). The hand paints it, and the picture is held against the real next frame. The error's gradient goes to the predictor only, with the weight W beside the cross-entropy; the eye and the hand take none of it.
- **The dream is unchanged:** every number takes its most probable level (`mode`).
- **`--pick 1` (mine):** the hand paints the picked code instead, the code the dream will use and one the hand knows, and the gradient is passed to the chances as if the expected code had been painted (straight through the pick).

**The weight had to be measured** (`exp_00136/scratch/weigh136.py`, before the lives, on the exam's frames with the weights of earlier lives at 10,000, 30,000 and 60,000 ticks). In vm-00134's AD16 the picture error's gradient on the predictor is .447, .198 and .305 of the code error's. With the weight 1 beside a cross-entropy it would be .0048, .0032 and .0035 with 8 levels in the disc world: some eighty times too little for that share (81 times, the mean over the three ticks). W is the weight that gives the picture error the share it had in vm-00134, the mean over the three ticks rounded to one figure: 80 for the disc world with 8 levels (81; the picked code 80), 30 with 2 levels (33) and 30 for the court with 8 levels (31).

**The share the lives really had** (found by the review; `exp_00136/scratch/weigh136_own.py`, after the lives). The measurement above was made on the exam's frames, worlds that no life has learnt; a life learns on batches of its own world, where in the disc world the picture error's gradient is about twice as large beside the cross-entropy's. On the lives' own batches, with the weights they kept every 10,000 ticks, the picture error's share of the predictor's gradient was .60 to .72 in XD8 (a mean of .66) and .69 in XD8h, against .44 in vm-00134's AD16: about one and a half times vm-00134's share, not the same. XD2 had .53, and the court's XB8 .31 against AB16's .44. The rule applied to own batches would have set 56, 26 and 41; no life was run at those.

Everything else is vm-00135's: a token a cell, a window of 32 frames, one watching life of 60,000 ticks, seed 1.

| Arm | World | Levels | The picture error | Its weight |
|---|---|---|---|---|
| XD8 | the discs | 8 | of the expected code (what was agreed) | 80 |
| XD2 | the discs | 2 | of the expected code (mine) | 30 |
| XD8h | the discs | 8 | of the picked code, straight through (mine) | 80 |
| XB8 | the court | 8 | of the expected code (mine: a guard) | 30 |

**Beside them, from their files:** vm-00135's QD8, QD2 and QB8 (rounded, the code error alone) and QD0 (not rounded, the code error alone), vm-00134's AD16 and AB16 (not rounded, both errors), vm-00120's OD and OB of seed 1 (the one transformer on patches).

**The measures** are `wm_measures.py`'s through the adapter, as in vm-00135: the exam's working set (256 stretches of 16 other worlds: 64 real ticks, then a dream of 32; the final set stays unopened), the life's own world after its end (64 stretches), and 32 long dreams of 200 ticks.

## What I expected

Written in the plan before any life ran: a part of the gain, not the sum. XD8: next-frame skill on new discs half of the way back (about .48), the food held at tick 8 in about .30 of the dreams, the poison's way by tick 8 about .75. XD8h holds the discs at least as often as XD8 and gains less at the next frame. XD2 gains less than XD8. XB8 loses nothing in the court. And I was not sure the two add at all.

## Results

One seed an arm: a look. Four of the disc lives were run twice (section 7): two runs of one life differ by up to .080 of the food held at tick 8, .043 of the poison, .014 of next-frame skill, .018 of the poison's way by tick 8 and 52 bright pixels at tick 32. Differences of that size between two arms say nothing. The tables of sections 2 to 5 hold the first runs.

### 1. The two-by-two

| On the exam (new discs); two numbers are a life's two runs | Code error alone | Code error and picture error |
|---|---|---|
| Code not rounded: the food held at dreamed tick 8 | .186 (QD0) | .271 and .320 (AD16) |
| Rounded to 8 levels: the food held at dreamed tick 8 | .268 and .348 (QD8) | .301 and .367 (XD8); the picked code .293 and .314 (XD8h) |
| Rounded to 2 levels: the food held at dreamed tick 8 | .291 (QD2) | .215 (XD2) |
| Code not rounded: the poison held at tick 8 | .170 (QD0) | .396 and .387 (AD16) |
| Rounded to 8 levels: the poison held at tick 8 | .324 and .311 (QD8) | .359 and .402 (XD8); the picked code .395 and .385 (XD8h) |
| Rounded to 2 levels: the poison held at tick 8 | .320 (QD2) | .215 (XD2) |
| Code not rounded: next-frame skill | .526 (QD0) | .529 and .541 (AD16) |
| Rounded to 8 levels: next-frame skill | .446 and .457 (QD8) | .466 and .466 (XD8); the picked code .487 and .473 (XD8h) |
| Rounded to 2 levels: next-frame skill | .400 (QD2) | .363 (XD2) |
| Code not rounded: the poison's way gone by tick 8 | .576 (QD0) | .812 and .799 (AD16) |
| Rounded to 8 levels: the poison's way gone by tick 8 | .714 and .696 (QD8) | .710 and .725 (XD8); the picked code .756 and .739 (XD8h) |
| Rounded to 2 levels: the poison's way gone by tick 8 | .678 (QD2) | .610 (XD2) |
| Code not rounded: bright pixels at tick 32 (the world 695) | 405 (QD0) | 575 and 594 (AD16) |
| Rounded to 8 levels: bright pixels at tick 32 (the world 695) | 634 and 671 (QD8) | 692 and 741 (XD8); the picked code 657 and 709 (XD8h) |
| Rounded to 2 levels: bright pixels at tick 32 (the world 695) | 665 (QD2) | 645 (XD2) |

- **What is held at tick 8: the food cannot be told apart, the poison gains from the picture error.** Two runs of one life differ in the food by up to .080, as much as the arms do: the rounding alone holds it in .268 and .348 of the dreams, the picture error alone in .271 and .320, the two together in .301 and .367 (the expected code) and .293 and .314 (the picked code). The poison is held with the rounding alone in .324 and .311, and in every run with the picture error more often: .359 and .402 with the expected code, .395 and .385 with the picked code, .396 and .387 without the rounding. So on the exam the picture error seems to help the poison with the rounding as without it. The nearest two runs are .035 apart, less than the .043 that two runs of one life differ by, and on the lives' own discs nothing of it shows with the rounding (section 7). The rounding adds nothing to it.
- **The stuff: with the picture error of the expected code a rounded code's dream fades less; on the exam it no longer fades within 32 ticks, and in one run of two it grows.** At dreamed tick 32 the frames hold 692 and 741 bright pixels with the expected code and 657 and 709 with the picked code, against 634 and 671 with the rounding alone and 575 and 594 with the code not rounded (the world 695). Both runs of the expected code are above both runs of the rounding alone, here, on the lives' own discs (745 and 762 against 694 and 680; the world 823) and at tick 200 of the long dreams; the picked code's are not. The smallest gap on the exam (21 bright pixels) is less than two runs of one life differ by: this is what two runs each can show, and no more.
- **The next frame and the pace: what the rounding costs is firm, and the picked code brings a part of it back in both runs.** Next-frame skill is .529 and .541 with the code not rounded, .446 and .457 with the rounding alone, .487 and .473 with the picked code and .466 and .466 with the expected code. The poison's way by tick 8, in the same order: .812 and .799; .714 and .696; .756 and .739; .710 and .725.
- **With 2 levels the picture error harms** (one run each). XD2 is under QD2 in every row, and by more than two runs of an 8-level life differ by at the next frame (.363 against .400), in the poison (.215 against .320) and in the pace (.610 against .678). My reading: the expected value of a bit can lie anywhere between −1 and 1, far from both codes the hand has ever painted, so the picture painted from it says little that is true; with 8 levels an expected value is never far from a level. (With its weights of 20,000 to 60,000 ticks XD2 carried about the share of the picture error that vm-00134 had; with those of 10,000 ticks .73, where AD16 had .30: Limits.)

### 2. The discs, row by row

The exam (discs and dots the life has never seen), the dream with `mode`; the first run of each life.

| Measure | OD: patches | AD16: codes, both errors | QD0: codes, the code error alone | QD8: 8 levels | XD8: 8 levels, picture error | XD8h: the same, picked code | QD2: 2 levels | XD2: 2 levels, picture error |
|---|---|---|---|---|---|---|---|---|
| Next frame: skill against copy | .355 | .529 | .526 | .446 | .466 | .487 | .400 | .363 |
| The dream at tick 4: skill against copy | .497 | .595 | .557 | .549 | .568 | .593 | .549 | .501 |
| At tick 8 | .453 | .531 | .474 | .503 | .529 | .549 | .536 | .483 |
| At tick 16 | .247 | .338 | .316 | .324 | .336 | .350 | .374 | .314 |
| At tick 32 | −.009 | .138 | .216 | .095 | .082 | .108 | .132 | .091 |
| The dream beats copy and the mean frame for, ticks | 9 | 10 | 9 | 10 | 10 | 11 | 11 | 10 |
| The food held at dreamed tick 4 | .676 | .695 | .604 | .666 | .672 | .682 | .639 | .559 |
| At tick 8 | .324 | .271 | .186 | .268 | .301 | .293 | .291 | .215 |
| At tick 16 | .084 | .055 | .027 | .051 | .070 | .045 | .076 | .041 |
| The poison held at tick 4 | .734 | .791 | .664 | .727 | .760 | .779 | .693 | .627 |
| At tick 8 | .336 | .396 | .170 | .324 | .359 | .395 | .320 | .215 |
| At tick 16 | .096 | .066 | .027 | .068 | .080 | .115 | .092 | .025 |
| The food's way gone by tick 4, share of the true way | .887 | .870 | .796 | .861 | .883 | .891 | .853 | .818 |
| The poison's way gone by tick 4 | .753 | .813 | .573 | .735 | .743 | .791 | .658 | .612 |
| By tick 8 | .663 | .812 | .576 | .714 | .710 | .756 | .678 | .610 |
| Bright pixels of a dreamed frame at tick 8 (the world: 695) | 791 | 658 | 616 | 696 | 707 | 685 | 701 | 691 |
| At tick 16 | 800 | 609 | 517 | 671 | 702 | 672 | 685 | 669 |
| At tick 32 | 802 | 575 | 405 | 634 | 692 | 657 | 665 | 645 |
| Valid frames at tick 8 | .121 | .223 | .145 | .270 | .254 | .309 | .266 | .238 |
| At tick 32 | .102 | .066 | .012 | .105 | .176 | .184 | .180 | .145 |

- **Neither thing lifts the food's reach on new discs above what patches have; both set it from below.** Without either (QD0) the food is held at tick 8 in .186 of the dreams and the poison in .170, and the picture error with bits lowers both again (XD2: .215 and .215). With the rounding, the picture error or both, as on patches, the food is held at tick 8 in .268 to .367 of the dreams over all the runs, and in most dreams for 5 or 6 ticks.
- **As a picture no life with 8 levels stands out:** the dream's skill at tick 8 is between .503 and .560 over the two runs of QD8, XD8 and XD8h (the unrounded code .531 and .539).
- **The next frame stays under the unrounded code's** in every run.

The lives' own worlds after their end (64 stretches; the first runs):

| Measure | OD | AD16 | QD0 | QD8 | XD8 | XD8h | QD2 | XD2 |
|---|---|---|---|---|---|---|---|---|
| Next frame: skill against copy | .656 | .623 | .579 | .573 | .568 | .609 | .559 | .495 |
| The food held at dreamed tick 8 | .344 | .312 | .164 | .219 | .266 | .320 | .289 | .258 |
| The poison held at tick 8 | .320 | .398 | .195 | .328 | .344 | .406 | .320 | .266 |
| The poison's way gone by tick 8 | .660 | .819 | .622 | .725 | .714 | .810 | .674 | .621 |
| Bright pixels of a dreamed frame at tick 32 (the world: 823) | 823 | 619 | 464 | 694 | 745 | 727 | 714 | 657 |

- **What is held cannot be told apart on the lives' own discs either:** there two runs of one life differ by up to .094 in the food held at tick 8 and .078 in the poison (section 7).
- **At the next frame patches are first (.656); of the code lives the unrounded code is first and the picked code second in both runs** (.623 and .615; .609 and .599); the rounding alone and the expected code are level behind them (.573 and .583; .568 and .578). XD2 is under QD2 again.

![The discs: the dreams by dreamed tick](images/dreams_discs.png)

![The discs: a stretch of the exam, the world and four dreams](images/strip_discs.png)

*One dream of the stretch, made on the CPU; the dreams behind the tables are most likely others (section 6).*

### 3. The long dreams

32 free dreams of 200 ticks.

| The discs' long dreams | OD: patches | AD16 | QD0 | QD8 | XD8 | XD8h | QD2 | XD2 | The world itself |
|---|---|---|---|---|---|---|---|---|---|
| Bright pixels of a dreamed frame at tick 32 | 781 | 528 | 404 | 664 | 691 | 681 | 650 | 658 | 694 |
| Bright pixels of a dreamed frame at tick 100 | 814 | 489 | 217 | 576 | 659 | 665 | 587 | 604 | 695 |
| Bright pixels of a dreamed frame at tick 200 | 804 | 898 | 193 | 554 | 641 | 604 | 562 | 569 | 693 |
| Valid frames at tick 100 | .125 | .000 | .000 | .156 | .250 | .125 | .156 | .094 | |
| Valid frames at tick 200 | .125 | .031 | .000 | .031 | .156 | .000 | .125 | .031 | |

- **With the expected code the long dream keeps more of its stuff.** At tick 200 a dreamed frame of XD8 holds 641 and 695 bright pixels in its two runs (659 scored on the other card) of the world's 693, against 554 and 567 (498) with the rounding alone. The picked code holds 604 and 676 (565), which is not clearly more.
- **The unrounded code's long dream is no world by then, one way or the other:** 898 and 464 bright pixels in its two runs (it fills with stuff or it fades), and without the picture error (QD0) 193.
- **Valid frames stay rare in every long dream of discs** (at tick 200 between .000 and .156 of the 32 dreams in the first runs).
- **In the stretch of the picture below** the dreams with the picture error still hold discs of both kinds late (with the picked code at every tick shown to 200), where the rounding alone ends with poison discs only and the unrounded code falls apart.

![The discs: a long dream, the world and four dreams at dreamed ticks 8 to 200](images/long_discs.png)

*One dream of the stretch, made on the CPU (section 6).*

### 4. The court (a guard)

The exam and the long dreams, the dream with `mode`.

| Measure | OB: patches | AB16: codes, both errors | QB8: 8 levels | XB8: 8 levels, picture error |
|---|---|---|---|---|
| Next frame: skill against copy | .775 | .783 | .781 | .771 |
| The dream at tick 16: skill against copy | .608 | .722 | .723 | .724 |
| At tick 32 | .353 | .526 | .545 | .546 |
| The ball held at dreamed tick 8 | .582 | .701 | .845 | .857 |
| At tick 16 | .230 | .409 | .599 | .567 |
| The ball held in most dreams for, ticks | 9 | 12 | 18 | 18 |
| The paddle held at tick 16 | .766 | .922 | .934 | .941 |
| The ball's way gone by tick 8, share of the true way | .924 | .975 | .984 | .998 |
| Valid frames at tick 8 | .723 | .648 | .820 | .824 |
| At tick 32 | .754 | .621 | .859 | .789 |
| Long dreams: balls served in 32 dreams (the world: 12) | 0 | 17 | 12 | 11 |
| Long dreams: balls that come back elsewhere | 9 | 56 | 2 | 4 |
| Long dreams: a ball in the court at tick 200 | .469 | .406 | .844 | .969 |
| Long dreams: stray bright pixels a frame | .084 | .385 | .020 | .022 |

- **The ball and the next frame are as they were.** Next-frame skill .771 against QB8's .781, the ball held in most dreams for 18 ticks against 18, at tick 16 in .567 of the dreams against .599 (the same QB8 weights on the other card: .567).
- **Valid frames:** at tick 8 .824 against .820, at tick 32 fewer (.789 against .859).
- **The long dreams** serve 11 balls (QB8 12, the world 12) with 4 where none is served (2), and a ball is in the court at tick 200 in .969 of the dreams against .844 (QB8 on the other card: .875).
- **Three differences here are larger than what the card alone makes:** a ball in the court at tick 200 of the long dreams (.969 against .844; QB8 on the other card .875), fewer valid frames at tick 32 (.789 against .859; the other card .855) and the next frame (.771 against .781; the other card .781). No court life was run twice, so I cannot say that any of them is more than two runs differ by. I see no loss in the ball. On its own batches XB8 carried about two thirds of the share of the picture error that vm-00134's AB16 had (section Method), so the court was the lighter test.

![The court: the dreams by dreamed tick](images/dreams_court.png)

### 5. In the life

The 1,000 ticks before the tick named; errors in grey levels a pixel (rms).

| Life | The picture at 5,000 ticks | 20,000 | 40,000 | 60,000 | Copy | The painting at 60,000 | The predicted picture's error at 60,000 | The cross-entropy at 60,000, nats a number | Numbers that change their level | Most probable level wrong |
|---|---|---|---|---|---|---|---|---|---|---|
| AD16 | 13.1 | 11.4 | 10.8 | 10.2 | 16.7 | 2.5 | 8.1 |  |  |  |
| QD0 | 13.2 | 11.6 | 11.1 | 10.5 | 16.7 | 2.6 | 8.9 |  |  |  |
| QD8 | 13.6 | 11.6 | 11.1 | 10.7 | 16.7 | 2.6 |  | .807 | .487 | .354 |
| XD8 | 13.6 | 11.7 | 11.1 | 10.6 | 16.7 | 2.7 | 7.8 | .818 | .478 | .358 |
| XD8h | 14.1 | 11.7 | 11.0 | 10.5 | 16.7 | 2.7 | 8.1 | .809 | .481 | .355 |
| QD2 | 15.4 | 12.2 | 11.5 | 10.9 | 16.7 | 5.5 |  | .307 | .232 | .140 |
| XD2 | 15.4 | 12.9 | 12.1 | 11.6 | 16.7 | 5.5 | 8.8 | .319 | .229 | .146 |
| AB16 | 8.3 | 5.5 | 5.0 | 4.1 | 9.2 | 0.5 | 3.4 |  |  |  |
| QB8 | 8.0 | 5.5 | 5.0 | 3.8 | 9.2 | 0.3 |  | .059 | .078 | .023 |
| XB8 | 8.1 | 5.6 | 5.0 | 4.0 | 9.2 | 0.3 | 2.5 | .075 | .083 | .029 |

- **With 8 levels in the disc world the picture error does not cost the levels.** The cross-entropy ends where it was without it (.818 and .809 nats a number for XD8 and XD8h against QD8's .807), and so does the share of numbers whose most probable level is wrong (.358 and .355 against .354). In the court the cross-entropy ends a quarter higher (.075 against QB8's .059; the most probable level wrong for .029 against .023), with 2 levels a little higher (.319 against .307).
- **In the life the pictures end level with 8 levels:** 10.6 and 10.5 grey levels a pixel against QD8's 10.7 and AD16's 10.2; in the court 4.0 against 3.8. With 2 levels the picture is worse (11.6 against 10.9).
- Speed: about 29 ticks a second with three lives on the RTX 4090 (the hand paints one more batch of frames at every step), 60,000 ticks in 35 minutes.

### 6. A dream is one of many (found by the review)

An independent review of the model's code (it is described under Checks) found that the strips and the videos, which the project's Python makes on the CPU, do not show the dreams behind the tables, which the CUDA Python made on a card. I counted it (`exp_00136/scratch/devices136.py`): the first 16 stretches of the exam, each life's dream of them made on the RTX 4090 in one batch, then once more, then each stretch alone, then on the RTX 3090, then on the CPU. The share of the 16 stretches whose two dreamed frames differ visibly (8 pixels or more by more than 32 grey levels) at a dreamed tick:

| Life | Each stretch alone against all in one batch: tick 4 | 8 | 32 | The other card: tick 4 | 8 | 32 | The CPU: tick 4 | 8 | 32 |
|---|---|---|---|---|---|---|---|---|---|
| AD16: the discs, the code not rounded | .000 | .000 | .562 | .000 | .000 | .375 | .000 | .000 | .688 |
| QD8: the discs, 8 levels | .438 | .938 | 1.00 | .312 | .875 | .938 | .188 | .875 | .938 |
| XD8h: the discs, 8 levels, picture error | .375 | .938 | 1.00 | .062 | .875 | .938 | .250 | .875 | 1.00 |
| QD2: the discs, 2 levels | .375 | .625 | .875 | .188 | .438 | .625 | .188 | .562 | .750 |
| QB8: the court, 8 levels | .000 | .000 | .000 | .000 | .000 | .000 | .000 | .000 | .000 |
| QB2: the court, 2 levels | .000 | .000 | .125 | .000 | .000 | .125 | .000 | .000 | .125 |

- **Made twice on one card in the same batch, a dream is the same.**
- **In the disc world a rounded code's dream of a stretch is another dream in another batch, on another card or on the CPU:** for QD8 in .938, .875 and .875 of the stretches by dreamed tick 8 (at tick 4 in .438, .312 and .188). The unrounded code's dream parts too, much later (tick 32).
- **The court's dreams hardly part by this count,** which a ball lost or a pixel off (4 pixels) does not reach. On the exam the court's numbers move with the card too: with QB8's weights the ball is held at tick 16 in .599 of the dreams on the RTX 4090 and .567 on the RTX 3090, and in most dreams for 18 and 17 ticks.
- **My reading.** Where half of the code's numbers change their level at every frame and the most probable level is wrong for a third of them (section 5), many picks are near ties, and the last bits of the arithmetic, which differ with the device and with the batch, decide them. In the disc world the pick of the most probable level would then be not far from a throw of dice. I did not count the near ties.
- **What it means for the numbers.** A table's share is a mean over 256 stretches. With the same weights scored on the other card (below) the shares held move by .02 at most at tick 8 and by up to .03 at any tick, the valid frames by up to .05; the long dreams' counts (32 stretches) by tens of bright pixels. For the shares held and the exam's bright pixels these moves are small beside what two runs of one life differ by (section 7). For the long dreams' counts they are not: the card moves QD8's bright pixels at tick 200 from 554 to 498, where its two runs have 554 and 567.
- **What it means for the pictures.** A strip or a video shows one dream of its stretch, most likely not the one behind the tables. The disc pictures and videos here, in vm-00135 and in vm-00134 were made on the CPU.

| The same weights scored on the RTX 4090 and on the RTX 3090 | The food held at tick 8 | The poison held at tick 8 | Bright pixels at tick 32 | Valid frames at tick 32 | The long dreams' bright pixels at tick 200 |
|---|---|---|---|---|---|
| AD16 | .271 and .271 | .396 and .396 | 575 and 575 | .066 and .070 | 898 and 886 |
| QD8 | .268 and .275 | .324 and .342 | 634 and 637 | .105 and .121 | 554 and 498 |
| XD8 | .301 and .291 | .359 and .363 | 692 and 696 | .176 and .188 | 641 and 659 |
| XD8h | .293 and .283 | .395 and .385 | 657 and 654 | .184 and .203 | 604 and 565 |
| QD2 | .291 and .291 | .320 and .320 | 665 and 657 | .180 and .188 | 562 and 593 |

### 7. The same lives run again: this model's own yardstick

The second review, of this report against its files, pointed out that "what two runs of one seed differ by" was the token model's (vm-00122), that no life on codes had been run twice, and that two arms here differ in their eye and hand as well as in what was changed, since lives on a card do not repeat bit for bit. So four of the disc lives were run again with their own seed and settings (YAD16, YQD8, YXD8, YXD8h), and scored the same way on the same card.

| Each life's two runs (the first and the second) | AD16: not rounded, both errors | QD8: 8 levels | XD8: 8 levels, picture error | XD8h: the same, picked code |
|---|---|---|---|---|
| Next frame: skill against copy | .529 and .541 | .446 and .457 | .466 and .466 | .487 and .473 |
| The dream at tick 8: skill against copy | .531 and .539 | .503 and .531 | .529 and .560 | .549 and .536 |
| The food held at dreamed tick 4 | .695 and .705 | .666 and .707 | .672 and .717 | .682 and .717 |
| At tick 8 | .271 and .320 | .268 and .348 | .301 and .367 | .293 and .314 |
| The poison held at tick 4 | .791 and .781 | .727 and .732 | .760 and .791 | .779 and .771 |
| At tick 8 | .396 and .387 | .324 and .311 | .359 and .402 | .395 and .385 |
| The poison's way gone by tick 8 | .812 and .799 | .714 and .696 | .710 and .725 | .756 and .739 |
| Bright pixels of a dreamed frame at tick 16 (the world: 694) | 609 and 632 | 671 and 703 | 702 and 738 | 672 and 713 |
| At tick 32 | 575 and 594 | 634 and 671 | 692 and 741 | 657 and 709 |
| Valid frames at tick 32 | .066 and .078 | .105 and .160 | .176 and .156 | .184 and .176 |
| The long dreams' bright pixels at tick 200 | 898 and 464 | 554 and 567 | 641 and 695 | 604 and 676 |
| On its own discs: next-frame skill | .623 and .615 | .573 and .583 | .568 and .578 | .609 and .599 |
| On its own discs: the food held at tick 8 | .312 and .250 | .219 and .312 | .266 and .305 | .320 and .297 |
| On its own discs: the poison held at tick 8 | .398 and .375 | .328 and .406 | .344 and .359 | .406 and .328 |

- **In what is held, two runs of one life differ by more than I had taken from the token model.** The food at tick 8 by up to .080 on the exam (QD8: .268 and .348) and .094 on the life's own discs; the poison by up to .043 and .078. vm-00122's .06 for the token model was too small a yardstick here.
- **At the next frame they differ little** (by .014 at most; .010 on the life's own discs), **and in the pace little on the exam** (.018; on the life's own discs .070).
- **The stuff moves by tens of bright pixels:** by up to 52 at tick 32 on the exam and 93 on the life's own discs, and the unrounded code's long dream by hundreds (898 and 464 at tick 200).
- **On the exam the second run of all four lives holds the food more often (at ticks 4, 8 and 16) and keeps more bright pixels (at every dreamed tick) than the first.** On the lives' own discs it does not: the food at tick 8 is lower in the second run of AD16 and XD8h, and QD8's second run keeps fewer bright pixels. The poison at tick 8 is higher in one life of four. I know no cause: the seed, the settings, the card and the weights at birth are the same (equal number for number); three of the first runs (AD16, QD8, XD8) scored again today give their stored numbers to the fifth decimal (`exp_00136/again_scored/`); and though `latent_wm.py` was changed after the review, between the first runs and the second, a short life on the CPU ends with the same weights under the file as vm-00134's and vm-00135's lives had it and as it is now (`exp_00136/scratch/samelife136.py`). Four of four can be chance (one in eight). I note it as a caution.
- **What the card alone makes in a share held (section 6) is small beside this:** .02 to .03 against .080. The batch's part was counted on single dreams only.

## What it says

1. **Two runs of one life differ by more than the differences this experiment set out to read.** In the food held at tick 8 by up to .080. By that yardstick the rounding alone, the picture error alone and the two together hold the food alike: I cannot say that the two add.
2. **On the exam the picture error seems to help the poison, with the rounding or without:** every run with it holds the poison at tick 8 more often than either run with the rounding alone (.359 to .402 against .311 and .324). The nearest two runs are .035 apart, less than two runs of one life differ by, and on the lives' own discs nothing of it shows with the rounding. The rounding adds nothing to it.
3. **With the picture error of the expected code a rounded code's dream fades less.** Both of its runs hold more bright pixels than both runs of the rounding alone at tick 32 of the exam, on the lives' own discs and at tick 200 of the long dreams. On the exam it no longer fades within 32 ticks, and in the second run the count ends above the world's; on its own discs and in the first run's long dream it still fades. For the picked code this is not decided (657 and 709 against 634 and 671 at tick 32 of the exam).
4. **What the rounding costs at the next frame and in the pace on new discs is firm, and the picked code brings back a part of it in both runs;** the expected code hardly any.
5. **With bits the picture error harms** (one run). Bits were the better code in the court (vm-00135); they are the wrong one for this, or the weight was wrong for them early in life.
6. **In a busy world a rounded code's dream of one stretch is one of many** (section 6): as I read it, the pick of the most probable level is decided by the last bits of the arithmetic. The means over the exam are steady to a few hundredths; a single dream is a sample.
7. **Neither thing lifts the food's reach on new discs above what patches have; both set it from below.** With the rounding, the picture error or both, as on patches, the food is held in most dreams for 5 or 6 ticks; without either, or with the picture error on bits, for 4. The poison is held a little longer with the picture error than on patches (in most dreams for 6 ticks against 5, at tick 8 in .359 to .402 of the dreams against .336; patches one run). vm-00122 found one thing that lengthens it for the token model on its own discs, a longer life (the food held at tick 8 in .516 of the dreams at 200,000 ticks against .266 at 60,000), and nothing yet for new discs.
8. **The court's ball is untouched** (one run each): the rounded code's gain there stays as it was.

**My expectations against the results.** Right: nothing like the sum of the two gains is there; the court loses nothing in the ball; XD8h holds the discs about as often as XD8. Not decidable by this model's own yardstick: XD8's food at tick 8 (.301 and .367 in its two runs; I had about .30, and the rounding alone gives .268 and .348). Wrong: XD8's next frame comes back about a sixth of the way, not half (.466 and .466 against the rounding alone's .446 and .457 and the unrounded code's .529 and .541; I had about .48); the expected code does not better the pace (.710 and .725; I had about .75); the picked code gains more at the next frame than the expected one in both runs, not less; with 2 levels the picture error does not gain less, it loses. For the lives run again I had the token model's differences: right at the next frame, too small for the food (.080 against .06); and as I had it, the claim about the fading stands for the expected code and is not decided for the picked one.

**Limits.** One seed. Four of the disc lives were run twice; no court life and no life with 2 levels was, and two runs are a thin yardstick. The weight of the picture error was set from gradients measured on the exam's frames: on their own batches the 8-level disc lives carried about one and a half times the share it had in vm-00134 (about two and a half times at 10,000 ticks: .72 and .84 against AD16's .30 there), XD2 a fifth more than vm-00134's, the court's XB8 about two thirds of it; no life was run at the weights the rule gives on own batches. With 2 levels the expected value of a bit or the weight early in life may be at fault, and I cannot tell which. As before: not the token model's budget, the body's values are not predicted, a CNN is made for images, nothing acts.

## Next (for the owner's word)

1. **What sets the disc dream's reach.** (And more runs before any small difference in what is held is read: two runs of one life differ by .080 in the food at tick 8.) The two candidates this project has named before: a longer life (vm-00122: it helps the life's own discs) and variety in the watched world (new discs and dots now and then, so that a life cannot learn its scene by heart). One life of XD8h for 200,000 ticks, scored every 20,000, would say whether the code model's dream grows with life as the token model's did.
2. **An equal budget** (open since vm-00134): the token model with a window of 32 ticks, or this model with 8.
3. **A code that moves less** (Dreamer's way: the eye pulled a little toward what the predictor can foresee), or classes without an order.
4. **A rounded code in the universal model.**

## New code

- `latent_wm.py`: `--soft W` (with `--levels`: the picture error of the expected next code in the predictor's loss) and `--pick 1` (of the picked code, straight through); `Model.losses`, `update`. After the review: options that would do nothing are refused when a life starts; `score --name` names any one set; `score --device`, `strip --device`; `strip` labels a row by its decoding and draws the token model's row at the same tick; `figure --step`.
- `wm_measures.py`: a summary of a model that says where it dreamt keeps its `device` (`cuda` or `cpu`, not which card).
- `tests/test_latent_wm.py` (22, 5 of them new).

## Checks

- The whole dev suite: 2,270 passed, 34 skipped.
- The lives' files: 113 checks on the eight lives' files, the lives run again and the counts made after them (`exp_00136/scratch/vm136_check.py`), none failed.
- Earlier lives are unchanged: four checkpoints of vm-00134 and vm-00135 dream the same frames and give the same three losses under the new code as under the old.
- Before the lives (`tests/test_latent_wm.py`): the picture is painted from the expected code (or the picked one) of the frame that follows; its gradient reaches the predictor as the expected code's would, and neither the eye nor the hand moves by it; the dream is the same as without the option.
- Two independent reviews: one of the code while the lives ran (three reviewers with different lenses: what learns from what, the dream and its scoring, the scratch counts; each top finding checked by a second), and two of this report and vm-00135's against their files, before and after the lives were run again (four reviewers and then three; about 1,240 and then some 1,300 numbers recomputed; in the first round four approximate wordings were off, in the second none). The code review found nothing wrong in what learns from what, and found the dreams that differ with the device (section 6), the weight measured on the wrong frames (Method), a count of served balls one column off in vm-00135, and options that did nothing without saying so. The reviews of the reports found summing-up sentences that said more than the numbers, in both rounds, and that the run-to-run yardstick was the token model's (section 7). All of it is mended in the code, in this report and in vm-00135's; the last round's corrections were not checked again by a reviewer.

## Reproduce

```bash
make weigh CARD=1
make runs CARD=1 ARMS="XD8 XD8h XB8"; make runs CARD=0 ARMS="XD2"
make runs CARD=1 ARMS="YQD8 YXD8 YXD8h"; make runs CARD=0 ARMS="YAD16"
make score CARD=1; make own CARD=1; make othercard CARD=0; make devices
make table; make images; make video
```

Video (not in the repository): `exp_00136/videos/picture_discs.mp4` (four stretches of the exam: the world, the dream on codes, on codes of 8 levels, and on those with the picture error of the expected and of the picked code; made on the CPU: one dream of each stretch).
