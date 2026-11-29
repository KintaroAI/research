# vm-00135: Discrete Frame Codes

**Date:** 2026-11-29
**Status:** Complete (one seed an arm: a look, not a measurement)
**Source:** `exp/vm-00135` (code: `visual-motor-agent/dev/`)
**Outputs:** `~/data/research/visual-motor-agent/exp_00135/`
**Task plan:** [`../tasks/00148-discrete-frame-codes.md`](../tasks/00148-discrete-frame-codes.md)

## Goal

vm-00134's transformer on frame codes dreams longer and at the true pace, and is not exact: in the court fewer of its frames are exactly valid and its long dreams make balls where none is served, in the disc world its dreamed discs fade. Its code is 64 numbers a cell of any value between −1 and 1, and its next code is a regression: where the future is uncertain the predicted code is a mean of codes, and a dream that feeds on its own codes can drift to codes the hand was never taught to paint.

Asked how the Dreamer we ported predicts, I said its state holds a sampled discrete code, so that its dream rolls dice in the state and stays sharp. The owner, 2026-11-29: "lets do descreete codes then".

Does a code that can only take a few values make the dream exact, and what does it cost of what the code bought (the pace, the length)?

## Method

vm-00134's model (`dev/latent_wm.py`) with one option, `--levels L`:

- **The code is rounded.** Every one of the 64 numbers of a cell is rounded to one of L levels, evenly spaced from −1 to 1 (8 levels: −1, −.71, −.43, −.14, .14, .43, .71, 1; 2 levels: every number is a bit). The gradient passes straight through the rounding, so the eye learns as before (finite scalar quantization). The hand paints from the rounded code. Eye and hand learn from the painting error alone.
- **The predictor gives chances, not a number.** For every number of every cell of the next frame it gives the chances of its L levels. Its error is the cross-entropy against the level the eye gives the next real frame, with no gradient into the eye: the way the token model's bins are learnt. No painted frame is in its loss (vm-00134's second term is gone: a rounded code passes no gradient).
- **At birth** it says "the level this number has now" (a learned weight on the present level, 3 at the start), as vm-00134's predictor started from "no change".
- **The dream.** Every number takes its most probable level (`mode`, the reference: a dreamed code is always one the hand knows). Or the dream rolls dice (`draw`: each number's level drawn by its chances; `draw0.7`: by its chances raised to 1 / .7).

Everything else is vm-00134's AB16 and AD16: a token a cell (16 a frame), a window of 32 frames, 6 layers 192 wide, one watching life of 60,000 ticks with a step of learning a tick on the newest window and 7 from all the life so far.

| Arm | World | The code | The predictor's loss | Parameters |
|---|---|---|---|---|
| QB8 | the court | rounded to 8 levels | cross-entropy | 4,201,154 |
| QB2 | the court | rounded to 2 levels | cross-entropy | 4,127,042 |
| QD8 | the discs | rounded to 8 levels | cross-entropy | 4,201,154 |
| QD2 | the discs | rounded to 2 levels | cross-entropy | 4,127,042 |
| QB0 (the control, added) | the court | not rounded | the code's squared error alone | 4,114,689 |
| QD0 (the control, added) | the discs | not rounded | the code's squared error alone | 4,114,689 |

**The control** (mine, added when the four lives were scored): the rounded lives differ from vm-00134's in two things, the rounding and the loss, which no longer holds the painted frame against the real one. QB0 and QD0 are vm-00134's lives without that term (`--pix 0`), to tell the two apart.

**Beside them, from their files:** vm-00134's AB16 and AD16 (the code not rounded, both terms in the loss) and vm-00120's OB and OD of seed 1 (the one transformer on patches, 2,166,178 parameters, a window of 8 ticks). AD16's long dreams were scored here.

**The measures** are `wm_measures.py`'s through the adapter (`latent_wm.Latent`): the exam's working set (256 stretches of 16 other worlds: 64 real ticks, then a dream of 32; the final set stays unopened), the life's own world after its end (64 stretches), and 32 long dreams of 200 ticks.

**Mine:** the kind of discrete code (levels of each number; classes without an order, as Dreamer's, and a codebook were the other ways), the two numbers of levels, the dice, the control.

## What I expected

Written in the plan before any life ran. Painting a little worse with 8 levels, clearly worse with 2. Next-frame skill a little under the unrounded code's (a sharp guess pays more in squared error than a blur), by less than .05 with 8 levels; the things held at the first ticks as often. With `mode` the dreamed discs no longer fade (the bright pixels at tick 32 within 5% of the world's) and the food is held at tick 8 more often than AD16's; the paddle's rows have a real frame's count in at least .95 of the court's frames at tick 8. The pace a little under the unrounded code's. The long dream with `mode` serves no ball and makes under 10 where none is served; with dice it serves, and makes stray ones too. 8 levels better than 2 at the next frame, 2 at least as exact in the dream. For the control: about as AB16 and AD16, the small ball perhaps held a little less.

## Results

One seed an arm: a look. Two runs of one seed differ by up to 2 ticks of the ball's horizon, .025 of next-frame skill and .06 of the food held at tick 8 (vm-00122): differences of that size say nothing. (Added 2026-11-29: that yardstick is the token model's. Four of the disc lives on codes were run twice in vm-00136, its section 7: two runs of one life differ by up to .08 of the food held at tick 8, .04 of the poison, .014 of next-frame skill and 52 bright pixels at tick 32. Of this report's disc readings the second runs of QD8 and AD16 bear out the lower next-frame skill of the rounded code (.457 against .541), its lost pace (the poison's way by tick 8 .696 against .799) and its lesser fading (671 bright pixels at tick 32 against 594). The food was held as often and stays so (at tick 8 .348 against .320); the poison was held a little less often and stays so (.311 against .387). The life with 2 levels and the control were not run again, and no court life was.)

### 1. The court: the ball held half as long again, and more

The exam, the dream with `mode`.

| Measure | OB: patches | AB16: codes | QB0: codes, the control | QB8: codes of 8 levels | QB2: codes of 2 levels |
|---|---|---|---|---|---|
| Next frame: skill against copy | .775 | .783 | .773 | .781 | .798 |
| The dream at tick 4: skill against copy | .686 | .776 | .765 | .772 | .806 |
| At tick 8 | .668 | .758 | .777 | .766 | .800 |
| At tick 16 | .608 | .722 | .736 | .723 | .759 |
| At tick 32 | .353 | .526 | .546 | .545 | .599 |
| The dream beats copy and the mean frame for, ticks (of 32) | 23 | 32 | 32 | 32 | 32 |
| The ball held at dreamed tick 4 | .786 | .897 | .893 | .964 | .964 |
| At tick 8 | .582 | .701 | .737 | .845 | .884 |
| At tick 16 | .230 | .409 | .500 | .599 | .698 |
| At tick 32 | .044 | .143 | .175 | .214 | .258 |
| The ball held in most dreams for, ticks | 9 | 12 | 14 | 18 | 22 |
| The paddle held at tick 16 | .766 | .922 | .941 | .934 | .945 |
| At tick 32 | .406 | .574 | .570 | .605 | .727 |
| The ball's way gone by tick 8, share of the true way | .924 | .975 | .987 | .984 | .994 |
| The paddle's way gone by tick 8 | .920 | .964 | .984 | .995 | .997 |
| Valid frames at tick 8 | .723 | .648 | .617 | .820 | .918 |
| At tick 32 | .754 | .621 | .453 | .859 | .918 |
| By zone at tick 8: the paddle's rows have a real frame's count of bright pixels | 1.00 | .863 | .883 | .973 | 1.00 |
| The ball's zone has | .723 | .773 | .695 | .848 | .918 |

- **The rounded code holds the court's ball longer.** In most dreams for 18 ticks with 8 levels and 22 with 2, against 12 with the code not rounded and 9 on patches; at dreamed tick 16 the ball is held in .599 and .698 of the dreams against .409 and .230.
- **Its frames are valid more often than the token model's.** At tick 8 .820 and .918 against .723 on patches and .648 with the code not rounded, and at tick 32 .859 and .918 against .754 and .621. The paddle's rows are right again (.973 and 1.00 against AB16's .863), and the ball's zone has a real frame's count more often than in any model before (.848 and .918; AB16 .773, patches .723).
- **Nothing of what the code bought is lost.** Next-frame skill .781 and .798 against .783; the dream above copy and the mean frame for all 32 ticks; the ball goes .984 and .994 of its true way by tick 8 (AB16 .975, patches .924).
- **Two levels do as well as eight, or better:** 2 levels are behind in no row. The ball's 22 ticks against 18 is more than two runs of one seed differ by; next-frame skill (.798 against .781) is within it; the ball held at tick 16 (.698 against .599), the paddle held at tick 32 (.727 against .605) and valid frames at tick 8 (.918 against .820) are about a tenth apart. (The life with 2 levels also lost its first quarter: section 4.)
- **The control says the gain is the rounding's.** Without the painted frame in its loss the unrounded code holds the ball in most dreams for 14 ticks (AB16 12; at tick 16 in .500 of the dreams against .409) and its frames are valid at tick 8 in .617 of the dreams (AB16 .648) and at tick 32 in .453 (.621): fewer late in the dream. The rounded codes' 18 and 22 ticks and their valid frames are not the changed loss's doing.

On the life's own court after its end the dream's order is the same: the ball held in most dreams for 9, 13, 17 and 18 ticks (patches, codes, 8 levels, 2 levels), valid frames at tick 8 in .609, .766, .797 and .922 (the unrounded code here ahead of patches, on the exam behind). The next frame is the other way round there: next-frame skill .743, .723, .723 and .711, the rounded codes level with the unrounded one and behind the token model's.

![The court: the dreams by dreamed tick](images/dreams_court.png)

![The court: a stretch of the exam, the world and the four dreams](images/strip_court.png)

### 2. The discs: as good a dream as vm-00134's and a cleaner one, a worse next frame

The exam (discs and dots the life has never seen), the dream with `mode`.

| Measure | OD: patches | AD16: codes | QD0: codes, the control | QD8: codes of 8 levels | QD2: codes of 2 levels |
|---|---|---|---|---|---|
| Next frame: skill against copy | .355 | .529 | .526 | .446 | .400 |
| The dream at tick 4: skill against copy | .497 | .595 | .557 | .549 | .549 |
| At tick 8 | .453 | .531 | .474 | .503 | .536 |
| At tick 16 | .247 | .338 | .316 | .324 | .374 |
| The dream beats copy and the mean frame for, ticks | 9 | 10 | 9 | 10 | 11 |
| The food held at dreamed tick 4 | .676 | .695 | .604 | .666 | .639 |
| At tick 8 | .324 | .271 | .186 | .268 | .291 |
| At tick 16 | .084 | .055 | .027 | .051 | .076 |
| The poison held at tick 4 | .734 | .791 | .664 | .727 | .693 |
| At tick 8 | .336 | .396 | .170 | .324 | .320 |
| At tick 16 | .096 | .066 | .027 | .068 | .092 |
| The food's way gone by tick 4, share of the true way | .887 | .870 | .796 | .861 | .853 |
| The poison's way gone by tick 4 | .753 | .813 | .573 | .735 | .658 |
| By tick 8 | .663 | .812 | .576 | .714 | .678 |
| Bright pixels of a dreamed frame at tick 1 (the world: 695) | 709 | 690 | 689 | 705 | 700 |
| At tick 8 | 791 | 658 | 616 | 696 | 701 |
| At tick 16 | 800 | 609 | 517 | 671 | 685 |
| At tick 32 | 802 | 575 | 405 | 634 | 665 |
| Valid frames at tick 8 | .121 | .223 | .145 | .270 | .266 |
| At tick 32 | .102 | .066 | .012 | .105 | .180 |

- **The food is held as often as by vm-00134's code, the poison a little less often; neither more often.** The food at tick 8 in .268 and .291 of the dreams against .271 with the code not rounded and .324 on patches; the poison in .324 and .320 against .396 and .336. At tick 4 both are under the unrounded code's (the food .666 and .639 against .695, the poison .727 and .693 against .791).
- **The next frame pays.** Skill on new discs .446 and .400 against .529 (the token model .355); on the life's own discs .573 and .559 against .623 (the token model .656).
- **The pace falls back toward the token model's.** The poison goes .714 and .678 of its true way by tick 8 against .812 (patches .663).
- **The discs fade less, and more frames are clean.** The bright pixels of a dreamed frame at tick 32: 634 and 665 against 575 (the world 695; the token model's dream grows them to 802). A frame has a real frame's count at tick 32 in .105 and .180 of the dreams against .066.
- **As a picture the dream is level with the unrounded code's from tick 8 on** (skill .503 and .536 against .531).
- **The control changes the reading of this table.** The rounded lives have no painted frame in the predictor's loss, and AD16 has one. Without it the unrounded code (QD0) is as good at the next frame (skill .526) and much worse in the dream: the food held at tick 8 in .186 of the dreams and the poison in .170, the poison's way by tick 8 .576, the bright pixels down to 405 at tick 32. Like for like, then, the rounding holds the discs longer (the food at tick 8 in .268 and .291 against .186), keeps more of the pace and of the stuff, and costs at the next frame. The painted frame in the loss did for AD16 what the rounding does for QD8 and QD2; the two together were not tried.

![The discs: the dreams by dreamed tick](images/dreams_discs.png)

![The discs: a stretch of the exam, the world and the four dreams](images/strip_discs.png)

*One dream of the stretch, made on the CPU. In the disc world a rounded code's dream of a stretch made on another device or in another batch parts from the card's: with 8 levels in seven stretches of eight by the eighth tick, with 2 levels in about half by the eighth and in five to seven of eight by tick 32 (a count of 16 stretches). So the dreams behind the tables are most likely others than these (found by the review of vm-00136, its section 6).*

### 3. The long dreams: balls served, and a world that stays a world

32 free dreams of 200 ticks. The dice are thrown once a cell: between two throws such counts moved by up to 6 balls served and .16 of the share at tick 200 (vm-00125).

| The court | OB: patches, `pair` | AB16: codes | QB0: the control | QB8, `mode` | QB8, dice at .7 | QB8, dice at 1 | QB2, `mode` | QB2, dice at .7 | QB2, dice at 1 | The world itself |
|---|---|---|---|---|---|---|---|---|---|---|
| Balls served in the 32 dreams | 0 | 17 | 36 | 12 | 11 | 10 | 5 | 16 | 12 | 12 |
| Balls that come back elsewhere | 9 | 56 | 48 | 2 | 1 | 2 | 1 | 3 | 3 | 0 |
| A ball in the court at tick 100 | .594 | .656 | .531 | .812 | .969 | .875 | .875 | .906 | .844 | .969 |
| At tick 200 | .469 | .406 | .375 | .844 | .875 | .969 | .625 | .844 | .938 | 1.00 |
| Stray bright pixels a frame | .084 | .385 | .399 | .020 | .022 | .036 | .021 | .036 | .032 | .011 |
| Valid frames at tick 200 | .875 | .219 | .188 | .844 | .719 | .562 | .844 | .875 | .781 | |

- **With `mode` the dream serves; I had expected none.** With 8 levels 12 balls are served in the 32 dreams (the world 12) and 2 come back elsewhere (AB16 56); a ball is in the court at tick 200 in .844 of the dreams (AB16 .406, patches .469); the frames stay clean (.020 stray bright pixels a frame against .385; the world .011) and valid (.844 at tick 200 against .219). With 2 levels and `mode` fewer balls are served (5), and a ball is there at tick 200 in .625 of the dreams.
- **It serves late, and mostly at one place** (a scratch count of the same dreams, `exp_00135/scratch/serves135.py`, of the served balls whose whole wait lies in the dream; its columns were one too low at first: corrected after the review of vm-00136). The world serves after 9 or 10 ticks without a ball, as the ball reader counts them, anywhere across the court (the ball's left edge at columns 5 to 56). The dream with 8 levels serves after 10 to 26 ticks (a median of 14), and 7 of its 11 balls come at columns 22 to 29 (of the world's 11: 1; the 11 are 10 different serves, since the two stretches of a copy share 75 ticks; likewise the table's 12 for the world are 11 different serves). My reading: when the serve is due every number's most probable level is still "no ball", since the column cannot be known; as the wait grows beyond any the life has seen, the chances shift until a ball tips in, at a place the model has settled on. The window of 32 frames is what shows the model that a serve is overdue; the token model's 8 ticks hold no trace of the last ball by then.
- **Dice.** At temperature .7 much the same with 8 levels (11 served, 1 elsewhere, a ball at tick 200 in .875), and a gain with 2 (16 served, .844). At temperature 1 the life with 8 levels serves anywhere across the court (columns 6 to 55) and later (after 19 to 48 ticks); the life with 2 levels serves at columns 12 to 44 and no later than with `mode` (a median of 14 ticks against 16). A ball is in the court at tick 200 in .969 and .938 of the dreams. Stray balls stay few with every decoding (at most 3).
- **AB16's serves, counted the same way:** 8 of its 16 come after 5 ticks or fewer without a ball: a ball that flickers, not a serve.
- **The control's long dream is the unrounded code's again:** 36 balls "served" and 48 elsewhere, a ball in the court at tick 200 in .375 of the dreams, .399 stray bright pixels a frame.

![The court: a long dream, the world and the four dreams at dreamed ticks 8 to 200](images/long_court.png)

| The discs | OD: patches | AD16: codes | QD0: the control | QD8, `mode` | QD2, `mode` | The world itself |
|---|---|---|---|---|---|---|
| Bright pixels of a dreamed frame at tick 32 | 781 | 528 | 404 | 664 | 650 | 694 |
| Bright pixels of a dreamed frame at tick 100 | 814 | 489 | 217 | 576 | 587 | 695 |
| Bright pixels of a dreamed frame at tick 200 | 804 | 898 | 193 | 554 | 562 | 693 |
| Valid frames at tick 100 | .125 | .000 | .000 | .156 | .156 | |
| Valid frames at tick 200 | .125 | .031 | .000 | .031 | .125 | |

- **The unrounded code's long dream falls apart; the rounded codes' stays a clean world that loses things.** AD16's bright pixels fall to 528 at tick 32 and 489 at tick 100 and then grow to 898 at tick 200 (the world 693), and at tick 100 its valid frames are .000 of the 32: in the picture below it is patches and specks from tick 64 on. With 8 and with 2 levels the frames stay clean to tick 200 and the things thin out: 664, 576, 554 bright pixels, and 650, 587, 562: about four fifths of the world's stuff at tick 200. These counts of 32 dreams move by tens with the card that makes the dreams (the same weights scored on the other card: 498 and 593 at tick 200; vm-00136, section 6), so 8 levels against 2 cannot be read from them. The unrounded code's numbers are one run's too: in AD16's second run (vm-00136, section 7) the long dream does not grow back (623, 511 and 464 bright pixels at ticks 32, 100 and 200), and its valid frames at tick 100 are .062. In both runs the rounded code keeps more of the stuff to tick 100 (576 and 588 bright pixels against 489 and 511). In the stretch of the picture the dream with 8 levels ends with poison discs only and the dream with 2 levels with food discs only.
- **The token model's long dream keeps its discs and grows them** (781, 814, 804).
- **Without the painted frame in its loss the unrounded code's long dream fades to almost nothing:** 404, 217 and 193 bright pixels at ticks 32, 100 and 200.

![The discs: a long dream, the world and the four dreams at dreamed ticks 8 to 200](images/long_discs.png)

*One dream of the stretch, made on the CPU (see the note under the picture of section 2); by tick 32 the unrounded code's dream has parted from the card's too in most stretches.*

### 4. In the life: how much of the code moves

The 1,000 ticks before the tick named. The picture is the model's next frame before it learns from it (rms a pixel).

| Life | The picture at 5,000 ticks | 20,000 | 40,000 | 60,000 | Copy | The painting at 60,000 (rms a pixel) | Of the next code's numbers at 60,000: change their level | Most probable level wrong |
|---|---|---|---|---|---|---|---|---|
| AB16 | 8.3 | 5.5 | 5.0 | 4.1 | 9.2 | 0.5 |  |  |
| QB0 | 8.1 | 5.9 | 5.1 | 4.2 | 9.2 | 0.5 |  |  |
| QB8 | 8.0 | 5.5 | 5.0 | 3.8 | 9.2 | 0.3 | .078 | .023 |
| QB2 | 14.3 | 7.9 | 4.8 | 3.4 | 9.2 | 0.3 | .053 | .012 |
| AD16 | 13.1 | 11.4 | 10.8 | 10.2 | 16.7 | 2.5 |  |  |
| QD0 | 13.2 | 11.6 | 11.1 | 10.5 | 16.7 | 2.6 |  |  |
| QD8 | 13.6 | 11.6 | 11.1 | 10.7 | 16.7 | 2.6 | .487 | .354 |
| QD2 | 15.4 | 12.2 | 11.5 | 10.9 | 16.7 | 5.5 | .232 | .140 |

- **In the life the pictures end within a grey level of the unrounded code's:** a little better in the court (3.8 and 3.4 against 4.1), a little worse in the disc world (10.7 and 10.9 against 10.2).
- **Bits can stand still at the start.** In the court life with 2 levels no number of the code changed its level from tick 2,000 to tick 14,000 (the log's rows): every frame had the same code, the hand painted the mean frame (14.2 grey levels a pixel from the real one; the mean frame 14.2), and so did the predictor. Then the code began to move, the picture was under copy by tick 17,000, and the life still ended ahead of the others: it learnt the court in the 45,000 ticks that were left. The other three rounded lives were under copy by tick 3,000 to 4,000.
- **The painting.** 8 levels paint as well as the unrounded code (2.6 against 2.5 grey levels a pixel in the disc world), 2 levels twice as coarsely there (5.5); in the court all are under 1.
- **The court's code is nearly still, the disc world's is busy.** In the court .078 and .053 of the code's numbers change their level from one frame to the next (8 and 2 levels), and the most probable level is wrong for .023 and .012 of them all. In the disc world .487 and .232 change and .354 and .140 are wrong.
- **On the exam's frames** (a scratch count, `exp_00135/scratch/levels135.py`): in the court .707 of the numbers of the 8-level code sit at its two end levels, so the eye uses the levels nearly as bits, and .715 keep one level through a window of 32 frames. In the disc world all 8 levels are used alike and .034 keep theirs. Of the numbers that do change, the predictor names the new level for .642 and .785 in the court and for .344 and .483 in the disc world. Most misses are near ones: with 8 levels in the disc world .418 of the numbers are wrong and .099 by more than one level.
- **A sharp next code costs little as a picture.** Painted, the most probable next code is 12.2 grey levels a pixel from the real next frame and the expected code (the levels weighed by their chances) 12.0; in the court 5.2 and 5.1.

Speed: a life runs at about 34 ticks a second (three together on the RTX 4090, or one on the RTX 3090): 60,000 ticks in half an hour.

## What it says

1. **Where little of the code moves, a discrete code is a clear gain.** In the court the ball is held half as long again and more, the frames are valid more often than the token model's, and the long dream serves about as many balls as the world, makes hardly any stray ones and still holds a ball at tick 200 in five dreams of six (8 levels). Next-frame skill and the pace are kept, and the control shows the gain is the rounding's.
2. **Where much of it moves, it dreams as well as vm-00134's code and more cleanly, and pays at the next frame.** In the disc world the dreamed frames stay clean and the long dream stays a world; the food is held as often as by AD16 and the poison a little less often, the next frame is worse and the pace falls back toward the token model's.
3. **Why the two worlds differ** (my reading, from the counts of section 4). A rounded code is easy to foresee where it is still. The court's ball and paddle are small on a still background: a few numbers in a hundred move at a frame, and the eye sets them nearly as bits. A disc's edge slides through a cell at every tick and its numbers cross their levels one after another; which crosses next depends on where a number sits between two levels, and that is what the rounding takes out of the predictor's input.
4. **The most probable level can serve.** A serve whose place cannot be known still comes in the dream, late and mostly at one place; I had it as impossible without dice. The long window may be what does it, not the code: the token model was never tried with 32 ticks.
5. **Bits are enough for the exam's dream.** Two levels do as well as eight on the court's exam and in the disc world's dream. In the court's long dream with `mode` they serve fewer balls (5 against 12) and keep a ball at tick 200 less often (.625 against .844); with dice at .7 they are level. They paint the discs twice as coarsely.
6. **The painted frame in the predictor's loss was holding vm-00134's discs** (the control). Without it the unrounded code is as good at the next frame, and in the dream its discs fade fast, the food is held two thirds as often at tick 8 and the poison less than half as often; in the court next-frame skill changes little (.773 against .783), the ball is held a little longer (14 ticks against 12; at tick 16 in .500 of the dreams against .409), and fewer frames are valid late in the dream (.453 against .621 at tick 32). The rounded code does without that term and still holds the discs: the food as often as AD16, the poison a little less often. Whether the rounding and the painted frame add up is the first thing to try next.

**My expectations against the results.** Right: the painting (as good with 8 levels, coarser with 2, in the disc world); the paddle's rows right again (.973 and 1.00); the pace under the unrounded code's in the disc world; with `mode` few stray balls (2 and 1); dice serve; 2 levels at least as exact in the dream. Wrong: `mode` serves (I had no ball); next-frame skill falls by more than .05 on new discs (.446 and .400 against .529) and not at all in the court; the food is not held more often at tick 8; the dreamed discs still fade with 8 levels (634 of the world's 695 bright pixels at tick 32, where I had within 5%; 665 with 2 levels is within it, and so is the 671 of the 8-level life's second run in vm-00136: this verdict is one run's); 8 levels are not better than 2 at the court's next frame. Partly right: the things held at the first ticks as often (with 8 levels at ticks 1 and 2: the food .980 and .912 against .982 and .904; a little under at tick 4; with 2 levels less often at ticks 1 to 4; in the court more often: the ball at tick 4 .964 against .897). For the control I had "about as AB16 and AD16": about right in the court (the next frame as AB16's, the ball held a little longer, fewer valid frames late in the dream), wrong in the disc world, where the painted frame in the loss turns out to hold the discs.

**Limits.** One seed an arm. The dice were thrown once. The court life with 2 levels lost its first quarter to a code that stood still, so 8 levels against 2 is not a like-for-like 60,000 ticks. The levels of a number were tried; classes without an order (Dreamer's) and a codebook were not. As in vm-00134 the budget is not the token model's (about twice the parameters, a window of 32 frames against 8), the body's values are not predicted, a CNN is made for images, and nothing acts.

## Next (for the owner's word)

1. **The painted frame back in the rounded code's loss.** The rounding and the painted frame each hold the disc world's dream; together they were not tried. The hand can paint the expected next code (the levels weighed by their chances) and pass its error to the predictor. One life in the disc world.
2. **A code that moves less.** Dreamer's eye is taught by its predictor too: the code is pulled a little toward what can be foreseen, so that it changes only where the world does. Ours is taught by painting alone, and in the disc world half of it changes at every frame. A weak pull of that kind on the rounded code, with the painting error still the main teacher (vm-00002's collapse is the thing to watch), in the disc world.
3. **Classes without an order** (Dreamer's kind of code): a number that slides across its levels is where the busy code comes from; a pick among classes has no slide.
4. **An equal budget** (open since vm-00134): the token model with a window of 32 ticks, or this model with 8. It would also say whether the long window is what serves the ball.
5. **A rounded code in the universal model.**

## New code

- `latent_wm.py`: `--levels L` (the rounded code: `Eye`, `to_level`, `of_level`; the predictor's chances and `stay`; `Model.pick`, `next_codes(decode=)`, `dream(decode=, gen=)`; the life's `miss` and `move`), `Latent(decode=, dice=)`, `score --decode draw0.7 --dice N --out DIR`, `long` (the long dreams' table), `beside` with the valid frames by zone and the bright pixels, `RUN@draw0.7` and `RUN=FOLDER` in `beside`, `long` and `figure`, `strip` with several lives, `--ticks` and `--copies`.
- `wm_video.py`: `RUN@draw0.7` for a life on rounded codes.
- `tests/test_latent_wm.py` (17, 10 of them new).

## Checks

- The whole dev suite: 2,265 passed, 34 skipped.
- The lives' files: 84 checks on the six lives' files (`exp_00135/scratch/vm135_check.py`), none failed.
- The unrounded path is unchanged: three checkpoints of vm-00134 dream the same frames and give the same three losses under the new code as under the old.
- Before the lives (`tests/test_latent_wm.py`): a rounded code lies on its levels and passes the painting error's gradient as if it were not rounded; no later frame reaches an earlier prediction; at birth the most probable next code is the present one; the eye takes nothing of the predictor's error; a dream with `mode` is the same twice and lies on the levels, and the same dice give the same dream.
- Two independent reviews, run with vm-00136 (of the model's code and the two scratch counts; of this report against its files: every number matched, several summing-up sentences said more than the numbers), found nothing wrong in what learns from what and several things in this report, all mended here: the served balls' columns were one too low and one of the world's serves was counted twice (section 3); the disc pictures show one dream of many, made on the CPU (the notes under them); the run-to-run yardstick was the token model's (the note that opens Results, with what the second runs of vm-00136 bear out); and the sentences about what is held, about 2 levels against 8, the control in the court and the long dreams were made to say what the numbers do.

## Reproduce

```bash
make runs CARD=1 ARMS="QB8 QD8 QB2"; make runs CARD=0 ARMS="QD2"; make runs CARD=1 ARMS="QB0 QD0"
make score CARD=1; make base CARD=1; make table; make images; make video
```

Videos (not in the repository): `exp_00135/videos/levels_court.mp4`, `levels_discs.mp4` (four stretches of the exam: the world, the dream on patches, on codes, on codes of 8 and of 2 levels).
