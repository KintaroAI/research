# vm-00148: The Movement Code in the Worlds at Full Speed, the Discs and the Court

**Date:** 2026-12-09
**Status:** Complete (2026-12-09; 18 lives, seed 1 in two runs an arm and seed 2 in one: a look, not a measurement); read independently and rewritten after that reading.
**Source:** `exp/vm-00148` (code: `visual-motor-agent/dev/`; the lives ran `dev/latent_wm.py` as the tag holds it, see Reproduction)
**Outputs:** `~/data/research/visual-motor-agent/exp_00148/`
**Task plan:** [`../tasks/00161-movement-code-full-speed.md`](../tasks/00161-movement-code-full-speed.md)

## Goal

The owner (2026-12-09), after vm-00147's report: "lets do #1 and I suggest for now we return back 10 60k and full speed world - lets rerun experiment on that + using breakout world as well."

vm-00147 gave the transformer on rounded frame codes a second bottleneck, a movement code, and tried it in the disc world slowed 4 times for 240,000 ticks. Its rule read "no difference" on a number that sat at the floor; beside the rule the movement code held a dreamed food disc for about half a dreamed tick to a good tick longer; the largest effect in its files was the decoding's; and no life told movement from eight more numbers a cell.

This experiment asks the same question at the scale the earlier code experiments ran at (vm-00134 to vm-00138): the worlds at full speed, lives of 60,000 ticks, the disc world and the Breakout court played by a script. **Does the movement code make the dream hold the world's moving things longer, with either decoding and on both seeds, and is a gain the movement's or the wider token's?**

Three things are done differently from vm-00147, each because of what its independent reading found:

1. **A number that is not at the floor.** Before the rule was set, older baselines were scored (vm-00135's lives and vm-00136's second run) to see that the rule's number sits inside its range in both worlds.
2. **Both decodings, named beforehand.** Every reading is made with every number of a dreamed code at its most probable level and with dice, and a world's verdict needs both.
3. **A control of the same width (mine).** A life whose frame code is as wide as the movement lives' token and has no movement eye.

## In short

Eighteen lives of 60,000 ticks: the baseline (Q), the movement code (M) and a control with a code as wide and no movement eye (W), in the disc world and in the court, seed 1 in two runs an arm and seed 2 in one. A look, not a measurement. A triple of numbers is seed 1, seed 1 again, seed 2.

- **The disc world, by the rule set before any life: "the movement code helps", with both decodings; the result rests on seed 1.** The exam's new food discs are held at dreamed tick 8 in .397, .354 and .343 of the cases with the movement code against .272, .276 and .294 without (every number of a dreamed code at its most probable level; the yardstick .043: seed 1 +.101, seed 2 +.049), and in .377, .335 and .322 against .248, .274 and .273 with dice (the yardstick .042: +.095 and +.049).
- **Seed 1 is firm, seed 2 is a near tie with the yardstick** (found by the report's independent reader; counted again with a second throw of the dice and two more exams). On seed 1 both movement runs are above both baseline runs at every checkpoint of the second half, and the lead is over the yardstick in each of 9 readings (+.071 to +.101). On seed 2 the lead is over the yardstick by less than .01; with a second throw of the dice the rule reads "no difference read" (+.041 against .051), which under the plan's demand of both decodings would have made the world's verdict "no difference read"; of 9 single readings (four exams, two decodings, the second throw) the rule reads "help" in 6. Seed 2's lead is above zero in every reading (+.031 to +.049; +.041 over four exams) and is one run against one run: a lead, not settled.
- **The control: by the rule "not told apart".** At dreamed tick 8 the gain is the movement eye's on seed 1: both runs with the code 72 wide are level with the baseline (.277 and .285) and the movement lives are above them by +.094. On seed 2 the wider code lies between the other two (.321), every difference inside the yardstick. **At the next frame the gain is the movement eye's on both seeds** (the reader's find): next-frame skill on new discs is +.032 and +.027 above the wider code's at every checkpoint, and the wider code gives none of it (−.001 and −.008 against the baseline).
- **What the gain is** (read beside the rule): a food disc held for half a dreamed tick to a tick longer (+1.05 and +0.51 of the first 16 dreamed ticks), more of its pace kept, and a better next frame of new discs (skill +.032 and +.019), which I had not expected. The heading is no finer at equal pace. Read by a rule that does not forgive a repainted disc the gain is the same.
- **Where seed 2's gain lies** (a split found afterwards by the reader): on the exam's food discs under 10 px (+.061, where seed 1 has +.092). The discs of 10 px and more no life of seed 2 holds in more than about a fifth of the cases, with or without the movement code (+.005); its own discs are 8.8 and 8.9 px.
- **The court: "no difference read".** The exam's balls are held at dreamed tick 16 in .543, .507 and .547 of the cases with the movement code against .507, .509 and .567 without (seed 1 +.017, seed 2 −.021; with dice +.020 and −.052). No other number of the court moves on both seeds; over 9 readings seed 2's movement life is below its baseline by more than the yardstick in 6.
- **The movement code is alive in both worlds, and the transformer leans on it in both.** The pass mark set beforehand is met in all six movement lives. With every movement number at its usual level the disc dream slows to a quarter to a third of its pace and holds no disc at dreamed tick 8 (.016, .013 and .017 of the cases), and the court's ball is held at dreamed tick 16 in .136, .081 and .171 of the cases. My first report said that the court's code tells nearly the whole present frame; that was wrong (the reader's find): given another moment's earlier picture, the second hand paints that picture's paddle on seed 1 (.973 and .965 of the cases) and loses the ball, and on seed 2 the code carries the paddle's place (.734) and not the ball's.
- **How far it gets:** with the movement code the food is held in most dreams for 6.00, 5.67 and 5.33 whole ticks against 4.67, 5.17 and 5.00, where a ruler through the last two frames holds it for 10 and vm-00138's loss on dreamed ticks held it for 9.
- **My expectations:** I had given "help" in the disc world one chance in five and "no difference" three in five; the court, the control and the pass mark came out as I expected; the dream with the movement numbers at their usual level slows to a quarter to a third of its pace, where I had expected it to stand still.
- **Checked:** every table counted again from the files by a second script (3,469 checks over 41 tables, none failed). The report's independent reading: an independent reader found the rule applied as written and every table right, and found seed 2 a near tie, the next frame's gain separated by the control on both seeds, my reading of the court's movement code wrong, where seed 2's gain lies, and a number of sentences too strong. Each was counted again, with the project's scoring or with code of my own, and the report rewritten (section 10); the rewritten parts were not read again.

## What was run

**The model** is vm-00147's, unchanged (`dev/latent_wm.py` at the tag `exp/vm-00147`, plus one setting on the command line, below): a CNN (the eye) takes a 64 x 64 frame to a code of 4 x 4 cells with 64 numbers each, every number rounded to one of 8 levels; a mirrored CNN (the hand) paints a code back; a causal transformer over the codes of the last 32 frames, a token a cell, predicts the chances of every number's levels in the next frame's code and never sees a pixel. The dream goes on from the transformer's own predicted codes.

**The movement code** (`--move 8 --move_gap 1`): a second eye is given the frame one tick before and the frame itself and gives 8 more numbers a cell, rounded to the same 8 levels. A token then holds both kinds (72 numbers), the transformer predicts both and the dream feeds both back; a dreamed frame is painted from the 64 appearance numbers alone. What teaches the movement eye is a second hand, which paints the present frame from the earlier frame's appearance code and the present movement code, and a penalty that holds each movement number at a mean of 0 and a spread of 1 over a batch. It is the form vm-00147's lives ran with.

**The gap of one tick is my choice.** In vm-00147 the movement eye saw two frames 4 ticks apart in a world slowed 4 times, between which a food disc moves 1.5 px. At full speed that is one tick. A longer gap at full speed was not run.

**The control (mine): `--code 72`.** The same model with a frame code 72 numbers a cell wide and no movement eye: a token as wide as the movement lives' with nothing that is told to carry movement. vm-00147 had no such life, and its report could not tell movement from eight more numbers a cell.

| Arm | What | Options beside `--tokens 16 --levels 8` | The discs | The court | Parameters |
|---|---|---|---|---|---|
| Q | the rounded code alone (vm-00135's QD8 and QB8): the baseline | none | QD | QB | 4,201,154 |
| M | with the movement code | `--move 8 --move_gap 1` | MD | MB | 5,614,283 |
| W | the control: a code 72 wide, no movement eye | `--code 72` | WD | WB | 4,219,146 |

**The worlds** are the two watched worlds at full speed, as they stand in `configs/W1_discs.json` and `configs/W1_breakout.json`: the disc world (two food discs at 1.5 px a tick, two poison discs at .75 px a tick, 8 dots) and the Breakout court played by a script (a ball 2 px wide at 1.5 px a tick, a paddle). The models only watch.

**The lives:** each arm in each world on seed 1 in two runs (the second run's name begins with Y) and on seed 2 in one: 18 lives of 60,000 ticks, a checkpoint every 5,000 ticks (`life --save_every 5000`: the one new line of code, on the command line only). Twelve lives ran on the RTX 4090 and the six of seed 2 on the RTX 3090, all at once.

**The exam** is the project's (`wm_measures.py` through `latent_wm.py score`): discs and courts the lives have never seen, 64 real ticks shown (the code model keeps the last 31 frames, and one more for the movement eye in the movement lives), then 32 dreamed ticks held against the world's own continuation. Every checkpoint was scored with every number of a dreamed code at its most probable level (`mode`, the decoding of vm-00135 and of vm-00147's rule), and the six checkpoints of the second half of each life (35,000 to 60,000 ticks) with dice as well (`--decode draw`, every number's level drawn by its predicted chances, one throw). All scores were made on one card, the RTX 3090 (a rounded code's dream differs a little with the card, vm-00136).

**Added after the lives, on their checkpoints (no life was run for any of it):**

- before the report's independent reading, and after the plan's verdicts were known (mine): the six checkpoints of the second half of every life on an exam of other discs and courts (the spare seed 3001), both decodings;
- after the independent reading, to count its findings again with the project's scoring and with code of my own: a second throw of the dice on the working exam; two more exams (the spare seeds 3002 and 3003), both decodings; the disc lives' dreams read by vm-00145's centre rule and for the painted size of a disc (`own148.py`); the second hand given another moment's earlier picture (`swap148.py`); three more forms of the exam with the movement numbers changed (`ablate148.py last`, `butlast`, `hist`).

The exam's final set (seed 2001) was not opened.

**A triple of numbers in this report** is always seed 1, seed 1 again, seed 2.

## Results

All numbers are on the exam (discs and courts no life has seen), means over the six checkpoints of the second half of a life (35,000 to 60,000 ticks) unless a table says otherwise. A triple is seed 1, seed 1 again, seed 2. "The yardstick" is the plan's: what two runs of seed 1 of one arm differ by, the larger of the arms compared, and for the rule's number not less than .03.

![The rule's number by the lives' ticks](images/lives.png)

*The rule's number at every scored checkpoint: the share of the exam's new food discs held at dreamed tick 8 (above) and of its balls held at dreamed tick 16 (below). Lines: the dream with every number at its most probable level; open marks: the same checkpoint dreamed with dice.*

### 1. Before the rule: its numbers are not at a floor, and the baseline repeats

vm-00147's rule was set on a number that turned out to sit at the floor. So before this rule was set, three older lives of the baseline were scored at 40,000, 50,000 and 60,000 ticks (on the RTX 4090; `exp_00148/floor/`):

<!-- gen:floor -->
| At 40k, 50k and 60k ticks | The life | The last frame held still | A ruler through the last two frames as seen | Through the last 8 frames as seen | A straight line through the last two true places |
|---|---|---|---|---|---|
| The discs: the food held at dreamed tick 8, vm-00135's QD8 | .209, .273, .268 | .008 | .635 | .391 | .641 |
| The discs: the same, its second run (vm-00136's YQD8) | .230, .256, .348 | .008 | .635 | .391 | .641 |
| The court: the ball held at dreamed tick 16, vm-00135's QB8 | .560, .552, .599 | .000 | .088 | .292 | .498 |

Both numbers are well inside their range. A disc life is far above a frame held still and far under a ruler through the last two frames. A court life is far above a frame held still and far under 1; it is above every ruler through the frames as seen and at about the level of a straight line through the ball's last two true places, which knows the ball's place to a fraction of a pixel where the court's frames show whole pixels.

(The plan's sentence about this check calls .641 and .498 "a ruler through the last two frames". They are the line through the true places; the ruler through the frames as seen has .635 and .088. The check's point, that neither number sits at a floor or a ceiling, is not touched.)

This experiment's baseline lives are those older lives run again. Scored on the same card as everything else here (the RTX 3090; `exp_00148/floor3090/`), the old and the new stand together:

<!-- gen:old -->
| Mean over 40k, 50k and 60k ticks | This experiment's Q, two runs of seed 1 | The older lives (vm-00135's and, for the discs, vm-00136's second run) |
|---|---|---|
| The discs, the food held at dreamed tick 8 | .270, .288 | .255, .273 |
| The discs, the food: dreamed ticks held of the first 16 | 5.83, 6.16 | 5.74, 5.84 |
| The discs, next frame: skill against copy | .469, .472 | .451, .460 |
| The court, the ball held at dreamed tick 16 | .538, .511 | .560 |
| The court, the ball: dreamed ticks held of the 32 | 18.20, 17.28 | 18.32 |
| The court, next frame: skill against copy | .762, .771 | .775 |

### 2. The disc world, by the rule set before any life: "the movement code helps" by the letter; seed 1 carries it, seed 2 is a near tie

<!-- gen:rule D -->
| The dream takes | Without the movement code (Q) | With it (M) | Two runs of seed 1 differ by | The yardstick | M less Q, seed 1 (means of two runs) | M less Q, seed 2 | Reads |
|---|---|---|---|---|---|---|---|
| The most probable level | .272, .276, .294 | .397, .354, .343 | .004 (Q), .043 (M) | .043 | +.101, above by more than the yardstick | +.049, above by more than the yardstick | "help" |
| Dice | .248, .274, .273 | .377, .335, .322 | .026 (Q), .042 (M) | .042 | +.095, above by more than the yardstick | +.049, above by more than the yardstick | "help" |

With every number at its most probable level the movement lives hold the food at dreamed tick 8 in .397, .354 and .343 of the cases against .272, .276 and .294 without the movement code; with dice in .377, .335 and .322 against .248, .274 and .273. Both seeds are above the yardstick with both decodings, so by the plan, with the files the plan named, **the verdict for the disc world is "the movement code helps"**.

**The two seeds do not say it equally firmly** (the independent reader's first finding, counted again in section 7, which puts the rule to every other reading at hand: a second throw of the dice, three exams of other discs, another reader of a disc's place, one checkpoint left out). The same number checkpoint by checkpoint, an arm less another; the ± is the scatter of the six checkpoints of these lives, and says nothing of what another run would give:

With the most probable level:

<!-- gen:paired D mode -->
| Arms | Seed | Mean over the six checkpoints ± their scatter (not what another run would give) | Checkpoints above zero | 35k to 45k ticks | 50k to 60k ticks | At 60k ticks |
|---|---|---|---|---|---|---|
| M less Q | 1 (the means of two runs) | +.101 ± .007 | 6 of 6 | +.090 | +.113 | +.106 |
| M less Q | 2 | +.049 ± .014 | 6 of 6 | +.078 | +.020 | +.008 |
| M less W | 1 (the means of two runs) | +.094 ± .006 | 6 of 6 | +.098 | +.090 | +.077 |
| M less W | 2 | +.022 ± .013 | 4 of 6 | +.040 | +.004 | +.045 |
| W less Q | 1 (the means of two runs) | +.007 ± .007 | 3 of 6 | −.008 | +.023 | +.029 |
| W less Q | 2 | +.027 ± .014 | 5 of 6 | +.038 | +.016 | −.037 |

With dice:

<!-- gen:paired D dice -->
| Arms | Seed | Mean over the six checkpoints ± their scatter (not what another run would give) | Checkpoints above zero | 35k to 45k ticks | 50k to 60k ticks | At 60k ticks |
|---|---|---|---|---|---|---|
| M less Q | 1 (the means of two runs) | +.095 ± .005 | 6 of 6 | +.090 | +.100 | +.096 |
| M less Q | 2 | +.049 ± .011 | 6 of 6 | +.068 | +.029 | +.023 |
| M less W | 1 (the means of two runs) | +.091 ± .006 | 6 of 6 | +.099 | +.083 | +.068 |
| M less W | 2 | +.022 ± .010 | 5 of 6 | +.033 | +.010 | +.027 |
| W less Q | 1 (the means of two runs) | +.004 ± .009 | 4 of 6 | −.009 | +.017 | +.027 |
| W less Q | 2 | +.027 ± .007 | 5 of 6 | +.035 | +.019 | −.004 |

- **Seed 1 is firm.** Both runs with the movement code are above both runs without it at every checkpoint of the second half, with both decodings, by about a tenth of the cases, and the lead does not shrink (+.101 over the second half with the most probable level). Run by run (each movement run less each baseline run) it is +.078 to +.125, and it is over the yardstick in each of the 9 readings of section 7 (+.071 to +.101).
- **Seed 2 is a near tie with the yardstick.** Its +.049 is above the yardstick of .043 by less than .01 (with dice +.049 against .042). With a second throw of the dice the rule reads "no difference read" (+.041 against a yardstick of .051), and the plan asks for both decodings; with the most probable level it reads "no difference read" as soon as the checkpoint at 35,000, 40,000 or 45,000 ticks is left out. The lead itself is above zero in every reading (+.031 to +.049; +.041 over four exams), and it is one run against one run, where two runs of one arm of seed 1 differ in this number by up to .043 on the working exam and by .020 and .039 (Q, M) over four exams: a lead, not settled.
- **Whether seed 2's lead shrinks cannot be read.** On the working exam the movement life is above the baseline at all six checkpoints but by less and less (+.078 over 35,000 to 45,000 ticks, +.020 over 50,000 to 60,000); on the first of the other exams it does not shrink (+.039, then +.057); over the four exams together it goes from +.049 to +.032. One run a life cannot tell a lead that is closing from the swing of single checkpoints, and a life of 60,000 ticks is still rising in every arm.

The number at every checkpoint (the most probable level):

<!-- gen:series D -->
| Ticks of the life | Q | M | W |
|---|---|---|---|
| 5,000 | .016, .029, .066 | .027, .027, .041 | .029, .020, .072 |
| 10,000 | .025, .047, .121 | .057, .041, .115 | .055, .035, .123 |
| 15,000 | .053, .080, .201 | .135, .111, .186 | .082, .062, .184 |
| 20,000 | .107, .127, .188 | .188, .172, .240 | .141, .145, .205 |
| 25,000 | .137, .150, .215 | .240, .213, .268 | .166, .145, .266 |
| 30,000 | .156, .211, .221 | .311, .279, .297 | .178, .217, .230 |
| 35,000 | .215, .229, .248 | .332, .295, .334 | .209, .213, .271 |
| 40,000 | .252, .242, .283 | .340, .336, .344 | .244, .240, .312 |
| 45,000 | .295, .281, .254 | .377, .373, .342 | .279, .281, .316 |
| 50,000 | .252, .281, .307 | .389, .344, .324 | .287, .293, .342 |
| 55,000 | .311, .281, .320 | .459, .398, .354 | .293, .330, .369 |
| 60,000 | .307, .340, .354 | .484, .375, .361 | .350, .355, .316 |

On seed 1 the movement lives hold at 35,000 to 40,000 ticks what the baseline holds at 60,000 (.313 and .338 by the means of two runs against .323): they are about 20,000 ticks ahead, read from single checkpoints. On seed 2 the movement life is ahead by .05 to .09 from 20,000 to 45,000 ticks and by .01 to .03 after (.361 against .354 at 60,000).

### 3. The control in the disc world: at dreamed tick 8 the gain is the movement eye's on seed 1 and not told from a wider code on seed 2; at the next frame it is the movement eye's on both

<!-- gen:control D -->
| The dream takes | The code 72 wide (W) | Its two runs of seed 1 differ by | M less W: seed 1, seed 2 | W less Q: seed 1, seed 2 |
|---|---|---|---|---|
| The most probable level | .277, .285, .321 | .008 | +.094 and +.022 (yardstick .043): "no difference read" | +.007 and +.027 (yardstick .030): "no difference read" |
| Dice | .252, .279, .300 | .027 | +.091 and +.022 (yardstick .042): "no difference read" | +.004 and +.027 (yardstick .030): "no difference read" |

By the plan's rule the control reads "not told apart" with the most probable level and "not told apart" with dice: the movement lives are above the lives with the wider code by more than the yardstick on seed 1 and not on seed 2.

- **Seed 1:** both runs with the code 72 wide are level with the baseline (W less Q +.007, the yardstick .030) and the movement lives are above them by +.094 (with dice +.091), at every checkpoint. On this seed eight more numbers a cell give nothing, and the gain is the movement eye's. It is so in each of the 9 readings of section 7 (M less W +.064 to +.094, over the yardstick in 9 of the 9).
- **Seed 2:** the three lives lie within .05 of each other, the wider code between the two others (.294, .321 and .343 for Q, W and M). The wider code's lead over the baseline and the movement code's lead over the wider code are both inside the yardstick; with one run a life nothing more can be said. At dreamed tick 8 seed 2's gain may be the wider token's in good part (over the four exams M less W is +.024 and W less Q +.017).

A wider code by itself reads "no difference" against the baseline by the same rule, with both decodings.

**At the next frame the control separates on both seeds** (the independent reader's find, counted again here). Next-frame skill on the exam's new discs, that is, the first dreamed frame against copying the last real one:

<!-- gen:nextf D -->
| Next-frame skill, 35k to 60k ticks | Q | M | W | M less Q: seed 1, seed 2 | M less W: seed 1, seed 2 | W less Q: seed 1, seed 2 | Two runs differ by at most |
|---|---|---|---|---|---|---|---|
| The whole frame, the working exam, the most probable level | .470, .473, .381 | .510, .497, .401 | .471, .471, .373 | +.032, +.019 | +.032, +.027 | −.001, −.008 | .013 |
| The whole frame, the working exam, dice | .451, .456, .366 | .485, .478, .384 | .455, .452, .357 | +.028, +.018 | +.028, +.027 | −.000, −.009 | .007 |
| The whole frame, the four exams, the most probable level | .481, .490, .358 | .522, .512, .381 | .486, .486, .345 | +.031, +.023 | +.030, +.036 | +.001, −.013 | .010 |
| The whole frame, the four exams, dice | .461, .468, .340 | .497, .490, .361 | .465, .466, .323 | +.029, +.021 | +.028, +.038 | +.001, −.017 | .007 |
| Inside the food discs' pixels, the working exam | .749, .763, .575 | .798, .794, .615 | .757, .756, .570 | +.040, +.040 | +.040, +.046 | +.000, −.005 | .014 |
| Inside the food discs' pixels, the four exams | .758, .772, .526 | .807, .802, .566 | .767, .767, .508 | +.039, +.040 | +.037, +.058 | +.002, −.018 | .013 |
| Inside the poison discs' pixels, the working exam | .481, .467, .488 | .495, .484, .491 | .479, .465, .480 | +.016, +.003 | +.018, +.011 | −.003, −.008 | .014 |
| Inside the poison discs' pixels, the four exams | .482, .476, .489 | .499, .493, .490 | .486, .477, .481 | +.017, +.001 | +.015, +.009 | +.003, −.008 | .009 |
| The life's own next tick (its log, the last 10,000 ticks) | .600, .605, .631 | .629, .621, .642 | .600, .600, .628 | +.022, +.011 | +.025, +.014 | −.003, −.003 | .008 |

Checkpoint by checkpoint (the working exam, the most probable level):

<!-- gen:paired D mode next -->
| Arms | Seed | Mean over the six checkpoints ± their scatter (not what another run would give) | Checkpoints above zero | 35k to 45k ticks | 50k to 60k ticks | At 60k ticks |
|---|---|---|---|---|---|---|
| M less Q | 1 (the means of two runs) | +.032 ± .001 | 6 of 6 | +.031 | +.032 | +.032 |
| M less Q | 2 | +.019 ± .002 | 6 of 6 | +.016 | +.022 | +.025 |
| M less W | 1 (the means of two runs) | +.032 ± .003 | 6 of 6 | +.030 | +.034 | +.025 |
| M less W | 2 | +.027 ± .003 | 6 of 6 | +.020 | +.034 | +.037 |
| W less Q | 1 (the means of two runs) | −.001 ± .002 | 2 of 6 | +.001 | −.002 | +.007 |
| W less Q | 2 | −.008 ± .002 | 1 of 6 | −.004 | −.012 | −.012 |

The movement lives are above the baseline and above the lives with the wider code on both seeds, at every checkpoint of the second half, with both decodings, on the working exam and over the four exams (M less W +.032 and +.027 on the working exam; two runs of one arm differ by at most .013). The wider code is level with the baseline on seed 1 and a little under it on seed 2 (−.001 and −.008). The gain lies in the things that move fast: inside the food discs' pixels M less W is +.040 and +.046, inside the poison discs' +.018 and +.011. The lives' own next tick says the same (+.025 and +.014). So one tick ahead the gain is the movement eye's on both seeds: the one result the control separates on both. On seed 2 it fades as the dream is rolled on (the food held, M less W: +.045 at dreamed tick 4, +.022 at tick 8, +.004 at tick 16), and by dreamed tick 8 it is no longer told from the wider code.

**What the control holds equal, and what it does not** (the reader's point):

| | Q | M | W |
|---|---|---|---|
| Numbers a cell, and what teaches them | 64, the painting error | the same 64; 8 more from a second eye given two frames (691,688 parameters), taught by the second hand's painting error and the penalty | 72, all by the painting error |
| A dreamed frame is painted from | the 64 | the 64 appearance numbers | all 72 |
| The predictor's parameters | 2,790,081 | 2,803,969 | 2,803,969 |
| The dream feeds back, a cell | 64 predicted numbers | 72 | 72 |
| Real frames used at the exam | the last 31 | the last 32 (one more, for the movement eye) | the last 31 |
| Parameters at work in a dream | 4,201,154 | 4,906,730 | 4,219,146 |

W shows that eight more numbers from the same eye, taught the same way, give nothing on seed 1 at dreamed tick 8 and nothing at the next frame on either seed. It does not tell movement from a second eye with a teacher of its own: the control vm-00147's reader named (the movement eye given the same frame twice) was not run. "The movement eye's" is what this control carries, "the movement's" a little more than it carries.

### 4. What the gain is in the disc world (read beside the rule; no rule was set for these)

The numbers the plan named beforehand. The last column is a plain count, not a verdict: are both seeds' differences larger than what two runs of seed 1 differ by in that number.

With the most probable level:

<!-- gen:beside D mode -->
| Mean over 35k to 60k ticks | Q | M | W | M less Q: seed 1, seed 2 | Two runs differ by: Q, M | Both seeds over what two runs differ by |
|---|---|---|---|---|---|---|
| The food held at dreamed tick 8 | .272, .276, .294 | .397, .354, .343 | .277, .285, .321 | +.101, +.049 | .004, .043 | yes, better |
| The food: dreamed ticks held of the first 16 | 5.82, 6.07, 6.13 | 7.19, 6.81, 6.65 | 5.89, 6.08, 6.30 | +1.05, +0.51 | 0.25, 0.38 | yes, better |
| The food held in most dreams for, whole ticks | 4.67, 5.17, 5.00 | 6.00, 5.67, 5.33 | 4.67, 5.00, 5.00 | +0.92, +0.33 | 0.50, 0.33 | no |
| The food not found at all at dreamed tick 8 | .058, .045, .024 | .025, .032, .018 | .052, .046, .022 | −.023, −.006 | .013, .007 | no |
| The food: share of the true way gone by dreamed tick 8 | .846, .864, .901 | .900, .897, .929 | .853, .853, .914 | +.043, +.027 | .018, .004 | yes, better |
| The food: off its heading by, px a tick | .324, .309, .361 | .266, .282, .348 | .331, .324, .365 | −.042, −.013 | .015, .016 | no |
| The food: to the side at the first dreamed tick, px | .308, .305, .356 | .259, .279, .348 | .313, .297, .380 | −.037, −.008 | .003, .020 | no |
| The poison held at dreamed tick 8 | .296, .305, .340 | .382, .339, .382 | .325, .306, .353 | +.061, +.042 | .009, .043 | no |
| The poison: dreamed ticks held of the first 16 | 6.19, 6.29, 6.70 | 7.16, 6.61, 7.17 | 6.53, 6.31, 6.77 | +0.64, +0.47 | 0.10, 0.55 | no |
| The poison: share of the true way gone by dreamed tick 8 | .688, .681, .715 | .727, .689, .740 | .685, .690, .724 | +.024, +.025 | .008, .038 | no |
| Next frame: skill against copy | .470, .473, .381 | .510, .497, .401 | .471, .471, .373 | +.032, +.019 | .003, .013 | yes, better |
| The frame at dreamed tick 8: skill against copy | .508, .522, .522 | .600, .569, .547 | .518, .530, .528 | +.069, +.024 | .014, .031 | no |

With dice:

<!-- gen:beside D dice -->
| Mean over 35k to 60k ticks | Q | M | W | M less Q: seed 1, seed 2 | Two runs differ by: Q, M | Both seeds over what two runs differ by |
|---|---|---|---|---|---|---|
| The food held at dreamed tick 8 | .248, .274, .273 | .377, .335, .322 | .252, .279, .300 | +.095, +.049 | .026, .042 | yes, better |
| The food: dreamed ticks held of the first 16 | 5.60, 5.93, 5.95 | 7.01, 6.65, 6.39 | 5.67, 5.95, 6.12 | +1.06, +0.44 | 0.33, 0.36 | yes, better |
| The food held in most dreams for, whole ticks | 4.50, 4.67, 4.50 | 6.00, 5.67, 5.17 | 4.67, 4.83, 5.00 | +1.25, +0.67 | 0.17, 0.33 | yes, better |
| The food not found at all at dreamed tick 8 | .069, .049, .029 | .038, .037, .020 | .057, .057, .023 | −.021, −.009 | .020, .001 | no |
| The food: share of the true way gone by dreamed tick 8 | .849, .864, .906 | .911, .897, .928 | .855, .865, .924 | +.047, +.023 | .015, .014 | yes, better |
| The food: off its heading by, px a tick | .350, .341, .385 | .285, .306, .373 | .356, .341, .386 | −.050, −.012 | .008, .021 | no |
| The food: to the side at the first dreamed tick, px | .328, .308, .369 | .282, .298, .363 | .330, .310, .399 | −.028, −.006 | .020, .017 | no |
| The poison held at dreamed tick 8 | .290, .300, .326 | .381, .343, .363 | .332, .315, .349 | +.067, +.037 | .010, .037 | yes, better |
| The poison: dreamed ticks held of the first 16 | 6.14, 6.21, 6.66 | 7.17, 6.71, 6.98 | 6.57, 6.43, 6.79 | +0.77, +0.32 | 0.07, 0.46 | no |
| The poison: share of the true way gone by dreamed tick 8 | .723, .722, .767 | .768, .731, .776 | .744, .741, .765 | +.027, +.009 | .001, .037 | no |
| Next frame: skill against copy | .451, .456, .366 | .485, .478, .384 | .455, .452, .357 | +.028, +.018 | .005, .007 | yes, better |
| The frame at dreamed tick 8: skill against copy | .497, .511, .512 | .593, .560, .536 | .501, .524, .524 | +.072, +.024 | .014, .033 | no |

- **A food disc is held for half a dreamed tick to a tick longer.** The shares held, summed over the first 16 dreamed ticks, are 7.19, 6.81 and 6.65 ticks against 5.82, 6.07 and 6.13 (+1.05 on seed 1 and +0.51 on seed 2; with dice +1.06 and +0.44). That is the size vm-00147 saw in the slowed world.
- **The dreamed disc keeps more of its pace** (+.043 and +.027 of the true way by dreamed tick 8).
- **The next frame of new discs is better too** (skill .510, .497 and .401 against .470, .473 and .381: +.032 and +.019), and a code as wide gives none of that (section 3). I had expected no gain there. The movement code of the last real frame is made from that frame and the one before, so the transformer is told the last step of every disc; that it reads it there is shown in section 6 (with the last real frame's movement numbers alone at their usual level, most of the next frame's skill is gone).
- **The heading in px a tick is finer on seed 1 and not on seed 2** (−.042 and −.013 px a tick; the second is inside what two runs differ by). **At equal pace it is no finer, where the paces overlap:** over the checkpoints at which a food disc has gone the same share of its way, the lives with and without the movement code are off their heading by about as much (the table below; cells with fewer than two checkpoints say little, and in their second half the movement lives of seed 1 are at a pace that no life without the code reaches). vm-00147's finer heading at equal pace does not repeat here.
- **The poison** leans the same way (+.061 and +.042 at dreamed tick 8, where the movement lives' two runs differ by .043); with dice it is just over what two runs differ by.
- **Food discs lost outright:** fewer with the movement code on seed 1 (−.023 at dreamed tick 8) and about as many on seed 2 (−.006). So at most a quarter of seed 1's gain in the share held is discs that were lost and are now found; the rest are discs that were found and misplaced and are now within 2 px.
- **The two decodings agree.** At full speed the baseline's dream with the most probable level does not stall as it did in the slowed world (.846, .864 and .901 of the food's way by dreamed tick 8 against .849, .864 and .906 with dice), and every difference above is nearly the same with dice.

The heading at equal pace (all twelve checkpoints, the most probable level; in brackets the number of checkpoints in the band):

<!-- gen:pace mode -->
| Share of the way gone by dreamed tick 8 | Q: px a tick off the heading (checkpoints) | M | W |
|---|---|---|---|
| 0.70 to 0.80 | .388 (2), .396 (2), .418 (1) | .399 (1), .406 (2), .463 (1) | .398 (3), .384 (2), .479 (1) |
| 0.80 to 0.85 | .335 (3), .333 (3), .438 (2) | .320 (2), .346 (2), .450 (1) | .347 (2), .346 (3), .434 (2) |
| 0.85 to 0.90 | .313 (3), .300 (4), .392 (5) | .292 (5), .310 (2), .405 (2) | .323 (4), .315 (4), .384 (2) |
| 0.90 to 1.00 | - (0), - (0), .346 (3) | .234 (2), .269 (4), .353 (7) | - (0), - (0), .368 (6) |

The share of the food discs held, by dreamed tick (the most probable level):

<!-- gen:bytick D mode -->
| Dreamed tick | Q | M | W | A ruler through the last two frames as seen | Through the last 8 frames as seen | A straight line through the last two true places | The last frame held still |
|---|---|---|---|---|---|---|---|
| 1 | .979, .982, .973 | .991, .985, .981 | .982, .982, .983 | .973 | .910 | .977 | 1.000 |
| 2 | .891, .906, .894 | .941, .932, .905 | .907, .908, .887 | .891 | .705 | .889 | .047 |
| 4 | .648, .693, .664 | .774, .741, .704 | .653, .670, .659 | .807 | .557 | .811 | .020 |
| 6 | .425, .433, .441 | .567, .525, .497 | .425, .448, .449 | .740 | .465 | .740 | .014 |
| 8 | .272, .276, .294 | .397, .354, .343 | .277, .285, .321 | .635 | .391 | .641 | .008 |
| 12 | .113, .138, .154 | .189, .172, .178 | .117, .140, .154 | .447 | .303 | .506 | .010 |
| 16 | .056, .063, .077 | .092, .092, .090 | .058, .067, .087 | .297 | .221 | .371 | .006 |

![The share held by dreamed tick](images/ticks.png)

*The share of the exam's food discs (above) and balls (below) held by dreamed tick, over the second half of the lives; thin lines the single lives.*

**The first 30,000 ticks** (the most probable level): the movement lives are ahead early as well, on seed 1 by more than on seed 2, and nothing there is over what two runs differ by on both seeds but the poison.

<!-- gen:beside D mode 1 -->
| Mean over 5k to 30k ticks | Q | M | W | M less Q: seed 1, seed 2 | Two runs differ by: Q, M | Both seeds over what two runs differ by |
|---|---|---|---|---|---|---|
| The food held at dreamed tick 8 | .082, .107, .169 | .160, .141, .191 | .108, .104, .180 | +.055, +.022 | .025, .019 | no |
| The food: dreamed ticks held of the first 16 | 3.54, 3.94, 4.61 | 4.59, 4.26, 4.87 | 3.92, 3.87, 4.71 | +0.68, +0.26 | 0.40, 0.33 | no |
| The food held in most dreams for, whole ticks | 2.83, 3.17, 3.67 | 3.83, 3.50, 3.83 | 3.17, 3.17, 3.67 | +0.67, +0.17 | 0.33, 0.33 | no |
| The food not found at all at dreamed tick 8 | .110, .074, .076 | .059, .055, .051 | .086, .097, .040 | −.035, −.025 | .036, .004 | no |
| The food: share of the true way gone by dreamed tick 8 | .640, .682, .800 | .733, .713, .804 | .689, .673, .811 | +.062, +.004 | .042, .020 | no |
| The food: off its heading by, px a tick | .403, .397, .439 | .384, .409, .435 | .417, .398, .437 | −.004, −.004 | .006, .025 | no |
| The food: to the side at the first dreamed tick, px | .368, .355, .407 | .346, .370, .420 | .355, .350, .425 | −.004, +.013 | .013, .024 | no |
| The poison held at dreamed tick 8 | .091, .088, .133 | .126, .107, .156 | .112, .105, .124 | +.027, +.023 | .004, .019 | yes, better |
| The poison: dreamed ticks held of the first 16 | 3.87, 3.86, 4.23 | 4.17, 3.89, 4.46 | 4.12, 4.06, 4.25 | +0.17, +0.23 | 0.01, 0.28 | no |
| The poison: share of the true way gone by dreamed tick 8 | .389, .382, .468 | .428, .380, .470 | .405, .392, .409 | +.018, +.002 | .008, .048 | no |
| Next frame: skill against copy | .413, .423, .366 | .434, .429, .374 | .428, .424, .381 | +.013, +.009 | .010, .005 | no |
| The frame at dreamed tick 8: skill against copy | .347, .370, .429 | .420, .390, .445 | .380, .366, .441 | +.047, +.015 | .023, .030 | no |

**How far it gets.** With the movement code the food is held in most dreams for 6.00, 5.67 and 5.33 whole ticks (the mean over six checkpoints) against 4.67, 5.17 and 5.00. A ruler through the last two frames as seen holds it for 10, and vm-00138's loss on dreamed ticks (the unrounded code, the gradient through the dream) held it for 9 on its exam. The movement code's gain is firm on seed 1 and small beside that.

**A repainted disc does not make the gain** (a limit of my first report, checked by the reader and counted again: `own148.py`). The project's reader forgives a disc repainted to another size (vm-00145). Read by the stricter centre rule the gain is the same: on the working exam +.106 and +.044 (the project's reader +.101 and +.049), over the four exams +.092 and +.040 (+.089 and +.041).

### 5. The court, by the rule: no difference read

<!-- gen:rule B -->
| The dream takes | Without the movement code (Q) | With it (M) | Two runs of seed 1 differ by | The yardstick | M less Q, seed 1 (means of two runs) | M less Q, seed 2 | Reads |
|---|---|---|---|---|---|---|---|
| The most probable level | .507, .509, .567 | .543, .507, .547 | .002 (Q), .036 (M) | .036 | +.017, inside the yardstick | −.021, inside the yardstick | "no difference read" |
| Dice | .487, .459, .568 | .495, .490, .517 | .028 (Q), .005 (M) | .030 | +.020, inside the yardstick | −.052, below by more than the yardstick | "no difference read" |

<!-- gen:control B -->
| The dream takes | The code 72 wide (W) | Its two runs of seed 1 differ by | M less W: seed 1, seed 2 | W less Q: seed 1, seed 2 |
|---|---|---|---|---|
| The most probable level | .548, .522, .600 | .025 | −.010 and −.053 (yardstick .036): "no difference read" | +.027 and +.032 (yardstick .030): "no difference read" |
| Dice | .533, .483, .572 | .050 | −.015 and −.056 (yardstick .050): "no difference read" | +.035 and +.004 (yardstick .050): "no difference read" |

**The verdict for the court is "no difference read".** On seed 1 the movement lives are above the baseline by +.017 and on seed 2 below by −.021 (the most probable level; with dice +.020 and −.052, the second below by more than the yardstick). Over the 9 single readings of section 7 (four exams, two decodings, a second throw of the dice) the rule reads "no difference read" in 9; seed 1 is −.006 to +.025, and seed 2's movement life is below its baseline in 9 of them, by more than the yardstick in 6 (−.077 to −.005). Checkpoint by checkpoint (the working exam, the most probable level):

<!-- gen:paired B mode -->
| Arms | Seed | Mean over the six checkpoints ± their scatter (not what another run would give) | Checkpoints above zero | 35k to 45k ticks | 50k to 60k ticks | At 60k ticks |
|---|---|---|---|---|---|---|
| M less Q | 1 (the means of two runs) | +.017 ± .010 | 4 of 6 | +.023 | +.011 | +.050 |
| M less Q | 2 | −.021 ± .019 | 1 of 6 | +.001 | −.042 | −.063 |
| M less W | 1 (the means of two runs) | −.010 ± .017 | 1 of 6 | +.000 | −.020 | −.018 |
| M less W | 2 | −.053 ± .031 | 2 of 6 | +.003 | −.108 | −.095 |
| W less Q | 1 (the means of two runs) | +.027 ± .017 | 4 of 6 | +.023 | +.030 | +.067 |
| W less Q | 2 | +.032 ± .023 | 4 of 6 | −.001 | +.066 | +.032 |

The numbers named beforehand, with the most probable level:

<!-- gen:beside B mode -->
| Mean over 35k to 60k ticks | Q | M | W | M less Q: seed 1, seed 2 | Two runs differ by: Q, M | Both seeds over what two runs differ by |
|---|---|---|---|---|---|---|
| The ball held at dreamed tick 16 | .507, .509, .567 | .543, .507, .547 | .548, .522, .600 | +.017, −.021 | .002, .036 | no |
| The ball held at dreamed tick 8 | .828, .809, .859 | .831, .795, .839 | .845, .821, .851 | −.005, −.021 | .019, .036 | no |
| The ball: dreamed ticks held of the 32 | 17.49, 17.21, 19.04 | 17.72, 17.38, 18.30 | 18.38, 17.69, 19.51 | +0.20, −0.74 | 0.28, 0.34 | no |
| The ball held in most dreams for, whole ticks | 16.00, 16.33, 17.83 | 16.33, 15.67, 17.00 | 17.33, 16.00, 18.67 | −0.17, −0.83 | 0.33, 0.67 | no |
| The ball not found at all at dreamed tick 16 | .083, .076, .048 | .077, .088, .049 | .055, .058, .051 | +.003, +.001 | .007, .011 | no |
| The ball: share of the true way gone by dreamed tick 8 | .984, .983, .979 | .985, .982, .986 | .984, .983, .991 | −.000, +.007 | .001, .004 | no |
| The paddle held at dreamed tick 16 | .917, .905, .928 | .927, .904, .917 | .919, .911, .922 | +.005, −.011 | .012, .023 | no |
| Valid frames at dreamed tick 8 | .806, .806, .804 | .828, .792, .773 | .829, .839, .788 | +.004, −.031 | .000, .036 | no |
| Next frame: skill against copy | .760, .769, .767 | .759, .768, .765 | .771, .769, .787 | −.001, −.003 | .009, .008 | no |
| The frame at dreamed tick 8: skill against copy | .761, .756, .768 | .759, .753, .760 | .762, .759, .772 | −.003, −.008 | .004, .006 | no |

With dice:

<!-- gen:beside B dice -->
| Mean over 35k to 60k ticks | Q | M | W | M less Q: seed 1, seed 2 | Two runs differ by: Q, M | Both seeds over what two runs differ by |
|---|---|---|---|---|---|---|
| The ball held at dreamed tick 16 | .487, .459, .568 | .495, .490, .517 | .533, .483, .572 | +.020, −.052 | .028, .005 | no |
| The ball held at dreamed tick 8 | .766, .785, .851 | .799, .774, .811 | .836, .813, .839 | +.011, −.040 | .019, .026 | no |
| The ball: dreamed ticks held of the 32 | 16.34, 16.32, 18.86 | 16.86, 16.64, 17.90 | 17.86, 16.84, 19.13 | +0.42, −0.95 | 0.02, 0.22 | no |
| The ball held in most dreams for, whole ticks | 15.00, 14.33, 17.17 | 15.17, 15.00, 16.17 | 16.50, 15.17, 18.17 | +0.42, −1.00 | 0.67, 0.17 | no |
| The ball not found at all at dreamed tick 16 | .106, .097, .053 | .111, .124, .056 | .065, .073, .057 | +.016, +.003 | .009, .013 | no |
| The ball: share of the true way gone by dreamed tick 8 | .988, .988, .980 | .990, .986, .986 | .985, .987, .996 | +.000, +.006 | .001, .004 | no |
| The paddle held at dreamed tick 16 | .897, .890, .925 | .904, .895, .906 | .916, .907, .925 | +.006, −.020 | .007, .009 | no |
| Valid frames at dreamed tick 8 | .768, .777, .794 | .770, .794, .732 | .785, .764, .771 | +.010, −.062 | .009, .024 | no |
| Next frame: skill against copy | .754, .762, .767 | .751, .758, .765 | .763, .766, .782 | −.003, −.002 | .008, .007 | no |
| The frame at dreamed tick 8: skill against copy | .748, .744, .765 | .746, .747, .755 | .763, .758, .767 | +.001, −.010 | .004, .000 | no |

No number of the court moves with the movement code on both seeds by more than two runs differ. The ball by dreamed tick (the most probable level):

<!-- gen:bytick B mode -->
| Dreamed tick | Q | M | W | A ruler through the last two frames as seen | Through the last 8 frames as seen | A straight line through the last two true places | The last frame held still |
|---|---|---|---|---|---|---|---|
| 1 | .987, .997, .999 | .991, .988, .990 | .998, .993, .997 | .964 | .915 | .980 | 1.000 |
| 4 | .937, .934, .960 | .938, .925, .940 | .946, .943, .952 | .398 | .763 | .888 | .008 |
| 8 | .828, .809, .859 | .831, .795, .839 | .845, .821, .851 | .206 | .649 | .770 | .000 |
| 12 | .657, .649, .723 | .669, .646, .689 | .697, .671, .725 | .130 | .481 | .632 | .004 |
| 16 | .507, .509, .567 | .543, .507, .547 | .548, .522, .600 | .088 | .292 | .498 | .000 |
| 20 | .394, .386, .448 | .397, .400, .429 | .433, .398, .490 | .040 | .167 | .386 | .000 |
| 24 | .311, .297, .371 | .327, .316, .344 | .351, .305, .397 | .004 | .082 | .265 | .004 |
| 32 | .188, .196, .245 | .198, .200, .228 | .235, .214, .254 | .004 | .012 | .145 | .004 |

**The wider code** leans above the baseline in the court on both seeds (+.027 and +.032 with the most probable level), inside the yardstick on seed 1; by the rule "no difference read". Section 7 comes back to it.

**The long dreams** (32 dreams of 200 ticks from each life's last checkpoint):

<!-- gen:long -->
| The dream takes | Arm | Balls served in 32 dreams | Balls that come back where none is served | Dreams with a ball in the court at tick 200 | At tick 100 | Valid frames, the mean over 200 ticks |
|---|---|---|---|---|---|---|
| The most probable level | Q | 10, 7, 4 | 7, 0, 1 | .688, .906, .781 | .812, .906, .812 | .813, .836, .852 |
| The most probable level | M | 13, 14, 2 | 8, 9, 0 | .812, .969, .750 | .875, .969, .844 | .852, .821, .796 |
| The most probable level | W | 14, 17, 12 | 1, 2, 1 | .812, 1.000, .875 | .906, .969, .938 | .853, .829, .812 |
| Dice | Q | 12, 19, 9 | 7, 1, 2 | .875, .906, .875 | .750, .875, .969 | .708, .784, .735 |
| Dice | M | 3, 28, 7 | 12, 8, 5 | .844, .812, .938 | .844, .875, .875 | .779, .769, .727 |
| Dice | W | 17, 16, 11 | 2, 4, 3 | .875, .969, .906 | .906, .938, .938 | .813, .777, .751 |
| The world itself |  | 12 | 0 | 1.000 | .969 |  |

Two runs of one arm differ here by as much as the arms do (the baseline serves 10 and 7 balls and has a ball in the court at tick 200 in .688 and .906 of its dreams): nothing is read from this table.

**The first 30,000 ticks:** the court lives with the movement code are a little behind at the next frame on both seeds early (−.016 and −.011 of skill) and level in the second half. The lives with the wider code are as far behind early (−.014 and −.022), so that early cost is the wider token's.

### 6. The movement code the lives had: alive in both worlds, and the transformer leans on it in both

**From the lives' logs** (the mean over the last 10,000 ticks; painting errors as root mean square in grey levels a pixel). The disc world:

<!-- gen:logs D -->
| Life | The code's painting error | The second hand's, with the frame's own movement code | With another moment's | The earlier picture alone | Own over another moment's, as squared errors | The same by the log's line at 60,000 ticks (the pass mark: at most .600) | Appearance levels wrong, of those that change a tick | Movement levels wrong, of those that change | The life's picture of its next frame, copying the last |
|---|---|---|---|---|---|---|---|---|---|
| QD_s1 | 3.03 | - | - | - | - | - | .349 of .482 | - | 10.63, 16.81 |
| YQD_s1 | 2.88 | - | - | - | - | - | .355 of .490 | - | 10.56, 16.81 |
| QD_s2 | 3.03 | - | - | - | - | - | .329 of .471 | - | 9.97, 16.41 |
| MD_s1 | 2.79 | 7.10 | 15.87 | 16.66 | .200 | .192 | .351 of .488 | .336 of .493 | 10.24, 16.81 |
| YMD_s1 | 2.87 | 7.12 | 15.86 | 16.65 | .202 | .194 | .351 of .490 | .340 of .498 | 10.35, 16.81 |
| MD_s2 | 3.21 | 6.70 | 15.14 | 16.20 | .196 | .188 | .325 of .473 | .332 of .492 | 9.82, 16.41 |
| WD_s1 | 2.66 | - | - | - | - | - | .357 of .489 | - | 10.63, 16.81 |
| YWD_s1 | 2.63 | - | - | - | - | - | .360 of .492 | - | 10.64, 16.81 |
| WD_s2 | 2.86 | - | - | - | - | - | .332 of .468 | - | 10.01, 16.41 |

The court:

<!-- gen:logs B -->
| Life | The code's painting error | The second hand's, with the frame's own movement code | With another moment's | The earlier picture alone | Own over another moment's, as squared errors | The same by the log's line at 60,000 ticks (the pass mark: at most .600) | Appearance levels wrong, of those that change a tick | Movement levels wrong, of those that change | The life's picture of its next frame, copying the last |
|---|---|---|---|---|---|---|---|---|---|
| QB_s1 | 0.38 | - | - | - | - | - | .024 of .069 | - | 4.90, 10.04 |
| YQB_s1 | 0.44 | - | - | - | - | - | .024 of .073 | - | 4.98, 10.04 |
| QB_s2 | 0.31 | - | - | - | - | - | .026 of .074 | - | 4.87, 10.07 |
| MB_s1 | 0.42 | 0.55 | 9.34 | 10.12 | .003 | .003 | .020 of .061 | .060 of .185 | 4.91, 10.04 |
| YMB_s1 | 0.42 | 0.54 | 9.63 | 10.12 | .003 | .003 | .024 of .071 | .060 of .173 | 4.93, 10.04 |
| MB_s2 | 0.38 | 0.56 | 16.03 | 10.05 | .001 | .001 | .026 of .073 | .069 of .195 | 4.88, 10.07 |
| WB_s1 | 0.40 | - | - | - | - | - | .029 of .083 | - | 4.84, 10.04 |
| YWB_s1 | 0.42 | - | - | - | - | - | .028 of .080 | - | 4.89, 10.04 |
| WB_s2 | 0.40 | - | - | - | - | - | .023 of .065 | - | 4.71, 10.07 |

- **The pass mark is met in all six movement lives.** The second hand paints the present frame from the earlier frame's appearance code and the movement code. In the disc world its squared error with the frame's own movement code is .192, .194 and .188 of that with another moment's code (the log's line at 60,000 ticks; the mark is at most .600); in the court .003, .003 and .001.
- **In the court the earlier picture and the movement code together give the present frame to about half a grey level** (the earlier picture alone is off by about 10). My first report read that as "the movement code tells nearly the whole present frame, a second code of the frame". **That was wrong** (the independent reader's third finding; the table below).
- **The movement numbers are as busy as the appearance numbers in the disc world** (about half change their level at a tick) and busier in the court (about a fifth against a fifteenth).

**What the movement code tells by itself** (`swap148.py`, written after the independent reading with code of my own; the reader's test made again). The second hand's small error only says that the earlier picture and the code together give the frame. So the second hand is given another moment's earlier picture (of another copy of the exam) with this moment's movement code, and what it paints is held against both moments' frames and read for where its things are (the project's reader, within 2 px):

<!-- gen:swap 60000 -->
| The movement lives at 60,000 ticks, 256 moments of the working exam | The court | The discs |
|---|---|---|
| As trained (its own earlier picture): off this moment's frame by, grey levels | 0.69, 0.74, 0.83 | 8.19, 8.21, 8.76 |
| Another moment's earlier picture, this moment's movement code: off this moment's frame by | 19.19, 19.36, 14.32 | 38.14, 38.12, 37.90 |
| The same painting: off the other moment's frame by | 9.26, 9.74, 16.29 | 15.58, 15.57, 15.77 |
| For scale: two unrelated moments differ by | 20.41, 20.41, 20.41 | 39.42, 39.42, 39.42 |
| For scale: the earlier frame held still is off this moment's frame by | 10.18, 10.18, 10.18 | 16.34, 16.34, 16.34 |
| In that painting the paddle (the discs: a food disc) is at this moment's place | .113, .121, .734 | .012, .012, .014 |
| ... at the other moment's place | .973, .965, .512 | .816, .844, .783 |
| ... by chance (the other moment's real frame read at this moment's places) | .098, .098, .098 | .008, .008, .008 |
| The ball (a poison disc) is at this moment's place | .016, .024, .036 | .023, .027, .025 |
| ... at the other moment's place | .191, .283, .267 | .977, .977, .969 |
| ... by chance | .008, .008, .008 | .029, .029, .029 |

- **In the disc world and in the court on seed 1 the code alone does not say where anything is.** The painting is the other moment's picture: its paddle is where the other moment has it in .973 and .965 of the cases (at this moment's place in .113 and .121, where chance gives .098), and a food disc in .816, .844 and .783 of the cases. The code says how the earlier picture changed, not what the frame is.
- **In the court on seed 2 the code carries the paddle's place** (at this moment's place in .734 of the cases, at the other's in .512) **and not the ball's** (.036). The two runs of seed 1 and the life of seed 2 found two different codes for the same world.
- The same at 40,000 ticks (the paddle at this moment's place in .125, .117 and .797 of the cases, the ball in .012, .024 and .028).

**By the cell** (`cells148.py`: 64 windows of the life's own world, drawn as the life draws them):

<!-- gen:cells D -->
| Life | Ticks | Share of a movement number's variance that stands still (the eight numbers' range) | Cell-numbers at one level in 80% of frames | Levels that change a tick | The second hand: as trained | Every number at its usual level | Another moment's code |
|---|---|---|---|---|---|---|---|
| MD_s1 | 20,000 | 0.83 (0.79 to 0.86) | 0.05 | .361 | .00141 | .00327 | .00362 |
| MD_s1 | 40,000 | 0.73 (0.70 to 0.76) | 0.01 | .474 | .00089 | .00342 | .00381 |
| MD_s1 | 60,000 | 0.71 (0.70 to 0.73) | 0.00 | .495 | .00075 | .00350 | .00383 |
| YMD_s1 | 20,000 | 0.83 (0.79 to 0.88) | 0.05 | .354 | .00142 | .00324 | .00359 |
| YMD_s1 | 40,000 | 0.74 (0.71 to 0.78) | 0.02 | .484 | .00089 | .00342 | .00380 |
| YMD_s1 | 60,000 | 0.72 (0.70 to 0.77) | 0.01 | .499 | .00075 | .00349 | .00383 |
| MD_s2 | 20,000 | 0.85 (0.81 to 0.87) | 0.09 | .345 | .00129 | .00291 | .00324 |
| MD_s2 | 40,000 | 0.76 (0.74 to 0.79) | 0.02 | .468 | .00082 | .00308 | .00345 |
| MD_s2 | 60,000 | 0.74 (0.73 to 0.76) | 0.05 | .492 | .00067 | .00318 | .00354 |

<!-- gen:cells B -->
| Life | Ticks | Share of a movement number's variance that stands still (the eight numbers' range) | Cell-numbers at one level in 80% of frames | Levels that change a tick | The second hand: as trained | Every number at its usual level | Another moment's code |
|---|---|---|---|---|---|---|---|
| MB_s1 | 20,000 | 0.92 (0.90 to 0.95) | 0.48 | .179 | .00011 | .00130 | .00152 |
| MB_s1 | 40,000 | 0.94 (0.92 to 0.96) | 0.50 | .187 | .00001 | .00127 | .00138 |
| MB_s1 | 60,000 | 0.95 (0.93 to 0.97) | 0.54 | .181 | .00001 | .00127 | .00135 |
| YMB_s1 | 20,000 | 0.92 (0.90 to 0.95) | 0.41 | .172 | .00012 | .00131 | .00167 |
| YMB_s1 | 40,000 | 0.95 (0.92 to 0.96) | 0.52 | .178 | .00001 | .00132 | .00141 |
| YMB_s1 | 60,000 | 0.95 (0.93 to 0.97) | 0.62 | .166 | .00000 | .00132 | .00143 |
| MB_s2 | 20,000 | 0.70 (0.59 to 0.79) | 0.30 | .166 | .00011 | .00215 | .00441 |
| MB_s2 | 40,000 | 0.74 (0.59 to 0.85) | 0.38 | .192 | .00001 | .00205 | .00399 |
| MB_s2 | 60,000 | 0.79 (0.66 to 0.89) | 0.30 | .202 | .00000 | .00174 | .00387 |

In the disc world about seven tenths of a movement number's variance is a pattern that stands still at the end of the lives (four fifths in vm-00147's slowed world), falling through the life. In the court it is .95 on seed 1 and .79 on seed 2 at the end, and a third to three fifths of the cell-numbers stay at one level in 80% of the frames: in most cells of a court nothing moves most of the time.

**The exam with the tokens' news taken away** (`ablate148.py usual`: every movement number, in the real history and in every dreamed code fed back, at its cell's usual level; the six checkpoints of the second half; the most probable level; no new life). The dream loop used for it gives the lives' own scores when nothing is changed (checked at 60,000 ticks on MD and MB).

<!-- gen:ablate D -->
| Mean over 35k to 60k ticks | M as scored | Every movement number at its usual level | Q, for scale |
|---|---|---|---|
| The food: share of the true way gone by dreamed tick 4 | .903, .901, .937 | .270, .214, .352 | .851, .864, .899 |
| The food held at dreamed tick 8 | .397, .354, .343 | .016, .013, .017 | .272, .276, .294 |
| The food not found at all at dreamed tick 8 | .025, .032, .018 | .073, .154, .068 | .058, .045, .024 |
| The food: dreamed ticks held of the first 16 | 7.19, 6.81, 6.65 | 1.78, 1.57, 2.06 | 5.82, 6.07, 6.13 |
| Next frame: skill against copy | .510, .497, .401 | .269, .239, .243 | .470, .473, .381 |

<!-- gen:ablate B -->
| Mean over 35k to 60k ticks | M as scored | Every movement number at its usual level | Q, for scale |
|---|---|---|---|
| The ball: share of the true way gone by dreamed tick 8 | .985, .982, .986 | 1.004, .992, .956 | .984, .983, .979 |
| The ball held at dreamed tick 16 | .543, .507, .547 | .136, .081, .171 | .507, .509, .567 |
| The ball: dreamed ticks held of the 32 | 17.72, 17.38, 18.30 | 8.65, 6.59, 10.04 | 17.49, 17.21, 19.04 |
| Next frame: skill against copy | .759, .768, .765 | .677, .615, .698 | .760, .769, .767 |

- **The disc world:** told by the tokens that nothing moves, the dream slows to a quarter to a third of its pace by dreamed tick 4 (a food disc has gone .270, .214 and .352 of its way; as scored .903, .901 and .937) and holds no disc at dreamed tick 8 (.016, .013 and .017 of the cases, about where a frame held still is; .073, .154 and .068 are not found at all). I had expected under .2 of the way: the dream does not stand still as it did in vm-00147. The pace at dreamed tick 8 cannot be read from this exam (the reader's point): the discs still found there are read 7.70, 8.00 and 7.07 px behind, and the project's reader looks no further than 8 px; my first report's table had that row.
- **The court:** the ball is held at dreamed tick 16 in .136, .081 and .171 of the cases against .543, .507 and .547 as scored, and where it is still found it has kept its pace (1.004, .992 and .956 of the true way by dreamed tick 8; as scored .985, .982 and .986): the court's dream loses the ball, it does not slow it. The transformer leans on the movement tokens in the court as well, and gains nothing from them there.

**Which of the history's movement numbers the dream leans on** (`ablate148.py last`, `butlast`, `hist`: added after the independent reading, the reader's test made again; the disc world's three movement lives):

<!-- gen:lastcode -->
| Mean over 35k to 60k ticks | Next-frame skill, the whole frame | Inside the food discs' pixels | The food held at dreamed tick 8 |
|---|---|---|---|
| As scored | .510, .497, .401 | .798, .794, .615 | .397, .354, .343 |
| The last real frame's movement numbers at their usual level | .311, .309, .279 | .449, .445, .410 | .160, .136, .184 |
| Every real frame's but the last | .453, .444, .379 | .688, .691, .572 | .303, .263, .297 |
| The whole history's (the dreamed ones as predicted) | .269, .239, .243 | .380, .333, .351 | .100, .067, .133 |
| The history's and the dreamed ones | .269, .239, .243 | .380, .333, .351 | .016, .013, .017 |
| Q as scored, for scale | .470, .473, .381 | .749, .763, .575 | .272, .276, .294 |

- **The next frame is read from the last real frame's movement numbers.** With those alone at their usual level next-frame skill falls from .510, .497 and .401 to .311, .309 and .279 (inside the food discs' pixels from .798, .794 and .615 to .449, .445 and .410), most of the way to where it is with the whole history's changed (.269, .239 and .243); with every earlier frame's changed and the last one's kept it is .453, .444 and .379, at or a little under the baseline's level (.470, .473 and .381).
- **With the history's numbers changed and the dreamed ones left as the transformer predicts them** the dream recovers in part: the food is held at dreamed tick 8 in .100, .067 and .133 of the cases (with both changed .016, .013 and .017; as scored .397, .354 and .343).

As in vm-00147 this shows what the weights lean on, not where the gain comes from: such weights without their tokens do far worse than a life that never had them. That the transformer takes the motion from the tokens is shown for the disc world; in the court what goes with the tokens is the ball, not its pace.

### 7. The rule in other readings: a second throw, three other exams, another reader, a checkpoint left out (not named in the plan)

None of this is a second verdict: the plan named the working exam, one throw of the dice and the project's reader, and section 2 holds that. What is here was added after the plan's verdicts were known:

- **Before the independent reading (mine):** the six checkpoints of the second half of every life on an exam of other discs and other courts (the spare seed 3001; `spare148.py`), with both decodings.
- **After it, to count the reader's first finding again with the project's own scoring:** a second throw of the dice on the working exam (`make dice DICE=3`), two more exams (the spare seeds 3002 and 3003, both decodings), and the disc lives' dreams read by vm-00145's centre rule, which does not forgive a repainted disc (`own148.py`: its dreams read by the project's reader are the stored scores' in 110,592 of 110,592 cases).

"Together" is the mean of the readings named (each exam has as many cases; two throws are two dreams of the same starts). The yardstick is counted anew in every reading, as the plan counts it.

**The disc world, the movement code against the baseline:**

<!-- gen:firm D M-Q -->
| Reading | Q | M | M less Q, seed 1 (the means of two runs) | M less Q, seed 2 | The yardstick | By the plan's rule |
|---|---|---|---|---|---|---|
| The working exam, the most probable level (the plan's) | .272, .276, .294 | .397, .354, .343 | +.101 | +.049 | .043 | "help" |
| The working exam, dice (the plan's throw) | .248, .274, .273 | .377, .335, .322 | +.095 | +.049 | .042 | "help" |
| The working exam, dice, a second throw | .248, .270, .274 | .383, .331, .315 | +.098 | +.041 | .051 | "no difference read" |
| The working exam, the two throws together | .248, .272, .274 | .380, .333, .319 | +.096 | +.045 | .047 | "no difference read" |
| The working exam, the most probable level, read by the centre rule | .268, .274, .299 | .399, .354, .343 | +.106 | +.044 | .046 | "no difference read" |
| Exam 3001, the most probable level | .278, .307, .258 | .384, .360, .306 | +.080 | +.048 | .030 | "help" |
| Exam 3001, dice | .258, .282, .244 | .363, .335, .287 | +.079 | +.043 | .030 | "help" |
| Exam 3002, the most probable level | .275, .298, .298 | .383, .352, .332 | +.081 | +.035 | .031 | "help" |
| Exam 3002, dice | .269, .280, .267 | .364, .328, .306 | +.071 | +.039 | .036 | "help" |
| Exam 3003, the most probable level | .283, .307, .276 | .416, .360, .307 | +.093 | +.031 | .056 | "no difference read" |
| Exam 3003, dice | .262, .294, .246 | .404, .338, .284 | +.093 | +.038 | .065 | "no difference read" |
| The four exams together, the most probable level | .277, .297, .281 | .395, .356, .322 | +.089 | +.041 | .039 | "help" |
| The four exams together, dice | .259, .282, .258 | .377, .334, .300 | +.085 | +.042 | .043 | "no difference read" |
| The four exams together, the most probable level, the centre rule | .273, .296, .285 | .396, .356, .325 | +.092 | +.040 | .040 | "help" |

- **Seed 1 is over the yardstick in every reading** (+.071 to +.101).
- **Seed 2's lead is above zero in every reading and over the yardstick in 6 of the 9 single ones** (+.031 to +.049 against yardsticks of .030 to .065). The rule reads "help" in 6 of the 9. Two throws of the dice differ little in a life's number; what moves the verdict is that the margin was under .01 and that the yardstick, one difference of two runs, moves with the reading by more than that.
- **Over the four exams together** seed 2's lead is +.041 against a yardstick of .039 with the most probable level ("help") and +.042 against .043 with dice ("no difference read").

With one of the six checkpoints left out (the working exam):

<!-- gen:leave D -->
| Checkpoint left out | The most probable level: seed 1, seed 2 (the yardstick) | Reads | Dice: seed 1, seed 2 (the yardstick) | Reads |
|---|---|---|---|---|
| None | +.101, +.049 (.043) | "help" | +.095, +.049 (.042) | "help" |
| 35,000 | +.103, +.041 (.045) | "no difference read" | +.098, +.048 (.046) | "help" |
| 40,000 | +.104, +.046 (.051) | "no difference read" | +.093, +.039 (.038) | "help" |
| 45,000 | +.104, +.041 (.051) | "no difference read" | +.096, +.048 (.057) | "no difference read" |
| 50,000 | +.102, +.055 (.043) | "help" | +.095, +.052 (.041) | "help" |
| 55,000 | +.095, +.052 (.040) | "help" | +.092, +.053 (.037) | "help" |
| 60,000 | +.100, +.057 (.030) | "help" | +.095, +.054 (.034) | "help" |

Run by run:

<!-- gen:pairs D M-Q -->
| The plan's number, 35k to 60k ticks | The working exam, the most probable level | The working exam, dice | Exam 3001, the most probable level | Exam 3001, dice | The four exams together, the most probable level | The four exams together, dice |
|---|---|---|---|---|---|---|
| Seed 1: the first M run less the first Q run | +.125 | +.129 | +.106 | +.105 | +.118 | +.118 |
| Seed 1: the first M run less the second Q run | +.121 | +.103 | +.077 | +.081 | +.098 | +.094 |
| Seed 1: the second M run less the first Q run | +.082 | +.087 | +.082 | +.077 | +.079 | +.075 |
| Seed 1: the second M run less the second Q run | +.078 | +.061 | +.053 | +.053 | +.059 | +.051 |
| Seed 2: the one M run less the one Q run | +.049 | +.049 | +.048 | +.043 | +.041 | +.042 |
| Two runs of M of seed 1 differ by | .043 | .042 | .025 | .028 | .039 | .043 |
| Two runs of Q of seed 1 differ by | .004 | .026 | .029 | .024 | .020 | .023 |

**The disc world, the control** (M against W, then W against Q):

<!-- gen:firm D M-W -->
| Reading | W | M | M less W, seed 1 (the means of two runs) | M less W, seed 2 | The yardstick | By the plan's rule |
|---|---|---|---|---|---|---|
| The working exam, the most probable level (the plan's) | .277, .285, .321 | .397, .354, .343 | +.094 | +.022 | .043 | "no difference read" |
| The working exam, dice (the plan's throw) | .252, .279, .300 | .377, .335, .322 | +.091 | +.022 | .042 | "no difference read" |
| The working exam, dice, a second throw | .258, .280, .297 | .383, .331, .315 | +.088 | +.018 | .051 | "no difference read" |
| The working exam, the two throws together | .255, .279, .299 | .380, .333, .319 | +.089 | +.020 | .047 | "no difference read" |
| The working exam, the most probable level, read by the centre rule | .281, .286, .327 | .399, .354, .343 | +.093 | +.016 | .046 | "no difference read" |
| Exam 3001, the most probable level | .311, .298, .278 | .384, .360, .306 | +.068 | +.028 | .030 | "no difference read" |
| Exam 3001, dice | .284, .285, .282 | .363, .335, .287 | +.064 | +.005 | .030 | "no difference read" |
| Exam 3002, the most probable level | .285, .299, .298 | .383, .352, .332 | +.075 | +.035 | .031 | "help" |
| Exam 3002, dice | .266, .279, .265 | .364, .328, .306 | +.073 | +.041 | .036 | "help" |
| Exam 3003, the most probable level | .311, .322, .296 | .416, .360, .307 | +.072 | +.011 | .056 | "no difference read" |
| Exam 3003, dice | .286, .312, .272 | .404, .338, .284 | +.072 | +.011 | .065 | "no difference read" |
| The four exams together, the most probable level | .296, .301, .298 | .395, .356, .322 | +.077 | +.024 | .039 | "no difference read" |
| The four exams together, dice | .272, .289, .280 | .377, .334, .300 | +.075 | +.020 | .043 | "no difference read" |
| The four exams together, the most probable level, the centre rule | .293, .300, .304 | .396, .356, .325 | +.079 | +.021 | .040 | "no difference read" |

<!-- gen:firm D W-Q -->
| Reading | Q | W | W less Q, seed 1 (the means of two runs) | W less Q, seed 2 | The yardstick | By the plan's rule |
|---|---|---|---|---|---|---|
| The working exam, the most probable level (the plan's) | .272, .276, .294 | .277, .285, .321 | +.007 | +.027 | .030 | "no difference read" |
| The working exam, dice (the plan's throw) | .248, .274, .273 | .252, .279, .300 | +.004 | +.027 | .030 | "no difference read" |
| The working exam, dice, a second throw | .248, .270, .274 | .258, .280, .297 | +.010 | +.022 | .030 | "no difference read" |
| The working exam, the two throws together | .248, .272, .274 | .255, .279, .299 | +.007 | +.025 | .030 | "no difference read" |
| The working exam, the most probable level, read by the centre rule | .268, .274, .299 | .281, .286, .327 | +.013 | +.029 | .030 | "no difference read" |
| Exam 3001, the most probable level | .278, .307, .258 | .311, .298, .278 | +.012 | +.020 | .030 | "no difference read" |
| Exam 3001, dice | .258, .282, .244 | .284, .285, .282 | +.015 | +.038 | .030 | "no difference read" |
| Exam 3002, the most probable level | .275, .298, .298 | .285, .299, .298 | +.006 | +.000 | .030 | "no difference read" |
| Exam 3002, dice | .269, .280, .267 | .266, .279, .265 | −.002 | −.002 | .030 | "no difference read" |
| Exam 3003, the most probable level | .283, .307, .276 | .311, .322, .296 | +.021 | +.020 | .030 | "no difference read" |
| Exam 3003, dice | .262, .294, .246 | .286, .312, .272 | +.021 | +.027 | .031 | "no difference read" |
| The four exams together, the most probable level | .277, .297, .281 | .296, .301, .298 | +.012 | +.017 | .030 | "no difference read" |
| The four exams together, dice | .259, .282, .258 | .272, .289, .280 | +.010 | +.022 | .030 | "no difference read" |
| The four exams together, the most probable level, the centre rule | .273, .296, .285 | .293, .300, .304 | +.013 | +.019 | .030 | "no difference read" |

- **Seed 1:** the movement lives are above the lives with the wider code in every reading (+.064 to +.094; over the yardstick in 9 of 9), and the wider code is level with the baseline (−.002 to +.021).
- **Seed 2:** M less W is +.005 to +.041 and W less Q −.002 to +.038: by the exam and the decoding the wider code does none of what the movement code does, a part of it, or nearly all of it. Over the four exams together seed 2's lives stand at .281 (Q), .298 (W) and .322 (M).
- **By the plan's words for the control,** read in the 6 single readings in which the rule reads "help": "the gain is the movement's" in 2 (exam 3002, the most probable level; exam 3002, dice), "not told apart" in 4, "the wider code's" in 0.

**The court** (M against Q, W against Q, M against W):

<!-- gen:firm B M-Q -->
| Reading | Q | M | M less Q, seed 1 (the means of two runs) | M less Q, seed 2 | The yardstick | By the plan's rule |
|---|---|---|---|---|---|---|
| The working exam, the most probable level (the plan's) | .507, .509, .567 | .543, .507, .547 | +.017 | −.021 | .036 | "no difference read" |
| The working exam, dice (the plan's throw) | .487, .459, .568 | .495, .490, .517 | +.020 | −.052 | .030 | "no difference read" |
| The working exam, dice, a second throw | .477, .481, .566 | .503, .472, .515 | +.008 | −.052 | .031 | "no difference read" |
| The working exam, the two throws together | .482, .470, .567 | .499, .481, .516 | +.014 | −.052 | .030 | "no difference read" |
| Exam 3001, the most probable level | .491, .493, .592 | .514, .512, .538 | +.021 | −.054 | .030 | "no difference read" |
| Exam 3001, dice | .472, .471, .582 | .484, .501, .522 | +.021 | −.060 | .030 | "no difference read" |
| Exam 3002, the most probable level | .549, .522, .592 | .535, .524, .562 | −.006 | −.030 | .030 | "no difference read" |
| Exam 3002, dice | .475, .458, .547 | .487, .495, .542 | +.025 | −.005 | .030 | "no difference read" |
| Exam 3003, the most probable level | .502, .474, .574 | .487, .503, .497 | +.007 | −.077 | .030 | "no difference read" |
| Exam 3003, dice | .447, .454, .574 | .447, .444, .507 | −.005 | −.067 | .030 | "no difference read" |
| The four exams together, the most probable level | .513, .499, .581 | .520, .512, .536 | +.010 | −.045 | .030 | "no difference read" |
| The four exams together, dice | .470, .461, .568 | .479, .483, .522 | +.015 | −.046 | .030 | "no difference read" |

<!-- gen:firm B W-Q -->
| Reading | Q | W | W less Q, seed 1 (the means of two runs) | W less Q, seed 2 | The yardstick | By the plan's rule |
|---|---|---|---|---|---|---|
| The working exam, the most probable level (the plan's) | .507, .509, .567 | .548, .522, .600 | +.027 | +.032 | .030 | "no difference read" |
| The working exam, dice (the plan's throw) | .487, .459, .568 | .533, .483, .572 | +.035 | +.004 | .050 | "no difference read" |
| The working exam, dice, a second throw | .477, .481, .566 | .532, .481, .568 | +.028 | +.002 | .052 | "no difference read" |
| The working exam, the two throws together | .482, .470, .567 | .533, .482, .570 | +.031 | +.003 | .051 | "no difference read" |
| Exam 3001, the most probable level | .491, .493, .592 | .548, .515, .639 | +.040 | +.047 | .033 | "help" |
| Exam 3001, dice | .472, .471, .582 | .538, .491, .628 | +.043 | +.046 | .047 | "no difference read" |
| Exam 3002, the most probable level | .549, .522, .592 | .542, .542, .634 | +.006 | +.043 | .030 | "no difference read" |
| Exam 3002, dice | .475, .458, .547 | .539, .530, .582 | +.068 | +.035 | .030 | "help" |
| Exam 3003, the most probable level | .502, .474, .574 | .532, .510, .603 | +.033 | +.028 | .030 | "no difference read" |
| Exam 3003, dice | .447, .454, .574 | .518, .464, .585 | +.040 | +.011 | .054 | "no difference read" |
| The four exams together, the most probable level | .513, .499, .581 | .542, .522, .619 | +.026 | +.038 | .030 | "no difference read" |
| The four exams together, dice | .470, .461, .568 | .532, .492, .592 | +.046 | +.024 | .040 | "no difference read" |

<!-- gen:firm B M-W -->
| Reading | W | M | M less W, seed 1 (the means of two runs) | M less W, seed 2 | The yardstick | By the plan's rule |
|---|---|---|---|---|---|---|
| The working exam, the most probable level (the plan's) | .548, .522, .600 | .543, .507, .547 | −.010 | −.053 | .036 | "no difference read" |
| The working exam, dice (the plan's throw) | .533, .483, .572 | .495, .490, .517 | −.015 | −.056 | .050 | "no difference read" |
| The working exam, dice, a second throw | .532, .481, .568 | .503, .472, .515 | −.020 | −.054 | .052 | "no difference read" |
| The working exam, the two throws together | .533, .482, .570 | .499, .481, .516 | −.017 | −.055 | .051 | "no difference read" |
| Exam 3001, the most probable level | .548, .515, .639 | .514, .512, .538 | −.018 | −.101 | .033 | "no difference read" |
| Exam 3001, dice | .538, .491, .628 | .484, .501, .522 | −.022 | −.106 | .047 | "no difference read" |
| Exam 3002, the most probable level | .542, .542, .634 | .535, .524, .562 | −.012 | −.072 | .030 | "no difference read" |
| Exam 3002, dice | .539, .530, .582 | .487, .495, .542 | −.043 | −.040 | .030 | "cost" |
| Exam 3003, the most probable level | .532, .510, .603 | .487, .503, .497 | −.026 | −.105 | .030 | "no difference read" |
| Exam 3003, dice | .518, .464, .585 | .447, .444, .507 | −.045 | −.078 | .054 | "no difference read" |
| The four exams together, the most probable level | .542, .522, .619 | .520, .512, .536 | −.017 | −.083 | .030 | "no difference read" |
| The four exams together, dice | .532, .492, .592 | .479, .483, .522 | −.031 | −.070 | .040 | "no difference read" |

The wider code against the baseline, run by run:

<!-- gen:pairs B W-Q -->
| The plan's number, 35k to 60k ticks | The working exam, the most probable level | The working exam, dice | Exam 3001, the most probable level | Exam 3001, dice | The four exams together, the most probable level | The four exams together, dice |
|---|---|---|---|---|---|---|
| Seed 1: the first W run less the first Q run | +.040 | +.046 | +.057 | +.066 | +.030 | +.062 |
| Seed 1: the first W run less the second Q run | +.038 | +.074 | +.055 | +.067 | +.043 | +.071 |
| Seed 1: the second W run less the first Q run | +.015 | −.004 | +.024 | +.019 | +.010 | +.022 |
| Seed 1: the second W run less the second Q run | +.013 | +.024 | +.022 | +.020 | +.023 | +.031 |
| Seed 2: the one W run less the one Q run | +.032 | +.004 | +.047 | +.046 | +.038 | +.024 |
| Two runs of W of seed 1 differ by | .025 | .050 | .033 | .047 | .020 | .040 |
| Two runs of Q of seed 1 differ by | .002 | .028 | .001 | .001 | .013 | .010 |

- **The court reads "no difference read" in 9 of the 9 single readings.** Seed 2's movement life is below its baseline in 9 of them (−.077 to −.005), by more than the yardstick in 6; seed 1's movement lives are within .03 of theirs in every one (−.006 to +.025).
- **Two leans in the court, which the rule does not read as verdicts.** The lives with the wider code are above the baseline on both seeds in 9 of the 9 readings (seed 1 +.006 to +.068, seed 2 +.002 to +.047; the rule reads "help" in 2). And the movement lives are below the lives with the wider code on both seeds in 9 of them (seed 1 −.045 to −.010, seed 2 −.106 to −.040; the rule reads "cost" in 1).
- **These are the same nine lives read again and again, not as many independent cases** (the reader's point). Run by run on seed 1 (the table above), the first run with the wider code is above both baseline runs in every reading and the second by less, once not at all; the two runs with the wider code differ from each other by as much as they lead.

### 8. Where seed 2's gain lies: by the size of the exam's discs (a split found afterwards by the independent reader)

A split of the exam's cases chosen after the results were known, on one run a life for seed 2; counted again here from the stored scores of the four exams (the most probable level; `exams148.py` for the exams' facts). The lives' own two food discs are 9.5 and 10.9 px on seed 1 and 8.8 and 8.9 px on seed 2.

<!-- gen:bands -->
| The food held at dreamed tick 8, 35k to 60k ticks | Cases a checkpoint | Q | M | W | M less Q: seed 1, seed 2 | M less W: seed 1, seed 2 | Two runs of seed 1 differ by at most |
|---|---|---|---|---|---|---|---|
| Exam disc radius 8 to 9 px | 720 | .200, .195, .323 | .300, .274, .391 | .196, .209, .353 | +.089, +.067 | +.084, +.037 | .027 |
| 9 to 10 px | 592 | .309, .337, .327 | .439, .399, .380 | .330, .329, .337 | +.096, +.053 | +.089, +.043 | .040 |
| 10 to 11 px | 736 | .326, .364, .204 | .452, .403, .209 | .366, .369, .214 | +.083, +.005 | +.060, −.005 | .049 |
| Under 10 px | 1,312 | .249, .259, .325 | .363, .330, .386 | .257, .263, .346 | +.092, +.061 | +.087, +.040 | .033 |
| Keeps its course to dreamed tick 8 | 1,071 | .386, .422, .406 | .521, .499, .466 | .415, .418, .440 | +.106, +.060 | +.094, +.026 | .036 |
| Turns or is pushed by dreamed tick 8 | 977 | .157, .160, .145 | .257, .200, .165 | .166, .173, .143 | +.070, +.019 | +.059, +.022 | .057 |
| On course and under 10 px | 709 | .335, .361, .448 | .470, .452, .533 | .348, .353, .486 | +.112, +.085 | +.111, +.047 | .026 |
| On course, 10 px and more | 362 | .485, .542, .322 | .622, .592, .333 | .546, .545, .350 | +.094, +.011 | +.061, −.017 | .057 |
| Off course and under 10 px | 603 | .148, .140, .180 | .237, .187, .212 | .150, .158, .181 | +.068, +.032 | +.059, +.031 | .050 |
| Off course, 10 px and more | 374 | .172, .192, .090 | .288, .220, .088 | .192, .198, .082 | +.072, −.001 | +.059, +.007 | .068 |

- **On seed 1 the gain is on every size and on both kinds of flight.** On seed 2 it is on the exam's discs under 10 px (+.061, where seed 1 has +.092) and not on those of 10 px and more (+.005).
- **On the discs of 10 px and more no arm of seed 2 holds the food** in more than about a fifth of the cases (.204, .209 and .214 for Q, M and W; seed 1's lives hold them in a third to nearly a half). A life of seed 2 has seen no food disc larger than 8.9 px and paints a new large one smaller as the dream goes on (the table below; vm-00145 found the same in the transformer on patches). So about a third of the exam's cases can show little of a gain on seed 2 in any arm, and seed 2's number on the whole exam is a mean over cases that can move and cases that cannot.
- **What two runs differ by in such a split** is in the last column (seed 1; seed 2 has one run a life). Seed 2's contrast, the gain on the discs under 10 px less the gain on those of 10 px and more, is +.056 (seed 1: +.010); the same contrast between the two runs of one arm of seed 1 is +.028, −.017 and −.004 (Q, M, W). So it is larger than what two runs differ by, and it is still a split found afterwards on one run a life.

How large a dreamed food disc is painted at dreamed tick 8 (`own148.py`: the pixels at the food's grey around the place the reader reads, as a radius, less the true radius; the discs the reader finds with room around them; four exams, six checkpoints):

<!-- gen:painted -->
| Exam disc radius: painted at dreamed tick 8 larger than the true disc by, px | Q | M | W |
|---|---|---|---|
| 8 to 9 px | +0.60, +0.63, +0.18 | +0.42, +0.42, +0.16 | +0.49, +0.57, +0.19 |
| 9 to 10 px | +0.15, +0.19, −0.66 | +0.15, +0.09, −0.67 | +0.11, +0.18, −0.65 |
| 10 to 11 px | −0.15, −0.10, −1.80 | −0.07, −0.11, −1.78 | −0.15, −0.14, −1.76 |

On seed 1 the movement lives repaint a new small disc a little less than the lives without the code do (a disc of 8 to 9 px 0.42 and 0.42 px too large against 0.60 and 0.63; the wider code 0.49 and 0.57; two runs of one arm differ by .08 at most). On seed 2 the arms do not differ, and every life paints a disc of 10 px and more nearly two pixels too small (1.80, 1.78 and 1.76 px for Q, M and W), where seed 1's lives paint it at its size.

### 9. Cost

<!-- gen:cost -->
| Life | Parameters: eye, hand, predictor, movement eye, second hand | In all | Hours | Card |
|---|---|---|---|---|
| QD_s1 | 705,568, 705,505, 2,790,081 | 4,201,154 | 2.55 | RTX 4090 |
| YQD_s1 | 705,568, 705,505, 2,790,081 | 4,201,154 | 2.54 | RTX 4090 |
| QD_s2 | 705,568, 705,505, 2,790,081 | 4,201,154 | 2.92 | RTX 3090 |
| MD_s1 | 705,568, 705,505, 2,803,969, 691,688, 707,553 | 5,614,283 | 3.19 | RTX 4090 |
| YMD_s1 | 705,568, 705,505, 2,803,969, 691,688, 707,553 | 5,614,283 | 3.19 | RTX 4090 |
| MD_s2 | 705,568, 705,505, 2,803,969, 691,688, 707,553 | 5,614,283 | 3.62 | RTX 3090 |
| WD_s1 | 707,624, 707,553, 2,803,969 | 4,219,146 | 2.55 | RTX 4090 |
| YWD_s1 | 707,624, 707,553, 2,803,969 | 4,219,146 | 2.55 | RTX 4090 |
| WD_s2 | 707,624, 707,553, 2,803,969 | 4,219,146 | 2.92 | RTX 3090 |
| QB_s1 | 705,568, 705,505, 2,790,081 | 4,201,154 | 2.55 | RTX 4090 |
| YQB_s1 | 705,568, 705,505, 2,790,081 | 4,201,154 | 2.55 | RTX 4090 |
| QB_s2 | 705,568, 705,505, 2,790,081 | 4,201,154 | 2.92 | RTX 3090 |
| MB_s1 | 705,568, 705,505, 2,803,969, 691,688, 707,553 | 5,614,283 | 3.20 | RTX 4090 |
| YMB_s1 | 705,568, 705,505, 2,803,969, 691,688, 707,553 | 5,614,283 | 3.20 | RTX 4090 |
| MB_s2 | 705,568, 705,505, 2,803,969, 691,688, 707,553 | 5,614,283 | 3.62 | RTX 3090 |
| WB_s1 | 707,624, 707,553, 2,803,969 | 4,219,146 | 2.55 | RTX 4090 |
| YWB_s1 | 707,624, 707,553, 2,803,969 | 4,219,146 | 2.55 | RTX 4090 |
| WB_s2 | 707,624, 707,553, 2,803,969 | 4,219,146 | 2.92 | RTX 3090 |

The hours are each life's own clock, with all 18 lives running at once (12 on the RTX 4090, 6 on the RTX 3090) beside the scoring. Side by side a life with the movement code ran at about half the ticks a second of one without (3.4 against 6.4 on the RTX 4090 while all ran), and finished sooner than that ratio says because the cards emptied as the other lives ended. A score of one disc checkpoint took about 50 seconds beside the lives and a court checkpoint about 20; one checkpoint's memory on the card is 6.0 GB (discs). Which card a life ran on is recorded in the `Makefile` and shows in the hours; a life's `info.json` does not name it (the reader could not verify it).

### 10. The report, read independently

**Who and how.** An independent reader (an agent with no part in the work, given the first report, the plan and the files; told to make no web request, to write only into its own folder, to use the RTX 3090 only and never to open the final set) read the report as it stood before this section was written (`exp_00148/scratch/README_before_review.md`). It wrote the plan's rule again from the plan's text, recounted the tables with scripts of its own, dreamed the nine disc lives' 54 checkpoints again with a loop of its own on four exams and with two throws of the dice, and wrote tests of its own for what the report said of the movement code. Its report is `exp_00148/review/report.md` (saved by me from its last message, word for word: the harness refused its own write of the file); its scripts and their outputs are beside it.

**Found sound:** the rule applied as written and reported faithfully, in both worlds, with both decodings, on both exams, for the movement code and the control; every table right by its own recount (2,168 cells of 32 tables, no mismatch and none off by a rounding); its own dreams equal to the stored readings in 162 of 162 files; the plan's copy older than the first life and its readings word for word the present plan's; the code the lives ran; the lives' settings; the ablation's loop; the court's verdict; the cells' table on another sample.

**Found, and what was done.** Each finding was counted again, with the project's scoring where it asked for more dreams and with code of my own where it asked for a new test, and the report was rewritten where it held:

1. **Seed 2's "help" is a near tie: it depends on the throw of the dice, the exam and the reader of a disc's place.** Counted again: a second throw of the dice and two more exams by the project's scoring (all 18 lives, the court as well), the centre rule by `own148.py`, a checkpoint left out, the exam's copies drawn again (the rule reads "help" in .61 of 2,000 draws of the working exam's 16 copies with the most probable level and in .56 with dice; the reader had .61 and .57). It holds. The headline, section 2 and section 7 are rewritten around it.
2. **At the next frame the gain is on both seeds and the wider code gives none of it:** the one result the control separates on both seeds, which my report had not said. Counted again from the stored scores and the logs (section 3); the test of where the next frame's skill comes from made again (`ablate148.py last`, `butlast`; section 6).
3. **"In the court the movement code tells nearly the whole present frame" is wrong.** Made again with `swap148.py` (section 6): it holds, and the sentence is withdrawn.
4. **Where seed 2's gain lies:** on the exam's discs under 10 px. Counted again from the stored scores of four exams (section 8); it holds, as a split found afterwards.
5. **The "standard error" of the checkpoint tables is the scatter of checkpoints, not what another run would give.** The tables now say so, and section 7 has the differences run by run.
6. **The ablation:** the pace row at dreamed tick 8 was the reader's reach and is gone; "nearly stops" said more than my own "a quarter to a third"; in the court the ball's pace is unchanged, so "takes the motion from the tokens" holds for the disc world only; with the history's numbers changed and the dreamed ones left the dream recovers in part (made again: `ablate148.py hist`). Section 6 is rewritten.
7. **The control holds the token's width equal and nothing else** (section 3's second table; "the movement eye's", not "the movement's").
8. **A repainted disc does not make the gain** (a limit I had named and not checked): by the centre rule the gains are the same, and on seed 1 the movement lives repaint a new small disc a little less. Counted again with `own148.py` (sections 4 and 8).
9. **Smaller things, each taken:** "all eight cases" in the court are the same nine lives read again (now by runs and on four exams); the court's seed 2, below its baseline by more than the yardstick in most readings, was missing from the summary; the court's early cost at the next frame is the wider token's; "no finer at equal pace" holds where the paces overlap; "20,000 to 25,000 ticks ahead" rests on single checkpoints; the picture's "mean of its three lives" counts seed 1 twice (the legend now says so); seed and card are one difference in the lives; the exam shows a movement life 32 frames, not 31.

**Where my counts and the reader's differ:** nowhere in what was counted the same way. The second throw of the dice (+.098 and +.041 against .051), the exams 3002 and 3003 with the most probable level, the four exams together, the centre rule on the working exam (+.106 and +.044 against .046), the split by size with its contrast, the next frame by arm and the exam with the history's movement numbers changed come out to the reader's digits. Counted another way, a little different in the numbers and the same in what they say: the second hand with another moment's earlier picture (my moments are paired otherwise: the court's paddle at the other moment's place in .973 and .965 of the cases on seed 1 where the reader has .980 and .961, seed 2's at this moment's place in .734 where the reader has .754); the exam's copies drawn again; the painted size (by my count the movement lives of seed 1 paint a disc of 8 to 9 px 0.42 and 0.42 px too large and the lives without the code 0.60 and 0.63; the reader has .54 to .64 against .69 to .84). New in my count: dice on the exams 3002 and 3003, and the court on all four exams and with the second throw, which the reader had not made.

**Named by the reader as not checked, and still not:** which card each life ran on (not recorded in a life's files); the same dreams on the other card; the lives' own worlds; why the court gains nothing. The reader did not read the topic's other documents against the report.

**The parts rewritten after the reading (most of this report's prose, sections 3, 6, 7 and 8, and every table added) were not read again.**

## Against the readings set before any life

| The plan's reading | What was found |
|---|---|
| The disc world's number (the food held at dreamed tick 8, the second half, both decodings) | "the movement code helps": the most probable level "help" (seed 1 +.101, seed 2 +.049, the yardstick .043), dice "help" (+.095, +.049, the yardstick .042). Seed 2 is a near tie: a second throw of the dice reads "no difference read" (section 7) |
| The court's number (the ball held at dreamed tick 16) | "no difference read": the most probable level "no difference read" (+.017, −.021, the yardstick .036), dice "no difference read" (+.020, −.052, the yardstick .030) |
| The control, read where M helps with a decoding (the disc world, both decodings) | "not told apart" with both: M less W +.094 and +.022 (the most probable level), +.091 and +.022 (dice); the first is above the yardstick, the second inside it |
| W against Q by the same rule, whatever the verdict | "no difference read" in both worlds with both decodings: the discs +.007 and +.027, the court +.027 and +.032 (the most probable level) |
| Read beside it, the discs | Sections 3 and 4: the ticks held, the pace and the next frame gain on both seeds, the next frame with the control separating it on both; the heading in px a tick on seed 1 only and not at equal pace; the poison leans the same way; fewer discs lost on seed 1 |
| Read beside it, the court | Section 5: nothing moves on both seeds; the long dreams say nothing |
| The pass mark: the movement code alive in a world | met in all three lives in the disc world (.192, .194 and .188), met in all three lives in the court (.003, .003 and .001) |
| The exam with every movement number at its usual level | The disc dream slows to a quarter to a third of its pace and holds no disc at dreamed tick 8; the court's ball is lost early, its pace kept (section 6) |

## My expectations (written in the task plan before any life)

- **The discs:** "no difference read" three chances in five, "help" one in five. It reads "help", by a margin on seed 2 that a second throw of the dice undoes. I had expected a gain, if any, in the pace and the ticks held, with both decodings (so it is), and none at the next frame (there is one, on both seeds, and it is the result the control separates best).
- **The court:** "no difference read" one chance in two. So it reads.
- **The control:** the wider code level with the baseline in both worlds. By the rule it is; on the working exam it is above the baseline in all four cases (a seed in a world) by +.007 to +.032, over the yardstick in one (the court, seed 2).
- **The mechanism:** the movement code alive in the disc world (so it is) and, two chances in three, in the court (it is; my first report read it there as a second code of the frame, which was wrong). With every movement number at its usual level I expected a food disc to go under .2 of its way by dreamed tick 4; it goes .270, .214 and .352.

## What it says

1. **At full speed and at 60,000 ticks the movement code helps the disc world's dream by the letter of the rule set beforehand, and the result rests on seed 1.** There, in two runs an arm, the food is held at dreamed tick 8 more often by +.071 to +.101 of the cases, in every reading tried, and a code of the same width does not give it. The size is what vm-00147 saw in the slowed world beside its rule: a food disc held for half a dreamed tick to a tick longer.
2. **Seed 2 shows a lead and no more.** +.031 to +.049 by the reading and +.041 over four exams, one run against one run: over the plan's yardstick by less than .01 with the files the plan named, and inside it with a second throw of the dice (the rule reads "help" in 6 of 9 single readings). At dreamed tick 8 it is not told from the wider code. It lies on the exam's discs under 10 px; no life of seed 2, whose own discs are 8.8 and 8.9 px, holds the larger ones in more than about a fifth of the cases (a split found afterwards). So a part of what differs between the seeds is the exam's sizes against a life's own (vm-00145), not the movement code.
3. **One tick ahead the gain is the movement eye's on both seeds.** Next-frame skill on new discs is +.032 and +.019 higher, at every checkpoint, with both decodings and on four exams; a code as wide gives none of it (−.001 and −.008); the transformer reads it from the last real frame's movement numbers. On seed 2 the gain fades as the dream is rolled on.
4. **In the court the movement code changes nothing that these lives can show**, though the code is alive there and the transformer uses it; on seed 2 the movement life leans below its baseline. Why is not known. Little of a court's frame moves (the baseline's code is nearly still there, and the baseline already holds the ball above every ruler through the frames as seen). The court's code is not the same thing in every life: on seed 1 it says how the earlier picture changed and not where anything is, on seed 2 it carries the paddle's place.
5. **A wider code alone gives nothing that the rule can read**, in either world. In the court it leans above the baseline (on both seeds in 9 of 9 readings of the same nine lives) and the movement lives lean below it (in 9 of 9): a lead, not a finding. If it holds, the court gains a little from a wider token and loses it again when eight of the numbers are given to movement.
6. **The gain is small beside what is still missing.** With the movement code the food is held in most dreams for five to six whole ticks; a ruler through two frames holds it for ten.

## Next, for the owner's word

1. **Make the disc world's result firm before building on it (my recommendation; no new code).** Seed 2 run a second time and seeds 3 and 4, the three arms, 60,000 ticks: nine lives, about three and a half hours on the two cards. It gives seed 2 a yardstick of its own and says on how many seeds of four the gain at dreamed tick 8 shows and whether it is the movement eye's. The rule would be set on the four exams together before the lives, and the lives' own disc sizes named beforehand, since a life's level on the exam goes with them.
2. **The control this experiment still lacks:** the movement eye given the same frame twice (a second eye with its own teacher and nothing of movement to tell). Three to six lives; a line of code.
3. **The movement code with vm-00138's loss on dreamed ticks.** That loss made the largest gain so far in how long a dreamed food disc is held (9 ticks), in the unrounded code. Whether the movement code adds to it is the question that matters most for the dream; it needs the movement code in the unrounded code (some new code).
4. **The first form of the movement eye, held in range.** In vm-00147 it told far more of the moment and was far ahead on the exam while it ran.
5. **A longer gap at full speed** (`--move_gap 4`: the eye is given two frames between which a food disc moves 6 px): one arm, no new code.
6. **Still open from vm-00147:** dice on the slowed lives of the transformer on patches (no new life); movement in the universal model (the owner's movement vectors as an input).

## Limits

- **A look:** two runs of seed 1 and one of seed 2 an arm. The yardstick is one difference between two runs of one seed; it moves between .030 and .065 by the exam and the throw, and seed 2 has none of its own.
- **Seed 2's "help" is a near tie** (sections 2 and 7): over the yardstick by less than .01 with the plan's files, inside it with a second throw of the dice, with a checkpoint left out, and on one of three other exams; the rule reads "help" in 6 of 9 single readings.
- **Seed and card are one difference in the lives:** seed 1's lives ran on the RTX 4090 and seed 2's on the RTX 3090 (every score was made on the RTX 3090).
- **Equal ticks, not equal cost.** A movement life has 5,614,283 parameters against 4,201,154 (the movement eye and the second hand; the predictor is as large as the control's, 4,219,146 in all) and ran at about half the ticks a second side by side. No baseline was given as much time.
- **The control holds the token's width equal and nothing else** (section 3): a second eye with a teacher of its own is not told from movement.
- **60,000 ticks:** every life was still rising at its end, and whether the leads last in a longer life is not known.
- **One gap, one form:** the eye is given two frames one tick apart, in the form vm-00147's lives ran with. No other was tried.
- **The exams** are the project's working exam and three spare ones; the final set stays unopened. The lives' own worlds were not scored. The centre rule, the painted size and the split by size were made for the disc world only.
- **The checkpoint tables' ±** is the scatter of six checkpoints of the same lives on the same cases; it leaves out what another run would give (section 7's run-by-run table says more).
- **Splits and readings found afterwards:** section 8's split by size, the next frame's control, the other exams and the second throw have no rule set beforehand. With a dozen numbers a world, "both seeds over what two runs differ by" will be passed by some by chance.
- **Why** the court gains nothing is not known; why the seeds differ is known in part (section 8).
- **The parts rewritten after the independent reading were not read again.**
- **The scores were made on the RTX 3090** with the lives beside them; a rounded code's dream differs a little with the card (vm-00136), so these numbers stand beside others scored on that card. `swap148.py` (no dream) ran on the CPU.

## Reproduction

```bash
cd visual-motor-agent/00148-movement-code-full-speed
make lives                                             # the 18 lives: 12 on the RTX 4090, 6 on the RTX 3090 (2.5 to 3.6 hours as they ran, all at once)
make score ARMS="QD YQD MD YMD WD YWD QB YQB MB YMB WB YWB" SEED=1 CARD=0   # the exam at every 5,000 ticks, the most probable level
make score ARMS="QD MD WD QB MB WB" SEED=2 CARD=0
make dice ARMS="QD YQD MD YMD WD YWD QB YQB MB YMB WB YWB" SEED=1 CARD=0    # 35,000 to 60,000 ticks dreamed with dice
make dice ARMS="QD MD WD QB MB WB" SEED=2 CARD=0
make long ARMS="QB YQB MB YMB WB YWB" SEED=1 CARD=0    # the court's long dreams at 60,000 ticks
make long ARMS="QB MB WB" SEED=2 CARD=0
make dice ARMS="QD YQD MD YMD WD YWD QB YQB MB YMB WB YWB" SEED=1 CARD=0 DICE=3   # after the independent reading: a second throw
make dice ARMS="QD MD WD QB MB WB" SEED=2 CARD=0 DICE=3
make test                                              # tests/test_latent_wm.py, tests/test_drift.py (no card): 47 passed
```

- **The code the lives ran** is `dev/latent_wm.py` as the tag holds it: the tag `exp/vm-00147`'s file with `life --save_every` added (one option on the command line; `exp_00148/src/latent_wm.py` is the copy made before any life, with its checksum in `started.txt`).
- **As run,** the scores were made beside the lives by two followers on the RTX 3090 (`exp_00148/scratch/follow148.sh 0`, which calls `make score` and `make dice` one checkpoint at a time), and what else the plan owed by `scratch/owed148.sh`: the older lives scored again on that card (`floor3090/`), the long dreams, `cells148.py` and `ablate148.py usual` for the six movement lives.
- **Readings and tables** (scratch scripts in `exp_00148/scratch/`, run from `dev/` with the project's Python, no card): `read148.py` (the plan's readings and verdicts), `gen148.py` (every table of this report), `fill148.py` (the numbers the prose quotes), `build148.py` (this file from its parts), `fig148.py` (the pictures); `common148.py` holds the plan's rule as code.
- **The movement code by the cell:** `cells148.py RUN STEP ...`; its lines are kept in `exp_00148/cells/<life>.log`. **The exam with the movement numbers changed:** `ablate148.py HOW LIFE STEP ...` on the RTX 3090 (`usual`; `none` is the check of its dream loop); scores in `exp_00148/ablate/<how>/<life>/`.
- **The exams of other discs and courts** (section 7): `spare148.py SEED LIFE ...` on the RTX 3090 (the seeds 3001, 3002, 3003); scores in `exp_00148/spare/<life>/`. At most four scoring processes fit the RTX 3090 at once (seven ran out of its memory).
- **After the independent reading** (scratch scripts, on the RTX 3090 unless said): `own148.py LIFE ...` (the disc lives' dreams read by the centre rule and for the painted size; `exp_00148/own/centre/`), `swap148.py LIFE STEP ...` (the second hand given another moment's earlier picture; the CPU; `exp_00148/own/swap_*.json`), `ablate148.py last`, `butlast` and `hist` (`exp_00148/ablate/`), `exams148.py` (the four disc exams' radii and courses; no card; `exp_00148/own/exam_D_*.npz`).
- **The numbers of this report counted again** from the scored files, the logs, the cells' lines, the ablation's scores and the long dreams by a script that shares no code with those above (`check148.py`, which reads the tables' cells out of this file and writes the plan's rule again from the plan's text): 3,469 checks over 41 tables, none failed (`exp_00148/scratch/checks148.txt`). For the tables of `swap148.py`, `own148.py` and the cells it checks that the report quotes those scripts' output rightly; it does not make their counts a second time (the independent reader's own scripts did, `exp_00148/review/`). The numbers in the prose are made by `fill148.py` through the functions the tables are made with.

## Files

- `README.md`, `Makefile`, `images/` (`lives.png`, `ticks.png`).
- The plan: `../tasks/00161-movement-code-full-speed.md` (`exp_00148/src/` holds the plan as it stood before any life and after the change of the scoring card at 14:22, before any score).
- Code: `dev/latent_wm.py` (`life --save_every N`), `dev/tests/test_latent_wm.py`.
- Outputs: `~/data/research/visual-motor-agent/exp_00148/`: the 18 lives (`<arm><world>_s<seed>`: a checkpoint every 5,000 ticks, `metrics.jsonl`, the scores in `wm/`), `dice/throw2/`, `long/`, `floor/` and `floor3090/` (the older lives), `cells/`, `ablate/`, `spare/`, `own/` (what was counted after the independent reading), `src/`, `scratch/` (`scratch/before_review/` holds the report's scripts and parts as the reader had them), `review/` (the independent reader's report, its scripts and their outputs).
