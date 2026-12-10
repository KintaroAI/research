# Task 00161: The Movement Code in the Worlds at Full Speed, the Discs and the Court (experiment vm-00148)

**Date:** 2026-12-09
**Status:** Complete (2026-12-09; the owner's word of 2026-12-09, after vm-00147's report: "lets do #1 and I suggest for now we return back 10 60k and full speed world - lets rerun experiment on that + using breakout world as well"). By the rule below the disc world reads "the movement code helps" with both decodings and the court "no difference read"; the control reads "not told apart". Seed 1 carries it and seed 2 is a near tie (the independent reader's find, counted again with the project's scoring: a second throw of the dice and three exams of other discs, nine readings in all): on seed 1 both movement runs are above both baseline runs at every checkpoint of the second half and the lead is over the yardstick in every reading (+.071 to +.101); seed 2's lead is above zero in every reading (+.031 to +.049; +.041 over four exams), over the yardstick in 6 of the nine, and one run against one run; with a second throw of the dice the rule reads "no difference read" (+.041 against a yardstick of .051), and the yardstick, one difference of two runs, itself moves between .030 and .065 by the exam and the throw. The report: `../00148-movement-code-full-speed/README.md` ("Against the readings set before any life" and "My expectations" there hold the outcome against this plan). Added on the way (mine, each named in the report with its time): the change of the scoring card before any score; after the plan's verdicts an exam of other discs and courts; an independent reading of the report; and after that reading a second throw of the dice, two more exams, the dreams read by the centre rule, the second hand given another moment's earlier picture, and the exam with parts of the history's movement numbers changed.

## Context

vm-00147 (task 00160) gave the transformer on rounded frame codes a second bottleneck, a movement code, in the disc world slowed 4 times, for 240,000 ticks. By its rule "no difference read", on a number that sat at the floor; beside the rule the tokens held a dreamed food disc for about half a dreamed tick to a good tick longer, and the largest effect in its files was the decoding's (with every number at its most probable level the dream of the lives without the tokens stalls in the slowed world, with dice it does not). No life told movement from eight more numbers a cell.

The owner's word is to go back to the scale the earlier code experiments ran at: the world at full speed, lives of 60,000 ticks, and both watched worlds, the discs and the Breakout court played by a script. That is vm-00135's setting (QD8 and QB8 are this experiment's baseline).

Three things are done differently from vm-00147, each because of what its independent reading found:

1. **A number that is not at the floor.** Before setting the rule I scored the older baselines (vm-00135's QD8 and QB8, vm-00136's second run of QD8; their checkpoints at 40,000, 50,000 and 60,000 ticks; `exp_00148/floor/`): the exam's new food discs are held at dreamed tick 8 in .209, .273 and .268 of the cases (QD8) and .230, .256 and .348 (its second run), where a frame held still has .008 and a ruler through the last two frames .641; the court's ball is held at dreamed tick 16 in .560, .552 and .599 of the cases (QB8), where a frame held still has .000 and the ruler .498. Both sit well inside their range.
2. **Both decodings, named beforehand.** Every reading is made with every number of a dreamed code at its most probable level (`mode`) and with dice (`score --decode draw`), and the verdict needs both.
3. **A control of the same width (mine).** A life whose frame code is 72 numbers a cell wide and has no movement eye (`--code 72`), so that a gain can be told from what eight more numbers a cell give.

## The model

`dev/latent_wm.py` as vm-00147 left it (the tag `exp/vm-00147`): `--tokens 16 --levels 8`, the window of 32 ticks; the movement code `--move 8 --move_gap 1`. The form of the movement eye is the one vm-00147's lives ran with (the second hand's painting error and the penalty over a batch, nothing else).

**The gap is 1 tick (mine).** In vm-00147 the movement eye was given the frame 4 ticks before and the frame itself in a world slowed 4 times: between the two a food disc moves 1.5 px. At full speed that is one tick, so `--move_gap 1` gives the eye the same two pictures in world time. A longer gap at full speed (4 ticks: 6 px) is another arm and is not run.

**One line of new code:** `life --save_every N` (the function had the setting; the command line now passes it), so that a life of 60,000 ticks keeps a checkpoint every 5,000 ticks and its second half is read on six checkpoints (one checkpoint is a sample: vm-00142, vm-00145). Tested in `tests/test_latent_wm.py`.

## Lives

`configs/W1_discs.json` (the discs) and `configs/W1_breakout.json` (the court), both as they stand (no `env.slow`), `--tokens 16 --levels 8 --save_every 5000`, 60,000 ticks.

| Life | What | The discs | The court |
|---|---|---|---|
| Q | the rounded code alone (vm-00135's QD8, QB8): the baseline | QD | QB |
| M | with the movement code: `--move 8 --move_gap 1` | MD | MB |
| W | the control (mine): `--code 72`, no movement eye | WD | WB |

Each on seed 1 in two runs (the second run's name begins with Y: YQD, YMD, ...) and on seed 2 in one: 18 lives. Two runs of seed 1 an arm because two runs of one life of this model differ by more than small gains (vm-00136); a second seed because one seed's difference between two arms is the seed until another shows it. Twelve lives on the RTX 4090, six on the RTX 3090.

**Scored:** every checkpoint 5,000 ticks apart on the exam with `mode` (`latent_wm.py score RUN --step N --parts regular course drift` for the discs, `--parts regular course` for the court; 32 dreamed ticks), and the six checkpoints of the second half (35,000 to 60,000 ticks) with dice as well (`--decode draw --dice 2`, one throw: in vm-00147 two throws of one life differed by at most .015 in the share held at dreamed tick 8 at one checkpoint). All scores on one card (a rounded code's dream differs with the card, vm-00136): the RTX 3090. (Changed at 14:22 on 2026-12-09, with the lives at about 4,000 ticks and before any score: I had written the RTX 4090, whose memory is full with its 12 lives, 20.8 GB of 24.5, where one score of a disc checkpoint takes 6.0 GB. The older baselines of the floor check were scored on the RTX 4090 and are scored again on the RTX 3090 before they are set beside these lives.) The court lives' long free dreams (200 ticks, 32 starts) at 60,000 ticks, with `mode` and with dice.

## Readings, set before any life

For each world apart:

- **The number.** The discs: the share of the exam's new food discs held (within 2 px) at dreamed tick 8. The court: the share of the exam's balls held at dreamed tick 16. A life's number is the mean over its six checkpoints of the second half (35,000 to 60,000 ticks), once with `mode` and once with dice.
- **The yardstick,** for a decoding: what the two runs of seed 1 of one arm differ by in that number, the largest over the arms compared, and not less than .03.
- **For a decoding, "help":** on seed 1 the mean of M's two runs is above the mean of Q's two by more than the yardstick, and on seed 2 M is above Q by more than the yardstick. **"Cost":** the same below, on both seeds. **Otherwise "no difference read".**
- **The world's verdict: "the movement code helps" only if both decodings read "help"; "it costs" only if both read "cost"; otherwise "no difference read"**, and the report says what each decoding and each seed said. (vm-00147: a lead seen with one decoding can be what that decoding costs the other arm.)
- **The control, read where M helps with a decoding:** "the gain is the movement's" if M is above W by more than the yardstick on both seeds (seed 1 by the means of two runs); "the wider code's" if W is above Q by more than the yardstick on both seeds and M is not above W by more than it; otherwise "not told apart". Whatever the verdict, W against Q is reported by the same rule (does a wider code help or cost by itself).
- **Read beside it whatever the verdict (no rule; named here so that none is chosen afterwards).** The discs: the dreamed ticks a food disc is held (the shares held summed over the first 16 dreamed ticks) and the whole ticks it is held in most dreams; the poison at dreamed tick 8; the way a food disc on its course has gone by dreamed tick 8 as a share of the true way, and its heading in px a tick at checkpoints of equal pace (vm-00147: px a tick go with the pace); the food discs not found at all at dreamed tick 8; next-frame skill on new discs (at full speed the exam's next frame is one tick of the model); the first 30,000 ticks apart from the second half. The court: the dreamed ticks the ball is held (summed over 32) and the whole ticks in most dreams; the ball lost outright at dreamed tick 16; valid frames at dreamed tick 8; next-frame skill; the ball's way; the paddle; in the long dreams the balls served and the dreams with a ball in the court at tick 200.
- **The mechanism.** From the logs: the second painting error with the frame's own movement code against another moment's code and against the earlier picture alone; the share of movement numbers that change their level at a tick beside the appearance numbers'. By the cell (vm-00147's `cells147.py`): the share of a movement number's variance that is a pattern standing still. And vm-00147's exam with the tokens' news taken away, at the six checkpoints of the second half of the M lives (no new life): every movement number at its cell's usual level (`usual`), with `mode`: does the dream stand still?
- A split of the exam's cases is read only against what the two runs of seed 1 differ by in it. A reading not named here is reported as found afterwards.

**Pass mark for the movement code being alive in a world (from the life's log at 60,000 ticks):** the second painting error with the frame's own movement code is at most .6 of that with another moment's code. If it is not, the report says the movement code told little in that world and the verdict stands as read; no other form is tried without the owner's word.

**My expectations, before any life.**

- The discs: "no difference read" three chances in five, "help" one in five, "cost" one in five. At full speed the baseline's dream with `mode` does not stall as it does in the slowed world (QD8's poison goes .714 of its way by dreamed tick 8), so the part of vm-00147's lead that was the decoding's has less to give; what is left would be the half tick to a tick of the food held, which at 60,000 ticks is near what two runs differ by. If there is a gain I expect it in the pace and the ticks held, with both decodings, and none at the next frame.
- The court: "no difference read" one chance in two, "help" one in four, "cost" one in four. The court's code is nearly still (.078 of its numbers change their level at a frame, vm-00135) and the baseline already holds the ball for 18 ticks; the ball is 2 px wide and the movement eye has 8 numbers a cell to say where it goes, which could help at a bounce or do nothing. A cost could come from a token a ninth wider with more to predict.
- The control: W level with Q in both worlds (inside the yardstick); in vm-00134 a wider code did not mend the model with one token a frame, and no life with a token a cell has had a wider code.
- The mechanism: the movement code is alive in the disc world (the pass mark met) and I am less sure of the court (two chances in three), where little of a frame moves. With every movement number at its usual level the M lives' dream stands still in the disc world as in vm-00147 (a food disc under .2 of its way by dreamed tick 4).

**Notes made after the lives, before the report (2026-12-09 18:00; nothing above is changed).**

- The Context calls .641 (the discs) and .498 (the court) "a ruler through the last two frames". They are the exam's straight line through a thing's last two true places (`hold_linear`); the ruler through the last two frames as seen (`hold_seen`) has .635 and .088. The check's point stands: neither number is at a floor or a ceiling.
- Added after the plan's verdicts were known, and reported as such: the same checkpoints on an exam of other discs and courts (a spare seed, 3001; `exp_00148/scratch/spare148.py`), and the rule's number read checkpoint by checkpoint (is a lead closing).

**Notes made after the report's independent reading (2026-12-09 20:15; nothing above is changed).**

- The reader found the rule applied as written, and seed 2's "help" in the disc world a near tie with the yardstick. To count that again, added and reported as such (no life was run): a second throw of the dice on the working exam (`make dice DICE=3`), two more exams (the spare seeds 3002 and 3003, both decodings), the disc lives' dreams read by vm-00145's centre rule (`own148.py`), and the rule with one of the six checkpoints left out. None of these is a verdict: the plan named the working exam, one throw and the project's reader.
- For the reader's other findings: the second hand given another moment's earlier picture (`swap148.py`), the exam with parts of the history's movement numbers at their usual level (`ablate148.py last`, `butlast`, `hist`), and the stored scores split by the size of the exam's discs (`exams148.py`).
- A lesson for the next plan's rule: a yardstick that is one difference of two runs moved between .030 and .065 with the exam and the throw. A rule of "both seeds over the yardstick" should name beforehand more than one exam and say what a margin under .01 is called.

## What it decides

- **Help in both worlds, and the movement's by the control:** the second bottleneck is worth its eye at the scale we iterate at; next would be the first form of the movement eye held in range (far ahead while it ran in vm-00147), the unrounded code with vm-00138's loss on dreamed ticks, and what the universal model takes from it.
- **Help in one world:** the report says which and what differs there (how much of the frame moves, how the baseline dreams).
- **Help, but the wider code's:** the gain is the token's width, and the movement eye is not what gave it.
- **No difference or cost in both:** at this scale the predictor's limit is not what it is told about movement; vm-00147's half tick in the slowed world stays a result of that world and of longer lives.

## Verification

- `tests/test_latent_wm.py` passes with the new command-line setting.
- Without `--move` the lives are vm-00135's model: QD and QB are set beside QD8, its second run and QB8 at 40,000 to 60,000 ticks (two more runs of the baseline, not part of the rule).
- The numbers the report quotes are counted again from the files by a second script.
- An independent reading of the report before any finding goes to the owner. (The model's code was read in vm-00147; the new line is the checkpoint interval.)

## Deliverables

- `dev/latent_wm.py` (`life --save_every`), `dev/tests/test_latent_wm.py`.
- `00148-movement-code-full-speed/` (`README.md`, `Makefile`, `images/`), outputs in `~/data/research/visual-motor-agent/exp_00148/`.
- `README.md` (the row, the current state), `CLAUDE.md` (the result, pitfalls), `ARCHITECTURE.md` section 15, the root tables.
