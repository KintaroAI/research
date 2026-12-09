# Task 00160: Movement Tokens, a Second Bottleneck Beside the Frame Code (experiment vm-00147)

**Date:** 2026-12-08
**Status:** Complete (2026-12-09; the owner's word of 2026-12-08: "yes lets do this - befor implementing can you show simplified diagram for me?"; the diagram below was shown before any code was written). By the rule below "no difference read" (seed 1 +.015, inside the yardstick of .03; seed 2 +.045, above it), on a number that sits at the floor for this model in the slowed world; read beside it, the movement tokens hold a dreamed food disc for about half a dreamed tick to a good tick longer with either decoding of the dream, and the transformer takes the dream's motion from them; the stall of the dream without the tokens is the decoding's (with dice it does not stall: the independent reader's find); the report: `../00147-movement-tokens/README.md` ("Against the readings set before any life" and "My expectations" there hold the outcome against this plan). Added on the way (mine, each with its time below): the note that the rule's number sits at the floor, the exam with the movement numbers changed, independent readings of the code (two rounds, beside the lives) and of the report, and after that reading the checkpoints dreamed with dice (the reader's throw and a second of mine), the dream by ticks of the model, the movement eye given a frame twice, and the first stopped lives set beside the others on the exam.

## Context

The owner (2026-12-08), after asking what a token and a vocabulary are in `llm-fundamentals`: "imagine we use CNN (or generative models) to encode image into vectors - for instance it can be encoded patches, or whole image into bottleneck,and there can be multiple bottlenecks - maybe different "heads" or patterns of the image (some different masks which are slos trained - i think CNN has a set of "images" in parallel as it compute stuff), another set is movement, third set - something else and we for each such bottleneck have a set or subset of those 50k tokens and thus we can express what CNN sees through tokens and then use LLM to predict next frame and use those tokens to restore bottlenecks and fro bottlenecks restore original image."

I answered that most of this is a proven path and that we have run its core: vm-00134 (a CNN's code of the frame, a transformer on the codes alone) and vm-00135 (the code rounded to levels and learnt by cross-entropy: a small vocabulary for every number of the code). Two cautions: a vocabulary of 50k brings nothing by itself (the vectors start random; each bottleneck gets a small vocabulary of its own), and one token a cell that says what is there is too coarse for our limit, the precision of motion: between two crossings of a level it says nothing of where a thing is heading (vm-00135's cost in the disc world, vm-00141's count). The part that is new for us is the owner's second bottleneck, movement, and I proposed to build that: vm-00135's model in the slowed disc world, with and without a movement code a cell, on one or two seeds, judged on the exam. It is also the owner's earlier idea of movement vectors as an input (2026-11-30), in learned form.

The code model has never lived in the slowed world, so the baseline is new too.

## The model

```
 TODAY (vm-00135)

  frame t ──► EYE (CNN) ──► 4 x 4 cells, 64 numbers a cell,
                            each number rounded to 1 of 8 levels
                                  = the tokens of frame t
                                        │
  tokens of the last 32 frames ──► TRANSFORMER ──► tokens of frame t+1
                                                        │
                                                   HAND (CNN) ──► frame t+1


 WITH A MOVEMENT BOTTLENECK

  frame t ───────────────► EYE "what"  ──► WHAT tokens  (64 numbers a cell)
  frame t-4 and frame t ─► EYE "moved" ──► MOVED tokens (8 numbers a cell)
                                        │
                          both kinds, cell by cell
                                        │
  tokens of the last 32 frames ──► TRANSFORMER ──► WHAT + MOVED tokens of t+1
                                                     │         │
                                                     │         └► fed back in
                                                     ▼            the dream
                                                HAND (CNN) ──► frame t+1

 What teaches each eye (never the transformer):

  WHAT tokens of frame t ───────────────────────► HAND   ──► frame t  (as today)

  WHAT tokens of frame t-4 ─┐
                            ├───────────────────► HAND 2 ──► frame t  (new)
  MOVED tokens of frame t ──┘
```

`latent_wm.py life ... --move M [--move_gap g]` (M = 0: off, the model exactly as it was; g = 4 by default).

- **The movement eye** is a second CNN of the eye's shape with two input channels: the frame g ticks before and the frame itself. It gives M numbers a cell in −1 .. 1, rounded to the code's levels where the code is rounded. Where the life, or the history a model is given, has no frame g ticks before, the earliest frame there is takes its place.
- **A frame's code** is then C + M numbers a cell: the appearance code as before, then the movement code. The predictor is the same transformer on tokens that are C + M numbers wide (16 tokens a frame as before, so the same cost): it predicts the levels of all of them, and "the level it has now" (`stay`) is its guess at birth for both kinds. In a straight flight a movement number keeps its level.
- **The hand** paints from the appearance numbers alone, as before, so the picture of a dream is made as vm-00135's is.
- **What teaches the movement eye:** a second hand paints the present frame from the appearance code of the frame g ticks before (given without gradient) and the movement code of the present frame. Its painting error goes to the movement eye and the second hand, and to nothing else. The earlier picture alone is stale (slowed 4 times a food disc goes 1.5 px in 4 ticks, a poison disc .75 px), so the movement code is worth what it says about how each cell's content has shifted. The eye is still not taught by the predictor (vm-00002).
- **The dream:** the predictor goes on from its own codes, appearance and movement together; frames are painted from the appearance numbers, only to be looked at. The second hand is not used in a dream.

Mine in this: the gap of 4 ticks (one tick of the world not slowed; at 1 tick the food moves .375 px, which is faint beside a rounded code's own painting error), the small movement code (8 numbers a cell against 64, so that it cannot carry the picture), one token a cell for both kinds (so the transformer costs the same), and the dreamed frame painted from the appearance tokens as before (so that the two arms are compared on the same picture).

Not an equal budget in the eyes: the movement arm has a second eye and a second hand (about 1.4M more parameters, none of them in the predictor) and each update paints twice.

## Code (`dev/latent_wm.py`)

- `DEFAULT`: `move` (0), `move_gap` (4).
- `Eye(code, depth, levels, inp=1)`: the input channels.
- `Model`: `eye_m`, `hand_m` (only with `move`); `codes(frames, lead=0)` (frames [B, lead + T, S, S]: the codes of the last T, the movement eye pairing every frame with the one `move_gap` before it, or the earliest given); `paint` reads the appearance numbers; `dream` takes up to `move_gap` more frames in front of the window's; `losses` takes `lead` and gives the second painting error (`Model.extra`) and, for the log, `paint_m`, `stale` (the frame painted from the earlier appearance code alone, against the present one), `miss_m` and `move_m` (the movement numbers' share with a wrong most probable level, and that change their level).
- `update`: the two eyes and the two hands take their own painting error's gradient.
- `life`: windows with `move_gap` frames in front (the life's first frame repeated where there are none), the picture of each tick with them; `--set env.KEY=VALUE` (a setting of the config's world, as `dream_cnn.py`: `env.slow=4`); the log's new columns.
- `Latent`: carries `window − 1 + move_gap` frames with `move`.
- `score --horizon N` (the exam's dreamed ticks; 16 in a slowed world).
- Refused when a life starts: `--move_gap` without `--move`, a gap below 1.

**Tests** (`tests/test_latent_wm.py`):

1. with `move = 0` the model has no new weights, and a short life on the CPU ends with the same weights as with the file before the change (a scratch check, not a test: the old file is kept beside);
2. a code with movement numbers: its shape, every number on a level, the hand reads the appearance numbers only;
3. the movement eye reads the frame and the one `move_gap` before it and no other; with too short a history, the earliest frame given;
4. what learns from what: the second painting error reaches the movement eye and the second hand only; the first reaches the eye and the hand only; the predictor's error reaches no eye and no hand; a step changes all five;
5. the dream: the same twice; it reads `window − 1 + move_gap` frames and no more; its first two frames are the manual roll's;
6. a short life in a slowed world with movement tokens: its files, the log's columns, `env.slow` in `info.json`, the adapter, a small exam through `wm_measures.score`;
7. the refusals; an old checkpoint loads as a model without movement tokens.

## A short look before the lives

One life of the movement arm of 20,000 ticks (not an arm to be read): does the movement eye learn (the second painting error against the stale picture's), how busy the movement code is, the speed of a life, the time of a score. **If by 20,000 ticks the second painting error is not under half of the stale picture's, the movement code does not say how things moved**: the design is looked at again and the owner told before any life is spent.

**The first short look (2026-12-08, 20,000 ticks): the movement code was dead, and my test for it was wrong.** Every movement number stood at −1 or 1 from before tick 4,000 to the end, the same at every tick (none changed its level at any tick; `exp_00147/pilot/M4_s1`, read with `scratch/alive147.py`). The second painting error was still .43 of the stale picture's (.00172 against .00398), so the test above passed with a code that said nothing: the second hand learns by itself to paint a blurred present from the earlier code. Why the code died, as I read it: a number that is the same at every tick is a bias to the hand that reads it; the hand's first, large gradients drove every one to an end of its range, where the tanh passes no gradient.

**Changed before the second short look, and the test replaced (written before its result):**

- the movement eye's numbers are read against their usual values before the tanh (`Usual`: each number less its running mean, over its running standard deviation, both running averages over the batches the model has learnt from, without gradient): a number can no longer stand still as a bias. The appearance eye is as it was (the baseline is vm-00135's model unchanged);
- the log has `blind`: the second painting error with the movement code of another window of the batch, another moment's. What the movement code tells is the distance between `paint_m` and `blind`;
- **the movement code is alive if, at 20,000 ticks, its numbers change their level at some ticks and the second painting error is under .8 of the error with another moment's code.** Otherwise the design is looked at again and the owner told before any life is spent.

**The second short look (2026-12-08, 20,000 ticks, `exp_00147/pilot/M4b_s1`): the movement code is alive.** At 20,000 ticks the second painting error is .00109 with the frame's own movement code and .00383 with another moment's (.28 of it, and falling since tick 4,000: .45, .47, .33, .28 at 4,000, 10,000, 16,000 and 20,000 ticks); the earlier picture alone .00396, the code's own painting .00047. The movement numbers change their level at .219 of the ticks (the appearance numbers at .188), more than I had expected of a code that should stand still on a straight flight: it tells where as well as how fast. A life alone on the RTX 4090 runs 36.7 ticks a second (240,000 ticks: 1.8 hours); a score takes 40 seconds.

**The lives were started on that (2026-12-08, 23:02), and the three with a movement code were stopped after 44,000, 44,000 and 22,000 ticks (23:53) on the independent reader's finding** (the reading of the code ran beside the lives; its report and scripts: `/tmp/review147/`, the summary in the report). Read against running averages that carry no gradient, the movement eye's numbers before the tanh run away: the hand's wish for a bias pushes every number's offset, the running mean follows and cancels it, and nothing stops the push. In the checkpoints a number's usual value lay 4 to 15 of its own standard deviations from zero on seed 1 and up to 87 on seed 2 (20, 39, 55, 61 at 10,000 to 40,000 ticks for one number; `scratch/usual147.py`), with standard deviations of 1e3 to 1e5 on seed 1. So far off, a step of learning that moves the raw numbers by a hundredth moves a fifth to a half of the levels: by the reader's count the same frames' movement code changed in .21 of its numbers after one more learning step on seed 2 and in .37 after 100 (the appearance code: .03 and .09), where a tick of the world changes .35. The predictor of seed 2 was learning from a code that moved under it; a verdict from those lives would not have been about movement tokens. The lives without a movement code were not touched and ran on. The three stopped lives are kept in `exp_00147/usual1/` with the source they ran (`src/latent_wm_usual1.py`).

**Changed (2026-12-09, before the third short look; the tests written before its result):**

- `Usual` is gone. The movement eye's numbers go to the tanh as they are, and beside the second painting error the movement eye takes a penalty that holds each number, before the tanh, at a mean of 0 and a spread of 1 over the batch (`in_range`: the mean squared and (the standard deviation − 1) squared, the mean over the numbers; weight `--move_pen`, 1). The hand's wish for a bias now meets a force that grows with the offset; the model has no averages of its own and codes the same whether it learns or not;
- **the third short look (seeds 1 and 2, 20,000 ticks each) passes if, at 20,000 ticks on both seeds:** the movement numbers change their level at some ticks and the second painting error is under .8 of the error with another moment's code (alive); the largest abs(mean) / sd of a movement number in a batch (`off` in the log) is under 1 (in range); and the same frames coded again after one more learning step, and after 100, differ in a share of the movement numbers no more than twice the appearance numbers' (stable; the reader's count, made the same way on the checkpoint of 20,000 ticks, beside the stopped life of seed 2).

**The third short look (2026-12-09, seeds 1 and 2, 20,000 ticks each, `exp_00147/pilot/M4c_s1`, `M4c_s2`): it passes on both seeds.** Alive: the second painting error is .00111 and .00106 with the frame's own movement code against .00325 and .00293 with another moment's (.34 and .36 of it, falling), and the movement numbers change their level at .115 and .118 of the ticks (the appearance numbers at .187 and .181). In range: the largest abs(mean) / sd of a movement number in a batch is .011 on both seeds (4 to 87 before), the penalty .00009. Stable (`scratch/stable147.py`, the reader's count: a new AdamW, 100 steps at rate 0, 150 steps left out): the same frames coded again differ in .007 of the movement numbers after one learning step and in .045 after 100 on seed 1, .010 and .035 on seed 2; the appearance numbers .014 and .067, .010 and .063; the stopped life of seed 2 by the same count .245 and .248 (its appearance numbers .010 and .068). The three lives with a movement code were started again at 00:22, seed 2's now on the card of seed 2's baseline; the changed code went back to the reader for a second round.

**The reader's second round (back at 00:43) found the penalty met mostly by a pattern that stands still, and the three lives were stopped a second time** (after 18,000, 18,000 and 9,000 ticks; kept in `exp_00147/pooled2/`). The penalty counted a number's 16 cells together, so a number that differs from cell to cell and is the same at every tick has its mean 0 and its spread 1: in the third short look's lives .87 to .95 of each number's variance at 20,000 ticks lay between its cells' own means (.93 to .99 at 10,000), a number at one cell stood 2.2 and 2.4 of its own standard deviations from zero (median; up to 9), and 26 and 29 of the 128 numbers-at-a-cell were at one level in four frames of five. None of my three pass marks could see it (the log's `off` pooled the cells), though my own test of the penalty had a line saying the penalty does not see such a pattern. What was left did tell of the frame pair (the second hand's error .0011 as trained against .0028 and .0026 with every number at its cell's usual level). The reader also found the penalty's gradient 5 to 100 times the second painting error's in the movement eye, the first fault gone, my count of "stable" fair, and one more breakage that a test let pass (the eye handing out its numbers after the tanh).

**Changed (2026-12-09, 01:00, before the fourth short look; the pass marks written before its result):**

- the penalty is by the cell: each number at each cell, a mean of 0 and a spread of 1 over the ticks (`InRange`, 128 of them);
- its mean and spread are running averages over the batches learnt from (rate .02), and its gradient passes through the batch at hand. A batch is 8 windows, and in a slow world what differs from window to window is the movement: on the batch's own mean the penalty would wear exactly that down, and its gradient would never rest. With the averages a number is pulled back by as much as it is truly off. The averages are the penalty's own: no code is computed from them (the first remedy's fault cannot come back that way; a test);
- **the fourth short look (seeds 1 and 2, 20,000 ticks each) passes if, at 20,000 ticks on both seeds:** alive as before (levels change; the second painting error under .8 of the error with another moment's code); not standing still, by `scratch/cells147.py` on 64 windows drawn as the life draws them: under .2 of every number's variance between its cells' means, a number at one cell off zero by under .3 of its standard deviation at the median and under 1 at the most, and the second hand's error as trained under .8 of its error with every number at its usual level; stable as before (the same frames coded again after 1 and after 100 learning steps differ in no more than twice the appearance numbers' share).

**The fourth short look (2026-12-09, 01:12; `exp_00147/pilot/M4d_s1`, `M4d_s2`) failed: the code no longer stands still, and it moves under the predictor.** Standing still: .01 to .03 of a number's variance between its cells' means, a number at one cell off zero by .1 of its standard deviation at the median and .5 and .2 at the most: passed. Alive: the second painting error .69 and .77 of the error with another moment's code and .71 and .78 of the error with every number at its usual level: under .8, barely, and worse than the third look's (.00172 and .00160 against .00108 and .00104). Stable: the same frames coded again differ in .350 and .080 of the movement numbers after one learning step and in .743 and .742 after 100 (the appearance numbers .017 and .07): failed by far. The penalty did not come to rest (.020 where the third look's was .0001), and the predictor was worse on the movement numbers than "as now" (.155 wrong of .153 that change). My reading, not tested: a spread of 1 asked of every number at every cell, steered by a running average that lags and is taken from 8 windows a batch, keeps turning each cell's gain up and down.

**Changed (2026-12-09, 01:20, before the fifth short look; the pass marks written before its result):**

- the penalty has two parts (`InRange`). Place: each number at each cell, its usual value squared; the usual value is a running average (rate .01) and the gradient passes through the batch's mean, as in the fourth look. Spread: each number, (its spread − 1) squared, the spread taken over the ticks and the cells of the batch together, about each cell's usual value. So a pattern that stands still counts as off its place and not as spread (the second round's fault), and no cell's gain is steered by itself (the fourth look's);
- the movement eye has an offset for each number at each cell (`Eye.place`, 0 at birth), so that it can meet the first part without bending its features;
- a second form is looked at beside it: the movement eye is also given what changed between its two frames, as a third picture (`--move_diff 1`);
- **the fifth short look (the two forms, seeds 1 and 2, 20,000 ticks each) has the fourth's pass marks, unchanged. The lives run with the plain form if it passes on both seeds; with the difference picture only if the plain form fails and that one passes; if neither passes, with the third look's form** (the spread over the cells together and nothing by the cell: alive and stable, nine tenths of its spread standing still at 20,000 ticks), **and the report says so.**

**The fifth short look (2026-12-09, 01:47; `exp_00147/pilot/M4e_s1`, `M4e_s2` the plain form, `M4f_s1`, `M4f_s2` with the difference picture) failed in both forms, the same way as the fourth.** Standing still: .00 to .01 of a number's variance in all four: passed. Alive: the second painting error .50 and .41 (plain) and .60 and .55 (the difference picture) of the error with another moment's code: passed. Stable: after one learning step .030 and .027, and .049 and .024, of the movement numbers changed for the same frames (the appearance numbers .015, .010, .023, .013: at or over twice in three of the four), and after 100 steps .752 and .524, and .681 and .492 (the appearance numbers .07): failed by far. So my reading of the fourth look was wrong: it is not the gain steered cell by cell. Whenever nothing of the code stands still, the code of the same frames is half to three quarters another within 100 learning steps; the third look's form passed "stable" in good part because nine tenths of it stood still (the reader's caution, borne out). With the difference picture the movement numbers change their level at .42 and .46 of the ticks against .21 and .16 without.

**By the rule above the lives run with the third look's form** (the penalty over the cells together, no offset by the cell, no averages; `--move 8 --move_gap 4` and nothing else): started at 01:52, a third time. In `dev/latent_wm.py` that form is the default again and gives the same weights and log as the source kept from the third look (`scratch/sameform147.py`); the form by the cell is `--move_place 1` and the difference picture `--move_diff 1`, both tested, neither run in a life. **What this means for the experiment, before any life is read:** the movement tokens the lives have are alive and mostly quiet: about a tenth of their spread tells of the moment at 20,000 ticks (it was growing: .04 at 10,000). A "no difference" will be about such tokens, and will not show that a movement code cannot help. Read beside the verdict, at every checkpoint: the share of the spread that stands still, and the second hand's error as trained against every number at its usual level (`scratch/cells147.py`). Not tried, and the natural next form: a movement code that both moves and holds still under the predictor (the tokens given to the predictor by a slowly following copy of the movement eye, or a slower rate for that eye).

Also from the reading: 13,888 of the movement arm's extra parameters are in the predictor (its tokens are 72 numbers wide, not 64), which the sentence on the budget above did not say; the test of `blind` could not see it and no test watched what a movement life gives its model (both written now); a dream could move `Usual`'s averages in training mode (gone with it). The scoring had run two jobs at once beside three lives on one card and seven of them ran out of the card's memory: one job at a time from here on, and a failed job is tried again.

## Lives

`configs/W1_discs.json`, the disc world slowed 4 times (`--set env.slow=4`), `--tokens 16 --levels 8`, the window of 32 ticks, 240,000 ticks (the length of the slowed lives since vm-00142), a checkpoint every 10,000 ticks.

| Life | What | Seeds and runs |
|---|---|---|
| Q4 | vm-00135's rounded code (QD8) in the slowed world: the baseline | seed 1 twice (Q4, YQ4), seed 2 once |
| M4 | the same with `--move 8 --move_gap 4` | seed 1 twice (M4, YM4), seed 2 once |

Six lives, three a card. Two runs of seed 1 an arm because two runs of one life of this model differ by more than small gains (vm-00136: up to .080 of the food held at dreamed tick 8); a second seed because one seed's difference between two arms on this exam is the seed until another shows it (vm-00122).

**Scored:** every checkpoint 10,000 ticks apart on the exam of the slowed world (`latent_wm.py score RUN --step N --parts regular course drift --horizon 16`), all on one card (a rounded code's dream differs with the card, vm-00136), numbers in ticks of the world not slowed.

## Readings, set before any life

- **The number:** the share of the exam's new food discs held (within 2 px) at dreamed tick 8, the mean over the 12 checkpoints of the second half of the life (130,000 to 240,000 ticks), with its two stretches of six beside it.
- **The yardstick:** what the two runs of seed 1 of one arm differ by in that number, the larger of the two arms', and not less than .03.
- **"The movement tokens help":** on seed 1 the mean of M4's two runs is above the mean of Q4's two by more than the yardstick, and on seed 2 M4 is above Q4 by more than the yardstick. **"They cost":** the same below, on both seeds. **Otherwise "no difference read"**, and the report says which seed said what.
- **Read beside it whatever the verdict:** the whole ticks the food is held in most dreams; the poison at dreamed tick 8; the pace of a dreamed food disc on its course (the way gone by dreamed tick 8 as a share of the true way) and its heading (px a tick); the discs not found at all at dreamed tick 8 (vm-00146's lesson: a count over the found cannot see them); next-frame skill on new discs; the first 60,000 ticks apart from the second half.
- **The mechanism, from the logs:** the second painting error against the stale picture's and against the code's own painting error; the share of movement numbers that change their level at a tick, beside the appearance numbers'.
- A split of the exam's cases is read only against what the two runs of seed 1 differ by in it.

**Noted on 2026-12-09 at 03:40, with the three lives without a movement code ended and scored whole and the three with it at about 145,000, 145,000 and 50,000 ticks: the number I set sits at the floor.** Over the second half the baseline holds the exam's food at dreamed tick 8 in .023, .027 and .017 of the cases (Q4, YQ4, seed 2's Q4); it holds a food disc for 2.3, 2.2 and 2.0 whole dreamed ticks, so the eighth is out of its reach. I took the number from the lives of vm-00144 to vm-00146 (the transformer on patches: .2 to .4 there) and did not check where a rounded code stands in the slowed world; none had been run in it. What follows for the rule as written: "they cost" cannot be read at all (a share cannot fall .03 below .02), and "help" needs the movement lives at about .05 and more on both seeds. **The rule is not changed and its verdict will be given as written**, with this beside it. What can be read lies in the numbers the plan names to be read beside the verdict (the whole ticks held and their finer count, the pace, the heading, the discs not found, the next frame), each against what the two runs of seed 1 of one arm differ by; no rule was set for them beforehand, I have seen their values up to 140,000 ticks while checking the reading script, and the report will say both.

**Added on 2026-12-09 at 03:48 (mine; after I had seen the lives' numbers up to 140,000 ticks, so not a reading set beforehand; no new life): the exam with the movement tokens' news taken away.** A difference between the two arms can come through what the movement tokens tell the predictor of the moment, or from something else that differs (72 numbers a token in place of 64, eight more numbers a cell to predict). To tell these apart, the movement lives' checkpoints of the last quarter (190,000 to 240,000 ticks, six a life) are examined again with the movement numbers changed at the exam only (`exp_00147/scratch/ablate147.py`; the weights, the exam, the card and the scoring as the lives'): `usual`, every movement number, in the real history and in every dreamed code fed back, at its cell's most frequent level (the pattern that stands still stays, what tells of the moment goes); `other`, the real history's movement numbers taken from another stretch; and, only if those two show that the tokens matter, `hist` and `fed` (the usual level in the real history only, or in the dreamed codes fed back only). `none` changes nothing and must give the lives' own scores number for number (the check of the script's dream loop; on the CPU its dream equals the model's own). **What I expect, written before any of it is run:** if the movement lives are ahead in the pace at their end, `usual` takes most of that lead away (two chances in three), and `other` costs more than `usual` (wrong news is worse than none). A caution written beforehand too: weights that lived with real movement tokens are given tokens they never saw together with those frames, so a loss under `usual` shows that the predictor reads the tokens, and its size may overstate what they add (vm-00146: a mask switched at the exam breaks weights that lived without it).

**Run on 2026-12-09 from 04:51, when seed 1's two movement lives had ended and were scored whole** (seed 2's at 153,000 ticks): `none` on three checkpoints, then `usual` and `other` on the six checkpoints of each seed-1 life. **At 04:58, with `usual` done for the first of them (M4) and showing its dream standing still, `hist` and `fed` were queued for both seed-1 lives**, by the condition written above (they are run only if the first two show that the tokens matter).

**My expectations, before any life:** the movement eye learns (the second painting error at most one and a half times the code's own). For the verdict: "help" one chance in three, "no difference read" a little under one in two, "cost" one in five. If there is a gain I expect it in the pace of a dreamed disc more than in its heading, and no gain at the next frame. Why I am not more hopeful: the predictor already has 32 frames of codes from which a speed can be worked out, and vm-00137 showed that it does not use the place the code keeps; a movement code hands it the speed, but a rounded appearance code still hides when a number crosses a level next.

**After the report's independent reading (2026-12-09; the reading came back at about 07:30; nothing below had a rule set beforehand, and every result above was known).** The reader of the report dreamed the checkpoints of the second half of the six lives (and those at 60,000 and 120,000 ticks) with dice in place of each number's most probable level (`score --decode draw`), which the report had named as the first next step and had not run, and found that the dream without a movement code does not stop then. To count that again I made a second throw of every checkpoint of the six lives (`exp_00147/scratch/dice147.sh`, started at 07:34; no life was started). Also added after the reading, each a count of the reader's made again by me: the dream at every tick of the model (`ticks147.py`), the movement eye given a frame twice (`still147.py`), the first stopped movement lives set beside the others on the exam, the heading at an equal pace, and whether the lead is closing. A correction to two notes above: by their logs the first set of movement lives was stopped after 44,000 (M4), 22,000 (YM4) and 44,000 ticks (seed 2's M4), and the second after 20,000, 20,000 and 9,000.

## What it decides

- **Help:** a second bottleneck is worth its eye; next would be the same in the unrounded code with vm-00138's loss on dreamed ticks, a dream painted through the second hand, and what the universal model takes from it (movement as a channel of its patch tokens).
- **No difference, or cost:** the predictor's limit is not what it is told about movement; the owner's other bottlenecks ("third set - something else") have no claim from this, and the masking line's next life (thinned ticks) is the alternative step.

## Verification

- `tests/test_latent_wm.py` passes; the scratch check of the unchanged model (the same weights after a short life with the old file and the new).
- The whole dev suite (with the library rebuilt for AVX2 on 2026-12-08, still owed).
- The numbers the report quotes are counted again from the files by a second script.
- An independent reading of the code and of the report before any finding goes to the owner.
- **Outcome (2026-12-09):** `tests/test_latent_wm.py` 39 passed (`make test`: 47 with `tests/test_drift.py`); the unchanged model: five short lives with the old file and the new end with the same weights and logs (`exp_00147/scratch/samelife147.py`); the whole dev suite on the RTX 4090: 2,495 passed, 38 skipped; the report's tables counted again by a second script: 1,566 checks over 26 tables, none failed; the code was read independently in two rounds beside the lives, and the report once (its findings were counted again and worked in; the rewritten parts were not read again).

## Deliverables

- `dev/latent_wm.py`, `dev/tests/test_latent_wm.py`.
- `00147-movement-tokens/` (`README.md`, `Makefile`, `images/`), outputs in `~/data/research/visual-motor-agent/exp_00147/`.
- `README.md` (the row, the current state), `CLAUDE.md` (the option, the result, pitfalls), `ARCHITECTURE.md` section 15, the root tables.
