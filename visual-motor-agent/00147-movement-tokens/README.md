# vm-00147: Movement Tokens, a Second Bottleneck Beside the Frame Code

**Date:** 2026-12-09
**Status:** Complete (2026-12-09; six lives, seed 1 in two runs an arm and seed 2 in one: a look, not a measurement). The code and the report each had an independent reading (sections 10 and 11); what the report's reader found was counted again and the report rewritten, and the rewritten parts were not read again.
**Source:** `exp/vm-00147` (code: `visual-motor-agent/dev/`; the lives ran `dev/latent_wm.py` as the tag holds it, see Reproduction)
**Outputs:** `~/data/research/visual-motor-agent/exp_00147/`
**Task plan:** [`../tasks/00160-movement-tokens.md`](../tasks/00160-movement-tokens.md)

## Goal

The owner (2026-12-08): "there can be multiple bottlenecks ... another set is movement ... and we for each such bottleneck have a set or subset of those 50k tokens and thus we can express what CNN sees through tokens and then use LLM to predict next frame and use those tokens to restore bottlenecks and fro bottlenecks restore original image."

We have run the core of this (vm-00134: a CNN's code of the frame and a transformer on the codes alone; vm-00135: the code rounded to levels, a small vocabulary for every number). What is new is the second bottleneck: does a movement code a cell, beside the code of what is there, make the dream hold a moving disc for longer? Asked whether to try it, the owner: "yes lets do this".

The world is the disc world slowed 4 times, the first step of the owner's time model (one tick about a millisecond), in which the dreams of our models lose slow things (vm-00141 to vm-00146).

## In short

Six lives of 240,000 ticks: vm-00135's rounded frame code without a movement code (seed 1 twice, seed 2 once) and with one (the same). A look, not a measurement.

- **By the rule set before any life: "no difference read".** The rule reads the share of the exam's new food discs held at dreamed tick 8, and that number sits at the floor for this model in the slowed world: .023, .027 and .017 without a movement code and .031, .049 and .062 with one, where a frame held still has .008 and a ruler through the last two frames .590. I had taken the number from the transformer on patches without checking where a rounded code would stand. I saw it while the lives ran, wrote it into the plan, and kept the rule.
- **What can be read is in the numbers the plan named beside the rule and in variants of them chosen afterwards.** No rule was set for them, and I had seen their interim values. Each is set against what two runs of one arm differ by.
- **Dreamed as the rule dreams (every number of the code at its most probable level), the dream without a movement code slows to a stop, and with the movement tokens a disc keeps more of its speed, on both seeds.** A dreamed food disc goes 1.0 px in the first dreamed tick (the true one 1.5); in the fifth it goes .37, .41 and .19 px without the tokens and .76, .83 and .88 with them. By dreamed tick 4 it has gone .597, .647 and .660 of its true way against .473, .486 and .398 (two runs of one arm differ by .013 and .050), and it is held for 2.86, 3.30 and 3.40 dreamed ticks against 2.47, 2.57 and 2.21 (two runs differ by 0.11 and 0.43).
- **The stop is the decoding's, not the model's (found by the independent reader of this report; counted again with a second throw).** Dreamed with dice (every number's level drawn by the chances the transformer predicts), the same weights without a movement code keep the disc moving: it has gone .825, .841 and .802 of its way by dreamed tick 4 and is held for 4.18, 4.33 and 3.75 dreamed ticks, more than the lives with the tokens have with the most probable level. Most of the lead in the pace was what the decoding costs the lives without the tokens.
- **What the tokens add with either decoding is a food disc held for longer.** With dice it is held for 4.72, 5.23 and 4.93 dreamed ticks against 4.18, 4.33 and 3.75: +0.72 on seed 1 (two runs differ by 0.15 and 0.51) and +1.18 on seed 2. At dreamed tick 8, the plan's number, now off the floor, .202, .248 and .233 of the food discs are held against .161, .166 and .142 (+.061 and +.091); the plan's rule put to these dreams reads "help" by the letter, which is no verdict: the dice were chosen after the results were known. The lead in the pace with dice is +.045 and +.077 of the way.
- **The heading of a dreamed disc is finer with the tokens too, once the pace is taken out (the reader's find; I had read "not gained").** At an equal pace a dreamed food disc is off its heading by .174 and .167 px a tick with the tokens against .253 and .250 without on seed 1, and by .240 against .290 on seed 2.
- **With the most probable level the lead in the pace is a lead in ticks of life, and it is closing; the lead in the ticks held is not.** For the food's pace and the ticks it is held, the lives with the tokens are where the others end 50,000 to 90,000 ticks earlier on seed 1 and 140,000 to 160,000 on seed 2. Over the second half the lead in the pace changes by −.076 ± .007 of the way per 100,000 ticks on seed 1 and by −.052 ± .022 on seed 2. Every life was still rising at its end; where either arm levels off is not seen.
- **Not gained or not read:** the first dreamed tick of new discs over the second half on seed 1 (.356 and .401 against .356 and .372; seed 2's life with the tokens is ahead, .314 against .256); the food discs lost outright (.011, .011 and .006 against .007, .018 and .005); the life's own next tick. At one tick of the model no life is far from copying the last frame; the gain opens as the dream is rolled on.
- **In the lives that have them, the dream's motion passes through the movement tokens** (existing checkpoints examined with the movement numbers changed at the exam only; added after I had seen interim numbers, the expectation written first). Told by the tokens that nothing moved (every movement number at its usual level), the dream stands still: a food disc has gone .003, .039 and .046 of its way by dreamed tick 4. With only the dreamed ones so, it stands still as well; with the history's replaced, the disc moves again in two lives of the three, slower and off its course. That shows the transformer takes the motion from the tokens. It does not measure what they add: such weights without their tokens do far worse than a life that never had them.
- **The movement code that ran is a compromise, and the form it replaced was far ahead while it ran.** Five forms were looked at; two sets of movement lives were stopped on the findings of an independent reader of the code. The form that ran is alive and stable; four fifths of its variance is a pattern that stands still (.78 to .80 at the end of the lives). The first form, stopped after 22,000 to 44,000 ticks because its numbers ran away, told far more of the moment and was far ahead on the exam: at 20,000 ticks a food disc had gone .358, .363 and .303 of its way by dreamed tick 4, against .102, .087 and .201 in the lives that ran and .019, .036 and .017 without a movement code. The report as I first wrote it did not say so (the reader's find).
- **Not shown:** whether the gain is movement's. The two arms differ by eight more numbers a cell, and no life was run with eight more numbers that cannot tell of movement.
- **Both arms are far from a dream that holds.** With dice the food is held in most dreams for 3.62, 3.75 and 3.00 whole ticks without the tokens and 4.12, 4.62 and 4.12 with them; the transformer on patches holds it for 5.8 in the same slowed world and the CNN that sees for 8.25. The largest effect in these files is the decoding's: for the weights without a movement code dice do more than the tokens do with either decoding.
- **The report was read independently:** an independent reader found the plan's rule applied as written and every table right by a recount of its own, and found three things that change the conclusions: the stop of the dream without a movement code is the decoding's (it dreamed the checkpoints with dice), the movement lives stopped first were far ahead on the exam, and the heading is gained once the pace is taken out; beside them a mislabelled row, a closing lead and a number of sentences that said too much. Each was counted again and the report rewritten (section 11); the rewritten parts were not read again.

## What was run

### The model

vm-00135's model (`dev/latent_wm.py --tokens 16 --levels 8`): an eye (a CNN) takes the 64 x 64 frame to a code of 4 x 4 cells with 64 numbers each, every number rounded to one of 8 levels; a hand (a mirrored CNN) paints the frame back from the code, and the two learn from that painting error alone. A causal transformer over the codes of the last 32 frames, a token a cell, gives the chances of every number's levels in the next frame's code and learns by cross-entropy. It never sees a pixel. In a dream it takes each number's most probable level, feeds the code back in as the next frame's, and the hand paints the dreamed frames.

With `--move 8 --move_gap 4` there is a second bottleneck:

```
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

  WHAT tokens of frame t ───────────────────────► HAND   ──► frame t

  WHAT tokens of frame t-4 ─┐
                            ├───────────────────► HAND 2 ──► frame t
  MOVED tokens of frame t ──┘
```

- **The movement eye** is the same kind of CNN given two frames, the present one and the one 4 ticks before, and gives 8 more numbers a cell, rounded to the same 8 levels. (4 ticks: slowed 4 times a food disc moves .375 px a tick, so 1.5 px between the two frames, a tick's way in the world not slowed.)
- **A token is then 72 numbers wide** (64 that say what is there and 8 that say how it moved), still 16 tokens a frame. The transformer predicts the levels of both kinds for the next frame, and the dream feeds both back.
- **A dreamed frame is painted from the 64 appearance numbers alone**, by the same hand as without a movement code. The movement tokens reach a dreamed frame only through what the transformer makes of them.
- **What teaches the movement eye** is a second hand: it paints the present frame from the appearance code of the frame 4 ticks before (no gradient into that code) and the present movement code. So the movement code is taught to hold what is needed to bring an old picture up to date. That painting error goes to the movement eye and the second hand only, never to the first eye, the first hand or the transformer.
- **What keeps the movement code alive:** beside the second hand's painting error the movement eye takes a penalty that holds each of its 8 numbers, before the rounding, at a mean of 0 and a spread of 1 over the ticks and cells of a batch (`InRange`, `--move_pen 1`). Without it every movement number went to an end of its range within 4,000 ticks and stayed there.
- **Without `--move` the model is vm-00135's, bit for bit** (five short lives on the CPU with the file before this work and with the file the lives ran end with the same weights and the same logs: `exp_00147/scratch/samelife147.py`; the independent reader of the code found the same with nine lives of its own on the first form's file).
- **What differs between the two arms besides the tokens:** 5,614,283 parameters against 4,201,154: the movement eye 691,688, the second hand 707,553, and 13,888 more in the transformer, whose input and output are 72 numbers wide in place of 64 (2,803,969 against 2,790,081). The first eye and the first hand are born the same and learn from the same windows in both arms (on the CPU they stay bit for bit the same through a short life: the reader's count); the transformer's weights at birth differ. The transformer's loss is a mean over a token's numbers, so with a movement code the appearance numbers carry eight ninths of it (64 of 72).

### The form of the movement eye the lives ran with

Five forms were looked at for 20,000 ticks each before the lives that count (the task plan has each with its numbers and its pass marks, which were written before each look):

1. **Nothing beside the second hand's error:** the code dies. Every movement number stood at an end of its range from before tick 4,000. My first test of the code passed all the same (the second hand learns by itself to paint a blurred present), and was replaced by a test against another moment's code (`blind` in the log).
2. **Each number read against its running average:** alive, and the lives were started on it. The independent reader of the code, working beside the lives, found the numbers underneath running away (at 20,000 ticks a number's usual value stood 4 to 10 of its own standard deviations from zero on seed 1 and 12 to 46 on seed 2: the reader's count), so that on seed 2 the code of the same frames changed under the transformer from one learning step to the next nearly as much as a tick of the world changes it. The three movement lives were stopped after 44,000 (M4), 22,000 (YM4) and 44,000 ticks (seed 2's M4). **While they ran they were far ahead of every other life on the exam** (section 7; found by the independent reader of this report).
3. **The penalty above:** alive and stable. The lives were started again. The reader's second round found the penalty met mostly by a pattern that stands still: it counts a number's 16 cells together, so a number that differs from cell to cell and is the same at every tick has a mean of 0 and a spread of 1. About nine tenths of a number's variance at 20,000 ticks was such a pattern. The lives were stopped a second time, after 20,000, 20,000 and 9,000 ticks by their logs' last rows.
4. **The penalty by the cell** (each number at each cell held at a mean of 0 and a spread of 1 over the ticks), and 5. **a penalty in two parts** (each cell's own place, and the spread pooled about it) **with an offset a cell, with and without the difference of the two frames as a third picture for the movement eye:** in all of them nothing stands still, and the code of the same frames is half to three quarters another within 100 learning steps. They failed the pass mark for a code that holds still under the transformer.

By the rule written before the fifth look, the lives ran with form 3. **So the movement tokens of this experiment are alive, stable, and mostly quiet:** section 7 gives, at every checkpoint, how much of them stands still and what the second hand loses without them. The pass marks of these looks read the code (alive, holding still) and not the exam. The forms 4 and 5 are in the code (`--move_place 1`, `--move_diff 1`), tested, and no life ran with them.

### The lives

`configs/W1_discs.json` (two food discs, two poison discs, eight dots, nothing eaten, no body: a world to watch), slowed 4 times (`--set env.slow=4`: a food disc moves .375 px a tick), 240,000 ticks, a checkpoint every 10,000.

| Life | What | Seed | Card | Started | Hours |
|---|---|---|---|---|---|
| Q4 | the rounded code alone | 1 | RTX 4090 | 2026-12-08 23:02 | 2.31 |
| YQ4 | the same again | 1 | RTX 3090 | 23:02 | 4.59 |
| Q4, seed 2 | the same | 2 | RTX 3090 | 23:02 | 4.59 |
| M4 | with the movement code | 1 | RTX 4090 | 2026-12-09 01:52 | 2.93 |
| YM4 | the same again | 1 | RTX 4090 | 01:52 | 2.93 |
| M4, seed 2 | the same | 2 | RTX 3090 | 01:52 | 4.06 |

Two runs of seed 1 an arm, because two runs of one life of this model differ by more than small gains (vm-00136), and a second seed, because one seed's difference between two arms on this exam is the seed until another shows it (vm-00122). A look, not a measurement.

### The exam

Every checkpoint is scored on the disc world's exam (`wm_measures.py` through the adapter `latent_wm.Latent`; 16 worlds of new discs, 256 starts, seed 1001), in the form for a slowed world (vm-00141): the model is shown every tick of the slowed world and dreams 64 of them, and the measures read every fourth dreamed frame. **So a "dreamed tick" below is a tick of the world not slowed, 4 ticks of the model:** by dreamed tick 8 the model has dreamed 32 frames and a food disc has gone 12 px. A disc is held if the reader finds it within 2 px of its true place. The dream takes each number's most probable level (the reference decoding, and the plan's); section 5 has the same checkpoints dreamed with dice. All scores of the lives were made on the RTX 4090 (a rounded code's dream of one stretch differs with the card and the batch, vm-00136), the first forty or so by two scoring queues at once and the rest one job at a time.

## Results

Numbers in threes are Q4, YQ4 and seed 2's Q4 (no movement code) and then M4, YM4 and seed 2's M4 (with it): the means over the 12 checkpoints of the second half of a life (130,000 to 240,000 ticks) unless another stretch is named. "Two runs differ by" is the difference between the two runs of seed 1 of one arm, without a movement code and with it.

**The dream's decoding.** Unless dice are named, a dream takes each number's most probable level: the reference decoding of this model (`mode`), and the one the plan's rule was set for. Sections 1 to 4 are read with it. Section 5 dreams the same checkpoints with dice, and changes what sections 2 to 4 mean.

### 1. By the rule set before any life: no difference read, on a number that sits at the floor

The plan's number is the share of the exam's new food discs held within 2 px at dreamed tick 8, over the second half of a life.

The food held at dreamed tick 8 (more is better).

| Life | 10k to 60k | 70k to 120k | 130k to 180k | 190k to 240k |
|---|---|---|---|---|
| Q4 | .009 | .011 | .018 | .028 |
| YQ4 | .010 | .011 | .021 | .032 |
| M4 | .013 | .019 | .024 | .037 |
| YM4 | .010 | .020 | .036 | .061 |
| Q4, seed 2 | .008 | .011 | .014 | .020 |
| M4, seed 2 | .011 | .025 | .050 | .073 |

- **The rule.** Over the second half the two lives of seed 1 with the movement code hold .031 and .049 of the food discs at dreamed tick 8 against .023 and .027 without it: +.015 between the means of two runs. On seed 2 it is .062 against .017: +.045. The two runs of seed 1 differ by .004 without the code and by .018 with it, so the yardstick is its lower bound, .03. Seed 1's difference is inside it and seed 2's is above it. The rule asks for both seeds: **"no difference read"**.
- **The number sits at the floor, and I had not checked where it would stand.** A frame held still has a food disc within 2 px at dreamed tick 8 in .008 of the cases, a ruler through the last two frames in .590 (section 2). The lives without a movement code are at .02: by dreamed tick 8 a food disc has gone 12 px, and this model's dream with the most probable level has not gone with it. I took the number from the transformer on patches, which holds .2 to .4 there in the same slowed world (vm-00144 to vm-00146); no rounded code had been run in a slowed world before. With the baseline at .02, "they cost" could not have been read at all, and "help" needed the movement lives at about .05 on both seeds.
- **I saw this while the lives ran and kept the rule.** The note is in the plan, written at 03:40 with the three lives without a movement code ended and the three with it at about 145,000, 145,000 and 50,000 ticks.
- **Everything below is read from the numbers the plan named to be read beside the verdict** (the ticks a disc is held, its pace and heading, the discs not found, the poison, the next frame, the first 60,000 ticks) **or from variants of them that I chose afterwards**: the pace read at dreamed tick 4 in place of the line through 8 ticks (section 2 says why), the finer count of the ticks held beside the whole ticks, the px gone in each dreamed tick, and the dreamed frame's pixel error at dreamed tick 8. By the plan's own forms the leads of section 3 are larger, not smaller (its table has both). **No rule was set for any of them beforehand, and I had seen their values up to 140,000 ticks when I wrote that note.** Each is set against what two runs of one arm differ by.

### 2. Where the rounded code stands in the slowed world: dreamed with the most probable level, it slows to a stop

The food held (within 2 px) by dreamed tick, the mean over 130k to 240k ticks.

| Life | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| Q4 | .997 | .764 | .402 | .197 | .099 | .052 | .032 | .023 |
| YQ4 | .999 | .803 | .439 | .204 | .098 | .053 | .036 | .027 |
| M4 | .998 | .886 | .570 | .285 | .130 | .063 | .039 | .031 |
| YM4 | 1.000 | .910 | .671 | .401 | .215 | .115 | .072 | .049 |
| Q4, seed 2 | .994 | .715 | .318 | .130 | .055 | .029 | .024 | .017 |
| M4, seed 2 | .992 | .858 | .659 | .445 | .273 | .163 | .098 | .062 |
| a ruler through the last two frames | .992 | .914 | .857 | .805 | .752 | .693 | .629 | .590 |
| the last frame held still | 1.000 | .055 | .035 | .016 | .006 | .008 | .002 | .008 |

![The discs held by dreamed tick](images/ticks.png)

*The share of the exam's discs held within 2 px by dreamed tick, over the second half of the lives.*

The way a dreamed food disc goes along its course in each dreamed tick, px (the true disc goes 1.5), over the discs found at that tick and the one before; the mean over 130k to 240k ticks.

| Life | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| Q4 | 0.96 | 0.76 | 0.60 | 0.47 | 0.37 | 0.30 | 0.30 | 0.50 |
| YQ4 | 0.99 | 0.78 | 0.61 | 0.49 | 0.41 | 0.34 | 0.34 | 0.58 |
| M4 | 0.98 | 0.89 | 0.85 | 0.81 | 0.76 | 0.73 | 0.69 | 0.69 |
| YM4 | 1.05 | 0.98 | 0.93 | 0.87 | 0.83 | 0.78 | 0.78 | 0.75 |
| Q4, seed 2 | 0.95 | 0.70 | 0.45 | 0.27 | 0.19 | 0.15 | 0.23 | 0.49 |
| M4, seed 2 | 1.04 | 1.00 | 0.95 | 0.93 | 0.88 | 0.89 | 0.84 | 0.87 |

- **Without a movement code the dreamed food disc slows down from the first dreamed tick on.** In the first dreamed tick it goes about 1.0 px of its 1.5, in the third .60, .61 and .45, in the fifth .37, .41 and .19. It is held within 2 px for 2.47, 2.57 and 2.21 dreamed ticks (counted from the first on) and in most dreams for 2.25, 2.17 and 2.00 whole ticks.
- **The later ticks of these tables flatter the lives without a movement code.** The reader looks for a disc within 8 px of its true place and reads one that is further behind at the edge of that reach. At dreamed tick 8, .579, .554 and .699 of their found food discs are read 7.5 px or more off; with the movement code .236, .211 and .251; at dreamed tick 4 no more than .010 in any life. So the pace is read here at dreamed tick 4 (the px behind at that tick as a share of the 6 px a food disc has gone), the project's usual pace (a line through dreamed ticks 1 to 8) is given beside it, and the way gone in each tick is read up to tick 5.
- **Read without that reach, it stops** (a count of mine after the independent reading, which had made the same count: `scratch/ticks147.py`, the last six checkpoints of every life; the disc is looked for within 16 px of its place in the last real frame, so one that stands still is never out of reach).

The px a dreamed food disc has gone along its course from its place in the last real frame, by dreamed tick (the true disc: 6, 12, 18 and 24 px), read within 16 px of that place; the mean over 190k to 240k ticks. In brackets the share read at 15 px or more, where the reach cuts the reading off (with dice it does so after dreamed tick 8).

| Life | Most probable level: by dreamed tick 4 | 8 | 12 | 16 | Dice: by dreamed tick 4 | 8 |
|---|---|---|---|---|---|---|
| Q4 | 3.23 (.00) | 4.64 (.00) | 5.23 (.01) | 5.38 (.13) | 4.99 (.01) | 9.41 (.03) |
| YQ4 | 3.20 (.00) | 4.71 (.01) | 5.51 (.03) | 5.67 (.17) | 5.10 (.01) | 9.61 (.02) |
| M4 | 3.71 (.00) | 6.78 (.01) | 9.42 (.02) | 11.01 (.37) | 5.20 (.01) | 9.72 (.03) |
| YM4 | 4.15 (.00) | 7.60 (.00) | 10.52 (.05) | 10.74 (.57) | 5.35 (.01) | 10.21 (.02) |
| Q4, seed 2 | 2.55 (.00) | 3.28 (.00) | 3.49 (.01) | 3.44 (.05) | 4.80 (.00) | 8.82 (.01) |
| M4, seed 2 | 4.01 (.00) | 7.52 (.00) | 10.33 (.13) | 10.48 (.66) | 5.21 (.00) | 10.11 (.01) |

How much the dreamed picture changes between two dreamed ticks, as a share of how much the world's picture does (the mean absolute change of a pixel; no reader), dreamed with the most probable level; the mean over 190k to 240k ticks.

| Life | Dreamed tick 1 | 4 | 8 | 12 | 16 |
|---|---|---|---|---|---|
| Q4 | .69 | .40 | .24 | .15 | .10 |
| YQ4 | .70 | .41 | .29 | .20 | .14 |
| M4 | .67 | .50 | .42 | .38 | .35 |
| YM4 | .73 | .58 | .52 | .48 | .46 |
| Q4, seed 2 | .78 | .32 | .15 | .08 | .04 |
| M4, seed 2 | .77 | .55 | .47 | .43 | .40 |

- By dreamed tick 16 the true food disc has gone 24 px. Without a movement code the dreamed one has gone 5.38, 5.67 and 3.44 px in all: .81, .80 and .64 px a tick over the first four dreamed ticks and .04, .04 and −.01 over ticks 13 to 16. Counted without any reader, the dreamed picture changes between dreamed ticks 15 and 16 by .10, .14 and .04 of what the world's picture changes in a tick (.69, .70 and .78 at the first dreamed tick). With the movement code the picture still changes by .35, .46 and .40 of the world's at dreamed tick 16 (the disc's own px there are cut off by the reach of 16 px).
- **For scale, the same slowed world in other models:** the transformer on patches with a window of 16 ticks holds the food in most dreams for 5.83 whole ticks over its last quarter (vm-00144, seed 1), and the CNN that sees with 16 frames for 8.25 over its second half (vm-00143, seed 1); the rounded code without a movement code, dreamed with the most probable level, for 2.25, 2.17 and 2.00. **That is this decoding's figure, not the model's:** dreamed with dice the same weights hold the food for 3.62, 3.75 and 3.00 whole ticks (section 5).

### 3. Dreamed with the most probable level, a disc keeps more of its speed with the movement tokens, on both seeds

The means over 130,000 to 240,000 ticks (12 checkpoints).

| | Q4 | YQ4 | M4 | YM4 | M less Q, seed 1 | two runs of seed 1 differ by (Q; M) | Q4, seed 2 | M4, seed 2 | M less Q, seed 2 | by more than the two runs' largest on both seeds |
|---|---|---|---|---|---|---|---|---|---|---|
| The food held at dreamed tick 8 | .023 | .027 | .031 | .049 | +.015 | .004; .018 | .017 | .062 | +.045 | no |
| The food held in most dreams for, whole ticks | 2.25 | 2.17 | 2.83 | 3.17 | +0.79 | 0.08; 0.33 | 2.00 | 3.25 | +1.25 | yes, better |
| The food: dreamed ticks held from the first on (the finer count) | 2.47 | 2.57 | 2.86 | 3.30 | +0.56 | 0.11; 0.43 | 2.21 | 3.40 | +1.19 | yes, better |
| The food not found at all at dreamed tick 8 | .007 | .018 | .011 | .011 | −.002 | .011; .000 | .005 | .006 | +.000 | no |
| The food: share of the true way gone by dreamed tick 4 | .473 | .486 | .597 | .647 | +.143 | .013; .050 | .398 | .660 | +.261 | yes, better |
| The food: share of the true way gone, by the line through dreamed ticks 1 to 8 | .398 | .415 | .564 | .614 | +.183 | .017; .050 | .320 | .644 | +.324 | yes, better |
| The food: off its heading by, px a tick | .259 | .270 | .205 | .227 | −.048 | .011; .023 | .265 | .300 | +.035 | no |
| The food: heading off by, degrees | 24.9 | 25.6 | 14.3 | 16.4 | −9.9 | 0.7; 2.1 | 30.7 | 22.5 | −8.2 | yes, better |
| The food: read at the edge of the reader's reach (7.5 px or more off) at dreamed tick 8 | .579 | .554 | .236 | .211 | −.343 | .025; .025 | .699 | .251 | −.448 | yes, better |
| The poison held at dreamed tick 8 | .018 | .015 | .020 | .023 | +.005 | .003; .003 | .017 | .023 | +.006 | yes, better |
| The poison held in most dreams for, whole ticks | 2.75 | 2.75 | 3.00 | 3.00 | +0.25 | 0.00; 0.00 | 2.75 | 3.00 | +0.25 | yes, better |
| The poison: dreamed ticks held from the first on (the finer count) | 2.68 | 2.76 | 2.88 | 3.11 | +0.27 | 0.08; 0.23 | 2.66 | 3.15 | +0.49 | yes, better |
| The poison not found at all at dreamed tick 8 | .002 | .002 | .000 | .001 | −.001 | .001; .001 | .000 | .003 | +.002 | no |
| The poison: share of the true way gone by dreamed tick 4 | .104 | .122 | .170 | .225 | +.084 | .018; .054 | .102 | .233 | +.131 | yes, better |
| The poison: share of the true way gone, by the line through dreamed ticks 1 to 8 | .084 | .093 | .134 | .178 | +.068 | .009; .043 | .077 | .190 | +.113 | yes, better |
| The poison: off its heading by, px a tick | .083 | .084 | .085 | .097 | +.008 | .001; .012 | .077 | .094 | +.017 | no |
| The poison: heading off by, degrees | 73.4 | 72.8 | 58.6 | 51.7 | −17.9 | 0.6; 6.9 | 74.6 | 51.5 | −23.1 | yes, better |
| The first dreamed tick (4 ticks of the model): skill against copying the last real frame | .356 | .372 | .356 | .401 | +.014 | .016; .044 | .256 | .314 | +.058 | no |
| The dreamed frame at dreamed tick 8: skill against copying the last real frame | .203 | .220 | .343 | .376 | +.148 | .018; .033 | .165 | .366 | +.202 | yes, better |

![The way a dreamed disc goes in each dreamed tick](images/pace.png)

*The px a dreamed disc goes along its course in each of the first five dreamed ticks, over the second half of the lives; the dashed line is the true disc.*

- **The food's pace.** By dreamed tick 4 a dreamed food disc has gone .597 and .647 of its true way with the movement code against .473 and .486 without (+.143, where two runs differ by .013 and .050), and on seed 2 .660 against .398. In the fifth dreamed tick it still goes .76 and .83 px against .37 and .41, and .88 against .19 on seed 2. The first dreamed tick is the same in both arms (.96 to 1.05 px): with this decoding, what the movement tokens add is that the disc goes on.
- **The ticks held.** A food disc is held from the first dreamed tick on for 2.86 and 3.30 ticks against 2.47 and 2.57 (+0.56; two runs differ by 0.11 and 0.43), and on seed 2 for 3.40 against 2.21. In whole ticks, as the plan named them: 2.83 and 3.17 against 2.25 and 2.17, and 3.25 against 2.00. On seed 1 the lead in the ticks held is not much larger than what the two runs with the movement code differ by between themselves. The lead in the pace is the clear one there: 2.9 times the larger difference between two runs of one arm (5.2 times on seed 2, by seed 1's yardstick, the only one there is). Two runs an arm: clear for a look, no more.
- **A count without the reader agrees.** The dreamed frame at dreamed tick 8, held against the real one, is better than copying the last real frame by a skill of .343, .376 and .366 with the movement code and .203, .220 and .165 without: +.148 on seed 1 (two runs differ by .018 and .033) and +.202 on seed 2. The lead in the ticks held is there in 16 of the exam's 16 worlds on seed 1 (the means of two runs) and in 16 on seed 2.
- **The poison**, which is half as fast, hardly moves in any dream: by dreamed tick 4 it has gone .104 and .122 of its way without the code and .170 and .225 with it (+.084; two runs differ by .018 and .054), on seed 2 .102 and .233. It is held for 2.88 and 3.11 ticks against 2.68 and 2.76 (+0.27; two runs differ by 0.08 and 0.23), and for 3.15 against 2.66. On seed 1 the poison's lead is thin: about one and a half times what the two runs with the code differ by in the pace, and hardly more than that difference in the ticks held.
- **Checkpoint by checkpoint** the life with the movement code is ahead of its baseline at all 12 checkpoints of the second half in the pace of the food and of the poison and in the ticks either is held, in all three pairs. That alone says little: of the two runs with the movement code, one is ahead of the other at all 12 checkpoints as well (the last column). The checkpoints of a life are not independent; what counts is the size of a lead against the size of two runs' difference, and the standard errors say how steady a difference is over the second half of these lives, not how sure it is for another life.

Checkpoint by checkpoint over 130k to 240k ticks: the mean difference ± its standard error over the 12 checkpoints.

| | M4 less Q4 | YM4 less YQ4 | M4 less Q4, seed 2 | YQ4 less Q4 | YM4 less M4 |
|---|---|---|---|---|---|
| The food: share of the true way gone by dreamed tick 4 | +.124 ± .014 | +.162 ± .005 | +.261 ± .009 | +.013 ± .008 | +.050 ± .006 |
| The food: share of the true way gone, by the line through dreamed ticks 1 to 8 | +.166 ± .013 | +.200 ± .006 | +.324 ± .008 | +.017 ± .009 | +.050 ± .006 |
| The food: dreamed ticks held from the first on (the finer count) | +0.40 ± 0.04 | +0.73 ± 0.06 | +1.19 ± 0.03 | +0.11 ± 0.04 | +0.43 ± 0.06 |
| The food: off its heading by, px a tick | −.054 ± .010 | −.043 ± .006 | +.035 ± .009 | +.011 ± .005 | +.023 ± .003 |
| The poison: share of the true way gone by dreamed tick 4 | +.066 ± .008 | +.102 ± .006 | +.131 ± .007 | +.018 ± .007 | +.054 ± .005 |
| The poison: dreamed ticks held from the first on (the finer count) | +0.20 ± 0.02 | +0.35 ± 0.02 | +0.49 ± 0.03 | +0.08 ± 0.02 | +0.23 ± 0.02 |
| The first dreamed tick (4 ticks of the model): skill against copying the last real frame | +.001 ± .003 | +.028 ± .003 | +.058 ± .003 | +.016 ± .002 | +.044 ± .003 |
| The dreamed frame at dreamed tick 8: skill against copying the last real frame | +.140 ± .006 | +.155 ± .005 | +.202 ± .005 | +.018 ± .007 | +.033 ± .003 |

![The six lives by their ticks](images/lives.png)

*The six lives on the exam by their ticks (seed 1 above, seed 2 below): the plan's number with the ruler, the ticks a food disc is held, the share of its way a food disc has gone by dreamed tick 4, and its heading in px a tick. A small dot is a checkpoint, a line the means of six.*

**Videos:** `exp_00147/videos/tokens_new_discs.mp4` (seed 1: Q4 and M4) and `tokens_new_discs_s2.mp4` (seed 2): the world, the dream without a movement code and the dream with it, side by side, from the weights at 240,000 ticks, both dreamed with the most probable level; four stretches of the exam fixed by rule, 16 watched ticks and 64 dreamed ones, the true places outlined. A frame is a tick of the slowed world (4 to a dreamed tick of the tables). A video shows one dream of each stretch, made in a batch of four, which is not the batch behind the tables (vm-00136). No video was made of a dream with dice.

### 4. Since when, how far ahead, and a lead in the pace that is closing

The means over 10,000 to 60,000 ticks (6 checkpoints).

| | Q4 | YQ4 | M4 | YM4 | M less Q, seed 1 | two runs of seed 1 differ by (Q; M) | Q4, seed 2 | M4, seed 2 | M less Q, seed 2 | by more than the two runs' largest on both seeds |
|---|---|---|---|---|---|---|---|---|---|---|
| The food: dreamed ticks held from the first on (the finer count) | 1.13 | 1.22 | 1.49 | 1.44 | +0.28 | 0.09; 0.05 | 1.16 | 1.74 | +0.58 | yes, better |
| The food: share of the true way gone by dreamed tick 4 | .051 | .080 | .209 | .184 | +.131 | .029; .025 | .061 | .310 | +.249 | yes, better |
| The food: off its heading by, px a tick | .102 | .114 | .116 | .114 | +.007 | .012; .002 | .124 | .190 | +.067 | no |
| The poison: dreamed ticks held from the first on (the finer count) | 2.26 | 2.34 | 2.31 | 2.29 | −0.00 | 0.07; 0.01 | 2.28 | 2.43 | +0.14 | no |
| The poison: share of the true way gone by dreamed tick 4 | .015 | .029 | .040 | .025 | +.011 | .015; .015 | .007 | .057 | +.050 | no |
| The first dreamed tick (4 ticks of the model): skill against copying the last real frame | .132 | .174 | .230 | .219 | +.071 | .042; .011 | .134 | .265 | +.130 | yes, better |

The food: share of the true way gone by dreamed tick 4 (more is better).

| Life | 10k to 60k | 70k to 120k | 130k to 180k | 190k to 240k |
|---|---|---|---|---|
| Q4 | .051 | .254 | .407 | .540 |
| YQ4 | .080 | .297 | .437 | .535 |
| M4 | .209 | .465 | .569 | .626 |
| YM4 | .184 | .461 | .605 | .690 |
| Q4, seed 2 | .061 | .246 | .363 | .433 |
| M4, seed 2 | .310 | .562 | .641 | .678 |

The food: dreamed ticks held from the first on (the finer count) (more is better).

| Life | 10k to 60k | 70k to 120k | 130k to 180k | 190k to 240k |
|---|---|---|---|---|
| Q4 | 1.13 | 1.68 | 2.21 | 2.73 |
| YQ4 | 1.22 | 1.84 | 2.38 | 2.76 |
| M4 | 1.49 | 2.25 | 2.67 | 3.06 |
| YM4 | 1.44 | 2.24 | 2.94 | 3.65 |
| Q4, seed 2 | 1.16 | 1.68 | 2.07 | 2.34 |
| M4, seed 2 | 1.74 | 2.69 | 3.22 | 3.57 |

The first six checkpoints over which a life with the movement code is at the level its seed's baseline has over 190k to 240k ticks (the mean of the two runs on seed 1).

| | The baseline's level, seed 1 | M4 is there over | YM4 | The baseline's level, seed 2 | M4, seed 2 |
|---|---|---|---|---|---|
| The food: share of the true way gone by dreamed tick 4 | .537 | 120k to 170k | 100k to 150k | .433 | 30k to 80k |
| The food: dreamed ticks held from the first on (the finer count) | 2.74 | 140k to 190k | 120k to 170k | 2.34 | 50k to 100k |
| The poison: share of the true way gone by dreamed tick 4 | .125 | 100k to 150k | 80k to 130k | .114 | 50k to 100k |
| The poison: dreamed ticks held from the first on (the finer count) | 2.77 | 120k to 170k | 80k to 130k | 2.70 | 50k to 100k |
| The first dreamed tick (4 ticks of the model): skill against copying the last real frame | .374 | not reached | 110k to 160k | .261 | 10k to 60k |

- **The lead is there from the first stretch on**, and in the first 60,000 ticks the movement lives are ahead at the first dreamed tick too (.230 and .219 against .132 and .174 on seed 1, where two runs differ by .042; .265 against .134 on seed 2).
- **By the stretches of seed 1** the food has gone .13, .19, .17 and .12 more of its way by dreamed tick 4 with the movement code (the means of two runs), and is held for 0.28, 0.48, 0.52 and 0.61 ticks longer. On seed 2 the leads by the four stretches are .25, .32, .28, .24 of the way and 0.58, 1.01, 1.15, 1.24 ticks.
- **The lead in the pace is at its largest in the second stretch and has been closing since** (the independent reader's point; the table of section 5 has the lines). Over the second half it changes by −.076 ± .007 of the way per 100,000 ticks on seed 1 and by −.052 ± .022 on seed 2 (a line through the 12 checkpoints), while the lead in the ticks held still grows (+0.17 ± 0.05 and +0.17 ± 0.08 ticks per 100,000). So the lead in the pace is a lead in ticks of life: the lives without a movement code get to the same pace later.
- **In ticks of life** (the table above, by the middles of the windows): for the food's pace and the ticks it is held, a life with the movement code is at the level its seed's baseline has over its last 60,000 ticks 50,000 to 90,000 ticks earlier on seed 1 and 140,000 to 160,000 ticks earlier on seed 2. At the first dreamed tick the two runs of seed 1 do not agree (one never reaches the baseline's last level, the other is there 80,000 ticks earlier).
- **At an equal pace the lives with the movement code hold the food no longer** (section 6's table): at the checkpoints where a food disc has gone .40 to .50 of its way by dreamed tick 4 it is held for 2.25, 2.23 and 2.06 dreamed ticks with the code and for 2.41, 2.42 and 2.36 without. With this decoding the gain in the ticks held is the gain in the pace.
- **Every life was still rising at 240,000 ticks** (the last stretch is the best of each in the pace and the ticks held). So nothing here says where either arm levels off, or whether the baseline would get to the same place with more ticks.

### 5. The same checkpoints dreamed with dice (the independent reader's find; counted again with a second throw)

The report as the reader got it named this as the first next step and had not run it. The reader ran it: every checkpoint of the second half of the six lives, and those at 60,000 and 120,000 ticks, dreamed with dice in place of each number's most probable level (`latent_wm.py score --decode draw`: every number's level drawn by the chances the transformer predicts, temperature 1; one throw; the RTX 4090; `exp_00147/review/gpu/draw/`). To count it again I made a second throw of every checkpoint of all six lives (`--dice 2`, `scratch/dice147.sh`: the second half on the RTX 4090, the first on the RTX 3090; `exp_00147/dice/throw2/`). No life was started; the weights, the exam and the scoring are the lives' own. **The decoding was chosen after every number above was known, so nothing in this section is a verdict.**

The means over 130k to 240k ticks (12 checkpoints), dreamed with each number's most probable level (the lives' own scores) and with dice (the mean of two throws of every checkpoint).

| | Dream | Q4 | YQ4 | M4 | YM4 | M less Q, seed 1 | two runs of seed 1 differ by (Q; M) | Q4, seed 2 | M4, seed 2 | M less Q, seed 2 | two throws of one life differ by, at most |
|---|---|---|---|---|---|---|---|---|---|---|---|
| The food: share of the true way gone by dreamed tick 4 | most probable | .473 | .486 | .597 | .647 | +.143 | .013; .050 | .398 | .660 | +.261 | - |
| The food: share of the true way gone by dreamed tick 4 | dice | .825 | .841 | .871 | .884 | +.045 | .016; .013 | .802 | .879 | +.077 | .003 |
| The food: dreamed ticks held from the first on (the finer count) | most probable | 2.47 | 2.57 | 2.86 | 3.30 | +0.56 | 0.11; 0.43 | 2.21 | 3.40 | +1.19 | - |
| The food: dreamed ticks held from the first on (the finer count) | dice | 4.18 | 4.33 | 4.72 | 5.23 | +0.72 | 0.15; 0.51 | 3.75 | 4.93 | +1.18 | 0.08 |
| The food held in most dreams for, whole ticks | most probable | 2.25 | 2.17 | 2.83 | 3.17 | +0.79 | 0.08; 0.33 | 2.00 | 3.25 | +1.25 | - |
| The food held in most dreams for, whole ticks | dice | 3.62 | 3.75 | 4.12 | 4.62 | +0.69 | 0.12; 0.50 | 3.00 | 4.12 | +1.12 | 0.25 |
| The food held at dreamed tick 8 | most probable | .023 | .027 | .031 | .049 | +.015 | .004; .018 | .017 | .062 | +.045 | - |
| The food held at dreamed tick 8 | dice | .161 | .166 | .202 | .248 | +.061 | .006; .045 | .142 | .233 | +.091 | .015 |
| The food not found at all at dreamed tick 8 | most probable | .007 | .018 | .011 | .011 | −.002 | .011; .000 | .005 | .006 | +.000 | - |
| The food not found at all at dreamed tick 8 | dice | .057 | .066 | .066 | .055 | −.001 | .009; .012 | .050 | .034 | −.016 | .009 |
| The food: off its heading by, px a tick, by the line through dreamed ticks 1 to 4 | most probable | .265 | .259 | .198 | .203 | −.061 | .007; .005 | .305 | .289 | −.016 | - |
| The food: off its heading by, px a tick, by the line through dreamed ticks 1 to 4 | dice | .416 | .397 | .363 | .311 | −.070 | .018; .052 | .511 | .434 | −.077 | .014 |
| The poison: share of the true way gone by dreamed tick 4 | most probable | .104 | .122 | .170 | .225 | +.084 | .018; .054 | .102 | .233 | +.131 | - |
| The poison: share of the true way gone by dreamed tick 4 | dice | .599 | .558 | .566 | .700 | +.055 | .042; .134 | .596 | .662 | +.066 | .030 |
| The poison: dreamed ticks held from the first on (the finer count) | most probable | 2.68 | 2.76 | 2.88 | 3.11 | +0.27 | 0.08; 0.23 | 2.66 | 3.15 | +0.49 | - |
| The poison: dreamed ticks held from the first on (the finer count) | dice | 3.98 | 3.97 | 4.02 | 4.77 | +0.42 | 0.01; 0.75 | 3.82 | 4.68 | +0.87 | 0.14 |
| The poison held at dreamed tick 8 | most probable | .018 | .015 | .020 | .023 | +.005 | .003; .003 | .017 | .023 | +.006 | - |
| The poison held at dreamed tick 8 | dice | .138 | .138 | .140 | .214 | +.039 | .001; .074 | .131 | .200 | +.069 | .021 |
| The first dreamed tick (4 ticks of the model): skill against copying the last real frame | most probable | .356 | .372 | .356 | .401 | +.014 | .016; .044 | .256 | .314 | +.058 | - |
| The first dreamed tick (4 ticks of the model): skill against copying the last real frame | dice | .364 | .383 | .375 | .406 | +.018 | .019; .031 | .225 | .292 | +.068 | .005 |
| The dreamed frame at dreamed tick 8: skill against copying the last real frame | most probable | .203 | .220 | .343 | .376 | +.148 | .018; .033 | .165 | .366 | +.202 | - |
| The dreamed frame at dreamed tick 8: skill against copying the last real frame | dice | .378 | .392 | .439 | .477 | +.073 | .014; .038 | .336 | .435 | +.100 | .006 |

![The two decodings of the dream](images/dice.png)

*The food held by dreamed tick and the px a dreamed food disc goes in each dreamed tick, over the second half of the lives: dreamed with dice (solid) and with the most probable level (dashed; its px are drawn up to dreamed tick 5, where the reader's reach begins to cut in). Seed 1: the means of its two runs.*

The food held (within 2 px) by dreamed tick, dreamed with dice; the mean over 130k to 240k ticks and two throws.

| Life | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| Q4 | .990 | .875 | .674 | .499 | .376 | .281 | .214 | .161 |
| YQ4 | .992 | .892 | .702 | .526 | .381 | .283 | .218 | .166 |
| M4 | .992 | .919 | .752 | .582 | .443 | .340 | .262 | .202 |
| YM4 | .995 | .937 | .816 | .656 | .512 | .396 | .306 | .248 |
| Q4, seed 2 | .979 | .796 | .599 | .429 | .320 | .243 | .184 | .142 |
| M4, seed 2 | .983 | .874 | .750 | .600 | .469 | .371 | .294 | .233 |

The way a dreamed food disc goes along its course in each dreamed tick, px (the true disc goes 1.5), dreamed with dice; the mean over 130k to 240k ticks and two throws.

| Life | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| Q4 | 1.30 | 1.24 | 1.19 | 1.15 | 1.14 | 1.11 | 1.11 | 1.11 |
| YQ4 | 1.31 | 1.27 | 1.22 | 1.19 | 1.17 | 1.15 | 1.13 | 1.15 |
| M4 | 1.35 | 1.32 | 1.27 | 1.23 | 1.20 | 1.17 | 1.14 | 1.14 |
| YM4 | 1.36 | 1.33 | 1.29 | 1.26 | 1.24 | 1.23 | 1.21 | 1.20 |
| Q4, seed 2 | 1.29 | 1.22 | 1.17 | 1.12 | 1.11 | 1.11 | 1.11 | 1.13 |
| M4, seed 2 | 1.31 | 1.33 | 1.31 | 1.29 | 1.29 | 1.28 | 1.25 | 1.26 |

- **With dice the dream without a movement code does not stop.** A dreamed food disc goes 1.30, 1.31 and 1.29 px in the first dreamed tick and still 1.11, 1.15 and 1.13 in the eighth; read from its place in the last real frame (section 2's table) it has gone 9.41, 9.61 and 8.82 px by dreamed tick 8, where the true disc has gone 12 and the dream with the most probable level 4.64, 4.71 and 3.28. By dreamed tick 4 it has gone .825, .841 and .802 of its way (with the most probable level .473, .486 and .398), and it is held for 4.18, 4.33 and 3.75 dreamed ticks (2.47, 2.57 and 2.21). The plan's number leaves the floor: .161, .166 and .142 of the food discs are held at dreamed tick 8 (.023, .027 and .017).
- **So the stop of section 2 belongs to the decoding.** The weights that lived without a movement code hold the disc's speed in the chances they predict; a dream that takes each number's most probable level throws most of it away. My reading of why, not tested: in the slowed world about four numbers in ten of a frame's code change their level at a tick, and the most probable level is wrong for nearly as many (section 7's log table: at the end of Q4's life for .354 of the code's numbers, where .388 change): for most numbers that are about to change, "as now" is still the likeliest single level. A dream made of most probable levels then moves too little at every tick and soon not at all; dice let a share of the numbers change.
- **The lives without a movement code, dreamed with dice, are ahead of the lives with it dreamed with the most probable level:** in the pace (.825, .841 and .802 of the way by dreamed tick 4 against .597, .647 and .660), in the ticks held (4.18, 4.33 and 3.75 against 2.86, 3.30 and 3.40) and in the plan's number (.161, .166 and .142 against .031, .049 and .062). Most of the lead in the pace that section 3 reads is what a change of decoding gives the lives without a movement code.
- **What the movement tokens add when both arms are dreamed with dice:**
  - the pace: .871, .884 and .879 of the way by dreamed tick 4 against .825, .841 and .802: +.045 on seed 1 (two runs differ by .016 and .013) and +.077 on seed 2;
  - the ticks held: 4.72, 5.23 and 4.93 against 4.18, 4.33 and 3.75: +0.72 on seed 1 (two runs differ by 0.15 and 0.51) and +1.18 on seed 2; in whole ticks 4.12, 4.62 and 4.12 against 3.62, 3.75 and 3.00;
  - the food at dreamed tick 8: .202, .248 and .233 against .161, .166 and .142: +.061 (two runs differ by .006 and .045) and +.091;
  - the dreamed frame at dreamed tick 8, against copying: .439, .477 and .435 against .378, .392 and .336: +.073 (two runs differ by .014 and .038) and +.100;
  - the poison: 4.02, 4.77 and 4.68 dreamed ticks held against 3.98, 3.97 and 3.82: +0.42 on seed 1, where the two runs with the code differ by 0.75 (nothing read), and +0.87 on seed 2.
- **So with either decoding the lives with the movement tokens hold a food disc for longer:** by about half a dreamed tick to a tick on seed 1, where the two runs with the code differ by nearly as much, and by more than a tick on seed 2. In the pace the tokens' lead with dice is a third of what it is with the most probable level.
- **The plan's rule put to the dice dreams, for what that is worth:** seed 1 +.061 and seed 2 +.091 against a yardstick of .045 (what the two runs with the movement code differ by): "help" by the letter. By each throw alone: the reader's +.059 and +.086 against a yardstick of .052 ("help"), mine +.064 and +.097 against a yardstick of .039 ("help"). It is not the plan's verdict: the plan's dream takes the most probable level, the dice were chosen after the results were known, and on seed 1 the lead is not far above a yardstick that is itself the difference of two runs.
- **By the life's ticks** (my throw, which has every checkpoint):

The food: share of the true way gone by dreamed tick 4, dreamed with dice (one throw of every checkpoint).

| Life | 10k to 60k | 70k to 120k | 130k to 180k | 190k to 240k |
|---|---|---|---|---|
| Q4 | .227 | .691 | .804 | .848 |
| YQ4 | .293 | .691 | .819 | .862 |
| M4 | .456 | .788 | .861 | .884 |
| YM4 | .432 | .781 | .871 | .899 |
| Q4, seed 2 | .244 | .696 | .801 | .806 |
| M4, seed 2 | .613 | .878 | .883 | .874 |

The food: dreamed ticks held from the first on (the finer count), dreamed with dice (one throw of every checkpoint).

| Life | 10k to 60k | 70k to 120k | 130k to 180k | 190k to 240k |
|---|---|---|---|---|
| Q4 | 1.50 | 3.14 | 4.01 | 4.41 |
| YQ4 | 1.71 | 3.22 | 4.12 | 4.49 |
| M4 | 2.25 | 3.84 | 4.45 | 5.02 |
| YM4 | 2.19 | 3.86 | 5.00 | 5.54 |
| Q4, seed 2 | 1.52 | 3.04 | 3.65 | 3.83 |
| M4, seed 2 | 2.79 | 4.36 | 4.81 | 5.07 |

The lead of the lives with the movement code (M less Q) over the two stretches of the second half, and its change per 100,000 ticks by a line through the 12 checkpoints (± its standard error; the checkpoints of a life are not independent).

| | Dream | Seed 1: 130k to 180k | 190k to 240k | change per 100,000 ticks | Seed 2: 130k to 180k | 190k to 240k | change per 100,000 ticks |
|---|---|---|---|---|---|---|---|
| The food: share of the true way gone by dreamed tick 4 | most probable | +.166 | +.120 | −.076 ± .007 | +.278 | +.245 | −.052 ± .022 |
| The food: share of the true way gone by dreamed tick 4 | dice | +.055 | +.035 | −.037 ± .008 | +.085 | +.069 | −.021 ± .017 |
| The food: dreamed ticks held from the first on (the finer count) | most probable | +0.51 | +0.61 | +0.17 ± 0.05 | +1.15 | +1.24 | +0.17 ± 0.08 |
| The food: dreamed ticks held from the first on (the finer count) | dice | +0.66 | +0.77 | +0.15 ± 0.08 | +1.15 | +1.21 | +0.12 ± 0.12 |
| The food held at dreamed tick 8 | most probable | +.011 | +.019 | +.017 ± .008 | +.035 | +.054 | +.036 ± .010 |
| The food held at dreamed tick 8 | dice | +.057 | +.066 | +.011 ± .009 | +.093 | +.089 | −.004 ± .005 |

- With dice the tokens' lead in the pace is large early and shrinks with the life: +.185, +.094, +.054, +.036 of the way by the four stretches on seed 1 and +.368, +.182, +.082, +.069 on seed 2. The lead in the ticks held does not shrink: +0.62, +0.67, +0.65, +0.83 and +1.27, +1.32, +1.16, +1.24 ticks. In the first 60,000 ticks the lives without a movement code go .227, .293 and .244 of the way with dice and the lives with it .456, .432 and .613.
- **What dice cost.** More food discs are lost outright at dreamed tick 8 (.057, .066 and .050 without the code and .066, .055 and .034 with it, against .007, .018 and .005 and .011, .011 and .006 with the most probable level); the sideways drift is larger (.416, .397 and .511 and .363, .311 and .434 px a tick by the line through four dreamed ticks against .265, .259 and .305 and .198, .203 and .289), though a dream that moves has more to drift with (section 6); on seed 2 the first dreamed tick is a little worse (.225 and .292 against .256 and .314), on seed 1 not. A dream with dice is one of the futures the model holds possible (vm-00125).
- **Two throws agree.** Over the second half the means of a life by the two throws differ by no more than the table's last column says. The reader also dreamed the last checkpoint at temperature .7 and found the leads about the same (its count, one checkpoint, not counted again).
- **For scale again:** with dice the food is held in most dreams for 3.62, 3.75 and 3.00 whole ticks without the movement code and for 4.12, 4.62 and 4.12 with it, where the transformer on patches has 5.83 and the CNN that sees 8.25 (both with their own reference decodings; whether the transformer on patches gains from dice in the slowed world has not been looked at).

### 6. What is not gained, what cannot be read, and what I had read wrongly

- **The plan's number and the poison at dreamed tick 8** are at the floor in both arms with the most probable level (section 1). The poison is held at dreamed tick 8 in .018, .015 and .017 of the cases without the code and in .020, .023 and .023 with it, where a frame held still has .018: a difference of .005, larger than what two runs differ by (.003) and too near the floor to say anything.
- **The heading is better with the movement code once the pace is taken out, on both seeds (the independent reader's find; I had read "not gained").** In px a tick at equal ticks of life (the sideways drift of a dreamed disc that keeps its course, by the line through 8 dreamed ticks) the food is better with the code on seed 1 (.205 and .227 against .259 and .270; two runs differ by .011 and .023) and worse on seed 2 (.300 against .265), and I had read nothing from two seeds that disagree. In degrees it is better in every life with the code (14.3, 16.4 and 22.5 against 24.9, 25.6 and 30.7), which I had put down to the pace: the angle is the sideways drift over the dreamed speed, so a faster disc has the smaller angle for the same drift. But px a tick go with the pace the other way round: a disc that does not move does not drift (in the exam of section 8 the dream that stands still is off its heading by .145, .142 and .165 px a tick, "better" than any life). So at equal ticks of life neither unit is the heading alone. Three readings that take the pace out agree on both seeds:

The checkpoints of each life at which a dreamed food disc has gone .40 to .50 of its way by dreamed tick 4 (all 24 checkpoints looked at): the means over them.

| Life | Checkpoints | Off its heading, px a tick (the line through 8 dreamed ticks) | The same by the line through 4 | The first dreamed tick to the side, px | Dreamed ticks held |
|---|---|---|---|---|---|
| Q4 | 4 | .253 | .263 | .312 | 2.41 |
| YQ4 | 5 | .250 | .251 | .291 | 2.42 |
| M4 | 6 | .174 | .188 | .264 | 2.25 |
| YM4 | 4 | .167 | .185 | .253 | 2.23 |
| Q4, seed 2 | 5 | .290 | .321 | .397 | 2.36 |
| M4, seed 2 | 3 | .240 | .256 | .329 | 2.06 |

The checkpoints of each life at which a dreamed food disc has gone .50 to .60 of its way by dreamed tick 4 (all 24 checkpoints looked at): the means over them.

| Life | Checkpoints | Off its heading, px a tick (the line through 8 dreamed ticks) | The same by the line through 4 | The first dreamed tick to the side, px | Dreamed ticks held |
|---|---|---|---|---|---|
| Q4 | 5 | .297 | .285 | .323 | 2.77 |
| YQ4 | 6 | .291 | .265 | .293 | 2.76 |
| M4 | 6 | .196 | .193 | .253 | 2.66 |
| YM4 | 3 | .211 | .202 | .251 | 2.65 |
| Q4, seed 2 | 0 | - | - | - | - |
| M4, seed 2 | 5 | .275 | .273 | .328 | 2.63 |

  - **At an equal pace** (the tables above: the checkpoints of each life at which the food has gone the same share of its way): off its heading by .174 and .167 px a tick with the code against .253 and .250 without on seed 1, and .240 against .290 on seed 2, at .40 to .50 of the way; .196 and .211 against .297 and .291 at .50 to .60 (seed 2's life without a code never gets there). The two runs of one arm differ by .003 to .015 in these cells.
  - **At the first dreamed tick alone,** when neither arm has fallen behind yet (both go about 1.0 px): to the side by .256 and .243 px with the code against .312 and .291 on seed 1 (two runs differ by .021 and .014) and by .330 against .388 on seed 2, over the second half.
  - **By the line through dreamed ticks 1 to 4 only,** before the reader's reach cuts in, at equal ticks of life: .198 and .203 against .265 and .259 on seed 1 and .289 against .305 on seed 2. "Worse on seed 2" came from the line through 8 ticks, which runs through the ticks the reach cuts off and sets discs that go .66 of their way beside discs that go .40.
  - With dice, at a nearly equal pace, the lives with the code drift less as well (.363, .311 and .434 px a tick against .416, .397 and .511; section 5's table).
- **"The next frame" of a slowed exam is a dream of 4 ticks of the model (the independent reader's find).** The exam of a slowed world gives the measures every fourth dreamed frame (`wm_measures.Fine`), so the rows that the report given to the reader called "next frame" are the first dreamed tick of the tables, 4 ticks of the model; they are named so now. The dream by ticks of the model (my count, `scratch/ticks147.py`, the last six checkpoints):

The dream with the most probable level by ticks of the model (4 to a dreamed tick of the other tables): the skill of the dreamed frame against copying the last real frame; the mean over 190k to 240k ticks (6 checkpoints).

| Life | 1 | 2 | 3 | 4 (the tables' first dreamed tick) | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|---|---|
| Q4 | .097 | .262 | .332 | .369 | .394 | .351 | .237 | .058 |
| YQ4 | .109 | .275 | .344 | .379 | .404 | .358 | .247 | .076 |
| M4 | .069 | .240 | .320 | .362 | .421 | .428 | .370 | .150 |
| YM4 | .108 | .276 | .365 | .413 | .470 | .475 | .410 | .175 |
| Q4, seed 2 | −.156 | .083 | .198 | .261 | .322 | .279 | .178 | .062 |
| M4, seed 2 | −.080 | .143 | .253 | .310 | .388 | .423 | .381 | .180 |

  - At one tick of the model neither arm is far from copying the last frame (.097, .109 and −.156 without the code, .069, .108 and −.080 with it), and both lives of seed 2 are worse than copying. The tokens' lead opens as the dream is rolled on: at 16 ticks of the model .428, .475 and .423 against .351, .358 and .279, at 64 .150, .175 and .180 against .058, .076 and .062.
- **The first dreamed tick of new discs** over the second half: .356 and .401 against .356 and .372 on seed 1, inside what two runs differ by (.044); on seed 2 the life with the code is ahead, .314 against .256. One seed of two: not read as a gain.
- **Food discs not found at all** at dreamed tick 8 (vm-00146's lesson: the numbers above are counts over the discs found): .007, .018 and .005 without the code, .011, .011 and .006 with it. No difference; with dice more are lost in both arms, again alike (section 5).
- **The life's own next tick** (from the logs, section 7): the picture of the next tick is as far from the real one in both arms (over the last 10,000 ticks 7.32 and 7.28 grey levels a pixel without the code against 7.51 and 7.25 with it on seed 1, where copying the last frame has 8.73; 6.85 against 6.66 on seed 2, where copying has 8.51), and the predictor's most probable level is wrong for about as many of the appearance numbers. So at one tick of the model neither the life's own picture nor the exam's new discs (the table above) show a gain; the gain is in the dream rolled on.

### 7. The movement code the lives had: alive, stable, four fifths of its variance a pattern that stands still; and the form that was stopped first

The movement code by the life's ticks (64 windows of the life's own frames at each checkpoint).

| Tick | The share of a movement number's variance that stands still: M4 | YM4 | M4, seed 2 | The second hand's error with every movement number at its usual level, over its error as trained: M4 | YM4 | M4, seed 2 |
|---|---|---|---|---|---|---|
| 10000 | .96 | .96 | .97 | 1.7 | 1.7 | 1.5 |
| 20000 | .91 | .91 | .91 | 2.6 | 2.6 | 2.4 |
| 40000 | .85 | .85 | .86 | 3.6 | 3.6 | 3.8 |
| 60000 | .82 | .83 | .83 | 4.4 | 4.4 | 4.6 |
| 120000 | .79 | .79 | .82 | 5.8 | 5.6 | 5.8 |
| 180000 | .79 | .79 | .80 | 6.1 | 6.0 | 6.5 |
| 240000 | .78 | .78 | .80 | 6.4 | 6.4 | 6.9 |

![The movement code by the life's ticks](images/code.png)

From the lives' logs (the mean of the 10 rows up to the tick; a painting error is the mean squared error of a pixel in 0 to 1).

| Life | Tick | The code's painting error | The second hand's, with the frame's own movement code | With another moment's | The earlier picture alone | Appearance numbers: wrong of changing | Movement numbers: wrong of changing | The life's picture against copy, rms a pixel |
|---|---|---|---|---|---|---|---|---|
| Q4 | 60000 | .00014 | - | - | - | .275 of .289 | - | 8.31 against 8.72 |
| Q4 | 240000 | .00003 | - | - | - | .354 of .388 | - | 7.32 against 8.73 |
| YQ4 | 60000 | .00016 | - | - | - | .254 of .269 | - | 8.17 against 8.72 |
| YQ4 | 240000 | .00004 | - | - | - | .331 of .366 | - | 7.28 against 8.73 |
| M4 | 60000 | .00014 | .00077 | .00372 | .00424 | .278 of .293 | .218 of .222 | 8.05 against 8.72 |
| M4 | 240000 | .00003 | .00054 | .00402 | .00432 | .361 of .394 | .280 of .295 | 7.51 against 8.73 |
| YM4 | 60000 | .00015 | .00077 | .00371 | .00423 | .277 of .291 | .217 of .222 | 8.11 against 8.72 |
| YM4 | 240000 | .00003 | .00055 | .00401 | .00432 | .353 of .388 | .273 of .294 | 7.25 against 8.73 |
| Q4, seed 2 | 60000 | .00017 | - | - | - | .252 of .267 | - | 7.98 against 8.51 |
| Q4, seed 2 | 240000 | .00003 | - | - | - | .338 of .377 | - | 6.85 against 8.51 |
| M4, seed 2 | 60000 | .00017 | .00067 | .00342 | .00400 | .245 of .262 | .223 of .236 | 7.67 against 8.51 |
| M4, seed 2 | 240000 | .00003 | .00047 | .00364 | .00411 | .327 of .368 | .266 of .299 | 6.66 against 8.51 |

- **Mostly a standing pattern.** At 10,000 ticks .96 of a movement number's variance lies between its cells' own means (it differs from cell to cell and is the same at every tick); the share falls to .82 or .83 by 60,000 ticks and to .78, .78 and .80 at the end. So about a fifth of the code's variance tells of the moment (counted on the levels after the rounding, in place of the numbers before it, the share that stands still at the end is .74 to .76: the independent reader's count, not made again).
- **What moves does tell of the frame pair.** With the frame's own movement code the second hand paints the present frame from a picture 4 ticks old with an error of .00054, .00055 and .00047 at the end of the lives; with another moment's code .00402, .00401 and .00364; with no code at all (the old picture alone) .00432, .00432 and .00411. With every movement number at its cell's usual level its error is 6.4, 6.4 and 6.9 times its error as trained (the table above; 1.5 to 1.7 times at 10,000 ticks).
- **Stable under the transformer.** The same frames coded again after one more learning step differ in .004 to .013 of the movement numbers and after 100 steps in .057 to .074 (the appearance numbers: .011 to .021 and .072 to .107), at 60,000, 120,000, 180,000 and 240,000 ticks of the three lives (`stable147.py`, kept in `exp_00147/cells/stable_<life>.log`; a tick of the world changes .23 to .31 of the movement numbers). As the code reader cautioned, a code that mostly stands still passes this cheaply.
- **The transformer mostly says "as now" for the movement numbers, as for the others:** at the end of M4's life its most probable level is wrong for .280 of the movement numbers where .295 change at a tick, and for .361 of the appearance numbers where .394 change.
- **The first eye and hand do the same in both arms:** the code's own painting error differs between the arms by no more than between two runs of one arm.
- **What the movement eye says of a frame in which nothing moved (the independent reader's count, read more narrowly here; my count on the lives' own frames, `scratch/still147.py`).**

The movement eye given a frame twice (a pair in which nothing moved) beside the pairs of the life (64 windows of the life's own frames at each checkpoint). The usual level of a cell-number is its most frequent level over the life's pairs.

| Life | Tick | Cell-numbers at their usual level: the life's pairs | the still pairs | Cell-numbers to which a frame's still pair gives the level the life's pair gives | The same with the still pair of another moment (the standing pattern alone) | Two pairs of the life at different moments | Of the 128 cell-numbers, those whose most frequent level with a still pair is the usual level |
|---|---|---|---|---|---|---|---|
| M4 | 20000 | .591 | .862 | .606 | .574 | .477 | 122 |
| M4 | 60000 | .467 | .679 | .501 | .429 | .360 | 116 |
| M4 | 120000 | .440 | .616 | .479 | .394 | .335 | 113 |
| M4 | 240000 | .440 | .580 | .485 | .383 | .335 | 115 |
| YM4 | 20000 | .594 | .842 | .607 | .573 | .479 | 120 |
| YM4 | 60000 | .473 | .679 | .503 | .439 | .366 | 108 |
| YM4 | 120000 | .440 | .607 | .477 | .394 | .336 | 110 |
| YM4 | 240000 | .438 | .569 | .480 | .383 | .334 | 106 |
| M4, seed 2 | 20000 | .605 | .848 | .624 | .580 | .480 | 123 |
| M4, seed 2 | 60000 | .490 | .664 | .518 | .441 | .378 | 113 |
| M4, seed 2 | 120000 | .481 | .611 | .496 | .419 | .368 | 113 |
| M4, seed 2 | 240000 | .475 | .570 | .494 | .398 | .359 | 110 |

  - Given a frame twice, a pair in which nothing moved, the movement eye gives .485, .480 and .494 of the cell-numbers the level it gives them for the life's own pair (at 240,000 ticks). Most of that is the standing pattern: the still pair of another moment agrees with the life's pair in .383, .383 and .398 of them, and two pairs of the life at different moments in .335, .334 and .359. So what a frame's still pair shares with its own pair beyond the pattern is about a tenth of the levels (.102, .097 and .096; .09 to .10 over the last six checkpoints): that much of the code goes with the present frame and not with what moved. The reader had read this count as half of the code describing the present frame; set against another moment's it is a tenth.
  - For 115, 106 and 110 of the 128 cell-numbers, the level the eye gives most often to a still pair is that cell-number's usual level over the life's pairs: the usual level is the code's word for "nothing moved" (section 8).
  - **No life tells "movement" from "eight more numbers a cell to read and predict".** The two arms differ by eight more numbers a cell, and the transformer may gain from having them whatever they hold. The control is a life whose movement eye is given the frame twice, or a code 72 numbers wide and no movement eye (`--code 72`); neither was run.
- **The form that was stopped first was far ahead on the exam while it ran (the independent reader's find; the report given to the reader did not say it).** The first movement lives (form 2: each number read against its running average) had been scored at some of their checkpoints before they were stopped, and the reader scored the rest with the source those lives ran (one checkpoint has both scores: every disc is in the same place, and 28 of the summary's 3,358 numbers differ, all of them pixel errors of dreamed frames from the seventh digit on, as between two scores of one checkpoint on one card).

The food: share of the true way gone by dreamed tick 4, at the first checkpoints: the first stopped movement lives (form 2), the movement lives that ran (form 3) and the lives without a movement code.

| Tick | Form 2, stopped: M4 | YM4 | M4, seed 2 | Form 3, as run: M4 | YM4 | M4, seed 2 | No movement code: Q4 | YQ4 | Q4, seed 2 |
|---|---|---|---|---|---|---|---|---|---|
| 10000 | .218 | .198 | .145 | .026 | .023 | .039 | .009 | .024 | .006 |
| 20000 | .358 | .363 | .303 | .102 | .087 | .201 | .019 | .036 | .017 |
| 30000 | .393 | - | .407 | .167 | .149 | .319 | .031 | .058 | .034 |
| 40000 | .477 | - | .479 | .269 | .219 | .405 | .058 | .086 | .073 |

  - At 20,000 ticks a dreamed food disc has gone .358, .363 and .303 of its way by dreamed tick 4 in the stopped lives, .102, .087 and .201 in the lives that ran and .019, .036 and .017 without a movement code. The ticks held say the same (1.84, 1.82 and 1.69 against 1.23, 1.21 and 1.47 and 1.02, 1.13 and 1.03), and so do the first dreamed tick (.312, .287 and .276 against .180, .171 and .246 and .089, .135 and .099) and the dreamed frame at dreamed tick 8 (.175, .170 and .156 against .068, .069 and .131 and .043, .050 and .063).
  - The lives that ran reach the level at which the stopped lives were last scored (.477 at 40,000 ticks, .363 at 20,000 ticks, .479 at 40,000 ticks, for M4, YM4 and seed 2's M4) at 100,000, 70,000 and 70,000 ticks; the lives without a movement code at 180,000, 120,000 and 220,000. So the form that ran was 30,000 to 60,000 ticks behind the form that was stopped, as far as the stopped lives go.
  - That form told far more of the moment: of its movement levels' variance .290 and .127 stood still at 20,000 and 40,000 ticks on seed 1 and .026 and .019 on seed 2, against .891 and .818, and .895 and .839, in the lives that ran (the reader's count, `review/form2_levels.py`; not counted again).
  - **Why it was stopped stands, and what it would have done later is not known.** Its raw numbers were running away, and on seed 2 the code of the same frames changed under the transformer nearly as much as a tick of the world changes it; on seed 1 the code reader's own count had it as stable as the appearance code at 20,000 ticks. It was ahead on the unstable seed too.
  - The forms 4 and 5, which also failed the pass mark for a code that holds still, show no such lead (the reader's scores of the short looks' checkpoints at 20,000 ticks on seeds 1 and 2, the RTX 3090, not counted again: .088 and .076 of the way with form 4, .091 and .078 with form 5, .069 and .215 with the difference picture, against form 3's .092 and .147 and form 2's .379 on seed 1). So changing under the transformer is not what put form 2 ahead.
  - **My pass marks for the short looks read the code (alive, stable) and never the exam,** though the exam's scores of the first stopped lives and of form 2's short look were at hand when I chose the form.

### 8. The exam with the movement numbers changed (mine; added after I had seen interim numbers; no new life)

A lead of the movement lives could come through what the tokens tell the transformer, or from something else that differs between the arms. To see whether the transformer reads the tokens, the last six checkpoints of each movement life were examined again with the movement numbers changed at the exam only (`ablate147.py`; the weights, the exam, the card and the scoring are the lives' own; the most probable level). I wrote the modes and my expectation into the plan at 03:48, before any of it ran and after I had seen the lives' numbers up to 140,000 ticks.

- `usual level`: every movement number, in the real history and in every dreamed code fed back, stands at its cell's most frequent level. The standing pattern stays; what tells of the moment goes. **This is not "no news":** for most cell-numbers the usual level is the level the movement eye gives a frame in which nothing moved (section 7), so tokens at their usual level say, in the code's own words, that nothing moved.
- `usual level in the dreamed codes only`: the real history keeps its movement numbers; the dreamed ones are replaced as above before they are fed back.
- `usual level in the history only`: the other way round; the dreamed movement numbers are the transformer's own.
- `another stretch's`: the real history's movement numbers are those of another stretch of the exam (wrong news); the dreamed ones are the transformer's own.

The means over 190k to 240k ticks (6 checkpoints) of M4: as the life was scored, with its movement numbers changed at the exam only, and the lives of the same seed without a movement code.

| | M4, as scored | M4, usual level | M4, usual level in the dreamed codes only | M4, usual level in the history only | M4, another stretch's | Q4 | YQ4 |
|---|---|---|---|---|---|---|---|
| The food: dreamed ticks held from the first on (the finer count) | 3.06 | 0.99 | 1.18 | 1.14 | 1.09 | 2.73 | 2.76 |
| The food: share of the true way gone by dreamed tick 4 | .626 | .003 | .060 | .102 | .075 | .540 | .535 |
| The food: share of the true way gone, by the line through dreamed ticks 1 to 8 | .597 | .069 | .093 | .216 | .228 | .463 | .465 |
| The food: off its heading by, px a tick | .210 | .145 | .135 | .412 | .460 | .289 | .291 |
| The food not found at all at dreamed tick 8 | .011 | .004 | .001 | .044 | .091 | .011 | .026 |
| The poison: dreamed ticks held from the first on (the finer count) | 2.94 | 2.38 | 2.48 | 2.41 | 2.43 | 2.71 | 2.83 |
| The poison: share of the true way gone by dreamed tick 4 | .192 | .006 | .038 | .015 | .038 | .107 | .143 |
| The first dreamed tick (4 ticks of the model): skill against copying the last real frame | .362 | .023 | .159 | .035 | .003 | .369 | .379 |

The means over 190k to 240k ticks (6 checkpoints) of YM4: as the life was scored, with its movement numbers changed at the exam only, and the lives of the same seed without a movement code.

| | YM4, as scored | YM4, usual level | YM4, usual level in the dreamed codes only | YM4, usual level in the history only | YM4, another stretch's | Q4 | YQ4 |
|---|---|---|---|---|---|---|---|
| The food: dreamed ticks held from the first on (the finer count) | 3.65 | 1.13 | 1.26 | 2.08 | 1.88 | 2.73 | 2.76 |
| The food: share of the true way gone by dreamed tick 4 | .690 | .039 | .080 | .428 | .384 | .540 | .535 |
| The food: share of the true way gone, by the line through dreamed ticks 1 to 8 | .663 | .085 | .107 | .449 | .419 | .463 | .465 |
| The food: off its heading by, px a tick | .232 | .142 | .140 | .377 | .441 | .289 | .291 |
| The food not found at all at dreamed tick 8 | .010 | .003 | .004 | .015 | .032 | .011 | .026 |
| The poison: dreamed ticks held from the first on (the finer count) | 3.22 | 2.47 | 2.67 | 2.63 | 2.65 | 2.71 | 2.83 |
| The poison: share of the true way gone by dreamed tick 4 | .260 | .024 | .081 | .075 | .096 | .107 | .143 |
| The first dreamed tick (4 ticks of the model): skill against copying the last real frame | .413 | .129 | .218 | .231 | .182 | .369 | .379 |

The means over 190k to 240k ticks (6 checkpoints) of M4, seed 2: as the life was scored, with its movement numbers changed at the exam only, and the life of the same seed without a movement code.

| | M4, seed 2, as scored | M4, seed 2, usual level | M4, seed 2, usual level in the dreamed codes only | M4, seed 2, usual level in the history only | M4, seed 2, another stretch's | Q4, seed 2 |
|---|---|---|---|---|---|---|
| The food: dreamed ticks held from the first on (the finer count) | 3.57 | 1.14 | 1.32 | 2.25 | 2.04 | 2.34 |
| The food: share of the true way gone by dreamed tick 4 | .678 | .046 | .102 | .462 | .420 | .433 |
| The food: share of the true way gone, by the line through dreamed ticks 1 to 8 | .668 | .087 | .117 | .507 | .472 | .357 |
| The food: off its heading by, px a tick | .310 | .165 | .165 | .432 | .493 | .287 |
| The food not found at all at dreamed tick 8 | .008 | .005 | .003 | .019 | .030 | .005 |
| The poison: dreamed ticks held from the first on (the finer count) | 3.23 | 2.41 | 2.62 | 2.62 | 2.58 | 2.70 |
| The poison: share of the true way gone by dreamed tick 4 | .264 | .020 | .077 | .087 | .089 | .114 |
| The first dreamed tick (4 ticks of the model): skill against copying the last real frame | .310 | .092 | .202 | .178 | .136 | .261 |

- **The check of the script:** with nothing changed (`none`) its dream loop gives the lives' own scores. Of the 4 checkpoints scored that way, 27 of the 13,432 numbers of their summaries differ, all of them pixel errors of dreamed frames, from the seventh digit on: the summed squared error of 8 of the 16,384 dreamed frames differs, by 147 squared grey levels at the most (a pixel or two a grey level off). The places of the discs, from which everything here is counted, are the same in all of them. A checkpoint scored a second time by the lives' own scoring differs from its first score in the same way (`exp_00147/ablate/plain/`): it is the card, not the script.
- **Told by the tokens that nothing moved, the dream stands still.** With every movement number at its usual level a dreamed food disc has gone .003, .039 and .046 of its way by dreamed tick 4 (as scored .626, .690 and .678), is held for about one dreamed tick, and the first dreamed tick is hardly better than copying the last frame (skill .023, .129 and .092).
- **The motion is carried from dreamed tick to dreamed tick by the movement tokens the transformer feeds itself.** With the real history left as it is and only the dreamed movement numbers put at their usual level, the dream stands still as well (.060, .080 and .102 of the way by dreamed tick 4).
- **The history's movement tokens set the direction.** With the history's movement numbers at their usual level, or another stretch's, the transformer makes movement tokens of its own and the disc moves again in two lives of the three, more slowly and off its course; in M4 it hardly moves. By dreamed tick 4 the food has gone .102, .428 and .462 of its way with the usual level in the history and .075, .384 and .420 with another stretch's numbers. The heading is off by .38 to .46 px a tick in the two seed-1 lives (as scored .21 and .23), on seed 2 by .432 and .493 (as scored .310), and with another stretch's numbers .091 and .032 of the food discs are not found at all at dreamed tick 8 (as scored .011 and .010), on seed 2 .030 (as scored .008). On seed 2 the disc then goes as far as in the life without a movement code (.433).
- **The reader's own form of the test agrees:** with the history's movement numbers replaced by the movement eye's code of a still pair (the reader's scores of three checkpoints of each life, the RTX 3090) the food has gone .115, .437 and .463 of its way by dreamed tick 4, where my `usual level in the history only` has .110, .446 and .464 at the same checkpoints.
- **What this shows, and what it does not.** In the lives with a movement code, the dream's motion passes through the movement tokens: the transformer has learnt to read how far a disc goes from them. It does not show how much the tokens add over a life without them: weights that lived with real movement tokens are here given tokens they never saw together with those frames, and they do far worse than the lives that never had a movement code (the caution I wrote beforehand). The comparison of the two arms in sections 3 to 5 is the measure of the gain; this section says the gain is not something beside the tokens.
- **Against my expectation** (two chances in three that the usual level takes most of the lead away; another stretch's numbers worse than the usual level): the usual level takes away far more than the lead. Another stretch's numbers are worse than the usual level in the heading and in the discs lost in all three lives; in the pace and the ticks held they are better, since with them the disc does move, and at the first dreamed tick they are better in two lives of three.

### 9. Cost

| Life | Parameters: eye, hand, predictor, movement eye, second hand | Hours | Card |
|---|---|---|---|
| Q4 | 705,568, 705,505, 2,790,081 | 2.31 | RTX 4090 |
| YQ4 | 705,568, 705,505, 2,790,081 | 4.59 | RTX 3090 |
| M4 | 705,568, 705,505, 2,803,969, 691,688, 707,553 | 2.93 | RTX 4090 |
| YM4 | 705,568, 705,505, 2,803,969, 691,688, 707,553 | 2.93 | RTX 4090 |
| Q4, seed 2 | 705,568, 705,505, 2,790,081 | 4.59 | RTX 3090 |
| M4, seed 2 | 705,568, 705,505, 2,803,969, 691,688, 707,553 | 4.06 | RTX 3090 |

- The lives ran beside each other and beside the scoring, so the hours are not timings. A life with the movement code alone on the RTX 4090 ran 36.7 ticks a second in the second short look (the form with running averages); no life of either arm was timed alone in its final form.
- A score of one checkpoint takes about 40 seconds on either card, with dice as well: the 144 scores of my second throw took about 50 minutes on the two cards together.

### 10. The code, read independently while the lives ran

An independent reader went through the changed code beside the lives, in two rounds (the returned reports and the reader's scripts: `exp_00147/review_code/`).

- **Round 1, on the form with running averages:** no leak and no index mistake (what learns from what: by reading and by 11 deliberate breakages, all caught; a life on the CPU with every window checked against the world made again). Without `--move` the model is the earlier one bit for bit (nine short lives). It found the fault that stopped the first movement lives (form 2 above), two tests that could not see what they were named for (the log's `blind`; what a movement life gives its model, where eight breakages passed), a dream that could move the running averages, and that 13,888 of the extra parameters are in the transformer, which the plan had not said. The tests were rewritten and the averages are gone.
- **Round 2, on the form with the penalty:** the arithmetic right, nothing leaks, the first fault gone (a 1% growth of the raw numbers changes .010 of the levels where it had changed .14 to .52). It found the pattern that stands still (form 3 above), which none of my pass marks could see, the penalty's gradient 5 to 100 times the second hand's in the movement eye, and one more breakage that a test let pass (written since). Of 36 breakages one passed.
- **Not read by the reader:** the forms by the cell (4 and 5), and the file as the lives ran it, in which form 3 is the default again and the forms by the cell are options. That file gives the same weights and the same log as the file the reader read in round 2 (`scratch/sameform147.py`, a short life on the CPU with each).

### 11. The report, read independently

A second independent reader was given the report (the version kept as `exp_00147/scratch/README_before_review.md`), the plan with its dated copies, the code, the six lives and my scripts, and was asked to find what is wrong or overstated. Its returned text is `exp_00147/review/report.md` (saved by me word for word: the reader's own write of the file was refused by its tool), its scripts and scores are in `exp_00147/review/`.

- **Found right:** the plan's rule applied as written and the verdict ("no difference read": its own recount gives the same six numbers); the times of the plan's copies against the lives' and the scores'; every table recounted from the arrays by its own code, the ticks-ahead table, the logs and the ablation among them, none wrong; its own scores of two checkpoints on the RTX 4090 with every disc in the same place; the pace read at dreamed tick 4 sound, and the cautious choice (read without the reach the leads are larger); nothing hidden from a count over the found; the two arms like for like (its own short lives; the first eye and hand track each other across the arms); section 10 a fair account of the code reader's reports.
- **Found, and changed here** (each counted again by me before it was written; the sections named hold the counts):
  1. **The stop of the dream without a movement code is the decoding's** (section 5; the reader's dice, my second throw). The report had said "this model's dream slows to a stop" and "a model that otherwise loses" the motion; with dice the same weights keep the disc moving, and most of the lead in the pace was the decoding's. What stays with both decodings is the food held for longer.
  2. **The movement lives that were stopped first were far ahead on the exam,** which the report did not say (section 7). "A code that tells more of the moment and holds still was not found" is rewritten.
  3. **The heading is gained too,** once the pace is taken out (section 6); "the pace counted again" is withdrawn.
  4. **The tables' "next frame" is a dream of 4 ticks of the model** (section 6); the rows are renamed, and "the gain is in the dream of new discs, not in the next tick of the life's own" is rewritten: the split is one tick against a dream rolled on.
  5. **The lead in the pace has been closing since the second stretch** (sections 4 and 5), which "In short" had not said.
  6. **The exam's `usual level` is the code of "nothing moved", not the absence of news** (sections 7 and 8), and **no life tells movement from eight more numbers a cell** (section 7 and Limits). The reader's ground for the second, that half of the movement levels describe the present frame, I count as a tenth once another moment's frame is set beside it (section 7); the missing control stands either way.
  7. **Sentences:** "beyond doubt" for a lead of 2.9 times two runs' difference; the variants of the plan's numbers named as variants; the finer count set beside other models' whole ticks; the poison's lead on seed 1 thin; "the disc moves again" true of two lives of three; "four fifths of its spread" is a share of the variance; the figure for the runaway numbers was my later count and is replaced by the code reader's; the first forty scores or so were made by two followers at once (no number changes); the predictor's loss is a mean over a token's 72 numbers, so the appearance numbers carry eight ninths of it.
- **Not counted again by me,** and marked so where they are quoted: the stopped form's share of variance that stands still, the short looks' scores at 20,000 ticks, the dream at temperature .7.
- **The reader could not check, and neither did I:** whether the universal model's own reference decoding (`pair`) loses a slow disc in the same way in the slowed lives of vm-00141 to vm-00146 (Next, 1); the stopped form past 40,000 ticks and the control life (both need new lives).
- **The parts rewritten after the reading were not read again.**

## Against the readings set before any life

- **The number and its rule** were applied as written: "no difference read" (section 1). Seed 1 is inside the yardstick (+.015 against .03); seed 2 is above it (+.045).
- **Read beside it, as the plan listed them** (the dream with the most probable level, as the plan has it):
  - the whole ticks the food is held in most dreams: 2.83, 3.17 and 3.25 with the movement code against 2.25, 2.17 and 2.00;
  - the poison at dreamed tick 8: at the floor in both arms;
  - the pace of a dreamed food disc, the way gone by dreamed tick 8 as a share of the true way (the line through 8 ticks): .564, .614 and .644 against .398, .415 and .320, with the later ticks flattering the lives without the code (section 2);
  - its heading in px a tick, as the plan has it (the line through 8 ticks, at equal ticks of life): better on seed 1, worse on seed 2; with the pace taken out, better on both seeds (section 6);
  - the discs not found at all at dreamed tick 8: no difference;
  - next-frame skill on new discs (in a slowed exam the first dreamed tick, 4 ticks of the model): no difference read on seed 1 over the second half, ahead on seed 2 (.314 against .256);
  - the first 60,000 ticks apart: the movement lives are ahead in the pace and at the first dreamed tick on both seeds.
- **The mechanism, from the logs:** the second hand's error is an eighth of the stale picture's at the end of the lives (.00054 against .00432) and 18 times the code's own painting error (.00003); .295 of the movement numbers change their level at a tick against .394 of the appearance numbers (M4, the last 10,000 ticks).
- **A split of the exam's cases:** none was made by me; the independent reader counted the exam's 16 worlds apart (section 3).
- **Added while the lives ran, both with their time in the plan:** the note that the rule's number sits at the floor (03:40), and the exam with the movement numbers changed (03:48, with my expectation, before any of it ran).
- **Added after the independent reading of the report, none with a rule:** the dreams with dice (the reader's throw and a second of mine, section 5), the dream by ticks of the model and read from the last real place (sections 2 and 6), the heading at an equal pace (section 6), the movement eye given a frame twice and the first stopped lives on the exam (section 7).

## My expectations (written in the task plan before any life)

- **"The movement eye learns (the second painting error at most one and a half times the code's own)":** the eye learns, and the mark was the wrong one. The second hand paints from a picture 4 ticks old and 8 numbers a cell; its error stays 18 times the code's own. What shows that the eye learns is the error with another moment's code, 7 times the error with the frame's own.
- **"Help one chance in three, no difference read a little under one in two, cost one in five":** by the rule, no difference read: the outcome I held most likely, for a reason I had not foreseen (the number at the floor).
- **"If there is a gain I expect it in the pace of a dreamed disc more than in its heading, and no gain at the next frame":** right about the order with the most probable level, where the pace gains most; wrong that the heading would not gain (at an equal pace it is finer with the code on both seeds). For the first dreamed tick: no gain read on seed 1 over the second half; ahead in the first 60,000 ticks on both seeds, and on seed 2 over the second half as well (.314 against .256).
- **"The predictor already has 32 frames of codes from which a speed can be worked out"** was my reason for not being more hopeful. The dice bear it out in part: without a movement code the predictor does hold a slow disc's speed in the chances it predicts (the disc goes .825, .841 and .802 of its way by dreamed tick 4 when they are drawn from), and the most probable level hides it. The tokens add to what is held all the same, and section 8 shows that the lives with the code take the motion from the tokens.

## What it says

- **The owner's idea, in its first test: the transformer uses a second bottleneck for movement, and its dream holds a moving disc a little longer for it.** With a movement code a cell, predicted and fed back as tokens beside the code of what is there, a dreamed food disc is held for about half a dreamed tick to a good tick longer, whichever way the dream is decoded (on seed 1 that lead is not much more than what two runs of one arm differ by; on seed 2 it is over a tick), and its heading is finer at an equal pace. In the lives that have the tokens the dream's motion passes through them.
- **The larger effect in these files is how the dream is decoded.** With every number at its most probable level the rounded code's dream of a slow world stalls, and the tokens look like what keeps a disc moving (a lead in the pace of 2.9 to 5.2 times what two runs differ by). With dice the same weights without a movement code hold the food for 4.18, 4.33 and 3.75 dreamed ticks where they held it for 2.47, 2.57 and 2.21, and the tokens' lead in the pace shrinks to a third. The independent reader found this; my report had named the test and drawn its conclusions without it.
- **By the rule I set beforehand it is "no difference read",** because the rule reads a number that neither arm reaches with the plan's decoding. The gain is read from numbers the plan named without a rule, from variants of them, and from a decoding chosen afterwards; I had seen interim values. I give all of it and leave the weighing to the owner.
- **Neither arm has a dream that holds.** With dice and the tokens the food is held in most dreams for 4.12, 4.62 and 4.12 whole ticks; the transformer on patches holds it for 5.8 in the same world and the CNN that sees for 8.25. The experiment does not say what movement tokens would add to a model that already dreams the slowed world well.
- **The movement code was a compromise, and the form it replaced did better while it ran.** The form that ran is stable and mostly stands still. The form the lives first ran with told far more of the moment and was 30,000 to 60,000 ticks ahead of it on the exam at the 20,000 to 40,000 ticks to which it was scored; it was stopped because its numbers ran away and its code changed under the transformer on one seed, and what it would have done later is not known. I chose between the forms by pass marks that read the code and not the exam.
- **Whether the gain is movement's is not shown.** The two arms differ by eight more numbers a cell, most of whose variance is a pattern that stands still, and no life had eight more numbers a cell that cannot tell of movement.
- **For the plan's "What it decides":** by the rule this is the second case ("the predictor's limit is not what it is told about movement"). The readings beside the rule say that what the transformer is told about movement does change how long its dream holds a disc, by a little, and that how the dream is drawn from its predictions changes it by more.

## Next, for the owner's word

1. **Dice in the slowed lives of the transformer on patches** (no new life, no new code; a few minutes a checkpoint): vm-00144's and vm-00145's checkpoints dreamed with vm-00125's dice (`wm_measures.py score --decode drawp` and `drawp0.7`) beside their `pair` scores. `pair` takes each pixel's most probable value as `mode` takes each number's most probable level, so what vm-00141 to vm-00146 read as "the dream loses slow things" may be the decoding's in part there too. My recommendation for the first step: it is cheap, and it bears on five experiments.
2. **The control this experiment lacks** (two to three lives of 240,000 ticks, 2.3 to 4.6 hours each; no new code for the first form): the rounded code with 72 numbers a cell and no movement eye (`--code 72`), or the movement eye given the frame twice (a few lines). It says whether the tokens' gain is movement's or eight more numbers'.
3. **The first form again, held in range** (new code, small; short looks first, read on the exam as well as on the code): each number against its running average told most of the moment and was far ahead while it ran; what failed was that the numbers underneath ran away. A bound on those numbers, or the averages frozen after a while, with the exam's pace beside the stability mark.
4. **The movement code in the frame-code model that dreams best** (new lives; a little new code): the unrounded code with vm-00138's loss on dreamed ticks holds a food disc for 9 ticks in the world not slowed, and has never run in the slowed world. `--move` with an unrounded code is built and tested; with `--ahead` it is refused today. Two lives an arm of 240,000 ticks; a life with the loss on dreamed ticks runs at about 12 ticks a second (5.6 hours).
5. **Longer lives** (no new code): both arms were still rising at 240,000 ticks; 480,000 ticks would say whether they meet.
6. **Movement in the universal model** (the owner's word of 2026-11-30: "movement vectors as an input"): a movement channel in the patch tokens. The largest step; this experiment is its first evidence that a transformer takes motion from such tokens when it has them, and step 1 says first how much of the slowed world's loss is the decoding's there.
7. **The masking line's next life** (thinned ticks alone as a mask, vm-00146's proposal) stands as it was.

## Limits

- **Three lives an arm:** two runs of seed 1 and one of seed 2. A look, not a measurement. Every "more than two runs differ by" on seed 2 borrows seed 1's yardstick.
- **The readings that carry the result had no rule set beforehand,** and I had seen their interim values when I said they would carry it. The rule that was set reads a number at the floor.
- **The dice were chosen after every result was known,** by the reader of the report: one temperature (1), two throws of every checkpoint of the second half and one of the first, the first half of my throw on the other card.
- **No life tells movement from eight more numbers a cell** (section 7): the control was not run.
- **One form of the movement code,** four fifths of its variance a pattern that stands still, and not the form that did best while it ran; one gap between its two frames (4 ticks); 8 numbers a cell; a code rounded to 8 levels; one world, slowed 4 times.
- **Both arms were still rising at their end.** Where either levels off is not known.
- **The reader.** It looks for a disc within 8 px, which flatters the slower dream from dreamed tick 6 on (section 2). It forgives a disc repainted to another size (vm-00145); both arms paint with the same eye and hand, and the painted sizes were not looked at.
- **No split of the exam's cases** by the disc's size, by a neighbour or by the frame's edge was made, the lives' own worlds were not scored, and no spare exam was used.
- **The scores with the most probable level are all from the RTX 4090.** A rounded code's dream of one stretch differs with the card and the batch (vm-00136), and a checkpoint scored a second time on the same card differed from the first in one or two painted pixels by a grey level (the places of the discs the same).
- **The exam with the movement numbers changed** gives the weights tokens they never saw with those frames. It shows that the transformer reads the tokens; its sizes say nothing of what the tokens add.
- **The lives of the two arms did not run side by side:** the lives without a movement code started at 23:02 and the lives with it at 01:52, after two sets were stopped; seed 1's first baseline and both of its movement lives ran on the RTX 4090, the others on the RTX 3090. Two runs of one seed differ whatever the card.
- **The code as the lives ran it was not read again by the independent reader of the code** (section 10), **and the parts of this report rewritten after its independent reading were not read again** (section 11).
- **No timing like for like.**

## Reproduction

```bash
cd visual-motor-agent/00147-movement-tokens
make pilot                      # the short look: M4 for 20,000 ticks
make lives                      # the six lives, three a card (2.3 to 4.6 hours a life as they ran, beside each other and the scoring)
make score ARMS="Q4 YQ4 M4 YM4" SEED=1    # the exam at every 10,000 ticks (about 40 seconds a checkpoint on the RTX 4090)
make score ARMS="Q4 M4" SEED=2
make dice ARMS="Q4 YQ4 M4 YM4" SEED=1     # the same checkpoints dreamed with dice (another throw: DICE=3)
make dice ARMS="Q4 M4" SEED=2
make test                       # tests/test_latent_wm.py, tests/test_drift.py (no card)
```

- **The code the lives ran** is `dev/latent_wm.py` as it stood uncommitted in the working tree; `exp_00147/src/latent_wm.py` is a copy from the movement lives' start (01:52) and `md5_movement_lives.txt` its checksum, which the file still has. The three lives without a movement code started at 23:02 with the first form's file (`src/latent_wm_usual1.py`), whose path without `--move` is the same model (`scratch/samelife147.py`: five short lives with the file before this work and with the present one end with the same weights and logs).
- **Readings and tables** (scratch scripts in `exp_00147/scratch/`, run from `dev/` with the project's Python and `CUDA_VISIBLE_DEVICES=`): `read147.py` (the plan's reading and its verdict), `gen147.py` (every table of this report: `beside`, `stretches`, `bytick`, `behind`, `ahead`, `paired`, `logs`, `cells`, `ablate`, `cost`, and after the independent reading `dice`, `dice_bytick`, `dice_stretches`, `closing`, `matched`, `stopped`, `ticks`, `still`), `fill147.py` (the numbers the prose quotes), `build147.py` (this file from its parts), `fig147.py` (the pictures). They read the scored files as vm-00145's scripts do (`exp_00145/scratch/common145.py`).
- **The movement code by the cell** (section 7): `cells147.py RUN STEP ...` on the CPU with `~/venvs/vm-gpu/bin/python` (the life's world made again from its seed, 64 windows drawn as the life draws them; about 3 minutes for a life's 24 checkpoints); its lines are kept in `exp_00147/cells/<life>.log`. `stable147.py RUN STEP` (the same frames coded again after 1 and 100 more learning steps). `still147.py RUN STEP ...` (the movement eye given a frame twice; `exp_00147/cells/still_<life>.log`).
- **The exam with the movement numbers changed** (section 8): `ablate147.py HOW LIFE STEP ...` on the RTX 4090 with `~/venvs/vm-gpu/bin/python` (HOW: `none`, `usual`, `other`, `hist`, `fed`); the scores are in `exp_00147/ablate/<how>/<life>/wm/`.
- **The dreams with dice** (section 5): the reader's throw in `exp_00147/review/gpu/draw/<life>/` (`--dice 0`, the RTX 4090: the second half's checkpoints and those at 60,000 and 120,000 ticks), mine in `exp_00147/dice/throw2/<life>/` (`scratch/dice147.sh CARD STEP ...`, which is `make dice`: `--dice 2`, every checkpoint; 130,000 ticks on: the RTX 4090, before: the RTX 3090).
- **The dream at every tick of the model** (sections 2 and 6): `ticks147.py DECODE[,DECODE] STEP[,STEP] LIFE ...` on a card with `~/venvs/vm-gpu/bin/python` (about 15 seconds a checkpoint); `exp_00147/ticks/<decode>/<life>_<step>.npz`.
- **The numbers of this report counted again** from the scored files, the logs, the cells' lines, the ablation's scores, the dice dreams and the dreams by model tick, by a script that shares no code with those above (`check147.py`, which reads the tables' cells out of this file): 1,566 checks over 26 tables, none failed (`exp_00147/scratch/checks147.txt`). The tables of sections 4 (the ticks ahead) and 9 are not among them, and the numbers in the prose are made by `fill147.py` or copied from the tables. The independent reader of the report recounted every table of the version it was given, the ticks-ahead table among them, with its own code.
- **Tests:** the whole suite of `dev/` on the RTX 4090, beside the scoring: 2,495 passed, 38 skipped (`exp_00147/scratch/suite_20261209.log`); `make test`: 47 passed. `tests/test_latent_wm.py` has 39 tests (28 before this work). `dev/` was not changed after the reading.
- **The video:** `video147.py dreams` (on the RTX 4090), then `video147.py videos` (the project's Python).

## Files

- `README.md`, `Makefile`, `images/` (`lives.png`, `pace.png`, `ticks.png`, `dice.png`, `code.png`).
- The plan: `../tasks/00160-movement-tokens.md` (dated copies: `exp_00147/src/plan_before_the_lives_20261208.md`, written before any life; `plan_noted_floor_20261209_0340.md`; `plan_ablation_added_20261209_0348.md`).
- Code: `dev/latent_wm.py` (`--move`, `--move_gap`, `--move_pen`, `--move_place`, `--move_diff`; `Model.eye_m`, `hand_m`, `InRange`, `codes`, `apart`, `history`, `paint`; `life --set env.KEY=VALUE`; `score --horizon`), `dev/tests/test_latent_wm.py` (39 tests).
- Outputs: `~/data/research/visual-motor-agent/exp_00147/`: the six lives (`Q4_s1`, `YQ4_s1`, `Q4_s2`, `M4_s1`, `YM4_s1`, `M4_s2`: a checkpoint every 10,000 ticks, `metrics.jsonl`, the scores in `wm/`), `ablate/`, `dice/`, `ticks/`, `cells/`, `pilot/` (the five short looks), `usual1/` and `pooled2/` (the two sets of stopped movement lives), `src/` (the sources the lives and the looks ran, the plan's dated copies, `started.txt`), `review_code/` (the code reader's two reports and scripts), `review/` (the report's reader: `report.md`, scripts, `out/`, its scores in `gpu/`), `videos/`, `scratch/` (`README_before_review.md`: the report as the reader got it).
