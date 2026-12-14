# vm-00153: Variety in the Watched Disc World

**Date:** 2026-12-13
**Status:** Complete (2026-12-13; 8 lives, seeds 1 and 2, one run each: a look, not a measurement); the code read independently beside the lives; the report read independently, its findings counted again and the report rewritten after that (section 9; the rewritten parts were not read again)
**Source:** `exp/vm-00153` (code: `visual-motor-agent/dev/`; the lives ran `dev/world/watch_world.py` as kept in `exp_00153/src/watch_world_lives.py`. After the lives a waiting disc was made to keep the radius drawn for it; no disc waited in these lives, and a test pins their worlds to the bit. The scoring was changed on the findings of the reader of the code before any table: section 9)
**Outputs:** `~/data/research/visual-motor-agent/exp_00153/`
**Task plan:** [`../tasks/00166-variety-of-discs.md`](../tasks/00166-variety-of-discs.md)

## Goal

In the watched disc world each disc's size is drawn once, at the world's birth, and kept for ever. A life of 60,000 ticks sees two food discs and two poison discs, and the exam asks it about 32 of each that it has never seen. Earlier experiments found that a life's level on that exam goes with its own two food sizes (vm-00145), and seed 1 and seed 2 kept disagreeing about which arm was ahead (vm-00148, vm-00150).

Asked on 2026-12-13 what I would concentrate on, I proposed variety in the watched world first, and the owner took it ("yes please").

The question: **if a life's discs are replaced now and then, does it dream new discs better, and do two seeds then agree?** If so, later experiments should run in the world with variety, where the exam measures the model more than the draw of four discs.

## 1. In short

Numbers are for seed 1 and seed 2, means over the six checkpoints of the second half (35,000 to 60,000 ticks), on worlds no life has seen, unless said. "Held" is the share of food discs found within 2 px of their true place at dreamed tick 8, by the project's usual measure. "The stricter measure" is the centre rule, which does not count a disc painted at another size as in place. A look: two seeds, one run each.

This summary was rewritten after the report's independent reading (section 9). Its first form said the CNN with variety "pulls toward a middle size" and that the two seeds "come together". Read checkpoint by checkpoint, neither holds for the CNN.

- **The transformer takes from variety what was hoped for, in the size it paints.** After a plain life it paints a new disc at its own discs' size: a new 8.0 px disc at 10.04 and 8.97 px. After a life with variety it paints new discs at about their true size at every one of the 12 checkpoints: a new 8.0 px disc at 8.25 to 8.70 px, a new 10.9 px disc at 10.78 to 11.13 px.
- **It is then no longer fit to the discs it lives with, and its two seeds agree.** By the stricter measure the plain transformers hold the sizes near their own more often than the sizes far from them (by .105 and .149). With variety there is no such difference (−.023 and +.024). On six exams of one food size each the two seeds are .117 apart without variety and .023 with it, and nearer at every checkpoint.
- **But the transformer's dream gains little.** It holds .318 and .325 of new food discs against .277 and .294. The plan's rule gives no single verdict (ahead on two exams of four). The lead is larger at the last three checkpoints (.075 and .061 on the working exam) and was still growing when the lives ended. A straight line through the last two frames holds .635. Why the transformer stays so far under it was not tested here.
- **The CNN gains on average.** It holds .624 and .667 against .492 and .613, is ahead by the plan's rule on all four exams, and over its whole life is ahead at 10 of 12 checkpoints on seed 1 and 9 of 12 on seed 2.
- **But the CNN has not become general about size: it is refit to whichever two food discs it has.** At each checkpoint it paints every new disc at about the size of the pair its life has then. Over the 12 checkpoints the painted size follows the pair's size with a correlation of +.966, and the mean painted radius moves between 8.78 and 10.93 px. A plain life does the same with its own two. So for this CNN the dependence on a life's two sizes has moved from the seed to the checkpoint.
- **The CNN's seeds are closer with variety, but not for the reason hoped.** By the plan's rule they "come together" (their distance over six disc sizes falls from .243 to .071). The rule takes means over six checkpoints, which for a life with variety run over six different pairs. At single checkpoints, by the stricter measure, the two seeds are .019 to .273 apart (mean .150; plain .340): how far depends on the pairs the two lives happen to have, and one life with variety differs from itself 5,000 ticks later by .118 and .183.
- **Why the two models differ was not tested.** The CNN learns from the newest tick alone; the transformer learns from windows replayed from all its life. They differ in more than that.
- **Where the CNN's gain is:** at the sizes its plain life lacked, with a loss at the plain life's own. On seed 2 (plain life's food discs 8.8 and 8.9 px) variety adds .443 on new 10.9 px discs and takes .058 on new 8.0 px discs. On seed 1 (9.5 and 10.9 px) it adds .361 at 8.0 px and takes .134 at 10.9 px.
- **For the CNN the cost on a plain life's own discs is of the same size as the gain,** by the stricter measure: the plain life is ahead on its own world by .094 and .142, and variety gains .188 and .031 on the working exam. For the transformer no cost was read.
- **Against a straight line the CNN with variety is level or just under on seed 1 and above on seed 2.** On the four exams seed 1 holds .624, .570, .579 and .583 and seed 2 .667, .637, .637 and .649, where the line holds .635, .570, .602 and .625. At one checkpoint (35,000 ticks) seed 1's life with variety falls to .254. Without that checkpoint both seeds are above the line on all four exams, which is a look after the fact.
- **The next frame of new discs is better in both models.** Its skill over the whole frame rises from .304 and .358 to .468 and .483 in the CNN, and from .365 and .235 to .457 and .399 in the transformer.
- **How firm:** one run of each life. The CNN with variety swings more between checkpoints than its plain life (a spread of .189 and .092 against .094 and .025). Two runs of one plain CNN seed are near-copies, so what they differ by (up to .054) is a lower bound.
- **Not separated:** a life with variety also gets 119 sudden replacements, and new places and headings. No arm replaced a disc by one of the same size.
- **Checks:** the exams are the same recorded frames for both worlds. The 1,140 numbers of the first tables were counted again by other code and none differs. The independent reader counted 1,101 table cells again and made 33 dreams again; all agree.

![The size new discs are painted at, against the discs a life has](images/painted.png)

![New discs of one size, by the size](images/sizes.png)

![New discs on four exams](images/new_discs.png)

![One stretch of a new world at dreamed tick 8](images/dream.png)

The film: `~/data/research/visual-motor-agent/exp_00153/videos/variety_discs.mp4` (four stretches of a world no life has seen; 16 watched ticks, then every life dreams 32; the outlines are where each disc truly is).

## 2. What was run

### The change to the world

`env.renew = N` in the watched disc world (`dev/world/watch_world.py`; 0, the default, is the world as it was, bit for bit):

- At every world tick that is a multiple of N one disc is due, in turn (disc 0, 1, 2, 3, 0, ...: the two food discs, then the two poison discs).
- The disc vanishes and a new one of its kind appears in the same tick, with a new radius (uniform in its kind's range: food 8 to 11 px, poison 5 to 8), a new centre (uniform among the places clear of the other discs by a pixel, as at the world's birth) and a new heading. Its speed is its kind's. The other discs and the dots go on.
- The draws come from a generator of their own, seeded by the world's seed. If no clear place is found in 1,000 draws the old disc goes on and is tried again at the next tick (in the lives' two worlds all 120 replacements were made at their tick; a test with one draw a tick shows the waiting).
- Nothing tells the model of a replacement but the frames.

Here N = 500: a disc lives 2,000 ticks, and a life of 60,000 ticks is shown 62 food discs and 61 poison discs in place of 2 and 2 (a life is given the frames of world ticks 0 to 59,999, so the replacement at tick 60,000 is shown to none).

**An exam's discs stay** (`wm_measures.Exam` ends the replacements where its recording starts). So the working exam, the spares and the exams of one size are the same recorded ticks for a plain life and for a life with variety (a test compares the frames, and every score file carries a fingerprint of its exam's frames).

### The lives

`configs/W1_discs.json` at full speed (2 food discs at 1.5 px a tick, 2 poison discs at .75, 8 dots), 60,000 ticks, a checkpoint every 5,000, seeds 1 and 2, one run each: 8 lives. Both worlds of a seed are born with the same four discs (seed 1: food 9.5 and 10.9 px; seed 2: food 8.8 and 8.9 px).

| Arm | Model | World |
|---|---|---|
| CP | The CNN that sees, a window of 8 frames (`dream_cnn.py --sees 1 --tok 0 --extra 0 --window 8`; vm-00150's F8; 964,896 parameters). It learns from the newest tick alone | plain |
| CV | the same | `env.renew=500` |
| TP | The universal model watching, one transformer (`lifetime.py --config configs/W1_discs.json`; vm-00120's OD; 2,166,178 parameters). It learns from the newest window and 7 replayed from all its life | plain |
| TV | the same | `env.renew=500` |

No model and no life's code was changed: both lives already pass `env.*` settings to the world.

## 3. The measures

All through `wm_measures` (reset, observe, dream; nothing of a model enters): a model is shown 64 real ticks of a recorded world, then dreams (decoded sharply, `pair`, as the universal model's dreams are). Scored at the six checkpoints of the second half (35,000 to 60,000 ticks). Every number below is the mean over the six, unless a row says otherwise. The final set (seed 2001) was not opened.

- **The working exam** (seed 1001): 16 worlds, 256 starts, 32 food discs and 32 poison discs no life has seen.
- **Three spare exams** (seeds 3001, 3002, 3003): other discs.
- **Six exams of one food size each** (radius 8.0, 8.6, 9.2, 9.8, 10.4 and 10.9 px; seed 3003): 32 food discs of that size.
- **Home sets:** a life's own world going on after its last tick, 64 starts, the replacements off. A plain life's are the discs of its whole life. A life with variety has at its end two food discs 1,000 and 1,500 ticks old, a poison disc 500 ticks old and one replaced at the last tick. The plain life's home world is also dreamt by the life with variety of its seed.
- **Two measures on every dreamed frame:** the project's ("held": the disc's true outline fits the picture best within 2 px of its true place; in the tables "the project's reader"), and a stricter one, the centre rule (`twins.centre`), which does not count a disc painted at another size as in place. Beside them the share of discs not found at all, and the painted area as a share of the disc's own.
- **What needs no net,** for comparison: the last frame held still, and a straight line through each disc's places in the last two frames.

## 4. The readings set before any life

From the plan (`tasks/00166-variety-of-discs.md`), written before the pilot:

1. **New discs.** The working exam's food discs held within 2 px at dreamed tick 8. For each model the life with variety is "ahead" if it is above the plain life by .03 or more on both seeds, "behind" if below by .03 or more on both, otherwise "not told apart". The verdict stands only if at least three of the four exams (the working exam and the spares) give it.
2. **Do the seeds come together?** On the six exams of one size, D is the mean over the sizes of the distance between seed 1's number and seed 2's. The seeds "come together" if D with variety is half of D without or less, "do not" at three quarters or more, "in part" between; no verdict if D without variety is under .06.
3. **What variety costs at home.** On the plain life's home world, the plain life "knows its own discs better" if it is above the life with variety of its seed by .03 or more on both seeds.

Checks named in the plan: the exam is the same for both worlds; a warning if the lives with variety fail to find a food disc at dreamed tick 8 more often than the plain lives by .05 or more on both seeds; the rule's number is not at its lowest or highest possible level in the plain arms.

What I expected, written in the plan: the lives with variety ahead on new discs in both models, by more in the CNN; the seeds coming together; the plain life ahead at home.

## 5. New discs (reading 1)

In the tables "the project's reader" and "the centre rule" are the two measures of section 3. The tables of sections 5 to 8 that are marked "added after the report's reading" were counted by `after153.py` on the reader's findings; no rule was set for them.

**The rule's number on the four exams** (the food held within 2 px at dreamed tick 8):

| Model | Exam | Plain, seed 1 | Variety, seed 1 | Difference | Plain, seed 2 | Variety, seed 2 | Difference | By the rule |
|---|---|---|---|---|---|---|---|---|
| the CNN | work | .492 | .624 | +.132 | .613 | .667 | +.054 | ahead |
| the CNN | spare3001 | .502 | .570 | +.068 | .517 | .637 | +.120 | ahead |
| the CNN | spare3002 | .510 | .579 | +.069 | .561 | .637 | +.077 | ahead |
| the CNN | spare3003 | .517 | .583 | +.066 | .539 | .649 | +.110 | ahead |
| the CNN | **the four exams** | | | | | | | **ahead** (4 ahead) |
| the transformer | work | .277 | .318 | +.041 | .294 | .325 | +.031 | ahead |
| the transformer | spare3001 | .271 | .283 | +.012 | .259 | .319 | +.060 | not told apart |
| the transformer | spare3002 | .277 | .285 | +.008 | .285 | .327 | +.043 | not told apart |
| the transformer | spare3003 | .251 | .282 | +.031 | .270 | .317 | +.048 | ahead |
| the transformer | **the four exams** | | | | | | | **it changes with the exam** (2 ahead, 2 not told apart) |

**The CNN** is ahead by the rule on every exam. **The transformer's** lead has the same sign everywhere and is smaller. On the spare exams 3001 and 3002 seed 1's lead is .012 and .008, under the rule's .03, so by the plan the verdict "changes with the exam".

### What two runs of one plain life differ by

The plan had no measure of this (the code reader's point). The plain lives here are earlier experiments' lives run again: the CNN's are vm-00150's F8 (seed 1 twice, seed 2 once), the transformer's vm-00120's OD (scored in vm-00139 at 40,000, 50,000 and 60,000 ticks, on the working exam only).

| Life | Exam | Checkpoints | This experiment's run | The earlier runs of the same life | The largest distance between two runs | The life with variety of that seed | Variety less the best plain run |
|---|---|---|---|---|---|---|---|
| the CNN, plain, seed 1 | work | the six of the second half | .492 | .507 (vm-00150 F8D), .544 (vm-00150 YF8D) | .051 | .624 | +.081 |
| the CNN, plain, seed 1 | spare3001 | the six of the second half | .502 | .516 (vm-00150 F8D), .556 (vm-00150 YF8D) | .054 | .570 | +.014 |
| the CNN, plain, seed 1 | spare3002 | the six of the second half | .510 | .514 (vm-00150 F8D), .549 (vm-00150 YF8D) | .039 | .579 | +.030 |
| the CNN, plain, seed 1 | spare3003 | the six of the second half | .517 | .522 (vm-00150 F8D), .553 (vm-00150 YF8D) | .036 | .583 | +.030 |
| the CNN, plain, seed 2 | work | the six of the second half | .613 | .592 (vm-00150 F8D) | .021 | .667 | +.054 |
| the CNN, plain, seed 2 | spare3001 | the six of the second half | .517 | .510 (vm-00150 F8D) | .007 | .637 | +.120 |
| the CNN, plain, seed 2 | spare3002 | the six of the second half | .561 | .557 (vm-00150 F8D) | .004 | .637 | +.077 |
| the CNN, plain, seed 2 | spare3003 | the six of the second half | .539 | .531 (vm-00150 F8D) | .008 | .649 | +.110 |
| the transformer, plain, seed 1 | work | 40k, 50k, 60k | .286 | .287 (vm-00139 OD) | .001 | .338 | +.051 |
| the transformer, plain, seed 2 | work | 40k, 50k, 60k | .306 | .217 (vm-00139 OD) | .089 | .328 | +.022 |

- Three runs of the plain seed-1 CNN differ by .036 to .054. The life with variety is above the best of them by .081 on the working exam and by .014 to .030 on the spares. On seed 2 the two plain runs are within .021 and the life with variety is .054 to .120 above.
- **This is a lower bound.** Two runs of one seed of this CNN start from the same weights in the same world and part only by the card's rounding. A life with variety is another path from tick 500 on.
- For the transformer the two plain runs of seed 1 are .001 apart and those of seed 2 .089 apart. Seed 2's lead with variety at these three checkpoints (.022) is well inside that.
- There is one run of each life with variety, so what two such runs differ by is not known.

### By checkpoint

| Life | 35k | 40k | 45k | 50k | 55k | 60k | Mean |
|---|---|---|---|---|---|---|---|
| the CNN, plain, seed 1 | .469 | .350 | .430 | .557 | .543 | .605 | .492 |
| the CNN, variety, seed 1 | .254 | .613 | .668 | .719 | .754 | .738 | .624 |
| the CNN, plain, seed 2 | .615 | .564 | .615 | .625 | .621 | .637 | .613 |
| the CNN, variety, seed 2 | .557 | .717 | .555 | .779 | .678 | .717 | .667 |
| the transformer, plain, seed 1 | .240 | .305 | .273 | .254 | .289 | .299 | .277 |
| the transformer, variety, seed 1 | .279 | .305 | .256 | .320 | .357 | .389 | .318 |
| the transformer, plain, seed 2 | .270 | .311 | .297 | .268 | .279 | .340 | .294 |
| the transformer, variety, seed 2 | .266 | .289 | .328 | .352 | .373 | .344 | .325 |

| Variety less plain | 35k | 40k | 45k | 50k | 55k | 60k | Checkpoints with variety ahead |
|---|---|---|---|---|---|---|---|
| the CNN, seed 1 | −.215 | +.264 | +.238 | +.162 | +.211 | +.133 | 5 of 6 |
| the CNN, seed 2 | −.059 | +.152 | −.061 | +.154 | +.057 | +.080 | 4 of 6 |
| the transformer, seed 1 | +.039 | +.000 | −.018 | +.066 | +.068 | +.090 | 4 of 6 |
| the transformer, seed 2 | −.004 | −.021 | +.031 | +.084 | +.094 | +.004 | 4 of 6 |

**Added after the report's reading: the spread, and the checkpoints by which disc was replaced last.**

| Life | At 35k, 45k and 55k (a food disc 500 ticks old) | At 40k, 50k and 60k (the food discs 1,000 and 1,500 ticks old) | The spread over its six checkpoints (standard deviation) |
|---|---|---|---|
| the CNN, plain, seed 1 | .480 | .504 | .094 |
| the CNN, plain, seed 2 | .617 | .609 | .025 |
| the CNN, variety, seed 1 | .559 | .690 | .189 |
| the CNN, variety, seed 2 | .596 | .738 | .092 |
| the transformer, plain, seed 1 | .268 | .286 | .026 |
| the transformer, plain, seed 2 | .282 | .306 | .028 |
| the transformer, variety, seed 1 | .298 | .338 | .049 |
| the transformer, variety, seed 2 | .322 | .328 | .040 |

- **The CNN with variety swings far more than its plain life** (a spread of .189 and .092 against .094 and .025). Seed 1's falls to .254 at 35,000 ticks, then reads .613.
- **Every checkpoint stands 500 ticks after a replacement.** At 35,000, 45,000 and 55,000 ticks the disc replaced last is a food disc; the CNN with variety reads lower there (.559 and .596) than at the other three (.690 and .738). Three checkpoints each: this cannot be told apart from the pair it has or from the fall at 35,000.
- **The 35,000 checkpoint by exam** (variety less plain): seed 1 is behind on all four exams, seed 2 on two.

| Model | Exam | Seed 1 | Seed 2 |
|---|---|---|---|
| the CNN | work | −.215 | −.059 |
| the CNN | spare3001 | −.219 | +.049 |
| the CNN | spare3002 | −.227 | −.014 |
| the CNN | spare3003 | −.238 | +.008 |
| the transformer | work | +.039 | −.004 |
| the transformer | spare3001 | +.021 | +.002 |
| the transformer | spare3002 | −.006 | +.045 |
| the transformer | spare3003 | +.037 | +.012 |

- **The transformer's lead is in the second half of these checkpoints.** Over the last three it is .075 and .061 on the working exam and .027 to .077 on the spares:

| Model | Exam | Seed 1 | Seed 2 |
|---|---|---|---|
| the CNN | work | +.169 | +.097 |
| the CNN | spare3001 | +.102 | +.164 |
| the CNN | spare3002 | +.076 | +.116 |
| the CNN | spare3003 | +.103 | +.152 |
| the transformer | work | +.075 | +.061 |
| the transformer | spare3001 | +.028 | +.077 |
| the transformer | spare3002 | +.027 | +.055 |
| the transformer | spare3003 | +.044 | +.060 |

### Against a straight line (added after the report's reading)

| Model | Exam | The line | Variety, seed 1, six checkpoints | seed 2 | Variety less plain without 35k, seed 1 | seed 2 | Variety without 35k, seed 1 | seed 2 | Seed 1 less seed 2 with variety, six checkpoints | without 35k | Seed 1 less seed 2 plain, without 35k |
|---|---|---|---|---|---|---|---|---|---|---|---|
| the CNN | work | .635 | .624 | .667 | +.202 | +.077 | .698 | .689 | −.043 | +.009 | −.116 |
| the CNN | spare3001 | .570 | .570 | .637 | +.126 | +.134 | .634 | .657 | −.067 | −.023 | −.015 |
| the CNN | spare3002 | .602 | .579 | .637 | +.128 | +.095 | .643 | .659 | −.058 | −.016 | −.049 |
| the CNN | spare3003 | .625 | .583 | .649 | +.127 | +.130 | .653 | .671 | −.066 | −.019 | −.016 |
| the transformer | work | .635 | .318 | .325 | +.041 | +.038 | .325 | .337 | −.007 | −.012 | −.015 |
| the transformer | spare3001 | .570 | .283 | .319 | +.010 | +.071 | .292 | .331 | −.037 | −.039 | +.022 |
| the transformer | spare3002 | .602 | .285 | .327 | +.011 | +.043 | .298 | .332 | −.042 | −.034 | −.003 |
| the transformer | spare3003 | .625 | .282 | .317 | +.030 | +.055 | .287 | .331 | −.035 | −.043 | −.018 |

- Over six checkpoints the CNN with variety is level with the line or just under it on seed 1 and above it on seed 2.
- Without the 35,000 checkpoint both seeds are above the line on all four exams (the working exam: .698 and .689 against .635). Leaving a checkpoint out after seeing it is a look, not a result.
- Without that checkpoint the two CNN lives with variety are within .023 of each other on all four exams. The gap between them over six checkpoints is seed 1's fall at 35,000 ticks.

**The line is two different things.** Of the working exam's 512 food cases, 294 keep their course to dreamed tick 8 and 218 turn (they meet another disc):

| | Cases | A straight line through the last two frames | the CNN, plain, seed 1 | the CNN, variety, seed 1 | the CNN, plain, seed 2 | the CNN, variety, seed 2 | the transformer, plain, seed 1 | the transformer, variety, seed 1 | the transformer, plain, seed 2 | the transformer, variety, seed 2 |
|---|---|---|---|---|---|---|---|---|---|---|
| On their course | 294 | .986 | .559 | .745 | .777 | .813 | .353 | .426 | .393 | .423 |
| Turning | 218 | .161 | .402 | .462 | .391 | .470 | .174 | .171 | .160 | .193 |

A line holds nearly every disc that flies straight and few that turn. The nets hold fewer of the first and more of the second, so a net "level with the line" at .635 has reached it by another mixture. On straight flights the transformer with variety holds .426 and .423 where the line holds .986.

### Beside the rule

**The CNN, on the working exam:**

| Number | Plain, seed 1 | Variety, seed 1 | Plain, seed 2 | Variety, seed 2 |
|---|---|---|---|---|
| Food held at dreamed tick 4 | .866 | .912 | .815 | .930 |
| Food held at dreamed tick 8 | .492 | .624 | .613 | .667 |
| Food held at dreamed tick 16 | .130 | .200 | .207 | .206 |
| Food at dreamed tick 8, the centre rule | .398 | .587 | .573 | .604 |
| Food at dreamed tick 16, the centre rule | .099 | .180 | .181 | .161 |
| Food not found at dreamed tick 8 | .001 | .002 | .016 | .001 |
| The painted food disc's area at dreamed tick 8 (1: its own) | 1.208 | 1.041 | .995 | 1.119 |
| Poison held at dreamed tick 4 | .922 | .957 | .950 | .961 |
| Poison held at dreamed tick 8 | .649 | .761 | .729 | .732 |
| Poison held at dreamed tick 16 | .239 | .354 | .283 | .300 |
| Poison at dreamed tick 8, the centre rule | .628 | .760 | .715 | .718 |
| Poison not found at dreamed tick 8 | .000 | .001 | .000 | .001 |
| The painted poison disc's area at dreamed tick 8 | 1.187 | 1.185 | 1.045 | 1.296 |
| Next-frame skill, the whole frame | .304 | .468 | .358 | .483 |
| Next-frame skill, the food's pixels | .780 | .822 | .577 | .852 |
| Next-frame skill, the poison's pixels | .559 | .587 | .516 | .623 |

**The transformer, on the working exam:**

| Number | Plain, seed 1 | Variety, seed 1 | Plain, seed 2 | Variety, seed 2 |
|---|---|---|---|---|
| Food held at dreamed tick 4 | .657 | .717 | .648 | .745 |
| Food held at dreamed tick 8 | .277 | .318 | .294 | .325 |
| Food held at dreamed tick 16 | .077 | .061 | .065 | .070 |
| Food at dreamed tick 8, the centre rule | .189 | .296 | .249 | .303 |
| Food at dreamed tick 16, the centre rule | .046 | .052 | .053 | .053 |
| Food not found at dreamed tick 8 | .009 | .013 | .021 | .015 |
| The painted food disc's area at dreamed tick 8 (1: its own) | 1.228 | 1.038 | .991 | 1.060 |
| Poison held at dreamed tick 4 | .661 | .789 | .756 | .771 |
| Poison held at dreamed tick 8 | .277 | .358 | .347 | .346 |
| Poison held at dreamed tick 16 | .066 | .101 | .087 | .081 |
| Poison at dreamed tick 8, the centre rule | .249 | .340 | .319 | .329 |
| Poison not found at dreamed tick 8 | .005 | .008 | .003 | .006 |
| The painted poison disc's area at dreamed tick 8 | 1.255 | 1.144 | 1.105 | 1.122 |
| Next-frame skill, the whole frame | .365 | .457 | .235 | .399 |
| Next-frame skill, the food's pixels | .745 | .787 | .528 | .802 |
| Next-frame skill, the poison's pixels | .421 | .496 | .425 | .479 |

**The same on all four exams, and the differences (variety less plain):**

| Model | Exam | Number | Plain, seed 1 | Variety, seed 1 | Plain, seed 2 | Variety, seed 2 |
|---|---|---|---|---|---|---|
| the CNN | work | food at dreamed tick 8, the centre rule | .398 | .587 | .573 | .604 |
| the CNN | work | food not found at dreamed tick 8 | .001 | .002 | .016 | .001 |
| the CNN | work | poison held at dreamed tick 8 | .649 | .761 | .729 | .732 |
| the CNN | spare3001 | food at dreamed tick 8, the centre rule | .403 | .532 | .479 | .567 |
| the CNN | spare3001 | food not found at dreamed tick 8 | .000 | .003 | .030 | .002 |
| the CNN | spare3001 | poison held at dreamed tick 8 | .630 | .767 | .705 | .765 |
| the CNN | spare3002 | food at dreamed tick 8, the centre rule | .406 | .544 | .520 | .574 |
| the CNN | spare3002 | food not found at dreamed tick 8 | .001 | .001 | .016 | .002 |
| the CNN | spare3002 | poison held at dreamed tick 8 | .667 | .783 | .739 | .757 |
| the CNN | spare3003 | food at dreamed tick 8, the centre rule | .447 | .553 | .495 | .584 |
| the CNN | spare3003 | food not found at dreamed tick 8 | .002 | .003 | .025 | .001 |
| the CNN | spare3003 | poison held at dreamed tick 8 | .646 | .770 | .702 | .756 |
| the transformer | work | food at dreamed tick 8, the centre rule | .189 | .296 | .249 | .303 |
| the transformer | work | food not found at dreamed tick 8 | .009 | .013 | .021 | .015 |
| the transformer | work | poison held at dreamed tick 8 | .277 | .358 | .347 | .346 |
| the transformer | spare3001 | food at dreamed tick 8, the centre rule | .211 | .269 | .214 | .293 |
| the transformer | spare3001 | food not found at dreamed tick 8 | .008 | .011 | .026 | .013 |
| the transformer | spare3001 | poison held at dreamed tick 8 | .255 | .370 | .330 | .336 |
| the transformer | spare3002 | food at dreamed tick 8, the centre rule | .206 | .275 | .247 | .309 |
| the transformer | spare3002 | food not found at dreamed tick 8 | .006 | .012 | .015 | .012 |
| the transformer | spare3002 | poison held at dreamed tick 8 | .275 | .374 | .346 | .343 |
| the transformer | spare3003 | food at dreamed tick 8, the centre rule | .207 | .270 | .219 | .297 |
| the transformer | spare3003 | food not found at dreamed tick 8 | .004 | .011 | .029 | .011 |
| the transformer | spare3003 | poison held at dreamed tick 8 | .271 | .394 | .331 | .328 |

| Model | Exam | The food by the centre rule at dreamed tick 8, seed 1 | seed 2 | The poison held at dreamed tick 8, seed 1 | seed 2 | Next-frame skill over the whole frame, seed 1 | seed 2 |
|---|---|---|---|---|---|---|---|
| the CNN | work | +.188 | +.031 | +.112 | +.003 | +.164 | +.125 |
| the CNN | spare3001 | +.129 | +.088 | +.137 | +.060 | +.095 | +.187 |
| the CNN | spare3002 | +.138 | +.053 | +.116 | +.018 | +.123 | +.179 |
| the CNN | spare3003 | +.106 | +.089 | +.125 | +.054 | +.091 | +.205 |
| the transformer | work | +.106 | +.054 | +.081 | −.001 | +.092 | +.164 |
| the transformer | spare3001 | +.058 | +.079 | +.116 | +.006 | +.071 | +.220 |
| the transformer | spare3002 | +.069 | +.062 | +.099 | −.003 | +.073 | +.211 |
| the transformer | spare3003 | +.063 | +.078 | +.123 | −.003 | +.066 | +.222 |

- **The stricter measure** gives the transformer larger leads than the project's measure does, on every exam (+.054 to +.106). For the CNN it gives a larger lead on seed 1 and a smaller one on seed 2.
- **The poison discs** gain on seed 1 in both models. On seed 2 the transformer gains nothing and the CNN .003 to .060.
- **At dreamed tick 16** the food gains nothing that both seeds show.
- **The next frame** is better on both seeds in both models over the whole frame. On the food's pixels alone the gain is small on seed 1 (.780 to .822 and .745 to .787) and large on seed 2 (.577 to .852 and .528 to .802).

**Discs not found at all.** A life that has seen discs vanish might dream them away. The plan asked for a warning if the share of food discs not found at dreamed tick 8 were higher with variety by .05 on both seeds. It is not, on any exam. On seed 1 it is a little higher with variety (by up to .007), on seed 2 lower.

| Model | Exam | Seed 1 | Seed 2 | Flag |
|---|---|---|---|---|
| the CNN | work | +.001 | −.015 | no |
| the CNN | spare3001 | +.003 | −.028 | no |
| the CNN | spare3002 | +.000 | −.014 | no |
| the CNN | spare3003 | +.002 | −.024 | no |
| the transformer | work | +.005 | −.006 | no |
| the transformer | spare3001 | +.003 | −.013 | no |
| the transformer | spare3002 | +.006 | −.004 | no |
| the transformer | spare3003 | +.007 | −.018 | no |

### How a dreamed food disc goes wrong (a look, from the project's drift numbers)

These numbers cover only the discs that fly straight, and the heading error is a root mean square, which a few large misses can carry.

| Number | the CNN, plain, seed 1 | the CNN, variety, seed 1 | the CNN, plain, seed 2 | the CNN, variety, seed 2 | the transformer, plain, seed 1 | the transformer, variety, seed 1 | the transformer, plain, seed 2 | the transformer, variety, seed 2 | A straight line through the last two frames |
|---|---|---|---|---|---|---|---|---|---|
| The share of its true way a dreamed food disc has gone (1: its true pace) | .908 | .956 | .913 | .971 | .844 | .903 | .914 | .899 | .999 |
| Off its heading by, degrees (rms) | 12.6 | 7.5 | 14.6 | 6.8 | 20.4 | 15.7 | 17.8 | 15.4 | 3.0 |
| To the side at the first dreamed tick, px (rms) | .275 | .181 | .284 | .179 | .380 | .259 | .474 | .234 | .113 |
| The middle distance from the true place at dreamed tick 8, px | 1.92 | 1.41 | 1.14 | 1.19 | 3.09 | 2.43 | 2.76 | 2.42 | 0.73 |

With variety a dreamed food disc is nearer its heading in both models and nearer its place at the first dreamed tick. The transformer with variety is still off by 15 degrees where a line is off by 3. This is the same miss as "not held" seen another way, not a cause of it.

## 6. Do the seeds come together? (reading 2)

Six exams of one food size each. A row is a life; the number is the food held at dreamed tick 8, by the project's measure.

| Model | World | Seed | 8.0 px | 8.6 px | 9.2 px | 9.8 px | 10.4 px | 10.9 px | Largest less smallest |
|---|---|---|---|---|---|---|---|---|---|
| the CNN | plain | 1 (own food 9.5 and 10.9 px at birth) | .329 | .522 | .518 | .536 | .487 | .496 | .207 |
| the CNN | plain | 2 (own food 8.8 and 8.9 px at birth) | .741 | .749 | .689 | .570 | .319 | .050 | .700 |
| the CNN | variety | 1 (own food 9.5 and 10.9 px at birth) | .690 | .647 | .615 | .543 | .472 | .361 | .329 |
| the CNN | variety | 2 (own food 8.8 and 8.9 px at birth) | .683 | .689 | .674 | .629 | .572 | .493 | .197 |
| the CNN | seed 1 less seed 2, plain | | −.411 | −.227 | −.171 | −.034 | +.168 | +.446 | D = .243 |
| the CNN | seed 1 less seed 2, variety | | +.007 | −.042 | −.059 | −.086 | −.100 | −.131 | D = .071 |
| the CNN | **by the rule** | | | | | | | **the seeds come together** (D with variety is .292 of D without) |
| the transformer | plain | 1 (own food 9.5 and 10.9 px at birth) | .316 | .299 | .266 | .242 | .234 | .253 | .081 |
| the transformer | plain | 2 (own food 8.8 and 8.9 px at birth) | .361 | .358 | .274 | .247 | .184 | .146 | .215 |
| the transformer | variety | 1 (own food 9.5 and 10.9 px at birth) | .323 | .323 | .321 | .263 | .270 | .257 | .066 |
| the transformer | variety | 2 (own food 8.8 and 8.9 px at birth) | .322 | .346 | .318 | .291 | .301 | .268 | .078 |
| the transformer | seed 1 less seed 2, plain | | −.045 | −.059 | −.008 | −.005 | +.050 | +.107 | D = .046 |
| the transformer | seed 1 less seed 2, variety | | +.001 | −.022 | +.003 | −.028 | −.032 | −.010 | D = .016 |
| the transformer | **by the rule** | | | | | | | **no verdict (the plain lives' profiles are under .06 apart)** (D with variety is .350 of D without) |

- **The plain CNN lives** show vm-00145's finding strongly: seed 2 (own discs 8.8 and 8.9 px) holds three quarters of new discs up to 8.6 px and one in twenty of 10.9 px. Seed 1 (9.5 and 10.9 px) is level from 8.6 px up and low at 8.0 px.
- **By the plan's rule the CNN's seeds come together** (D falls from .243 to .071).
- **The transformer's plain lives** differ less by this measure (D = .046, under the plan's .06, so no verdict).

By the stricter measure the plain lives are further apart in both models, and the transformer gets its verdict:

| Model | World | Seed | 8.0 px | 8.6 px | 9.2 px | 9.8 px | 10.4 px | 10.9 px | Largest less smallest |
|---|---|---|---|---|---|---|---|---|---|
| the CNN | plain | 1 (own food 9.5 and 10.9 px at birth) | .112 | .319 | .438 | .494 | .476 | .479 | .382 |
| the CNN | plain | 2 (own food 8.8 and 8.9 px at birth) | .670 | .749 | .683 | .516 | .204 | .022 | .727 |
| the CNN | variety | 1 (own food 9.5 and 10.9 px at birth) | .591 | .615 | .596 | .517 | .416 | .281 | .334 |
| the CNN | variety | 2 (own food 8.8 and 8.9 px at birth) | .532 | .597 | .612 | .567 | .526 | .425 | .187 |
| the CNN | seed 1 less seed 2, plain | | −.558 | −.430 | −.245 | −.021 | +.272 | +.457 | D = .331 |
| the CNN | seed 1 less seed 2, variety | | +.059 | +.018 | −.016 | −.050 | −.110 | −.144 | D = .066 |
| the CNN | **by the rule** | | | | | | | **the seeds come together** (D with variety is .200 of D without) |
| the transformer | plain | 1 (own food 9.5 and 10.9 px at birth) | .136 | .170 | .200 | .213 | .226 | .229 | .092 |
| the transformer | plain | 2 (own food 8.8 and 8.9 px at birth) | .287 | .351 | .265 | .188 | .110 | .067 | .284 |
| the transformer | variety | 1 (own food 9.5 and 10.9 px at birth) | .304 | .303 | .311 | .251 | .257 | .247 | .064 |
| the transformer | variety | 2 (own food 8.8 and 8.9 px at birth) | .288 | .326 | .300 | .269 | .282 | .251 | .075 |
| the transformer | seed 1 less seed 2, plain | | −.150 | −.181 | −.064 | +.025 | +.116 | +.161 | D = .116 |
| the transformer | seed 1 less seed 2, variety | | +.016 | −.023 | +.011 | −.018 | −.025 | −.005 | D = .016 |
| the transformer | **by the rule** | | | | | | | **the seeds come together** (D with variety is .141 of D without) |

### The rule takes means over six checkpoints, and for the CNN that hides a refitting to each pair

A plain life has the same two food discs at all six checkpoints. A life with variety has six different pairs. If each checkpoint is fit to the pair it has then, as a plain life is fit to its own, the mean over six still brings the two seeds together. The code's reader said the rule could not tell these apart; the report's reader showed that for the CNN the first is the case.

**The size a new disc is painted at** (added after the report's reading; the root of the painted area times the disc's true radius):

| Life | Checkpoint | The food discs it has then (px) | Painted radius of a new 8.0 px disc | of a new 10.9 px disc | Mean painted radius over the six sizes | The working exam, the centre rule |
|---|---|---|---|---|---|---|
| the CNN, variety, seed 1 | 35k | 10.30 and 8.60 | 9.18 | 9.74 | 9.54 | .213 |
| the CNN, variety, seed 1 | 40k | 8.25 and 8.57 | 8.69 | 8.67 | 8.78 | .578 |
| the CNN, variety, seed 1 | 45k | 9.61 and 8.40 | 9.02 | 9.39 | 9.34 | .646 |
| the CNN, variety, seed 1 | 50k | 9.86 and 8.29 | 8.81 | 9.64 | 9.39 | .688 |
| the CNN, variety, seed 1 | 55k | 10.72 and 8.41 | 9.13 | 9.94 | 9.56 | .732 |
| the CNN, variety, seed 1 | 60k | 9.84 and 10.19 | 9.62 | 10.24 | 9.95 | .664 |
| the CNN, variety, seed 2 | 35k | 10.26 and 9.35 | 9.34 | 10.05 | 9.71 | .531 |
| the CNN, variety, seed 2 | 40k | 8.49 and 8.74 | 8.85 | 9.04 | 9.00 | .652 |
| the CNN, variety, seed 2 | 45k | 10.90 and 10.75 | 10.83 | 11.01 | 10.93 | .357 |
| the CNN, variety, seed 2 | 50k | 10.84 and 9.26 | 10.09 | 10.75 | 10.45 | .713 |
| the CNN, variety, seed 2 | 55k | 10.59 and 8.00 | 8.99 | 10.04 | 9.56 | .656 |
| the CNN, variety, seed 2 | 60k | 8.47 and 9.93 | 8.93 | 9.69 | 9.37 | .713 |
| the transformer, variety, seed 1 | 35k | 10.30 and 8.60 | 8.51 | 10.85 | 9.69 | .258 |
| the transformer, variety, seed 1 | 40k | 8.25 and 8.57 | 8.39 | 10.78 | 9.64 | .271 |
| the transformer, variety, seed 1 | 45k | 9.61 and 8.40 | 8.55 | 10.94 | 9.79 | .250 |
| the transformer, variety, seed 1 | 50k | 9.86 and 8.29 | 8.29 | 10.88 | 9.65 | .303 |
| the transformer, variety, seed 1 | 55k | 10.72 and 8.41 | 8.41 | 10.88 | 9.67 | .332 |
| the transformer, variety, seed 1 | 60k | 9.84 and 10.19 | 8.27 | 10.83 | 9.58 | .359 |
| the transformer, variety, seed 2 | 35k | 10.26 and 9.35 | 8.30 | 10.78 | 9.61 | .240 |
| the transformer, variety, seed 2 | 40k | 8.49 and 8.74 | 8.47 | 10.95 | 9.76 | .270 |
| the transformer, variety, seed 2 | 45k | 10.90 and 10.75 | 8.57 | 11.01 | 9.83 | .307 |
| the transformer, variety, seed 2 | 50k | 10.84 and 9.26 | 8.70 | 11.13 | 9.95 | .316 |
| the transformer, variety, seed 2 | 55k | 10.59 and 8.00 | 8.25 | 10.95 | 9.67 | .359 |
| the transformer, variety, seed 2 | 60k | 8.47 and 9.93 | 8.44 | 10.94 | 9.76 | .328 |

| Model | Correlation of the mean painted radius with the mean radius of the pair it has | The same within seed 1 | within seed 2 | The mean painted radius, from | to (px) | Painted radius by true radius over the six sizes: the slope, from | to (1: every size painted at its own) |
|---|---|---|---|---|---|---|---|
| the CNN | +.966 | +.981 | +.970 | 8.78 | 10.93 | .000 | .407 |
| the transformer | +.278 | −.336 | +.374 | 9.58 | 9.95 | .827 | .940 |

| Life | Its two food discs (px) | Painted radius of a new 8.0 px disc | of a new 10.9 px disc |
|---|---|---|---|
| the CNN, plain, seed 1 | 9.54 and 10.85 | 10.23 | 10.83 |
| the CNN, plain, seed 2 | 8.78 and 8.90 | 8.97 | 9.09 |
| the transformer, plain, seed 1 | 9.54 and 10.85 | 10.04 | 10.64 |
| the transformer, plain, seed 2 | 8.78 and 8.90 | 8.97 | 9.09 |

- **The CNN with variety paints a new disc at about the size of the pair it has.** At 40,000 ticks seed 1 has discs of 8.25 and 8.57 px and paints a new 10.9 px disc at 8.67 px. At 45,000 ticks seed 2 has discs of 10.90 and 10.75 px and paints a new 8.0 px disc at 10.83 px. Over the 12 checkpoints the painted size follows the pair's size (+.966).
- **That is what a plain life does with its own two discs** (the third table): the plain seed-2 lives of both models paint every new disc at about 9.0 px.
- **The transformer with variety paints each size at about its own,** at all 12 checkpoints, whatever pair it has (the painted radius rises by .83 to .94 px for each px of true radius; for the CNN by .00 to .41).
- The first form of this report read the six-checkpoint means of the painted area and said the CNN "pulls toward a middle size". It is the size of the current pair; the middle was the mean over six pairs.

**Is a checkpoint fit to the food discs its life has then?** Each life has 36 cells (six sizes at six checkpoints). A cell is "near" if its size is within .5 px of one of the two food discs the life has at that checkpoint, "far" if more than 1 px from both. Each cell's number is taken less the mean of its size over the model's four lives, so that a size's own difficulty does not enter. The first table is the first tables' (the project's measure); the second, added after the report's reading, has both measures:

| Model | World | Seed | The food discs it has at the six checkpoints (px) | Near cells | Far cells | Near, less its size's mean | Far, less its size's mean | Near less far |
|---|---|---|---|---|---|---|---|---|
| the CNN | plain | 1 | 9.5 and 10.9 at all six | 24 | 6 | +.008 | −.282 | +.289 |
| the CNN | plain | 2 | 8.8 and 8.9 at all six | 12 | 12 | +.081 | −.222 | +.303 |
| the CNN | variety | 1 | 10.3 and 8.6; 8.3 and 8.6; 9.6 and 8.4; 9.9 and 8.3; 10.7 and 8.4; 9.8 and 10.2 | 18 | 7 | +.030 | −.010 | +.040 |
| the CNN | variety | 2 | 10.3 and 9.4; 8.5 and 8.7; 10.9 and 10.8; 10.8 and 9.3; 10.6 and 8.0; 8.5 and 9.9 | 18 | 9 | +.104 | +.024 | +.080 |
| the transformer | plain | 1 | 9.5 and 10.9 at all six | 24 | 6 | −.010 | −.015 | +.005 |
| the transformer | plain | 2 | 8.8 and 8.9 at all six | 12 | 12 | +.003 | −.074 | +.077 |
| the transformer | variety | 1 | 10.3 and 8.6; 8.3 and 8.6; 9.6 and 8.4; 9.9 and 8.3; 10.7 and 8.4; 9.8 and 10.2 | 18 | 7 | −.002 | +.025 | −.027 |
| the transformer | variety | 2 | 10.3 and 9.4; 8.5 and 8.7; 10.9 and 10.8; 10.8 and 9.3; 10.6 and 8.0; 8.5 and 9.9 | 18 | 9 | +.032 | +.002 | +.031 |

| Model | World | Seed | Near less far, the project's reader | Near less far, the centre rule |
|---|---|---|---|---|
| the CNN | plain | 1 | +.289 | +.383 |
| the CNN | plain | 2 | +.303 | +.380 |
| the CNN | variety | 1 | +.040 | +.125 |
| the CNN | variety | 2 | +.080 | +.219 |
| the transformer | plain | 1 | +.005 | +.105 |
| the transformer | plain | 2 | +.077 | +.149 |
| the transformer | variety | 1 | −.027 | −.023 |
| the transformer | variety | 2 | +.031 | +.024 |

- By the project's measure the CNN with variety looked almost free of its pair (.040 and .080). That measure gives a wrongly sized disc slack. By the stricter measure it is fit to its pair by .125 and .219, against the plain lives' .383 and .380.
- **The transformer with variety is not fit to its pair** by either measure. The plain transformers are fit to their own sizes on both seeds by the stricter measure (.105 and .149).

**The distance between the seeds at each checkpoint.** By the project's measure (the first tables), then by the stricter one (added after the report's reading), each with what two neighbouring checkpoints of one life differ by:

| Model | World | 35k | 40k | 45k | 50k | 55k | 60k | Mean of the six | D of the six-checkpoint means (the rule's) | The level (mean over sizes, checkpoints and both seeds) |
|---|---|---|---|---|---|---|---|---|---|---|
| the CNN | plain | .191 | .255 | .305 | .275 | .201 | .272 | .250 | .243 | .501 |
| the CNN | variety | .275 | .099 | .095 | .119 | .027 | .026 | .107 | .071 | .589 |
| the CNN | variety as a share of plain | | | | | | | .427 | .292 | |
| the transformer | plain | .038 | .047 | .026 | .057 | .061 | .093 | .054 | .046 | .265 |
| the transformer | variety | .028 | .014 | .058 | .024 | .011 | .027 | .027 | .016 | .300 |
| the transformer | variety as a share of plain | | | | | | | .506 | .350 | |

| Model | World | Seed 1 | Seed 2 |
|---|---|---|---|
| the CNN | plain | .093 | .046 |
| the CNN | variety | .103 | .121 |
| the transformer | plain | .038 | .029 |
| the transformer | variety | .027 | .033 |

| Model | World | 35k | 40k | 45k | 50k | 55k | 60k | Mean of the six | What two neighbouring checkpoints of one life differ by, seed 1 | seed 2 |
|---|---|---|---|---|---|---|---|---|---|---|
| the CNN | plain | .302 | .331 | .419 | .357 | .281 | .349 | .340 | .098 | .046 |
| the CNN | variety | .273 | .087 | .268 | .169 | .019 | .082 | .150 | .118 | .183 |
| the transformer | plain | .090 | .110 | .095 | .117 | .132 | .159 | .117 | .031 | .027 |
| the transformer | variety | .024 | .021 | .048 | .014 | .007 | .025 | .023 | .026 | .032 |

- **The CNN's seeds are closer on average (.150 against .340) and not at every checkpoint.** By the stricter measure they are .273 apart at 35,000 ticks and .268 at 45,000, where the plain lives are .302 and .419 apart. And one life with variety differs from itself 5,000 ticks later by .118 and .183, more than a plain life does (.098 and .046): that is the refitting to each new pair, not noise.
- **The transformer's seeds are together at every checkpoint** by the stricter measure (.007 to .048 against the plain lives' .090 to .159), and a life with variety is as steady from checkpoint to checkpoint as a plain one.

**The painted area by size, as means over six checkpoints** (the first tables; for the CNN with variety a mean over six pairs, see above):

| Model | World | Seed | 8.0 px | 8.6 px | 9.2 px | 9.8 px | 10.4 px | 10.9 px |
|---|---|---|---|---|---|---|---|---|
| the CNN | plain | 1 | 1.615 | 1.382 | 1.211 | 1.113 | 1.070 | .978 |
| the CNN | plain | 2 | 1.242 | 1.078 | .947 | .836 | .748 | .688 |
| the CNN | variety | 1 | 1.271 | 1.126 | 1.036 | .955 | .857 | .771 |
| the CNN | variety | 2 | 1.401 | 1.239 | 1.121 | 1.024 | .932 | .853 |
| the transformer | plain | 1 | 1.555 | 1.369 | 1.230 | 1.115 | 1.021 | .944 |
| the transformer | plain | 2 | 1.242 | 1.084 | .950 | .837 | .750 | .689 |
| the transformer | variety | 1 | 1.089 | 1.043 | 1.037 | 1.023 | 1.013 | .983 |
| the transformer | variety | 2 | 1.102 | 1.075 | 1.059 | 1.045 | 1.029 | 1.001 |

**Where the gain is, by size** (added after the report's reading; variety less plain):

| Model | Seed | Reader | 8.0 px | 8.6 px | 9.2 px | 9.8 px | 10.4 px | 10.9 px |
|---|---|---|---|---|---|---|---|---|
| the CNN | 1 (plain life's own food 9.5 and 10.9 px) | the project's | +.361 | +.125 | +.097 | +.007 | −.015 | −.134 |
| the CNN | 1 (plain life's own food 9.5 and 10.9 px) | the centre rule | +.479 | +.296 | +.158 | +.022 | −.060 | −.198 |
| the CNN | 2 (plain life's own food 8.8 and 8.9 px) | the project's | −.058 | −.060 | −.015 | +.059 | +.253 | +.443 |
| the CNN | 2 (plain life's own food 8.8 and 8.9 px) | the centre rule | −.138 | −.152 | −.071 | +.051 | +.322 | +.403 |
| the transformer | 1 (plain life's own food 9.5 and 10.9 px) | the project's | +.007 | +.024 | +.055 | +.021 | +.035 | +.005 |
| the transformer | 1 (plain life's own food 9.5 and 10.9 px) | the centre rule | +.168 | +.133 | +.111 | +.038 | +.031 | +.018 |
| the transformer | 2 (plain life's own food 8.8 and 8.9 px) | the project's | −.038 | −.012 | +.043 | +.044 | +.117 | +.121 |
| the transformer | 2 (plain life's own food 8.8 and 8.9 px) | the centre rule | +.001 | −.024 | +.035 | +.081 | +.172 | +.184 |

- **The CNN gains at the sizes its plain life lacked and loses at the plain life's own.** New places, headings and replacements alone would show at the plain life's own sizes too, so most of this gain is about size. The control that would settle it was not run (section 10).
- **The transformer** gains at the sizes its plain life lacked and loses next to nothing at its own by the stricter measure (at most .024).

### On the mixed exams the seeds are not nearer each other

| Model | Exam | Plain | Variety |
|---|---|---|---|
| the CNN | work | −.121 | −.043 |
| the CNN | spare3001 | −.016 | −.067 |
| the CNN | spare3002 | −.050 | −.058 |
| the CNN | spare3003 | −.022 | −.066 |
| the transformer | work | −.017 | −.007 |
| the transformer | spare3001 | +.011 | −.037 |
| the transformer | spare3002 | −.007 | −.042 |
| the transformer | spare3003 | −.019 | −.035 |

On reading 1's own number the plain CNN lives are .016 to .121 apart and the lives with variety .043 to .067. The second is seed 1's fall at 35,000 ticks (section 5). For the transformer seed 2's life with variety is above seed 1's on three exams of four by about .04, with or without that checkpoint.

## 7. What variety costs at home (reading 3)

The plan's rule reads the plain life's own world, where the life with variety of the same seed met those four discs only in its first 500 to 2,000 ticks.

| Model | Seed | The plain life on its own world | The life with variety on that world | Difference | The plain life on the working exam | The life with variety on the four discs it has at each checkpoint | on the working exam |
|---|---|---|---|---|---|---|---|
| the CNN | 1 | .522 | .486 | +.036 | .492 | .603 | .624 |
| the CNN | 2 | .772 | .703 | +.069 | .613 | .648 | .667 |
| the CNN | **by the rule** | | | **the plain life knows its own discs better** | | | |
| the transformer | 1 | .276 | .283 | −.007 | .277 | .271 | .318 |
| the transformer | 2 | .323 | .350 | −.027 | .294 | .271 | .325 |
| the transformer | **by the rule** | | | **not told apart** | | | |

**The same by other measures:**

| Model | Seed | Number | The plain life on its own world | The life with variety on that world | The life with variety on the four discs it has at each checkpoint |
|---|---|---|---|---|---|
| the CNN | 1 | food, the centre rule | .513 | .419 | .605 |
| the CNN | 1 | food not found | .000 | .004 | .000 |
| the CNN | 1 | poison held | .740 | .714 | .806 |
| the CNN | 1 | next-frame skill, the food's pixels | .894 | .699 | .886 |
| the CNN | 2 | food, the centre rule | .764 | .622 | .639 |
| the CNN | 2 | food not found | .000 | .000 | .000 |
| the CNN | 2 | poison held | .788 | .693 | .792 |
| the CNN | 2 | next-frame skill, the food's pixels | .910 | .897 | .893 |
| the transformer | 1 | food, the centre rule | .270 | .266 | .262 |
| the transformer | 1 | food not found | .008 | .004 | .010 |
| the transformer | 1 | poison held | .292 | .335 | .353 |
| the transformer | 1 | next-frame skill, the food's pixels | .781 | .778 | .792 |
| the transformer | 2 | food, the centre rule | .315 | .344 | .255 |
| the transformer | 2 | food not found | .008 | .010 | .012 |
| the transformer | 2 | poison held | .376 | .276 | .341 |
| the transformer | 2 | next-frame skill, the food's pixels | .836 | .824 | .795 |

**By checkpoint** (added after the report's reading; the plain life less the life with variety):

| Model | Seed | Reader | 35k | 40k | 45k | 50k | 55k | 60k | Mean of the six | Mean without 35k |
|---|---|---|---|---|---|---|---|---|---|---|
| the CNN | 1 | the project's | +.344 | −.102 | −.047 | +.031 | +.016 | −.023 | +.036 | −.025 |
| the CNN | 1 | the centre rule | +.344 | +.031 | +.078 | +.117 | +.023 | −.031 | +.094 | +.044 |
| the CNN | 2 | the project's | +.227 | +.008 | +.125 | −.023 | +.031 | +.047 | +.069 | +.037 |
| the CNN | 2 | the centre rule | +.211 | −.023 | +.461 | +.125 | +.039 | +.039 | +.142 | +.128 |
| the transformer | 1 | the project's | +.000 | −.047 | +.023 | −.047 | +.000 | +.031 | −.007 | −.008 |
| the transformer | 1 | the centre rule | +.016 | −.023 | +.031 | −.047 | +.000 | +.047 | +.004 | +.002 |
| the transformer | 2 | the project's | +.109 | −.031 | +.016 | −.125 | −.039 | −.094 | −.027 | −.055 |
| the transformer | 2 | the centre rule | +.133 | −.039 | +.023 | −.125 | −.039 | −.125 | −.029 | −.061 |

- **The CNN, by the plan's rule:** "the plain life knows its own discs better" (.036 and .069). That verdict rests on the 35,000 checkpoint; without it the differences are −.025 and +.037.
- **The CNN, by the stricter measure:** the plain life is ahead by .094 and .142, of the same size as what variety gains on new discs by that measure (.188 and .031 on the working exam). The cost is largest where the pair the life has is far from the home discs: .461 on seed 2 at 45,000 ticks, when it has discs of 10.90 and 10.75 px and the home discs are 8.8 and 8.9 px.
- **The transformer:** not told apart by either measure. Two things limit what this says: by this number the plain transformer has little at home to lose (below), and the transformer with variety keeps the discs of its first ticks in its memory all its life.

**A life on its own discs and on new ones.** The exams differ in difficulty, so each number is given as a share of what a straight line holds on the same exam (added after the report's reading):

| Life | On the discs of its own world | The line there | On the working exam | The line there | Next-frame skill on the food's pixels, own world | working exam |
|---|---|---|---|---|---|---|
| the CNN, plain, seed 1 | 1.11 | .469 | 0.78 | .635 | .894 | .780 |
| the CNN, plain, seed 2 | 1.21 | .641 | 0.97 | .635 | .910 | .577 |
| the CNN, variety, seed 1 | 1.02 | .590 | 0.98 | .635 | .886 | .822 |
| the CNN, variety, seed 2 | 1.17 | .552 | 1.05 | .635 | .893 | .852 |
| the transformer, plain, seed 1 | 0.59 | .469 | 0.44 | .635 | .781 | .745 |
| the transformer, plain, seed 2 | 0.50 | .641 | 0.46 | .635 | .836 | .528 |
| the transformer, variety, seed 1 | 0.46 | .590 | 0.50 | .635 | .792 | .787 |
| the transformer, variety, seed 2 | 0.49 | .552 | 0.51 | .635 | .795 | .802 |

- **The CNN with variety is better on the discs it has at the moment than on new ones** (1.02 and 1.17 of the line against .98 and 1.05), as the refitting above says it should be.
- **The plain transformer is better on its own discs than on new ones** (.59 and .50 of the line against .44 and .46), and far better at the next frame on seed 2 (.836 against .528).
- **The transformer with variety is no better on the discs it has than on new ones** (.46 and .49 against .50 and .51).

The straight line's own numbers on these worlds:

| Seed | The plain life's home world | The homes of the life with variety | The working exam |
|---|---|---|---|
| 1 | .469 | .590 | .635 |
| 2 | .641 | .552 | .635 |

## 8. The CNN over its whole life, and the straight line on every exam

Added after the first tables, with no rule set: the CNN lives' first-half checkpoints on the working exam (dreamt on the CPU, the cards were full; the report's reader dreamt six of them on the card and found the number within .002).

| Life | 5k | 10k | 15k | 20k | 25k | 30k | 35k | 40k | 45k | 50k | 55k | 60k |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| plain, seed 1, the project's reader | .072 | .326 | .318 | .363 | .471 | .645 | .469 | .350 | .430 | .557 | .543 | .605 |
| variety, seed 1, the project's reader | .176 | .441 | .521 | .531 | .619 | .439 | .254 | .613 | .668 | .719 | .754 | .738 |
| variety less plain, seed 1, the project's reader | +.104 | +.115 | +.203 | +.168 | +.148 | −.205 | −.215 | +.264 | +.238 | +.162 | +.211 | +.133 |
| plain, seed 2, the project's reader | .180 | .109 | .148 | .326 | .352 | .441 | .615 | .564 | .615 | .625 | .621 | .637 |
| variety, seed 2, the project's reader | .045 | .424 | .277 | .498 | .654 | .479 | .557 | .717 | .555 | .779 | .678 | .717 |
| variety less plain, seed 2, the project's reader | −.135 | +.314 | +.129 | +.172 | +.303 | +.037 | −.059 | +.152 | −.061 | +.154 | +.057 | +.080 |
| plain, seed 1, the centre rule | .055 | .242 | .213 | .305 | .391 | .541 | .367 | .260 | .322 | .469 | .453 | .520 |
| variety, seed 1, the centre rule | .098 | .393 | .477 | .396 | .533 | .393 | .213 | .578 | .646 | .688 | .732 | .664 |
| variety less plain, seed 1, the centre rule | +.043 | +.150 | +.264 | +.092 | +.143 | −.148 | −.154 | +.318 | +.324 | +.219 | +.279 | +.145 |
| plain, seed 2, the centre rule | .150 | .086 | .133 | .297 | .307 | .404 | .564 | .525 | .574 | .586 | .580 | .609 |
| variety, seed 2, the centre rule | .035 | .373 | .213 | .453 | .621 | .410 | .531 | .652 | .357 | .713 | .656 | .713 |
| variety less plain, seed 2, the centre rule | −.115 | +.287 | +.080 | +.156 | +.314 | +.006 | −.033 | +.127 | −.217 | +.127 | +.076 | +.104 |

The life with variety is ahead at 10 of 12 checkpoints on seed 1 and at 9 of 12 on seed 2, by both measures. It is behind at 30,000 and 35,000 ticks on seed 1 and at 5,000, 35,000 and 45,000 on seed 2.

What needs no net (the share within 2 px of the true place):

| Exam | Thing | Yardstick | Dreamed tick 4 | Dreamed tick 8 | Dreamed tick 16 |
|---|---|---|---|---|---|
| work | food | the last frame held still | .020 | .008 | .006 |
| work | food | a straight line through the last two true places | .811 | .641 | .371 |
| work | food | a straight line through the last two frames | .807 | .635 | .297 |
| work | poison | the last frame held still | .043 | .023 | .006 |
| work | poison | a straight line through the last two true places | .902 | .795 | .592 |
| work | poison | a straight line through the last two frames | .904 | .750 | .369 |
| spare3001 | food | a straight line through the last two frames | .793 | .570 | .246 |
| spare3002 | food | a straight line through the last two frames | .783 | .602 | .246 |
| spare3003 | food | a straight line through the last two frames | .801 | .625 | .246 |
| size80 | food | a straight line through the last two frames | .787 | .605 | .240 |
| size86 | food | a straight line through the last two frames | .805 | .607 | .219 |
| size92 | food | a straight line through the last two frames | .768 | .576 | .215 |
| size98 | food | a straight line through the last two frames | .742 | .520 | .242 |
| size104 | food | a straight line through the last two frames | .777 | .559 | .240 |
| size109 | food | a straight line through the last two frames | .779 | .533 | .203 |

## 9. The independent readings

**The code, beside the lives** (a fresh reader, no web; its report came while the transformer lives ran). It found no error in the world, the lives or the scoring's arithmetic: the world with `renew = 0` is the committed one to the bit, a replacement is what the plan says, the exam of a life with variety is the plain exam, and with the world itself as the dream both measures read 0 px. What it found, and what was done before any table was made:

- **The home set of a life with variety was wrong** at five of six checkpoints (one recording from tick 60,000 for all, whose discs the earlier checkpoints had never met), and one of its poison discs was replaced at tick 60,000 itself and shown to no life. Now each checkpoint has the discs of its own last frame. The CNN lives were scored again from the start.
- **Reading 2's rule can be passed by the averaging alone.** The rule stays as written; section 6 has the distance at each checkpoint and the fit to the current pair.
- **No measure of two runs** for reading 1: section 5's table, from earlier runs of the same plain lives.
- **Variety is not the only difference between the arms** (sudden replacements, new places): section 10.
- **A crash it predicted** happened in the first scoring (four processes writing one temporary file); the files now have names of their own.
- **57 wrong versions of the code against the tests:** 41 failed a test. For the 16 that passed, tests were added for those that change the world a life sees, and a fingerprint pins the lives' worlds.

**The report** (a second fresh reader, no web). It counted 1,101 table cells again from the arrays and score files and found none differing, made 33 dreams again (22 of the CNN, 11 of the transformer) and found all 503,808 held values equal to the stored ones. It found the report's first headlines wrong or too strong in these points, each counted again here with the project's arrays (`after153.py`, the tables marked "added after the report's reading") and the report rewritten:

- **The CNN with variety is fit to the pair it has at each checkpoint;** "pulls toward a middle size" and "the seeds come together" were effects of the mean over six checkpoints (section 6). The reader showed it with a measure of its own that uses no template.
- **The transformer's result on size is firmer than the first report said** (at every checkpoint, by the stricter measure), and the plain transformer is fit to its own sizes on both seeds.
- **"Variety costs little at home" did not hold for the CNN** by the stricter measure, and the rule's verdict rests on one checkpoint (section 7).
- **Two sentences compared exams of different difficulty** (a life on its own discs against the working exam): now as shares of the line.
- **"Level with a straight line, not past it"** held for seed 1's six-checkpoint mean only; the line is two mixtures (section 5).
- **The measure of two runs is a lower bound,** and the CNN's gap between seeds on the mixed exams is one checkpoint.
- **"What holds its dream back is not how many discs it has seen"** stated a cause that was not tested; the transformer's lead was still growing at the end.
- Smaller errors (which checkpoint the transformer's lead is largest at, the poison on seed 2, a count, a radius written 10.8 for 10.85, whose life "OD" is), and wording a reader outside the project would not follow.

The rewritten parts were not read again. Not checked by either reader: the film, the pictures, the costs of section 11.

## 10. Limits

- **Two seeds, one run each.** What two runs of a life with variety differ by is not known; the CNN's swings between checkpoints (.189 and .092) say it is not small.
- **New sizes are not separated from new discs.** A life with variety gets 119 sudden replacements and new places and headings with its new sizes. A life whose discs are replaced by discs of the same size would tell them apart. That the CNN gains at the sizes its plain life lacked and loses at its own speaks for size, and is not the control.
- **Why the two models differ is not known.** The CNN learns from the newest tick alone and the transformer from its whole life, but they differ in much else (the net, its size, patches against pixels).
- **Every checkpoint stands at one point of the cycle,** 500 ticks after a replacement, and the pair a life has was not varied apart from the checkpoint.
- **One period** (a replacement every 500 ticks).
- **The six exams of one size and the spare exam 3003 share one seed** (the same poison discs and dots); the home sets are one world of 64 starts.
- **The transformer is the plain watching model** (no training on its own dreamed frames, a window of 8). Its dream is far under a straight line with or without variety.
- **Every earlier reference number of the project is from the plain world.**

## 11. Cost

- A CNN life of 60,000 ticks: 21 minutes, four at once on the RTX 3090. A transformer life: 71 minutes, four at once on the RTX 4090 (14 ticks a second each).
- Scoring: the four CNN lives on 12 exams at six checkpoints, 9 minutes (5 to 10 seconds an exam). The four transformer lives, two hours of both cards (36 to 186 seconds an exam).
- **A scoring process of the transformer holds about 7.7 GB of a card** with windows of 64. Four at once ran both 24 GB cards out of memory and two jobs died; two a card is the limit at that setting.

## 12. Next (each needs the owner's word)

1. **For the universal model, make the world with variety the watched disc world** (`env.renew=500`). There the evidence carries it: the transformer stops painting its own discs' size, stops being fit to them, and its two seeds agree at every checkpoint.
2. **For a net that learns from the newest tick alone, variety moves the problem and does not mend it.** The test: the same CNN learning from a batch drawn from all its life (as `x_net.py` does), in the world with variety. If it then paints each size at its own, memory in the learning is what makes variety work. Needs a small option in `dream_cnn.py`; four lives.
3. **Before more is built on the CNN's numbers:** a second run of its lives with variety, checkpoints at other points of the cycle, and the pair stored with every checkpoint. Two to four lives, about 25 minutes each.
4. **Replacements without new sizes** (the code reader's control): `renew` with the radius kept. Two lives.
5. **Moves as an input, still without decisions** (an eye that moves by a script): the plan is `tasks/00167-an-eye-that-moves.md`.
6. **Why the transformer's dream is so far under a straight line** on straight flights (.42 against .99) is open, and is the larger distance in these tables.

## Reproduce

```bash
cd visual-motor-agent/00153-variety-of-discs
make test            # tests/test_renew.py and the tests of the files it touches
make pilot           # every life for 3,000 ticks
make lives           # the 8 lives (CNN on card 0, transformer on card 1)
make scores          # every life on every exam (two transformer processes a card)
make tables          # tables153.md, the recount, the looks, the readings added after, the prose check
make images; make video
```

The scratch scripts are in `~/data/research/visual-motor-agent/exp_00153/scratch/`; the files the lives ran are kept in `exp_00153/src/`.
