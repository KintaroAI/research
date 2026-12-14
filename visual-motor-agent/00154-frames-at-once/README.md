# vm-00154: Many Frames at Once

**Date:** 2026-12-13 and 2026-12-14
**Status:** Complete (2026-12-14; 16 lives, seeds 1 and 2, one run each: a look, not a measurement); the code read independently beside the lives; the report read independently, its findings counted again and the report rewritten after that (section 9; the rewritten parts were not read again)
**Source:** `exp/vm-00154` (code: `visual-motor-agent/dev/`; the lives ran `dev/latent_wm.py` as kept in `exp_00154/src/`, in three copies: the first eight lives, the arms without blanks, and the mended block arms. Each later copy adds options and changes nothing an earlier life ran. The dream of several passes was mended before any score: section 9)
**Outputs:** `~/data/research/visual-motor-agent/exp_00154/`
**Task plan:** [`../tasks/00168-frames-at-once.md`](../tasks/00168-frames-at-once.md)

## Goal

On 2026-12-13 the owner asked how video models work. In short: they compress a clip into a small grid of numbers and a transformer produces many frames jointly, every frame attending to every other, instead of one frame after another. The owner then asked: "can we try to train model to produce multiple frames at once? so as you say model attend between space and time?"

Every model of this project dreams one tick at a time and feeds its own picture back, so a small error a tick adds up. A model that paints the next 8 frames in one pass feeds nothing back inside those 8 ticks.

The question: **does a model that paints a block of 8 future frames in one pass, with attention across space and time, dream better than the same model painting one frame at a time?** And, from the owner's two further questions: does such a block need blank future frames to be painted into, and do the cleaning passes of a video model add anything here?

## 1. In short

Numbers are for seed 1 and seed 2, means over the six checkpoints of the second half (35,000 to 60,000 ticks), on worlds no life has seen. "Held" is the share of new food discs found within 2 px of their true place at a dreamed tick. Four recorded exams are used (section 3); a number is the first exam's unless said. Dreamed tick 8 is the last tick of the first block of 8 frames; tick 16 is past the join of two blocks. "Ahead" and "behind" are by a rule fixed beforehand: .03 or more on both seeds on at least three of the four exams (section 4). A look: two seeds, one run each.

This summary was rewritten after the report's independent reading (section 9). Its first form said the block "does not beat" the step-by-step dreamer and that the cleaning passes "save discs"; both said more than the numbers.

- **A model taught to paint 8 frames in one pass dreams far better than the plain model.** The plain model, painting one frame at a time (S), holds .262 and .309 at dreamed tick 8; the block (BW) holds .501 and .506. It is ahead on all four exams, with any one checkpoint left out, and past the join too (.131 and .124 against .048 and .072 at tick 16).
- **That gain comes from being taught on later ticks, not from painting them at once.** The model that still paints one frame at a time but is also taught on its own dreamed steps (SD) gains more at equal ticks: .555 and .549 at tick 8.
- **At equal ticks the block is behind SD; at equal time it is ahead.** At equal ticks it is behind on every exam and at every checkpoint, by .043 to .110 at tick 8. But a tick of SD's life costs 1.7 to 2.1 times a tick of the block's. On the first exam, SD at 30,000 ticks holds .461 and .314 where the block at 60,000 ticks holds .539 and .561, and the block is ahead in the same way at every earlier pair. That is one exam and single checkpoints.
- **Where the block and SD differ at equal ticks.** Food discs that fly straight: level to .04 under. The slower poison discs that fly straight: the block ahead on all four exams (by .097 to .113 on seed 1, .157 to .224 on seed 2). Where a food disc turns, SD is ahead everywhere (by .097 to .191). And over the second block the block keeps fewer of the discs it held at tick 8 (.312 to .392 of them against SD's .418 to .472).
- **Blank future frames are not needed.** With no blanks, the places of the last 8 real frames giving out the 8 future frames (R), the model is ahead of the plain model on every exam at tick 8. Over the second half it averages .021 to .057 under the block from blanks; that gap closes through the half and is gone at 60,000 ticks (+.002 and +.004). The two arms differ in more than the blanks, so this is not a clean reading of them.
- **As I first built it, the block from blanks (B) did not learn for the first 15,000 to 25,000 ticks of its life:** it painted the last frame held still. The fault was mine (the starting values of a blank place were too small for the model to tell places apart); the code's independent reader found it, and the block arms were run again mended. At 60,000 ticks the first form holds .410 and .459, above the plain model and .10 to .13 under the mended block, and is still climbing.
- **"8 real in, 8 out" to the letter (R8): the two seeds disagree.** Seed 1 holds .376 and seed 2 .573. Seed 2's life is level with SD (within about .03 on every exam); seed 1's stopped improving near 45,000 ticks. Why is not in the files.
- **The cleaning passes do not help here.** Read with 4 passes in place of 1, the block taught with noise holds fewer discs in place (.414 and .462 against .477 and .509 at tick 8). Four passes keep a whole disc in the picture where one pass lets it dissolve, but rarely near its place: at tick 16 a food disc is within 2 px in .082 and .108 of the frames against .121 and .127, and more than 4 px off in .587 and .550 against .414 and .407.
- **Against a straight line through the last two frames** (.635 at tick 8) every six-checkpoint mean is under. At 60,000 ticks alone the best lives reach it: SD is over the line on two exams of four on both seeds, and R8's seed 2 is over it on two and level with it on a third.
- **Not every arm was still improving.** At tick 8 SD and the blocks rose through the second half. The next frame of the block's seed 1 did not (flat from 40,000 ticks), and R8's seed 1 stopped. SD's lead over the block holds or widens; the block's lead over the arm without blanks closes.
- **Checks:** every life sat the same recorded exams. The independent reader counted 2,460 table cells again with code of its own and made 19 dreams again; none differs beyond .002.

![New discs held through a dream](images/curve.png)

![When each life left holding the last frame still](images/leaving.png)

![One stretch of a new world at dreamed tick 8](images/dream.png)

The film: `~/data/research/visual-motor-agent/exp_00154/videos/frames_at_once.mp4` (four stretches of a world no life has seen; 16 watched ticks, then every arm dreams 32; the outlines are where each disc truly is; columns: the world, S, SD, BW, R, and the block taught with noise read with 4 passes).

## 2. What was run

### The model

`dev/latent_wm.py`, the frame-code transformer of vm-00134 to vm-00138 (PyTorch, beside the universal model). It is the nearest thing we have to a video model:

- **An eye** (a CNN) turns a 64 x 64 frame into a 4 x 4 grid of cells, 64 numbers a cell. **A hand** paints a frame back from such a code. The two learn from the painting error alone.
- **A transformer** (6 layers, width 192, 2.7 million parameters) works on the cells of the last frames, each cell a token. It never sees a pixel.
- **Learning:** one step a tick, on the newest window of 32 frames and 7 windows drawn from all the life so far.

As it was, the transformer predicts one frame's code from the frames before it, and a dream goes on code after code, each fed back.

### Three new ways to produce a block of 8 frames in one pass

All three give the codes of the next 8 frames at once, each as a change from the last real frame's code, and learn from the same two errors as before (the codes against the eye's codes of the real frames, and the frames painted from them against the real frames). A dream longer than 8 ticks goes on from the last codes, real and dreamed: one block is fed back for the next, so there is a seam every 8 ticks.

- **From blank places** (`--block 8`). The transformer is given the 24 past frames and 8 future places. A future place holds a learned blank token and its place in time and in the frame, and nothing else. Every cell of a future frame sees every cell of the past and of the block.
- **From noise, in cleaning passes** (`--block 8 --noise 1`; "the block taught with noise"). In learning the future places are given the block's true codes with noise of a level drawn anew each time (in a quarter of the windows pure noise). A dream of 1 pass starts from pure noise and gives a draft. A dream of 4 passes gives each further pass the draft with less noise left. This is the cleaning of a video model in its plainest form.
- **Without blank places** (`--block 8 --echo 1`; the owner: "why it can not bee just 8 real frames and produce real 8 outputs?"). There are no future places. The places of the last 8 real frames give the block out, and those frames' cells see the whole past. The model has exactly the parameters of the model as it was.

### The lives

The disc world with variety (`configs/W1_discs.json --set env.renew=500`: one disc replaced every 500 ticks, vm-00153), 60,000 ticks, a checkpoint every 5,000, seeds 1 and 2, one run each.

| Arm | Options | How it produces the future |
|---|---|---|
| S | (none) | one frame at a time, fed back (vm-00134's AD16) |
| SD | `--ahead 8` | the same, also taught on its own dreamed steps (vm-00138's FD8, our best step-by-step dreamer) |
| BW | `--block 8 --wide 1` | a block of 8 from blank places |
| BPW | `--block 8 --noise 1 --wide 1` | a block of 8 from noise; read with 1 pass (BPW) and with 4 (BPW4) |
| R | `--block 8 --echo 1` | a block of 8 without blank places, from the same 24 past frames as BW |
| R8 | `--block 8 --echo 1 --window 16` | the same from the last 8 frames alone: 8 real in, 8 out |
| B, BP | `--block 8`, `--block 8 --noise 1` | BW and BPW as first built: see below |

**B and BP are the block arms as I first built them,** and they have a fault that the code's independent reader found while they ran. The starting values of a blank place were too small beside a real token's for the model to tell places apart (about .06 against .70), and for the first 15,000 to 25,000 ticks of its life such a block painted the last frame held still. `--wide 1` starts the model's tables of places in time and in the frame at a size of .5 and changes nothing else; with it a pilot left holding still by tick 2,000. BW and BPW are the arms the readings are made on. B and BP ran to their end and are shown beside.

R and R8 were added on the owner's word while the first lives ran ("8 real in, 8 out, no blanks - yes lets add this arm as well"). The words can be read two ways and both were run: R keeps the 24 past frames of the block from blanks; R8 is the arm to the letter. R differs from the first form B in the blanks alone. From the mended BW it differs also in the starting width of its places (`--wide` is for blank places) and in having 384 tokens to BW's 512.

## 3. The measures

All through `wm_measures` (nothing of a model enters): a model is shown 64 real ticks of a recorded world, then dreams. Scored at the six checkpoints of the second half (35,000 to 60,000 ticks). A number is the mean over the six unless a row says otherwise, and every verdict is also given checkpoint by checkpoint. The final exam set (seed 2001) was not opened.

- **Four exams:** recorded worlds no life has seen. The first, "the working exam" ("work" in the tables; seed 1001: 16 worlds, 256 starts, 32 food discs and 32 poison discs), and three more of other discs ("spare3001" to "spare3003"). They are four sittings of the same checkpoints: they guard against an exam's luck, not a life's.
- **Held:** the share of food discs found within 2 px of their true place at a dreamed tick, by the project's usual measure. Beside it a stricter measure, the centre rule, which does not count a disc painted at another size as in place, and the size a disc is painted at.
- **Dreamed tick 8** is the last tick of the first block: a block arm has fed nothing back. **Dreamed tick 16** is past one seam.
- **A model's own zero:** the last real frame repainted by the model's own eye and hand, held still. A transformer that has learnt nothing paints exactly this. The dream's error as a share of this one's is 1 while nothing is learnt (the code reader's measure).
- **What needs no net:** a straight line through each disc's places in the last two frames.

## 4. The readings set before the lives were scored

From the plan (`tasks/00168-frames-at-once.md`). One arm is "ahead" of another if its number is higher by .03 or more on both seeds on at least three of the four exams, "behind" if lower so, otherwise "not told apart".

1. **Inside the block** (dreamed tick 8): the block against one frame at a time (S), and against the one taught on its own dreamed steps (SD).
2. **Past the seam** (dreamed tick 16): the same two.
3. **One pass or four:** the block from noise read with 4 passes against 1.
4. **Blanks or none** (added with the owner's arm): R against the block from blanks, and R8 against R.

After the code's reading the readings are made on BW and BPW, with B and BP beside (the plan's section on that reading). The reader also pointed out that reading 3's number can only show a cost: a dream of 4 passes is one throw of the dice, and on a distance a throw cannot beat the mean. So the size painted and the centre rule stand beside it.

What I expected, written in the plan before any life: the block ahead of S inside the block; the block against SD open; blur where two discs meet; a loss at the seam; four passes a little better than one; R not told apart from the block from blanks.

## 5. A block against one frame at a time (readings 1 and 2)

In the tables an arm is named as in section 2; "seed 1" and "seed 2" are the two lives of an arm. The tables marked "added after the report's reading" were counted by `after154.py` on the reader's findings; no rule was set for them.

**The food held at dreamed tick 8 on the four exams** (inside the first block):

| Arm | work, seed 1 | seed 2 | spare3001, seed 1 | seed 2 | spare3002, seed 1 | seed 2 | spare3003, seed 1 | seed 2 |
|---|---|---|---|---|---|---|---|---|
| one frame at a time (S) | .262 | .309 | .258 | .293 | .276 | .294 | .269 | .307 |
| one frame at a time, taught on dreamed steps (SD) | .555 | .549 | .552 | .545 | .563 | .552 | .550 | .539 |
| a block of 8 from blanks, wide places (BW) | .501 | .506 | .471 | .479 | .453 | .465 | .465 | .495 |
| a block of 8 from noise, wide places, 1 pass (BPW) | .477 | .509 | .445 | .490 | .441 | .473 | .465 | .497 |
| the same, 4 passes (BPW4) | .414 | .462 | .390 | .421 | .378 | .425 | .398 | .449 |
| a block of 8 without blanks, 24 past frames (R) | .454 | .475 | .424 | .422 | .415 | .419 | .443 | .466 |
| a block of 8 without blanks, 8 past frames (R8) | .376 | .573 | .355 | .550 | .353 | .537 | .342 | .571 |
| a block of 8 from blanks, as first run (B) | .209 | .261 | .203 | .239 | .185 | .233 | .194 | .262 |
| a block of 8 from noise, as first run, 1 pass (BP) | .474 | .507 | .442 | .488 | .457 | .462 | .459 | .486 |
| the same, 4 passes (BP4) | .421 | .458 | .398 | .424 | .400 | .401 | .398 | .438 |
| a straight line through the last two frames | .635 | .635 | .570 | .570 | .602 | .602 | .625 | .625 |

**The food held at dreamed tick 16** (past the join of two blocks):

| Arm | work, seed 1 | seed 2 | spare3001, seed 1 | seed 2 | spare3002, seed 1 | seed 2 | spare3003, seed 1 | seed 2 |
|---|---|---|---|---|---|---|---|---|
| one frame at a time (S) | .048 | .072 | .045 | .059 | .042 | .059 | .042 | .065 |
| one frame at a time, taught on dreamed steps (SD) | .182 | .170 | .169 | .168 | .182 | .160 | .164 | .148 |
| a block of 8 from blanks, wide places (BW) | .131 | .124 | .100 | .097 | .113 | .105 | .106 | .124 |
| a block of 8 from noise, wide places, 1 pass (BPW) | .121 | .127 | .097 | .106 | .099 | .106 | .096 | .109 |
| the same, 4 passes (BPW4) | .082 | .108 | .080 | .088 | .076 | .082 | .081 | .079 |
| a block of 8 without blanks, 24 past frames (R) | .109 | .103 | .089 | .087 | .097 | .096 | .092 | .099 |
| a block of 8 without blanks, 8 past frames (R8) | .058 | .174 | .056 | .156 | .049 | .152 | .049 | .167 |
| a block of 8 from blanks, as first run (B) | .022 | .029 | .021 | .022 | .021 | .020 | .025 | .019 |
| a block of 8 from noise, as first run, 1 pass (BP) | .101 | .124 | .087 | .105 | .091 | .106 | .089 | .113 |
| the same, 4 passes (BP4) | .090 | .089 | .067 | .088 | .077 | .079 | .068 | .084 |
| a straight line through the last two frames | .297 | .297 | .246 | .246 | .246 | .246 | .246 | .246 |

**By the plan's rule** (the first arm less the second):

| Comparison | Dreamed tick | work, seed 1 | seed 2 | spare3001, seed 1 | seed 2 | spare3002, seed 1 | seed 2 | spare3003, seed 1 | seed 2 | By the rule | By the centre rule, the same rule | Checkpoints of six with the first arm higher (working exam), seed 1 | seed 2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| BW against S | 8 | +.239 | +.196 | +.213 | +.187 | +.178 | +.172 | +.196 | +.188 | **ahead** | ahead | 6 | 6 |
| BW against S | 16 | +.083 | +.052 | +.055 | +.038 | +.072 | +.046 | +.064 | +.059 | **ahead** | ahead | 6 | 6 |
| BW against SD | 8 | −.054 | −.043 | −.080 | −.065 | −.110 | −.087 | −.086 | −.045 | **behind** | behind | 0 | 0 |
| BW against SD | 16 | −.051 | −.046 | −.069 | −.070 | −.069 | −.055 | −.058 | −.024 | **behind** | behind | 0 | 0 |

**How firm** (added after the report's reading): the same rule with any one checkpoint left out, on the last three checkpoints, and at the last alone.

| Comparison | Dreamed tick | By the rule, six checkpoints | The same verdict with any one checkpoint left out (of 6 ways) | On the last three checkpoints | At 60,000 ticks alone |
|---|---|---|---|---|---|
| BW against S | 8 | ahead | 6 | ahead | ahead |
| BW against S | 16 | ahead | 6 | ahead | ahead |
| BW against SD | 8 | behind | 6 | behind | behind |
| BW against SD | 16 | behind | 6 | behind | behind |

- **Against the plain model the block is ahead** at both ticks, on every exam, at all six checkpoints of both seeds.
- **Against the model taught on its own dreamed steps it is behind** at both ticks. At tick 8 it is lower on every exam by .043 to .110; at tick 16 lower on every exam, by the rule's .03 on three of the four.
- The centre rule gives the same verdicts.

### What the gain is from

| Difference | Dreamed tick | work, seed 1 | seed 2 | spare3001, seed 1 | seed 2 | spare3002, seed 1 | seed 2 | spare3003, seed 1 | seed 2 |
|---|---|---|---|---|---|---|---|---|---|
| SD less S | 8 | +.293 | +.240 | +.293 | +.252 | +.288 | +.258 | +.282 | +.233 |
| SD less S | 16 | +.134 | +.098 | +.124 | +.109 | +.141 | +.101 | +.122 | +.084 |
| BW less S | 8 | +.239 | +.196 | +.213 | +.187 | +.178 | +.172 | +.196 | +.188 |
| BW less S | 16 | +.083 | +.052 | +.055 | +.038 | +.072 | +.046 | +.064 | +.059 |

The block is taught on dreamed ticks 1 to 8 and the plain model on tick 1 alone. SD is taught on its own dreamed ticks 2 to 8 and still paints one frame at a time, and it gains more over the plain model than the block does (.233 to .293 against .172 to .239 at tick 8). So the block's lead over the plain model is the lead of a model taught past the first tick; painting the frames at once is not what makes it.

### At equal time (added after the report's reading)

A tick of SD's life costs 1.7 to 2.1 times a tick of the block's (section 11). The first-half checkpoints were scored on the first exam only, so this is one exam and single checkpoints:

| SD at | BW at | Food held at dreamed tick 8: SD | BW | At dreamed tick 16: SD | BW | Error as a share of holding still, tick 8: SD | BW |
|---|---|---|---|---|---|---|---|
| 15,000 | 30,000 | .215 and .148 | .381 and .387 | .041 and .023 | .072 and .076 | .510 and .537 | .379 and .382 |
| 20,000 | 40,000 | .285 and .268 | .479 and .527 | .062 and .047 | .119 and .145 | .437 and .464 | .349 and .334 |
| 25,000 | 50,000 | .320 and .336 | .508 and .488 | .066 and .084 | .119 and .127 | .398 and .407 | .332 and .322 |
| 30,000 | 60,000 | .461 and .314 | .539 and .561 | .135 and .059 | .146 and .141 | .340 and .390 | .315 and .300 |
| 35,000 | 60,000 | .494 and .477 | .539 and .561 | .131 and .111 | .146 and .141 | .325 and .338 | .315 and .300 |

At every pair the block at twice the ticks holds more than SD, at tick 8 and at tick 16, on both seeds. The last row takes the lower cost ratio (SD at 35,000 ticks against the block at 60,000): the block is still ahead.

### Where the block and SD differ at equal ticks

A disc "keeps its course" if nothing turns it before the dreamed tick, and "turns" if it meets another disc. On the first exam:

| | Cases | A straight line through the last two frames | S, seed 1 | S, seed 2 | SD, seed 1 | SD, seed 2 | BW, seed 1 | BW, seed 2 | BPW, seed 1 | BPW, seed 2 | BPW4, seed 1 | BPW4, seed 2 | R, seed 1 | R, seed 2 | R8, seed 1 | R8, seed 2 | B, seed 1 | B, seed 2 | BP, seed 1 | BP, seed 2 | BP4, seed 1 | BP4, seed 2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| On their course | 294 | .986 | .361 | .423 | .721 | .696 | .712 | .724 | .664 | .712 | .562 | .638 | .638 | .670 | .540 | .787 | .281 | .361 | .675 | .709 | .601 | .625 |
| Turning | 218 | .161 | .128 | .156 | .331 | .350 | .217 | .211 | .223 | .235 | .214 | .224 | .206 | .211 | .155 | .284 | .112 | .126 | .203 | .234 | .179 | .232 |

The same split at dreamed tick 16:

| | Cases | A straight line through the last two frames | S, seed 1 | S, seed 2 | SD, seed 1 | SD, seed 2 | BW, seed 1 | BW, seed 2 | BPW, seed 1 | BPW, seed 2 | BPW4, seed 1 | BPW4, seed 2 | R, seed 1 | R, seed 2 | R8, seed 1 | R8, seed 2 | B, seed 1 | B, seed 2 | BP, seed 1 | BP, seed 2 | BP4, seed 1 | BP4, seed 2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| On their course | 154 | .792 | .084 | .145 | .348 | .326 | .268 | .254 | .229 | .258 | .149 | .194 | .210 | .206 | .110 | .348 | .040 | .057 | .196 | .256 | .137 | .155 |
| Turning | 358 | .084 | .032 | .040 | .111 | .102 | .072 | .068 | .075 | .071 | .053 | .071 | .065 | .058 | .036 | .100 | .014 | .016 | .060 | .067 | .070 | .060 |

On all four exams, for both kinds of disc (added after the report's reading; the block less SD):

| Discs | Course | Cases on the working exam | work, seed 1 | seed 2 | spare3001, seed 1 | seed 2 | spare3002, seed 1 | seed 2 | spare3003, seed 1 | seed 2 | Exam-and-checkpoint cells of 24 with the block higher, seed 1 | seed 2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| food | keeps its course | 294 | −.009 | +.028 | −.022 | −.025 | −.036 | −.016 | −.038 | +.003 | 4 | 11 |
| food | turns | 218 | −.114 | −.139 | −.133 | −.102 | −.191 | −.165 | −.138 | −.097 | 0 | 0 |
| poison | keeps its course | 342 | +.103 | +.157 | +.113 | +.213 | +.097 | +.224 | +.101 | +.208 | 24 | 24 |
| poison | turns | 170 | −.102 | +.021 | −.067 | −.016 | −.081 | +.010 | −.103 | +.062 | 1 | 17 |

- **Food discs that fly straight:** level to .04 under. On seed 1 the block is lower on all four exams.
- **Food discs that turn:** SD is ahead on every exam, on both seeds, at every checkpoint.
- **The slower poison discs that fly straight:** the block is ahead on every exam at every checkpoint. Where they turn, SD's seed 1 is ahead and seed 2 is level.
- **A straight line** holds .986 of the food's straight flights at tick 8. No arm is near that. Where discs turn, the nets are above the line.

**The poison discs as a whole** (no rule was set for them):

| Comparison | Dreamed tick | work, seed 1 | seed 2 | spare3001, seed 1 | seed 2 | spare3002, seed 1 | seed 2 | spare3003, seed 1 | seed 2 |
|---|---|---|---|---|---|---|---|---|---|
| BW against S | 8 | +.308 | +.244 | +.325 | +.262 | +.301 | +.254 | +.307 | +.229 |
| BW against S | 16 | +.155 | +.149 | +.148 | +.137 | +.162 | +.153 | +.171 | +.138 |
| BW against SD | 8 | +.035 | +.112 | +.043 | +.123 | +.036 | +.151 | +.021 | +.150 |
| BW against SD | 16 | +.028 | +.116 | +.012 | +.106 | +.051 | +.116 | +.046 | +.124 |

The block is higher than SD on the poison on every exam. On seed 2 most of that is SD's own seed 2 being low on poison (.475 where its seed 1 holds .563); the solid part is the straight flights above.

### The join of two blocks

The dream tick by tick (the food, then the poison):

| Arm | Seed | 1 | 2 | 4 | 6 | 8 | 9 | 10 | 12 | 14 | 16 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| S | 1 | .979 | .905 | .686 | .450 | .262 | .202 | .162 | .101 | .074 | .048 |
| S | 2 | .978 | .923 | .729 | .488 | .309 | .257 | .215 | .139 | .097 | .072 |
| SD | 1 | .986 | .951 | .855 | .697 | .555 | .487 | .438 | .327 | .243 | .182 |
| SD | 2 | .985 | .953 | .839 | .696 | .549 | .484 | .417 | .311 | .228 | .170 |
| BW | 1 | .986 | .940 | .843 | .687 | .501 | .423 | .377 | .266 | .192 | .131 |
| BW | 2 | .987 | .950 | .847 | .690 | .506 | .434 | .389 | .274 | .188 | .124 |
| BPW | 1 | .985 | .939 | .809 | .661 | .477 | .412 | .350 | .248 | .172 | .121 |
| BPW | 2 | .991 | .958 | .853 | .701 | .509 | .441 | .389 | .279 | .198 | .127 |
| BPW4 | 1 | .987 | .934 | .776 | .605 | .414 | .337 | .286 | .199 | .135 | .082 |
| BPW4 | 2 | .993 | .951 | .835 | .661 | .462 | .376 | .325 | .224 | .164 | .108 |
| R | 1 | .988 | .930 | .782 | .636 | .454 | .386 | .339 | .241 | .175 | .109 |
| R | 2 | .985 | .919 | .794 | .665 | .475 | .402 | .343 | .239 | .174 | .103 |
| R8 | 1 | .982 | .912 | .749 | .578 | .376 | .296 | .245 | .158 | .088 | .058 |
| R8 | 2 | .989 | .955 | .852 | .728 | .573 | .504 | .454 | .341 | .256 | .174 |
| B | 1 | .977 | .867 | .661 | .402 | .209 | .137 | .119 | .072 | .043 | .022 |
| B | 2 | .977 | .922 | .758 | .496 | .261 | .183 | .140 | .075 | .049 | .029 |
| BP | 1 | .985 | .947 | .837 | .668 | .474 | .409 | .357 | .251 | .173 | .101 |
| BP | 2 | .987 | .963 | .850 | .699 | .507 | .427 | .374 | .266 | .179 | .124 |
| BP4 | 1 | .986 | .947 | .819 | .636 | .421 | .337 | .283 | .194 | .139 | .090 |
| BP4 | 2 | .993 | .958 | .828 | .644 | .458 | .367 | .313 | .201 | .151 | .089 |
| a straight line through the last two frames | | .973 | .891 | .807 | .740 | .635 | .584 | .539 | .447 | .375 | .297 |

| Arm | Seed | 1 | 2 | 4 | 6 | 8 | 9 | 10 | 12 | 14 | 16 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| S | 1 | .993 | .954 | .740 | .478 | .290 | .235 | .185 | .119 | .081 | .051 |
| S | 2 | .994 | .958 | .752 | .533 | .343 | .280 | .240 | .163 | .116 | .082 |
| SD | 1 | .998 | .984 | .897 | .733 | .563 | .487 | .419 | .321 | .233 | .177 |
| SD | 2 | .996 | .981 | .875 | .678 | .475 | .398 | .346 | .233 | .166 | .115 |
| BW | 1 | .997 | .978 | .889 | .772 | .598 | .537 | .474 | .368 | .274 | .205 |
| BW | 2 | .997 | .984 | .894 | .762 | .587 | .519 | .466 | .366 | .285 | .230 |
| BPW | 1 | .997 | .984 | .884 | .742 | .561 | .484 | .417 | .318 | .247 | .193 |
| BPW | 2 | .998 | .983 | .902 | .778 | .618 | .551 | .490 | .399 | .313 | .239 |
| BPW4 | 1 | .996 | .965 | .814 | .641 | .438 | .355 | .296 | .206 | .153 | .124 |
| BPW4 | 2 | .997 | .973 | .846 | .686 | .486 | .407 | .341 | .254 | .201 | .150 |
| R | 1 | .998 | .977 | .880 | .744 | .549 | .489 | .433 | .329 | .241 | .167 |
| R | 2 | .999 | .982 | .885 | .757 | .560 | .491 | .433 | .324 | .238 | .166 |
| R8 | 1 | .996 | .968 | .851 | .715 | .515 | .452 | .384 | .290 | .216 | .163 |
| R8 | 2 | .998 | .988 | .907 | .797 | .637 | .571 | .519 | .437 | .340 | .258 |
| B | 1 | .998 | .949 | .713 | .480 | .300 | .229 | .191 | .136 | .103 | .075 |
| B | 2 | .997 | .967 | .754 | .515 | .320 | .246 | .188 | .125 | .088 | .055 |
| BP | 1 | .999 | .979 | .876 | .730 | .562 | .499 | .444 | .341 | .256 | .186 |
| BP | 2 | .997 | .979 | .882 | .756 | .556 | .477 | .430 | .334 | .253 | .184 |
| BP4 | 1 | .998 | .967 | .842 | .651 | .452 | .377 | .302 | .222 | .147 | .108 |
| BP4 | 2 | .997 | .969 | .802 | .624 | .402 | .302 | .247 | .175 | .137 | .101 |
| a straight line through the last two frames | | 1.000 | .973 | .904 | .822 | .750 | .697 | .652 | .566 | .475 | .369 |

What is lost in one tick, before and at the join (added after the report's reading):

| Arm | Tick 7 to 8, seed 1 | seed 2 | Tick 8 to 9 (the seam of a block), seed 1 | seed 2 |
|---|---|---|---|---|
| S | .077 | .083 | .060 | .062 |
| SD | .077 | .078 | .067 | .072 |
| BW | .097 | .095 | .077 | .072 |
| R | .102 | .106 | .066 | .071 |

Of the food discs that fly straight for 16 ticks and are held at tick 8, the share still held at tick 16 (added after the report's reading):

| Arm | work, seed 1 | seed 2 | spare3001, seed 1 | seed 2 | spare3002, seed 1 | seed 2 | spare3003, seed 1 | seed 2 |
|---|---|---|---|---|---|---|---|---|
| SD | .469 | .448 | .450 | .447 | .472 | .432 | .458 | .418 |
| BW | .366 | .336 | .312 | .316 | .366 | .349 | .372 | .392 |
| R | .309 | .290 | .328 | .261 | .323 | .348 | .303 | .312 |
| S | .174 | .269 | .175 | .259 | .128 | .256 | .179 | .243 |

- **No extra loss shows at the first tick after the join:** the block loses more from tick 7 to tick 8 than from tick 8 to tick 9.
- **Over the second block the block keeps fewer of its discs than SD:** .312 to .392 against .418 to .472, lower on all eight exam-and-seed cells.

**Discs not found at all in the dreamed frame:**

| Arm | Dreamed tick | work, seed 1 | seed 2 | spare3001, seed 1 | seed 2 | spare3002, seed 1 | seed 2 | spare3003, seed 1 | seed 2 |
|---|---|---|---|---|---|---|---|---|---|
| S | 8 | .062 | .039 | .055 | .032 | .048 | .035 | .045 | .034 |
| S | 16 | .370 | .265 | .372 | .287 | .372 | .276 | .346 | .233 |
| SD | 8 | .004 | .007 | .001 | .002 | .003 | .003 | .001 | .002 |
| SD | 16 | .070 | .096 | .056 | .071 | .052 | .086 | .055 | .068 |
| BW | 8 | .058 | .061 | .049 | .045 | .049 | .044 | .037 | .042 |
| BW | 16 | .335 | .321 | .321 | .320 | .344 | .320 | .318 | .290 |
| BPW | 8 | .044 | .050 | .046 | .034 | .046 | .032 | .036 | .028 |
| BPW | 16 | .292 | .263 | .282 | .246 | .310 | .263 | .264 | .217 |
| BPW4 | 8 | .017 | .026 | .022 | .015 | .021 | .016 | .018 | .015 |
| BPW4 | 16 | .162 | .166 | .176 | .164 | .194 | .152 | .135 | .119 |
| R | 8 | .059 | .082 | .057 | .062 | .044 | .064 | .051 | .054 |
| R | 16 | .271 | .292 | .294 | .285 | .295 | .299 | .264 | .244 |
| R8 | 8 | .091 | .042 | .078 | .024 | .066 | .031 | .070 | .023 |
| R8 | 16 | .461 | .209 | .487 | .192 | .478 | .206 | .464 | .159 |
| B | 8 | .291 | .201 | .238 | .184 | .242 | .177 | .250 | .155 |
| B | 16 | .810 | .792 | .811 | .800 | .801 | .793 | .787 | .780 |
| BP | 8 | .065 | .055 | .062 | .039 | .063 | .033 | .051 | .036 |
| BP | 16 | .376 | .264 | .380 | .261 | .387 | .270 | .354 | .239 |
| BP4 | 8 | .027 | .021 | .022 | .013 | .025 | .014 | .023 | .013 |
| BP4 | 16 | .198 | .171 | .203 | .143 | .213 | .157 | .194 | .133 |

SD's dream has lost under a tenth of the food discs at tick 16 where the block and the plain model have lost about a third. This count has a high chance level (section 6), so read it as a sign of a dissolved picture, not of a place.

## 6. The cleaning passes (reading 3)

| Comparison | Dreamed tick | work, seed 1 | seed 2 | spare3001, seed 1 | seed 2 | spare3002, seed 1 | seed 2 | spare3003, seed 1 | seed 2 | By the rule | By the centre rule, the same rule | Checkpoints of six with the first arm higher (working exam), seed 1 | seed 2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| BPW4 against BPW | 8 | −.063 | −.047 | −.055 | −.069 | −.063 | −.048 | −.066 | −.048 | **behind** | behind | 0 | 0 |
| BPW4 against BPW | 16 | −.039 | −.019 | −.017 | −.018 | −.023 | −.023 | −.015 | −.030 | **not told apart** | not told apart | 0 | 0 |
| BPW against BW | 8 | −.025 | +.004 | −.026 | +.011 | −.012 | +.007 | +.000 | +.002 | **not told apart** | not told apart | 0 | 4 |
| BPW against BW | 16 | −.009 | +.003 | −.003 | +.009 | −.014 | +.001 | −.009 | −.015 | **not told apart** | not told apart | 1 | 3 |

| Comparison | Dreamed tick | By the rule, six checkpoints | The same verdict with any one checkpoint left out (of 6 ways) | On the last three checkpoints | At 60,000 ticks alone |
|---|---|---|---|---|---|
| BPW4 against BPW | 8 | behind | 6 | behind | behind |
| BPW4 against BPW | 16 | not told apart | 6 | not told apart | not told apart |
| BPW against BW | 8 | not told apart | 6 | not told apart | not told apart |
| BPW against BW | 16 | not told apart | 6 | not told apart | not told apart |

The poison (no rule set):

| Comparison | Dreamed tick | work, seed 1 | seed 2 | spare3001, seed 1 | seed 2 | spare3002, seed 1 | seed 2 | spare3003, seed 1 | seed 2 |
|---|---|---|---|---|---|---|---|---|---|
| BPW4 against BPW | 8 | −.123 | −.132 | −.118 | −.134 | −.122 | −.106 | −.109 | −.116 |
| BPW4 against BPW | 16 | −.069 | −.089 | −.049 | −.091 | −.051 | −.106 | −.064 | −.109 |

- **With 4 passes the block taught with noise holds fewer discs in place than with 1 pass,** on every exam and both seeds: the food by .047 to .069 at tick 8, the poison by .106 to .134.
- **Taught with noise and read with 1 pass, it is not told apart from the block from blanks.**

**Where a food disc is at dreamed tick 16** (added after the report's reading):

| | Within 2 px, 1 pass | 4 passes | Found, 2 to 4 px off, 1 pass | 4 passes | Found, over 4 px off, 1 pass | 4 passes | Not found, 1 pass | 4 passes |
|---|---|---|---|---|---|---|---|---|
| seed 1 | .121 | .082 | .172 | .169 | .414 | .587 | .292 | .162 |
| seed 2 | .127 | .108 | .203 | .176 | .407 | .550 | .263 | .166 |

**The discs one pass does not find** (added after the report's reading):

| | Not found with 1 pass (share of all) | Of those, found with 4 passes | within 2 px | over 4 px off |
|---|---|---|---|---|
| seed 1 | .292 | .543 | .018 | .480 |
| seed 2 | .263 | .511 | .015 | .454 |

**What "found" is worth** (added after the report's reading):

| Discs | Found | Held within 2 px |
|---|---|---|
| food | .436 | .012 |
| poison | .664 | .035 |

- **Four passes keep a whole disc in the picture where one pass lets it dissolve, but rarely near its place.** Of the food discs that one pass has lost at tick 16, four passes show about half, nearly all of them more than 4 px off.
- **"Found" alone says little:** a sharp food disc at an unrelated place is "found" in .436 of the cases. So the first report's "the passes save discs" said too much.
- **Why 4 passes cannot win on this number** (the code reader's point, made before the scoring): a dream of 4 passes is one throw of the dice. With 1 pass the model paints the mean of what it holds possible; with 4 it paints one sharp possibility, and on a distance a throw cannot beat the mean. The report's reader checked it: the mean picture of 8 four-pass dreams holds .459 and .495 at tick 8, a single one .404 and .454, one pass .473 and .502.
- **A stored 4-pass number is one throw.** With 8 throws the reader's six-checkpoint mean moves between .397 and .418 on seed 1 and between .441 and .465 on seed 2; the verdict stands with any of them.

## 7. Blanks or none (reading 4)

| Comparison | Dreamed tick | work, seed 1 | seed 2 | spare3001, seed 1 | seed 2 | spare3002, seed 1 | seed 2 | spare3003, seed 1 | seed 2 | By the rule | By the centre rule, the same rule | Checkpoints of six with the first arm higher (working exam), seed 1 | seed 2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R against BW | 8 | −.047 | −.031 | −.048 | −.057 | −.039 | −.047 | −.021 | −.028 | **behind** | behind | 0 | 1 |
| R against BW | 16 | −.022 | −.021 | −.011 | −.011 | −.016 | −.009 | −.014 | −.025 | **not told apart** | not told apart | 1 | 1 |
| R8 against R | 8 | −.078 | +.098 | −.069 | +.128 | −.062 | +.118 | −.101 | +.104 | **not told apart** | not told apart | 0 | 6 |
| R8 against R | 16 | −.050 | +.072 | −.033 | +.069 | −.048 | +.056 | −.043 | +.068 | **not told apart** | not told apart | 0 | 6 |
| R against S | 8 | +.192 | +.165 | +.165 | +.130 | +.139 | +.125 | +.175 | +.160 | **ahead** | ahead | 6 | 6 |
| R against S | 16 | +.061 | +.031 | +.044 | +.028 | +.055 | +.037 | +.050 | +.034 | **ahead** | ahead | 6 | 6 |
| R against SD | 8 | −.101 | −.074 | −.128 | −.123 | −.149 | −.133 | −.107 | −.073 | **behind** | behind | 0 | 0 |
| R against SD | 16 | −.074 | −.067 | −.080 | −.081 | −.085 | −.063 | −.072 | −.049 | **behind** | behind | 0 | 0 |

| Comparison | Dreamed tick | By the rule, six checkpoints | The same verdict with any one checkpoint left out (of 6 ways) | On the last three checkpoints | At 60,000 ticks alone |
|---|---|---|---|---|---|
| R against BW | 8 | behind | 4 | not told apart | not told apart |
| R against BW | 16 | not told apart | 6 | not told apart | not told apart |
| R8 against R | 8 | not told apart | 6 | not told apart | not told apart |
| R8 against R | 16 | not told apart | 6 | not told apart | not told apart |
| R against S | 8 | ahead | 6 | ahead | ahead |
| R against S | 16 | ahead | 3 | ahead | ahead |
| R against SD | 8 | behind | 6 | behind | behind |
| R against SD | 16 | behind | 6 | behind | behind |

**R less the block from blanks, checkpoint by checkpoint** (added after the report's reading):

| Seed | 35k | 40k | 45k | 50k | 55k | 60k |
|---|---|---|---|---|---|---|
| 1 | −.063 | −.069 | −.029 | −.029 | −.043 | +.002 |
| 2 | −.098 | −.061 | −.029 | −.034 | −.027 | +.004 |

- **Without blanks the block works:** R is ahead of the plain model on every exam at tick 8.
- **"Behind the block from blanks at tick 8" does not stand firm.** It is the rule's verdict over six checkpoints, but with the 35,000 or the 40,000 checkpoint left out, or on the last three alone, the rule says "not told apart". The gap closes through the half and is gone at 60,000 ticks.
- **And R against BW is not blanks alone.** BW has its places born wide and R has not (the option is for blank places); R has 384 tokens to BW's 512; R gives its first future frame out at the place of the oldest of its 8 frames. The pair that differs in the blanks alone is R against the first form B, where R is far ahead (below).
- **R8, the last 8 frames in and the next 8 out: no verdict.** Seed 1 is behind R on every exam (by .062 to .101 at tick 8) and seed 2 ahead of it on every exam (by .098 to .128), at all six checkpoints each. Seed 2's life is level with SD at tick 8; seed 1's stopped improving near 45,000 ticks, in a world in which R, BW and SD did not stop. Why is not in the files.

### The first form of the block from blanks

How far a dream has come from holding the last frame still, through each life: the dream's error at dreamed tick 8 as a share of the error of the model's own repainted last frame (1: nothing learnt).

| Life | 5k | 10k | 15k | 20k | 25k | 30k | 35k | 40k | 45k | 50k | 55k | 60k |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S, seed 1 | .760 | .697 | .656 | .626 | .612 | .595 | .559 | .534 | .510 | .500 | .482 | .461 |
| S, seed 2 | .656 | .633 | .626 | .601 | .574 | .525 | .510 | .491 | .464 | .439 | .442 | .400 |
| SD, seed 1 | .655 | .616 | .510 | .437 | .398 | .340 | .325 | .311 | .287 | .295 | .278 | .265 |
| SD, seed 2 | .624 | .599 | .537 | .464 | .407 | .390 | .338 | .307 | .309 | .296 | .276 | .273 |
| BW, seed 1 | .633 | .593 | .493 | .436 | .404 | .379 | .363 | .349 | .339 | .332 | .313 | .315 |
| BW, seed 2 | .680 | .605 | .498 | .456 | .417 | .382 | .355 | .334 | .328 | .322 | .307 | .300 |
| BPW, seed 1 | .685 | .601 | .491 | .434 | .408 | .392 | .372 | .356 | .342 | .332 | .324 | .320 |
| BPW, seed 2 | .631 | .486 | .442 | .404 | .371 | .347 | .340 | .315 | .316 | .305 | .296 | .285 |
| R, seed 1 | .789 | .745 | .559 | .484 | .456 | .420 | .400 | .374 | .362 | .352 | .334 | .319 |
| R, seed 2 | .774 | .731 | .556 | .491 | .439 | .430 | .399 | .363 | .338 | .329 | .316 | .299 |
| R8, seed 1 | .761 | .606 | .537 | .500 | .468 | .447 | .425 | .416 | .395 | .387 | .376 | .375 |
| R8, seed 2 | .689 | .602 | .539 | .448 | .397 | .358 | .333 | .301 | .297 | .283 | .269 | .266 |
| B, seed 1 | .994 | .973 | .953 | .945 | .672 | .596 | .555 | .535 | .516 | .502 | .426 | .390 |
| B, seed 2 | .993 | .978 | .925 | .734 | .591 | .534 | .507 | .483 | .458 | .426 | .378 | .345 |
| BP, seed 1 | .994 | .640 | .571 | .471 | .421 | .380 | .348 | .343 | .333 | .320 | .321 | .307 |
| BP, seed 2 | .992 | .974 | .728 | .479 | .409 | .372 | .346 | .325 | .313 | .301 | .301 | .284 |

The same at dreamed tick 1:

| Life | 5k | 10k | 15k | 20k | 25k | 30k | 35k | 40k | 45k | 50k | 55k | 60k |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S, seed 1 | .752 | .639 | .579 | .557 | .534 | .525 | .504 | .495 | .485 | .482 | .473 | .465 |
| S, seed 2 | .737 | .648 | .599 | .564 | .554 | .533 | .514 | .496 | .492 | .480 | .472 | .469 |
| SD, seed 1 | .802 | .656 | .553 | .515 | .483 | .457 | .449 | .439 | .425 | .430 | .417 | .416 |
| SD, seed 2 | .803 | .659 | .592 | .550 | .524 | .510 | .482 | .461 | .465 | .451 | .441 | .432 |
| BW, seed 1 | .782 | .613 | .539 | .500 | .470 | .460 | .441 | .433 | .435 | .431 | .425 | .426 |
| BW, seed 2 | .820 | .660 | .574 | .528 | .501 | .471 | .460 | .457 | .460 | .446 | .437 | .423 |
| BPW, seed 1 | .809 | .644 | .556 | .515 | .482 | .471 | .457 | .448 | .443 | .443 | .443 | .443 |
| BPW, seed 2 | .764 | .615 | .531 | .510 | .485 | .476 | .468 | .454 | .464 | .453 | .439 | .441 |
| R, seed 1 | .864 | .736 | .605 | .544 | .532 | .499 | .486 | .477 | .468 | .462 | .453 | .450 |
| R, seed 2 | .874 | .772 | .619 | .561 | .536 | .519 | .506 | .489 | .485 | .482 | .471 | .459 |
| R8, seed 1 | .868 | .633 | .548 | .518 | .500 | .485 | .475 | .472 | .465 | .468 | .460 | .464 |
| R8, seed 2 | .874 | .686 | .585 | .528 | .505 | .487 | .469 | .454 | .448 | .438 | .427 | .420 |
| B, seed 1 | .999 | .993 | .972 | .967 | .946 | .940 | .922 | .657 | .600 | .553 | .527 | .504 |
| B, seed 2 | .995 | .999 | .981 | .985 | .863 | .619 | .539 | .516 | .508 | .483 | .480 | .482 |
| BP, seed 1 | 1.000 | .679 | .606 | .542 | .494 | .454 | .446 | .439 | .436 | .430 | .425 | .428 |
| BP, seed 2 | 1.000 | .996 | .812 | .575 | .516 | .498 | .482 | .477 | .469 | .460 | .457 | .445 |

- **B sat at 1 for the first 15,000 to 20,000 ticks at dreamed tick 8, and at dreamed tick 1 for 30,000 to 35,000 ticks on seed 1.** BP, its sibling taught with noise, left earlier.
- **Mended, the block from blanks leaves as early as the other arms.**
- **The arms without blanks never sat there,** though R was the slowest of the working arms to start (.745 and .731 at 10,000 ticks).

| Comparison | Dreamed tick | work, seed 1 | seed 2 | spare3001, seed 1 | seed 2 | spare3002, seed 1 | seed 2 | spare3003, seed 1 | seed 2 | By the rule | By the centre rule, the same rule | Checkpoints of six with the first arm higher (working exam), seed 1 | seed 2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B against S | 8 | −.053 | −.049 | −.056 | −.054 | −.090 | −.061 | −.075 | −.045 | **behind** | behind | 2 | 2 |
| B against S | 16 | −.026 | −.043 | −.024 | −.037 | −.020 | −.040 | −.017 | −.046 | **not told apart** | not told apart | 1 | 1 |
| B against SD | 8 | −.346 | −.288 | −.349 | −.306 | −.378 | −.319 | −.357 | −.277 | **behind** | behind | 0 | 0 |
| B against SD | 16 | −.160 | −.141 | −.148 | −.146 | −.161 | −.140 | −.139 | −.130 | **behind** | behind | 0 | 0 |
| BP4 against BP | 8 | −.053 | −.049 | −.044 | −.063 | −.057 | −.060 | −.061 | −.049 | **behind** | behind | 0 | 0 |
| BP4 against BP | 16 | −.010 | −.035 | −.020 | −.017 | −.015 | −.027 | −.021 | −.028 | **not told apart** | not told apart | 1 | 0 |
| BW against B | 8 | +.292 | +.245 | +.269 | +.241 | +.268 | +.232 | +.271 | +.233 | **ahead** | ahead | 6 | 6 |
| BW against B | 16 | +.109 | +.095 | +.079 | +.075 | +.092 | +.086 | +.080 | +.105 | **ahead** | ahead | 6 | 6 |
| R against B | 8 | +.245 | +.214 | +.221 | +.183 | +.229 | +.186 | +.250 | +.204 | **ahead** | ahead | 6 | 6 |
| R against B | 16 | +.087 | +.074 | +.068 | +.064 | +.076 | +.077 | +.067 | +.080 | **ahead** | ahead | 6 | 6 |

| Comparison | Dreamed tick | By the rule, six checkpoints | The same verdict with any one checkpoint left out (of 6 ways) | On the last three checkpoints | At 60,000 ticks alone |
|---|---|---|---|---|---|
| B against S | 8 | behind | 6 | not told apart | ahead |
| B against S | 16 | not told apart | 6 | not told apart | not told apart |
| B against SD | 8 | behind | 6 | behind | behind |
| B against SD | 16 | behind | 6 | behind | behind |
| BW against B | 8 | ahead | 6 | ahead | ahead |
| BW against B | 16 | ahead | 6 | ahead | ahead |
| R against B | 8 | ahead | 6 | ahead | ahead |
| R against B | 16 | ahead | 6 | ahead | not told apart |

Over the second half the first form averages under the plain model, because it started late. It is climbing steeply: at 60,000 ticks alone it is above the plain model on every exam and .10 to .13 under the mended block (next table).

## 8. The last checkpoint, every checkpoint, and what stands beside

**At 60,000 ticks alone** (added after the report's reading; one checkpoint):

| Arm | work, seed 1 | seed 2 | spare3001, seed 1 | seed 2 | spare3002, seed 1 | seed 2 | spare3003, seed 1 | seed 2 |
|---|---|---|---|---|---|---|---|---|
| one frame at a time (S) | .334 | .420 | .326 | .338 | .365 | .375 | .314 | .381 |
| one frame at a time, taught on dreamed steps (SD) | .631 | .586 | .596 | .578 | .605 | .654 | .590 | .605 |
| a block of 8 from blanks, wide places (BW) | .539 | .561 | .527 | .535 | .482 | .504 | .486 | .541 |
| a block of 8 from noise, wide places, 1 pass (BPW) | .529 | .574 | .508 | .537 | .473 | .521 | .500 | .512 |
| the same, 4 passes (BPW4) | .465 | .512 | .447 | .457 | .395 | .461 | .424 | .480 |
| a block of 8 without blanks, 24 past frames (R) | .535 | .551 | .486 | .533 | .496 | .512 | .525 | .562 |
| a block of 8 without blanks, 8 past frames (R8) | .391 | .627 | .387 | .627 | .381 | .602 | .361 | .645 |
| a block of 8 from blanks, as first run (B) | .410 | .459 | .381 | .430 | .369 | .426 | .373 | .453 |
| a block of 8 from noise, as first run, 1 pass (BP) | .553 | .545 | .516 | .529 | .494 | .514 | .525 | .555 |
| the same, 4 passes (BP4) | .484 | .490 | .449 | .479 | .445 | .471 | .455 | .484 |
| a straight line through the last two frames | .635 | .635 | .570 | .570 | .602 | .602 | .625 | .625 |

Six-checkpoint means are all under the straight line. At the last checkpoint SD is over the line on two exams on both seeds, and R8's seed 2 on two.

**The food held at dreamed tick 8, checkpoint by checkpoint** (the first exam):

| Life | 35k | 40k | 45k | 50k | 55k | 60k | Mean | Spread (standard deviation) |
|---|---|---|---|---|---|---|---|---|
| S, seed 1 | .193 | .225 | .258 | .273 | .289 | .334 | .262 | .049 |
| S, seed 2 | .248 | .266 | .289 | .312 | .320 | .420 | .309 | .061 |
| SD, seed 1 | .494 | .516 | .545 | .553 | .592 | .631 | .555 | .050 |
| SD, seed 2 | .477 | .541 | .521 | .568 | .600 | .586 | .549 | .046 |
| BW, seed 1 | .426 | .479 | .482 | .508 | .574 | .539 | .501 | .052 |
| BW, seed 2 | .441 | .527 | .504 | .488 | .512 | .561 | .506 | .040 |
| BPW, seed 1 | .404 | .453 | .463 | .496 | .514 | .529 | .477 | .046 |
| BPW, seed 2 | .447 | .492 | .488 | .520 | .533 | .574 | .509 | .044 |
| BPW4, seed 1 | .352 | .365 | .402 | .445 | .453 | .465 | .414 | .048 |
| BPW4, seed 2 | .406 | .451 | .424 | .482 | .496 | .512 | .462 | .042 |
| R, seed 1 | .395 | .422 | .438 | .439 | .496 | .535 | .454 | .052 |
| R, seed 2 | .355 | .449 | .486 | .498 | .508 | .551 | .475 | .067 |
| R8, seed 1 | .303 | .326 | .410 | .408 | .418 | .391 | .376 | .049 |
| R8, seed 2 | .488 | .562 | .551 | .588 | .621 | .627 | .573 | .051 |
| B, seed 1 | .078 | .121 | .148 | .170 | .328 | .410 | .209 | .130 |
| B, seed 2 | .119 | .131 | .219 | .246 | .391 | .459 | .261 | .138 |
| BP, seed 1 | .438 | .396 | .467 | .510 | .482 | .553 | .474 | .055 |
| BP, seed 2 | .439 | .502 | .502 | .520 | .531 | .545 | .507 | .037 |
| BP4, seed 1 | .391 | .354 | .404 | .447 | .447 | .484 | .421 | .047 |
| BP4, seed 2 | .416 | .424 | .467 | .461 | .490 | .490 | .458 | .032 |

**At dreamed tick 16:**

| Life | 35k | 40k | 45k | 50k | 55k | 60k | Mean | Spread (standard deviation) |
|---|---|---|---|---|---|---|---|---|
| S, seed 1 | .016 | .020 | .039 | .062 | .068 | .082 | .048 | .027 |
| S, seed 2 | .045 | .062 | .055 | .084 | .084 | .100 | .072 | .021 |
| SD, seed 1 | .131 | .156 | .199 | .180 | .203 | .225 | .182 | .034 |
| SD, seed 2 | .111 | .160 | .125 | .189 | .238 | .193 | .170 | .047 |
| BW, seed 1 | .088 | .119 | .135 | .119 | .178 | .146 | .131 | .030 |
| BW, seed 2 | .088 | .145 | .096 | .127 | .146 | .141 | .124 | .026 |
| BPW, seed 1 | .070 | .105 | .127 | .111 | .152 | .162 | .121 | .033 |
| BPW, seed 2 | .094 | .135 | .131 | .127 | .123 | .152 | .127 | .019 |
| BPW4, seed 1 | .057 | .053 | .080 | .092 | .105 | .105 | .082 | .023 |
| BPW4, seed 2 | .076 | .111 | .105 | .121 | .104 | .129 | .108 | .018 |
| R, seed 1 | .066 | .082 | .104 | .100 | .129 | .172 | .109 | .037 |
| R, seed 2 | .057 | .100 | .100 | .092 | .129 | .139 | .103 | .029 |
| R8, seed 1 | .039 | .037 | .062 | .064 | .084 | .062 | .058 | .018 |
| R8, seed 2 | .123 | .150 | .145 | .168 | .211 | .250 | .174 | .047 |
| B, seed 1 | .000 | .000 | .000 | .006 | .031 | .096 | .022 | .038 |
| B, seed 2 | .000 | .000 | .000 | .002 | .045 | .125 | .029 | .050 |
| BP, seed 1 | .086 | .082 | .107 | .109 | .090 | .129 | .101 | .018 |
| BP, seed 2 | .094 | .125 | .107 | .121 | .145 | .152 | .124 | .022 |
| BP4, seed 1 | .084 | .088 | .084 | .092 | .074 | .121 | .090 | .016 |
| BP4, seed 2 | .082 | .080 | .090 | .088 | .088 | .104 | .089 | .008 |

**The next frame, checkpoint by checkpoint** (added after the report's reading):

| Life | 35k | 40k | 45k | 50k | 55k | 60k |
|---|---|---|---|---|---|---|
| S, seed 1 | .513 | .519 | .522 | .529 | .535 | .539 |
| S, seed 2 | .513 | .528 | .533 | .537 | .541 | .545 |
| SD, seed 1 | .567 | .572 | .580 | .583 | .591 | .591 |
| SD, seed 2 | .543 | .555 | .560 | .562 | .571 | .572 |
| BW, seed 1 | .567 | .579 | .579 | .579 | .580 | .581 |
| BW, seed 2 | .564 | .558 | .566 | .571 | .570 | .580 |
| R, seed 1 | .525 | .535 | .545 | .546 | .556 | .555 |
| R, seed 2 | .525 | .534 | .539 | .541 | .545 | .550 |
| R8, seed 1 | .539 | .543 | .545 | .540 | .547 | .544 |
| R8, seed 2 | .561 | .572 | .573 | .581 | .585 | .589 |

- **At dreamed tick 8 SD and the blocks rise through the second half.** R8's seed 1 does not rise after 45,000 ticks.
- **The next frame of the block's seed 1 is flat from 40,000 ticks,** while its tick 8 still rises.
- **The order of the arms is not fixed:** SD's lead over the block holds or widens (by the mean of the four exams, .073 at 35,000 ticks and .097 at 60,000 on seed 1, .035 and .071 on seed 2); the block's lead over the plain model narrows slowly (.221 to .174, and .189 to .157); its lead over R closes.

**By the centre rule,** which does not count a disc painted at another size as in place (dreamed tick 8, then tick 16):

| Arm | work, seed 1 | seed 2 | spare3001, seed 1 | seed 2 | spare3002, seed 1 | seed 2 | spare3003, seed 1 | seed 2 |
|---|---|---|---|---|---|---|---|---|
| one frame at a time (S) | .258 | .314 | .258 | .289 | .276 | .292 | .265 | .307 |
| one frame at a time, taught on dreamed steps (SD) | .553 | .552 | .557 | .546 | .566 | .550 | .548 | .541 |
| a block of 8 from blanks, wide places (BW) | .502 | .511 | .471 | .478 | .454 | .465 | .464 | .493 |
| a block of 8 from noise, wide places, 1 pass (BPW) | .476 | .510 | .448 | .485 | .446 | .475 | .462 | .501 |
| the same, 4 passes (BPW4) | .411 | .460 | .387 | .421 | .375 | .423 | .396 | .447 |
| a block of 8 without blanks, 24 past frames (R) | .454 | .476 | .422 | .426 | .412 | .426 | .439 | .463 |
| a block of 8 without blanks, 8 past frames (R8) | .372 | .573 | .353 | .548 | .347 | .537 | .339 | .576 |
| a block of 8 from blanks, as first run (B) | .207 | .253 | .198 | .238 | .181 | .228 | .188 | .262 |
| a block of 8 from noise, as first run, 1 pass (BP) | .477 | .508 | .446 | .488 | .456 | .456 | .460 | .486 |
| the same, 4 passes (BP4) | .419 | .457 | .402 | .423 | .398 | .398 | .394 | .438 |

| Arm | work, seed 1 | seed 2 | spare3001, seed 1 | seed 2 | spare3002, seed 1 | seed 2 | spare3003, seed 1 | seed 2 |
|---|---|---|---|---|---|---|---|---|
| one frame at a time (S) | .048 | .071 | .043 | .060 | .041 | .059 | .042 | .062 |
| one frame at a time, taught on dreamed steps (SD) | .182 | .168 | .170 | .167 | .183 | .163 | .162 | .148 |
| a block of 8 from blanks, wide places (BW) | .130 | .124 | .102 | .098 | .112 | .105 | .103 | .122 |
| a block of 8 from noise, wide places, 1 pass (BPW) | .118 | .128 | .096 | .102 | .097 | .104 | .096 | .107 |
| the same, 4 passes (BPW4) | .085 | .103 | .077 | .082 | .072 | .080 | .078 | .080 |
| a block of 8 without blanks, 24 past frames (R) | .108 | .102 | .089 | .082 | .094 | .095 | .087 | .097 |
| a block of 8 without blanks, 8 past frames (R8) | .057 | .176 | .053 | .155 | .047 | .152 | .047 | .162 |
| a block of 8 from blanks, as first run (B) | .023 | .028 | .022 | .021 | .021 | .020 | .023 | .018 |
| a block of 8 from noise, as first run, 1 pass (BP) | .104 | .120 | .085 | .107 | .090 | .103 | .092 | .108 |
| the same, 4 passes (BP4) | .088 | .089 | .066 | .085 | .076 | .078 | .066 | .084 |

**Other numbers on the first exam:**

| Number | S, seed 1 | S, seed 2 | SD, seed 1 | SD, seed 2 | BW, seed 1 | BW, seed 2 | BPW, seed 1 | BPW, seed 2 | BPW4, seed 1 | BPW4, seed 2 | R, seed 1 | R, seed 2 | R8, seed 1 | R8, seed 2 | B, seed 1 | B, seed 2 | BP, seed 1 | BP, seed 2 | BP4, seed 1 | BP4, seed 2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Food not found at dreamed tick 8 | .062 | .039 | .004 | .007 | .058 | .061 | .044 | .050 | .017 | .026 | .059 | .082 | .091 | .042 | .291 | .201 | .065 | .055 | .027 | .021 |
| Food not found at dreamed tick 16 | .370 | .265 | .070 | .096 | .335 | .321 | .292 | .263 | .162 | .166 | .271 | .292 | .461 | .209 | .810 | .792 | .376 | .264 | .198 | .171 |
| The radius a food disc is painted at, as a share of its own, dreamed tick 8 | .996 | 1.012 | 1.019 | 1.009 | 1.008 | 1.005 | 1.000 | 1.006 | 1.017 | 1.016 | 1.005 | 1.005 | .997 | 1.009 | .931 | .946 | .996 | 1.010 | 1.018 | 1.018 |
| The same at dreamed tick 16 | .967 | .995 | 1.025 | .996 | .989 | .982 | .993 | 1.000 | 1.012 | 1.006 | .993 | .999 | .959 | 1.003 | .870 | .864 | .980 | .987 | 1.002 | 1.010 |
| Poison held at dreamed tick 8 | .290 | .343 | .563 | .475 | .598 | .587 | .561 | .618 | .438 | .486 | .549 | .560 | .515 | .637 | .300 | .320 | .562 | .556 | .452 | .402 |
| Poison held at dreamed tick 16 | .051 | .082 | .177 | .115 | .205 | .230 | .193 | .239 | .124 | .150 | .167 | .166 | .163 | .258 | .075 | .055 | .186 | .184 | .108 | .101 |
| Poison at dreamed tick 8, the centre rule | .292 | .348 | .567 | .480 | .609 | .587 | .562 | .625 | .446 | .487 | .548 | .564 | .524 | .642 | .300 | .308 | .568 | .562 | .456 | .398 |
| Next-frame skill, the whole frame | .526 | .533 | .581 | .561 | .578 | .568 | .562 | .567 | .468 | .471 | .544 | .539 | .543 | .577 | .387 | .521 | .577 | .554 | .501 | .472 |
| The same for the last frame repainted by the model (the zero of that skill) | .021 | .041 | .023 | .035 | .022 | .034 | .017 | .044 | .017 | .044 | .020 | .043 | .022 | .044 | .022 | .044 | .024 | .040 | .024 | .040 |
| Next-frame skill, the food's pixels | .783 | .802 | .793 | .794 | .812 | .809 | .798 | .811 | .746 | .751 | .765 | .756 | .761 | .809 | .539 | .750 | .804 | .792 | .761 | .752 |
| The dream's error as a share of holding the last frame still, dreamed tick 1 | .484 | .487 | .429 | .455 | .432 | .447 | .446 | .453 | .542 | .554 | .466 | .482 | .467 | .443 | .627 | .501 | .434 | .465 | .512 | .551 |
| The same at dreamed tick 8 | .508 | .458 | .293 | .300 | .335 | .324 | .341 | .310 | .384 | .351 | .357 | .341 | .395 | .292 | .487 | .433 | .329 | .312 | .372 | .360 |
| The same at dreamed tick 16 | .672 | .643 | .469 | .475 | .482 | .474 | .491 | .455 | .573 | .534 | .514 | .498 | .538 | .438 | .562 | .558 | .471 | .461 | .560 | .565 |

**What needs no net** (the share within 2 px; the third column names the yardstick):

| Exam | Thing | | Dreamed tick 4 | Dreamed tick 8 | Dreamed tick 16 |
|---|---|---|---|---|---|
| work | food | the last frame held still | .020 | .008 | .006 |
| work | food | a straight line through the last two true places | .811 | .641 | .371 |
| work | food | a straight line through the last two frames | .807 | .635 | .297 |
| work | poison | the last frame held still | .043 | .023 | .006 |
| work | poison | a straight line through the last two true places | .902 | .795 | .592 |
| work | poison | a straight line through the last two frames | .904 | .750 | .369 |
| spare3001 | food | a straight line through the last two frames | .793 | .570 | .246 |
| spare3001 | poison | a straight line through the last two frames | .904 | .764 | .385 |
| spare3002 | food | a straight line through the last two frames | .783 | .602 | .246 |
| spare3002 | poison | a straight line through the last two frames | .930 | .768 | .389 |
| spare3003 | food | a straight line through the last two frames | .801 | .625 | .246 |
| spare3003 | poison | a straight line through the last two frames | .893 | .713 | .352 |

**The lives** (the fourth and fifth columns are errors in grey levels a pixel):

| Life | Minutes | Ticks a second | Its picture of the next frame over the last 10,000 ticks, rms a pixel | Copying the last frame | Predictor's parameters |
|---|---|---|---|---|---|
| S, seed 1 | 70 | 14.3 | 10.33 | 16.41 | 2,703,616 |
| S, seed 2 | 70 | 14.2 | 10.03 | 16.65 | 2,703,616 |
| SD, seed 1 | 147 | 6.8 | 9.64 | 16.41 | 2,703,616 |
| SD, seed 2 | 147 | 6.8 | 9.69 | 16.65 | 2,703,616 |
| BW, seed 1 | 82 | 12.2 | 10.11 | 16.41 | 2,703,808 |
| BW, seed 2 | 82 | 12.2 | 10.08 | 16.65 | 2,703,808 |
| BPW, seed 1 | 82 | 12.2 | 10.35 | 16.41 | 2,753,728 |
| BPW, seed 2 | 92 | 10.8 | 10.01 | 16.65 | 2,753,728 |
| R, seed 1 | 87 | 11.5 | 10.49 | 16.41 | 2,703,616 |
| R, seed 2 | 87 | 11.5 | 10.57 | 16.65 | 2,703,616 |
| R8, seed 1 | 96 | 10.4 | 10.52 | 16.41 | 2,700,544 |
| R8, seed 2 | 96 | 10.4 | 9.92 | 16.65 | 2,700,544 |
| B, seed 1 | 145 | 6.9 | 11.70 | 16.41 | 2,703,808 |
| B, seed 2 | 145 | 6.9 | 11.00 | 16.65 | 2,703,808 |
| BP, seed 1 | 145 | 6.9 | 10.20 | 16.41 | 2,753,728 |
| BP, seed 2 | 145 | 6.9 | 10.37 | 16.65 | 2,753,728 |

### Against what I expected

- The block ahead of the plain model inside the block: yes, though the reason is the teaching, not the painting at once.
- The block against SD "open": behind at equal ticks, ahead at equal time.
- Blur where two discs meet: the block is behind SD there, as expected.
- A loss at the join: none at the first tick after it; a loss over the second block.
- Four passes a little better than one: no, worse.
- R not told apart from the block from blanks: at the end of the lives, yes.

## 9. The independent readings

**The code, beside the lives** (a fresh reader, no web). It found the block and noise code to do what the plan says and found no leak: the block's true frames do not reach the prediction, learning and the dream are one computation, a dream of 8 is the first 8 of a dream of 16, and with the block off the model is the committed one to the bit. What it found:

- **A block from blanks held the last frame still for a tenth to four tenths of its life** (section 7). It measured this on the running lives, showed that the starting values of a blank place were about a twelfth the size of a real token's, and that a newborn transformer on a frozen eye left at once when the places started wider. On that the block arms were run again with `--wide 1`.
- **The check "the first dreamed tick against copying the last frame" had no zero:** a model that has learnt nothing scores about +.2 against copying, because the repainted last frame beats the raw one. The report's measure is now the dream against the model's own repainted last frame.
- **Two faults in the dream of several passes** (scoring only): the second pass was given .74 of the draft, and every block of a dream had the same noise. Both were mended before any score.
- **Reading 3's number can only show a cost** (section 6).
- **How the arms differ besides what is named:** a step of learning teaches S 248 targets, all one tick ahead; SD those and 56 dreamed ones; a block arm 64, at ticks 1 to 8.
- **16 of its 67 wrong versions of the code passed my tests** (4 of 20 for the arm without blanks). Its eight tests are added.

**The report.** A second fresh reader (no web) counted 2,460 table cells again with code of its own and found none differing, rebuilt the four exams, and made 19 dreams again: bit for bit where the card was the same, within .002 of a held share where it was the other card, and with other noise for the 4-pass readings. It found the tables right and the sentences too strong. Each finding was counted again here with the project's arrays (`after154.py`, the tables marked "added after the report's reading") and the report rewritten:

- **"It does not beat our best step-by-step dreamer" held at equal ticks only.** At equal time, on the first exam, the block has been ahead of SD through the whole life (section 5).
- **"Painting 8 frames at once works" credited the way of painting.** The gain over the plain model is the gain of being taught past the first tick; SD, taught so and painting one frame at a time, gains more (section 5).
- **"R is behind the block from blanks" rested on two checkpoints** and is gone at 60,000 ticks, and the two arms differ in more than blanks (section 7).
- **"The cleaning passes save discs":** the discs kept are nearly all more than 4 px from their place, and "found" has a chance level of .436 (section 6).
- **"On the poison the block is ahead of SD on both seeds" was two things:** a real lead on slow discs that fly straight, and SD's low seed 2 (section 5).
- **"The seam costs the block little"** compared the wrong ticks: no loss shows at the join itself, one shows over the second block (section 5).
- **"The first form ends far behind"** was a mean over a life that started late; at 60,000 ticks it is above the plain model (section 7).
- **"Every arm was still improving", "level with SD on straight flights", "the best life of the experiment", "nothing reaches a straight line"** each said more than a count on all four exams bears (sections 5, 7 and 8).
- Tables without labels and terms an outside reader would not follow.

The rewritten parts were not read again. Not checked by either reader: the film, the pictures, the tests.

## 10. Limits

- **Two seeds, one run each.** R8's seeds disagree and nothing says why.
- **The reading at equal time is one exam and single checkpoints,** at this implementation's speeds.
- **The arms differ in more than how they produce the future:** in what a step of learning teaches (above), and R against BW also in the width of their places and the number of tokens.
- **The mend of the block (`--wide`) was chosen after a reader's test on one frozen eye.** Other mends were not compared.
- **The four exams are four sittings of the same checkpoints.**
- **A reading with 4 passes is one throw of the dice,** and the two cards do not give the same throw for one seed (the reader's find: its own 4-pass dreams of BPW on the other card differ from the stored ones; one-pass dreams agree).
- **One world** (discs, with variety), one block length (8), one model size, 60,000 ticks.
- **The frame-code model is not the universal model.**

## 11. Cost

- **A tick of SD's life costs 1.7 to 2.1 times a tick of the block's or the plain model's.** In the pilot, four lives to the RTX 4090, S and the block ran at 14.8 ticks a second and SD at 8.6 at tick 1,000 (SD's only line; S and the block reached 16.0 and 16.4 by tick 3,000). In the lives SD ran at 6.8 where S ran at 14.3, with other company on the card.
- A life of 60,000 ticks took 70 to 147 minutes as run, two cards shared among up to twelve lives.
- Scoring a checkpoint on an exam: 6 to 18 seconds. A scoring process holds 3 to 5 GB of a card: six at once beside a life ran a card out of memory, and three lives were scored again.

## 12. Next (each needs the owner's word)

1. **R8 again** (two more runs of each seed; about 25 minutes each alone). It is the cheapest and it decides something: whether an arm at the plain model's cost, 8 frames in and 8 out, matches SD or falls behind R.
2. **The block against SD at equal time, properly:** a block life of 120,000 ticks beside SD's 60,000, on all four exams. Two lives, about two hours each alone.
3. **A block taught on its own fed-back block.** The block keeps fewer of its discs through the second block than SD does; teaching it on what it fed back is the mend SD has. It would not touch the larger gap, the discs that turn inside the first block.
4. **Why SD is better where discs turn** is not known, and is where the block loses most.
5. **Time in the code:** an eye that takes 4 frames and gives one code (a video model's compressor merges neighbouring frames; ours does not).
6. **The block in the universal model** is the step that matters for the project and a large one in C++/CUDA. I would not start it before 1 and 2.

## Reproduce

```bash
cd visual-motor-agent/00154-frames-at-once
make test            # the block's tests and the model's other tests (no GPU)
make pilot           # every life for 3,000 ticks
make lives           # the 16 lives
make scores          # every life on the four exams, and its first-half checkpoints on the working exam
make tables          # tables154.md, the recount, the readings added after, the report, the prose check
make images; make video
```

The scratch scripts are in `~/data/research/visual-motor-agent/exp_00154/scratch/`; the files the lives ran are kept in `exp_00154/src/`.
