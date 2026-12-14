# Task 00168: Many Frames at Once: a Block of Future Frames in One Pass, Attention Across Space and Time

**Date:** 2026-12-13
**Status:** Complete (2026-12-14; the report: `00154-frames-at-once/README.md`; both independent readings changed what is read: the two sections below and the report's section 9). Planned the same night (the owner's word 2026-12-13, to the three open choices at the end: "do as you recommended": the world with variety, all four arms, the frame-code model). Experiment vm-00154.

## Context

The owner asked on 2026-12-13 how video models work. The answer in short: they compress a clip into a small grid of numbers and a transformer produces **many frames jointly**, every frame attending to every other, instead of one frame after another. The owner then: "can we try to train model to produce multiple frames at once? so as you say model attend between space and time?"

Why it bears on our work: every model of this project dreams one tick at a time and feeds its own picture back, so a small error a tick adds up (the drift measured since vm-00141). vm-00153 left this as its largest open distance: on straight flights the watching transformer holds .42 of new food discs at dreamed tick 8 where a straight line holds .99. A model that paints the next 8 frames in one pass has no fed-back picture inside those 8 ticks.

We have most of the parts. `dev/latent_wm.py` (vm-00134 to vm-00138, the owner's idea of 2026-11-28) is already "compress, then a transformer": an eye turns a frame into a 4 x 4 grid of cells, a transformer works on the cells of the last frames, a hand paints a frame from a code. With the loss on dreamed ticks (`--ahead 8`, vm-00138) it is the best disc dreamer the project has (the food held for 9 dreamed ticks where a straight line holds it for 10). What it lacks is the one thing asked for: it predicts step by step (a frame's cells see their own frame and earlier ones) and dreams code after code.

## What can be known, before any life

- **Our worlds have no chance in them** (but for a replacement in the world with variety). The noise and the many cleaning steps of a video model are there because a real future is one of many; here there is one future, so the idea can be tried without them: one pass that fills in the next frames. Cleaning passes are a second step (an arm, or a later experiment).
- **Inside a block nothing is fed back,** so the mismatch between learning from real frames and dreaming from its own (what `--ahead` mends by training on dreamed steps) does not arise within the block. It returns at the seam between two blocks.
- **A one-pass painter averages where it is unsure.** At a turn (two discs meet) a blurred code is the likely failure; the split of the exam's discs into those that fly straight and those that turn (vm-00153) will show it.

## The change

`latent_wm.py --block H` (0, the default: the model as it is; the unrounded code only):

- A window of T frames (32, as the other arms) is its first T − H frames, the past, and its last H, the block. The predictor is given the codes of the past frames and H future places, and gives the codes of all H future frames in one pass, each as a change from the last real frame's code (at birth: the last frame held still, as the step-by-step predictor's "no change").
- **A future place** is a learned blank token with its place in time and in the frame, and nothing else.
- **Attention across space and time:** every cell of a future frame sees every cell of every past frame and of every future frame of the block. Past cells see the past as now (their own frame and earlier ones) and never a future place.
- **Learning:** as now from the newest window and 7 windows drawn from all the life; the target is the eye's code of the block's real frames, and the picture the hand paints from each predicted code is held against the real frame (the model's two losses, on H frames in place of one). The newest window's block is the newest H ticks.
- **The dream:** one pass gives H ticks. A longer dream goes on from the last T − H codes, real and dreamed (a seam every H ticks). No painted frame is read again, as in the model's dream now.

`--noise 1` (with `--block`): the cleaning passes of a video model in their plainest form.

- **Taught:** the future places are given the block's true codes with noise added, x = z + σ x noise, the level σ drawn anew for every window (evenly in its logarithm from .02 to 3; in a quarter of the windows pure noise of the highest level and nothing of z), scaled by 1 / √(σ² + .25) and with the level added to the blank token. The predictor's target is unchanged: the clean codes.
- **The dream with P passes** (`score --passes P`): the first pass is given pure noise and gives a draft, as one pass does. Each further pass is given the draft with the noise that is left at a lower level (σ from 3 down to .05; x = draft + (σ_next / σ) x (x − draft), no new dice) and gives a new draft. One life can so be read with 1 pass and with 4.

## Lives

The disc world **with variety** (`configs/W1_discs.json --set env.renew=500`, vm-00153; the owner's choice) at full speed, 60,000 ticks, a checkpoint every 5,000, seeds 1 and 2, one run each. All arms are the same eye, hand and transformer (`--tokens 16`, the unrounded code, a window of 32 frames, 8 windows an update):

| Arm | Options | How it produces the future | What it is for |
|---|---|---|---|
| S | (none) | one frame at a time, fed back (vm-00134's AD16) | the baseline |
| SD | `--ahead 8` | the same, taught on its own dreamed steps (vm-00138's FD8) | the best step-by-step dreamer we have |
| B | `--block 8` | a block of 8 frames in one pass, from blanks | the owner's idea |
| BP | `--block 8 --noise 1` | a block of 8 frames from noise, read with 1 pass and with 4 | does cleaning add to one pass? |

8 lives. S and SD see up to 31 real frames when they predict, B and BP 24. Before the lives a pilot of every arm for 3,000 ticks (that it runs, that no life collapses over its whole length, what a life costs); nothing of it is scored for the report.

## The measures (no part of a model enters them)

The standard exam through `wm_measures` (64 real ticks shown, then the dream): the working exam (seed 1001) and three spares (3001 to 3003). Every disc is read by the project's measure (held: found within 2 px) and by the centre rule, with the painted size. Scored at the six checkpoints of the second half (35,000 to 60,000 ticks); each number is the mean over the six, and every table also gives the six by themselves (vm-00153: a mean over checkpoints can hide what happens at each). Seed 1 and seed 2 apart. The final set (seed 2001) stays unopened.

## Readings, set before any life

The number: the food held within 2 px at a dreamed tick, by the project's measure. One arm is "ahead" of another if it is higher by .03 or more on both seeds on at least three of the four exams, "behind" if lower so, otherwise "not told apart". Beside every verdict: the centre rule, the six checkpoints by themselves (at how many of the six the sign holds on each seed), and the same apart for the discs that keep their course and those that turn.

1. **Inside the block** (dreamed tick 8; B has fed nothing back): B against S, and B against SD.
2. **Past the seam** (dreamed tick 16; B has fed one block back, S sixteen frames): B against S, and B against SD.
3. **One pass or four** (dreamed ticks 8 and 16): BP with 4 passes against BP with 1 pass; and beside it BP with 1 pass against B (what teaching with noise costs one pass).

Checks, before anything is read: with `--block 0` the model is what it was to the bit (a test pins a short life); a block's dream of 8 ticks is the first 8 of its dream of 16; discs not found at all (a blurred block may lose discs: the share is given beside every verdict); the first dreamed tick of every arm against copying the last frame.

What I expect (written 2026-12-13, before any life): B ahead of S inside the block; B against SD is the open point (SD was taught for exactly this drift); blur where two discs meet, so B behind on the discs that turn; a loss at the seam; four passes a little better than one, mostly at the turns.

A look: two seeds, one run each.

## Added while the first eight lives ran: the block without blanks (2026-12-13, 23:30)

Told how B dreams, the owner asked why the model needs blank future frames at all ("why it can not bee just 8 real frames and produce real 8 outputs?"), and then: "8 real in, 8 out, no blanks - yes lets add this arm as well". No score of any life had been made.

`latent_wm.py --block H --echo 1`: no future places and no blank token. The block's H frames are given out at the places of the last H real frames (the place of the j-th of them gives the j-th future frame). Those frames' tokens see every token of the past, each other included; earlier frames see their own frame and earlier ones. The rest is B's: the same targets, the same two losses, each future code a change from the last real frame's code, the same dream. The model has exactly the parameters of the model without a block.

The owner's words can be read two ways, and both are run (seeds 1 and 2, one run each, the same world: four more lives):

| Arm | Options | What it is given | What it is for |
|---|---|---|---|
| R | `--block 8 --echo 1` | the same 24 past frames as B; the last 8 give the block out | blanks or no blanks, all else as B |
| R8 | `--block 8 --echo 1 --window 16` | the last 8 frames alone: 8 real in, 8 out | the owner's arm to the letter; against R, what 16 more frames of past add |

**Reading 4, set before these lives were scored** (dreamed ticks 8 and 16, the rule of readings 1 to 3): R against B, and R8 against R. What I expect: R not told apart from B (a place is a place); R8 not told apart from R inside the block, since a disc's course needs few frames, and perhaps behind it past the seam.

## Changed after the code's independent reading (2026-12-13, 23:45; no score of a second-half checkpoint had been made)

The reader's report came while the lives ran (B and BP near tick 28,000). It found the block and noise code right and no leak, and one serious thing about the lives:

- **A block from blanks paints "the last frame held still" for the first 15,000 to 25,000 ticks of its life.** The measure: the dream's error as a share of the error of holding the last real frame (repainted by the model's own eye and hand) still; 1 while nothing is learnt. On the working exam, at dreamed tick 8: B seed 1 .994, .973, .953, .945 at 5k to 20k and .672 at 25k; B seed 2 .978 at 10k, .734 at 20k; BP seed 1 .995 at 5k and .641 at 10k; S .760 and the arm without blanks R .789 at 5k already. The cause, as far as the reader tested it: a blank place's input is born with a spread of .06 beside a past token's .70 (the places in time and in the frame are born at .02), so attention has nothing to match on. A newborn predictor on a frozen eye stayed at 1.00 for 2,250 steps as written and left within 750 with the places born at a spread of .5.
- So B and BP as first run compare a life that learnt for 35,000 to 45,000 ticks with lives that learnt for 60,000, and their two seeds differ by when they left.

What was done:

- **The two block arms are run again with their places born wide** (`--wide 1`: the places in time and in the frame born at a spread of .5; nothing else is born otherwise): **BW** (`--block 8 --wide 1`) and **BPW** (`--block 8 --noise 1 --wide 1`, read with 1 pass and with 4), seeds 1 and 2, after a pilot of 5,000 ticks read by the measure above. It is the owner's arm with a fault of mine mended, as lives were stopped and mended on a code reader's findings in vm-00147. The first lives of B and BP run to their end and are scored and shown beside, as what the first form does.
- **Readings 1 to 3 are read on BW and BPW** (BW against S and SD; BPW with 4 passes against 1; BPW against BW), and reading 4 as R against BW. The same comparisons with B and BP stand beside them.
- **The measure above is given for every life at all twelve checkpoints** (when each life left holding still), and it replaces "the first dreamed tick against copying the last frame" as the check: a predictor that has learnt nothing scores about +.2 against copying, because the repainted last frame beats the raw one.
- **The dream with several passes is mended** (scoring only; the lives' learning was right): the second pass is given the whole draft and the first pass's noise at the next level (as written it was given .74 of the draft), and one dream has one set of dice (as written every block of a dream had the same noise). A dream of 4 passes is one throw of the dice: on a distance it can only cost against the mean, so for reading 3 the painted size and the centre rule stand beside the rule's number.
- **Not changed, said in the report:** a step of learning teaches S 248 targets (all one tick ahead), SD those and 56 dreamed ones, a block arm 64; inside a block dreamed tick 1 has about a twelfth of tick 8's share of the loss. The four exams are four sittings of the same checkpoints. The lives' ticks a second compare cards and company; the pilot's are the cost.
- 16 of the reader's 67 wrong versions passed my tests (and 4 of 20 for the arm without blanks): its eight tests are added (`tests/test_block_more.py`, `tests/test_echo_more.py`).

## The choices, as put to the owner (answered: "do as you recommended")

1. **The world:** the plain disc world (the numbers stand beside vm-00138's) or the world with variety, `env.renew=500` (my recommendation after vm-00153: this model learns from all its life, as the transformer does, and in the plain world a life's number goes with its own two disc sizes).
2. **The arms:** all four (my recommendation), or S, SD and B first and the cleaning passes after.
3. **The model:** the frame-code transformer (my recommendation: it is the nearest to a video model and quick to change), or the universal model in C++/CUDA (the model the project is about; a far larger change).

## Deliverables

`latent_wm.py --block`, `--noise`, `score --passes`; tests; `00154-frames-at-once/` (README, Makefile, images); the two independent readings; a video (the block's dream beside the step-by-step dream); the docs.
