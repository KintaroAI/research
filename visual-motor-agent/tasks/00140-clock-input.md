# Task 00140: A Clock for an Input (experiment vm-00127)

**Date:** 2026-11-28
**Status:** Complete (2026-11-28), pending tag `exp/vm-00127` (the owner's word of 2026-11-28): with a clock for an input and memory in its updates the life is in the weights, its large things only (the court's paddle, the food discs; never the ball), and it is read out only when the windows are handed over as memory replayed them. One seed an arm: a look.

## Context

vm-00126 gave the model a black frame at every tick and the real frame only as the target. Its picture is the scenery; without replay the weights follow the court's paddle; with replay not, because to the model a black window of long ago and a black window of now are the same.

The owner, 2026-11-28: "do the next one - same as current experiment but it's not black - each pixel get random delta value 0 to 1 which is constant and each tick this value is added to input initially black image and once it reaches to 1 or more (the value) - it resets to zero so each pixel grows in gray scale and then drops once overflown - do either 0 to 1 or 0 to 255 or what ever current imput image values are - and thus this tinitially random conctant delta value should match the scale so it it's 0-255 - each pixel's delta initialized with random value 0 to 255. and once you finish - do a replay and video and after that we will discuss additional experiments on how to replay it properly so we see the ball".

## The clock

`online.clock = 1` (new). The frame the model is given has nothing of the world in it. Every pixel is a counter of its own:

- its step d is a whole number from 0 to 255, drawn once at the life's start (a generator fixed by the life's seed) and kept;
- at tick 1 the pixel is 0 (black); at every tick d is added;
- when the value would be 256 or more it goes back to 0.

So a pixel shows 0, d, 2d, ... up to its last value below 256 and starts again: a round of ceil(256 / d) ticks, from 2 ticks (d of 128 or more) to 256 ticks (d = 1); a pixel with d = 0 stays black. In one formula: the value at tick t is ((t - 1) mod P) x d with P = ceil(256 / d). Frames are in grey levels 0 to 255, as the model's inputs always are, so the steps are on that scale, as the owner asked.

No two ticks of a life show the same frame (the rounds of 4,096 pixels do not come together again within any life), so the frame says what tick it is and nothing else. The targets and memory are the real frames, as in vm-00126. **Every stored step keeps its tick** (a new field of the memory), and a replayed window is given the clock as it was at its own ticks: now the model can tell a window of long ago from one of now.

## What is run

The one watching transformer (`configs/W1_discs.json`, `configs/W1_breakout.json`), seed 1, 60k ticks, as vm-00126's lives with the clock in place of black:

| Arm | World | The update |
|---|---|---|
| CB, CD | the court, the discs | as always: the newest window and 7 replayed from memory |
| CB1, CD1 | the court, the discs | `online.batch = 1`: the newest window only (mine in vm-00126; kept so that the two experiments stand side by side) |

## How it is seen

- **In the life** as in vm-00126 (`online.pred_score`): at every tick the model's picture of the frame before it learns from it, against the real frame, copy and the mean frame. Here that is a tick whose clock the model has never been given.
- **The replay** (the owner: "once you finish - do a replay and video"): the last weights frozen are given the clock of the life's own ticks again, from tick 1 to the last, and paint each tick's frame (`pred_show.py replay`): the life as a film out of the weights. The world is made again from the life's seed, so every replayed picture stands beside the real frame of that tick. Read by tick: the error against the real frame (and copy's, and the scenery's), and in the court the paddle's place and the ball. Also the ticks after the life's end, which the model never lived.
- **The video:** stretches of the life (its first ticks, a stretch in the middle, its last ticks, and the ticks after its end), the world's own film beside the replayed one.

**Added while building, before any life had run** (all mine):

- **Two ways to hand a tick's window to the frozen model.** *Sliding:* the tick with the 7 ticks before it, the picture read at the window's last step: how the life acts and how it scored its own pictures. *Chunk:* the life cut into the chunks long-term memory holds (ticks 1 to 8, 9 to 16, ...), every tick's picture read at its own step of its chunk. Memory replays whole chunks, so a tick was replayed at one step of the window only, with fewer ticks before it than the sliding window has: these are the very windows the updates trained on, and the two need not paint the same.
- **The body's values.** The frozen model is given the body's real values, as the life was; in the court the body's hunger is the score, which is of the world. A second replay of the court lives holds them at their mean over the life, so that nothing of the world is given at all.
- **A control for "it shows that tick":** each replayed picture is also read against the world 500 ticks later. A picture that holds a paddle at a usual place scores the same against both; one that shows its own tick scores better against its own.
- **How a replay is read** (`pred_show.py replayed`): the error a pixel beside copy's, the mean frame's and the scenery's (every pixel's median over the life); the things by `wm_measures`' reader (found, and held: within 2 px of the true place); in the court also whether a ball and a paddle are painted at all. By window of ticks: the whole life, by ticks back from its last tick (the last 8, 9 to 64, 65 to 512, 513 to 4,096, 4,097 to 32,768, older) and after its end.

## Readings, set before the results

One seed an arm: a look.

1. **Does the replay show the life?** The replayed pictures against the real frames, over the whole life: the error, the court's paddle, the ball; the discs.
2. **Recent ticks against old ones:** the replay's error by the tick's age.
3. **A tick never lived** (after the life's end, and in the life the tick about to be learnt): what does the model paint?
4. **Replay in the update against none:** CB, CD against CB1, CD1.

**What I expect** (written before any life of this experiment ran):

- With the usual update the replay shows more than the scenery: the court's paddle near its place for a good share of the ticks, recent ticks better than old ones. The model has 2.17M weights and each stored tick comes back some tens of times in the updates, which is not enough to keep 60k frames exactly.
- The ball is seldom replayed: 4 pixels at a place that has to be right to the pixel, and a ball not painted costs less than a ball painted a few pixels off. The owner expects as much ("how to replay it properly so we see the ball").
- The discs: at most blurred patches where the large discs were at recent ticks; mostly the background.
- A tick never lived shows the scenery, perhaps with the paddle of the last ticks.
- Without replay in the update (CB1, CD1) the replay shows only the last ticks: the weights hold the present, as in vm-00126, and the clock adds little.

## To build

- `online.py`: `clock_steps(seed, H, W)`, `clock_frames(steps, ticks)`; the memory field `tick` (`Replay(tick=True)`); the default `clock = 0`.
- `lifetime.py`: `online.clock` (one universal transformer on the GPU with the ring and one body; refused with `blind`, the mix, self-forcing, `noise_in`, `clog`, `off`, `env.delays`, panels, `model.state`): the clock as the frame given while acting and in every update, each replayed step at its own tick; the steps saved (`clock.npy`); `pred_score` with the clock.
- `pred_show.py`: `replay RUN [--window chunk] [--body mean]` (the life replayed by the last weights, the world made again from the seed and checked against every kept frame), `replayed` (its tables), `ways` (every replay of a life in a row), `held` (the things held over the life, a figure), `film` (the video of a replay), `filmstrip`, `after` with the clock. Added after the first replays (mine): `--window alone`, `--decode mean`, the grey where a thing is, the readings by a tick's step in its chunk and by part of the life.
- `wm_measures.py`: `Pieces(lived=True)` refuses a clock life (an exam has other ticks than the life).
- `tests/test_clock.py`.
- `00127-clock-input/`: README, Makefile.

## Results (2026-11-28)

Four lives of 60k ticks, one seed an arm (a look). The README has the tables, the pictures and the readings one by one.

- **1. Does the replay show the life?** Yes, its large things, when the windows are handed over as memory replayed them (chunks of 8 ticks). The court life with memory (CB) paints the paddle within 2 px of its true place at .726 of its 60,000 ticks (the same pictures against the world 500 ticks later: .107); the disc life (CD) the food discs at .390 (.007), the poison discs at .076. The picture's error: 11.3 grey levels a pixel against the scenery's 15.6 (court), 25.1 against 33.4 (discs). No ball (in .002 of the pictures; as expected values 22.3 grey levels at its true place against 20.4 at another tick's).
- **2. Recent ticks against old ones:** old ticks are replayed best (the paddle at .808 of the first 5,000 ticks and .468 of the last; the food .572 and .068): a chunk stored early was drawn far more often.
- **3. A tick never lived:** after the life's end the paddle of the first 8 ticks is near its place (.875), from 9 ticks on the replay is at chance (.107). In the life, the picture of the tick about to be learnt is about the scenery (15.8 against the mean frame's 14.3) but has a paddle in .864 of the kept pictures (vm-00126's black life: .005).
- **4. Replay in the update against none:** without it only the last ticks are replayed (CB1: the paddle at .875 of the last 8 ticks, .100 over the life, which is chance; CD1: no disc).
- **5. The window (mine):** given the clock as the life acts, only the ticks that end a chunk are recalled (.719 against .107); each tick alone, only those that begin one (.565 against .104). The address of a memory is the chunk's clock from its first tick on.
- **Do the replayed things move? (a scratch count after the write-up, at the owner's question: "can you say that it is memorizes movements depending on a clock and can replay it back?")** Yes, in the right order and squeezed toward the chunk's middle: from the first to the last step of a chunk the painted food discs go 6.8 and 7.3 px of the real 10.5 (.65 and .69), the painted paddle 3.5 px of 6.0 (.59); the real frames give 1.00 by the same count, a still picture a chunk .00 to .01. The picture of step 1 to 8 is nearest to the real frame of step 2, 3, 3, 4, 5, 6, 6, 7 (discs) and 3, 4, 4, 5, 5, 6, 6, 7 (court).
- **The owner's word for the next experiments (2026-11-28):** "in next experiments we should not use tick number and attempt to restore exact clock back - we should use the clock we have at the moment of execution." As I read it: no tick in memory, no clock of a past tick made again, a stored chunk in an update given the clock of the moment.
- **What I expected:** right for the paddle, the ball, the tick never lived and the lives without memory; wrong for recent against old ticks (old are best) and for the discs (I had blurred patches; the food discs are replayed as discs); the window I did not foresee.

## Verification

- `tests/test_clock.py`: the formula against counting tick by tick with the reset; the steps are drawn once and are the same for a seed; no pixel of a real frame reaches the model (the same weights in two worlds, learning off, the same pictures); a stored step keeps its tick and a replayed window gets the clock of its own ticks; what the option is refused with; the world made again for the replay is the life's (its kept frames). The whole dev suite.
- Every life: 7 checkpoints and the final one, the last log line at tick 60,000, no error; the picture's errors in every row; the steps saved.
- Done: `tests/test_clock.py` (19), the whole dev suite 2,200 passed, 34 skipped (`tests/test_clock.py` and `tests/test_never_sees.py` again after the tool's last change: 30 passed); 207 checks, 0 failed over the four lives' files and their 18 replays (the points above, each life's settings against vm-00126's black life, the 727 kept frames, every replay's ticks and arrays, the replayed pictures against their errors).
