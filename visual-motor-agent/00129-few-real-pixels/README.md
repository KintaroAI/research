# vm-00129: A Few Real Pixels in the Dream

**Date:** 2026-11-28
**Status:** Complete (one seed an arm: a look, not a measurement)
**Source:** `exp/vm-00129` (code: `visual-motor-agent/dev/`)
**Outputs:** `~/data/research/visual-motor-agent/exp_00129/`
**Task plan:** [`../tasks/00142-few-real-pixels.md`](../tasks/00142-few-real-pixels.md)

## Goal

vm-00128's dream did not come into step with the world: a model fed only its own output has no news of the world but the update. Of my two proposals the owner chose the second, 2026-11-28: "yes #2 is what I was thinking about - lets do it": let a little of the world in. How few real pixels bring the dream into step, and when does the ball appear?

## Method

The one watching transformer of vm-00120 (`configs/W1_breakout.json`: 2.17M parameters, a window of 8 ticks), the court, seed 1, 60k ticks.

**What the model is given** (`online.mix` below 1, vm-00123's mix; no new code in the life): every pixel of every frame comes from the model's own prediction of that frame with probability `mix`, and from the real frame otherwise. The pixels are drawn anew for every frame. With `mix = .99` one pixel in a hundred is real and the rest is the dream; with `.95` five; with `.9` ten.

- **The prediction** of a frame is made from the frames before it as the model was given them, their dreamed pixels and their few real ones: `online.mix_jacobi = 2` passes that start from the frame before, decoded sharp. No pixel of the frame itself enters its own prediction.
- **The targets** of the updates are the real frames, and memory holds real frames.

| Arm | Real pixels in a hundred | The update |
|---|---|---|
| R01B1, R05B1, R10B1 | 1, 5, 10 | `online.batch = 1` and `online.mix_live = 1`: the newest window only, as the model was given it while it lived |
| RALLB1 | all but 1 in 10,000 (`online.mix = .0001`) | the same: a life that sees its frames, so that its picture is made and scored the same way |
| R01B, R05B, R10B | 1, 5, 10 | as always: the newest window and 7 chunks from memory, each mixed again from its first frame |

**Beside them, from their files:** vm-00128's lives with no real pixel, LB1 (the newest window only) and DB (the usual update), and vm-00126's black lives EB1 and EB. The world is the same tick for tick (one seed).

**How it is seen:**

- **The picture** (`online.pred_score`): at every tick the model's prediction of the frame, made before the frame is mixed in and before the model learns from it. It is made from the frames before only, so it shows what the model knows of the present. An error is the root of the mean squared error a pixel, in grey levels; copy is the last real frame.
- **The things in the pictures** kept at every 20th tick from tick 1,000 on (`pred_show.py things`, `trail`): the paddle and the ball found and held (within 2 px of the true place), the same pictures read against the world 500 ticks later, by thirds of the life.
- **With the last weights and learning off** (`pred_show.py dream_on`, extended): the life goes on for 2,000 ticks as it lived, with its share of real pixels; and with the real pixels stopped (`--mix 1`).

## Readings, set before the results

1. How few real pixels bring the dream into step?
2. Does the ball appear, and from what share on?
3. Is it the seeing or the update? The last weights with learning off, still given their real pixels.
4. Memory in the update against none, at each share.

**What I expected** (in the plan, before any life ran): the paddle in step with few real pixels, clearly better than none already at 1 in a hundred and near the life that sees everything from 5 on; the ball in few pictures at 1, in some at 5, in a fair share at 10; with learning off the step stays where there are real pixels and is lost within some tens of ticks when they stop; with memory the scenery gone from 1 in a hundred on, and the ball held more often than without memory.

## Results

One seed an arm: a look.

- **With memory in the update a few real pixels bring the dream into step.** With 10 real pixels in a hundred (R10B) the picture holds the paddle within 2 px of its true place in .927 of the kept pictures, with 5 (R05B) in .826, with 1 (R01B) in .357; with none (vm-00128's DB) in .000. A picture of another tick scores .103. The picture's error is 9.3, 10.2 and 14.0 grey levels a pixel against 15.6 with none; copy has 10.2.
- **The ball:** held in .095 of the pictures with 10 real pixels in a hundred, .014 with 5 and .001 with 1 (a picture of another tick: .001). In the last third of the life: .217, .034 and .001.
- **Without memory in the update the real pixels do nothing.** The paddle is held in .244, .262 and .281 of the pictures with 1, 5 and 10 real pixels in a hundred, against .315 with none. The life that sees every pixel (RALLB1) holds it in .624, and by thirds of the life in .405, .529 and .937: without memory it takes some 40,000 ticks to learn to read what it is given.
- **Is it the seeing or the update?** With the last weights and learning off, still given their real pixels, the lives with memory hold the paddle in .972 (R10B), .911 (R05B) and .498 (R01B) of the 2,000 ticks after the life's end: the step is the seeing's. The lives without memory go stale: .162, .234 and .150.
- **When the real pixels stop** the picture of R10B holds the paddle in .625 of the first 8 ticks, .196 of ticks 9 to 64 and .065 of ticks 65 to 512.

![The picture's error over the life](images/errors.png)

*The error over each life, in windows of 1,000 ticks: the model's picture of the frame (blue) beside copy and the mean frame.*

![The lives with memory at some ticks](images/sheet_memory.png)

*The court at some ticks: the real frame, and the pictures of the lives with memory in the update: none, 1, 5 and 10 real pixels in a hundred.*

![The lives without memory at some ticks](images/sheet_fast.png)

*The same for the lives that learn from the newest window only: none, 1, 5, 10 real pixels in a hundred, and every pixel real.*

### 1. How few real pixels bring the dream into step?

| Real pixels in a hundred | With memory: the picture, rms | The paddle held | Against the world 500 ticks later | Without memory: the picture, rms | The paddle held | Against the world 500 ticks later |
|---|---|---|---|---|---|---|
| none (vm-00128: DB, LB1) | 15.6 | .000 | .000 | 15.2 | .315 | .107 |
| 1 (R01B, R01B1) | 14.0 | .357 | .082 | 15.3 | .244 | .079 |
| 5 (R05B, R05B1) | 10.2 | .826 | .104 | 15.4 | .262 | .088 |
| 10 (R10B, R10B1) | 9.3 | .927 | .103 | 15.3 | .281 | .102 |
| all (RALLB1) | | | | 12.3 | .624 | .105 |

The picture's error is over the life after its first 1,000 ticks; copy has 10.2, the mean frame 14.3, the scenery 15.6. Held is the reader's, on the 2,951 pictures a life kept at every 20th tick.

By thirds of the life, the paddle held:

| Life | Ticks 1k to 21k | 21k to 40k | 40k to 60k |
|---|---|---|---|
| R01B | .213 | .358 | .500 |
| R05B | .681 | .873 | .924 |
| R10B | .835 | .963 | .984 |
| R01B1 | .367 | .179 | .187 |
| R05B1 | .380 | .188 | .216 |
| R10B1 | .412 | .192 | .240 |
| RALLB1 | .405 | .529 | .937 |

How far the painted paddle is behind the real one where the real one went 8 px or more in the 8 ticks before (`pred_show.py trail`): with memory 0.7 px at 10 real pixels in a hundred, 1.3 px at 5 and 4.8 px at 1; without memory 11.6, 12.8 and 11.9 px, and 5.0 px for the life that sees every pixel. vm-00128's pure dream was 11.5 px behind.

### 2. The ball

| Life | The ball found | The ball held (within 2 px) | Against the world 500 ticks later | Held in the last third of the life | Pictures with a ball pixel |
|---|---|---|---|---|---|
| DB, none | .000 | .000 | .000 | .000 | .000 |
| R01B | .028 | .001 | .001 | .001 | .001 |
| R05B | .051 | .014 | .001 | .034 | .078 |
| R10B | .157 | .095 | .001 | .217 | .336 |
| R10B1 | .022 | .000 | .002 | .000 | .001 |
| RALLB1 | .029 | .000 | .001 | .000 | .010 |

- **The ball appears with memory and 5 or 10 real pixels in a hundred,** and more and more often as the life goes on: at 10 it is held in .002, .065 and .217 of the pictures by thirds of the life, at 5 in .000, .006 and .034.
- **When it is painted it is mostly in place:** R10B has a ball pixel in .336 of its kept pictures and the ball within 2 px in .095 of those where a ball is to be found; read against the world 500 ticks later the same pictures score .001.
- A ball is 4 pixels. At 10 real pixels in a hundred the model is given a real ball pixel in about two frames of five, at 5 in one of five, at 1 in one of 25.
- **Without memory: no ball,** not even in the life that sees every pixel (.000).

### 3. Is it the seeing or the update?

The last weights with learning off, for 2,000 ticks after the life's end, on the life's own world as it goes on. First with the life's own share of real pixels still given, then with the real pixels stopped. The paddle held, by ticks after the end:

| Life | Still given its real pixels: all 2,000 ticks | 1 to 8 | 9 to 64 | 65 to 512 | 513 to 2,000 | The real pixels stopped: 1 to 8 | 9 to 64 | 65 to 512 | 513 to 2,000 |
|---|---|---|---|---|---|---|---|---|---|
| R01B | .498 | .500 | .696 | .574 | .468 | .500 | .321 | .112 | .011 |
| R05B | .911 | 1.000 | .982 | .931 | .902 | 1.000 | .696 | .074 | .222 |
| R10B | .972 | .875 | 1.000 | .960 | .974 | .625 | .196 | .065 | .195 |
| R01B1 | .150 | .875 | .339 | .087 | .158 | .875 | .339 | .087 | .158 |
| R05B1 | .234 | 1.000 | .607 | .112 | .253 | 1.000 | 1.000 | .150 | .340 |
| R10B1 | .162 | .875 | .375 | .080 | .174 | .875 | .286 | .062 | .141 |
| RALLB1 | .694 | 1.000 | .982 | .629 | .701 | .375 | .089 | .080 | .077 |

The same pictures read against the world 500 ticks later score about .099: that is what a paddle at a usual place gets.

- **With memory the step is the seeing's.** With no weight changing and their real pixels still coming, the lives with 10 and 5 real pixels in a hundred hold the paddle as they did at the end of their lives (.972, .911), and the ball in .287 and .055 of the 2,000 ticks. The picture's error stays below copy's: 9.3 and 9.5 against 10.0 at ticks 513 to 2,000.
- **Without memory the step was the update's.** The lives with 1, 5 and 10 real pixels are near chance from 65 ticks on although their real pixels still come. The life that sees every pixel keeps a part (.694): by its end it reads its frames, but not yet well.
- **When the real pixels stop, the dream is lost within tens of ticks.** R10B holds the paddle in .625 of the first 8 ticks and in .196 of ticks 9 to 64; from 65 ticks on its picture is worse than the scenery (19.1 against 15.6). The model has learnt to lean on what it is given, and its own picture alone does not hold.

### 4. Memory in the update against none

Memory decides. The same few real pixels that do nothing for a life that learns from the newest window only bring the picture into step when the update also replays 7 chunks from memory: with 10 real pixels in a hundred the paddle is held in .927 against .281 of the pictures, with 5 in .826 against .262, with 1 in .357 against .244.

- **To use a real pixel the model has to learn to read it,** that is, to tell from the frames it is given where things are. The newest window alone teaches that slowly: the life that sees every pixel (RALLB1) holds the paddle in .405, .529 and .937 of the pictures by thirds of its life, so it needs some 40,000 ticks. Until then its weights do what the black life's did in vm-00126: they carry the present, some ticks late.
- **With learning off this shows:** the lives without memory go stale although their real pixels still come (the paddle held in .162, .234 and .150 of the 2,000 ticks after the life's end; the all-seeing life in .694). The lives with memory keep their step (.972, .911, .498).
- **Memory teaches the reading** (my reading, not tested further): an update with memory has 7 windows from all over the life, each with its own real pixels, so what serves all of them is to read the pixels, not to hold one present. vm-00128's dream with memory painted the scenery because a dream made from nothing does not say which window is meant; a few real pixels say it.

### Against what I expected

- **Right:** with memory the scenery is gone from 1 real pixel in a hundred on; the ball needs more real pixels than the paddle and is held more often with memory than without; with learning off the step stays where the real pixels are read, and with the real pixels stopped it is lost within tens of ticks.
- **Wrong:** without memory the real pixels do nothing. I had the paddle clearly better than with none already at 1 in a hundred and near the all-seeing life from 5 on. I had not foreseen that a life without memory hardly learns to read what it is given: even the all-seeing life needs 40,000 ticks.
- **Slower than I had it:** with memory and 1 real pixel in a hundred the paddle is held in .357 of the pictures over the life (.500 in its last third), far from the lives with 5 and 10. And the ball at 10 in a hundred is no "fair share" over the life (.095); it is .217 in the last third, and rising.

### The numbers

`make table` prints these and more: how far the painted paddle is behind, and the last weights going on for every life, with the real pixels and without.

### In the life: the picture of a frame before the model learns from it

| Life | Ticks | The picture, rms | Copy, rms | The mean frame, rms | Skill against copy | Skill against the mean frame |
|---|---|---|---|---|---|---|
| LB1 | 1k | 21.2 | 10.2 | 14.2 | −3.34 | −1.24 |
| LB1 | 5k | 13.3 | 10.1 | 14.3 | −.74 | .13 |
| LB1 | 20k | 14.5 | 10.3 | 14.3 | −.97 | −.03 |
| LB1 | 40k | 16.1 | 10.3 | 14.2 | −1.46 | −.29 |
| LB1 | 60k | 9.1 | 9.2 | 14.3 | .01 | .59 |
| LB1 | all after 1k | 15.2 | 10.2 | 14.3 | −1.22 | −.13 |
| R01B1 | 1k | 21.1 | 10.2 | 14.2 | −3.31 | −1.22 |
| R01B1 | 5k | 13.9 | 10.1 | 14.3 | −.89 | .06 |
| R01B1 | 20k | 14.9 | 10.3 | 14.3 | −1.08 | −.09 |
| R01B1 | 40k | 15.7 | 10.3 | 14.2 | −1.33 | −.22 |
| R01B1 | 60k | 9.3 | 9.2 | 14.3 | −.03 | .58 |
| R01B1 | all after 1k | 15.3 | 10.2 | 14.3 | −1.25 | −.15 |
| R05B1 | 1k | 21.2 | 10.2 | 14.2 | −3.35 | −1.24 |
| R05B1 | 5k | 14.0 | 10.1 | 14.3 | −.92 | .04 |
| R05B1 | 20k | 15.7 | 10.3 | 14.3 | −1.34 | −.22 |
| R05B1 | 40k | 15.8 | 10.3 | 14.2 | −1.35 | −.23 |
| R05B1 | 60k | 8.9 | 9.2 | 14.3 | .05 | .61 |
| R05B1 | all after 1k | 15.4 | 10.2 | 14.3 | −1.29 | −.16 |
| R10B1 | 1k | 21.0 | 10.2 | 14.2 | −3.26 | −1.20 |
| R10B1 | 5k | 13.0 | 10.1 | 14.3 | −.66 | .17 |
| R10B1 | 20k | 15.9 | 10.3 | 14.3 | −1.40 | −.25 |
| R10B1 | 40k | 16.0 | 10.3 | 14.2 | −1.42 | −.27 |
| R10B1 | 60k | 9.4 | 9.2 | 14.3 | −.04 | .57 |
| R10B1 | all after 1k | 15.3 | 10.2 | 14.3 | −1.26 | −.15 |
| RALLB1 | 1k | 21.1 | 10.2 | 14.2 | −3.29 | −1.21 |
| RALLB1 | 5k | 13.3 | 10.1 | 14.3 | −.74 | .13 |
| RALLB1 | 20k | 13.8 | 10.3 | 14.3 | −.80 | .06 |
| RALLB1 | 40k | 10.2 | 10.3 | 14.2 | .01 | .48 |
| RALLB1 | 60k | 11.2 | 9.2 | 14.3 | −.49 | .39 |
| RALLB1 | all after 1k | 12.3 | 10.2 | 14.3 | −.46 | .26 |
| DB | 1k | 21.8 | 10.2 | 14.2 | −3.59 | −1.37 |
| DB | 5k | 15.6 | 10.1 | 14.3 | −1.38 | −.19 |
| DB | 20k | 15.6 | 10.3 | 14.3 | −1.30 | −.20 |
| DB | 40k | 15.6 | 10.3 | 14.2 | −1.29 | −.20 |
| DB | 60k | 15.6 | 9.2 | 14.3 | −1.90 | −.19 |
| DB | all after 1k | 15.6 | 10.2 | 14.3 | −1.35 | −.19 |
| R01B | 1k | 21.8 | 10.2 | 14.2 | −3.58 | −1.36 |
| R01B | 5k | 15.6 | 10.1 | 14.3 | −1.39 | −.19 |
| R01B | 20k | 13.9 | 10.3 | 14.3 | −.82 | .05 |
| R01B | 40k | 14.0 | 10.3 | 14.2 | −.84 | .04 |
| R01B | 60k | 10.9 | 9.2 | 14.3 | −.41 | .42 |
| R01B | all after 1k | 14.0 | 10.2 | 14.3 | −.89 | .04 |
| R05B | 1k | 21.8 | 10.2 | 14.2 | −3.60 | −1.37 |
| R05B | 5k | 12.1 | 10.1 | 14.3 | −.43 | .29 |
| R05B | 20k | 10.0 | 10.3 | 14.3 | .05 | .50 |
| R05B | 40k | 9.6 | 10.3 | 14.2 | .12 | .54 |
| R05B | 60k | 8.4 | 9.2 | 14.3 | .16 | .66 |
| R05B | all after 1k | 10.2 | 10.2 | 14.3 | −.00 | .49 |
| R10B | 1k | 21.9 | 10.2 | 14.2 | −3.64 | −1.39 |
| R10B | 5k | 10.6 | 10.1 | 14.3 | −.11 | .45 |
| R10B | 20k | 9.1 | 10.3 | 14.3 | .22 | .60 |
| R10B | 40k | 8.9 | 10.3 | 14.2 | .25 | .61 |
| R10B | 60k | 8.2 | 9.2 | 14.3 | .21 | .67 |
| R10B | all after 1k | 9.3 | 10.2 | 14.3 | .16 | .57 |

### The court: the paddle and the ball in the pictures kept from tick 1,000 on

| Life | Pictures | With a paddle | The paddle's place off, median px | Within 2 px | Within 6 px | A paddle standing at its mean place: off, median px | With a ball pixel |
|---|---|---|---|---|---|---|---|
| LB1 | 3103 | .846 | 4.5 | .289 | .621 | 14.1 | .001 |
| R01B1 | 3103 | .659 | 4.5 | .287 | .613 | 14.1 | .002 |
| R05B1 | 3103 | .776 | 4.9 | .294 | .585 | 14.1 | .002 |
| R10B1 | 3103 | .823 | 5.0 | .277 | .589 | 14.1 | .001 |
| RALLB1 | 3103 | .983 | 2.0 | .577 | .847 | 14.1 | .010 |
| DB | 3103 | .002 | 6.5 | .200 | .400 | 14.1 | .000 |
| R01B | 3103 | .726 | 3.0 | .421 | .803 | 14.1 | .001 |
| R05B | 3103 | .974 | 1.0 | .795 | .973 | 14.1 | .078 |
| R10B | 3103 | .991 | 0.5 | .911 | .988 | 14.1 | .336 |

### After the life: the last weights frozen, on the life's own world as it goes on

| Life | Ticks after the end | The frozen picture, rms | Copy, rms | Skill against copy |
|---|---|---|---|---|
| LB1 | 1 to 8 | 12.3 | 9.8 | −.58 |
| LB1 | 9 to 64 | 13.7 | 9.4 | −1.11 |
| LB1 | 65 to 512 | 19.1 | 9.8 | −2.76 |
| LB1 | 513 to 2,000 | 17.9 | 10.0 | −2.18 |
| R01B1 | 1 to 8 | 12.4 | 9.8 | −.60 |
| R01B1 | 9 to 64 | 13.0 | 9.4 | −.90 |
| R01B1 | 65 to 512 | 18.4 | 9.8 | −2.51 |
| R01B1 | 513 to 2,000 | 17.2 | 10.0 | −1.95 |
| R05B1 | 1 to 8 | 11.1 | 9.8 | −.29 |
| R05B1 | 9 to 64 | 12.8 | 9.4 | −.84 |
| R05B1 | 65 to 512 | 19.0 | 9.8 | −2.72 |
| R05B1 | 513 to 2,000 | 17.5 | 10.0 | −2.05 |
| R10B1 | 1 to 8 | 10.5 | 9.8 | −.15 |
| R10B1 | 9 to 64 | 12.3 | 9.4 | −.71 |
| R10B1 | 65 to 512 | 16.8 | 9.8 | −1.92 |
| R10B1 | 513 to 2,000 | 15.6 | 10.0 | −1.42 |
| RALLB1 | 1 to 8 | 8.6 | 9.8 | .23 |
| RALLB1 | 9 to 64 | 9.2 | 9.4 | .04 |
| RALLB1 | 65 to 512 | 12.3 | 9.8 | −.56 |
| RALLB1 | 513 to 2,000 | 11.6 | 10.0 | −.33 |
| DB | 1 to 8 | 15.6 | 9.8 | −1.55 |
| DB | 9 to 64 | 15.6 | 9.4 | −1.74 |
| DB | 65 to 512 | 15.6 | 9.8 | −1.53 |
| DB | 513 to 2,000 | 15.6 | 10.0 | −1.42 |
| R01B | 1 to 8 | 13.1 | 9.8 | −.79 |
| R01B | 9 to 64 | 11.3 | 9.4 | −.44 |
| R01B | 65 to 512 | 12.9 | 9.8 | −.72 |
| R01B | 513 to 2,000 | 13.3 | 10.0 | −.76 |
| R05B | 1 to 8 | 9.2 | 9.8 | .11 |
| R05B | 9 to 64 | 8.6 | 9.4 | .18 |
| R05B | 65 to 512 | 9.4 | 9.8 | .09 |
| R05B | 513 to 2,000 | 9.5 | 10.0 | .10 |
| R10B | 1 to 8 | 10.5 | 9.8 | −.16 |
| R10B | 9 to 64 | 8.3 | 9.4 | .22 |
| R10B | 65 to 512 | 9.6 | 9.8 | .05 |
| R10B | 513 to 2,000 | 9.3 | 10.0 | .14 |

### The things in the pictures kept from tick 1,000 on: the ball and the paddle (held: found within 2 px of the true place; the same pictures against the world 500 ticks later)

| Life | Ticks | Pictures | The picture, rms | The scenery, rms | The ball found | The ball held | Against the world 500 ticks later | The paddle found | The paddle held | Against the world 500 ticks later |
|---|---|---|---|---|---|---|---|---|---|---|
| LB1 | 1k to 21k | 984 | 14.5 | 15.6 | .021 | .000 | .001 | .825 | .429 | .136 |
| LB1 | 21k to 40k | 983 | 15.8 | 15.6 | .026 | .000 | .001 | .584 | .274 | .110 |
| LB1 | 40k to 60k | 984 | 15.2 | 15.6 | .018 | .000 | .000 | .424 | .243 | .074 |
| LB1 | all | 2951 | 15.2 | 15.6 | .022 | .000 | .001 | .611 | .315 | .107 |
| R01B1 | 1k to 21k | 984 | 15.1 | 15.6 | .022 | .000 | .002 | .742 | .367 | .116 |
| R01B1 | 21k to 40k | 983 | 15.6 | 15.6 | .012 | .001 | .002 | .348 | .179 | .074 |
| R01B1 | 40k to 60k | 984 | 15.2 | 15.6 | .011 | .000 | .001 | .276 | .187 | .048 |
| R01B1 | all | 2951 | 15.3 | 15.6 | .015 | .000 | .002 | .455 | .244 | .079 |
| R05B1 | 1k to 21k | 984 | 15.1 | 15.6 | .024 | .000 | .002 | .740 | .380 | .122 |
| R05B1 | 21k to 40k | 983 | 15.6 | 15.6 | .016 | .002 | .001 | .370 | .188 | .072 |
| R05B1 | 40k to 60k | 984 | 15.4 | 15.6 | .031 | .000 | .000 | .385 | .216 | .069 |
| R05B1 | all | 2951 | 15.4 | 15.6 | .024 | .001 | .001 | .498 | .262 | .088 |
| R10B1 | 1k to 21k | 984 | 14.5 | 15.6 | .020 | .000 | .000 | .824 | .412 | .129 |
| R10B1 | 21k to 40k | 983 | 15.8 | 15.6 | .017 | .000 | .003 | .459 | .192 | .081 |
| R10B1 | 40k to 60k | 984 | 15.6 | 15.6 | .028 | .000 | .002 | .494 | .240 | .096 |
| R10B1 | all | 2951 | 15.3 | 15.6 | .022 | .000 | .002 | .592 | .281 | .102 |
| RALLB1 | 1k to 21k | 984 | 14.3 | 15.6 | .025 | .000 | .000 | .840 | .405 | .120 |
| RALLB1 | 21k to 40k | 983 | 12.7 | 15.6 | .023 | .000 | .003 | .872 | .529 | .108 |
| RALLB1 | 40k to 60k | 984 | 9.3 | 15.6 | .038 | .000 | .000 | .994 | .937 | .086 |
| RALLB1 | all | 2951 | 12.3 | 15.6 | .029 | .000 | .001 | .902 | .624 | .105 |
| DB | 1k to 21k | 984 | 15.6 | 15.6 | .000 | .000 | .000 | .000 | .000 | .000 |
| DB | 21k to 40k | 983 | 15.6 | 15.6 | .000 | .000 | .000 | .000 | .000 | .000 |
| DB | 40k to 60k | 984 | 15.6 | 15.6 | .000 | .000 | .000 | .000 | .000 | .000 |
| DB | all | 2951 | 15.6 | 15.6 | .000 | .000 | .000 | .000 | .000 | .000 |
| R01B | 1k to 21k | 984 | 14.8 | 15.6 | .021 | .000 | .000 | .384 | .213 | .078 |
| R01B | 21k to 40k | 983 | 14.1 | 15.6 | .030 | .002 | .003 | .698 | .358 | .065 |
| R01B | 40k to 60k | 984 | 12.9 | 15.6 | .033 | .001 | .001 | .789 | .500 | .102 |
| R01B | all | 2951 | 13.9 | 15.6 | .028 | .001 | .001 | .624 | .357 | .082 |
| R05B | 1k to 21k | 984 | 11.4 | 15.6 | .033 | .000 | .000 | .903 | .681 | .107 |
| R05B | 21k to 40k | 983 | 9.7 | 15.6 | .045 | .006 | .002 | .999 | .873 | .112 |
| R05B | 40k to 60k | 984 | 9.2 | 15.6 | .075 | .034 | .000 | .998 | .924 | .092 |
| R05B | all | 2951 | 10.2 | 15.6 | .051 | .014 | .001 | .967 | .826 | .104 |
| R10B | 1k to 21k | 984 | 10.2 | 15.6 | .041 | .002 | .000 | .955 | .835 | .116 |
| R10B | 21k to 40k | 983 | 8.9 | 15.6 | .132 | .065 | .003 | 1.000 | .963 | .102 |
| R10B | 40k to 60k | 984 | 8.8 | 15.6 | .296 | .217 | .000 | .999 | .984 | .092 |
| R10B | all | 2951 | 9.3 | 15.6 | .157 | .095 | .001 | .985 | .927 | .103 |

### The things in the pictures of `wm/dream_on_frames.npz`: the ball and the paddle (held: found within 2 px of the true place; the same pictures against the world 500 ticks later)

| Life | Ticks | Pictures | The picture, rms | The scenery, rms | The ball found | The ball held | Against the world 500 ticks later | The paddle found | The paddle held | Against the world 500 ticks later |
|---|---|---|---|---|---|---|---|---|---|---|
| R01B | 1 to 8 after the end | 8 | 13.1 | 15.6 | .750 | .000 | .000 | 1.000 | .500 | 1.000 |
| R01B | 9 to 64 after the end | 56 | 11.3 | 15.6 | .000 | .000 | .000 | .964 | .696 | .500 |
| R01B | 65 to 512 after the end | 448 | 12.9 | 15.6 | .074 | .000 | .000 | .817 | .574 | .045 |
| R01B | 513 to 2,000 after the end | 1488 | 13.3 | 15.6 | .052 | .000 | .000 | .837 | .468 | .108 |
| R01B | all | 2000 | 13.2 | 15.6 | .058 | .000 | .000 | .837 | .498 | .108 |
| R05B | 1 to 8 after the end | 8 | 9.2 | 15.6 | .500 | .000 | .000 | 1.000 | 1.000 | .375 |
| R05B | 9 to 64 after the end | 56 | 8.6 | 15.6 | .018 | .000 | .000 | 1.000 | .982 | .518 |
| R05B | 65 to 512 after the end | 448 | 9.4 | 15.6 | .136 | .056 | .000 | 1.000 | .931 | .067 |
| R05B | 513 to 2,000 after the end | 1488 | 9.5 | 15.6 | .122 | .058 | .000 | .995 | .902 | .101 |
| R05B | all | 2000 | 9.5 | 15.6 | .124 | .055 | .000 | .997 | .911 | .106 |
| R10B | 1 to 8 after the end | 8 | 10.5 | 15.6 | .750 | .125 | .000 | 1.000 | .875 | .625 |
| R10B | 9 to 64 after the end | 56 | 8.3 | 15.6 | .411 | .304 | .000 | 1.000 | 1.000 | .518 |
| R10B | 65 to 512 after the end | 448 | 9.6 | 15.6 | .415 | .288 | .002 | 1.000 | .960 | .062 |
| R10B | 513 to 2,000 after the end | 1488 | 9.3 | 15.6 | .417 | .286 | .000 | 1.000 | .974 | .091 |
| R10B | all | 2000 | 9.4 | 15.6 | .418 | .287 | .001 | 1.000 | .972 | .099 |
| RALLB1 | 1 to 8 after the end | 8 | 8.6 | 15.6 | .375 | .000 | .000 | 1.000 | 1.000 | .125 |
| RALLB1 | 9 to 64 after the end | 56 | 9.2 | 15.6 | .000 | .000 | .000 | 1.000 | .982 | .554 |
| RALLB1 | 65 to 512 after the end | 448 | 12.3 | 15.6 | .080 | .000 | .000 | .712 | .629 | .069 |
| RALLB1 | 513 to 2,000 after the end | 1488 | 11.6 | 15.6 | .064 | .001 | .000 | .800 | .701 | .084 |
| RALLB1 | all | 2000 | 11.6 | 15.6 | .067 | .001 | .000 | .787 | .694 | .094 |

## Checks

- `tests/test_few_real_pixels.py` (3): a life with `online.mix = .9` is given real pixels at that share in every frame, drawn anew, and the prediction's elsewhere; the picture it keeps is the prediction and not the frame it is given, and the error in its metrics is the prediction's; with `online.mix_live` an update's newest window is what was lived, real pixels and all; the last weights going on are given real pixels at the life's share, and none with `--mix 1`; the reader reads those frames by ticks after the life's end.
- The whole dev suite, run on the tree that also holds vm-00130's code and tests: 2,219 passed, 34 skipped (36 + 2,183; one old warning in `tests/test_cuda_model.py`); the eight test files that use the changed tools again after their last change (77 passed).
- Every life's files: 182 checks, 0 failed over the seven lives (each life differs from vm-00128's dreaming life in the mix and in nothing else; its world is that life's tick for tick; what the model was given at the kept ticks has real pixels at the life's share and the prediction's elsewhere; the picture kept is the prediction; the last weights going on stand beside the life's own world, with real pixels at the share set).
- The lives ran on `lifetime.py` and `online.py` as vm-00128 left them; the changes for vm-00130's fast weights were made while they ran and do not touch a life without `online.fast`.

## Next

For the owner's word. Nothing below is started.

1. **A longer life with 5 and with 10 real pixels in a hundred.** The ball was still rising at the life's end (held in .002, .065 and .217 of the pictures by thirds), and so was the paddle at 1 in a hundred. In vm-00122 what a life knew kept improving to 200k ticks.
2. **A few real pixels and the fast weights together.** In vm-00130 the fast weights bring the present in through the update; here the real pixels bring it in through what the model is given. Do they add up, and does the ball come sooner?
3. **The disc world** with a few real pixels and memory.
4. **A real frame now and then** in place of scattered pixels: one frame in ten instead of one pixel in ten.

My order would be 2, then 1.

## Files

- `Makefile`: `runs`, `after`, `table`, `images`, `video`.
- `images/errors.png`, `images/sheet_memory.png`, `images/sheet_fast.png` (`make images`).
- Two videos (not in the repository), `~/data/research/visual-motor-agent/exp_00129/videos/pixels_memory.mp4` and `pixels_fast.mp4` (`make video`): the world beside each life's picture: the life's first 160 ticks, then every 100th tick, then its last 160 ticks.
- New in `dev/`: `pred_show.py dream_on` for any mix (`--mix`), `things --frames`, a title for a life with a few real pixels; `tests/test_few_real_pixels.py`.
