# vm-00130: Fast Weights for a Life That Never Sees

**Date:** 2026-11-28
**Status:** Complete (one seed an arm, two for the two main arms: a look, not a measurement)
**Source:** `exp/vm-00130` (code: `visual-motor-agent/dev/`)
**Outputs:** `~/data/research/visual-motor-agent/exp_00130/`
**Task plan:** [`../tasks/00143-fast-weights-blind.md`](../tasks/00143-fast-weights-blind.md)

## Goal

A model that is never given a frame has one way in for the world: the update. vm-00126 (a black frame) and vm-00128 (its own output) showed what that carries: the present of a slow thing, some ticks late, and with memory in the update only the scenery. After vm-00128 I proposed two directions. The owner took the second first (vm-00129, a few real pixels) and then, 2026-11-28: "and then #1", "faster weights". #1 was: keep the model blind and widen the way in, with the fast weights of vm-00094.

Do the fast weights carry the present with less delay? Do they bring it back where memory in the update had wiped it out? And does vm-00128's dream, which did not come into step with the world, come into step with them?

## Method

The one watching transformer of vm-00120 (`configs/W1_breakout.json`, `configs/W1_discs.json`: 2.17M parameters, a window of 8 ticks), 60k ticks.

**The fast weights** (`online.fast = λ`, `online.fast_k = k`; task 00105, vm-00094): the parameters hold W = S + F. S takes the usual step on the whole batch. Then F takes its own step from the gradient g of the newest window alone, and decays: F ← λ F − k · lr · clamp(g / √v̂, −1, 1), with v̂ the slow update's second moment. The model paints with W; S is untouched by F.

**Changed first:** the fast step took its gradient on the real frames. A life that is given black frames, or its own output, would so have been run on real frames in that one place. Now the fast step is given the newest window as the update gave it (`CudaModel.newest_fast(inputs=...)`), with one transformer; `online.fast` runs with `online.mix`; with the four pieces and a blind spot it is refused.

**The settings.** A fast weight can go at most k · lr / (1 − λ) from zero.

| Setting | λ | Half-life, ticks | k | At most from zero |
|---|---|---|---|---|
| long (vm-00094's) | .99 | 69 | 1 | .03 |
| short | .9 | 6.6 | 10 | .03 |
| strong | .99 | 69 | 10 | .3 |
| the short decay with k 30 | .9 | 6.6 | 30 | .09 |
| the short decay with k 100 | .9 | 6.6 | 100 | .3 |

**The lives.** The first six and FDS were planned; the others are mine, added as the first lives were seen (the task plan says when and why).

| Arm | World | What the model is given | The update | The fast weights |
|---|---|---|---|---|
| FB1L, FB1S, FB1X | the court | a black frame (`online.blind`, as vm-00126's EB1) | `online.batch = 1`: the newest window only | long, short, strong |
| FBL, FBS, FBX | the court | a black frame (as vm-00126's EB) | as always: the newest window and 7 chunks from memory | long, short, strong |
| FL1S, FL1T, FL1H | the court | its own output (`online.mix = 1`, `online.mix_live = 1`, as vm-00128's LB1) | the newest window only | short, k 30, k 100 |
| FDS | the court | its own output (as vm-00128's DB) | as always | short |
| FED1S, FLD1S | the discs | a black frame; its own output | the newest window only | short |
| FB1S, FL1S with seed 2 | another court | a black frame; its own output | the newest window only | short |

**Beside them, from their files:** the same lives without the fast weights: vm-00126's EB1, EB, ED1 and vm-00128's LB1, DB, LD1. The world is the same tick for tick (seed 1).

**How it is seen:** as in vm-00128. At every tick the model's picture of the frame before it learns from it (`online.pred_score`); the things in the pictures kept at every 20th tick from tick 1,000 on (`pred_show.py things`: found, held within 2 px of the true place, and the same pictures against the world 500 ticks later, by thirds of the life); how far the painted paddle is behind the real one (`pred_show.py trail`); how large F is beside S (`fast_ratio`); the dreaming lives' dreams going on after the life's end with learning off (`pred_show.py dream_on`).

## Readings, set before the results

1. Without memory: does the picture follow the present with less delay?
2. With memory: does the present appear on top of the scenery?
3. Long against short.
4. The dream with the fast weights against the black frame with them.
5. The ball.

**What I expected** (in the plan, before any life ran): with memory a paddle appears, held in a fair share of the pictures with the short setting and in fewer with the long one; without memory the short setting follows the paddle with less delay than EB1 and holds it more often, and the long one changes little; the short setting may break the picture; the dream with the fast weights no better than the black frame with them; no ball.

## Results

One seed an arm, two for FB1S and FL1S: a look.

- **With the fast weights the dream comes into step with the world.** vm-00128's dreaming life with the short fast weights (FL1S) holds the court's paddle within 2 px of its true place in .776 of the kept pictures, and by thirds of its life in .660, .741 and .928; without the fast weights (LB1) it was .315, and falling. A picture of another tick scores .113. The picture's error is 10.9 grey levels a pixel against LB1's 15.2 and the scenery's 15.6, and 8.5 in the life's last 1,000 ticks (copy has 9.2 there). A second seed, another court: .796 (.682, .805, .901).
- **The black frame gains too, and less.** With the short setting (FB1S) the paddle is held in .668 of the pictures against .540 without the fast weights (seed 2: .694). Where the real paddle went 8 px or more in the 8 ticks before, the painted one is 4.6 px behind it against 6.8 px; the dream with the fast weights is 2.3 px behind.
- **It is the size of the fast step that counts, not how long it lasts.** The long decay with ten times the step (FB1X) does what the short one does (.671); the long decay with the usual step (FB1L) does nothing (.514). Larger steps are worse: with 30 times the step the dreaming life holds the paddle in .645 of the pictures, and with 100 times its picture breaks (.081, an error of 22.0, above the scenery's).
- **The disc world is painted for the first time by a model that never sees.** With the short fast weights the dreaming life (FLD1S) paints a food disc near its true place in .920 of the pictures and within 2 px in .098 (a picture of another tick: .005), a poison disc in .857 and .187; its error is 27.4 against the scenery's 33.4. The black frame (FED1S): .853 and .037, an error of 29.7. Without the fast weights both painted the empty background.
- **With memory in the update the fast weights bring back only a trace.** The paddle is held in .005, .029 and .075 of the pictures with the long, the short and the strong setting (EB: .000), and in .029 in the dreaming life (DB: .000).
- **The fast weights carry the step, not the dream.** With the last weights and learning off FL1S's dream stands still: 1 different frame in 2,000 ticks, and from 65 ticks on it is worse than the scenery (19.3).
- **No ball.** FL1S holds it in .003 of the pictures (.005 in its last third; a picture of another tick: .001).

![The picture's error over the life](images/errors.png)

*The error over each life, in windows of 1,000 ticks: the model's picture of the frame (blue) beside copy and the mean frame.*

![The court without memory at some ticks](images/sheet_newest.png)

*The court at some ticks: the real frame, and the pictures of the lives that learn from the newest window only, without the fast weights and with them.*

![The disc world at some ticks](images/sheet_discs.png)

*The disc world at some ticks: a black frame and the model's own output, without the fast weights and with them.*

### 1. Without memory: the present with less delay

| Life | What it is given | Fast weights | The picture, rms | The paddle held | Against the world 500 ticks later | Held by thirds of the life | Behind where the paddle moves fast, px | F beside S |
|---|---|---|---|---|---|---|---|---|
| EB1 (vm-00126) | black | none | 13.2 | .540 | .139 | .584, .538, .497 | 6.8 | |
| FB1L | black | long | 12.9 | .514 | .124 | .483, .516, .545 | 5.7 | .045 |
| FB1S | black | short | 11.9 | .668 | .123 | .598, .685, .723 | 4.6 | .028 |
| FB1X | black | strong | 11.8 | .671 | .121 | .626, .662, .724 | 4.4 | .072 |
| LB1 (vm-00128) | its own output | none | 15.2 | .315 | .107 | .429, .274, .243 | 11.5 | |
| FL1S | its own output | short | 10.9 | .776 | .113 | .660, .741, .928 | 2.3 | .026 |
| FL1T | its own output | k 30 | 12.5 | .645 | .115 | .454, .708, .771 | 3.5 | .045 |
| FL1H | its own output | k 100 | 22.0 | .081 | .019 | .000, .000, .244 | 6.2 | .084 |

The picture's error is over the life after its first 1,000 ticks; copy has 10.2, the mean frame 14.3, the scenery 15.6. Held is the reader's, on the pictures kept at even steps (2,951 in this experiment's lives). Behind: where the real paddle went 8 px or more in the 8 ticks before. F beside S is the life's mean of `fast_ratio`.

- **The fast weights follow the present with less delay,** when their step is ten times the usual one. The black life is then 4.6 px behind a paddle that moves fast, against 6.8 px, and it gets better through its life where EB1 got worse.
- **The decay does not matter here:** FB1S and FB1X differ in it by ten times and are level. With the usual step and the long decay (FB1L) nothing is gained: F's step is then as small as the slow one.
- **The step can be too large.** With 30 times the step the dreaming life starts late (the paddle held in .454 of the pictures of its first third) and ends below FL1S; with 100 times the picture is worse than the scenery for the first 40,000 ticks.

### 2. The dream against the black frame, and a second seed

| Life | Seed 1: the paddle held | By thirds | Behind, px | Seed 2: the paddle held | By thirds | Behind, px |
|---|---|---|---|---|---|---|
| FB1S, a black frame | .668 | .598, .685, .723 | 4.6 | .694 | .639, .713, .729 | 4.8 |
| FL1S, its own output | .776 | .660, .741, .928 | 2.3 | .796 | .682, .805, .901 | 2.4 |

- **The dream is ahead of the black frame in both courts,** and it keeps improving to the end of the life.
- In vm-00128, without the fast weights, the order was the other way: the dream was behind the black frame, because the picture fed back held the model to what it had painted.
- **My reading, not tested:** the picture fed back remembers where the paddle is, so the weights have to write only the change. Without the fast weights that change came too slowly and the old picture won. With them it comes fast enough, and what the dream remembers no longer has to be written at all.

### 3. With memory: only a trace

| Life | What it is given | Fast weights | The picture, rms | The paddle held | Held by thirds of the life | With a paddle painted | F beside S |
|---|---|---|---|---|---|---|---|
| EB (vm-00126) | black | none | 15.6 | .000 | .000, .000, .000 | .005 | |
| FBL | black | long | 15.5 | .005 | .015, .000, .001 | .092 | .034 |
| FBS | black | short | 15.4 | .029 | .068, .013, .006 | .185 | .031 |
| FBX | black | strong | 15.4 | .075 | .102, .051, .072 | .264 | .106 |
| DB (vm-00128) | its own output | none | 15.6 | .000 | .000, .000, .000 | .002 | |
| FDS | its own output | short | 15.4 | .029 | .063, .017, .006 | .188 | .030 |

![The court with memory at some ticks](images/sheet_memory.png)

*The court at some ticks: the real frame, and the pictures of the lives with memory in the update, without the fast weights and with them.*

- **A paddle shows in a minority of the pictures and is seldom in place.** The strongest setting paints one in .264 of the pictures and holds it in .075.
- I had expected the fast weights to put the present on top of the scenery here, since the newest window is 1 of 8 for S and all of F. They do not. **My reading, not tested:** at every tick the slow update is taught 8 frames for one input, and it answers with the scenery, sure of it at every pixel; F's step is bounded and decays, and it does not outweigh that.

### 4. The disc world

| Life | What it is given | Fast weights | The picture, rms | A food disc found | Held (within 2 px) | Against the world 500 ticks later | A poison disc found | Held | Against the world 500 ticks later |
|---|---|---|---|---|---|---|---|---|---|
| ED1 (vm-00126) | black | none | 33.4 | .000 | .000 | .000 | .000 | .000 | .000 |
| FED1S | black | short | 29.7 | .853 | .037 | .006 | .644 | .083 | .018 |
| LD1 (vm-00128) | its own output | none | 33.5 | .000 | .000 | .000 | .000 | .000 | .000 |
| FLD1S | its own output | short | 27.4 | .920 | .098 | .005 | .857 | .187 | .025 |

The scenery alone has 33.4, the mean frame 29.8, copy 16.8.

- **Discs are painted,** ragged and a little off: found near their place in most pictures, within 2 px in about one in ten. A food disc goes 1.5 px a tick, so a picture a few ticks late is several px off; the slower poison discs are held more often.
- **They are this tick's discs:** read against the world 500 ticks later the same pictures score .005.
- **The dream is ahead of the black frame again,** and it improves through its life: an error of 29.1, 26.7 and 26.3 by thirds.
- No life that never sees had painted a disc before: not with a black frame, not with ten times the learning rate (vm-00126), not with its own output (vm-00128).

### 5. With learning off

After the life's end the dreaming lives' last weights (S and F as they were at the last tick) dream on with learning off, beside the life's own world (`pred_show.py dream_on`).

| Life | 1 to 8 ticks after the life's end | 9 to 64 | 65 to 512 | 513 to 2,000 | Different frames in 2,000 ticks |
|---|---|---|---|---|---|
| FL1S | 10.5 | 12.4 | 19.3 | 17.9 | 1 |
| FL1S, seed 2 | 9.5 | 21.3 | 19.8 | 19.5 | 9 |
| FLD1S (the discs) | 30.0 | 40.6 | 40.2 | 40.3 | 1,561 |

The picture's error, grey levels a pixel; the court's scenery has 15.6, the disc world's 33.4.

- **The dream stands still, or nearly:** the paddle stays where it was at the life's last tick, and the discs where they were. In the disc life's dream a few pixels flicker, about 9 of 4,096 from one tick to the next, which makes its many different frames; the painted discs do not move: the centre of their pixels stays within 1 px for the 2,000 ticks (a scratch count, `frozen130.py` beside the outputs). From 65 ticks on the picture is worse than the scenery.
- So the step with the world is the update's, as in vm-00126 and vm-00128. The fast weights make that way in wider; they do not make a model that moves anything by itself. vm-00129's lives with a few real pixels and memory are the other kind: their step stays with learning off.

### 6. The ball

No life holds the ball: FL1S in .003 of its pictures, FB1S in .001, FBX in .000 (a picture of another tick: about .001). In FL1S's last third it is .005, a trace above that. A ball is 4 pixels and goes 1.5 px a tick in two directions; the picture is a tick or two late.

### Against what I expected

- **Right:** without memory the short setting follows the paddle with less delay and the long one changes little; no ball.
- **Wrong, with memory:** I had a paddle in a fair share of the pictures. There is a trace.
- **Wrong, the dream:** I had the dream with the fast weights no better than the black frame with them. It is the best life that never sees so far, in both worlds and in both courts.
- **Half right:** I had feared the short setting might break the picture. Ten times the step does not; a hundred times does.

### The numbers

`make table` prints these for every life, and how far each painted paddle is behind. Here: the main lives.

### In the life: the picture of a frame before the model learns from it

| Life | Ticks | The picture, rms | Copy, rms | The mean frame, rms | Skill against copy | Skill against the mean frame |
|---|---|---|---|---|---|---|
| FB1S | 1k | 25.8 | 10.2 | 14.2 | −5.42 | −2.31 |
| FB1S | 5k | 12.7 | 10.1 | 14.3 | −.58 | .21 |
| FB1S | 20k | 12.2 | 10.3 | 14.3 | −.41 | .27 |
| FB1S | 40k | 11.9 | 10.3 | 14.2 | −.34 | .30 |
| FB1S | 60k | 8.5 | 9.2 | 14.3 | .13 | .64 |
| FB1S | all after 1k | 11.9 | 10.2 | 14.3 | −.36 | .31 |
| FL1S | 1k | 25.4 | 10.2 | 14.2 | −5.26 | −2.23 |
| FL1S | 5k | 12.1 | 10.1 | 14.3 | −.43 | .28 |
| FL1S | 20k | 11.5 | 10.3 | 14.3 | −.25 | .35 |
| FL1S | 40k | 10.7 | 10.3 | 14.2 | −.08 | .44 |
| FL1S | 60k | 8.5 | 9.2 | 14.3 | .14 | .65 |
| FL1S | all after 1k | 10.9 | 10.2 | 14.3 | −.15 | .42 |
| FL1T | 1k | 29.0 | 10.2 | 14.2 | −7.14 | −3.20 |
| FL1T | 5k | 14.8 | 10.1 | 14.3 | −1.13 | −.06 |
| FL1T | 20k | 12.1 | 10.3 | 14.3 | −.39 | .27 |
| FL1T | 40k | 11.8 | 10.3 | 14.2 | −.31 | .32 |
| FL1T | 60k | 8.4 | 9.2 | 14.3 | .15 | .65 |
| FL1T | all after 1k | 12.5 | 10.2 | 14.3 | −.51 | .23 |
| FL1H | 1k | 32.9 | 10.2 | 14.2 | −9.48 | −4.40 |
| FL1H | 5k | 26.4 | 10.1 | 14.3 | −5.80 | −2.39 |
| FL1H | 20k | 23.8 | 10.3 | 14.3 | −4.35 | −1.79 |
| FL1H | 40k | 21.9 | 10.3 | 14.2 | −3.53 | −1.37 |
| FL1H | 60k | 11.6 | 9.2 | 14.3 | −.61 | .34 |
| FL1H | all after 1k | 22.0 | 10.2 | 14.3 | −3.70 | −1.39 |
| FBX | 1k | 22.3 | 10.2 | 14.2 | −3.80 | −1.47 |
| FBX | 5k | 15.0 | 10.1 | 14.3 | −1.20 | −.10 |
| FBX | 20k | 15.5 | 10.3 | 14.3 | −1.27 | −.18 |
| FBX | 40k | 15.6 | 10.3 | 14.2 | −1.29 | −.19 |
| FBX | 60k | 12.1 | 9.2 | 14.3 | −.76 | .28 |
| FBX | all after 1k | 15.4 | 10.2 | 14.3 | −1.29 | −.16 |
| FDS | 1k | 26.1 | 10.2 | 14.2 | −5.60 | −2.40 |
| FDS | 5k | 15.2 | 10.1 | 14.3 | −1.25 | −.12 |
| FDS | 20k | 15.5 | 10.3 | 14.3 | −1.26 | −.18 |
| FDS | 40k | 15.5 | 10.3 | 14.2 | −1.27 | −.19 |
| FDS | 60k | 15.5 | 9.2 | 14.3 | −1.87 | −.18 |
| FDS | all after 1k | 15.4 | 10.2 | 14.3 | −1.30 | −.17 |
| FED1S | 1k | 35.7 | 16.8 | 29.8 | −3.53 | −.44 |
| FED1S | 5k | 29.9 | 16.8 | 29.8 | −2.17 | −.00 |
| FED1S | 20k | 30.9 | 16.7 | 29.8 | −2.40 | −.07 |
| FED1S | 40k | 29.0 | 16.8 | 29.8 | −2.00 | .05 |
| FED1S | 60k | 28.3 | 16.7 | 29.8 | −1.86 | .10 |
| FED1S | all after 1k | 29.7 | 16.8 | 29.8 | −2.13 | .01 |
| FLD1S | 1k | 35.6 | 16.8 | 29.8 | −3.49 | −.42 |
| FLD1S | 5k | 30.3 | 16.8 | 29.8 | −2.26 | −.03 |
| FLD1S | 20k | 27.7 | 16.7 | 29.8 | −1.74 | .13 |
| FLD1S | 40k | 26.4 | 16.8 | 29.8 | −1.49 | .21 |
| FLD1S | 60k | 25.9 | 16.7 | 29.8 | −1.40 | .25 |
| FLD1S | all after 1k | 27.4 | 16.8 | 29.8 | −1.65 | .16 |

### The court: the paddle and the ball in the pictures kept from tick 1,000 on

| Life | Pictures | With a paddle | The paddle's place off, median px | Within 2 px | Within 6 px | A paddle standing at its mean place: off, median px | With a ball pixel |
|---|---|---|---|---|---|---|---|
| FB1S | 3103 | .988 | 2.0 | .538 | .927 | 14.1 | .038 |
| FL1S | 3103 | .992 | 1.0 | .702 | .970 | 14.1 | .075 |
| FL1T | 3103 | .920 | 1.9 | .580 | .941 | 14.1 | .026 |
| FL1H | 3103 | .181 | 2.5 | .454 | .852 | 14.1 | .017 |
| FBX | 3103 | .264 | 4.5 | .224 | .628 | 14.1 | .000 |
| FDS | 3103 | .188 | 4.0 | .110 | .705 | 14.1 | .000 |

### After the life: the last weights frozen, on the life's own world as it goes on

| Life | Ticks after the end | The frozen picture, rms | Copy, rms | Skill against copy |
|---|---|---|---|---|
| FL1S | 1 to 8 | 10.5 | 9.8 | −.14 |
| FL1S | 9 to 64 | 12.4 | 9.4 | −.72 |
| FL1S | 65 to 512 | 19.3 | 9.8 | −2.87 |
| FL1S | 513 to 2,000 | 17.9 | 10.0 | −2.17 |
| FL1T | 1 to 8 | 10.5 | 9.8 | −.14 |
| FL1T | 9 to 64 | 12.4 | 9.4 | −.72 |
| FL1T | 65 to 512 | 19.3 | 9.8 | −2.87 |
| FL1T | 513 to 2,000 | 17.9 | 10.0 | −2.17 |
| FL1H | 1 to 8 | 17.5 | 9.8 | −2.19 |
| FL1H | 9 to 64 | 16.5 | 9.4 | −2.07 |
| FL1H | 65 to 512 | 16.9 | 9.8 | −1.97 |
| FL1H | 513 to 2,000 | 17.1 | 10.0 | −1.90 |
| FDS | 1 to 8 | 15.6 | 9.8 | −1.55 |
| FDS | 9 to 64 | 15.6 | 9.4 | −1.74 |
| FDS | 65 to 512 | 15.6 | 9.8 | −1.53 |
| FDS | 513 to 2,000 | 15.6 | 10.0 | −1.41 |
| FLD1S | 1 to 8 | 30.0 | 16.3 | −2.39 |
| FLD1S | 9 to 64 | 40.6 | 17.0 | −4.71 |
| FLD1S | 65 to 512 | 40.2 | 16.7 | −4.79 |
| FLD1S | 513 to 2,000 | 40.3 | 16.8 | −4.80 |

### The things in the pictures kept from tick 1,000 on: the ball and the paddle (held: found within 2 px of the true place; the same pictures against the world 500 ticks later)

| Life | Ticks | Pictures | The picture, rms | The scenery, rms | The ball found | The ball held | Against the world 500 ticks later | The paddle found | The paddle held | Against the world 500 ticks later |
|---|---|---|---|---|---|---|---|---|---|---|
| FB1S | 1k to 21k | 984 | 12.5 | 15.6 | .028 | .001 | .000 | .920 | .598 | .134 |
| FB1S | 21k to 40k | 983 | 11.7 | 15.6 | .024 | .001 | .003 | .979 | .685 | .122 |
| FB1S | 40k to 60k | 984 | 11.4 | 15.6 | .031 | .001 | .000 | .983 | .723 | .112 |
| FB1S | all | 2951 | 11.9 | 15.6 | .028 | .001 | .001 | .960 | .668 | .123 |
| FL1S | 1k to 21k | 984 | 12.0 | 15.6 | .038 | .002 | .002 | .932 | .660 | .128 |
| FL1S | 21k to 40k | 983 | 11.0 | 15.6 | .036 | .001 | .002 | .984 | .741 | .111 |
| FL1S | 40k to 60k | 984 | 9.6 | 15.6 | .060 | .005 | .000 | .997 | .928 | .101 |
| FL1S | all | 2951 | 10.9 | 15.6 | .045 | .003 | .001 | .971 | .776 | .113 |
| FB1S, seed 2 | 1k to 21k | 984 | 12.4 | 15.6 | .032 | .002 | .003 | .936 | .639 | .137 |
| FB1S, seed 2 | 21k to 40k | 983 | 11.5 | 15.6 | .041 | .002 | .003 | .979 | .713 | .118 |
| FB1S, seed 2 | 40k to 60k | 984 | 11.4 | 15.6 | .032 | .001 | .004 | .985 | .729 | .126 |
| FB1S, seed 2 | all | 2951 | 11.8 | 15.6 | .035 | .002 | .003 | .966 | .694 | .127 |
| FL1S, seed 2 | 1k to 21k | 984 | 11.7 | 15.6 | .032 | .003 | .003 | .916 | .682 | .125 |
| FL1S, seed 2 | 21k to 40k | 983 | 10.8 | 15.6 | .045 | .003 | .004 | .991 | .805 | .125 |
| FL1S, seed 2 | 40k to 60k | 984 | 9.9 | 15.6 | .043 | .004 | .003 | .995 | .901 | .129 |
| FL1S, seed 2 | all | 2951 | 10.8 | 15.6 | .040 | .003 | .003 | .967 | .796 | .126 |
| FBX | 1k to 21k | 984 | 15.3 | 15.6 | .004 | .001 | .000 | .169 | .102 | .018 |
| FBX | 21k to 40k | 983 | 15.5 | 15.6 | .001 | .000 | .000 | .072 | .051 | .011 |
| FBX | 40k to 60k | 984 | 15.3 | 15.6 | .003 | .000 | .000 | .091 | .072 | .010 |
| FBX | all | 2951 | 15.4 | 15.6 | .003 | .000 | .000 | .111 | .075 | .013 |
| FDS | 1k to 21k | 984 | 15.3 | 15.6 | .001 | .000 | .000 | .096 | .063 | .005 |
| FDS | 21k to 40k | 983 | 15.5 | 15.6 | .000 | .000 | .000 | .020 | .017 | .000 |
| FDS | 40k to 60k | 984 | 15.5 | 15.6 | .000 | .000 | .000 | .006 | .006 | .001 |
| FDS | all | 2951 | 15.4 | 15.6 | .000 | .000 | .000 | .041 | .029 | .002 |

### The things in the pictures kept from tick 1,000 on: the food and the poison (held: found within 2 px of the true place; the same pictures against the world 500 ticks later)

| Life | Ticks | Pictures | The picture, rms | The scenery, rms | The food found | The food held | Against the world 500 ticks later | The poison found | The poison held | Against the world 500 ticks later |
|---|---|---|---|---|---|---|---|---|---|---|
| FED1S | 1k to 21k | 984 | 30.7 | 33.4 | .866 | .035 | .004 | .435 | .056 | .012 |
| FED1S | 21k to 40k | 983 | 29.9 | 33.4 | .834 | .036 | .005 | .704 | .074 | .018 |
| FED1S | 40k to 60k | 984 | 28.6 | 33.4 | .860 | .041 | .008 | .794 | .120 | .024 |
| FED1S | all | 2951 | 29.8 | 33.4 | .853 | .037 | .006 | .644 | .083 | .018 |
| FLD1S | 1k to 21k | 984 | 29.1 | 33.4 | .855 | .064 | .005 | .759 | .115 | .019 |
| FLD1S | 21k to 40k | 983 | 26.7 | 33.4 | .948 | .123 | .006 | .894 | .214 | .030 |
| FLD1S | 40k to 60k | 984 | 26.3 | 33.4 | .958 | .108 | .006 | .918 | .233 | .024 |
| FLD1S | all | 2951 | 27.4 | 33.4 | .920 | .098 | .005 | .857 | .187 | .025 |

## Checks

- `tests/test_fast_blind.py` (6): the fast step with other inputs than its targets is the rule's step on the gradient taken with those inputs, and not the step on the real frames; without inputs it is as it was; a black life with the fast weights is given black frames in every pass, the update's and the fast step's, with memory and without, and the fast step's targets are the newest window's real frames; a dreaming life's fast step is given the frames the model was given; the four pieces with a blind spot refuse the fast weights. `tests/test_fast.py` (3) as it was.
- **Nothing leaks in the dreaming lives:** every pixel they were given at the kept ticks is their own prediction's, and their pictures of the last 100 ticks are nearer to the real frames of one and two ticks before than to those of their own ticks (a scratch count, `leak130.py` beside the outputs: FL1S 6.2 and 6.2 wrong pixels a frame against 7.0; its second seed 9.2 and 9.0 against 10.1; the disc life 403 and 345 against 488). The world reaches them through the update, after the frame.
- The whole dev suite: 2,219 passed, 34 skipped (36 + 2,183; one old warning in `tests/test_cuda_model.py`); the eight test files that use the changed tools again after their last change (77 passed).
- Every life's files: 216 checks, 0 failed over the fourteen lives (each life differs from the life set beside it in the fast weights and the frames kept, and in nothing else; its world is that life's tick for tick, and the second seed's is another court, made again from its seed; the fast weights are finite and within k lr / (1 − λ); a dreaming life was given the prediction's pixels only, never the real frame, and the picture kept is the frame given).

## Next

For the owner's word. Nothing below is started.

1. **The fast weights and a few real pixels together.** Here the present comes in through the update, in vm-00129 through what the model is given, and each brought the dream into step by itself. The fast weights paint no ball and stand still with learning off; the real pixels bring the ball and need memory. Together: the dreaming life with memory, 5 or 10 real pixels in a hundred and the short fast weights.
2. **A longer dreaming life with the fast weights.** FL1S was still improving at its end (the paddle held in .660, .741 and .928 of the pictures by thirds), and so was the disc life.
3. **The step between 3 and 10 times,** and whether the dreaming life wants another decay than the black one. One life each.
4. **More seeds** of FL1S, FB1S, LB1 and EB1, if the difference between the dream and the black frame is to be measured and not only seen.

My order would be 1, then 2.

## Files

- `Makefile`: `runs`, `after`, `table`, `images`, `video`.
- `images/errors.png`, `images/sheet_newest.png`, `images/sheet_memory.png`, `images/sheet_discs.png` (`make images`).
- Three videos (not in the repository), `~/data/research/visual-motor-agent/exp_00130/videos/fast_court.mp4`, `fast_memory.mp4` and `fast_discs.mp4` (`make video`): the world beside each life's picture: the life's first 160 ticks, then every 100th tick, then its last 160 ticks.
- Two scratch counts (not in the repository): `~/data/research/visual-motor-agent/exp_00130/scratch/leak130.py`, `frozen130.py` and their logs.
- New in `dev/`: `CudaModel.newest_fast(inputs=...)` (`cuda_lib.py`); in `lifetime.py` the fast step given the newest window as the update gave it, `online.fast` with `online.mix`, the refusal for the four pieces with `online.blind`; a title that names the fast weights (`pred_show.py`); `tests/test_fast_blind.py`.
