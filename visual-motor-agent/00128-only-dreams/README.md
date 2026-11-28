# vm-00128: A Life That Only Dreams

**Date:** 2026-11-28
**Status:** Complete (one seed an arm: a look, not a measurement)
**Source:** `exp/vm-00128` (code: `visual-motor-agent/dev/`)
**Outputs:** `~/data/research/visual-motor-agent/exp_00128/`
**Task plan:** [`../tasks/00141-only-dreams.md`](../tasks/00141-only-dreams.md)

## Goal

The owner, 2026-11-28: "no - I want a variation of black screen but we basically feed not black screen but output to input - so model still learn on real image but never sees it - it's only dreaming - the idea is to see if it can sync dream with real image over time".

vm-00126 gave the model a black frame at every tick and the real frame only as the target of its updates. Here the frame it is given is its own output: the whole life is one dream, and no pixel of a real frame is ever given. Does the dream come into step with the world as the life goes on?

## Method

The one watching transformer of vm-00120 (`configs/W1_breakout.json`, `configs/W1_discs.json`: 2.17M parameters, a window of 8 ticks), seed 1, 60k ticks, in the court and in the disc world: vm-00126's lives with the model's own output in place of the black frame.

**What the model is given** (`online.mix = 1`: vm-00123's mix at its end, every pixel from the model's own prediction):

- **While it lives,** the frame of tick t is the model's dream of it: `online.mix_jacobi = 2` passes that start from the frame before as it was given, which was a dream too, decoded sharp (`pair`). The life's first frame starts from a black one. So one dream runs through the whole life.
- **The body's values** it is shown are the real ones, as in the black life. In the court the body's hunger is the score.
- **In an update,** as the mix was built (the owner in vm-00123: "replay - mix should be re-made each replay"), every window is dreamed again from its first frame on by the model as it is now: the first step from a black frame, each next step from the dreamed ones before it. The targets are the real frames. Memory holds real frames only; no tick is stored and no old input is given back.

| Arm | World | The update |
|---|---|---|
| DB, DD | the court, the discs | as always: the newest window and 7 chunks from memory, each dreamed again from its first frame |
| DB1, DD1 | the court, the discs | `online.batch = 1`: the newest window only, dreamed again from its first frame |
| LB1, LD1 | the court, the discs | `online.batch = 1` and `online.mix_live = 1` (new, mine): the newest window as the model was given it while it lived, that is, the last 8 frames of the life's running dream |

**Why LB1 and LD1** (mine): as the mix is built, an update never meets the dream that runs through the life. It makes a new dream of 8 steps and learns on that. In LB1 and LD1 the update learns on the running dream itself.

**Beside them, from their files:** vm-00126's black lives EB, ED (the usual update) and EB1, ED1 (the newest window only). The worlds are the same tick for tick (one seed).

**How it is seen:**

- **In the life** (`online.pred_score`): at every tick the model's picture of the frame before it learns from it, against the real frame, copy (the last real frame) and the mean frame. Here the picture is the dreamed frame the model is given. An error is the root of the mean squared error a pixel, in grey levels.
- **The things in the pictures** (`pred_show.py things`, new): the pictures kept at every 20th tick from tick 1,000 on (every 100th in vm-00126's lives). The life's world is made again from its seed, and `wm_measures`' reader looks for each thing in the picture of its tick: found, and held (within 2 px of its true place). The control is vm-00127's: the same pictures read against the world 500 ticks later. A picture that shows a paddle at a usual place scores the same against both.
- **Added after the first two lives were seen** (mine): how far the painted paddle is behind the real one, by how far the real paddle went in the 8 ticks before (`pred_show.py trail`, new); and the dream going on after the life's end with the last weights and learning off, beside the life's own world for 2,000 ticks more (`pred_show.py dream_on`, new).

## Readings, set before the results

1. Does the dream come into step with the world?
2. Over time: does it get better as the life goes on?
3. Memory in the update against none.
4. Learning on the running dream against a dream made anew.

**What I expected** (in the plan, before any life ran): with the usual update the scenery, as the black life; with the newest window only the court's paddle about as near as in the black life, and which of DB1 and LB1 is nearer I did not know; no ball and no disc; settled within a few thousand ticks.

## Results

One seed an arm: a look.

- **The dream does not come into step with the world. Fed its own output, the model follows the court's paddle worse than fed a black frame.** Without memory in the update the dream holds the paddle within 2 px of its true place in .315 of the pictures when it learns on the running dream (LB1) and in .336 when the dream is made anew (DB1); the black life (EB1) holds it in .540. A picture of another tick scores .107. The dream's error over the life is 15.2 and 15.1 grey levels a pixel against the black life's 13.2; the scenery alone has 15.6, copy 10.2.
- **It does not get better over time.** By thirds of the life LB1 holds the paddle in .429, .274 and .243 of the pictures, DB1 in .382, .299 and .326 (the black life: .584, .538, .497). The dream loses its paddle more and more often: LB1 paints none in .052 of the pictures of the first third and in .283 of the last (DB1: .069 and .208; the black life: .000 and .061).
- **The painted paddle is where the real one was, and the dream's is further behind.** Where the real paddle went 8 px or more in the 8 ticks before, the black life's paddle is 6.8 px behind it, the dream's 11.5 px (LB1) and 11.0 px (DB1). Where the real paddle stands, the three are 0.0, 1.0 and 1.0 px off.
- **The dream has no movement of its own.** With the last weights and learning off LB1's dream goes on as a still picture: 34 different frames in 2,000 ticks, its paddle between columns 46.4 and 51.0 while the real one goes from 7.5 to 55.5. Every movement in the dream of the life was put there by an update.
- **With memory in the update the dream is the scenery,** as the black life: DB 15.6 (EB 15.6) with no paddle held (.000), DD 33.4 (ED 33.4).
- **No ball, and no disc in any life.** The ball is held in .000, .000 and .000 of the pictures; the food discs are found in .000, .000 and .000. The disc lives paint the empty background: 33.5, 33.5 and 33.4 against the scenery's 33.4.

![The dream's error over the life](images/errors.png)

*The error over each life, in windows of 1,000 ticks: the dream (blue) beside copy and the mean frame.*

![The court at some ticks](images/sheet_court.png)

*The court at some ticks: the real frame, the three dream lives' pictures of it, and the black lives'.*

![The disc world at some ticks](images/sheet_discs.png)

*The disc world at the same ticks. Every life paints the background without a disc; the patches in LD1's picture of tick 40,000 are the stray pixels counted below.*

### 1. Does the dream come into step with the world?

No. In the court the dream without memory follows the paddle, as the black life does, and less well; nothing else of the world is in it.

| Life | What it is given | The picture, rms | The paddle found | The paddle held (within 2 px) | The same pictures against the world 500 ticks later | With a paddle painted | The painted paddle off, median px |
|---|---|---|---|---|---|---|---|
| LB1 | its running dream, learnt as it ran | 15.2 | .611 | .315 | .107 | .846 | 4.5 |
| DB1 | its running dream; updates on a dream made anew | 15.1 | .682 | .336 | .113 | .871 | 4.5 |
| EB1 | black (vm-00126) | 13.2 | .912 | .540 | .139 | .980 | 2.5 |
| DB | its running dream, with memory in the update | 15.6 | .000 | .000 | .000 | .002 | 6.5 |
| EB | black, with memory in the update (vm-00126) | 15.6 | .000 | .000 | .000 | .005 | 10.5 |

The picture's error is over the life after its first 1,000 ticks; copy has 10.2, the mean frame 14.3, the scenery 15.6. Found and held are the reader's, on the pictures kept at even steps (2,951 in this experiment's lives, 591 in vm-00126's). The last two columns are `court_things`' reading of the paddle's first row, on all the pictures kept from tick 1,000 on.

The ball is in none of them, and the disc world's dream is an empty background in all three lives (the tables below).

**Stray patches in the disc lives** (a scratch count, `stray128.py` beside the outputs): without memory a few pixels of a disc's grey show in .038 of the kept pictures of LD1 and of DD1, a median of 40 and 21 pixels where a real frame has 825; the black life ED1 has them in .029 of its pictures (19 pixels). With memory in the update there are none (DD, ED). They are no discs: the reader finds a food disc in at most 1 picture in a thousand.

### 2. Over time

The black life settled by 2,000 ticks. The dream lives settle as early, and the later thirds of the life are no better than the first.

| Life | The paddle held, ticks 1k to 21k | 21k to 40k | 40k to 60k | No paddle painted, first third | Second third | Last third |
|---|---|---|---|---|---|---|
| LB1 | .429 | .274 | .243 | .052 | .152 | .283 |
| DB1 | .382 | .299 | .326 | .069 | .129 | .208 |
| EB1 (black) | .584 | .538 | .497 | .000 | .005 | .061 |

The black life holds the paddle less often in the later thirds too, so a part of that is the world's: the ticks are the same for all three. What is the dream's own is that it paints no paddle more and more often.

### 3. Memory in the update against none

With the usual update (the newest window and 7 chunks from memory) the dream is the scenery from 2,000 ticks on, in both worlds, as the black life was: DB 15.6 at 5k and 15.6 at 60k, EB 15.6 and 15.6. Every window of an update starts from the same black frame, and a dream made from nothing does not say which of the 8 windows is meant, so the model is taught 8 different frames for one input and paints what they share.

### 4. Learning on the running dream against a dream made anew

LB1 against DB1: the paddle held in .315 against .336 of the pictures, an error of 15.2 against 15.1, the paddle 11.5 against 11.0 px behind where it moves fast. That is no difference one seed can show. The life that learns on its running dream paints no paddle a little more often in the last third (.283 against .208).

### The painted paddle is behind the real one (mine)

On the kept pictures (`pred_show.py trail`): the painted paddle's place (the mean column of the bright pixels of its row) beside the real one's, by how far the real paddle went in the 8 ticks up to the picture's tick. Behind: how far the painted paddle is from the real one against the way the real paddle goes, that is, toward where the real paddle was.

| The real paddle's way in the 8 ticks before | Black (EB1): off, median px | Behind, mean px | Dream made anew (DB1): off | Behind | Running dream learnt (LB1): off | Behind |
|---|---|---|---|---|---|---|
| under .5 px (it stands) | 0.0 | 0.1 | 1.0 | 0.5 | 1.0 | 0.9 |
| .5 to 4 px | 1.5 | 1.6 | 2.5 | 2.3 | 2.5 | 2.6 |
| 4 to 8 px | 3.0 | 3.8 | 5.5 | 6.2 | 5.5 | 6.7 |
| 8 px or more | 5.5 | 6.8 | 10.0 | 11.0 | 10.0 | 11.5 |

The pictures: 591 of the black life, 2,951 of each dream life. The reading is `paddle_place`'s, the mean column of the bright pixels of the paddle's row, on the pictures that have a paddle.

- **Every life paints the paddle where it was.** The world comes in only through the update, one a tick, after the frame.
- **The dream is behind by more.** Its own last picture is in its input, and it holds the paddle where the model painted it.

### The dream going on with the last weights (mine)

After the life's end the last weights dream on with learning off, from the frames they were given last, beside the life's own world as it goes on (`pred_show.py dream_on`).

| Life | 1 to 8 ticks after the life's end | 9 to 64 | 65 to 512 | 513 to 2,000 |
|---|---|---|---|---|
| LB1, the dream going on | 12.3 | 13.7 | 19.1 | 17.9 |
| DB1, the dream going on | 12.0 | 13.4 | 18.8 | 17.6 |
| DB, the dream going on | 15.6 | 15.6 | 15.6 | 15.6 |
| EB1, black, frozen (vm-00126) | 11.1 | 12.7 | 19.1 | 17.7 |
| Copy | 9.8 | 9.4 | 9.8 | 10.0 |

The picture's error, grey levels a pixel; the scenery alone has 15.6.

- **The dream stands still.** LB1's frozen dream has 34 different frames in 2,000 ticks, and its paddle stays between columns 46.4 and 51.0 while the real one goes from 7.5 to 55.5; DB1's has 20 frames, its paddle between 47.0 and 51.0. DB's frozen dream, the scenery, has 14 different frames, and the disc lives' have 1, 1 and 1. In the court the body's values go on changing (the score), and a few pixels with them; in the disc world they do not (my reading of the few frames, not tested).
- **So it goes stale as the black life's frozen picture does:** below the scenery's error for the first 64 ticks, above it from 65 ticks on.
- The model has not learnt to move anything from its own pictures. In the life every movement of the dreamed paddle was put there by an update.

### Against what I expected

- **Right:** the scenery with memory in the update; no ball and no disc; settled early.
- **Wrong:** I had the dream's paddle about as near as the black life's. It is clearly further off, and the dream loses its paddle as the life goes on. I had not foreseen that the picture fed back would hold the model to what it painted.

### The numbers

`make table` prints these.

### In the life: the picture of a frame before the model learns from it

| Life | Ticks | The picture, rms | Copy, rms | The mean frame, rms | Skill against copy | Skill against the mean frame |
|---|---|---|---|---|---|---|
| LB1 | 1k | 21.2 | 10.2 | 14.2 | −3.34 | −1.24 |
| LB1 | 5k | 13.3 | 10.1 | 14.3 | −.74 | .13 |
| LB1 | 20k | 14.5 | 10.3 | 14.3 | −.97 | −.03 |
| LB1 | 40k | 16.1 | 10.3 | 14.2 | −1.46 | −.29 |
| LB1 | 60k | 9.1 | 9.2 | 14.3 | .01 | .59 |
| LB1 | all after 1k | 15.2 | 10.2 | 14.3 | −1.22 | −.13 |
| DB1 | 1k | 21.2 | 10.2 | 14.2 | −3.36 | −1.25 |
| DB1 | 5k | 13.7 | 10.1 | 14.3 | −.84 | .08 |
| DB1 | 20k | 15.8 | 10.3 | 14.3 | −1.36 | −.23 |
| DB1 | 40k | 15.9 | 10.3 | 14.2 | −1.39 | −.25 |
| DB1 | 60k | 8.7 | 9.2 | 14.3 | .09 | .63 |
| DB1 | all after 1k | 15.1 | 10.2 | 14.3 | −1.20 | −.12 |
| DB | 1k | 21.8 | 10.2 | 14.2 | −3.59 | −1.37 |
| DB | 5k | 15.6 | 10.1 | 14.3 | −1.38 | −.19 |
| DB | 20k | 15.6 | 10.3 | 14.3 | −1.30 | −.20 |
| DB | 40k | 15.6 | 10.3 | 14.2 | −1.29 | −.20 |
| DB | 60k | 15.6 | 9.2 | 14.3 | −1.90 | −.19 |
| DB | all after 1k | 15.6 | 10.2 | 14.3 | −1.35 | −.19 |
| LD1 | 1k | 35.6 | 16.8 | 29.8 | −3.50 | −.43 |
| LD1 | 5k | 33.5 | 16.8 | 29.8 | −3.00 | −.26 |
| LD1 | 20k | 33.4 | 16.7 | 29.8 | −2.98 | −.26 |
| LD1 | 40k | 33.4 | 16.8 | 29.8 | −2.98 | −.26 |
| LD1 | 60k | 33.4 | 16.7 | 29.8 | −3.00 | −.26 |
| LD1 | all after 1k | 33.5 | 16.8 | 29.8 | −2.96 | −.26 |
| DD1 | 1k | 35.7 | 16.8 | 29.8 | −3.52 | −.43 |
| DD1 | 5k | 33.5 | 16.8 | 29.8 | −2.99 | −.26 |
| DD1 | 20k | 33.4 | 16.7 | 29.8 | −2.99 | −.26 |
| DD1 | 40k | 33.4 | 16.8 | 29.8 | −2.98 | −.26 |
| DD1 | 60k | 33.4 | 16.7 | 29.8 | −3.00 | −.26 |
| DD1 | all after 1k | 33.5 | 16.8 | 29.8 | −2.96 | −.26 |
| DD | 1k | 35.7 | 16.8 | 29.8 | −3.51 | −.43 |
| DD | 5k | 33.4 | 16.8 | 29.8 | −2.97 | −.26 |
| DD | 20k | 33.4 | 16.7 | 29.8 | −2.98 | −.26 |
| DD | 40k | 33.4 | 16.8 | 29.8 | −2.98 | −.26 |
| DD | 60k | 33.4 | 16.7 | 29.8 | −3.00 | −.26 |
| DD | all after 1k | 33.4 | 16.8 | 29.8 | −2.95 | −.26 |

### The court: the paddle and the ball in the pictures kept from tick 1,000 on

| Life | Pictures | With a paddle | The paddle's place off, median px | Within 2 px | Within 6 px | A paddle standing at its mean place: off, median px | With a ball pixel |
|---|---|---|---|---|---|---|---|
| LB1 | 3103 | .846 | 4.5 | .289 | .621 | 14.1 | .001 |
| DB1 | 3103 | .871 | 4.5 | .283 | .634 | 14.1 | .001 |
| DB | 3103 | .002 | 6.5 | .200 | .400 | 14.1 | .000 |

### After the life: the last weights frozen, on the life's own world as it goes on

| Life | Ticks after the end | The frozen picture, rms | Copy, rms | Skill against copy |
|---|---|---|---|---|
| LB1 | 1 to 8 | 12.3 | 9.8 | −.58 |
| LB1 | 9 to 64 | 13.7 | 9.4 | −1.11 |
| LB1 | 65 to 512 | 19.1 | 9.8 | −2.76 |
| LB1 | 513 to 2,000 | 17.9 | 10.0 | −2.18 |
| DB1 | 1 to 8 | 12.0 | 9.8 | −.52 |
| DB1 | 9 to 64 | 13.4 | 9.4 | −1.01 |
| DB1 | 65 to 512 | 18.8 | 9.8 | −2.65 |
| DB1 | 513 to 2,000 | 17.6 | 10.0 | −2.09 |
| DB | 1 to 8 | 15.6 | 9.8 | −1.55 |
| DB | 9 to 64 | 15.6 | 9.4 | −1.74 |
| DB | 65 to 512 | 15.6 | 9.8 | −1.53 |
| DB | 513 to 2,000 | 15.6 | 10.0 | −1.42 |
| LD1 | 1 to 8 | 33.2 | 16.3 | −3.16 |
| LD1 | 9 to 64 | 33.5 | 17.0 | −2.88 |
| LD1 | 65 to 512 | 33.4 | 16.7 | −2.99 |
| LD1 | 513 to 2,000 | 33.4 | 16.8 | −2.98 |
| DD1 | 1 to 8 | 33.2 | 16.3 | −3.16 |
| DD1 | 9 to 64 | 33.5 | 17.0 | −2.88 |
| DD1 | 65 to 512 | 33.4 | 16.7 | −2.99 |
| DD1 | 513 to 2,000 | 33.4 | 16.8 | −2.98 |
| DD | 1 to 8 | 33.2 | 16.3 | −3.16 |
| DD | 9 to 64 | 33.5 | 17.0 | −2.88 |
| DD | 65 to 512 | 33.4 | 16.7 | −2.99 |
| DD | 513 to 2,000 | 33.4 | 16.8 | −2.98 |

### In the life: the picture of a frame before the model learns from it

| Life | Ticks | The picture, rms | Copy, rms | The mean frame, rms | Skill against copy | Skill against the mean frame |
|---|---|---|---|---|---|---|
| EB1 | 1k | 20.5 | 10.2 | 14.2 | −3.05 | −1.09 |
| EB1 | 5k | 12.0 | 10.1 | 14.3 | −.40 | .30 |
| EB1 | 20k | 12.4 | 10.3 | 14.3 | −.44 | .25 |
| EB1 | 40k | 14.9 | 10.3 | 14.2 | −1.10 | −.10 |
| EB1 | 60k | 8.5 | 9.2 | 14.3 | .15 | .65 |
| EB1 | all after 1k | 13.2 | 10.2 | 14.3 | −.69 | .14 |
| EB | 1k | 21.2 | 10.2 | 14.2 | −3.35 | −1.24 |
| EB | 5k | 15.6 | 10.1 | 14.3 | −1.38 | −.19 |
| EB | 20k | 15.6 | 10.3 | 14.3 | −1.29 | −.19 |
| EB | 40k | 15.6 | 10.3 | 14.2 | −1.29 | −.20 |
| EB | 60k | 15.6 | 9.2 | 14.3 | −1.90 | −.19 |
| EB | all after 1k | 15.6 | 10.2 | 14.3 | −1.35 | −.19 |
| ED1 | 1k | 35.6 | 16.8 | 29.8 | −3.51 | −.43 |
| ED1 | 5k | 33.5 | 16.8 | 29.8 | −2.98 | −.26 |
| ED1 | 20k | 33.4 | 16.7 | 29.8 | −2.98 | −.26 |
| ED1 | 40k | 33.4 | 16.8 | 29.8 | −2.98 | −.26 |
| ED1 | 60k | 33.4 | 16.7 | 29.8 | −3.00 | −.26 |
| ED1 | all after 1k | 33.4 | 16.8 | 29.8 | −2.96 | −.26 |
| ED | 1k | 35.6 | 16.8 | 29.8 | −3.50 | −.43 |
| ED | 5k | 33.4 | 16.8 | 29.8 | −2.97 | −.26 |
| ED | 20k | 33.4 | 16.7 | 29.8 | −2.98 | −.26 |
| ED | 40k | 33.4 | 16.8 | 29.8 | −2.98 | −.26 |
| ED | 60k | 33.4 | 16.7 | 29.8 | −3.00 | −.26 |
| ED | all after 1k | 33.4 | 16.8 | 29.8 | −2.95 | −.26 |

### The court: the paddle and the ball in the pictures kept from tick 1,000 on

| Life | Pictures | With a paddle | The paddle's place off, median px | Within 2 px | Within 6 px | A paddle standing at its mean place: off, median px | With a ball pixel |
|---|---|---|---|---|---|---|---|
| EB1 | 654 | .980 | 2.5 | .457 | .852 | 13.6 | .000 |
| EB | 654 | .005 | 10.5 | .000 | .000 | 13.6 | .000 |

### After the life: the last weights frozen, on the life's own world as it goes on

| Life | Ticks after the end | The frozen picture, rms | Copy, rms | Skill against copy |
|---|---|---|---|---|
| EB1 | the last 57 of the life | 15.1 | 9.5 | −1.52 |
| EB1 | 1 to 8 | 11.1 | 9.8 | −.28 |
| EB1 | 9 to 64 | 12.7 | 9.4 | −.81 |
| EB1 | 65 to 512 | 19.1 | 9.8 | −2.80 |
| EB1 | 513 to 2,000 | 17.7 | 10.0 | −2.12 |
| EB | the last 57 of the life | 15.6 | 9.5 | −1.68 |
| EB | 1 to 8 | 15.6 | 9.8 | −1.55 |
| EB | 9 to 64 | 15.6 | 9.4 | −1.74 |
| EB | 65 to 512 | 15.6 | 9.8 | −1.53 |
| EB | 513 to 2,000 | 15.6 | 10.0 | −1.41 |
| ED1 | the last 57 of the life | 33.4 | 16.8 | −2.94 |
| ED1 | 1 to 8 | 33.2 | 16.3 | −3.16 |
| ED1 | 9 to 64 | 33.5 | 17.0 | −2.88 |
| ED1 | 65 to 512 | 33.4 | 16.7 | −2.99 |
| ED1 | 513 to 2,000 | 33.4 | 16.8 | −2.98 |
| ED | the last 57 of the life | 33.4 | 16.8 | −2.94 |
| ED | 1 to 8 | 33.2 | 16.3 | −3.16 |
| ED | 9 to 64 | 33.5 | 17.0 | −2.88 |
| ED | 65 to 512 | 33.4 | 16.7 | −2.99 |
| ED | 513 to 2,000 | 33.4 | 16.8 | −2.98 |

### The things in the pictures kept from tick 1,000 on: the ball and the paddle (held: found within 2 px of the true place; the same pictures against the world 500 ticks later)

| Life | Ticks | Pictures | The picture, rms | The scenery, rms | The ball found | The ball held | Against the world 500 ticks later | The paddle found | The paddle held | Against the world 500 ticks later |
|---|---|---|---|---|---|---|---|---|---|---|
| LB1 | 1k to 21k | 984 | 14.5 | 15.6 | .021 | .000 | .001 | .825 | .429 | .136 |
| LB1 | 21k to 40k | 983 | 15.8 | 15.6 | .026 | .000 | .001 | .584 | .274 | .110 |
| LB1 | 40k to 60k | 984 | 15.2 | 15.6 | .018 | .000 | .000 | .424 | .243 | .074 |
| LB1 | all | 2951 | 15.2 | 15.6 | .022 | .000 | .001 | .611 | .315 | .107 |
| DB1 | 1k to 21k | 984 | 14.8 | 15.6 | .018 | .000 | .001 | .802 | .382 | .133 |
| DB1 | 21k to 40k | 983 | 15.4 | 15.6 | .025 | .000 | .003 | .657 | .299 | .108 |
| DB1 | 40k to 60k | 984 | 15.1 | 15.6 | .015 | .000 | .000 | .587 | .326 | .099 |
| DB1 | all | 2951 | 15.1 | 15.6 | .019 | .000 | .001 | .682 | .336 | .113 |
| DB | 1k to 21k | 984 | 15.6 | 15.6 | .000 | .000 | .000 | .000 | .000 | .000 |
| DB | 21k to 40k | 983 | 15.6 | 15.6 | .000 | .000 | .000 | .000 | .000 | .000 |
| DB | 40k to 60k | 984 | 15.6 | 15.6 | .000 | .000 | .000 | .000 | .000 | .000 |
| DB | all | 2951 | 15.6 | 15.6 | .000 | .000 | .000 | .000 | .000 | .000 |
| EB1 | 1k to 21k | 197 | 12.3 | 15.6 | .031 | .000 | .000 | .959 | .584 | .162 |
| EB1 | 21k to 40k | 197 | 13.0 | 15.6 | .037 | .000 | .000 | .939 | .538 | .132 |
| EB1 | 40k to 60k | 197 | 13.8 | 15.6 | .016 | .000 | .000 | .838 | .497 | .122 |
| EB1 | all | 591 | 13.1 | 15.6 | .028 | .000 | .000 | .912 | .540 | .139 |
| EB | 1k to 21k | 197 | 15.6 | 15.6 | .000 | .000 | .000 | .000 | .000 | .000 |
| EB | 21k to 40k | 197 | 15.6 | 15.6 | .000 | .000 | .000 | .000 | .000 | .000 |
| EB | 40k to 60k | 197 | 15.6 | 15.6 | .000 | .000 | .000 | .000 | .000 | .000 |
| EB | all | 591 | 15.6 | 15.6 | .000 | .000 | .000 | .000 | .000 | .000 |

### The things in the pictures kept from tick 1,000 on: the food and the poison (held: found within 2 px of the true place; the same pictures against the world 500 ticks later)

| Life | Ticks | Pictures | The picture, rms | The scenery, rms | The food found | The food held | Against the world 500 ticks later | The poison found | The poison held | Against the world 500 ticks later |
|---|---|---|---|---|---|---|---|---|---|---|
| LD1 | 1k to 21k | 984 | 33.5 | 33.4 | .000 | .000 | .000 | .001 | .000 | .000 |
| LD1 | 21k to 40k | 983 | 33.4 | 33.4 | .000 | .000 | .000 | .000 | .000 | .000 |
| LD1 | 40k to 60k | 984 | 33.5 | 33.4 | .000 | .000 | .000 | .000 | .000 | .000 |
| LD1 | all | 2951 | 33.5 | 33.4 | .000 | .000 | .000 | .000 | .000 | .000 |
| DD1 | 1k to 21k | 984 | 33.5 | 33.4 | .001 | .000 | .000 | .002 | .000 | .000 |
| DD1 | 21k to 40k | 983 | 33.4 | 33.4 | .000 | .000 | .000 | .000 | .000 | .000 |
| DD1 | 40k to 60k | 984 | 33.4 | 33.4 | .000 | .000 | .000 | .001 | .000 | .000 |
| DD1 | all | 2951 | 33.5 | 33.4 | .000 | .000 | .000 | .001 | .000 | .000 |
| DD | 1k to 21k | 984 | 33.4 | 33.4 | .000 | .000 | .000 | .000 | .000 | .000 |
| DD | 21k to 40k | 983 | 33.4 | 33.4 | .000 | .000 | .000 | .000 | .000 | .000 |
| DD | 40k to 60k | 984 | 33.4 | 33.4 | .000 | .000 | .000 | .000 | .000 | .000 |
| DD | all | 2951 | 33.4 | 33.4 | .000 | .000 | .000 | .000 | .000 | .000 |
| ED1 | 1k to 21k | 197 | 33.5 | 33.5 | .000 | .000 | .000 | .000 | .000 | .000 |
| ED1 | 21k to 40k | 197 | 33.4 | 33.4 | .000 | .000 | .000 | .000 | .000 | .000 |
| ED1 | 40k to 60k | 197 | 33.4 | 33.4 | .000 | .000 | .000 | .000 | .000 | .000 |
| ED1 | all | 591 | 33.4 | 33.4 | .000 | .000 | .000 | .000 | .000 | .000 |
| ED | 1k to 21k | 197 | 33.5 | 33.5 | .000 | .000 | .000 | .000 | .000 | .000 |
| ED | 21k to 40k | 197 | 33.4 | 33.4 | .000 | .000 | .000 | .000 | .000 | .000 |
| ED | 40k to 60k | 197 | 33.4 | 33.4 | .000 | .000 | .000 | .000 | .000 | .000 |
| ED | all | 591 | 33.4 | 33.4 | .000 | .000 | .000 | .000 | .000 | .000 |

### The court: is the painted paddle behind the real one? (the pictures kept from tick 1,000 on)

| Life | The real paddle's way in the 8 ticks before | Pictures | With a paddle | The painted paddle off, median px | Within 2 px | Behind (−) the real one along its way, mean px |
|---|---|---|---|---|---|---|
| LB1 | under .5 px (it stands) | 324 | .880 | 1.0 | .705 | −0.9 |
| LB1 | .5 to 4 px | 724 | .870 | 2.5 | .449 | −2.6 |
| LB1 | 4 to 8 px | 1083 | .852 | 5.5 | .118 | −6.7 |
| LB1 | 8 px or more | 820 | .774 | 10.0 | .033 | −11.5 |
| LB1 | all | 2951 | .838 | 5.0 | .248 | −6.6 |
| DB1 | under .5 px (it stands) | 324 | .877 | 1.0 | .694 | −0.5 |
| DB1 | .5 to 4 px | 724 | .880 | 2.5 | .466 | −2.3 |
| DB1 | 4 to 8 px | 1083 | .885 | 5.5 | .115 | −6.2 |
| DB1 | 8 px or more | 820 | .820 | 10.0 | .018 | −11.0 |
| DB1 | all | 2951 | .864 | 5.0 | .241 | −6.3 |
| DB | under .5 px (it stands) | 324 | .003 | 2.5 | .000 | −2.5 |
| DB | .5 to 4 px | 724 | .001 | 6.5 | .000 | −6.5 |
| DB | 4 to 8 px | 1083 | .002 | 3.5 | .500 | −3.0 |
| DB | 8 px or more | 820 | .001 | 11.0 | .000 | −11.0 |
| DB | all | 2951 | .002 | 6.5 | .200 | −5.2 |
| EB1 | under .5 px (it stands) | 67 | .970 | 0.0 | .892 | −0.1 |
| EB1 | .5 to 4 px | 138 | .986 | 1.5 | .765 | −1.6 |
| EB1 | 4 to 8 px | 203 | .975 | 3.0 | .232 | −3.8 |
| EB1 | 8 px or more | 183 | .978 | 5.5 | .123 | −6.8 |
| EB1 | all | 591 | .978 | 3.0 | .398 | −4.1 |
| EB | under .5 px (it stands) | 67 | .000 | – | – | – |
| EB | .5 to 4 px | 138 | .007 | 7.0 | .000 | −7.0 |
| EB | 4 to 8 px | 203 | .000 | – | – | – |
| EB | 8 px or more | 183 | .011 | 11.5 | .000 | −11.5 |
| EB | all | 591 | .005 | 10.5 | .000 | −10.0 |

- LB1: no paddle painted in .052, .152, .283 of the pictures, by third of the life.
- LB1: the dream going on with the last weights for 2,000 ticks: 34 different frames; its paddle between columns 46.4 and 51.0, the real one between 7.5 and 55.5.
- DB1: no paddle painted in .069, .129, .208 of the pictures, by third of the life.
- DB1: the dream going on with the last weights for 2,000 ticks: 20 different frames; its paddle between columns 47.0 and 51.0, the real one between 7.5 and 55.5.
- DB: no paddle painted in .998, 1.000, .997 of the pictures, by third of the life.
- DB: the dream going on with the last weights for 2,000 ticks: 14 different frames; its paddle between columns – and –, the real one between 7.5 and 55.5.
- EB1: no paddle painted in .000, .005, .061 of the pictures, by third of the life.
- EB: no paddle painted in .995, .990, 1.000 of the pictures, by third of the life.

## Checks

- `tests/test_only_dreams.py` (11): with `online.mix = 1` no pixel of a real frame reaches the model (the same weights with learning off dream the same pictures in two worlds whose frames differ, and other pictures once they are shown the frames); the picture kept is the frame the model was given, and the errors in the metrics are the kept frames'; with `online.mix_live` an update's newest window is given the frames of the last 8 ticks as the model was given them, tick for tick, and the replayed windows are dreamed again; without it the newest window is dreamed again too; what the options are refused with; the reader on kept pictures finds every thing in the real frames and holds it against the right world; how far a painted paddle is behind, on pictures made by hand (the real frames, the real frames of 8 ticks before, a picture with no paddle); the video's kept ticks; the frozen dream from an earlier tick of a life whose weights never changed is the very dream the life dreamed.
- The whole dev suite: 2,210 passed, 34 skipped (36 + 2,174; one old warning in `tests/test_cuda_model.py`); `tests/test_only_dreams.py`, `test_never_sees.py`, `test_clock.py`, `test_mix.py` and `test_mix_strip.py`, which use the changed tools, again after their last change (65 passed).
- Every life's files: 132 checks, 0 failed over the six lives (each life differs from vm-00126's black life in the dream for black and the frames kept, and in nothing else; its world is the black life's tick for tick; what the model was given at the kept ticks is the prediction's pixels and never the real frame; the picture kept is the frame given; the dream going on stands beside the life's own world).
- The lives ran on the code as it is: `lifetime.py` and `online.py` were not touched after the first life started; only the reading tools (`pred_show.py`) and their tests changed while the lives ran.

## Next

For the owner's word. Nothing below is started.

Two directions, as the dream has only one way in for the world and it is narrow:

1. **Keep the model blind and widen the way in:** several steps of the update at every tick on the newest window (say 4 or 8), or vm-00094's fast weights, so that the weights carry the present with less delay. This keeps the owner's rule that the model never sees a frame. In vm-00126 ten times the learning rate followed the paddle worse; several small steps are not tried.
2. **Let a little of the world in:** the mix below 1, with no new code: `online.mix = .99`, `.95`, `.9`, so that 1, 5 or 10 pixels in a hundred are real and the rest the dream. vm-00123's life with .5 held the court's ball in its dream for 15 ticks. How little is enough for the dream to come into step, and when does the ball appear? A variant: one real frame every so many ticks and the dream between them.

Both are cheap in the court with the newest window only (a life of 60k ticks in 30 minutes or less). My order would be 2 first, because it needs no code and says how much of the world a dream needs, then 1.

**The owner's word (2026-11-28):** "yes #2 is what I was thinking about - lets do it", then "and then #1" and "faster weights". Both are done: a few real pixels in the dream ([vm-00129](../00129-few-real-pixels/README.md)) and the fast weights for a life that never sees ([vm-00130](../00130-fast-weights-blind/README.md)).

## Files

- `Makefile`: `runs`, `after`, `table`, `images`, `video`.
- `images/errors.png`, `images/sheet_court.png`, `images/sheet_discs.png` (`make images`).
- The scratch count of the stray patches (not in the repository): `~/data/research/visual-motor-agent/exp_00128/scratch/stray128.py` and its log.
- Two videos (not in the repository), `~/data/research/visual-motor-agent/exp_00128/videos/dream_court.mp4` and `dream_discs.mp4` (`make video`): the world beside each life's dream: the life's first 160 ticks, then every 100th tick, then its last 160 ticks.
- New in `dev/`: `online.pred_score` with `online.mix` (the picture is the mix's own prediction of the tick), `online.mix_live` (`lifetime.py`, `online.py`); `pred_show.py things`, `trail`, `dream_on`, `sheet`, and `video --every --head --frames`; `tests/test_only_dreams.py`.
