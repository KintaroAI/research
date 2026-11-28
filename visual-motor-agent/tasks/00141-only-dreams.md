# Task 00141: A Life That Only Dreams (experiment vm-00128)

**Date:** 2026-11-28
**Status:** Complete (2026-11-28), pending tag `exp/vm-00128` (the owner's word of 2026-11-28): the dream does not come into step with the world; fed its own output the model follows the court's paddle worse than fed a black frame, and with learning off the dream stands still. One seed an arm: a look.

## Context

vm-00126 gave the model a black frame at every tick and the real frame only as the target. It painted the scenery; without replay the weights carried the court's paddle. vm-00127 gave it a clock in place of black: with memory in its updates the life was in the weights, called back by the clock it was learnt with.

The owner, 2026-11-28, asked whether a life that gives a stored chunk the clock of the moment is the next one to run: "no - I want a variation of black screen but we basically feed not black screen but output to input - so model still learn on real image but never sees it - it's only dreaming - the idea is to see if it can sync dream with real image over time".

So: no clock. The frame the model is given is its own output. It never gets a pixel of a real frame; the real frame is only the target of its updates. The question is whether its dream comes into step with the world as the life goes on.

## What the model is given

The machinery is vm-00123's mix at its end, `online.mix = 1`: every pixel of every frame the model is given comes from its own prediction of that frame.

- **While it lives:** the frame of tick t is the model's dream of it, made from the frames before as it was given them, which are its own dreams too: `online.mix_jacobi = 2` passes that start from the frame before (`mix_inputs`, the sharp `pair` decoding). The life's first frame starts from a black one. This is one dream that runs through the whole life.
- **The body's values** it is shown are the real ones, as in the black life. In the court the body's hunger is the score.
- **In an update** (as the mix was built, by the owner's word in vm-00123: "replay - mix should be re-made each replay"): every window is dreamed again from its first frame on by the model as it is now. Its first step starts from a black frame, every next step from the dreamed ones before it. The targets are the real frames.

Memory holds the real frames, as targets. No tick is stored and nothing of an old input is given back.

## What is run

The one watching transformer (`configs/W1_discs.json`, `configs/W1_breakout.json`), seed 1, 60k ticks: vm-00126's lives with the model's own output in place of black.

| Arm | World | The update |
|---|---|---|
| DB, DD | the court, the discs | as always: the newest window and 7 chunks from memory, each dreamed again from its first frame |
| DB1, DD1 | the court, the discs | `online.batch = 1`: the newest window only, dreamed again from its first frame |
| LB1, LD1 | the court, the discs | `online.batch = 1` and `online.mix_live = 1` (new, mine): the newest window as the model was given it while it lived, that is, the last 8 frames of the life's own running dream |

**Why LB1 and LD1 (mine).** As the mix is built, an update never meets the dream that runs through the life: it makes a new dream of 8 steps from a black frame and learns on that. The owner's question is about the running dream. In LB1 and LD1 the update learns on that very dream: the frames the model was given at the last 8 ticks, with the real frames of those ticks as targets.

**Beside them, from their files:** vm-00126's black lives EB, ED (usual update) and EB1, ED1 (newest window only).

## How it is seen

- **In the life** (`online.pred_score`, as in vm-00126): at every tick the model's picture of the frame before it learns from it, against the real frame, copy (the last real frame) and the mean frame, in windows of 1,000 ticks. Here the picture is the dreamed frame itself, which is also what the model is given. The error by the ticks of the life is the first answer to "over time".
- **The things in the pictures** kept at every 20th tick (new: `pred_show.py things`): the life's world made again from its seed; `wm_measures`' reader finds each thing in the picture (found, and held: within 2 px of its true place), and the same pictures are read against the world 500 ticks later (the control of vm-00127: a picture that holds a paddle at a usual place scores the same against both). By thirds of the life. In the court also where the painted paddle is (`court_things`).
- **The video:** the world beside the dream: the life's first 160 ticks, then every 100th tick, then its last 160 ticks.

**Added after the first two lives (LB1, LD1) were seen** (mine):

- **How far the painted paddle is behind the real one** (a scratch count on the kept pictures, `trail128.py` beside the outputs): the painted paddle's place beside the real one's, by how far the real paddle went in the 8 ticks before.
- **The dream going on** (`pred_show.py dream_on`, new): after the life's end the last weights, with learning off, dream on from the frames they were given last, beside the life's own world as it goes on for 2,000 ticks. Does the dream move by itself?
- **A sheet** (`pred_show.py sheet`, new): the real frame and every life's picture of it at some ticks.

## Readings, set before the results

One seed an arm: a look.

1. **Does the dream come into step with the world?** The dream's error and the things held, against the black life and against copy, the mean frame and the control.
2. **Over time:** do they get better as the life goes on, or settle early as the black life did (by 2,000 ticks)?
3. **Memory in the update against none:** DB, DD against DB1, DD1.
4. **Learning on the running dream against a dream made anew:** LB1, LD1 against DB1, DD1.

**What I expect** (written before any life of this experiment ran):

- **With the usual update (DB, DD): the scenery,** as the black lives EB and ED. Every window of an update starts from the same black frame, and nothing in a dream made from nothing says which of the 8 windows is meant, so the model is taught 8 different frames for one input.
- **With the newest window only (DB1, LB1): the court's paddle near its place,** about as in the black life without replay (EB1: a paddle in .980 of the pictures, a median of 2.5 px off). The present comes in through the weights, one update a tick. The dream fed back tells the model what it painted last, which is no news of the world; it may make the paddle steadier from tick to tick. Which of DB1 and LB1 is nearer I do not know.
- **No ball in any life, and no disc.** With the sharp decoding a thing is painted only where the model is sure of it, and nothing tells it where the ball or a disc is.
- **Over time:** settled within a few thousand ticks, as the black lives.

So I expect the dream to come into step only where the weights can carry the present, a slow thing on one line, and no further: the only way in for the world is the update.

## Implementation

- `lifetime.py`: `online.pred_score` with `online.mix`: the picture is the mix's own prediction of the tick (made in the acting step, before the model learns from the frame); `online.pred_record` with them keeps frames as in vm-00126. `online.mix_live = 1` (new, default 0; needs `online.mix`, a newest window that ends at the present tick): in every update the newest window's frames are those the model was given while it lived; the other windows are made again as before.
- `online.py`: the default `mix_live = 0`.
- `pred_show.py things RUN ...` (new): the reader on the kept pictures, by thirds of the life, with the control.
- `tests/test_only_dreams.py`.

## Results (2026-11-28)

Six lives of 60k ticks, one seed an arm (a look). The README has the tables, the pictures and the readings one by one.

- **1. Does the dream come into step with the world?** No. Without memory in the update it holds the court's paddle within 2 px of its true place in .315 (LB1) and .336 (DB1) of the kept pictures against the black life's .540 (the same pictures against the world 500 ticks later: .107); its error is 15.2 and 15.1 grey levels a pixel against 13.2 (the scenery 15.6, copy 10.2). No ball, and the disc lives paint the empty background (33.5, 33.5, 33.4).
- **2. Over time:** no better. LB1 holds the paddle in .429, .274 and .243 of the pictures by thirds of the life (the black life .584, .538, .497) and paints no paddle in .052, .152 and .283.
- **3. Memory in the update against none:** with it the dream is the scenery, as the black life (DB 15.6, EB 15.6; no paddle held: .000).
- **4. Learning on the running dream against a dream made anew:** the same within what one seed shows (.315 against .336).
- **The paddle is behind (mine):** every life paints the paddle where it was; where the real paddle went 8 px or more in 8 ticks the dream's is −11.5 and −11.0 px behind, the black life's −6.8.
- **The dream going on (mine):** with the last weights and learning off the dream stands still (34 different frames in 2,000 ticks) and is worse than the scenery from 65 ticks on (19.1 against 15.6).
- **What I expected:** right for the scenery with memory, for the ball and the discs and for settling early; wrong for the paddle, which I had about as near as the black life's.

## Verification

- With `online.mix = 1` no pixel of a real frame reaches the model: the same weights with learning off dream the same pictures in two different worlds.
- The picture kept is the frame the model was given; its error in the metrics is the kept frames'.
- With `online.mix_live` the update's newest window is given the frames of the running dream, tick for tick, and the replayed windows are dreamed again; what the option is refused with.
- A mix life without the new options is as it was (`tests/test_mix.py`, `tests/test_mix_strip.py`). The whole dev suite.
- Every life: its checkpoints, the last log line at tick 60,000, no error; the picture's errors in every row.
- Done: `tests/test_only_dreams.py` (11), the whole dev suite 2,210 passed, 34 skipped (36 + 2,174; one old warning in `tests/test_cuda_model.py`); `tests/test_only_dreams.py`, `test_never_sees.py`, `test_clock.py`, `test_mix.py` and `test_mix_strip.py`, which use the changed tools, again after their last change (65 passed); 132 checks, 0 failed over the six lives (each life differs from vm-00126's black life in the dream for black and the frames kept, and in nothing else; its world is the black life's tick for tick; what the model was given at the kept ticks is the prediction's pixels and never the real frame; the picture kept is the frame given; the dream going on stands beside the life's own world).
