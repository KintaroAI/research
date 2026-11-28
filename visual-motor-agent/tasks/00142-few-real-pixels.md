# Task 00142: A Few Real Pixels in the Dream (experiment vm-00129)

**Date:** 2026-11-28
**Status:** Complete (2026-11-28), pending tag `exp/vm-00129` (the owner's word of 2026-11-28): with memory in the update a few real pixels bring the dream into step and the court's ball appears; without memory they do nothing. One seed an arm: a look.

## Context

vm-00128 gave the model its own output for a frame at every tick, with the real frame only as the target. The dream did not come into step with the world: without memory in the update it followed the court's paddle worse than a black frame did, it had no movement of its own, and with memory it was the scenery. The world's only way in was the update.

I proposed two directions: widen that way in while the model stays blind, or let a little of the world in. The owner, 2026-11-28: "yes #2 is what I was thinking about - lets do it", and then: "and then #1", "faster weights". This task is #2. #1 with the fast weights of vm-00094 is the next one (task 00143).

## What the model is given

`online.mix` below 1 (vm-00123's mix, no new code in the life): every pixel of every frame the model is given comes from its own prediction of that frame with probability `mix`, and from the real frame otherwise. The pixels are drawn anew for every frame. So with `mix = .99` one pixel in a hundred is real and the rest is the dream; with `.95` five; with `.9` ten.

- **The prediction** of a frame is made from the frames before it as the model was given them (their dreamed pixels and their few real ones): `online.mix_jacobi = 2` passes that start from the frame before, decoded sharp. No pixel of the frame itself enters its own prediction.
- **The targets** of the updates are the real frames, as always.

## What is run

The one watching transformer (`configs/W1_breakout.json`), the court, seed 1, 60k ticks.

| Arm | Real pixels in a hundred | The update |
|---|---|---|
| R01B1, R05B1, R10B1 | 1, 5, 10 | `online.batch = 1` and `online.mix_live = 1`: the newest window only, as the model was given it while it lived |
| RALLB1 | all but 1 in 10,000 (`online.mix = .0001`) | the same: a life that sees its frames, so that its picture is made and scored the same way; the ceiling |
| R01B, R05B, R10B | 1, 5, 10 | as always: the newest window and 7 chunks from memory, each mixed again from its first frame |

**Beside them, from their files:** vm-00128's lives with no real pixel, LB1 (the newest window only) and DB (the usual update); vm-00126's black lives EB1 and EB.

The disc world is left out for now: fewest arms first.

## How it is seen

- **The picture** (`online.pred_score`): at every tick the model's prediction of the frame, made before the frame is mixed in and before the model learns from it. It is made from the frames before only, so it shows what the dream knows of the present. Against the real frame, copy and the mean frame; and kept at every 20th tick.
- **The things in the kept pictures** (`pred_show.py things`, `trail`): the paddle and the ball found and held (within 2 px of the true place), the same pictures against the world 500 ticks later, by thirds of the life; how far the painted paddle is behind the real one.
- **With the last weights and learning off** (`pred_show.py dream_on`, extended to a mix below 1): (a) the life goes on as it lived, with its share of real pixels: does the picture stay in step when no weight changes? Then the step is the seeing's, not the update's. (b) the real pixels stop (`--mix 1`): how long does the dream stay in step by itself?
- **A video** of the world beside each life's picture.

## Readings, set before the results

One seed an arm: a look.

1. **How few real pixels bring the dream into step?** The paddle held and the picture's error by the share of real pixels: none (vm-00128), 1, 5, 10 in a hundred, all.
2. **Does the ball appear, and from what share on?**
3. **Is it the seeing or the update?** The last weights with learning off, still given their real pixels.
4. **Memory in the update against none,** at each share.

**What I expect** (written before any life of this experiment ran):

- **The paddle comes into step with few real pixels.** A paddle is 24 pixels, so at 1 in a hundred the model is given a real paddle pixel in about one frame of four, at 10 about two a frame. I expect the paddle held clearly more often than with none already at 1 in a hundred, and near the life that sees everything from 5 on.
- **The ball needs more.** It is 4 pixels: at 10 in a hundred a real ball pixel in two frames of five, at 1 in one frame of 25. To paint it the model must have met it twice within its 8 ticks, to know where it flies. I expect a ball in few pictures at 1, in some at 5, in a fair share at 10, and far below the life that sees everything at all three.
- **With learning off the step stays** where there are real pixels: it comes from what is seen. With the real pixels stopped it is lost within some tens of ticks.
- **With memory in the update** the scenery of vm-00128 is gone from 1 real pixel in a hundred on, since a window's few real pixels now say which window it is; and the ball is held more often than with the newest window only, since memory teaches how the ball flies.

## Implementation

- No change to `lifetime.py` or `online.py`.
- `pred_show.py`: `dream_on` for any mix (the life's own share of real pixels, or `--mix` another: 1 stops them), keeping what was given and the masks; `things` and `trail` on another file of frames (`--frames wm/...`); a title for a life with a few real pixels.
- `tests/test_few_real_pixels.py`.

## Results (2026-11-28)

Seven lives of 60k ticks, one seed an arm (a look). The README has the tables, the pictures and the readings one by one.

- **1. How few real pixels bring the dream into step?** With memory in the update: the paddle held within 2 px in .927 (10 in a hundred), .826 (5), .357 (1) of the kept pictures, .000 with none; the picture's error 9.3, 10.2, 14.0 against 15.6 (copy 10.2). Without memory: nothing (.244, .262, .281 against .315).
- **2. The ball:** with memory, held in .002, .065, .217 of the pictures by thirds of the life at 10 real pixels in a hundred, .034 of the last third at 5, none at 1; without memory none.
- **3. The seeing or the update?** With learning off and the real pixels still coming the lives with memory keep their step (the paddle .972, .911, .498; R10B's ball .287); the lives without memory go stale (.162, .234, .150). With the real pixels stopped the step is lost within tens of ticks.
- **4. Memory against none:** memory decides. The life that sees every pixel without memory needs some 40,000 ticks to read its frames (the paddle held in .405, .529, .937 of the pictures by thirds).
- **What I expected:** right for memory, for the ball needing more than the paddle and for the step with learning off; wrong for the lives without memory, where I had the real pixels help from 1 in a hundred on.

## Verification

- A life with a mix below 1: the share of real pixels it is given is the one set; the picture kept is the prediction, not the frame given; what is given is the prediction but for the real pixels; an update's newest window is what was lived.
- `dream_on` with the life's mix gives real pixels at that share and paints from them; with `--mix 1` none.
- The whole dev suite; every life's files.
- Done: `tests/test_few_real_pixels.py` (3), the whole dev suite 2,219 passed, 34 skipped (36 + 2,183; one old warning in `tests/test_cuda_model.py`); the eight test files that use the changed tools again after their last change (77 passed); 182 checks, 0 failed over the seven lives (each life differs from vm-00128's dreaming life in the mix and in nothing else; its world is that life's tick for tick; what the model was given at the kept ticks has real pixels at the life's share and the prediction's elsewhere; the picture kept is the prediction; the last weights going on stand beside the life's own world, with real pixels at the share set).
