# Task 00143: Fast Weights for a Life That Never Sees (experiment vm-00130)

**Date:** 2026-11-28
**Status:** Complete (2026-11-28), pending tag `exp/vm-00130` (the owner's word of 2026-11-28): with the fast weights (ten times the fast step, no memory in the update) the dream comes into step with the world and the disc world's discs are painted for the first time by a model that never sees; with memory in the update only a trace; no ball. One seed an arm, two for the main arms: a look.

## Context

A model that is never given a frame has one way in for the world: the update. vm-00126 (a black frame) and vm-00128 (its own output) showed what that carries: the present of a slow thing, some ticks late (the black life's paddle is 6.8 px behind where the real one moves fast), and with memory in the update only the scenery, because the replayed windows teach the same input other frames.

After vm-00128 I proposed two directions. The owner, 2026-11-28: "yes #2 is what I was thinking about - lets do it" (vm-00129, a few real pixels), then "and then #1" and "faster weights". #1 was: keep the model blind and widen the way in, by several update steps a tick or by the fast weights of vm-00094. This task is #1 with the fast weights.

## The fast weights

`online.fast = λ` with `online.fast_k = k` (task 00105, vm-00094): the parameters hold W = S + F.

- S takes the usual step on the whole batch.
- Then F takes its own step from the gradient g of the newest window alone, and decays: F ← λ F − k · lr · clamp(g / √v̂, −1, 1), with v̂ the slow update's second moment.
- The model acts and paints with W. S is untouched by F.

Why they may widen the way in:

- **With memory in the update** S is taught 8 frames for one input and paints what they share, the scenery. F is fed by the newest window only, so it can hold the present on top of the scenery.
- **Without memory** F is a second, larger step on the present that does not stay: it decays within some ticks. In vm-00126 ten times the learning rate, which stays, followed the paddle worse.

## What has to change first

The fast step takes the newest window's gradient from a rollout of its own (`CudaModel.newest_fast`), and that rollout's inputs are the real frames. For a life that is given black frames, or its own output, the fast step would so be the one place where the model is run on real frames. The fast step must be given what the update gives the newest window.

- `cuda_lib.CudaModel.newest_fast(..., inputs=None)`: the token inputs of the newest window in place of the rollout's frames (`set_uni_inputs`, as `update_rollout` has it).
- `lifetime.py`: with one transformer the fast step gets the newest window's inputs as the update had them (black, the mix, noise). `online.fast` is allowed with `online.mix`. With the four pieces `online.fast` with `online.blind` is refused (it was run on real frames there; no experiment used it).

## What is run

The one watching transformer (`configs/W1_breakout.json`), the court, seed 1, 60k ticks. Two settings of the fast weights: **long** is vm-00094's (λ = .99, a half-life of 69 ticks, k = 1); **short** is λ = .9 (a half-life of 6.6 ticks) with k = 10, ten times the step. In both a fast weight can go at most k · lr / (1 − λ) = .03 from zero.

| Arm | What the model is given | The update | The fast weights |
|---|---|---|---|
| FB1L, FB1S | a black frame (`online.blind`, as vm-00126's EB1) | `online.batch = 1`: the newest window only | long, short |
| FBL, FBS | a black frame (as vm-00126's EB) | as always: the newest window and 7 chunks from memory | long, short |
| FL1S | its own output (`online.mix = 1`, `online.mix_live = 1`, as vm-00128's LB1) | the newest window only | short |
| FDS | its own output (as vm-00128's DB) | as always | short |

**Beside them, from their files:** vm-00126's black lives EB1, EB and vm-00128's dream lives LB1, DB, which are these lives without the fast weights.

**Added after the first four lives were seen** (mine): a third setting, **strong**: the long decay with ten times the step (λ = .99, k = 10), so that a fast weight can go .3 from zero; vm-00094 had found F at a third of S with it. The short setting had helped without memory and had brought only a trace of the paddle back with memory; the question is whether a larger F does.

| Arm | What the model is given | The update | The fast weights |
|---|---|---|---|
| FB1X | a black frame | the newest window only | strong |
| FBX | a black frame | as always | strong |

**Added after FL1S was seen** (mine): the disc world. The dreaming life with the short fast weights held the court's paddle in .928 of the pictures of its last third, where no life that never sees had come near; so the same setting in the world where no such life had painted anything:

| Arm | World | What the model is given | The update | The fast weights |
|---|---|---|---|---|
| FLD1S | the discs | its own output (as vm-00128's LD1) | the newest window only | short |
| FED1S | the discs | a black frame (as vm-00126's ED1) | the newest window only | short |

**A second seed** (mine, added with the disc world): FL1S and FB1S with seed 2, another court. One seed had the dreaming life with the short fast weights far ahead of every life that never sees; a second says whether that repeats.

**Larger steps for the dreaming life** (mine, added after FB1X was seen): the strong setting did for the black life what the short one did (the paddle held in .671 against .668), so it is the size of the step that counts and not the decay. FL1T and FL1H are FL1S with 30 and 100 times the step (λ = .9, k = 30 and k = 100; a fast weight can go .09 and .3 from zero).

## How it is seen

As in vm-00128: at every tick the model's picture of the frame before it learns from it (`online.pred_score`); the things in the pictures kept at every 20th tick (`pred_show.py things`: found, held within 2 px, and the same pictures against the world 500 ticks later, by thirds of the life); how far the painted paddle is behind the real one (`pred_show.py trail`); how large F is beside S (`fast_ratio` in the metrics); a video.

## Readings, set before the results

One seed an arm: a look.

1. **Without memory: does the picture follow the present with less delay?** The paddle held, and how far it is behind, against EB1.
2. **With memory: does the present appear on top of the scenery?** The paddle in FBL, FBS against EB, which had none.
3. **Long against short.**
4. **The dream with the fast weights** against the black frame with them.
5. **The ball.**

**What I expect** (written before any life of this experiment ran):

- **With memory a paddle appears,** where EB had none: the newest window is 1 of 8 for S and all of F. I expect it held in a fair share of the pictures with the short setting and in fewer with the long one, and below the lives without memory.
- **Without memory the short setting follows the paddle with less delay** than EB1 (less than 6.8 px behind where it moves fast) and holds it more often. The long setting changes little: its step is as large as the slow one, so the present gets about twice the step.
- **The short setting may also break the picture:** ten times the step on one window's gradient. If it does, the error rises above the scenery's.
- **The dream with the fast weights** is no better than the black frame with them: its own picture is still no news of the world.
- **No ball.**

## Implementation

- `cuda_lib.py`: `newest_fast(ro, lam, k, ppo_cfg, inputs=None)`.
- `lifetime.py`: the fast step's inputs; `online.fast` with `online.mix`; the refusal for the four pieces with `online.blind`.
- `tests/test_fast_blind.py`.

## Results (2026-11-28)

Fourteen lives of 60k ticks (twelve arms, a second seed of two; a look). The README has the tables, the pictures and the readings one by one.

- **1. Without memory: the present with less delay?** Yes with ten times the fast step. The black frame: the paddle held within 2 px in .668 (short) and .671 (strong) of the kept pictures against EB1's .540, 4.6 px behind where it moves fast against 6.8; the long setting with the usual step .514.
- **2. With memory: the present on top of the scenery?** Only a trace: the paddle held in .005, .029, .075 (long, short, strong); the dreaming life .029.
- **3. Long against short:** the size of the step counts, not the decay; k 30 is worse (.645) and k 100 breaks the picture (.081).
- **4. The dream with the fast weights:** it comes into step with the world: the paddle held in .776 of the pictures, by thirds .660, .741, .928 (seed 2: .796), ahead of the black frame with them (.668; seed 2 .694) and far ahead of the dream without them (.315). With learning off the dream stands still.
- **The disc world (mine):** painted for the first time by a model that never sees: a food disc found in .920 of the dreaming life's pictures and held in .098; the black frame .853 and .037.
- **5. The ball:** none (.003).
- **What I expected:** right without memory and for the ball; wrong with memory (I had a fair share, there is a trace) and for the dream (I had it no better than the black frame; it is the best life that never sees so far).

## Verification

- `newest_fast` with inputs: the fast step is the rule's on the gradient taken with those inputs and the rollout's frames as targets; without inputs it is as it was.
- A black life with the fast weights: with the update and the fast step watched, every pass is given black frames; the same weights with learning off paint the same pictures in two worlds.
- A dream life with the fast weights runs, and its fast step is given the frames the model was given.
- `tests/test_fast.py` as it was. The whole dev suite.
- Done: `tests/test_fast_blind.py` (6), `tests/test_fast.py` (3), the whole dev suite 2,219 passed, 34 skipped (36 + 2,183; one old warning in `tests/test_cuda_model.py`); the eight test files that use the changed tools again after their last change (77 passed); 216 checks, 0 failed over the fourteen lives (each life differs from the life set beside it in the fast weights and the frames kept, and in nothing else; its world is that life's tick for tick, and the second seed's is another court, made again from its seed; the fast weights are finite and within k lr / (1 − λ); a dreaming life was given the prediction's pixels only, never the real frame, and the picture kept is the frame given).
