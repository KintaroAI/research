# Task 00144: Input Tokens That Learn (experiment vm-00131)

**Date:** 2026-11-28
**Status:** Complete (2026-11-28), pending tag `exp/vm-00131` (the owner's word of 2026-11-28): one disc life of seven came alive, and its tokens carry the present with the weights frozen; in the court the dream comes into step later and less than with the fast weights and most of the step is the weights'; the true dream does not hold (off the world's course within 4 ticks); rests make it worse; no ball. One seed an arm: a look.

## Context

A model that never sees a frame has one way in for the world: the error of its update. vm-00130 widened that way with fast weights, and the dream came into step with the world; with learning off it stood still, because the present was carried by the weights and not by the dream.

The owner, 2026-11-28: "what is we make tokens itself to be leanable parameter - specifically - can we use backprop to tokens itself to reduce error? My point is that I want input black picture (for example) or tokens produced from that picture to be changeble via back prop." And then: "at some point when we do backprop (lets assume without memory) we adjust these input tokens and weights, and then we actually use these adjusted tokens to get output tokens and repeat proccess - so it's a dreaming world as we had it but backprop changes input toknes which affect the output. Also we can try slow weights for the model and fast weights for the input tokens as one of the options - the expectation is that we should be able to adust input tokens fast and change the dream based on input and model weights will keep the predictive ability without burdeding it with generating input itself". To my proposal to build it: "yes and we also at the end can check how model dreams in absent of learning image (true dream where there is no change in tokens caused by learning but only throught modification through transformer) - how long it will dream (without learning) until everything is collapsed (like can it keep it for 100 ticks for example?)".

## The loop

It is vm-00128's dreaming life (`online.mix = 1`, `online.mix_live = 1`, `online.batch = 1`: no memory), with one thing added: the input tokens of the last 8 ticks are learnable.

1. **The dream.** The frame of tick t is the model's own dream of it, made from the tokens of the ticks before as they now are. Its tokens are the usual ones of that dreamed frame; their offset starts at 0.
2. **The update.** One pass on the newest window, the real frames as targets, as always. The weights take their usual step (slow). The same pass gives the error's gradient at the input tokens of the window's 8 ticks, and those tokens take a step against it (fast). It costs no pass of its own.
3. The next frame is dreamed from the corrected tokens. A tick's tokens are corrected 8 times while it is in the window.

No pixel of a real frame is given to the model. The world reaches it through the error, now in two places: the weights and the tokens.

**What is learnable:** an offset added to the input vector of every token that is made from the frame (the 64 patch tokens and the 21 summary tokens of a tick), after the embedding and before the first block. The body's token and the move's token stay as they are; the body's values are the real ones, as in every life of this line.

**The tokens' step** (`online.tok = η`): offset ← offset − η · clamp(g / s, −30, 30), with g the gradient at the offset and s the usual size of that gradient: the root of a running mean (over the life, rate .99) of the mean square of g over the window's learnable tokens. So η is in the units of the input vectors (a patch with a paddle and one without differ by about .2 in a coordinate), a token whose gradient is of the usual size moves by η, and one that is 30 times the usual size moves by 30 η at most. With a gradient taken against its own history (as the fast weights take theirs) a token that is right would be shaken by noise at full step; taken against the size over all tokens it rests.

## What has to be built

- `src/vm_cuda.cu`: offsets for the next pass's tokens (`vmc_set_uni_delta`: [frames × tokens, d], added to the input vectors, used up by that pass), for a forward pass and for an update pass; after an update pass the gradient at them (`vmc_uni_delta_grads`).
- `cuda_lib.py`: `set_uni_delta`, `uni_delta_grads`; `forward_uni_step(..., delta=)`, `update_rollout(..., delta=)`, `loss_and_grads` as it is.
- `online.py`: `mix_inputs(..., delta=)`: the dream made from tokens with their offsets; `free_dream`: a dream that goes on by itself for so many ticks (the frames and the bodies its own).
- `lifetime.py`: `online.tok`; `online.freeze_at = N`: from tick N + 1 on the weights take no step (the pass still gives the tokens their gradient); `online.dreams = [every, length]`: after the freeze, every so many ticks a free dream of that length from the present window, kept in `true_dreams.npz`.
- `pred_show.py`: the readings below.
- `tests/test_learnable_tokens.py`.

## What is run

The one watching transformer, seed 1, 60k ticks of life, then 2,200 ticks with the weights frozen.

| Arm | World | The tokens' step η |
|---|---|---|
| TB1a, TB1b, TB1c, TB1d | the court | .001, .003, .01, .03 |
| TD1a, TD1b, TD1c | the discs | .001, .003, .01 |

(TB1d was added at the start, mine: the step whose largest move, 30 η, is near 1.)

**Beside them, from their files:** the dream alone (vm-00128's LB1, LD1), the dream with the fast weights (vm-00130's FL1S, FLD1S), and for the court the life that sees every pixel without memory (vm-00129's RALLB1).

## How it is seen

- **In the life,** as in vm-00128 to vm-00130: the model's picture of every frame before it learns from it; the things in the pictures kept at every 20th tick (found, held within 2 px, the same pictures against the world 500 ticks later, by thirds of the life); how far the painted paddle is behind the real one.
- **The weights frozen, the tokens still corrected** (mine): ticks 60,001 to 62,000. If the tokens carry the present and the weights the rules, the dream keeps following the world here. With the fast weights it stood still.
- **The true dream** (the owner): from 40 moments of those 2,000 ticks, one every 50 ticks, the model dreams on by itself for 200 ticks: no learning, no correction of the tokens, the frames and the body's values its own. Read by dreamed tick against the world as it really went on: the things held, and the picture's error beside the scenery's. How many dreamed ticks a thing is held before it is first lost; can it keep it for 100 ticks?

## Readings, set before the results

One seed an arm: a look.

1. **Does the dream follow the world better with learnable tokens** than alone, and than with the fast weights?
2. **Which step?**
3. **Weights frozen, tokens corrected: does the dream keep following?**
4. **The true dream: how long does it hold?**
5. **The ball; the discs.**

**What I expect** (written before any life of this experiment ran):

- **The paddle and the discs follow the world with less delay than with the fast weights,** at the right step. The correction lands in the tokens the model reads, and the dreaming lives lean on what they are given (their dream stood still with learning off, so they copy it).
- **The step matters and has a middle,** as the fast weights' did: too small does nothing, too large breaks the picture.
- **With the weights frozen the dream keeps following the world** at the step that worked: this is the test of the idea.
- **The true dream holds for a few ticks and then stands still or fades:** nothing in a life without memory has yet learnt how things move. I expect the paddle lost within some tens of dreamed ticks, and no dream that keeps it for 100.
- **No ball without memory.** vm-00129's life that saw every pixel without memory never painted it.
- **The main risk:** the gradient at the tokens says something only as far as the picture depends on the tokens. If the weights carry the present themselves, the tokens stay unused and this life is vm-00128's.

## The second lives (added 2026-11-28, when the first were read; mine)

**What the first lives showed.** In the court the dream comes into step, later and less than with the fast weights (the paddle held in .531 of the pictures at η .01 against .315 alone and .776 with the fast weights), and with the weights frozen most of the step is gone: it was the weights'. Only the largest step keeps a part (.378 at η .03 against .12 for another tick's picture). The true dream stands still within a median of 1 to 19 ticks. In the disc world nothing.

**Where the loop was loose.** The tokens are corrected with the error of the picture of tick t. In the loop as first built the frame of tick t that the model keeps is still the picture made before the correction; the corrected tokens are first used for the dream of tick t + 1, a pass they were not corrected for. The owner's words fit a tighter loop: "we adjust these input tokens and weights, and then we actually use these adjusted tokens to get output tokens".

**`online.tok_again = n`** (new): after the tokens' step the frame the model keeps of tick t is made again from the corrected tokens of the ticks before it, the same pass that had the error. For n above 1, n − 1 times more: a pass that changes no weight on the window as it now is, one more step of the tokens (its gradient measured against the usual size of the tick's first, so the steps of a tick shrink as its error does), the frame again. The new frame's own tokens start without an offset. No pixel of a real frame is given: the world still comes in only through the error. **The picture that is scored stays the dream made before the update**, from the frames kept so far; the frames made again are kept beside it (`post_frames.npz`, metric `post_err`).

**A look before the lives** (`make frozen`): TB1c's and TB1d's last weights with no weight step, on the court from its first tick, the tokens corrected by other rules. With TB1d's weights and the step .03 the frame made again holds the paddle within 2 px in .566 of the ticks (4 times a tick: .643), the picture of the next tick in .387 against .324 without. The correction works on weights never trained for it; the next tick's dream loses most of it again.

**`online.dreams_from = N`** (new): the free dreams begin after tick N, while the weights still learn. The first lives' dreams all start after the freeze, when most windows are already out of step; a dream from a window in step says how long the dream holds what it has.

| Arm | World | What is new (all with η .03) |
|---|---|---|
| TB1dR | the court | the frame made again once a tick |
| TB1dR4 | the court | four times a tick |
| TB1dS | the court | slow weights (`ppo.lr` .00003, a tenth), the loop as first built: the owner's "slow weights for the model and fast weights for the input tokens", which at the usual rate the first lives were not (their weights chased the present themselves) |
| TB1dRS | the court | slow weights and the frame made again once |
| TD1d | the discs | the loop as first built at the step the disc world had not been given |
| TD1dR | the discs | the frame made again once |

All dream by themselves every 50 ticks in the last 2,200 ticks of the life and in the 2,200 after the freeze.

**What I expect** (written before any of these lives had a row):

- **TB1dR's pictures hold the paddle in more of the ticks than TB1d's (.501), near the fast weights' (.776),** and its frames made again in more still. **With the weights frozen it keeps following** (the test of the idea): above .6 where TB1d had .378.
- **Four times a tick gains a little over once** (the look: .643 against .566 for the frame made again), at about three times the cost.
- **Slow weights with the loop as first built do worse in the life than TB1d** (the weights carried the step, and slow ones carry less); with the frame made again they are level with TB1dR after the freeze and behind it in the life.
- **A dream that starts in step holds the paddle while the real one stays where it is, some ticks, and then stands still.** No dream keeps a moving paddle for 100 ticks: no life without memory has learnt how things move.
- **The disc world: the frames made again show discs** (the correction paints them), and the next tick's pictures find a disc near its place in more than half of the ticks and hold it within 2 px in few, as with the fast weights. TD1d is the scenery, as the smaller steps were.
- **No ball.**

**Three more, added when TD1d was read** (mine; the disc life with the first loop at η .03 came alive at about 38,000 ticks, and with its weights frozen its tokens carry the present):

| Arm | World | What is new |
|---|---|---|
| TD1e, TB1e | the discs, the court | η .1, the loop as first built |
| TD1d, seed 2 | another disc world | the same life again: is the turn seed 1's alone? |

**What I expect** (written before any of them had a row): with η .1 the disc life comes alive sooner than at 38,000 ticks, or the picture breaks (the largest move, 30 η, is then 3 in a coordinate, far above what tells two patches apart); the court life is no better than at .03 (the look gave .1 no more than .03). Seed 2 comes alive too, at another tick: the turn is sudden, so where it falls is chance.

## The third lives: rests (2026-11-28; the owner's diagnosis)

TD1d's true dream starts in step and is off the world's course within 4 ticks; its discs lose their shape within about 8. The owner, shown that: "I think the problem is that it's expected to get corrections into tokens and thus it's looses everything without that correction - nothing teaches model to compensate the absense of correction". A check agrees: TD1d's last weights with no correction at all paint worse than the scenery (39.2 against 33.4; a food disc held in .005 of the pictures, with the correction in .551). In its life every tick but the newest carries a correction, so the model never met a window whose corrections had run out.

**`online.tok_rest = [p, k]`** (new): rests. At a tick outside a rest, with chance p a rest of 1 to k ticks begins (each length as likely). In a rest no token takes a step: the offsets stay as they are and a new tick's stay zero, so the window's corrections run out as in a free dream. The weights go on learning from the real frames. So the model is put in the free dream's place with the world for a teacher. `RUN/rest_ticks.npz` keeps every tick's place in its rest and its picture's error, so the life itself says how its picture fares 1, 2, ... ticks without correction.

**What is run:** TD1d's life taken up again from its last weights on its own disc world from the first tick (`--init`; the weights only), 20,000 ticks, then frozen for 2,200 as the others, with free dreams in the last 2,200 ticks of the life and after the freeze.

| Arm | Rests |
|---|---|
| TD1dC | none: the control (more life) |
| TD1dZ1 | p .05, 1 to 8 ticks (about a fifth of the ticks) |
| TD1dZ2 | p .1, 1 to 8 ticks (about a third) |
| TD1dZ3 | p .05, 1 to 16 ticks (longer than the window: for some ticks no token in it has a correction) |

**What I expect** (written before any of them had a row): with rests the true dream holds a disc longer: at dreamed tick 4 in a few tenths of the dreams where TD1d has .057 (food) and .045 (poison), and the discs keep their shape longer. Not what a model that sees reaches (a food disc at tick 4 in .67 to .78 of the dreams, vm-00120 and vm-00121, with memory in the update), and nothing near 100 ticks: no model of this line holds a disc past some ticks in a dream. The price: the life's pictures at ordinary ticks a little worse than TD1dC's, since after a rest the dream has to be pulled back.

## Results (2026-11-28)

Twenty lives (sixteen of 60k ticks, four taken up again for 20k) and 21 looks with frozen weights; one seed an arm, a look. The README has the tables, the pictures and the readings one by one.

- **1. Does the dream follow the world better with learnable tokens?** In the court yes, from the step .003 on, later and less than with the fast weights: the paddle held within 2 px in .434, .531, .501, .622 of the pictures at .003, .01, .03, .1 (alone .315, the fast weights .776), 4.0 to 7.3 px behind where the paddle moves fast (the fast weights 2.3). In the disc world one life of seven came alive (TD1d, step .03, at about 38,000 ticks: a food disc held in .436 of the last third's pictures, a poison disc in .578); the other six are the scenery.
- **2. Which step?** .001 does nothing; the court gains up to .1; the one disc life that turned had .03.
- **3. Weights frozen, tokens corrected.** TD1d keeps following (.525, .647): its tokens carry the present. In the court most of the step is lost (.378 at .03, .448 at .1), and stays with slow weights and the frame made again (.522).
- **4. The true dream.** The court's stands still within a median of 1 to 19 ticks. TD1d's starts in step (.625 of the food discs held at the first tick), is off the course within 4 ticks (.057) and keeps moving patches for all 200 ticks. None keeps the world for 100 ticks.
- **5. The ball, the discs.** No ball. Discs in one life.
- **The frame made again** (mine): made again from the corrected tokens the frame holds the paddle more often than the picture (.694 against .584); the next tick's picture gains less. In the disc world the life with it did not turn.
- **Rests** (the owner's diagnosis): worse at every dreamed tick (a food disc at the first tick in .250 of the dreams against .580 without); the model learns to let the discs fade.
- **My expectations:** right for the ball, for the court's dream and for slow weights alone; wrong for the delay (more than with the fast weights), for the frame made again with the usual weights, for the disc lives (the one I had as the scenery turned, the ones I had turning did not) and for the rests.

## Verification

- An offset of zero changes nothing, in a forward pass and in an update pass.
- An offset equal to the difference of two frames' input vectors gives the other frame's outputs exactly (the input vectors computed by hand from the weights).
- The gradient at the offsets is the loss's: checked against the loss's change along random directions.
- In a life with `online.tok`: every pass is given the dreamed frames and never a real one; the update's offsets are those the dream was made with; with `online.freeze_at` no weight changes after that tick and the tokens still do.
- A free dream from a window is the life's own next dream at its first tick, and takes nothing from the world after.
- With `online.tok_again`: the frame kept of a tick is the one the tick's last pass decodes, from the frames kept of the 7 ticks before and their offsets as the step left them; the next tick's dream and update are given it; the picture scored is still the first one.
- With `online.tok_rest`: in a rest the update is given the offsets of the tick before unchanged (the new tick's zero) and the weights still change; outside one the tokens take their step; no rest after the freeze.
- The whole dev suite; every life's files.
- Done: `tests/test_learnable_tokens.py` (28, with task 00145's), the whole dev suite 2,247 passed, 34 skipped; 484 checks on the 20 lives' files (`exp_00131/scratch/vm131_check.py`); 3 are not met, all the same one: in TD1b, TD1c and TD1d of seed 2 the picture does not change after the freeze (their dream is one still frame, the scenery).
