# vm-00131: Input Tokens That Learn

**Date:** 2026-11-28
**Status:** Complete (one seed an arm, two for one arm: a look, not a measurement)
**Source:** `exp/vm-00131` (code: `visual-motor-agent/dev/`)
**Outputs:** `~/data/research/visual-motor-agent/exp_00131/`
**Task plan:** [`../tasks/00144-learnable-tokens.md`](../tasks/00144-learnable-tokens.md)

## Goal

The owner, 2026-11-28: "what is we make tokens itself to be leanable parameter - specifically - can we use backprop to tokens itself to reduce error? ... at some point when we do backprop (lets assume without memory) we adjust these input tokens and weights, and then we actually use these adjusted tokens to get output tokens and repeat proccess - so it's a dreaming world as we had it but backprop changes input toknes which affect the output. Also we can try slow weights for the model and fast weights for the input tokens as one of the options - the expectation is that we should be able to adust input tokens fast and change the dream based on input and model weights will keep the predictive ability without burdeding it with generating input itself". And: "we also at the end can check how model dreams in absent of learning image (true dream where there is no change in tokens caused by learning but only throught modification through transformer) - how long it will dream (without learning) until everything is collapsed (like can it keep it for 100 ticks for example?)".

vm-00130's fast weights brought the dream of a model that never sees into step with the world, and with learning off the dream stood still: the present was in the weights. Here the error is also pushed into the input tokens. Do the tokens come to carry the present, so that the dream follows the world with the weights frozen? And how long does a dream hold with no learning at all?

## Method

The one watching transformer of vm-00120 (`configs/W1_breakout.json`, `configs/W1_discs.json`: 2.17M parameters, a window of 8 ticks, 87 tokens a tick). Every life is vm-00128's dreaming life without memory (`online.mix = 1`, `online.mix_live = 1`, `online.batch = 1`): every frame the model is given is its own dream of that frame, and the real frame is only the target of the update. No pixel of a real frame is given to the model in any life here.

**The loop** (`online.tok = η`).

1. **The dream.** The frame of tick t is the model's dream of it, made from the tokens of the ticks before as they now are. Its own tokens start without an offset.
2. **The update,** every tick: one pass on the window of the last 8 ticks with the real frames as targets. The weights take their usual step. The same pass gives the error's gradient at the input tokens of all 8 ticks, and they take a step against it.
3. The next frame is dreamed from the corrected tokens. A tick's tokens are corrected 8 times while it is in the window.

**What learns:** an offset added to the input vector of every token made from the frame (64 patch tokens and 21 summary tokens a tick), after the embedding and before the first block. The body's and the move's token have none.

**The tokens' step:** offset ← offset − η · clamp(g / s, −30, 30), with g the gradient at the offset and s its usual size (the root of a running mean, rate .99, of the mean square of g over the window's learning tokens). η is in the units of the input vectors, where a patch with a paddle and one without differ by about .1 to .2 in a coordinate.

**The freeze and the true dream** (`online.freeze_at`, `online.dreams`, `online.dreams_from`). After 60,000 ticks the weights take no step for 2,200 ticks more; the tokens are still corrected. A true dream is the owner's: from a moment's window the model dreams on by itself for 200 ticks with no learning and no correction, the frames and the body's values its own. One every 50 ticks after the freeze, and in the second and third lives also in the last 2,200 ticks before it, where the window is in step with the world.

**The lives.** The first seven were planned (TB1d was added at their start). The others are mine or follow the owner's word, added as results came in; the task plan says when and why, with what I expected of each before it had a row.

| Lives | World | What they are |
|---|---|---|
| TB1a, TB1b, TB1c, TB1d | the court | the loop above with η .001, .003, .01, .03 |
| TD1a, TD1b, TD1c | the discs | η .001, .003, .01 |
| TB1e, TD1d, TD1e | the court, the discs | η .1 in the court; .03 and .1 in the discs |
| TD1d, seed 2 | another disc world | η .03 again |
| TB1dR, TB1dR4 | the court | η .03, **the frame made again** (`online.tok_again` = 1, 4) |
| TB1dS, TB1dRS | the court | η .03 with **slow weights** (`ppo.lr` .00003, a tenth): the loop as above, and with the frame made again |
| TD1dR | the discs | η .03, the frame made again |
| TD1dC, TD1dZ1, TD1dZ2, TD1dZ3 | the discs | TD1d taken up again from its last weights for 20,000 ticks: as it lived, and with **rests** (`online.tok_rest`) |

**The frame made again** (`online.tok_again = n`; mine). In the loop above the tokens are corrected with the error of the picture of tick t, but the frame of tick t the model keeps is still that picture; the corrected tokens are first used for tick t + 1. With `tok_again` the frame the model keeps of tick t is made again from the corrected tokens of the ticks before it: the same pass that had the error. For n above 1, n − 1 times more (a pass that changes no weight, one more step of the tokens, the frame again). The picture that is scored stays the first one; the frames made again are kept beside it (`post_frames.npz`).

**Rests** (`online.tok_rest = [p, k]`; the owner's diagnosis, below). With chance p a tick begins 1 to k ticks in which no token takes a step, while the weights learn as always: the window's corrections run out as in a true dream, with the real frames for a teacher.

**Looks with the weights frozen** (`make frozen`; and the same on TD1d's weights). A life's last weights with no weight step (`ppo.lr = 0`), on its world from the first tick for 2,200 ticks, the tokens corrected by another rule. Read from tick 200 on.

**Beside them, from their files:** vm-00128's LB1 and LD1 (the dream alone) and vm-00130's FL1S and FLD1S (the dream with the short fast weights). The world is the same tick for tick (seed 1).

**How it is seen:** as in vm-00128 to vm-00130. The model's picture of every frame before it learns from it; the things in the pictures kept at every 20th tick from tick 1,000 on (`pred_show.py things`: found, held within 2 px of the true place, the same pictures against the world 500 ticks later, by thirds of the life); how far the painted paddle is behind (`trail`); the same reader on the ticks after the freeze (`things --after`), on the frames made again (`--frames post_frames.npz`) and on the true dreams by dreamed tick (`dreams`).

## Readings, set before the results

1. Does the dream follow the world better with learnable tokens than alone, and than with the fast weights?
2. Which step?
3. Weights frozen, tokens corrected: does the dream keep following? (The test of the idea.)
4. The true dream: how long does it hold?
5. The ball; the discs.

**What I expected** (in the plan, before any life ran): the paddle and the discs follow with less delay than with the fast weights at the right step; the step has a middle; with the weights frozen the dream keeps following; the true dream holds for a few ticks and then stands still, and none keeps the paddle for 100; no ball; the risk that the weights carry the present themselves and the tokens stay unused.

## Results

One seed an arm: a look.

### 1. The court: the dream comes into step, later and less than with the fast weights

The paddle held within 2 px of its true place in the pictures kept from tick 1,000 on (2,951 pictures a life; a picture of another tick: about .113).

| Life | What it is | The picture, rms | The paddle held | By thirds of the life | Behind, px, where the paddle moved 8 px or more in 8 ticks |
|---|---|---|---|---|---|
| LB1 (vm-00128) | the dream alone | 15.2 | .315 | .429, .274, .243 | 11.5 |
| TB1a | η .001 | 15.8 | .303 | .345, .253, .311 | 13.0 |
| TB1b | η .003 | 13.9 | .434 | .337, .445, .519 | 7.3 |
| TB1c | η .01 | 13.3 | .531 | .316, .555, .721 | 6.9 |
| TB1d | η .03 | 13.5 | .501 | .348, .488, .668 | 6.6 |
| TB1e | η .1 | 12.6 | .622 | .502, .576, .788 | 4.0 |
| TB1dR | η .03, the frame made again | 12.7 | .584 | .416, .558, .777 | 5.5 |
| TB1dR4 | η .03, made again four times | 12.5 | .614 | .536, .612, .695 | 4.9 |
| TB1dS | η .03, slow weights | 15.6 | .151 | .146, .129, .177 | 16.7 |
| TB1dRS | η .03, slow weights, the frame made again | 13.3 | .543 | .383, .537, .708 | 5.0 |
| FL1S (vm-00130) | the dream with the fast weights | 10.9 | .776 | .660, .741, .928 | 2.3 |

The scenery (the court without paddle or ball) is 15.6.

- **The tokens help from η .003 on.** At .001 the life is the dream alone. From .01 on the paddle is held in half of the pictures or more over the life and in .668 to .788 of those of the last third, where the dream alone has .243.
- **It comes late.** In the first third no life is far from the dream alone (.316 to .536 against .429); the fast weights hold the paddle in .660 of the pictures there.
- **The fast weights stay ahead:** .776 of the pictures, 2.3 px behind where the paddle moves fast against 4.0 to 7.3 px.
- **Slow weights with the loop as first built do nothing** (.151): in 60,000 ticks neither the weights nor the tokens come to carry the paddle.
- **No ball** in any life (held in at most .003 of the pictures).

![The picture's error over the life](images/errors.png)

*Six of the lives. The last two points of each line are the ticks after the freeze.*

![The court lives at some ticks](images/sheet_court.png)

### 2. The court with the weights frozen: most of the step was the weights'

Ticks 513 to 2,000 after the freeze, the tokens still corrected.

| Life | The paddle held | A picture of another tick | The frame made again: the paddle held | In the last third of the life, for comparison |
|---|---|---|---|---|
| TB1a | .077 | .113 | | .311 |
| TB1b | .154 | .163 | | .519 |
| TB1c | .220 | .165 | | .721 |
| TB1d | .378 | .122 | | .668 |
| TB1e | .448 | .160 | | .788 |
| TB1dR | .354 | .091 | .421 | .777 |
| TB1dR4 | .248 | .136 | .417 | .695 |
| TB1dS | .128 | .114 | | .177 |
| TB1dRS | .522 | .121 | .628 | .708 |

- **With the usual weights the step is mostly lost within some hundred ticks.** What stays grows with the tokens' step: at chance at .001, .378 at .03, .448 at .1. vm-00128's and vm-00130's dreams stood still here, so the tokens carry a part; the larger part was the weights'.
- **Slow weights with the frame made again keep it:** .522 of the pictures and .628 of the frames made again, against .708 in the last third of the life. This is the court life that comes nearest to the owner's expectation: the weights slow, the tokens carrying the present.

### 3. The frame made again

In the life, the same ticks' pictures and frames made again.

| Life | The picture: the paddle held | The frame made again: the paddle held | In the last third | The picture, rms | The frame made again, rms |
|---|---|---|---|---|---|
| TB1dR | .584 | .694 | .777 and .880 | 12.8 | 12.0 |
| TB1dR4 | .614 | .796 | .695 and .881 | 12.5 | 10.9 |
| TB1dRS | .543 | .548 | .708 and .686 | 13.3 | 13.1 |

The correction does what it is made for: made again from the corrected tokens the frame has the paddle in place more often than the picture it replaces (with the usual weights; with slow weights the two are level in the life). The next tick's picture gains less: TB1dR's pictures hold the paddle in .584 against TB1d's .501. Four times a tick is better in the frames made again and worse after the freeze (.248 against .354), at about three times the passes a tick.

The look that led to these lives, on TB1d's last weights with no weight step (the picture and the frame made again, the paddle held; a picture of another tick: about .122):

| The tokens' step | Made again, times a tick | The picture | The frame made again |
|---|---|---|---|
| .03 | 0 (as TB1d lived) | .324 | |
| .03 | 1 | .387 | .566 |
| .03 | 4 | .359 | .643 |
| .1 | 0 | .359 | |
| .1 | 1 | .381 | .482 |
| .1 | 4 | .454 | .661 |
| .3 | 0 | .378 | |
| .3 | 1 | .330 | .448 |

On TB1c's weights the same rules give .207 to .405 for the picture and .342 to .555 for the frame made again.

### 4. The disc world: one life of seven came alive, and its tokens carry the present

| Life | What it is | The picture, rms, last third | The food found, last third | The food held | The poison held | Weights frozen: the picture | The food held | The poison held |
|---|---|---|---|---|---|---|---|---|
| LD1 (vm-00128) | the dream alone | 33.5 | .000 | .000 | .000 | | | |
| FLD1S (vm-00130) | the dream with the fast weights | 26.3 | .958 | .108 | .233 | | | |
| TD1a | η .001 | 33.5 | .002 | .000 | .000 | 34.4 | .000 | .003 |
| TD1b | η .003 | 33.5 | .003 | .001 | .000 | 33.4 | .000 | .000 |
| TD1c | η .01 | 33.5 | .001 | .000 | .000 | 33.4 | .000 | .000 |
| **TD1d** | η .03 | 21.8 | .996 | .436 | .578 | 21.2 | .525 | .647 |
| TD1d, seed 2 | η .03, another disc world | 29.9 | .000 | .000 | .000 | 29.9 | .000 | .000 |
| TD1e | η .1 | 33.5 | .020 | .001 | .001 | 34.6 | .000 | .001 |
| TD1dR | η .03, the frame made again | 33.5 | .005 | .001 | .001 | 33.5 | .000 | .000 |

The scenery is 33.4 (seed 2's world: 29.9); copying the last real frame gives 16.8.

- **Six lives are the scenery to the end.** They paint an empty background, as the dream alone.
- **TD1d turns at about 38,000 ticks.** Its picture's error over 1,000 ticks is 33.5 before tick 36,000, then 32.8, 28.7, 24.3, 22.2 before ticks 38,000, 39,000, 40,000 and 42,000, and 20.9 at the end. In the last third a food disc is found near its place in .996 of the pictures and held within 2 px in .436, a poison disc in .578: the best a model that never sees has done in the disc world (the fast weights: .108 and .233).
- **With the weights frozen it keeps following for all 2,200 ticks:** the picture 21.2, the food held in .525, the poison in .647. Here the tokens carry the present.
- **Whether a life turns within 60,000 ticks is chance.** Another disc world with the same settings did not, nor did the step .1 or the frame made again. Of the six lives with the loop as first built, one turned.

![The disc lives at some ticks](images/sheet_discs.png)

**What the tokens carry** (TD1d's last weights with no weight step, on its disc world from the first tick, where the discs are elsewhere):

| The tokens | The picture, rms | The food found | The food held | The poison held |
|---|---|---|---|---|
| corrected as in its life (η .03) | 21.2 | .995 | .551 | .617 |
| η .01 | 25.7 | .946 | .226 | .227 |
| η .1 | 23.0 | .973 | .446 | .566 |
| no correction | 39.2 | .274 | .005 | .012 |
| η .03, the frame made again: the picture | 22.4 | .985 | .429 | .547 |
| the frame made again itself | 19.4 | 1.000 | .803 | .771 |

Everything comes through the tokens: without correction the same weights paint worse than the scenery. And once a model reads its tokens, the frame made again is right in eight ticks of ten, though these weights never lived with it.

### 5. The true dream

**The court, the first lives** (44 dreams a life, all begun after the freeze, when most windows are already out of step). A dream changes for the last time at a median of dreamed tick 1, 3, 10, 19 for η .001 to .03 and never after tick 34; then it is a still court with a paddle. The paddle is at its true place at the first dreamed tick in .159 to .318 of the dreams and at the fourth in .159 (a picture of another tick: .091).

**The court, dreams begun in step** (the second lives, the last 2,200 ticks before the freeze):

| Life | The paddle held at dreamed tick 1 | 2 | 4 | 8 | 16 | Of the dreams that have it at tick 1: kept for a median of, ticks | The dream's last change, median tick |
|---|---|---|---|---|---|---|---|
| TB1e | .909 | .773 | .682 | .523 | .500 | 9 | 12 |
| TB1dR | .932 | .864 | .727 | .614 | .500 | 16 | 4 |
| TB1dRS | .886 | .795 | .545 | .455 | .409 | 9 | 6 |
| the last real frame, held still | 1.000 | .977 | .773 | .659 | .545 | | |

A picture of another tick holds the paddle in about .114. In that stretch of the world the paddle stands still for long, so a still frame holds it too; the court's dream holds it a little less than a still frame at every tick, and stands still itself within some ticks. Nothing in it moves by itself.

**The disc life that came alive** (TD1d; 44 dreams begun in the last 2,200 ticks of the life):

| Dreamed tick | The dream, rms | The last real frame held still, rms | The scenery, rms | The food held | By the still frame | The poison held | By the still frame |
|---|---|---|---|---|---|---|---|
| 1 | 21.1 | 16.8 | 33.4 | .625 | 1.000 | .602 | 1.000 |
| 2 | 24.2 | 22.2 | 33.4 | .170 | .023 | .341 | .977 |
| 4 | 31.3 | 28.7 | 33.4 | .057 | .045 | .045 | .057 |
| 8 | 38.5 | 36.2 | 33.4 | .023 | .045 | .000 | .034 |
| 16 | 40.0 | 42.0 | 33.4 | .000 | .000 | .023 | .034 |
| 100 | 40.2 | 42.5 | 33.4 | .000 | .011 | .000 | .045 |
| 200 | 40.3 | 42.7 | 33.4 | .023 | .011 | .011 | .034 |

- **It starts in step and is off the world's course within 4 ticks.** Of the 55 food discs held at the first tick, half are lost after 1 tick, the last after 9. It is mostly no better than a still frame, which holds every disc at the first tick and the slow poison discs at the second; only the fast food discs are carried on a little (at tick 2 .170 against .023).
- **It does not stand still and does not empty.** Every dream changes to its last tick (200 different frames of 200). By a scratch count (`scratch/dream_stuff131.py`) about 650 of the world's 824 pixels off the background are still there at every tick from the 4th to the 200th. But the discs lose their shape within about 8 ticks: what moves on is ragged grey and chequered patches.
- **It cannot keep the world for 100 ticks,** nor for 8. The dreams begun after the freeze read the same (.489, .011 of the food held at ticks 1 and 4).

![Two of TD1d's true dreams beside the world](images/dreams_discs.png)

### 6. Rests: they teach the model to let the discs fade

The owner, shown TD1d's dream: "I think the problem is that it's expected to get corrections into tokens and thus it's looses everything without that correction - nothing teaches model to compensate the absense of correction". The check agrees (section 4: no correction, worse than the scenery). The cure tried: TD1d taken up again from its last weights for 20,000 ticks with rests, and without (TD1dC).

| Life | Rests | In a rest | The picture after 0 ticks without correction, rms | 1 | 2 | 4 | 8 | Weights frozen (no rests): the food held |
|---|---|---|---|---|---|---|---|---|
| TD1dC | none | | 21.0 | | | | | .506 |
| TD1dZ1 | p .05, 1 to 8 ticks | .203 | 24.0 | 26.8 | 28.9 | 31.9 | 33.5 | .263 |
| TD1dZ2 | p .1, 1 to 8 ticks | .334 | 25.2 | 28.1 | 30.0 | 32.3 | 33.7 | .268 |
| TD1dZ3 | p .05, 1 to 16 ticks | .323 | 26.9 | 29.4 | 31.1 | 32.9 | 34.1 | .099 |

The true dreams begun in the last 2,200 ticks of these lives:

| Life | The food held at dreamed tick 1 | 2 | 3 | 4 | The poison at tick 1 | 4 | The dream at tick 200, rms |
|---|---|---|---|---|---|---|---|
| TD1dC | .580 | .307 | .170 | .114 | .693 | .125 | 39.3 |
| TD1dZ1 | .250 | .068 | .011 | .034 | .318 | .034 | 36.7 |
| TD1dZ2 | .239 | .148 | .068 | .023 | .341 | .034 | 35.5 |
| TD1dZ3 | .125 | .045 | .011 | .000 | .170 | .011 | 34.8 |

- **With rests the dream holds less at every tick, the first included.** A window without corrections is answered with the scenery: after 8 ticks without correction the picture is the scenery's (33.5 against 33.4), and the long dream's error moves from 39.3 toward it. By the scratch count TD1dZ3's dream keeps about 145 of the 824 pixels off the background from the 16th tick on.
- **The ordinary ticks pay too.** With the weights frozen and no rests the food is held in .263 of the pictures against .506.
- **More life alone helps a little:** TD1dC's dream holds the food at tick 2 in .307 of the dreams, TD1d's in .170.

![A true dream of the lives with and without rests](images/dreams_rests.png)

### 7. Cost

Four court lives together on the RTX 3090 run at 34 ticks a second each (vm-00128's LB1: 37): the gradient at the tokens comes from the update's own pass. The frame made again costs two decoding passes more a tick (27 ticks a second with three lives on that card), four times a tick three passes and six decodings more (19 on the RTX 4090 beside other lives). Three disc lives on the RTX 4090 run at 57 each.

## What it says

1. **Backprop into the input tokens works as a way in for the world,** as the owner asked. In one disc life the tokens alone carry the present: with the weights frozen the dream follows the world for 2,200 ticks as well as in the life, on a stretch of the world the weights never met in that state.
2. **It has to be found, and finding it is slow and chancy.** One disc life of seven turned within 60,000 ticks, at about 38,000. In the court the weights carry a slow thing themselves, and the tokens' part stays the smaller one unless the weights are slowed and the frame is made again.
3. **The step:** in the court the tokens help from η .003 on, and more with a larger step up to .1. The one disc life that turned had .03; .01 and less did not turn, nor did .1.
4. **The true dream does not hold.** The court's stands still within some ticks. The disc life's keeps moving patches for 200 ticks but leaves the world's course within 4 and loses its discs' shape within 8.
5. **Why it does not hold, as I read these lives** (vm-00132 tests it). The model reads the present from tokens that are rewritten at every update: a tick's tokens are corrected 8 times, each time with the error of the newest frame, so the 7 old ticks of a window are a scratchpad for the present and no history. A dream has no such source. Withholding the corrections now and then (rests) does not teach the model to do without them; it teaches it to paint the scenery when they are missing.

**My expectations against the results.** Right: no ball; the court's dream holds for a few ticks and stands still; slow weights alone do worse in the life. Wrong: less delay than with the fast weights (more: 6.6 px behind against 2.3); the frame made again keeps the step with the weights frozen (only with slow weights); the frame made again brings discs into the disc world (TD1dR is the scenery) and the loop as first built at η .03 does not (it is the one life that turned); a second disc world turns too (it did not); η .1 turns sooner or breaks the picture (neither); rests make the dream hold longer (shorter).

**Limits.** One seed an arm. The disc result rests on one life that turned; the other six did not, so it says what can happen, not what does. The lives taken up again start from that one life's weights. The looks with frozen weights use weights that lived by another rule.

## Next

The owner, 2026-11-28, to the rests' result: "we probably want to correct every token only once so model will learn propagate correction back and learn how to predict on non-changing tokes". That is vm-00132 ([`../00132-tokens-corrected-once/README.md`](../00132-tokens-corrected-once/README.md)).

## New code

- `src/vm_cuda.cu`, `cuda_lib.py`: offsets for the tokens' input vectors in a forward or an update pass (`set_uni_delta`, `forward_uni_step(..., delta=)`, `update_rollout(..., delta=, frozen=)`) and the gradient at them (`uni_delta_grads`).
- `online.py`: `token_step`, `free_dream`, `mix_inputs(..., delta=)`.
- `lifetime.py`: `online.tok`, `online.freeze_at`, `online.dreams`, `online.dreams_from`, `online.tok_again`, `online.tok_last` (built, not run), `online.tok_rest`.
- `pred_show.py`: `things --after`, `things --frames post_frames.npz`, `dreams`, `rests`, `dream_sheet`, `dream_video`, `video --labels`.
- `tests/test_learnable_tokens.py` (28).

## Checks

- The whole dev suite: 2,247 passed, 34 skipped.
- Every life's files: 484 checks on the 20 lives' files (`exp_00131/scratch/vm131_check.py`); 3 are not met, all the same one: in TD1b, TD1c and TD1d of seed 2 the picture does not change after the freeze (their dream is one still frame, the scenery).

## Reproduce

```bash
make runs CARD=0 ARMS="TB1a TB1b TB1c TB1d"          # the first court lives
make runs CARD=1 ARMS="TD1a TD1b TD1c"               # the first disc lives
make frozen CARD=0                                   # the look on TB1c's and TB1d's weights
make runs CARD=0 ARMS="TB1dR TB1dS TB1dRS"           # the second lives
make runs CARD=1 ARMS="TB1dR4 TD1dR TD1d TB1e TD1e"
make runs CARD=1 SEEDS=2 ARMS=TD1d
make runs CARD=0 TICKS=20000 ARMS="TD1dC TD1dZ1 TD1dZ2 TD1dZ3"   # TD1d taken up again, with rests
make table; make images; make video
```

Videos (not in the repository): `exp_00131/videos/tokens_court.mp4`, `tokens_discs.mp4` (the world beside each life's picture), `made_again_court.mp4`, `dreams_discs.mp4`, `dreams_rests.mp4`, `dreams_court.mp4` (true dreams beside the world as it went on).
