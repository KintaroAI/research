# Task 00153: A CNN That Only Dreams, Its State Corrected by Backprop (experiment vm-00140)

**Date:** 2026-11-30
**Status:** Complete (2026-11-30), pending tag `exp/vm-00140` (the owner's word of 2026-11-30: "yes lets do this")

## Context

The owner, 2026-11-30: "is it possible to repeat experiment with fast state and normal weights but for CNN? the idea is to train it to predict next frame out of dreams (it's never see real frame) through backprop and changing state - so there is no encoder and decoder - CNN kinda handles both parts".

I read it as vm-00131 and vm-00132 with a CNN in place of the transformer, said so, and the owner: "yes lets do this".

- **vm-00128:** a life that only dreams (every frame the model is given is its own dream; the real frame is only the target). The dream did not come into step with the world.
- **vm-00131:** the input vectors of the dreamed frames' tokens carry an offset that takes a step against the loss's gradient at every tick (`online.tok`), while the weights learn at their usual rate. One disc life of seven came alive.
- **vm-00132:** the offset of one tick only takes a step at an update ("corrected once"). With the weights frozen a food disc is within 2 px in .925 of the pictures; the true dream (no correction) holds a food disc at dreamed tick 4 in .102, .227, .432 and .614 of the dreams at 20k, 40k, 100k and 300k ticks.

The owner's "fast state" is that offset (changed at every tick by backprop), the "normal weights" the weights (learning at the usual rate). New: the model is a CNN. It has no eye and no hand: it takes its own dreamed frames and gives the next frame.

## The model (`dev/dream_cnn.py`; PyTorch, beside the universal model)

- **Input:** the last `window` (8) frames of its own dream, each with its offset. A frame is the picture (1 channel, grey over 255) and `extra` (7) channels that hold nothing but the offset. A new frame's offset is zero.
- **The CNN:** a small U-shaped net (64, 32 and 16 px; circular padding in the disc world, which is a torus) from those `window x (1 + extra)` channels to the chances of every pixel's 32 grey bins in the next frame.
- **The loss:** the universal model's: the cross-entropy against the real frame's two-hot bins. The picture is decoded with `pair` (sharp), as the universal model's dream.
- **A tick:** the net gives its picture of the tick's frame from the window. The real frame arrives and is the target. The loss's gradient goes to the weights (one AdamW step, 3e-4) and to the window's offsets: the offsets of the places named (`at`; by default the newest frame of the window: corrected once, when the frame it is read for arrives) take the step of vm-00131's rule (`tok` x clamp(g / s, ±30), s the gradient's usual size). The picture joins the window as the tick's frame, with no offset.
- **No pixel of a real frame is ever an input.** The world comes in through the two gradient steps only.
- **Options:** `extra 0` (the offset on the picture's pixels alone), `at` (the places corrected; 0: all), `again` (the tick's frame made again from the corrected window, vm-00131's `tok_again`), `tok 0` (no correction: vm-00128's dream), `sees 1` (the window holds the real frames: the same net as a plain next-frame predictor), `freeze_at`, `dreams`, `dreams_from`, `pred_record`, `pred_every` (as `lifetime.py`'s, so that `pred_show.py` reads the life's files).
- **The true dream:** from the window as it is, the net goes on by itself: every new picture joins the window with no offset.
- **For the exam** (`wm_measures.py`): an adapter with the three calls. `observe` is one tick of the life with the weights frozen (the picture, then the correction by the observed frame); `dream` is the true dream.

Not built: memory in the update (a replayed window would need its stored offsets; vm-00132's lives had none either).

## What is run

The disc world (`configs/W1_discs.json`'s world), 60,000 ticks, then 2,200 with the weights frozen; true dreams of 200 ticks every 50 ticks from tick 57,800 on (as vm-00132's lives). Seed 1; the main arm on seed 2 as well.

| Arm | What | Why |
|---|---|---|
| CD | 7 extra channels, the newest place corrected, step .1 | the owner's idea, in the form I proposed |
| CP | no extra channel: the offset on the pixels alone | the idea at its plainest (mine: does the richer state matter?) |
| CN | no correction (`tok 0`) | the floor: a dream nothing corrects (vm-00128) |
| CS | the window holds real frames (`sees 1`) | the ceiling: what this CNN does when it sees (mine) |

Further arms by what the first show (the step, the places, `again`, a longer life), each named here before it is run.

**Added 2026-11-30, after the first four lives were scored and before any of these was run (mine):** CD, CP and CS on seed 2 (in the disc world a seed's lives meet the exam's discs very differently; seed 1 is the kind one), and CD and CS a second time on seed 1 (YCD, YCS: how far two runs of one life of this model differ; the yardsticks so far are the transformer's).

## How it is seen

- **As vm-00132's lives** (`pred_show.py`, the life's own world): the things held in the pictures over the life and with the weights frozen; the true dream by dreamed tick beside the last real frame held still; the course of a dreamed disc.
- **The exam** (`wm_measures.py`, the working set, through the adapter, the weights of 60,000 ticks): next-frame skill, the things held, the drift part (the heading in px a tick), beside vm-00120's OD.

## Readings, set before any life

One run a life: a look.

- **It comes alive:** in the last third of the life a food disc is within 2 px in half of the pictures or more (vm-00132's H7b .840, vm-00131's TD1d .436; a picture of another tick about .01).
- **The state carries the present:** the same with the weights frozen (H7b .925).
- **The true dream goes on:** a food disc held at dreamed tick 4 in .227 of the dreams or more (the transformer at 40k ticks of correction once; the last real frame held still .045).
- **The richer state matters:** CD ahead of CP in all three.
- **Against the ceiling:** how near CD's picture and dream come to CS's, which sees.

**My expectations (written 2026-11-30, before any life):**
- CD comes alive within 60k ticks: I give it three chances in five. A CNN with circular padding fits moving discs better than a transformer on patches, and the transformer's one life of seven needed 38k ticks.
- CP stays the scenery, or far behind CD: a gradient step on pixels can fade a disc out here and in there, no more.
- CN is the scenery.
- CS predicts the next frame of its own discs well (above copy within a few thousand ticks) and its dream holds the food for about 5 ticks, as the other models that see.
- If CD comes alive, its true dream is behind CS's: nothing teaches it to go on without the correction (vm-00131).

## Results (2026-11-30; `00140-dream-cnn/README.md`)

One run a life, CD and CS twice on seed 1; numbers in threes are seed 1's two runs, then seed 2. A look.

- **The idea works while the model lives, on both seeds.** In the last third of the life a food disc is within 2 px in .995, .994 and .998 of CD's pictures; the picture is off by 8.2, 8.2 and 7.5 grey levels a pixel (copy 16.7 and 16.4; the net that sees 6.7, 6.6 and 6.1). Under copy by tick 5,000. With no correction: the scenery.
- **Its true dream goes on:** begun while the weights learn it holds a food disc at dreamed tick 4 in .875, .875 and .943 of the dreams and at tick 8 in .534, .500 and .580; a dream of 200 ticks stays a disc world.
- **Frozen:** With the weights frozen the corrected state still follows the world on both seeds if the correction's step is held at the size the life left it (a replay of the 2,200 frozen ticks: the food within 2 px in .996, .996 and .989 of the pictures); as the lives themselves ran on, with that size still adapting, seed 2 drifted out of step (.294), a flaw of the step rule that an independent reader found.
- **The dream:** what frozen weights cost on seed 2 is the dream: in step, its true dream holds the food at dreamed tick 4 in .226 of the dreams where the learning life has .943, and on the exam, which is sat with the weights frozen, it holds the food for 2 ticks; on seed 1 frozen and learning dream alike, and the exam's food is held for 8 and 9 ticks (its heading off by .252 and .248 px a tick); the poison is held for 7 ticks in all three.
- **The control (CS):** the same CNN shown real frames keeps the exam's discs in place as long as the best model so far: the food held for 9, 10 and 9 ticks and the poison for 11, 10 and 11 (a ruler 10 and 13; the transformer on patches 5 and 4, and 5 and 5), a food disc off its heading by .217, .185 and .156 px a tick (the transformer .391 and .459; the code model with the gradient through its dream, vm-00138: 9 ticks, 9 to 10, .182 to .223), with no loss on dreamed ticks, no memory in its update and 964,896 parameters; its frames are worse than that model's (next-frame skill on the exam .257, .262 and .340 against .582, .583 and .531: it repaints a new disc toward the size of its own); not an equal budget, and which part of the net does it is not shown.
- **The extra channels are not needed by the end of the life** (CP: .993 and .996); early they help, most on seed 2.
- **An independent reading** (one reviewer) found no way for a real pixel into the model, found my first account of seed 2's frozen drift wrong (I had read it as the weights carrying the world) and my praise of the control too broad; the drift was counted again (`exp_00140/scratch/tail140.py`) and the report rewritten.
- **My expectations:** right for CD coming alive (far sooner than I thought), for CN and for CD's dream behind CS's; wrong for CP ("the scenery or far behind") and for CS's dream ("about 5 ticks").
- **Next, for the owner's word:** the step's usual size held when the weights freeze, and a frozen dream that holds on seed 2 (slower weights, `--again`, memory); the court; what makes the net keep a disc in place (no skips, the window, memory); and what the universal model takes from it.


Checks: the numbers the report quotes counted again from the files (74 checks, none failed); `tests/test_dream_cnn.py` (15); the whole dev suite 2,304 passed, 34 skipped.
