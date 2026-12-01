# Task 00154: A Slower World (experiment vm-00141)

**Date:** 2026-11-30
**Status:** Complete, tagged `exp/vm-00141` (2026-11-30, tagged 2026-12-01; seed 1, one run a life: a look; the report: `../00141-slow-world/README.md`)

## Context

The owner, 2026-11-30: "we need a model to predict 100 ticks ahead, but we need to adjust it to time - where each tick takes around 1 or 2 ms. which means moving stuff in our worlds should move much slower ... (aligned with real time as if person played game in realtime)"; and: "neuron fire resolution is about 1ms+1ms to cool off ... for brain to understand the picture in front of eyes it takes 100ms or around 100 ticks of neurons ... we can assume that in our virtual reality - 1 tick is around 1ms and adjust movements of objects accordingly - but I agree with your points that it will be almost still at that point and maybe slowing down a bit will allow us to estimate how model will adjust".

It need not run in real time now: it is virtual time. Today the food disc moves 1.5 px a tick and the poison .75. A thing a person can follow crosses the 64 px frame in about a second: at 1 ms a tick that is about .06 px a tick, 25 times slower.

I had said what I expect of a much slower world: a dream rolled a tick at a time has nowhere to keep how far a disc is between two pixels; a window of 8 ticks shows almost no motion; a life has fewer events. I proposed a dial instead of a jump, and to judge at equal distance travelled. The owner: "yes please".

The worlds and the models share one clock (checked on the owner's question: one loop iteration is one world step, one model step and one learning step; the world waits for the model).

## What is built

- **`env.slow = s`** (the disc world, `world/watch_world.py`): every speed, the discs' and the dots', divided by s. The same world, in which a tick is s times less time. Until a disc meets another, the slowed world at its tick 4 k is where the world not slowed is at tick k.
- **An exam that counts in distance** (`wm_measures.py`): `Exam(fine=s)` steps the slowed world s times between two recorded ticks and keeps every world tick beside them; `Fine(model, s)` shows the model every world tick (the last 64 x s of them), lets it dream H x s world ticks and hands the measures every s-th dreamed frame. So every measure (the things held, the heading in px a tick, the pace, the ruler through the last two recorded frames) counts in ticks of the world not slowed and can be set beside the numbers we have. `score` does this by itself for a life whose world has `env.slow`.
- **`dream_cnn.py`:** `--set env.slow=4` (a setting of the config's world), `score --horizon`, and `--stride k` (mine; with `--sees 1`): the window's 8 frames are k ticks apart, so that the net is shown the same stretch of world time as before; it still gives the next tick's frame and a dream still goes on tick by tick.

## What is run

The disc world slowed 4 and 16 times, seed 1, 60,000 ticks a life (the same number of ticks as the lives not slowed, so 4 and 16 times less world time: fewer meetings of discs; see the readings).

| Life | Model | World | Why |
|---|---|---|---|
| OD4, OD16 | the transformer on patches (`configs/W1_discs.json`) | slowed 4, 16 | the universal model's watching form |
| CS4, CS16 | the CNN that sees (vm-00140's CS) | slowed 4, 16 | the model that keeps a dreamed disc in place best so far |
| CS4w, CS16w | the same CNN, its window spread (`--stride 4`, `16`) | slowed 4, 16 | mine: the plainest remedy for "8 ticks show no motion" |

Beside them the lives not slowed: vm-00120's OD and vm-00140's CS.

Scored on the working set of the slowed world and on each life's own world (64 starts), 16 dreamed ticks of the world not slowed (64 and 256 world ticks), the parts regular, course and drift.

If the slowed lives are short of meetings, the next lives are the same at equal world time (240,000 and 960,000 ticks): named here, not run.

**Added 2026-11-30 on the owner's word, after the CNN lives were scored** ("lets for 4x slower world add 4x longer window to compare it with 1x speed"): the world slowed 4 times with a window of 32 consecutive ticks, which covers the same stretch of world time as 8 ticks of the world not slowed and gives the net every frame of it. CS4L (the CNN that sees, `--window 32`) and OD4L (the transformer, `model.ctx = 32`; mine: the owner's words did not name the model, and the transformer is the universal model's form). 60,000 ticks, seed 1.

## Readings, set before any life

One run a life: a look.

- **No harm:** at equal distance the food is held as long as in the world not slowed (the CNN 9 to 10 ticks, the transformer 5; a ruler 10) and is as near its heading (the CNN about .2 px a tick, the transformer .39).
- **The dream stands:** a food disc on its course goes less than half of its true way (the pace under .5).
- **The spread window mends it:** CS4w and CS16w near the CNN not slowed (the food held for 8 ticks or more).
- **Caveat set beforehand:** a slowed life of 60,000 ticks has seen 4 or 16 times less of the world. A loss can be the slowness or the shorter experience; the lives at equal world time would separate them.

**My expectations (written 2026-11-30, before any life):**
- OD4: clearly worse (the food held for about 3 ticks, the pace under .7). OD16: the dream nearly stands (the pace under .3).
- CS4: holds most of it (the food held for 7 ticks or more): 8 frames still span 3 px of the food's way, and the net's grid sees a disc's rim flip pixel by pixel. CS16: breaks (the pace under .5): 8 frames span .75 px.
- CS16w: better than CS16 by far, and worse than the CNN not slowed: 16 one-tick steps for every old tick is 16 chances to drift.
- In every slowed life the next frame is no better than copy by much: almost nothing changes from one tick to the next.

## Added on the way (2026-11-30)

- **The soft dream** (mine; `dream_cnn.py score --decode mean`): the same weights with every dreamed pixel fed back as its expected value, not rounded. A test of whether the rounding is what makes a slow dream stand.
- **As much world time** (mine): vm-00140's CS scored at 10,000 and 20,000 ticks of its own life, beside the lives slowed 4 times (15,000 ticks of world time at their end).
- **The slowed lives by their ticks** (mine): each slowed life's own checkpoints at 20,000 and 40,000 ticks.
- **What is in a window** (mine; counts without a model, on straight flights): a ruler through the first and the last frame of a window, carried on in one go; and, after an independent reading showed that a dream cannot do that, the same ruler rolled a tick at a time on its own sharp frames.
- **A smaller transformer** (the owner: "does it makes sense to make transformer smaller to speed things up?"): seven timing runs of 300 to 400 ticks.
- **A guard** (after the independent reading): the tools that read an exam tick by tick refuse a slowed world (`wm_measures.not_slowed`).

## What came of it

See the report. In short: at 60,000 ticks a slowed life's dream holds a disc for far fewer ticks of the world not slowed (the CNN's food 9, 4 and 1 ticks at the three speeds; the transformer's 5, 2 and 1), because a rolled tick loses as much as before while the disc's step is 4 and 16 times smaller. A window over the same world time does not mend the CNN's food and helps its slower disc; it brings back a part of the transformer's food, with four times the learning an update. What limits the dream differs with the speed: slowed 4 times a ruler rolled on 8 sharp frames still holds the food where the dreams lose it; slowed 16 times it stalls as the lives do. The slowed lives were still changing when they ended (the pace rising, the heading not), so where a slowed life levels off is not known; at as much world time the CNN slowed 4 times is behind the CNN not slowed.

Of my expectations: right for OD4, OD16 and CS16, wrong for CS4 and for the spread window. Of what I had told the owner to expect, "nowhere to keep how far a disc is between two pixels" holds slowed 16 times, and "a window of 8 ticks shows almost no motion" is wrong. My first reading of the count in one go ("the window is not where the motion is lost"), which I had sent the owner, was too wide; an independent reader found that.

This plan was not committed before the lives ran: that its readings and expectations were written first rests on my word.

Next, for the owner's word: a second run and a life of as much world time slowed 4 times (240,000 ticks); a dream that keeps a part of a pixel (the frame fed back soft with a loss on dreamed ticks; the code model in the slowed world; the owner's movement vectors); a dream that does not roll a slow thing a tick at a time.
