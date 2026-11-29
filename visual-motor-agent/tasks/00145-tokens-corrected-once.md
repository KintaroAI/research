# Task 00145: Tokens Corrected Once (experiment vm-00132)

**Date:** 2026-11-28
**Status:** Complete (2026-11-28), pending tag `exp/vm-00132` (the owner's word of 2026-11-28): one correction a token does better than eight (with the weights frozen a disc within 2 px in nine pictures of ten), and the true dream begins to carry the discs on, further the longer the life; rests fail again; no dream keeps a disc for 100 ticks. One seed an arm: a look.

## Context

vm-00131 gave the input tokens of the last 8 ticks an offset that takes a step against the update's gradient at every update. In one disc life (TD1d) the tokens came to carry the present: with the weights frozen and the tokens still corrected the dream follows the world (a food disc held within 2 px in .525 of the pictures). Its true dream, with no correction, is off the world's course within 4 ticks and its discs lose their shape within about 8.

The owner's diagnosis: "it's expected to get corrections into tokens and thus it's looses everything without that correction - nothing teaches model to compensate the absense of correction". The first cure tried, rests (stretches of ticks without correction while the weights learn), made the dream worse at every tick: the model learns to let the discs fade when the corrections stop.

Why that may be (mine): a tick's tokens are corrected 8 times, at every update while it is in the window, each time with the error of the newest frame. So the 7 old ticks are no history: they are rewritten every tick to carry the present. When the corrections stop there is nothing in the window to read a disc's course from.

The owner, 2026-11-28: "we probably want to correct every token only once so model will learn propagate correction back and learn how to predict on non-changing tokes - what do you think about it as a next experiment?"

## What is new

**`online.tok_at = [places]`**: only the tokens of these places of the window take a step at an update (8: the newest tick, 7: the tick before it, ..., 1: the oldest; none named: all, as vm-00131). With one place a tick's tokens are corrected once and then stay as they are while the window slides: the window becomes a history of once-corrected ticks.

Which error corrects a token is a choice, so both are run:

- **Place 8, at its own tick.** The error of frame t reaches the tokens of tick t only through the patches that come after them in the same frame (a patch token feeds the predictions of the later patches of its tick).
- **Place 7, a tick later.** The tokens of tick t − 1 are corrected with the error of frame t, the frame they are read for: the direct signal. The newest tick is then always uncorrected when the next frame is dreamed.

The usual size of the gradient (the step's scale) is taken over the learning places only.

## What is run

The disc world, seed 1. Every life is TD1d's taken up again from its last weights (`--init`, the weights only; the world from its first tick), as vm-00131's control TD1dC was: 20,000 ticks, then 2,200 with the weights frozen, free dreams of 200 ticks every 50 ticks in the last 2,200 ticks of the life and after the freeze. From its last weights because only one disc life of six came alive in 60,000 ticks from an untrained model (vm-00131), and these weights read their tokens already.

| Arm | Places | The tokens' step |
|---|---|---|
| H8a | 8 (its own tick) | .03 |
| H8b | 8 | .1 |
| H7b | 7 (a tick later) | .1 |
| H78b | 7 and 8 (twice; mine) | .1 |

**Beside them, from vm-00131's files:** TD1dC (all 8 places, step .03: the same life without the change) and TD1d.

**A look before the lives** (TD1d's last weights with no weight step, 2,200 ticks, read from tick 200 on): corrected at all places the picture's error is 21.2 and a food disc is held in .551 of the pictures; at place 8 only 29.5 (.03), 29.4 (.1), 33.3 (.3), 36.7 (1) with the food held in .073, .069, .043, .006; at place 7 only 30.3, 28.7, 30.5 (.03, .1, .3) and .073, .103, .090; at 7 and 8 with .1 26.5 and .112. The scenery is 33.4, no correction at all 39.2. So one correction carries far less on weights that lived with eight, .1 is the best step for both places, and the lives have to learn the rest.

## Readings, set before the results

One seed an arm: a look.

1. **In the life:** the picture's error and the discs in the kept pictures, beside TD1dC's.
2. **The weights frozen, the tokens still corrected** (once each): does the dream follow?
3. **The true dream** (the question): a disc held by dreamed tick, and of the dreams that have it at the first tick, how many ticks they keep it; the dream's error beside the scenery's; when the dream stops changing.

**What I expect** (written before any life ran):

- **The pictures are behind TD1dC's in the life.** One step reaches a token where eight did; the look starts at 29 against 21. I expect the lives to win back a part in 20,000 ticks, not all.
- **Place 7 ahead of place 8 in the pictures** (it has the direct signal), twice ahead of both.
- **The true dream keeps more of what it starts with.** With old tokens that no longer change, a window without new corrections is close to what the model lives with. Of the dreams that hold a disc at the first tick I expect a larger share to hold it at tick 4 than TD1dC's (food .114 of .580, poison .125 of .693), and the dream's first ticks not to fall below a still frame.
- **No dream keeps a disc for 100 ticks.**
- **The risk:** a history is only of use to a model that reads courses from it, and no life without memory in the update has learnt that yet. If these do not, the once-corrected window is a poorer scratchpad and nothing else.

## The second lives: rests on a history (added 2026-11-28, when the first were read; mine)

**What the first lives showed.** One correction does better than eight everywhere in the life: with the weights frozen H7b's picture is as good as copying the last real frame (16.9) and holds a disc within 2 px in nine pictures of ten (TD1dC: five to six). Its true dream starts in step (.943 of the food discs held at the first tick) and beats a still frame up to tick 8, but it leaves the world's course as fast as before (a food disc held at tick 4 in .102 of the dreams).

So correcting once mended the following and not the dreaming. In vm-00131 rests (stretches of ticks in which no token takes a step, while the weights learn) made the dream worse: the model learnt to let the discs fade. My reading there was that the window held no history to read a course from. Now it does. In a rest the ticks that pass place 7 are never corrected, so the window fills with uncorrected dreamed ticks behind a history of corrected ones: the free dream's situation, with the real frames for a teacher.

| Arm | What it is |
|---|---|
| H7bC | H7b taken up again from its own last weights for 20,000 more ticks: the control |
| H7bZ1, H7bZ2, H7bZ3 | the same with rests: p .05 of 1 to 8 ticks, p .1 of 1 to 8 ticks, p .05 of 1 to 16 ticks |

**What I expect** (written before any of them had a row): with rests the dream holds a disc longer than H7bC's: at dreamed tick 4 in a quarter of the dreams or more (H7b: .102 food, .148 poison), and the dream's error stays under a still frame's for longer. The ordinary ticks pay a little. If instead the discs fade toward the scenery as in vm-00131, the window is not read as a history and my reading of vm-00131's rests was wrong.

## A longer life (added 2026-11-28, when the second lives were read; mine)

The rests made the dream worse again. What made it better was more life: H7bC, the control, 40,000 ticks corrected once, holds a food disc at dreamed tick 4 in .227 of the dreams (H7b at 20,000: .102) and its picture is better than copying the last real frame (15.1 against 16.9 with the weights frozen).

**H7bL:** H7bC taken up again from its last weights for 60,000 more ticks (100,000 corrected once in all), then frozen and dreaming as the others.

**What I expect** (written before it had a row): the same direction at a slower pace: the picture a little under 15, a disc held at dreamed tick 4 in a third to a half of the dreams, and no dream that keeps a disc for tens of ticks.

**H7bX** (added when H7bL was read): H7bL taken up again for 200,000 more ticks (300,000 corrected once in all). H7bL's dream holds a food disc at tick 4 in .432 of the dreams and a poison disc in .545, twice H7bC's shares, and its picture's error is 13.7 with the weights frozen. **What I expect** (before it had a row): slower gains: a disc held at tick 4 in six to seven dreams of ten and at tick 8 in about three, the picture near 12.5; still no dream that keeps a disc for 50 ticks.

## Results (2026-11-28)

Ten lives (four of 20k ticks from TD1d's weights; H7b taken up again four times for 20k, then once for 60k and once for 200k) and 8 looks with frozen weights; one seed an arm, a look. The README has the tables and the pictures.

- **1. In the life.** Every life with one correction is ahead of the life with eight: the picture 19.7, 19.7, 18.3, 18.7 (H8a, H8b, H7b, H78b) against TD1dC's 21.0, a food disc held in .783, .786, .840, .815 of the pictures against .538.
- **2. The weights frozen.** H7b holds a food disc in .925 of the pictures and a poison disc in .901 (TD1dC .506, .602), with the picture at copy's level (16.9).
- **3. The true dream.** It starts far better (.943 of the food discs in place at the first tick against .580) and beats a still frame as a picture up to tick 8; at 20k ticks a food disc is still held at tick 4 in only .102 of the dreams.
- **Rests on a history** (mine): worse at every tick again (.080 at tick 4 against the control's .227).
- **More life** (mine): a food disc held at dreamed tick 4 in .227, .432, .614 of the dreams at 40k, 100k, 300k ticks and a poison disc in .330, .545, .841; the picture with the weights frozen 15.1, 13.7, 12.3.
- **The long dream:** from 100k ticks on it stays a disc world for all 200 ticks (a scratch count of the things' shape); the world's course is lost by about tick 16.
- **My expectations:** wrong for the pictures (ahead of TD1dC, not behind), for twice (between the places), for what the dream keeps at 20k ticks and for the rests; right for place 7 ahead of place 8, for no dream that keeps the course for 100 ticks and for H7bL's and H7bX's reach.

## Verification

- With `online.tok_at`: at an update only the named places' offsets change; a tick's offset changes at the updates in which it stands at a named place and at no other; the usual size is the learning places'.
- The whole dev suite; every life's files.
- Done: the cases of this task in `tests/test_learnable_tokens.py` (28 in the file), the whole dev suite 2,247 passed, 34 skipped; 153 checks on the 10 lives' files (`exp_00132/scratch/vm132_check.py`), none failed.
