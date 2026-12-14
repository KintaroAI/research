# Task 00167: An Eye That Moves by a Script: Moves as an Input, Still Without Decisions

**Date:** 2026-12-13
**Status:** Proposed. Not started: it needs the owner's word. Written while vm-00153's lives ran, as I said I would ("After it comes moves as an input without decisions (an eye that moves by a script). That one needs a design, so I would write its plan while the variety lives run").

## Context

The owner's standing decision is watching first: no moves and no decisions of the model's own for now. In every watched world so far the move does nothing, so no model of the watching line has had a reason to learn what a move does. When the acting line was stopped, its blocker was that the model barely knew what a move does (vm-00116, vm-00114's lookahead at 9 ticks).

There is a step between watching and acting that keeps the owner's decision: **the world is seen through an eye that moves by a script, and the model is told each move.** It decides nothing. But the next frame now depends on a move, the dream can be asked "what if the eye goes left", and the measures of the acting line (a dream given its moves) get a world model that has been taught moves from its first tick.

It also gives the cleanest test we can build of "does the model know what a move does": the same past with two different moves has two different true next frames, both computable exactly.

## The world

The watched disc world with variety (`env.renew`, vm-00153) and a new option `env.eye = 1`:

- The eye has a place on the torus. A move is (dx, dy) in −1 .. 1, and moves the eye by 2 px a tick at most. The frame is the world drawn from the eye: every disc and dot is drawn at its place less the eye's. The poison's checker stays the view's, as now.
- **Stage 1: the view is the whole world** (64 x 64 on the 64 px torus). A move shifts the whole picture; nothing is ever out of sight. The discs go on by themselves, as now.
- **Stage 2 (after stage 1, on the owner's word): the world is larger than the view** (a 128 px torus, a 64 px view). Things leave and come back; whether a disc is still there when the eye returns is a question of memory (vm-00152's carried state is the model for it).
- The world obeys the move it is given. The script is not in the world but in the life (and in the exam's recording), so that the same world serves a model that decides, later.

**The script:** the move is held for 4 to 16 ticks (uniform), then drawn anew: with chance 1/4 the eye rests (0, 0), else a uniform heading and a speed uniform in .5 to 2 px a tick. Drawn from the seed alone.

## The models are told the move

- **The universal model:** nothing new in the model. Its move token of a tick carries the script's move in place of the null move (`online.watch = 2`: "the moves are a script's"); it predicts that token as every other.
- **The CNN on 8 frames** (`dream_cnn.py --moves 1`): two more input planes a frame, constant over the picture, holding the move made on seeing that frame.

## Lives

`configs/W1_discs.json`, 60,000 ticks, seeds 1 and 2, one run each, both models:

| Arm | The eye | The model is told the moves |
|---|---|---|
| E0 | still (vm-00153's lives with variety, at hand) | — |
| EM | moves by the script | yes |
| EN | moves by the script | no (the null move every tick) |

EN is the control: the same pictures without being told. What EM has over EN is what being told gives. 8 new lives.

## The measures

The exam is recorded with the script's moves (`Exam` keeps them; `observe(frame, body, move)` is given each; a dream is given moves through `dream(H, moves)`, which the contract of `wm_measures` already has).

1. **Matched pairs: the same past, two moves.** At a start the model has seen 64 ticks. Then the eye makes move A for n ticks in one stretch and the opposite move in the other (n = 1, 4, 8; the discs go on the same in both, so both true futures are drawn exactly). The model dreams n ticks given each stretch's moves.
   - **The side:** is the dreamed frame nearer its own stretch's true frame than the other's? A model that ignores the move paints the same picture for both and reads .5 exactly: the test's zero, and EN must read it.
   - **The place:** the discs held within 2 px (the project's reader and the centre rule).
2. **The standard dream, told and not told:** 32 dreamed ticks given the true moves, and given null moves. The second is what a dream loses when it does not know where the eye goes.
3. **The next frame** against copying the last frame and against the last frame shifted by the move (a yardstick without a net that knows the move and nothing else).

## Readings (to be fixed in full before any life)

- EM "knows what a move does" if the side at n = 1 is .90 or more on both seeds, and "carries it through a dream" if it is .90 or more at n = 8 with the discs held as often as in the still world's dream less .05.
- EN must read .5 exactly on the side. If it does not, the test is wrong.
- Being told is worth what EM has over EN on the next frame and on the dream (a difference counts at .03 on both seeds).

## What I expect, and what could make this a small result

A shift of the whole picture is easy: the side at n = 1 may read 1.000 in both models within a few thousand ticks. Then stage 1 is a check that the plumbing is right and the reading is the dream over 8 to 32 moves, where a small error a tick adds up (vm-00141's drift). The harder and more useful half is stage 2, where a move brings things into sight and takes them out.

## Open choices for the owner

1. Stage 1 alone first (my recommendation: one new thing at a time), or both stages in one experiment.
2. Both models, or the universal model alone (the move token is its own; the CNN needs a new input).
3. Whether the script's moves should look like an agent's (held for stretches, as above) or be drawn anew every tick.

## Deliverables (when started)

`env.eye` in `world/watch_world.py`; the script and the exam's recorded moves in `wm_measures.py`; `online.watch = 2` in `lifetime.py`; `dream_cnn.py --moves`; the matched pairs for moves in `twins.py`; tests; `00154-.../`; the usual two readings, the report and a video (the same dream with two different moves side by side).
