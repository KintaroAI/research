# vm-00132: Tokens Corrected Once

**Date:** 2026-11-28
**Status:** Complete (one seed an arm: a look, not a measurement)
**Source:** `exp/vm-00132` (code: `visual-motor-agent/dev/`)
**Outputs:** `~/data/research/visual-motor-agent/exp_00132/`
**Task plan:** [`../tasks/00145-tokens-corrected-once.md`](../tasks/00145-tokens-corrected-once.md)

## Goal

The owner, 2026-11-28: "we probably want to correct every token only once so model will learn propagate correction back and learn how to predict on non-changing tokes - what do you think about it as a next experiment?"

In vm-00131 the input tokens of the last 8 ticks carry an offset that takes a step against the update's gradient at every update. A tick's tokens are so corrected 8 times while the tick is in the window, each time with the error of the newest frame: the 7 old ticks are rewritten every tick to carry the present. In the one disc life whose tokens came to carry the present (TD1d) the true dream, with no correction, left the world's course within 4 ticks. Here a tick's tokens are corrected once and then stay as they are: the window becomes a history. Does the dream still follow the world? Does a dream without correction hold longer?

## Method

vm-00131's dreaming life with learnable tokens (`online.mix = 1`, `online.mix_live = 1`, `online.batch = 1`, `online.tok = η`): the model is given only its own dream of every frame, the real frame is the target of the update, and the world comes in through the error alone, into the weights and into the tokens' offsets. No memory in the update.

**`online.tok_at = [places]`** (new): only the tokens of these places of the window take a step at an update. Place 8 is the newest tick, 7 the tick before it. With one place a tick's tokens are corrected once.

- **Place 8, at its own tick:** the error of frame t reaches the tokens of tick t only through the patches that come after them in the same frame.
- **Place 7, a tick later:** the tokens of tick t − 1 are corrected with the error of frame t, the frame they are read for. The newest tick is then always uncorrected when the next frame is dreamed.

**The lives.** The disc world, seed 1. Each is taken up from another's last weights (`--init`: the weights only; the world starts again at its first tick). They begin from vm-00131's TD1d, because only one disc life of seven came alive from an untrained model there, and TD1d's weights read their tokens already. After its ticks of life each is frozen for 2,200 ticks (the weights take no step, the tokens are still corrected), with true dreams of 200 ticks every 50 ticks in the last 2,200 ticks of the life and after the freeze.

| Life | Taken up from | Ticks | The places that learn | The tokens' step | Rests |
|---|---|---|---|---|---|
| TD1dC (vm-00131) | TD1d | 20,000 | all 8 | .03 | |
| H8a | TD1d | 20,000 | 8 | .03 | |
| H8b | TD1d | 20,000 | 8 | .1 | |
| H7b | TD1d | 20,000 | 7 | .1 | |
| H78b | TD1d | 20,000 | 7 and 8 (twice; mine) | .1 | |
| H7bC | H7b | 20,000 | 7 | .1 | |
| H7bZ1, H7bZ2, H7bZ3 | H7b | 20,000 | 7 | .1 | p .05 of 1 to 8 ticks; p .1 of 1 to 8; p .05 of 1 to 16 |
| H7bL | H7bC | 60,000 | 7 | .1 | |
| H7bX | H7bL | 200,000 | 7 | .1 | |

The first four are the owner's proposal, with the two places and two steps. The others are mine, added as each result came in (the task plan says when, and what I expected before each had a row): rests (`online.tok_rest`, vm-00131: stretches of ticks in which no token takes a step while the weights learn) on a window that is now a history, and more life for the arm that did best. H7b, H7bC, H7bL and H7bX are one life at 20,000, 40,000, 100,000 and 300,000 ticks corrected once.

**A look before the lives** (`make frozen`, `make looks`): TD1d's last weights with no weight step for 2,200 ticks, the tokens corrected at one place only.

**How it is seen:** as in vm-00131. The things in the pictures kept at every 20th tick from tick 1,000 on, and at every tick after the freeze (`pred_show.py things`, `things --after`: found, held within 2 px of the true place); the true dreams by dreamed tick (`dreams`), beside the last real frame held still, read the same way: a thing that stays where it was.

## Readings, set before the results

1. In the life: the picture and the discs, beside TD1dC's.
2. The weights frozen, the tokens still corrected once: does the dream follow?
3. The true dream: a disc held by dreamed tick.

**What I expected** (in the plan, before any life ran): the pictures behind TD1dC's in the life, since one step reaches a token where eight did; place 7 ahead of place 8, twice ahead of both; the true dream keeping more of what it starts with; no dream that keeps a disc for 100 ticks; the risk that a history is of no use to a model that reads no courses from it.

## Results

One seed an arm: a look.

### 1. One correction does better than eight

The pictures kept from tick 1,000 on in the life (951 a life), and all 2,200 ticks after the freeze. A picture of another tick holds a food disc in about .005 and a poison disc in about .024.

| Life | The places | The step | The picture, rms | The food held | The poison held | Weights frozen: the picture | The food held | The poison held |
|---|---|---|---|---|---|---|---|---|
| TD1dC | all 8 | .03 | 21.0 | .538 | .634 | 21.1 | .506 | .602 |
| H8a | 8 | .03 | 19.7 | .783 | .722 | 21.7 | .605 | .588 |
| H8b | 8 | .1 | 19.7 | .786 | .757 | 19.3 | .788 | .753 |
| H7b | 7 | .1 | 18.3 | .840 | .845 | 16.9 | .925 | .901 |
| H78b | 7 and 8 | .1 | 18.7 | .815 | .854 | 18.0 | .880 | .873 |

The scenery is 33.4; copying the last real frame gives 16.8.

- **Every life with one correction is ahead of the life with eight,** in the life and, but for H8a, with the weights frozen.
- **A tick later is the best place.** With the weights frozen H7b holds a disc within 2 px in nine pictures of ten (.925 and .901; TD1dC .506 and .602), and its picture is as good as copying the last real frame (16.9).
- **Twice is between** the two places, not ahead of both.
- **The lives had to learn it.** In the look before them, on TD1d's weights as they were, one correction carries far less than eight:

| The places | The step | The picture, rms | The food held | The poison held |
|---|---|---|---|---|
| all 8 (vm-00131's look) | .03 | 21.2 | .551 | .617 |
| 8 | .03 | 29.5 | .073 | .111 |
| 8 | .1 | 29.4 | .069 | .178 |
| 8 | .3 | 33.3 | .043 | .108 |
| 8 | 1 | 36.7 | .006 | .019 |
| 7 | .03 | 30.3 | .073 | .117 |
| 7 | .1 | 28.7 | .103 | .222 |
| 7 | .3 | 30.5 | .090 | .166 |
| 7 and 8 | .1 | 26.5 | .112 | .354 |

![The lives at some ticks](images/sheet.png)

### 2. The true dream starts in step and still leaves the world's course in a few ticks

The dreams begun in the last 2,200 ticks of the life (44 a life). The floor is the last real frame held still: it holds every disc at the first tick, the slow poison discs at the second, and from then on only what stands or turns back.

| Life | The food held at dreamed tick 1 | 2 | 3 | 4 | 8 | The poison at tick 1 | 2 | 4 | 8 | The dream at tick 4, rms |
|---|---|---|---|---|---|---|---|---|---|---|
| the last real frame, held still | 1.000 | .045 | .034 | .034 | .023 | 1.000 | .943 | .045 | .000 | 28.7 |
| TD1dC | .580 | .307 | .170 | .114 | .034 | .693 | .398 | .125 | .011 | 29.4 |
| H8a | .818 | .307 | .114 | .034 | .011 | .739 | .352 | .068 | .023 | 31.3 |
| H8b | .852 | .307 | .102 | .034 | .000 | .807 | .420 | .068 | .000 | 31.4 |
| H7b | .943 | .568 | .205 | .102 | .011 | .898 | .636 | .148 | .011 | 27.0 |
| H78b | .898 | .432 | .159 | .080 | .034 | .932 | .693 | .091 | .000 | 30.3 |

- **The dream starts far better:** H7b has .943 of the food discs in place at the first tick where TD1dC has .580, and carries the fast food discs on (at tick 2 .568 against a still frame's .045).
- **H7b's dream is the first of this line that beats a still frame as a picture,** at every tick up to 8 (tick 4: 27.0 against 28.7; TD1dC 29.4).
- **At 20,000 ticks it is off the course as soon as before:** a food disc held at tick 4 in .102 of the dreams (TD1dC .114). The long dream goes on moving patches as in vm-00131 (the dream at tick 200: 38.9; the scenery 33.4).

### 3. Rests fail again; more life is what helps

H7b taken up again for 20,000 ticks, with rests and without.

| Life | In a rest | The picture after 0 ticks without correction, rms | 2 | 4 | 8 | Weights frozen (no rests): the picture | The food held | Dream: the food held at tick 1 | 2 | 4 | The poison at tick 4 | The dream at tick 200, rms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| H7bC | | 15.9 | | | | 15.1 | .957 | .955 | .705 | .227 | .330 | 39.9 |
| H7bZ1 | .203 | 18.4 | 25.1 | 30.4 | 33.6 | 17.7 | .880 | .682 | .352 | .080 | .193 | 37.8 |
| H7bZ2 | .334 | 20.0 | 26.6 | 31.1 | 34.0 | 17.7 | .883 | .534 | .273 | .080 | .170 | 36.6 |
| H7bZ3 | .323 | 21.2 | 27.7 | 32.4 | 34.3 | 19.7 | .721 | .523 | .261 | .011 | .068 | 35.2 |

- **With rests the dream is worse at every tick,** as in vm-00131, and the picture after 8 ticks without correction is the scenery's (33.6 against 33.4): with a history in the window the model still learns to let the discs fade when the corrections stop. My reading of vm-00131's rests (no history, so nothing to read a course from) does not hold.
- **The control gained what the rests were meant to give.** H7bC, the same life 20,000 ticks older, holds a food disc at dreamed tick 4 in .227 of the dreams and a poison disc in .330 (H7b: .102 and .148), and its picture with the weights frozen is better than copying the last real frame (15.1 against 16.8).

### 4. The dream's reach grows with the life

One life, corrected once a tick later, read at four ages.

| Life | Ticks corrected once | Weights frozen: the picture, rms | The food held | The poison held | Dream: the food held at tick 2 | 3 | 4 | 6 | The poison at tick 4 | 6 | 8 | 12 | The dream at tick 4, rms | At tick 8 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| the last real frame, held still | | 16.8 | | | .023 | .068 | .045 | .011 | .057 | .011 | .034 | .011 | 28.7 | 36.2 |
| H7b | 20,000 | 16.9 | .925 | .901 | .568 | .205 | .102 | .091 | .148 | .080 | .011 | .011 | 27.0 | 35.1 |
| H7bC | 40,000 | 15.1 | .957 | .962 | .705 | .375 | .227 | .080 | .330 | .091 | .011 | .034 | 24.6 | 33.8 |
| H7bL | 100,000 | 13.7 | .967 | .988 | .841 | .659 | .432 | .091 | .545 | .318 | .170 | .045 | 21.4 | 31.0 |
| H7bX | 300,000 | 12.3 | .982 | .997 | .943 | .795 | .614 | .409 | .841 | .500 | .273 | .114 | 18.8 | 26.6 |

Of the food discs held at a dream's first tick the longest kept is 7, 11, 9 and 46 ticks at the four ages, of the poison discs 6, 7, 23 and 30.

![The discs held by dreamed tick](images/dream_reach.png)

![The picture's error over the lives](images/errors.png)

*TD1dC and five of the lives; each panel is a life of its own length, its last two points the ticks after the freeze.*

- **Every age is ahead of the one before.** At 300,000 ticks the dream holds a food disc at tick 4 in .614 of the dreams and a poison disc in .841, where a still frame holds .023 and .057; at tick 8 in .205 and .273. As a picture it is about 10 grey levels under a still frame at ticks 4 to 8 (18.8 against 28.8, 26.6 against 36.5).
- **Following the world:** with the weights frozen the picture's error is 12.3, well under copying the last real frame (16.8), and a disc is within 2 px in .982 (food) and .997 (poison) of the pictures.
- **The gain slows and has not stopped:** the picture went 16.9, 15.1, 13.7, 12.3.
- **By tick 16 the dream has left the world's course** (.034 and .057 held). The dreams begun after the freeze read alike (a food disc at tick 4 in .750, a poison disc in .761).
- **But the long dream no longer falls apart: it stays a disc world for all 200 ticks.** Its error at tick 200 (41.0) is that of a frame of another time (a still frame: 42.4; the scenery 33.5), and what it shows are discs. By two scratch counts over the 44 dreams (`scratch/dream_shape132.py`; the pixels more than 10 grey levels off the scenery, and the share of them with a background pixel beside them):

| Life | Off the background at dreamed tick 16, px | At tick 200 | At an edge, tick 16 | At tick 200 |
|---|---|---|---|---|
| the world itself | 824 | 825 | .34 | .34 |
| TD1d (vm-00131: corrected 8 times, 60,000 ticks) | 682 | 670 | .51 | .50 |
| H7b (20,000) | 575 | 529 | .43 | .44 |
| H7bL (100,000) | 785 | 681 | .31 | .29 |
| H7bX (300,000) | 780 | 669 | .32 | .32 |

  A round disc has few edge pixels for its area, a ragged patch many. Up to 20,000 ticks a dream's things are ragged patches from about the 8th tick on; from 100,000 ticks on they are as compact as the world's discs to the last tick, and four fifths of the world's stuff is still there at tick 200. So there are two horizons: the world's course, kept for some ticks, and a world at all, kept for the whole dream.
- **For scale** (from vm-00122's README, one seed): the watching transformer that sees its frames and has memory in its update holds a food disc of its own world at dreamed tick 4 in .445, .695 and .781 of the dreams at 20,000, 40,000 and 60,000 ticks, and at tick 8 in .070, .258 and .266. This life at 300,000 ticks is about where that one is at 30,000.

![True dreams of TD1dC, H7b and H7bC beside the world](images/dreams.png)

![Two true dreams of H7bX beside the world](images/dreams_long.png)

## What it says

1. **A token corrected once carries the present better than a token rewritten at every update,** once the weights have learnt to read it: nine pictures of ten in step with the weights frozen after 20,000 ticks, and more with age.
2. **The place matters:** the tokens of the tick before the newest, corrected with the error of the frame they are read for, do best.
3. **The window is then a history, and the model comes to read courses from it.** The picture falls under copying the last real frame, and the true dream carries discs on along their course for some ticks, further the longer the life: a model that has never been given a pixel, with no memory in its update, has a short dream of its world, at 300,000 ticks about as long as a seeing model's at 30,000.
4. **Rests do not teach the dream.** Twice now, with and without a history in the window, withholding corrections taught the model to fade its discs. What lengthens the dream is a better following for longer.
5. **No dream keeps the world's course for 100 ticks, but the old lives' dreams keep a world for 200.** The reach along the true course is some ticks and growing. Beyond it the dream of a life of 100,000 ticks or more does not collapse: it goes on as a disc world of its own, with round discs that move.

**My expectations against the results.** Wrong: the pictures behind TD1dC's (they are ahead in every arm); twice ahead of both places (between); the dream keeping a larger share of what it starts with at 20,000 ticks (it starts with far more and is at TD1dC's level by tick 4); rests on a history making the dream hold longer (shorter). Right: place 7 ahead of place 8; no dream that keeps a disc for 100 ticks; H7bL's reach (a disc at tick 4 in a third to a half of the dreams: .432 and .545); H7bX's picture (near 12.5: 12.3), its food at tick 4 (six to seven dreams of ten: .614) and no disc kept for 50 ticks (the longest: 46); its poison at tick 4 is above what I had (.841), its discs at tick 8 a little under (about three of ten: .205 and .273).

**Limits.** One seed an arm, one disc world, and every life descends from the one disc life of vm-00131 that came alive: this says what a life can reach once its tokens are read, not how often a life gets there. The court was not run. The dreams are read on the life's own discs. Whether the long dream's discs move as discs do (speeds, bounces) was not measured: `wm_measures.py` has the tools (the course part, the valid frames) and takes a model through three calls; an adapter for a life with tokens is not written.

## Next (for the owner's word)

- **From an untrained model:** does a life with one correction a token come alive more often, or sooner, than vm-00131's one in seven?
- **The court:** the same from TB1dRS's weights (vm-00131: slow weights and the frame made again), where the tokens carry the paddle.
- **Memory in the update:** stored chunks have no offsets today. With tokens that stay as they are, a chunk's corrected tokens could be stored with it; vm-00129 found that memory in the update is what teaches a model to see.
- **The frame made again** (vm-00131's `online.tok_again`) with one correction: the correction in the picture itself, so that a dream needs no offsets at all.

## New code

- `online.py`: `token_step(..., steps=)`.
- `lifetime.py`: `online.tok_at`.
- `pred_show.py`: `dream_curves`, `looks`; `dreams` with the still frame's floor.
- `tests/test_learnable_tokens.py`: the cases of task 00145 (28 in the file).

## Checks

- The whole dev suite: 2,247 passed, 34 skipped.
- Every life's files: 153 checks on the 10 lives' files (`exp_00132/scratch/vm132_check.py`), none failed.

## Reproduce

```bash
make frozen CARD=0; make looks                           # the look before the lives
make runs CARD=1                                         # H8a, H8b, H7b, H78b
make runs CARD=1 ARMS="H7bC H7bZ1 H7bZ2 H7bZ3"           # H7b taken up again, with rests
make runs CARD=1 TICKS=60000 ARMS=H7bL
make runs CARD=1 TICKS=200000 ARMS=H7bX
make table; make images; make video
```

Videos (not in the repository): `exp_00132/videos/once.mp4` (the world beside each life's picture), `once_dreams.mp4` (true dreams of TD1dC, H7b and H7bC beside the world as it went on), `long_dreams.mp4` (eight dreams of H7bX, 60 ticks each) and `whole_dreams.mp4` (three of its dreams, all 200 ticks).
