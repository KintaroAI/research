# vm-00133: The Correction Predicted

**Date:** 2026-11-29
**Status:** Complete (no new life: a look on the weights of one life at three ages)
**Source:** `exp/vm-00133` (code: `visual-motor-agent/dev/`)
**Outputs:** `~/data/research/visual-motor-agent/exp_00133/`
**Task plan:** [`../tasks/00146-predicted-corrections.md`](../tasks/00146-predicted-corrections.md)

## Goal

vm-00132's life is never given a frame; its input tokens are corrected once by the error's gradient, a tick later. It follows the disc world, and its true dream (no learning, no correction) carries the discs on for some ticks. Asked how DreamerV3 dreams, I said it does not teach its dream by withholding the frame: it trains the frame-free guess of the state toward the frame-corrected state. The owner, 2026-11-28: "do you want to try this idea (pulling uncorrected tokens towards their corrected version)?"

In our model the dream of a frame is already trained on the real frame's pixels, which Dreamer's guess cannot be. So a pull toward the corrected tokens adds something only if a part of the correction can be known before the real frame arrives. This experiment asks that first, on weights that exist: **is the correction predictable, and does a true dream that gives itself the predicted correction hold longer?**

## Method

**The weights:** the last weights of vm-00132's H7b, H7bL and H7bX, one life at 20,000, 100,000 and 300,000 ticks corrected once (`online.tok_at = [7]`, step .1), here P7, PL and PX. Each runs on with no weight step (`ppo.lr = 0`) on its disc world from the first tick for 6,200 ticks, the tokens corrected as it lived.

**What is kept** (`online.tok_dump`, new): for every tick the frame the model was given (its own dream) and the offsets the tick's tokens left the window with.

**The predictor** (`tok_predict.py`, new). For a tick τ the features of a token are its own values in the model's dreamed frames of ticks τ − 1, τ and τ + 1, passed through the model's input weights: nothing of the world is in them, and all three are there in a true dream at the moment the tick would be corrected in the life. A linear map to the token's offset, one for the patches and one for each level of summaries, a bias a slot; ridge regression on 4,000 ticks, judged on the 2,098 after them.

**The dreams** (`online.free_dream(predict=)`, new): from 88 windows of the judged ticks, a true dream of 60 ticks as the life makes it, and the same dream in which every new tick is given its predicted offsets once the next frame has been dreamed. The plain dream's first frame is the life's own next dream in 88, 88 and 88 of the 88 windows, so the windows are the life's.

**The course** (`pred_show.py course`, new): `wm_measures.course_part` on true dreams. Of the discs that keep the course they had in the last two real frames: the way gone as a share of the true way, and how far behind.

## What I expected

Written in the plan before any of it ran: a quarter to a half of the correction's variance predictable for the 100,000-tick life and less for the 300,000-tick one; a dream with predicted corrections that keeps its pace better and holds a disc longer at ticks 4 to 8 by some tenths; no dream of tens of ticks; the risk that a linear map is too poor a predictor.

## Results

### 1. The true dream's discs are too slow, less so the older the life

The dreams vm-00132's lives made in their last 2,200 ticks (44 a life).

| Life | Ticks corrected once | The food: the way gone at dreamed tick 1 | 2 | 4 | 8 | Behind at tick 4, px | The poison: the way gone at tick 1 | 4 | 8 | Behind at tick 4, px |
|---|---|---|---|---|---|---|---|---|---|---|
| H7b | 20,000 | .60 | .53 | .40 | .50 | 3.6 | .19 | .08 | .63 | 2.8 |
| H7bL | 100,000 | .80 | .80 | .75 | .72 | 1.5 | .68 | .64 | .48 | 1.1 |
| H7bX | 300,000 | .95 | .90 | .89 | .87 | 0.6 | .84 | .72 | .67 | 0.8 |

1 keeps the true speed, 0 stands still. The dream does not lose its discs at random: it lags. A food disc is more than half a px behind at tick 4 in .920, .789 and .484 of the cases at the three ages and ahead in .000, .053 and .081. The first dreamed tick is the life's own picture of the next frame, so the lag is in that picture already: in the life the correction brings the missing way at every tick.

### 2. The correction is not predictable from the model's own dreams

| Weights | The offsets, rms | Explained by a constant offset a slot | By the linear predictor | The predicted offsets' cosine with the real ones |
|---|---|---|---|---|
| P7 (20,000 ticks) | .0989 | .008 | .018 | .125 |
| PL (100,000) | .0986 | .007 | .012 | .104 |
| PX (300,000) | .0998 | −.005 | −.003 | .046 |

Shares of the offsets' variance on the ticks the fit has not seen. At most two parts in a hundred, and nothing at 300,000 ticks. A scratch check with a stronger predictor (`scratch/mlp133.py`: the same features with the 8 neighbouring patches' of the newest dream, two hidden layers of 512, the patch tokens): .040 for P7 and none for PX. What can be predicted shrinks with the life, as it should if the model takes in what is predictable.

### 3. A dream that gives itself the predicted correction is the same dream

| Weights | The dream | The food held at dreamed tick 2 | 4 | 8 | The poison at tick 4 | 8 | The food's way gone at tick 4 | The dream at tick 4, rms |
|---|---|---|---|---|---|---|---|---|
| P7 | plain | .523 | .091 | .023 | .205 | .051 | .33 | 28.1 |
| P7 | with the predicted correction | .523 | .091 | .006 | .193 | .040 | .32 | 27.4 |
| PL | plain | .801 | .358 | .080 | .381 | .091 | .70 | 22.4 |
| PL | with the predicted correction | .818 | .324 | .091 | .472 | .119 | .71 | 22.2 |
| PX | plain | .898 | .619 | .159 | .722 | .267 | .94 | 19.5 |
| PX | with the predicted correction | .898 | .631 | .182 | .761 | .318 | .94 | 19.3 |

![The discs held by dreamed tick, plain and with the predicted correction](images/dream_reach.png)

88 dreams a row, so a share moves by about .05 by chance. The pace on the course is unchanged, the food is held as before, the poison a little more often at ticks 4 and 8 in the two older lives, and the picture is a few tenths of a grey level nearer. Nothing that matters.

## What it says

1. **The correction is news.** What the gradient writes into a tick's tokens is what the model could not know before the real frame came: at most a few parts in a hundred of it can be had from the model's own dreams, and less the longer the life. My premise, that part of every correction is the same "move things on by one tick", was wrong.
2. **So there is nothing for the pull to learn in this model,** and step two (a loss in the C++/CUDA model that pulls what the dream gives as tokens toward the corrected tokens) is not built. Dreamer needs that loss because its guess cannot be trained on the truth; ours is.
3. **Why the dream falls short is now measured:** its discs go too slowly, because the model's own next picture is behind, and in the life the correction makes up the way with news at every tick. More life shrinks the lag (.40, .75, .89 of the food's way at tick 4).
4. **What is lost in a dream is the state the offsets carried.** A dream passes on pixels; the offsets of the life are 128 numbers a token that no pixel holds. A model whose state is itself a set of abstract numbers that the dream carries forward (the owner's next idea: a frame's code from a CNN, a transformer on the codes) is the place where a guess trained toward the corrected state has something to learn.

**My expectations against the results.** Wrong: a quarter to a half of the correction predictable (.012 for PL); some tenths more of the discs held (none). Right: no dream of tens of ticks; the risk I named, a predictor too poor, though the stronger one finds no more.

**Limits.** One life at three ages, one disc world. The predictors see a token's own patch and its neighbours in three dreamed frames; a predictor inside the model, on its hidden state, was not tried, and the share that shrinks to nothing with the life's age says it would find little.

## New code

- `lifetime.py`: `online.tok_dump`. `online.py`: `free_dream(..., predict=)`.
- `tok_predict.py` (new): `fit`, `dream`.
- `pred_show.py`: `course` (`dreams_course`); `wm_measures.course_part(..., starts=)`.
- `tests/test_learnable_tokens.py`: the cases of task 00146 (29 in the file).

## Checks

- The whole dev suite: 2,248 passed, 34 skipped.
- The runs' files: 36 checks on the three runs' files (`exp_00133/scratch/vm133_check.py`), none failed.

## Reproduce

```bash
make runs CARD=1; make fit; make dreams CARD=1; make table; make images
```
