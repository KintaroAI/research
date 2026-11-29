# Task 00146: The Correction Predicted (experiment vm-00133)

**Date:** 2026-11-28
**Status:** Complete (2026-11-29), pending tag `exp/vm-00133` (the owner's word of 2026-11-28): step one says no. The correction is news: at most two parts in a hundred of it can be predicted from the model's own dreamed frames, and a true dream that gives itself the predicted correction is the same dream; step two was not built. The true dream's discs are too slow. No new life: a look.

## Context

vm-00132: a model that is never given a frame, whose input tokens are corrected once by the error's gradient (a tick later, `online.tok_at = [7]`), follows the disc world in nine pictures of ten and more, and its true dream (no learning, no correction) carries the discs on for some ticks, further the older the life. Rests (ticks without correction while the weights learn) made the dream worse twice.

Asked how DreamerV3 does it, I said: it does not teach its dream by withholding the frame; it trains the frame-free guess of the state to predict the frame-corrected state. The owner, 2026-11-28: "do you want to try this idea (pulling uncorrected tokens towards their corrected version)?"

**What is different here.** Dreamer cannot train its frame-free guess on the truth, so it trains it toward the corrected state. Our dream of a frame is already trained on the real frame's pixels. A pull adds something only if a part of the correction can be known before the real frame arrives.

**Why a part should be.** With one correction a tick later, the tokens of tick t − 1 are corrected with the error of frame t: the correction writes the next frame into the tick before it. The weights have lived with that: at place 7 they read a token that carries the newest real frame. In a true dream place 7 holds the plain dream of the tick before, which is one tick older than what the weights expect there.

**Measured before this plan was written** (`pred_show.py course`, new: `wm_measures.course_part` on the true dreams): the dream's discs are behind on their course. Of the true way a food disc on a straight course goes .60 at the first dreamed tick and .40 by the fourth at 20,000 ticks (H7b), .80 and .75 at 100,000 (H7bL), .95 and .89 at 300,000 (H7bX); a poison disc .08, .64 and .72 by the fourth. The dream lags, and the lag shrinks with life.

## Step one: the premise, on weights that exist

No new life. The last weights of H7bL and H7bX run on with no weight step (`ppo.lr = 0`) and their tokens corrected as they lived, on their disc world from the first tick, 6,200 ticks.

- **`online.tok_dump = N`** (new): the last N ticks' frames as the model was given them and each tick's offsets as they were when it left the window (`tok_dump.npz`).
- **A predictor of the correction** (`tok_predict.py`, new): for a tick τ, from the model's own dreamed frames of ticks τ − 1, τ and τ + 1 (each token's values, through the model's input weights: nothing of the world), a linear map to the offset the tick got. One map for the patch tokens and one for each level of summaries, a bias a slot; fitted by ridge regression on the first 4,000 ticks, judged on the rest.
  1. **How much of the correction is predictable?** The share of its variance explained on ticks the fit has not seen.
  2. **Does a dream that corrects itself hold longer?** From 88 windows of the held-out ticks, a true dream of 200 ticks as before, and the same with every new tick given its predicted correction when the next frame has been dreamed (`online.free_dream(..., predict=)`). Read as vm-00132's dreams: the discs held by dreamed tick beside a still frame, and the way gone on the course.

## Step two, if step one says yes

The model trained to do it itself: the loss that pulls what the model's dream of a frame gives as tokens toward the corrected tokens, through the expected input vector of its predicted values (a change to the C++/CUDA model: a second target at the output, in the input vectors' space). Planned when step one is read.

## Readings, set before the results

One seed, lives that descend from one life: a look.

**What I expect** (written before any of it ran, after the course was measured):

- **A fair share of the correction is predictable,** more for the younger life: I expect a quarter to a half of the variance for H7bL and less for H7bX. The rest is news of the world that no predictor has.
- **The dream with predicted corrections keeps its pace better** (the way gone nearer 1) and holds a disc longer at ticks 4 to 8, by some tenths for H7bL and by less for H7bX, whose lag is small already.
- **It will not hold for tens of ticks:** the predictor adds no news, it only puts the dream's own tokens where the weights expect them.
- **The risk:** a linear map from the dreamed values is too poor a predictor of a correction that the model makes by gradient, and the dream gets noise in place of a correction.

## Results (2026-11-29)

No new life; the weights of vm-00132's life at 20k, 100k and 300k ticks (P7, PL, PX), each run on for 6,200 ticks with no weight step; 88 true dreams a run, plain and with the predicted offsets. The README has the tables.

- **How much of the correction is predictable?** Almost none: .018, .012, −.003 of the offsets' variance on ticks the fit has not seen (a constant offset a slot: .008, .007, −.005); a scratch check with a small network and the neighbouring patches: .040 for P7, none for PX.
- **Does a dream that corrects itself hold longer?** No: a food disc held at dreamed tick 4 in .091, .324, .631 of the dreams against .091, .358, .619 plain; the way gone on the course is the same (.71 against .70 for PL).
- **Step two was not built:** there is nothing predictable in the correction for a pull to learn.
- **Measured on the way:** the true dream's discs are too slow (a food disc .40, .75, .89 of the true way by dreamed tick 4 at the three ages).
- **My expectations:** wrong for the share that is predictable (I had a quarter to a half) and for the dream (I had some tenths of gain); right for no dream of tens of ticks and for the risk I named.

## Verification

- `online.tok_dump`: the frames kept are those the model was given, the offsets those the tick left the window with.
- `free_dream(predict=)`: a predictor that returns zeros gives the plain dream; the offsets it returns reach the tick that has just become the second newest.
- The predictor on made-up data: a known linear map is found again.
- The whole dev suite; the files of the runs.
- Done: the cases of this task in `tests/test_learnable_tokens.py` (29 in the file), the whole dev suite 2,248 passed, 34 skipped; 36 checks on the three runs' files (`exp_00133/scratch/vm133_check.py`), none failed.
