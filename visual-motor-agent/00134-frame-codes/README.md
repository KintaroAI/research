# vm-00134: A Transformer on Frame Codes

**Date:** 2026-11-29
**Status:** Complete (one seed an arm: a look, not a measurement)
**Source:** `exp/vm-00134` (code: `visual-motor-agent/dev/`)
**Outputs:** `~/data/research/visual-motor-agent/exp_00134/`
**Task plan:** [`../tasks/00147-frame-codes.md`](../tasks/00147-frame-codes.md)

## Goal

The owner, 2026-11-28, after I described DreamerV3 (a CNN is only its eye; its state is a compact code that the dream carries forward without painting a frame): "can we use CNN to create "description of one frame" - 4000 numbers. And then accumulate these frames and use it to train transformer? So transformer sees these numbers only and predicts next frame - so transformer works only with these abstract numbers".

vm-00133 had just shown what a dream that passes on pixels loses: its things go too slowly, and no predicted correction makes that up. A code can hold what a pixel cannot (where a thing is between two pixels, how fast it goes), and a dream in codes never leaves them. Does a transformer that sees only codes predict the two watched worlds, and is its dream longer and better paced than the token model's?

## Method

A PyTorch model beside the universal one (`dev/latent_wm.py`); nothing of the C++/CUDA model is used or changed.

- **The eye and the hand.** A CNN of 4 layers takes the 64 × 64 frame to a code of 4 × 4 cells with 64 numbers each (1,024 numbers a frame, each between −1 and 1); a mirrored CNN paints a code back to a frame. Both learn from the painting error alone. (The predictor must not teach the eye: in vm-00002 that collapsed it.)
- **The predictor.** A causal transformer (6 layers, 192 wide) over the codes of the last 32 frames. It never sees a pixel. It predicts the change of the code from one frame to the next; its target is the next real frame's code, with no gradient into the eye, and besides the frame the hand paints from the predicted code is held against the real one (that gradient goes to the predictor only).
  - **One token a frame** (the owner's words): the frame's whole code is one input.
  - **16 tokens a frame** (mine): a token a cell of the grid. A frame's tokens see each other and all earlier frames; all of the next frame is predicted at once.
- **The dream.** From the codes of the last 31 real frames the predictor goes on from its own codes; frames are painted only to be looked at.
- **The life,** as the other watching lives: one world, one life of 60,000 ticks, a step of learning after every tick on the newest window and 7 windows drawn from all the life so far (real frames are kept, not codes: the eye changes).

| Arm | World | Tokens a frame | The code | The predictor's width | Parameters |
|---|---|---|---|---|---|
| AB1 | the court | 1 | 1,024 numbers | 192 | 4,481,409 |
| AB16 | the court | 16 | 1,024 | 192 | 4,114,689 |
| AD1 | the discs | 1 | 1,024 | 192 | 4,481,409 |
| AD16 | the discs | 16 | 1,024 | 192 | 4,114,689 |
| AD1s (added) | the discs | 1 | 192 | 192 | 4,134,413 |
| AD1w (added) | the discs | 1 | 1,024 | 384 | 12,859,137 |

**Beside them:** vm-00120's OD and OB of seed 1, the one transformer on patches (8 ticks of 87 tokens, 2,166,178 parameters), from their files; their own worlds on 64 starts were scored here with the same tool.

**The measures** are `wm_measures.py`'s, which take a model through three calls (`reset`, `observe`, `dream`): an adapter gives them for this model (`latent_wm.Latent`; `wm_measures.score(..., model=)`), and the numbers are written in the token model's files. The exam is the working set (16 other worlds, seed 1001; the final set stays unopened): 256 stretches, 64 real ticks and a dream of 32. The life's own world after its end: 64 stretches.

**Not an equal budget.** The code model has about twice the parameters, a window of 32 frames against 8, and so learns from 256 frames a step against 64. What a longer window costs is part of what the idea buys; the comparison says what this design reaches in a life of the same length, not which idea is better at equal cost.

## What I expected

Written in the plan before any life ran: both arms learn both worlds with next-frame skill in the token model's range; the dream keeps its pace better; 16 tokens a frame do better than 1 on small things and new discs, and 1 token may lose the court's ball; the court's serve blurs (one predicted code where the world rolls dice); new discs are harder for this model than its own. For the two added lives: AD1s much better than AD1, AD1w less.

## Results

One seed an arm: a look.

### 1. The court: level at the next frame, a longer dream

The exam.

| Measure | OB: patches | AB1: codes, 1 token a frame | AB16: codes, 16 tokens |
|---|---|---|---|
| Next frame: skill against copy | .775 | .676 | .783 |
| The dream at tick 4: skill against copy | .686 | .645 | .776 |
| At tick 8 | .668 | .680 | .758 |
| At tick 16 | .608 | .664 | .722 |
| At tick 32 | .353 | .458 | .526 |
| The dream beats copy and the mean frame for, ticks (of 32) | 23 | 29 | 32 |
| The ball held at dreamed tick 4 | .786 | .655 | .897 |
| At tick 8 | .582 | .438 | .701 |
| At tick 16 | .230 | .155 | .409 |
| The ball held in most dreams for, ticks | 9 | 6 | 12 |
| The paddle held at tick 16 | .766 | .828 | .922 |
| The paddle held in most dreams for, ticks | 25 | 26 | 32 |
| The ball's way gone by tick 8, share of the true way | .924 | 1.00 | .975 |
| The paddle's way gone by tick 8 | .920 | .968 | .964 |
| Valid frames at tick 8 | .723 | .660 | .648 |
| By zone at tick 8: the paddle's rows have a real frame's count of bright pixels | 1.00 | .914 | .863 |
| The ball's zone has | .723 | .715 | .773 |

- **With 16 tokens a frame the code model is level at the next frame and ahead at every later tick of the dream.** Its dream beats copy and the mean frame to the end of the 32 ticks; the ball is held in most dreams for 12 ticks against 9.
- **Things keep their pace:** the ball goes .975 of its true way by tick 8 against .924, the paddle .964 against .920.
- **One token a frame** predicts the next frame worse and loses the small ball sooner, and still its dream as a picture outlasts the token model's from tick 8 on.
- **Fewer frames are exactly valid** (.648 against .723 at tick 8, and fewer at every tick). What is off is the paddle, not the ball: the paddle's rows have a real frame's count of bright pixels in .863 of the frames against 1.00, the ball's zone in .773 against .723. The hand paints grey levels and edges that are near and not exact, where the token model's bins are exact or wrong.

On the life's own court after its end the dream's lead holds, and the next frame is a little behind the token model's (next-frame skill .743, .652, .723; the ball held in most dreams for 9, 6, 13 ticks; the ball held at tick 16 in .254, .127, .476 of the dreams).

![The court: the dreams by dreamed tick](images/dreams_court.png)

![The court: two stretches of the exam, the world and the two dreams](images/strip_court.png)

### 2. The long dream serves balls

32 free dreams of 200 ticks (`wm_measures`' free part; the token model's scored here again for the ball counts).

| Measure | OB: patches, `pair` | AB16: codes, 16 tokens | The world itself |
|---|---|---|---|
| Balls served in the 32 dreams | 0 | 17 | 12 |
| Balls that come back elsewhere | 9 | 56 | 0 |
| A ball in the court at tick 100 | .594 | .656 | .969 |
| At tick 200 | .469 | .406 | 1.00 |
| Stray bright pixels a frame | .084 | .385 | .011 |

(Corrected 2026-11-29, found while writing up vm-00135: the two rows of a ball in the court first held the share of the dreams with any bright pixel in the ball's zone, .625 and .781 at tick 100 and .469 and .688 at tick 200, which a stray pixel is enough for. They now count a ball as vm-00125 does, a blob of 3 bright pixels or more. By that count the code model's long dream holds a ball at tick 200 no more often than the token model's.)

The token model with `pair` never serves (vm-00124 found why: it expects the serve when it is due and not where, and `pair` takes each pixel's most probable value, which is empty). The code model's dream serves, more often than the world, and besides makes balls appear where none is served. I had expected its serve to blur: one predicted code where the world rolls dice. It does not stay a blur. My reading, not measured: once a faint ball is in a code, the next steps make it a ball, as the lives with the owner's mix made a ball of one pixel (vm-00125).

### 3. The discs: about level in the dream with 16 tokens; one token a frame fails

The exam (discs and dots the life has never seen).

| Measure | OD: patches | AD1: 1 token | AD16: 16 tokens | AD1s: 1 token, a code of 192 | AD1w: 1 token, twice as wide |
|---|---|---|---|---|---|
| Next frame: skill against copy | .355 | .293 | .529 | .276 | .235 |
| The dream at tick 4: skill against copy | .497 | .234 | .595 | .192 | .177 |
| At tick 8 | .453 | .157 | .531 | .114 | .070 |
| At tick 16 | .247 | .083 | .338 | .077 | −.018 |
| The dream beats copy and the mean frame for, ticks | 9 | 5 | 10 | 5 | 5 |
| The food held at dreamed tick 4 | .676 | .164 | .695 | .133 | .123 |
| At tick 8 | .324 | .035 | .271 | .025 | .037 |
| The poison held at tick 4 | .734 | .150 | .791 | .176 | .180 |
| At tick 8 | .336 | .018 | .396 | .033 | .045 |
| The food's way gone by tick 4, share of the true way | .887 | .551 | .870 | .516 | .421 |
| The poison's way gone by tick 4 | .753 | .066 | .813 | .329 | .144 |
| By tick 8 | .663 | .234 | .812 | .656 | .379 |

- **AD16 predicts the next frame of new discs far better than the token model** (.529 against .355) and dreams them about as well: ahead as a picture at every tick, the poison held more often up to tick 11, the food less often from tick 6 on. The poison keeps its pace better (.812 of its way by tick 8 against .663).
- **On the life's own discs the two are about level:** the token model a little ahead at the next frame (skill .656 against .623), the code model in the dream (the food held at tick 4 in .742 of the dreams against .672, the poison in .836 against .758). The token model learns its own four discs by heart (vm-00120: its skill on new discs is half that on its own); the code model's gap is smaller.
- **Its dreamed discs fade, where the token model's grow.** The bright pixels of a dreamed frame fall from 690 at the first dreamed tick to 609 at the 16th and 575 at the 32nd (the world: 695); the token model's dream goes from 709 to 802 (it grows new discs toward the size of its own: vm-00122). In the picture below the code model's discs are sharp for the first ticks and smeared or gone at ticks 16 and 32, and the token model's are discs to the end, larger and off their places. So the code model's frames have a real frame's count more often at first (.223 against .121 at tick 8) and a little less often from tick 14 on (.066 against .102 at tick 32). Both dreams lose the dots within the first ticks (the two stretches of the picture; not counted).
- **One token a frame fails in the disc world.** Its picture in the life stalls (14.5, 14.1, 13.6 at 20,000, 40,000 and 60,000 ticks; copy 16.7; AD16 11.4, 10.8, 10.2), and in its dream the discs crawl: the poison goes .066 of its way by tick 4.
- **Neither a smaller code nor a wider predictor mends it** (AD1s, AD1w). My reading was that the code is squeezed where it enters the predictor; with a code as wide as the predictor nothing is squeezed, and the life is the same. What one token a frame lacks is not room: with a cell a token, a thing that moves from one cell to the next is a matter between two tokens, which is what attention does; with one token the whole frame's next code has to come out of one vector.

![The discs: the dreams by dreamed tick](images/dreams_discs.png)

![The discs: two stretches of the exam, the world and the two dreams](images/strip_discs.png)

*(Added 2026-11-29: one dream of each stretch, made on the CPU. By dreamed tick 32 the dream a card makes of a stretch has visibly parted from it in most stretches, also for this unrounded code; the tables' dreams were made on a card. Found by the review of vm-00136, its section 6.)*

### 4. In the life

The picture of the next frame before the model learns from it (rms a pixel; the 1,000 ticks before the tick named).

| Life | At 5,000 ticks | 20,000 | 40,000 | 60,000 | Copy |
|---|---|---|---|---|---|
| AB1 | 7.8 | 6.4 | 5.8 | 5.5 | 9.2 |
| AB16 | 8.3 | 5.5 | 5.0 | 4.1 | 9.2 |
| AD1 | 13.9 | 14.5 | 14.1 | 13.6 | 16.7 |
| AD16 | 13.1 | 11.4 | 10.8 | 10.2 | 16.7 |

Every life is under copy by 5,000 ticks. Speed (the lives' logs): a one-token life runs at about 50 ticks a second (two together on the RTX 4090; 60,000 ticks in 20 minutes), a 16-token life at 22 (two together on the RTX 3090; 45 minutes); the token model's watching life alone on the RTX 4090 runs at 54 (vm-00120).

## What it says

1. **A transformer that sees only codes works,** and with the code kept as a grid of tokens it is level with the transformer on patches at the next frame and dreams longer, clearly so in the court. The owner's idea holds; the form "one description a frame, one token" holds only in a world with few things.
2. **The dream in codes keeps its pace.** What vm-00133 found missing in a dream that passes on pixels is there in a dream that passes on codes: the court's things go the true way, the poison disc more of it.
3. **It is not exact.** In the court fewer of its frames are exactly valid (the paddle's pixels, not the ball's) and its long dreams make balls where none is served; in the disc world its dreamed discs fade after some ticks, where the token model's stay discs. The token model's exactness and this model's pace are two different goods.
4. **It generalizes better to things it has not seen** at the next frame (new discs: .529 against .355).
5. **This is the place for what vm-00133 could not do in the token model:** here a frame-free guess of the state and a frame-corrected state both exist as codes (the predictor's next code, the eye's code), and the first is already trained toward the second.

**My expectations against the results.** Right: it works (with 16 tokens); the dream keeps its pace in the court; 16 tokens do better than 1 and 1 token loses the ball sooner; new discs are harder than its own (next-frame skill .529 against .623). Wrong: the serve does not stay a blur (the dream serves 17 balls, the world 12); one token a frame learns the disc world poorly (I had it in the token model's range: its picture stays under copy, but the food is held at dreamed tick 4 in .164 of the dreams against the token model's .676); AD1s is no better than AD1 (I had it much better).

**Limits.** One seed an arm. Not an equal budget (see the method): twice the parameters, four times the frames a learning step. The body's values are not predicted (the court's score is not forecast). A CNN is made for images, where the owner has put the universal model first: this says what a state of abstract numbers buys, not how the universal model should get one. Nothing here acts.

## Next (for the owner's word)

- **The code inside the universal model:** what plays the eye there without a CNN (the patch embedding is a one-layer encoder already; the step from here is to predict in that space and dream in it).
- **An equal budget:** the token model with a window of 32 ticks, or this one with 8, to tell the code from the window.
- **A sharper code:** discrete codes with a cross-entropy (as the token model's bins), so that a dreamed frame is valid or wrong and not near.
- **A code that learns from an error alone** (vm-00131 and vm-00132's line): the eye replaced by the correction of the code through backprop, now in a space where the dream goes on by itself.

## New code

- `latent_wm.py` (new, PyTorch): the model, the life, the adapter `Latent`, `score`, `beside`, `figure`, `strip`.
- `wm_measures.py`: `score(..., model=)`, `strip(..., models=)`. `wm_video.py`: a run of this kind beside the others.
- `tests/test_latent_wm.py` (7).

## Checks

- The whole dev suite: 2,255 passed, 34 skipped.
- The lives' files: 55 checks on the six lives' files (`exp_00134/scratch/vm134_check.py`), none failed.
- Before the lives (`tests/test_latent_wm.py`): no later frame reaches an earlier prediction with either kind of token; the eye and the hand take the painting error's gradient alone; a dream is made from the model's own codes and leaves what the model carries as it is; a short life is scored by `wm_measures`' own code through the adapter.

## Reproduce

```bash
make runs CARD=1 ARMS="AD1 AB1"; make runs CARD=0 ARMS="AD16 AB16"; make runs CARD=1 ARMS="AD1s AD1w"
make score CARD=1; make base CARD=1; make table; make images; make video
```

Videos (not in the repository): `exp_00134/videos/codes_court.mp4`, `codes_discs.mp4` (four stretches of the exam: the world, the dream on patches, the two dreams on codes).
