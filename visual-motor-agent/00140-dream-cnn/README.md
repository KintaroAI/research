# vm-00140: A CNN That Only Dreams, Its State Corrected by Backprop

**Date:** 2026-11-30
**Status:** Complete (seed 1, two of the lives run twice; seed 2 in one run: a look, not a measurement)
**Source:** `exp/vm-00140` (code: `visual-motor-agent/dev/`)
**Outputs:** `~/data/research/visual-motor-agent/exp_00140/`
**Task plan:** [`../tasks/00153-dream-cnn.md`](../tasks/00153-dream-cnn.md)

## Goal

The owner, 2026-11-30: "is it possible to repeat experiment with fast state and normal weights but for CNN? the idea is to train it to predict next frame out of dreams (it's never see real frame) through backprop and changing state - so there is no encoder and decoder - CNN kinda handles both parts".

I read that as vm-00131 and vm-00132 with a CNN in place of the transformer, said so, and the owner: "yes lets do this".

- **vm-00128:** a life that only dreams. Every frame the model is given is its own dream; the real frame is only the target. The dream did not come into step with the world.
- **vm-00131:** the input vectors of the dreamed frames' tokens carry an offset that takes a step against the loss's gradient at every tick, while the weights learn at their usual rate. One disc life of seven came alive, after 38,000 ticks.
- **vm-00132:** the offset of one tick only takes a step at an update ("corrected once"). Taken up from the life that had come alive, with the weights frozen a food disc was within 2 px in .925 of the pictures, and the true dream (no correction) held a food disc at dreamed tick 4 in .102, .227, .432 and .614 of the dreams at 20k, 40k, 100k and 300k ticks.

The owner's "fast state" is that offset, the "normal weights" the weights. New here: the model is a CNN with no eye and no hand. It takes its own dreamed frames and gives the next frame.

## In short

One run a life, except CD and CS on seed 1 (two runs). Numbers in pairs are seed 1 then seed 2; where there are three, seed 1's two runs come first.

- **The owner's idea works while the model lives, on both seeds.** The CNN that is given only its own dream and corrected by backprop (CD) is in step with the world within a few thousand ticks. In the last third of the life a food disc is within 2 px of its true place in .995, .994 and .998 of the pictures (a picture of another tick: .010). The picture is off by 8.2, 8.2 and 7.5 grey levels a pixel at 60,000 ticks, where copying the last real frame is off by 16.7 and 16.4 and the same net shown real frames by 6.7, 6.6 and 6.1.
- **Without the correction nothing comes:** the life with no correction (CN) paints the empty scenery to the end (33.4).
- **What "never sees" means here:** the net is never given a frame. At every tick it is given one step of up to 8 full-size channels made from its last picture's error, which is as recent as the frames the seeing net is given. One such step is not the frame a tick late (a linear reading of it explains little of the picture's error, by the reviewer's count), but it is not small either.
- **Its own dream goes on.** A true dream (no correction, no learning) begun while the weights learn holds a food disc at dreamed tick 4 in .875, .875 and .943 of the dreams and at tick 8 in .534, .500 and .580 (the last real frame held still: .045 or less). A dream of 200 ticks stays a disc world to its end and loses the world's course by about tick 16 to 32.
- **With the weights frozen the corrected state still follows the world on both seeds, if the correction's step is held at the size the life left it** (a replay of the 2,200 frozen ticks: the food within 2 px in .996, .996 and .989 of the pictures). As the life itself runs on after its freeze, with that size still adapting, seed 1 stays in step (.996 and .997) and seed 2 drifts out of it (.294). I had first read that drift as the weights carrying the world; an independent reader showed it is the step rule.
- **What frozen weights do cost on seed 2 is the dream.** In step, with the step held, seed 2's true dream holds the food at dreamed tick 4 in .226 of the dreams, where the learning life has .943; on the exam, which is sat with the weights frozen, it holds the food for 2 ticks. On seed 1 frozen and learning dream alike (.845 and .833 against .875 and .875), and the exam's food is held for 8 and 9 ticks, off its heading by .252 and .248 px a tick (the transformer on patches that sees: 5 ticks, .391; a ruler through the last two frames: 10 ticks, .078). The poison is held for 7 ticks in all three.
- **The control is the larger result: the same CNN shown real frames (CS) keeps the exam's discs in place as long as the best model so far, on both seeds and in both runs.** The food is held in most dreams for 9, 10 and 9 ticks (the ruler 10; the transformer 5 and 4), the poison for 11, 10 and 11 (the ruler 13; the transformer 5 and 5). A food disc on its course is off its heading by .217, .185 and .156 px a tick (the ruler .078; the transformer .391 and .459). The best so far, the code model with a loss on dreamed ticks and the gradient through its dream (vm-00138), holds the food for 9 ticks in its three lives and the poison for 9, 9 and 10, its food's heading at .182, .207 and .223. CS has no such loss and no memory in its update, 964,896 parameters, and a life takes about 21 minutes.
- **Its frames are worse than that model's.** CS's next-frame skill on the exam is .257, .262 and .340 against the code model's .582, .583 and .531: it repaints a new disc toward the size of its own (755 bright pixels at the first dreamed tick on seed 1 where the world has 695, 661 on seed 2). "In place" is the reader's measure, a disc found within 2 px whatever its size. It is not an equal budget against either model, and I have not shown which part of the net does it.
- **The offset's extra channels are not needed by the end of the life** (I had expected the pixels alone to fail): with the offset on the pixels alone (CP) the last third's pictures are as good (the food within 2 px in .993 and .996). Early they help, most on seed 2 (the picture at 5,000 ticks 17.9 against 12.1).
- **Not solved:** a frozen model whose own dream holds on every seed; and nothing here has memory in its update.

## What was built

`dev/dream_cnn.py`, a PyTorch model beside the universal one (nothing of the C++/CUDA model is used).

- **The window:** the last 8 frames of the model's own dream, each with its offset. A frame is the picture (one channel, grey over 255) and 7 extra channels that hold nothing but the offset; the offset's first channel is added to the picture. A new frame's offset is zero.
- **The net:** a small U-shaped CNN (64, 32 and 16 px, a skip at each size; 981,024 parameters, 964,896 without the extra channels) from those 8 x 8 channels to the chances of every pixel's 32 grey bins in the next frame. The padding is circular: the disc world is a torus.
- **The loss and the picture are the universal model's:** the cross-entropy against the real frame's two-hot bins; the picture is decoded with `pair` (sharp).
- **A tick of the life:**
  1. The net gives its picture of the tick's frame from the window.
  2. The real frame arrives. It is the target and never an input.
  3. The loss's gradient goes to the weights (one AdamW step, 3e-4) and to the window's offsets. The offset of the window's newest frame takes the step of vm-00131's rule (.1 x clamp(g / s, ±30), s the gradient's usual size): a frame is corrected once, when the frame it is read for arrives.
  4. The picture joins the window as the tick's frame, with no offset.
- **The true dream:** from the window as it is, the net goes on by itself; every new picture joins the window with no offset.
- **For the exam:** an adapter with the three calls of `wm_measures.py`. `reset` empties the window (black frames, no offsets); `observe` is one tick of the life with the weights frozen (the picture, then the correction by the observed frame); `dream` is the true dream.
- **Options:** `--extra 0` (the offset on the picture's pixels alone), `--at` (the places corrected; 0: all, vm-00131's way), `--again` (the tick's frame made again from the corrected window), `--tok 0` (no correction), `--sees 1` (the window holds the real frames), `--freeze_at`, `--dreams`, `--dreams_from`, `--pred_record`, `--pred_every`. The life's files are in `lifetime.py`'s layout, so `pred_show.py` reads them. An option that would do nothing is refused.

**No pixel of a real frame is an input.** A test holds it for the adapter: with no correction, two different worlds leave the same window; with it, the world is in the offsets alone, and the picture that joins the window is the net's own. The life joins its picture to the window by the same line. An independent reader went through the code for any other way in and found none.

**What does come in** is the correction: at every tick one step of up to 8 full-size channels, made from the error of the model's last picture and so as recent as the frame a seeing model is given.

Not built: memory in the update. Every life here learns from the present tick alone, as vm-00131's and vm-00132's lives did.

## What was run

The disc world (`configs/W1_discs.json`'s world: 2 food discs, 2 poison discs, 8 dots, a torus), 60,000 ticks, then 2,200 ticks with the weights frozen (the offsets still corrected). True dreams of 200 ticks every 50 ticks from tick 57,800 on.

| Life | What | Why |
|---|---|---|
| CD | 7 extra channels, the newest place corrected, step .1 | the owner's idea, in the form I proposed |
| CP | no extra channel: the offset on the pixels alone | the idea at its plainest (mine) |
| CN | no correction | the floor: a dream nothing corrects |
| CS | the window holds the real frames, no offsets | the ceiling: the same net when it sees (mine) |

- **Seed 1:** all four. CD and CS a second time with the same seed (YCD, YCS; mine: how far two runs of one life differ).
- **Seed 2:** CD, CP and CS (mine: in the disc world a seed's lives meet the exam's discs very differently).

**How it is seen:**

- **The life's own world** (`pred_show.py`, as vm-00132): the picture's error, the discs in the pictures over the life and with the weights frozen, the true dream by dreamed tick.
- **The exam** (`wm_measures.py`, the working set: discs and dots no life has seen), through the adapter, with the weights of 60,000 ticks: the same numbers as every model since vm-00119, beside vm-00120's OD (the transformer on patches, which sees).

The readings and my expectations were set in the task plan before any life.

**An independent reading** of the code and the report (one reviewer) found no way for a real pixel into the model, and found my account of seed 2's frozen drift wrong (it is the step rule's: result 2), my praise of the control too broad (its frames are worse than the best model's: result 5) and several smaller things. The drift was counted again and the report rewritten.

## Results

"The transformer" is vm-00120's OD, the one watching transformer on patches, which sees its frames (scored in vm-00139 with today's parts).

### 1. The life: the picture of a frame before the model learns from it

| Seed 1: the picture of a frame before the model learns from it, rms a pixel (copy: 16.7) | the CNN, sees (CS) | CS, a second run | only dreams, corrected (CD) | CD, a second run | corrected, the pixels alone (CP) | no correction (CN) |
|---|---|---|---|---|---|---|
| Over the 1,000 ticks up to tick 1,000 | 14.8 | 14.8 | 22.2 | 22.0 | 23.2 | 33.6 |
| Over the 1,000 ticks up to tick 5,000 | 9.4 | 9.3 | 13.0 | 12.8 | 13.6 | 33.4 |
| Over the 1,000 ticks up to tick 20,000 | 7.5 | 7.5 | 9.6 | 9.4 | 10.0 | 33.4 |
| Over the 1,000 ticks up to tick 40,000 | 7.0 | 6.9 | 8.8 | 8.6 | 8.8 | 33.4 |
| Over the 1,000 ticks up to tick 60,000 | 6.7 | 6.6 | 8.2 | 8.2 | 8.3 | 33.4 |
| With the weights frozen (ticks 60,001 to 62,000) | 6.7 | 6.7 | 8.4 | 8.3 | 8.4 | 33.4 |

| Seed 2: the picture of a frame before the model learns from it, rms a pixel (copy: 16.4) | the CNN, sees (CS) | only dreams, corrected (CD) | corrected, the pixels alone (CP) |
|---|---|---|---|
| Over the 1,000 ticks up to tick 1,000 | 13.5 | 19.9 | 28.2 |
| Over the 1,000 ticks up to tick 5,000 | 8.4 | 12.1 | 17.9 |
| Over the 1,000 ticks up to tick 20,000 | 6.9 | 9.0 | 9.6 |
| Over the 1,000 ticks up to tick 40,000 | 6.4 | 8.1 | 8.4 |
| Over the 1,000 ticks up to tick 60,000 | 6.1 | 7.5 | 7.6 |
| With the weights frozen (ticks 60,001 to 62,000) | 6.2 | 21.3 | 16.7 |

![The picture's error over the life](images/errors.png)

*Seed 1: the picture's error over the life, beside copying the last real frame and the mean frame.*

![The world and each life's picture at six ticks](images/sheet.png)

*Seed 1: the world and each life's picture of the same tick.*

- **The corrected lives are under copy by tick 5,000** (13.0, 12.8 and 12.1 against copy's 16.7 and 16.4) and go on improving to the end (8.2, 8.2 and 7.5).
- **They come within about a fifth of the net that sees:** 8.2 against 6.7 on seed 1, 7.5 against 6.1 on seed 2.
- **Two runs of one life are alike here:** CD 8.2 and 8.2, CS 6.7 and 6.6 at 60,000 ticks.
- **With no correction the picture is the scenery from the first thousand ticks on** (33.4).

### 2. The discs in the pictures, over the life and with the weights frozen

| Seed 1: a disc within 2 px of its true place in the pictures | the CNN, sees (CS) | CS, a second run | only dreams, corrected (CD) | CD, a second run | corrected, the pixels alone (CP) | no correction (CN) |
|---|---|---|---|---|---|---|
| The food, ticks 1k to 21k | .986 | .986 | .982 | .981 | .974 | .000 |
| The food, ticks 40k to 60k | .997 | .998 | .995 | .994 | .993 | .000 |
| The food, the weights frozen | .996 | .995 | .996 | .997 | .996 | .000 |
| The food, the same pictures against the world 500 ticks later | .010 | .010 | .010 | .011 | .011 | .000 |
| The poison, ticks 1k to 21k | .997 | .999 | .983 | .996 | .908 | .000 |
| The poison, ticks 40k to 60k | 1.000 | 1.000 | 1.000 | 1.000 | .999 | .000 |
| The poison, the weights frozen | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | .000 |
| The poison, the same pictures against the world 500 ticks later | .036 | .036 | .037 | .037 | .038 | .000 |

| Seed 2: a disc within 2 px of its true place in the pictures | the CNN, sees (CS) | only dreams, corrected (CD) | corrected, the pixels alone (CP) |
|---|---|---|---|
| The food, ticks 1k to 21k | .990 | .990 | .978 |
| The food, ticks 40k to 60k | .998 | .998 | .996 |
| The food, the weights frozen | .997 | .294 | .516 |
| The food, the same pictures against the world 500 ticks later | .007 | .006 | .007 |
| The poison, ticks 1k to 21k | .997 | .996 | .763 |
| The poison, ticks 40k to 60k | .999 | 1.000 | .999 |
| The poison, the weights frozen | 1.000 | .822 | .945 |
| The poison, the same pictures against the world 500 ticks later | .026 | .028 | .028 |

![Seed 2 after the freeze](images/frozen_s2.png)

*Seed 2: the world and each life's picture at the freeze (tick 60,000) and after it, as the life itself ran on. The corrected lives' discs slide away from their true places; the net that sees stays.*

- **While the weights learn, the corrected life with the extra channels (CD) holds both kinds of disc in nearly every picture on both seeds,** from the first third of the life on (the food .982, .981 and .990 in ticks 1,000 to 21,000).
- **As the lives themselves run on after the freeze, seed 1 stays and seed 2 does not.** Seed 1: the food within 2 px in .996 and .997 of the 2,200 pictures, the picture's error 8.4 and 8.3. Seed 2: .294, and 21.3 over ticks 60,001 to 62,000; with the offset on the pixels alone .516, and 16.7. The poison, which is slower, is held in .822 and .945.
- **That is a drift, not a level:** over the first 1,000 frozen ticks seed 2's picture is off by 17.7, over the next 1,000 by 24.5 (the life's log).

**The drift is the step rule's, not the state's** (found by the independent reader; counted again here). The offsets' step is measured against the gradient's usual size, a running mean. In a life's frozen tail that size goes on adapting; the exam's adapter holds it at the life's. A life's last weights were run again over the life's own ticks 60,001 to 62,200 from an empty window, both ways (rows by the life's folder: `CD_s2` is CD of seed 2, `YCD_s1` the second run of CD on seed 1):

| The frozen tail (ticks 60,065 to 62,200) | The picture, rms a pixel | The food within 2 px | The poison within 2 px | True dreams begun there: the food held at dreamed tick 4 | At tick 8 |
|---|---|---|---|---|---|
| CD_s2: the life's own tail (the usual size adapting) | 22.2 | .273 | .816 | – | – |
| CD_s2: replayed from an empty window, the usual size adapting | 30.4 | .088 | .364 | .012 | .048 |
| CD_s2: replayed from an empty window, the usual size held | 9.9 | .989 | 1.000 | .226 | .048 |
| CP_s2: the life's own tail (the usual size adapting) | 17.1 | .502 | .943 | – | – |
| CP_s2: replayed from an empty window, the usual size adapting | 21.3 | .277 | .765 | .119 | .024 |
| CP_s2: replayed from an empty window, the usual size held | 9.6 | .988 | 1.000 | .286 | .060 |
| CD_s1: the life's own tail (the usual size adapting) | 8.5 | .996 | 1.000 | – | – |
| CD_s1: replayed from an empty window, the usual size adapting | 11.0 | .954 | .946 | .810 | .464 |
| CD_s1: replayed from an empty window, the usual size held | 8.4 | .996 | .999 | .845 | .500 |
| YCD_s1: the life's own tail (the usual size adapting) | 8.3 | .996 | 1.000 | – | – |
| YCD_s1: replayed from an empty window, the usual size adapting | 10.7 | .952 | .947 | .798 | .452 |
| YCD_s1: replayed from an empty window, the usual size held | 8.2 | .996 | 1.000 | .833 | .476 |

- **With the usual size held, seed 2's frozen model stays in step:** the food within 2 px in .989 of the pictures (the pixels alone: .988), where its own tail has .273 and .502. Seed 1 stays in step either way, a little less precisely with the size adapting (the picture 11.0 and 10.7 against 8.4 and 8.2).
- **With it adapting, the replay drifts as the tail did** (seed 2: .088 and .277). An error that grows raises the usual size, and a step measured against it no longer grows with the error.
- **What frozen weights cost on seed 2, with the size held:** the picture is off by 9.9 where the learning life had 7.5, and the true dream loses the food: held at dreamed tick 4 in .226 of the dreams and at tick 8 in .048 (the learning life: .943 and .580, result 4). On seed 1 the frozen dream is as the learning one (.845 and .833 at tick 4, .500 and .476 at tick 8).
- **How the learning weights give seed 2's dream its food is not shown.** One reading, not tested: a life that learns from the present tick alone fits its weights to the discs' present motion, and a dream begun then uses that; frozen weights have it no more.

### 3. From an empty window

A scratch count: a life's last weights, frozen, start from an empty (black) window at 64 places of the life's own world and are corrected tick by tick as the exam's adapter does it (the gradient's usual size held at the life's). A row is a life by its folder's name: `CD_s2` is CD of seed 2, `YCD_s1` the second run of CD on seed 1.

| Ticks since the empty window | 1 | 2 | 4 | 8 | 16 | 24 | 32 | 64 | 128 | 256 | 512 | 1024 | 2048 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| CD_s1: the picture, rms a pixel | 46.7 | 48.1 | 55.2 | 33.3 | 11.0 | 8.1 | 8.2 | 8.3 | 8.8 | 8.3 | 8.2 | 8.4 | 8.3 |
| YCD_s1: the picture, rms a pixel | 46.7 | 42.4 | 44.8 | 33.4 | 10.2 | 8.4 | 8.1 | 7.9 | 8.7 | 8.4 | 8.3 | 8.1 | 8.1 |
| CP_s1: the picture, rms a pixel | 46.7 | 24.8 | 31.5 | 24.1 | 15.5 | 11.7 | 10.7 | 8.5 | 8.7 | 8.3 | 8.4 | 8.7 | 8.5 |
| CS_s1: the picture, rms a pixel | 46.7 | 38.3 | 13.0 | 7.0 | 6.9 | 6.6 | 6.8 | 6.5 | 7.0 | 7.1 | 6.9 | 6.5 | 6.6 |
| CD_s2: the picture, rms a pixel | 42.7 | 40.1 | 38.3 | 38.9 | 13.0 | 9.8 | 10.1 | 9.8 | 9.7 | 9.7 | 10.2 | 9.9 | 9.9 |
| CP_s2: the picture, rms a pixel | 42.7 | 39.2 | 22.6 | 18.2 | 11.2 | 9.4 | 9.8 | 9.5 | 9.7 | 9.6 | 9.9 | 9.6 | 10.0 |
| CS_s2: the picture, rms a pixel | 42.7 | 16.4 | 11.4 | 6.1 | 6.0 | 5.9 | 6.4 | 6.1 | 6.1 | 6.0 | 6.6 | 5.8 | 6.1 |
| Copy (the frame before, held still) | 16.4 | 16.5 | 16.5 | 16.5 | 16.5 | 16.4 | 16.5 | 16.5 | 16.5 | 16.6 | 16.5 | 16.5 | 16.3 |

- **The corrected dream comes into step from nothing within about 24 ticks** on seed 1 (8.1 and 8.4; its life's 8.2) and stays for 2,048.
- **The extra channels are faster on seed 1 and slower on seed 2.** Seed 1, the pixels alone: 10.7 at tick 32, 8.5 at tick 64 (the exam gives a model 64 ticks, so it is at its level by then). Seed 2: the pixels alone are at 11.2 by tick 16, the extra channels at 13.0.
- **Seed 2's corrected lives settle at about 10** (9.8 and 9.5 at tick 64, 9.9 and 10.0 at tick 2,048), above their life's 7.5: the usual size is held here (result 2).

### 4. The true dream on the life's own world

Every 50 ticks from tick 57,800 on the life makes a true dream of 200 ticks from its window: no correction, no learning.

| Seed 1: the true dream on the life's own world, while the weights learn (44 dreams of 200 ticks) | the CNN, sees (CS) | CS, a second run | only dreams, corrected (CD) | CD, a second run | corrected, the pixels alone (CP) | no correction (CN) |
|---|---|---|---|---|---|---|
| The food held at dreamed tick 1 (the last real frame held still: 1.000) | 1.000 | 1.000 | .989 | 1.000 | 1.000 | .000 |
| The food held at dreamed tick 2 (the last real frame held still: .023) | 1.000 | 1.000 | .989 | .989 | 1.000 | .000 |
| The food held at dreamed tick 4 (the last real frame held still: .045) | .989 | .989 | .875 | .875 | .898 | .000 |
| The food held at dreamed tick 8 (the last real frame held still: .045) | .795 | .727 | .534 | .500 | .534 | .000 |
| The food held at dreamed tick 16 (the last real frame held still: .000) | .284 | .239 | .102 | .057 | .136 | .000 |
| The food held at dreamed tick 32 (the last real frame held still: .000) | .034 | .045 | .000 | .011 | .023 | .000 |
| The food kept from the dream's first tick on for a median of, ticks | 11 | 10 | 8 | 7 | 8 | 0 |
| The poison held at dreamed tick 1 (the last real frame held still: 1.000) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | .000 |
| The poison held at dreamed tick 2 (the last real frame held still: .977) | 1.000 | .989 | 1.000 | 1.000 | 1.000 | .000 |
| The poison held at dreamed tick 4 (the last real frame held still: .057) | .989 | .966 | .966 | .989 | .977 | .000 |
| The poison held at dreamed tick 8 (the last real frame held still: .034) | .818 | .841 | .750 | .716 | .795 | .000 |
| The poison held at dreamed tick 16 (the last real frame held still: .034) | .295 | .364 | .273 | .273 | .227 | .000 |
| The poison held at dreamed tick 32 (the last real frame held still: .057) | .080 | .091 | .068 | .102 | .045 | .000 |
| The poison kept from the dream's first tick on for a median of, ticks | 11 | 11 | 10 | 11 | 10.5 | 0 |
| The dream at tick 1, rms a pixel (the last real frame held still: 16.8) | 6.7 | 6.6 | 7.9 | 7.9 | 8.0 | 33.4 |
| The dream at tick 2, rms a pixel (the last real frame held still: 22.2) | 8.0 | 8.0 | 9.7 | 9.5 | 9.6 | 33.4 |
| The dream at tick 4, rms a pixel (the last real frame held still: 28.7) | 10.5 | 10.5 | 13.3 | 12.8 | 13.0 | 33.4 |
| The dream at tick 8, rms a pixel (the last real frame held still: 36.2) | 15.7 | 15.8 | 20.6 | 20.2 | 19.4 | 33.4 |
| The dream at tick 16, rms a pixel (the last real frame held still: 42.0) | 26.5 | 26.7 | 32.2 | 31.5 | 30.8 | 33.4 |
| The dream at tick 32, rms a pixel (the last real frame held still: 42.0) | 39.1 | 39.3 | 41.8 | 40.2 | 39.9 | 33.4 |

| Seed 2: the true dream on the life's own world, while the weights learn (44 dreams of 200 ticks) | the CNN, sees (CS) | only dreams, corrected (CD) | corrected, the pixels alone (CP) |
|---|---|---|---|
| The food held at dreamed tick 1 (the last real frame held still: 1.000) | 1.000 | 1.000 | 1.000 |
| The food held at dreamed tick 2 (the last real frame held still: .023) | 1.000 | .989 | .989 |
| The food held at dreamed tick 4 (the last real frame held still: .023) | .977 | .943 | .920 |
| The food held at dreamed tick 8 (the last real frame held still: .011) | .807 | .580 | .693 |
| The food held at dreamed tick 16 (the last real frame held still: .011) | .386 | .216 | .227 |
| The food held at dreamed tick 32 (the last real frame held still: .023) | .034 | .011 | .034 |
| The food kept from the dream's first tick on for a median of, ticks | 11.5 | 9 | 9 |
| The poison held at dreamed tick 1 (the last real frame held still: 1.000) | 1.000 | 1.000 | 1.000 |
| The poison held at dreamed tick 2 (the last real frame held still: .920) | 1.000 | 1.000 | .989 |
| The poison held at dreamed tick 4 (the last real frame held still: .023) | .989 | .932 | .943 |
| The poison held at dreamed tick 8 (the last real frame held still: .023) | .898 | .693 | .773 |
| The poison held at dreamed tick 16 (the last real frame held still: .023) | .443 | .182 | .443 |
| The poison held at dreamed tick 32 (the last real frame held still: .034) | .114 | .045 | .159 |
| The poison kept from the dream's first tick on for a median of, ticks | 13 | 9.5 | 12 |
| The dream at tick 1, rms a pixel (the last real frame held still: 16.4) | 5.8 | 7.5 | 7.5 |
| The dream at tick 2, rms a pixel (the last real frame held still: 21.6) | 7.3 | 8.9 | 9.2 |
| The dream at tick 4, rms a pixel (the last real frame held still: 27.4) | 9.4 | 11.3 | 11.4 |
| The dream at tick 8, rms a pixel (the last real frame held still: 34.5) | 13.9 | 17.4 | 16.3 |
| The dream at tick 16, rms a pixel (the last real frame held still: 38.5) | 22.6 | 27.5 | 26.2 |
| The dream at tick 32, rms a pixel (the last real frame held still: 38.4) | 34.4 | 35.8 | 35.9 |

| Seed 1: the true dream on the life's own world, the weights frozen (44 dreams of 200 ticks) | the CNN, sees (CS) | CS, a second run | only dreams, corrected (CD) | CD, a second run | corrected, the pixels alone (CP) | no correction (CN) |
|---|---|---|---|---|---|---|
| The food held at dreamed tick 1 (the last real frame held still: 1.000) | 1.000 | 1.000 | 1.000 | .989 | .989 | .000 |
| The food held at dreamed tick 2 (the last real frame held still: .057) | 1.000 | 1.000 | .955 | .977 | .989 | .000 |
| The food held at dreamed tick 4 (the last real frame held still: .011) | .920 | .909 | .852 | .864 | .852 | .000 |
| The food held at dreamed tick 8 (the last real frame held still: .034) | .625 | .705 | .523 | .477 | .477 | .000 |
| The food held at dreamed tick 16 (the last real frame held still: .011) | .205 | .239 | .091 | .080 | .136 | .000 |
| The food held at dreamed tick 32 (the last real frame held still: .000) | .057 | .045 | .023 | .011 | .011 | .000 |
| The food kept from the dream's first tick on for a median of, ticks | 9 | 10 | 8 | 7 | 7 | 0 |
| The poison held at dreamed tick 1 (the last real frame held still: 1.000) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | .000 |
| The poison held at dreamed tick 2 (the last real frame held still: .955) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | .000 |
| The poison held at dreamed tick 4 (the last real frame held still: .034) | .989 | .989 | .909 | .966 | .966 | .000 |
| The poison held at dreamed tick 8 (the last real frame held still: .034) | .841 | .739 | .557 | .568 | .659 | .000 |
| The poison held at dreamed tick 16 (the last real frame held still: .011) | .386 | .284 | .148 | .205 | .284 | .000 |
| The poison held at dreamed tick 32 (the last real frame held still: .045) | .068 | .057 | .114 | .045 | .080 | .000 |
| The poison kept from the dream's first tick on for a median of, ticks | 12 | 11 | 8 | 8 | 9 | 0 |
| The dream at tick 1, rms a pixel (the last real frame held still: 16.9) | 7.1 | 7.3 | 8.7 | 8.4 | 8.5 | 33.4 |
| The dream at tick 2, rms a pixel (the last real frame held still: 22.1) | 7.7 | 8.1 | 10.2 | 9.8 | 10.0 | 33.4 |
| The dream at tick 4, rms a pixel (the last real frame held still: 28.7) | 11.1 | 11.3 | 14.0 | 13.4 | 13.5 | 33.4 |
| The dream at tick 8, rms a pixel (the last real frame held still: 36.7) | 17.0 | 17.0 | 21.0 | 20.5 | 20.6 | 33.4 |
| The dream at tick 16, rms a pixel (the last real frame held still: 42.5) | 26.3 | 26.7 | 32.7 | 31.6 | 32.0 | 33.5 |
| The dream at tick 32, rms a pixel (the last real frame held still: 42.5) | 39.0 | 38.8 | 41.2 | 41.3 | 41.0 | 33.4 |

| Seed 2: the true dream on the life's own world, the weights frozen (44 dreams of 200 ticks) | the CNN, sees (CS) | only dreams, corrected (CD) | corrected, the pixels alone (CP) |
|---|---|---|---|
| The food held at dreamed tick 1 (the last real frame held still: .989) | .989 | .307 | .545 |
| The food held at dreamed tick 2 (the last real frame held still: .034) | .977 | .239 | .318 |
| The food held at dreamed tick 4 (the last real frame held still: .011) | .955 | .091 | .159 |
| The food held at dreamed tick 8 (the last real frame held still: .000) | .784 | .023 | .068 |
| The food held at dreamed tick 16 (the last real frame held still: .000) | .295 | .011 | .011 |
| The food held at dreamed tick 32 (the last real frame held still: .000) | .045 | .023 | .011 |
| The food kept from the dream's first tick on for a median of, ticks | 11 | 0 | 1 |
| The poison held at dreamed tick 1 (the last real frame held still: 1.000) | 1.000 | .761 | .909 |
| The poison held at dreamed tick 2 (the last real frame held still: .955) | .989 | .705 | .898 |
| The poison held at dreamed tick 4 (the last real frame held still: .045) | .977 | .523 | .773 |
| The poison held at dreamed tick 8 (the last real frame held still: .023) | .750 | .330 | .432 |
| The poison held at dreamed tick 16 (the last real frame held still: .011) | .341 | .102 | .114 |
| The poison held at dreamed tick 32 (the last real frame held still: .011) | .068 | .034 | .045 |
| The poison kept from the dream's first tick on for a median of, ticks | 11 | 3 | 6 |
| The dream at tick 1, rms a pixel (the last real frame held still: 16.5) | 6.4 | 22.7 | 16.9 |
| The dream at tick 2, rms a pixel (the last real frame held still: 21.7) | 7.6 | 24.3 | 18.9 |
| The dream at tick 4, rms a pixel (the last real frame held still: 27.6) | 9.9 | 27.8 | 23.4 |
| The dream at tick 8, rms a pixel (the last real frame held still: 34.6) | 15.4 | 33.3 | 31.4 |
| The dream at tick 16, rms a pixel (the last real frame held still: 38.4) | 25.0 | 36.9 | 36.4 |
| The dream at tick 32, rms a pixel (the last real frame held still: 39.1) | 35.8 | 37.7 | 37.7 |

![The true dream's reach](images/dream_reach.png)

*Seed 1, the dreams begun while the weights learn: the share of the discs within 2 px by dreamed tick, beside the last real frame held still.*

![A true dream beside the world](images/dreams.png)

*Seed 1: one true dream of each life beside the world as it went on (a sample).*

- **Begun while the weights learn, the corrected dream holds the food at dreamed tick 4 in .875, .875 and .943 of the dreams** and at tick 8 in .534, .500 and .580. The food is kept from the first tick on for a median of 8, 7 and 9 ticks, the poison for 10, 11 and 9.5.
- **The net that sees dreams longer:** the food at tick 8 in .795, .727 and .807, kept for a median of 11, 10 and 11.5 ticks.
- **Begun after the freeze, as the lives ran on:** seed 1's food is dreamed as before (at tick 4 in .852 and .864) and its poison is held less often at tick 8 (.557 and .568 against .750 and .716). Seed 2's dreams are lost (the food at tick 4 in .091): they begin from a window that has drifted out of step (result 2).
- **The long dream stays a disc world** (a scratch count on the dreams begun while the weights learn):

| Seed 1: the lives' own true dreams (44 dreams of 200 ticks a life) | the CNN, sees (CS) | only dreams, corrected (CD) | corrected, the pixels alone (CP) | the world |
|---|---|---|---|---|
| Dreamed tick 1: bright pixels | 825 | 823 | 825 | 824 |
| Dreamed tick 32: bright pixels | 810 | 819 | 821 | 823 |
| Dreamed tick 200: bright pixels | 803 | 816 | 805 | 824 |
| Dreamed tick 1: patches like a food disc | 1.98 | 1.95 | 1.95 | 1.95 |
| Dreamed tick 32: patches like a food disc | 2.00 | 1.93 | 1.95 | 1.95 |
| Dreamed tick 200: patches like a food disc | 1.91 | 1.95 | 1.95 | 1.93 |
| Dreamed tick 1: patches like a poison disc | 1.95 | 1.93 | 1.93 | 1.95 |
| Dreamed tick 32: patches like a poison disc | 2.00 | 1.95 | 1.95 | 1.91 |
| Dreamed tick 200: patches like a poison disc | 1.98 | 1.91 | 1.98 | 1.95 |

| Seed 2: the lives' own true dreams (44 dreams of 200 ticks a life) | the CNN, sees (CS) | only dreams, corrected (CD) | corrected, the pixels alone (CP) | the world |
|---|---|---|---|---|
| Dreamed tick 1: bright pixels | 649 | 648 | 647 | 649 |
| Dreamed tick 32: bright pixels | 636 | 637 | 640 | 649 |
| Dreamed tick 200: bright pixels | 621 | 631 | 638 | 650 |
| Dreamed tick 1: patches like a food disc | 2.00 | 2.00 | 2.00 | 2.00 |
| Dreamed tick 32: patches like a food disc | 1.95 | 1.93 | 2.00 | 1.98 |
| Dreamed tick 200: patches like a food disc | 1.93 | 2.00 | 2.00 | 2.00 |
| Dreamed tick 1: patches like a poison disc | 1.98 | 2.00 | 1.98 | 1.98 |
| Dreamed tick 32: patches like a poison disc | 1.98 | 1.93 | 2.00 | 1.93 |
| Dreamed tick 200: patches like a poison disc | 1.93 | 1.91 | 1.91 | 1.98 |

- At dreamed tick 200 a frame of CD's dream has 816 bright pixels on seed 1 (the world 824) and 631 on seed 2 (650), 1.95 and 2.00 patches like a food disc (the world 1.93 and 2.00) and 1.91 and 1.91 like a poison disc (1.95 and 1.98). By tick 32 the dream's error is that of an unrelated frame (seed 1: 41.8 against the still frame's 42.0): it has lost the world's course, not the world.

### 5. The exam

The working set (discs and dots no life has seen; 256 starts), every model through the same three calls. A corrected life is given 64 observed ticks from an empty window, with its weights frozen; then it dreams.

| Seed 1, the exam (256 starts; on their course at tick 8: food 294, poison 342) | the transformer on patches, sees (OD, vm-00120) | the CNN, sees (CS) | CS, a second run | only dreams, corrected (CD) | CD, a second run | corrected, the pixels alone (CP) | no correction (CN) | a ruler through the last 2 frames |
|---|---|---|---|---|---|---|---|---|
| Next frame: skill against copy | .355 | .257 | .262 | .202 | .168 | .100 | −2.522 | – |
| The food held at dreamed tick 8, every disc | .324 | .615 | .668 | .531 | .592 | .434 | .000 | .635 |
| The food held in most dreams for, ticks | 5 | 9 | 10 | 8 | 9 | 7 | 0 | 10 |
| The poison held at dreamed tick 8, every disc | .336 | .729 | .711 | .467 | .498 | .547 | .000 | .750 |
| The poison held in most dreams for, ticks | 5 | 11 | 10 | 7 | 7 | 8 | 0 | 13 |
| The food on its course: off its heading by, px a tick (rms) | .391 | .217 | .185 | .252 | .248 | .346 |  | .078 |
| The food on its course: share of the true way gone | .872 | .939 | .951 | .921 | .953 | .873 |  | .999 |
| The food on its course: held within 2 px at dreamed tick 8 | .344 | .694 | .762 | .595 | .650 | .449 | .000 | .986 |
| The food on its course: to the side at the first dreamed tick, px (rms) | .426 | .319 | .317 | .361 | .357 | .470 |  | .113 |
| The poison on its course: off its heading by, px a tick (rms) | .292 | .156 | .159 | .270 | .243 | .240 |  | .098 |
| The poison on its course: share of the true way gone | .687 | .888 | .887 | .914 | .915 | .814 |  | 1.001 |
| The poison on its course: held within 2 px at dreamed tick 8 | .377 | .769 | .743 | .544 | .567 | .585 | .000 | .950 |
| The poison on its course: to the side at the first dreamed tick, px (rms) | .366 | .287 | .273 | .367 | .343 | .381 |  | .139 |

| Seed 2, the exam (256 starts; on their course at tick 8: food 294, poison 342) | the transformer on patches, sees (OD, vm-00120) | the CNN, sees (CS) | only dreams, corrected (CD) | corrected, the pixels alone (CP) | a ruler through the last 2 frames |
|---|---|---|---|---|---|
| Next frame: skill against copy | .199 | .340 | .167 | .122 | – |
| The food held at dreamed tick 8, every disc | .264 | .631 | .084 | .094 | .635 |
| The food held in most dreams for, ticks | 4 | 9 | 2 | 2 | 10 |
| The poison held at dreamed tick 8, every disc | .297 | .719 | .402 | .508 | .750 |
| The poison held in most dreams for, ticks | 5 | 11 | 7 | 8 | 13 |
| The food on its course: off its heading by, px a tick (rms) | .459 | .156 | .653 | .623 | .078 |
| The food on its course: share of the true way gone | .890 | .930 | .587 | .620 | .999 |
| The food on its course: held within 2 px at dreamed tick 8 | .333 | .776 | .078 | .092 | .986 |
| The food on its course: to the side at the first dreamed tick, px (rms) | .554 | .285 | .618 | .616 | .113 |
| The poison on its course: off its heading by, px a tick (rms) | .288 | .158 | .263 | .236 | .098 |
| The poison on its course: share of the true way gone | .706 | .922 | .818 | .819 | 1.001 |
| The poison on its course: held within 2 px at dreamed tick 8 | .336 | .827 | .497 | .588 | .950 |
| The poison on its course: to the side at the first dreamed tick, px (rms) | .370 | .264 | .388 | .375 | .139 |

- **The net that sees (CS), on both seeds and in both runs of seed 1:** the food held in most dreams for 9, 10 and 9 ticks (the ruler 10; the transformer 5 and 4), the poison for 11, 10 and 11 (the ruler 13; the transformer 5 and 5). A food disc on its course is off its heading by .217, .185 and .156 px a tick (the ruler .078; the transformer .391 and .459) and within 2 px at dreamed tick 8 in .694, .762 and .776 of the cases (the transformer .344 and .333).
- **Its frames are another matter.** Its next-frame skill on new discs is behind the transformer's on seed 1 and ahead on seed 2 (.257 and .262 against .355; .340 against .199), and far behind the code model's of vm-00138 (.582, .583 and .531). It repaints a new disc toward the size of its own: at the first dreamed tick a frame has 755 and 753 bright pixels on seed 1 and 661 on seed 2, where the exam's world has 695 (its own worlds have 824 and 649). The reader finds a disc within 2 px whatever its size, so "held" and the heading do not see this.
- **The corrected dream (CD) on seed 1:** the food held for 8 and 9 ticks, off its heading by .252 and .248; the poison for 7 and 7 ticks. Against the transformer it is ahead for the food in every row and in the poison's reach and pace, level in the poison's heading and first dreamed tick, and behind at the next frame (.202 and .168 against .355). It is behind the net that sees.
- **The corrected dream on seed 2 fails for the food:** held for 2 ticks, off its heading by .653, and too slow (.587 of its true way). The poison holds (7 ticks, .818 of its way).
- **Two runs of one life differ** by a tick of the food's reach, by .053 (CS) and .061 (CD) of the food held at tick 8, by .032 and .004 of the food's heading and by .034 of CD's next-frame skill.
- **The offset on the pixels alone (CP) is behind CD on seed 1's food** (7 ticks, .346) and ahead for the poison (8 ticks against 7). Why is not known; one run.

### 6. The lives' own world, through the adapter

Each life's own discs from the tick after its last (62,200), 64 starts, weights frozen. The transformer's own-world set is another stretch (from tick 60,000) and is left out of these tables.

| Seed 1, the lives' own world after their end (64 starts; on their course at tick 8: food 55, poison 65) | the CNN, sees (CS) | CS, a second run | only dreams, corrected (CD) | CD, a second run | corrected, the pixels alone (CP) | no correction (CN) | a ruler through the last 2 frames |
|---|---|---|---|---|---|---|---|
| Next frame: skill against copy | .837 | .834 | .745 | .765 | .731 | −3.058 | – |
| The food held at dreamed tick 8, every disc | .688 | .742 | .531 | .570 | .477 | .000 | .539 |
| The food held in most dreams for, ticks | 9 | 10 | 8 | 8 | 7 | 0 | 8 |
| The poison held at dreamed tick 8, every disc | .836 | .836 | .539 | .586 | .625 | .000 | .719 |
| The poison held in most dreams for, ticks | 13 | 12 | 8 | 8 | 10 | 0 | 12 |
| The food on its course: off its heading by, px a tick (rms) | .150 | .114 | .166 | .209 | .216 |  | .063 |
| The food on its course: share of the true way gone | .990 | 1.001 | 1.004 | .986 | .980 |  | 1.005 |
| The poison on its course: off its heading by, px a tick (rms) | .124 | .137 | .219 | .191 | .204 |  | .087 |
| The poison on its course: share of the true way gone | .952 | .950 | .964 | .943 | .902 |  | 1.015 |

| Seed 2, the lives' own world after their end (64 starts; on their course at tick 8: food 65, poison 81) | the CNN, sees (CS) | only dreams, corrected (CD) | corrected, the pixels alone (CP) | a ruler through the last 2 frames |
|---|---|---|---|---|
| Next frame: skill against copy | .865 | .619 | .654 | – |
| The food held at dreamed tick 8, every disc | .797 | .102 | .094 | .625 |
| The food held in most dreams for, ticks | 11 | 2 | 2 | 10 |
| The poison held at dreamed tick 8, every disc | .797 | .570 | .602 | .781 |
| The poison held in most dreams for, ticks | 11 | 8 | 9 | 14 |
| The food on its course: off its heading by, px a tick (rms) | .115 | .636 | .631 | .062 |
| The food on its course: share of the true way gone | 1.000 | .603 | .691 | 1.007 |
| The poison on its course: off its heading by, px a tick (rms) | .162 | .202 | .228 | .095 |
| The poison on its course: share of the true way gone | .923 | .848 | .876 | 1.003 |

- **The net that sees holds its own food for 9, 10 and 11 ticks** (the ruler on these stretches 8 and 10) and is off its heading by .150, .114 and .115 px a tick (the ruler .063 and .062); its next-frame skill is .837, .834 and .865 (the transformer on its own stretches: .656 and .722).
- **The corrected dream on seed 1** holds the food for 8 and 8 ticks, off its heading by .166 and .209. **On seed 2** it fails for the food here too (2 ticks, .636).

### 7. What it costs

| Seed 1, the lives' logs | the transformer on patches, sees (OD, vm-00120) | the CNN, sees (CS) | CS, a second run | only dreams, corrected (CD) | CD, a second run | corrected, the pixels alone (CP) | no correction (CN) |
|---|---|---|---|---|---|---|---|
| Ticks a second over the life | 14.6 | 50.4 | 52.4 | 47.8 | 49.0 | 47.7 | 50.7 |

- A life ran at about 50 ticks a second with two or three lives on a card: 62,200 ticks in 20 to 22 minutes. The net has 981,024 parameters with the 7 extra channels and 964,896 without them (CS, CP, CN); the transformer 2,166,178.
- The transformer's 14.6 is from six lives on one card (vm-00120); alone it runs 54.

## Against the readings set before any life

| Reading (task 00153) | Result |
|---|---|
| It comes alive: in the last third of the life a food disc within 2 px in half of the pictures or more | Yes, on both seeds: .995 and .994 (seed 1's two runs), .998 (seed 2) |
| The state carries the present: the same with the weights frozen | Seed 1 yes (.996 and .997). Seed 2: as the life runs on after its freeze, no (.294); with the step's usual size held, yes (.989) |
| The true dream goes on: a food disc held at dreamed tick 4 in .227 of the dreams or more | Yes while the weights learn: .875, .875 and .943. With the weights frozen: .852 and .864 on seed 1; on seed 2 .091 as the life runs on and .226 in step (the usual size held), just under the line |
| The richer state matters: CD ahead of CP in all three | No. By the end of the life the two are alike (the food in the last third .995 and .993 on seed 1, .998 and .996 on seed 2; the dream at tick 4 .875 and .898, .943 and .920). Early the extra channels help, most on seed 2 (the poison in ticks 1,000 to 21,000 .996 against .763). One run of CP a seed |
| Against the ceiling: how near CD comes to CS | The picture 8.2 against 6.7, and 7.5 against 6.1. The true dream's food at tick 8, while the weights learn: .534 against .795, and .580 against .807 |

## My expectations (written in the task plan before any life)

- **Right, and sooner than I thought:** CD comes alive within 60,000 ticks (I gave it three chances in five): it is under copy by tick 5,000.
- **Wrong:** the offset on the pixels alone "stays the scenery, or far behind". By the end of the life it is as good.
- **Right:** no correction, the scenery.
- **Wrong:** the net that sees "holds the food for about 5 ticks, as the other models that see". It holds it for 9 to 11.
- **Right:** CD's true dream is behind CS's.
- **Not foreseen:** that the frozen model's dream would hold on one seed and not on the other; that the step rule itself would drift once the weights stop; that the control would keep the exam's discs in place as long as the best model so far.

## What it says

- **For the owner's idea:** a state that backprop corrects at every tick lets a CNN that is never given a frame follow the world nearly as well as one that is (the picture 8.2 against 6.7), within a few thousand ticks, and go on dreaming a world when the correction stops. The correction is as recent as seeing and narrower: from nothing the corrected dream needs 16 to 24 ticks where the seeing net needs 4 to 8.
- **Against the transformer of vm-00131 and vm-00132 the model and the rule are not set apart.** With its weights frozen that transformer painted with an error of 16.9 after 20,000 ticks of this rule and 12.3 after 300,000 (one seed); CD has 8.4 and 8.3 on seed 1 and 9.9 on seed 2 (the usual size held). But the transformer came alive from an untrained model under vm-00131's rule (every place corrected, a smaller step) in one disc life of seven; this rule, one place with the step .1, was never run on an untrained transformer.
- **What is not solved:** a frozen model whose own dream holds on every seed. On seed 2 the frozen model follows the world and cannot carry its food on; the learning one can.
- **A flaw in the rule as built:** measured against a usual size that goes on adapting, the offsets' step stops growing with the error once the weights no longer learn, and the dream can drift for good. Holding the size at the freeze mends it (result 2). vm-00131's and vm-00132's lives ran on after their freeze by the same rule.
- **For the focus (the precision of motion in the dream):** another form of predictor keeps a dreamed disc in its place, with no loss on dreamed ticks, as long as the code model that needed such a loss and its gradient (vm-00138), and longer than any form of dreamed steps did in the universal model (vm-00139: 7 and 5 ticks at best). Every model before this was a transformer over patches or over frame codes, and without a loss on dreamed ticks the transformer on patches is off its heading by .391 and .459 px a tick and vm-00134's code model, which has a CNN for an eye and a hand around its transformer, by .32 to .36. This net keeps the frame's grid from its input to its output and is at .16 to .22. That is one comparison, not a dissection: the budgets are not equal and I have not shown which part of the net does it. And it is place, not picture: its frames on new discs are worse than the code model's.
- **CS is not the universal model.** It predicts pictures only: no body, no moves, no tokens. What the universal model should take from it is the owner's to decide.

## Next, for the owner's word

1. **The step's usual size held when the weights freeze** (a small change to the rule; result 2's replay already shows what it does), and then **a frozen dream that holds on seed 2:** slower weights (a tenth of the rate), the tick's frame made again from the corrected window (`--again 1`), memory in the update. About 20 minutes a life.
2. **The court.** Does a ball appear in a life that is never given a frame (with the transformer it never did), and how long does the CNN that sees hold it (the transformer 9 to 11 ticks, the code models 12 to 22)? CD and CS, one seed.
3. **What makes this net keep a disc in place:** the same net without its full-size skips, with a window of 2 or 4 frames, and with memory in its update; and whether memory or a longer life mends its frames on new discs.
4. **What the universal model takes from it:** for discussion. One form: the picture's patches predicted by a convolutional path beside the tokens.

I would do 1 and 2 together, then 3.

## Limits

- Two seeds. CD and CS have two runs on seed 1; everything on seed 2 and CP and CN have one.
- **CS against the transformer is not an equal budget:** 964,896 parameters against 2,166,178; CS learns from the present tick alone and the transformer also from 7 replayed windows; both have a window of 8 ticks and lives of 60,000. CS predicts the picture only.
- **"Held" and the heading are the reader's:** a disc found within 2 px, whatever its size. By the pixel measures of the same exam CS is behind the code model of vm-00138 (next-frame skill .257, .262 and .340 against .582, .583 and .531).
- The disc world is a torus and the net's padding is circular: this world suits a CNN. The court was not run.
- The exam is sat with the weights frozen, the step's usual size held at the life's, after 64 observed ticks from an empty window.
- The lives' own frozen tails (the tables of results 1, 2 and 4 "with the weights frozen", the picture `frozen_s2.png`, the last 160 ticks of the seed-2 videos) ran with the usual size adapting: on seed 2 they show the step rule's drift, not what the state can carry. Result 2's replay is the like-for-like count; it starts from an empty window and is read from its 65th tick on.
- Why seed 2's frozen dream loses its food and seed 1's does not is not known.
- A replay on a card does not repeat to the digit: made twice, result 2's shares of the dreams moved by up to .024.
- CD against the transformer of vm-00132 compares one seed of each kind of life, and the model is not set apart from the rule (What it says).
- Which part of the net gives the fine heading was not looked into: no arm without the skips, with another window or with memory.
- No life has memory in its update. A life learns from the present tick alone.
- The lives' own-world sets begin after tick 62,200, the transformer's after 60,000: other stretches of the same world.
- The long dreams are a scratch count: a patch "like a food disc" is a solid bright patch that a square of 7 px fits into, "like a poison disc" what is left of the bright pixels that a square of 5 px fits into.
- A video or a strip shows a sample.

## Reproduction

```bash
cd visual-motor-agent/00140-dream-cnn
make runs CARD=1 ARMS="CD CP"; make runs CARD=0 ARMS="CN CS"     # two lives on a card, about 21 minutes
make runs CARD=0 ARMS="YCD YCS"                                    # CD and CS a second time
make runs CARD=1 SEED=2 ARMS="CD CP CS"
make score CARD=1; make score CARD=0 ARMS="YCD YCS"; make score CARD=1 SEED=2 ARMS="CD CP CS"
make table                    # the lives as vm-00132's (pred_show.py); SEED=2 ARMS="CD CP CS" for the second seed
make exam                     # the exam's drift tables beside vm-00120's OD
make images                   # images/errors.png, sheet.png, dream_reach.png, dreams.png, frozen_s2.png
make video                    # exp_00140/videos/cnn_life.mp4, cnn_dreams.mp4, cnn_whole_dreams.mp4; SEED=2 ARMS="CD CP CS": ..._s2.mp4
make test                     # tests/test_dream_cnn.py (15)
```

Scratch (not reproduced by the Makefile), in `exp_00140/scratch/`: `life140.py` and `gen140.py` (these tables from the lives' files and the scored files), `lockon140.py` (result 3), `tail140.py` (result 2's replay of the frozen tails), `long140.py` (the long dreams), `check140.py` (the numbers this report quotes, counted again from the files: 74 checks, none failed).

The whole dev suite with this experiment's code: 2,304 passed, 34 skipped.

Videos (not in the repository), in `exp_00140/videos/`: `cnn_life.mp4` (the world beside each life's picture: the first and last 160 ticks one by one, every 100th between), `cnn_dreams.mp4` (six true dreams of 60 ticks beside the world as it went on: CD, CP, CS), `cnn_whole_dreams.mp4` (three whole dreams of 200 ticks of CD); the same for seed 2 with `_s2` in the name (its last 160 ticks are after the freeze: the corrected lives out of step).

## Files

- `dev/dream_cnn.py`: the model (`Net`, `Model`, `pair`, `two_hot_loss`, `state_step`, `slide`), the life, the adapter `Watcher`, `score`.
- `dev/tests/test_dream_cnn.py` (15).
- `dev/pred_show.py`: `sheet --labels`.
- `00140-dream-cnn/Makefile`, `images/`.
