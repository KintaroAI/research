# vm-00141: A Slower World

**Date:** 2026-11-30
**Status:** Complete (seed 1, one run a life: a look, not a measurement)
**Source:** `exp/vm-00141` (code: `visual-motor-agent/dev/`)
**Outputs:** `~/data/research/visual-motor-agent/exp_00141/`
**Task plan:** [`../tasks/00154-slow-world.md`](../tasks/00154-slow-world.md)

## Goal

The owner, 2026-11-30: "we need a model to predict 100 ticks ahead, but we need to adjust it to time - where each tick takes around 1 or 2 ms. which means moving stuff in our worlds should move much slower"; and: "neuron fire resolution is about 1ms+1ms to cool off before it can fire again ... we can assume that in our virtual reality - 1 tick is around 1ms and adjust movements of objects accordingly - but I agree with your points that it will be almost still at that point and maybe slowing down a bit will allow us to estimate how model will adjust."

It is virtual time: nothing has to run in real time now. Today the food disc moves 1.5 px a tick and the poison disc .75. A thing a person can follow crosses the 64 px frame in about a second; at 1 ms a tick that is about .06 px a tick, 25 times slower than the food disc.

I had said what I expect of such a world: a dream rolled a tick at a time has nowhere to keep how far a disc is between two pixels; a window of 8 ticks shows almost no motion; a life has fewer events. I proposed a dial instead of a jump, judged at equal distance travelled, and the owner: "yes please".

So: the disc world slowed 4 and 16 times, the two models that watch it best so far (the transformer on patches, which is the universal model's form, and vm-00140's CNN that sees), and how their dreams hold a disc over the same distance as before.

Two things were added on the way, on the owner's words:

- "lets for 4x slower world add 4x longer window to camplare it with 1x speed": the world slowed 4 times with a window of 32 ticks, in both models.
- "does it makes sense to make transformer smaller to speed things up?": timed (section 12).

The owner's idea for later is not in this experiment: "we can add some sort of movement vectors to give model idea where each part of image is heading, but it can be done later".

## In short

**Corrected since (vm-00142, 2026-12-01).** The slowed lives below were young and each was run once. With a second run and a life of 240,000 ticks of the CNN slowed 4 times, every checkpoint scored: (1) "nothing for the CNN's food" from the window of 32 ticks was one run of each; three runs show a small gain at 60,000 ticks; (2) "a rolled tick loses as much as before" holds for the first 60,000 ticks, and with the window of 32 ticks and a longer life the CNN dreams the food as in the world not slowed (with the window of 8 ticks it levels off at about 5 ticks); (3) one checkpoint of this CNN swings by up to 4 ticks of the food's reach, so the single checkpoints quoted here ("9 ticks" not slowed) are samples: over six checkpoints the life not slowed holds the food for 7.8 ticks. What is said of the world slowed 16 times is not touched. See [`../00142-slow-longer-life/README.md`](../00142-slow-longer-life/README.md).

One run a life, seed 1: a look. A slowed life is shown every world tick and dreams every world tick; the measures read its dream at every 4th or 16th tick. So a "tick" of a dream below is the same distance travelled in every world. The ruler beside it is a straight line through the last two frames that are that far apart (4 or 16 world ticks in a slowed world).

- **Slowing the world breaks the dream, in both models, and more the slower it is.** The CNN that sees holds the exam's food for 9 dreamed ticks in the world not slowed, 4 slowed 4 times and 1 slowed 16 times (the ruler: 10 in each world), and the poison for 11, 4 and 2 (the ruler 13, 12 and 12). The transformer on patches holds the food for 5, 2 and 1 ticks and the poison for 5, 3 and 2. Slowed 16 times that is the floor: the last real frame held still holds the food for 1 tick and the poison for 2.
- **The dreamed discs are too slow, because a rolled tick loses as much as before.** A food disc on its course goes .939 of its true way in the CNN's dream in the world not slowed, .776 slowed 4 times and .336 slowed 16 times; in the transformer's .872, .480 and .059. Counted for one rolled tick, the CNN's food falls behind by .091, .084 and .062 px, where the disc moves 1.5, .375 and .094 px a tick; the transformer's by .192, .195 and .088. A disc stands in the dream once it moves less in a tick than the dream loses in one.
- **The owner's window 4 times longer (32 ticks for the world slowed 4 times): nothing for the CNN's food, a part of the transformer's food back.** The CNN holds the food for 4 ticks as with the window of 8 (not slowed: 9). It helps the slower disc: the poison is held for 6 ticks against 4 (not slowed: 11). My spread window (8 frames 4 ticks apart) does the same (4 and 6 ticks). The transformer holds the food for 4 ticks against 2 (not slowed: 5) and at dreamed tick 8 in .146 of the dreams against .064 (not slowed: .324), a third of the way back; its poison stays at 3 ticks (not slowed: 5). In the transformer a longer window is also four times the ticks learnt from at every update, and it runs 9.4 times slower.
- **What a window holds, and what a rolled dream can keep of it** (two counts without a model, on straight flights). Read once and carried on as numbers, a straight line through the first and the last of 8 consecutive world ticks keeps a food disc within 2 px at dreamed tick 8 in 1.000 of the cases slowed 4 times and in .664 slowed 16 times (the CNN's dream: .205 and .031). But a dream keeps only the frames it drew. The same line rolled a tick at a time, redrawing the disc with a hard edge, still holds the food slowed 4 times (.652 to 1.000 at tick 8, by how it reads and steps), and stalls slowed 16 times (.008 to .211), as the lives do.
- **So the limit differs with the speed.** Slowed 4 times neither the window nor the rolling forces what the dreams lose. Slowed 16 times with 8 consecutive ticks, rolling a sharp frame a tick at a time is itself the limit. Of what I had told the owner to expect, "nowhere to keep how far a disc is between two pixels" is what that count shows; "a window of 8 ticks shows almost no motion" was wrong (the real window shows it); and my first reading of the count in one go ("the window is not where the motion is lost"), which I had sent the owner, was too wide. An independent reader found that.
- **The slowed lives were still changing when they ended** (their own checkpoints, scored afterwards). Slowed 4 times the CNN's food goes .409, .592 and .776 of its way at 20,000, 40,000 and 60,000 ticks, its poison .145, .278 and .576. Its heading does not improve (off by .46 to .47 px a tick at the end, 24 to 28 degrees; not slowed 10 degrees). So the numbers above are where these lives stood after as many ticks as the lives not slowed, not where they level off.
- **After as much world time the life slowed 4 times is behind too.** A slowed life of 60,000 ticks has seen a quarter or a sixteenth of the world (2,115 and 557 turns of its food discs against 8,262). The CNN not slowed, read at 10,000 ticks of its life, already holds the food for 6 ticks, off its heading by .250 px a tick; the lives slowed 4 times, with 15,000 ticks of world time and six times the steps of learning, hold it for 4, off by .46 to .47. For the poison the slowed lives with a window over the same world time are about level with that young checkpoint (6 ticks against 6). No slowed life was run to the full world time of the others.
- **Rounding the dreamed frame is part of it for the slowest motion.** Fed back as expected values and not rounded (a test on the same weights), the dream slowed 16 times goes .621 of the food's way against .336 and, with the spread window, .632 of the poison's against .097. The discs are not held much longer for it, because they smear and their heading gets worse (the food's .740 px a tick against .514); slowed 4 times the food gains nothing. These nets never learnt from soft frames: it is a diagnosis, not a remedy.
- **The same on the lives' own discs** (the CNN's own food held for 9, 5 and 1 ticks, the transformer's for 5, 2 and 1): it is not the meeting with new discs.
- **A smaller transformer** (the owner's question): half the layers runs a little under twice as fast (1.8 and 1.9 times); half the width gains almost nothing at a window of 32 ticks (1.1 times); patches of 16 px, a quarter of the tokens, 6.2 times. Timed only, not scored.
- **For the owner's time model:** at 1 ms a tick the food disc would move about .06 px a tick: as little as the CNN's dream now loses in a rolled tick (.06 to .09 px) and a third of what the transformer's loses (.19). I expect the dream as it is built to stand still there, as it does slowed 16 times, and neither a longer window nor a longer life alone to mend that. A dream that is to carry so slow a thing needs one of three: somewhere to keep a part of a pixel (a state that is not a sharp frame; the owner's movement vectors would be one); a window spread over more world time that the model learns to use whole (the ruler rolled on 8 frames 16 ticks apart holds the disc when it draws its line through all of them); or not to be rolled a tick at a time.
- **Next, for the owner's word** (nothing started): a second run of the CNN slowed 4 times (the missing yardstick, 20 to 30 minutes) and a life slowed 4 times run to as much world time (240,000 ticks, about 75 minutes); then a dream that keeps a part of a pixel: the frame fed back soft with a loss on dreamed ticks, the code model in the slowed world, the owner's movement vectors.

## What was built

- **`env.slow = s`** (`dev/world/watch_world.py`, the disc world): every speed, the discs' and the dots', is divided by s. It is the same world in which a tick is s times less time: the food disc moves 1.5 px a tick not slowed, .375 slowed 4 times and .094 slowed 16 times; the poison disc .75, .188 and .047. Until a disc meets another, the slowed world at its tick s x k is where the world not slowed is at tick k; after a meeting the two part by a fraction of a pixel, so each slowing has an exam of its own with its own ruler.
- **An exam that counts in distance** (`dev/wm_measures.py`). `Exam(fine=s)` steps the slowed world s times between two recorded ticks and keeps every world tick beside them. `Fine(model, s)` shows the model every world tick (the last 64 x s of them) and lets it dream 16 x s world ticks; the measures get every s-th dreamed frame. So a "dreamed tick" in every table below is as much distance as a tick of the world not slowed, whatever the world, and the things held, the heading in px a tick, the pace and the ruler stand beside the numbers we have. `score` does this by itself for a life whose world has `env.slow`. Only the parts regular, course and drift are built for it.
- **`dev/dream_cnn.py`** (vm-00140's CNN):
  - `life --set env.slow=4`: a setting of the config's world.
  - `--stride k` (mine; with `--sees 1`): the window's 8 frames are k ticks apart (the newest, the one k ticks before it, and so on), so that the net is shown the same stretch of world time as before. It still gives the next tick's frame, and a dream still goes on tick by tick.
  - `--window 32`: the window was a setting already.
  - `score --horizon 16`, and `score --decode mean` (mine, added after the first results): the soft dream. Every pixel of a dreamed frame is its expected value in place of the sharp one, and it is fed back as it is, not rounded to a grey level.
  - The life's log now has a row for its last ticks.
- **Tests:** `tests/test_watch.py` (19: a slowed world is the world not slowed at every s-th tick until discs meet), `tests/test_dream_cnn.py` (18: the spread window, the exam of a slowed world through `Fine`, the soft dream, the log's last row), `tests/test_drift.py` (8: the tools that read an exam tick by tick, `borders`, `anchors`, `after_a_turn`, `strip` and `latent_wm.py place`, refuse a slowed world, `wm_measures.not_slowed`; added after the independent reading).

Checked on the owner's question ("could you checkk that currently world models are sync wick model's ticks - so it's not 2 things running in own ticks"): they share one clock. In `lifetime.py`, `dream_cnn.py`, `latent_wm.py` and the exam, one turn of the loop is one step of the world, one step of the model and one step of learning; the world waits for the model and uses no wall clock. Only the car world has a finer clock inside a tick (`env.frame_skip`).

## What was run

The disc world (`configs/W1_discs.json`: 2 food discs, 2 poison discs, 8 dots, a torus of 64 x 64) slowed 4 and 16 times. Seed 1, 60,000 ticks a life, one run each. A slowed life of 60,000 ticks is 15,000 or 3,750 ticks of world time.

| Life | Model | The world | The window | Whose |
|---|---|---|---|---|
| OD | the transformer on patches (2,166,178 parameters; vm-00120) | not slowed | 8 ticks | the reference |
| OD4, OD16 | the same | slowed 4 and 16 times | 8 ticks | the plan |
| OD4L | the same, `model.ctx = 32` (2,169,250 parameters) | slowed 4 times | 32 ticks | added: the owner's long window, the model mine |
| CS | the CNN that sees (964,896 parameters; vm-00140) | not slowed | 8 ticks | the reference |
| CS4, CS16 | the same | slowed 4 and 16 times | 8 ticks | the plan |
| CS4w, CS16w | the same, `--stride 4` and `--stride 16` | slowed 4 and 16 times | 8 frames 4 and 16 ticks apart | mine |
| CS4L | the same, `--window 32` (971,808 parameters) | slowed 4 times | 32 ticks | added: the owner's long window |

The CNN lives are vm-00140's CS (`--tok 0 --extra 0 --sees 1`): shown real frames, a step of learning a tick on the newest window, no memory in the update. The transformer's lives have their usual update (the newest window and 7 from memory).

**Scored** (`make score`, `make soft`, `make young`, `make ages`), every dream with `pair` unless said:

- the working set of each world's exam (256 starts) and each life's own world after its end (64 starts): 64 x s real world ticks shown, 16 x s dreamed, the parts regular, course and drift;
- the CNN lives again with the soft dream (the same weights);
- vm-00140's CS at 10,000 and 20,000 ticks of its life (as much world time as a life slowed 4 times has at 60,000 is 15,000 ticks), with 16 dreamed ticks;
- every slowed life at 20,000 and 40,000 ticks of its own life (mine, added after a first reading of the results).

**Counted without a model** (scratch, no card): the turns a life of 60,000 ticks sees in each world (`meet141.py`); what a ruler through a window's own frames would hold, carried on in one go (`window141.py`); and the same ruler rolled a tick at a time, keeping only its sharp frames (`rolled141.py`, added after the independent reading).

**Timed** after the owner's question ("does it makes sense to make transformer smaller to speed things up?"): seven runs of 300 to 400 ticks of the transformer in the world slowed 4 times, alone on the RTX 3090 (`make timing`).

## Results

One run a life, seed 1: a look. A "dreamed tick" is a tick of the world not slowed in every table (4 or 16 rolled world ticks in the slowed worlds). "Held" is the reader's: a disc found within 2 px of its true place, whatever its size. The rows of the ruler and of the last frame held still are each world's own; the ruler goes through the last two recorded frames, which in a slowed world are 4 or 16 world ticks apart.

The only yardstick at hand is of the world not slowed: two runs of one life of the CNN (vm-00140's CS and its second run) differ on the exam by a tick of either reach, .053 of the food held at tick 8, .018 of the poison, .032 of the food's heading and .012 of its pace; the transformer's two runs by a tick of either reach and .021 to .033 of the food's heading (vm-00139). There is none for a slowed world, where the lives were still changing fast at their end (section 7).

| The yardstick, two runs of one life of the CNN in the world not slowed (vm-00140; the exam) | CS | CS, its second run |
|---|---|---|
| One tick of the world not slowed ahead: skill against copy | .257 | .262 |
| The food held at dreamed tick 8, every disc | .615 | .668 |
| The food held in most dreams for, ticks | 9 | 10 |
| The poison held at dreamed tick 8, every disc | .729 | .711 |
| The poison held in most dreams for, ticks | 11 | 10 |
| The food on its course: off its heading by, px a tick (rms) | .217 | .185 |
| The food on its course: share of the true way gone | .939 | .951 |
| The poison on its course: off its heading by, px a tick (rms) | .156 | .159 |
| The poison on its course: share of the true way gone | .888 | .887 |

### 1. What a slowed life sees

| A life of 60,000 ticks in the disc world of seed 1 | not slowed | slowed 4 times | slowed 16 times |
|---|---|---|---|
| Turns of its 2 food discs | 8,262 | 2,115 | 557 |
| Turns of its 2 poison discs | 4,881 | 1,268 | 344 |
| Ticks a food disc flies between two turns | 15 | 57 | 215 |
| Ticks a poison disc flies between two turns | 25 | 95 | 349 |
| Frame widths a food disc and a poison disc travel | 1,406 and 703 | 352 and 176 | 88 and 44 |

A life of the same number of ticks sees a quarter and a sixteenth of the world: 2,115 and 557 turns of its food discs against 8,262. Between two turns a food disc flies 15 ticks in the world not slowed and 57 and 215 in the slowed ones, so a window of 8 ticks there rarely holds a turn.

### 2. The CNN that sees, on the exam

| The exam, the CNN that sees (256 starts; a dreamed tick is a tick of the world not slowed) | CS, not slowed (vm-00140) | CS4, slowed 4 | CS16, slowed 16 | CS4w, slowed 4, window spread | CS16w, slowed 16, window spread | CS4L, slowed 4, window 32 |
|---|---|---|---|---|---|---|
| One tick of the world not slowed ahead: skill against copy | .257 | .267 | .069 | .331 | .144 | .390 |
| The food held at dreamed tick 4, every disc | .873 | .611 | .113 | .631 | .238 | .604 |
| The food held at dreamed tick 8, every disc | .615 | .234 | .039 | .201 | .064 | .236 |
| The food held at dreamed tick 16, every disc | .193 | .057 | .016 | .062 | .012 | .064 |
| The food held in most dreams for, ticks | 9 | 4 | 1 | 4 | 2 | 4 |
| A ruler through the last 2 recorded frames of that world holds the food for, ticks | 10 | 10 | 10 | 10 | 10 | 10 |
| The last real frame held still holds the food for, ticks | 1 | 1 | 1 | 1 | 1 | 1 |
| The last real frame held still: the food held at tick 8 | .008 | .008 | .012 | .008 | .012 | .008 |
| The poison held at dreamed tick 4, every disc | .949 | .674 | .076 | .775 | .143 | .809 |
| The poison held at dreamed tick 8, every disc | .729 | .227 | .021 | .344 | .027 | .377 |
| The poison held at dreamed tick 16, every disc | .326 | .049 | .012 | .080 | .016 | .074 |
| The poison held in most dreams for, ticks | 11 | 4 | 2 | 6 | 3 | 6 |
| A ruler through the last 2 recorded frames of that world holds the poison for, ticks | 13 | 12 | 12 | 12 | 12 | 12 |
| The last real frame held still holds the poison for, ticks | 2 | 2 | 2 | 2 | 2 | 2 |
| The last real frame held still: the poison held at tick 8 | .023 | .018 | .018 | .018 | .018 | .018 |
| The dream beats copy and the mean frame for, ticks | 14 | 7 | 4 | 8 | 4 | 7 |
| The dream at tick 8: skill against copy | .624 | .293 | −.016 | .382 | .064 | .357 |
| The food on its course: off its heading by, px a tick (rms) | .217 | .469 | .514 | .458 | .429 | .461 |
| The food on its course: its heading off by, degrees (rms) | 10.4 | 27.1 | 47.2 | 23.7 | 34.7 | 27.8 |
| The food on its course: share of the true way gone | .939 | .776 | .336 | .808 | .426 | .770 |
| The food on its course: held within 2 px at dreamed tick 8 | .694 | .237 | .029 | .215 | .029 | .248 |
| The food on its course: found at dreamed tick 8, of | 294 of 294 | 269 of 270 | 257 of 279 | 269 of 270 | 270 of 279 | 270 of 270 |
| The food on its course: to the side at the first dreamed tick, px (rms) | .319 | .346 | .645 | .363 | .537 | .348 |
| The food on its course: behind at the first dreamed tick, px | .046 | .221 | .861 | .250 | .623 | .222 |
| The ruler's food on its course: off its heading by, px a tick | .078 | .077 | .077 | .077 | .077 | .077 |
| The poison on its course: off its heading by, px a tick (rms) | .156 | .340 | .076 | .240 | .089 | .277 |
| The poison on its course: its heading off by, degrees (rms) | 16.2 | 50.3 | 97.3 | 30.9 | 65.5 | 32.8 |
| The poison on its course: share of the true way gone | .888 | .576 | .022 | .684 | .097 | .784 |
| The poison on its course: held within 2 px at dreamed tick 8 | .769 | .174 | .000 | .323 | .003 | .400 |
| The poison on its course: found at dreamed tick 8, of | 342 of 342 | 310 of 310 | 333 of 333 | 310 of 310 | 333 of 333 | 310 of 310 |
| The poison on its course: to the side at the first dreamed tick, px (rms) | .287 | .367 | .306 | .373 | .216 | .361 |
| The poison on its course: behind at the first dreamed tick, px | .080 | .114 | .726 | .107 | .587 | .037 |
| The ruler's poison on its course: off its heading by, px a tick | .098 | .093 | .088 | .093 | .088 | .093 |
| Bright pixels of a frame at dreamed tick 16 | 804 | 820 | 797 | 805 | 779 | 813 |
| The world's bright pixels at that tick | 694 | 695 | 695 | 695 | 695 | 695 |

![How far a dreamed disc on its course is behind and to the side, by dreamed tick: the CNN that sees in the world not slowed, slowed 4 times (window 8 and window 32) and slowed 16 times (window 8 and its frames spread)](images/drift_cnn.png)

*The exam's discs on their course. The reader looks no further than 8 px, so a line that flattens near 8 px behind is a disc left behind, not one that stopped falling back.*

- **The dial.** The food is held in most dreams for 9 ticks in the world not slowed, 4 slowed 4 times and 1 slowed 16 times (the ruler 10 in each world); the poison for 11, 4 and 2 (the ruler 13, 12 and 12). At dreamed tick 8 the food is held in .615, .234 and .039 of the dreams and the poison in .729, .227 and .021.
- **Slowed 16 times the dream is at the floor.** The last real frame held still holds the food for 1 tick and the poison for 2 in every world, and at tick 8 it "holds" .008 to .012 of the food discs and .018 to .023 of the poison discs.
- **How it fails: the dreamed disc is too slow, and off its heading.** A food disc on its course goes .939 of its true way in the world not slowed, .776 slowed 4 times and .336 slowed 16 times; a poison disc .888, .576 and .022. The food's heading is off by 10.4, 27.1 and 47.2 degrees (.217, .469 and .514 px a tick). The discs are not lost: at tick 8 the reader finds 269 of 270 food discs slowed 4 times and 257 of 279 slowed 16 times.
- **A small heading error in px can be a disc that stands.** Slowed 16 times the poison's heading is off by only .076 px a tick, because the dreamed disc hardly moves (.022 of its way; as an angle it is off by 97 degrees). Read the pace first.
- **A window over the same stretch of world time** (the owner's window of 32 ticks, and my 8 frames 4 ticks apart) **changes nothing for the food and helps the poison.** Slowed 4 times the food is held for 4 ticks with all three windows, at tick 8 in .234 (8 ticks), .201 (spread) and .236 (32 ticks) of the dreams, off its heading by .469, .458 and .461 px a tick, with .776, .808 and .770 of its way gone. The poison is held for 6 and 6 ticks against 4, at tick 8 in .344 and .377 of the dreams against .227, with .684 and .784 of its way gone against .576. The CNN's update is one next frame a tick whatever its window, so this is what the net is shown and not more learning. It is one run of lives that were still changing fast (section 7).
- **Slowed 16 times the spread window moves the dream a little:** the food goes .426 of its way against .336 and the poison .097 against .022. In ticks held it is 2 against 1 and 3 against 2: one tick, which is what two runs of one life differ by.
- **One tick of the world not slowed ahead** (4 or 16 rolled world ticks) the skill against copy is .257 not slowed, .267, .331 and .390 slowed 4 times and .069 and .144 slowed 16 times. The life not slowed had .417 and .436 at 10,000 and 20,000 ticks (section 6): its frames of new discs get worse as it lives (vm-00140). The slowed lives' were still rising at their end (.136, .209 and .267 for CS4 at 20,000, 40,000 and 60,000 ticks).

### 3. The transformer on patches, on the exam

| The exam, the transformer on patches (256 starts; a dreamed tick is a tick of the world not slowed) | OD, not slowed (vm-00120) | OD4, slowed 4 | OD16, slowed 16 | OD4L, slowed 4, window 32 |
|---|---|---|---|---|
| One tick of the world not slowed ahead: skill against copy | .355 | .279 | .025 | .295 |
| The food held at dreamed tick 4, every disc | .676 | .271 | .018 | .588 |
| The food held at dreamed tick 8, every disc | .324 | .064 | .016 | .146 |
| The food held at dreamed tick 16, every disc | .084 | .023 | .010 | .025 |
| The food held in most dreams for, ticks | 5 | 2 | 1 | 4 |
| A ruler through the last 2 recorded frames of that world holds the food for, ticks | 10 | 10 | 10 | 10 |
| The last real frame held still holds the food for, ticks | 1 | 1 | 1 | 1 |
| The last real frame held still: the food held at tick 8 | .008 | .008 | .012 | .008 |
| The poison held at dreamed tick 4, every disc | .734 | .221 | .043 | .406 |
| The poison held at dreamed tick 8, every disc | .336 | .020 | .020 | .035 |
| The poison held at dreamed tick 16, every disc | .096 | .014 | .010 | .016 |
| The poison held in most dreams for, ticks | 5 | 3 | 2 | 3 |
| A ruler through the last 2 recorded frames of that world holds the poison for, ticks | 13 | 12 | 12 | 12 |
| The last real frame held still holds the poison for, ticks | 2 | 2 | 2 | 2 |
| The last real frame held still: the poison held at tick 8 | .023 | .018 | .018 | .018 |
| The dream beats copy and the mean frame for, ticks | 9 | 5 | 4 | 6 |
| The dream at tick 8: skill against copy | .453 | .137 | .024 | .261 |
| The food on its course: off its heading by, px a tick (rms) | .391 | .451 | .058 | .393 |
| The food on its course: its heading off by, degrees (rms) | 18.6 | 38.9 | 51.6 | 23.8 |
| The food on its course: share of the true way gone | .872 | .480 | .059 | .696 |
| The food on its course: held within 2 px at dreamed tick 8 | .344 | .041 | .000 | .130 |
| The food on its course: found at dreamed tick 8, of | 293 of 294 | 267 of 270 | 279 of 279 | 269 of 270 |
| The food on its course: to the side at the first dreamed tick, px (rms) | .426 | .488 | .178 | .399 |
| The food on its course: behind at the first dreamed tick, px | .176 | .302 | 1.486 | .206 |
| The ruler's food on its course: off its heading by, px a tick | .078 | .077 | .077 | .077 |
| The poison on its course: off its heading by, px a tick (rms) | .292 | .170 | .065 | .186 |
| The poison on its course: its heading off by, degrees (rms) | 41.7 | 77.6 | 101.5 | 59.0 |
| The poison on its course: share of the true way gone | .687 | .111 | .014 | .230 |
| The poison on its course: held within 2 px at dreamed tick 8 | .377 | .000 | .000 | .010 |
| The poison on its course: found at dreamed tick 8, of | 342 of 342 | 310 of 310 | 333 of 333 | 310 of 310 |
| The poison on its course: to the side at the first dreamed tick, px (rms) | .366 | .333 | .143 | .360 |
| The poison on its course: behind at the first dreamed tick, px | .159 | .463 | .755 | .343 |
| The ruler's poison on its course: off its heading by, px a tick | .098 | .093 | .088 | .093 |
| Bright pixels of a frame at dreamed tick 16 | 800 | 780 | 695 | 798 |
| The world's bright pixels at that tick | 694 | 695 | 695 | 695 |

![How far a dreamed disc on its course is behind and to the side, by dreamed tick: the transformer on patches in the world not slowed, slowed 4 times (window 8 and window 32) and slowed 16 times](images/drift_uni.png)

- **The dial.** The food is held for 5 ticks in the world not slowed, 2 slowed 4 times and 1 slowed 16 times; the poison for 5, 3 and 2 (the last frame held still: 1 and 2). At dreamed tick 4 the food is held in .676, .271 and .018 of the dreams.
- **Its dreamed discs slow down more than the CNN's.** Slowed 4 times a food disc on its course goes .480 of its true way (the CNN .776; not slowed .872 and .939) and a poison disc .111 (the CNN .576; not slowed .687 and .888). In ticks held the two lose about the same share (2 of 5, 4 of 9).
- **Slowed 16 times its dream stands still.** A food disc goes .059 of its way and a poison disc .014. After the first dreamed tick (16 rolled world ticks) the food is 1.486 px behind, of the 1.5 px it should have gone, and the skill against copy is .025: the dream is nearly the last frame held.
- **With the window of 32 ticks a part comes back, more of the food than of the poison.** Slowed 4 times the food is held for 4 ticks (2 with the window of 8; 5 not slowed) and at tick 4 in .588 of the dreams (.271; .676); it goes .696 of its way (.480; .872) and its heading is off by 23.8 degrees (38.9; 18.6). At tick 8 it is held in .146 of the dreams (.064; .324): a third of the way back. The poison is held for 3 ticks as with the window of 8 (5 not slowed) and goes .230 of its way (.111; .687).
- **In the transformer a longer window is also more learning.** Its update is the newest window and 7 from memory, so a window of 32 ticks is four times the ticks learnt from at every update. In vm-00139 the window of 16 alone, with twice the learning, held the food for 7 ticks in the world not slowed (seed 1) where the window of 8 holds it for 5, and that was not set apart from more learning either. So the fair reference for this life would be a life not slowed with as much learning an update, which was not run.

### 4. For every tick a dream rolls

The same numbers, counted for one rolled tick: the steady error of the first 8 dreamed ticks divided by the world ticks in one (1, 4 or 16). Arithmetic on the tables above.

| For every tick a dream rolls (the exam's discs on their course; the steady error of the first 8 dreamed ticks, divided by the world ticks in one) | OD, not slowed (vm-00120) | OD4, slowed 4 | OD4L, slowed 4, window 32 | OD16, slowed 16 | CS, not slowed (vm-00140) | CS4, slowed 4 | CS4w, slowed 4, window spread | CS4L, slowed 4, window 32 | CS16, slowed 16 | CS16w, slowed 16, window spread |
|---|---|---|---|---|---|---|---|---|---|---|
| The food moves, px a world tick | 1.500 | .375 | .375 | .094 | 1.500 | .375 | .375 | .375 | .094 | .094 |
| The dreamed food falls behind by, px a rolled tick | .192 | .195 | .114 | .088 | .091 | .084 | .072 | .086 | .062 | .054 |
| The dreamed food goes to the side by, px a rolled tick (rms) | .391 | .113 | .098 | .004 | .217 | .117 | .114 | .115 | .032 | .027 |
| The poison moves, px a world tick | .750 | .187 | .187 | .047 | .750 | .187 | .187 | .187 | .047 | .047 |
| The dreamed poison falls behind by, px a rolled tick | .235 | .167 | .144 | .046 | .084 | .080 | .059 | .040 | .046 | .042 |
| The dreamed poison goes to the side by, px a rolled tick (rms) | .292 | .042 | .046 | .004 | .156 | .085 | .060 | .069 | .005 | .006 |

- **Along its course a dream loses about as much at every rolled tick, whatever the world's speed.** The CNN's food falls behind by .091 px a rolled tick in the world not slowed, .084 slowed 4 times and .062 slowed 16 times, where the disc moves 1.5, .375 and .094 px a tick. The transformer's falls behind by .192, .195 and .088. So a slower world did not make a rolled tick more exact along the course, and a disc stands in the dream once it moves less in a tick than the dream loses in one.
- **To the side a rolled tick does get finer, by less than the slowing:** the CNN's food goes to the side by .217, .117 and .032 px a rolled tick, 1.9 and 6.8 times finer where 4 and 16 times were needed to stay level. The last of these is of a disc that hardly moves.
- **The windows over the same world time:** the CNN's poison falls behind by .059 (spread) and .040 px a rolled tick (32 ticks) against .080; the transformer's food by .114 with the window of 32 against .195.

### 5. What is in a window, and what a rolled dream can keep of it

Two counts without a model, both over the exam's discs on a straight flight (their course the same through the last 9 recorded ticks, longer than every window here). The lives' dreams are counted again over the same discs.

**In one go** (`window141.py`). The exam's ruler goes through two recorded frames, which a window of 8 consecutive ticks in a slowed world does not hold. So: the same exam with every world tick recorded, and a straight line through a disc's places as the first and the last frame of a window show them (the centroid of the pixels it covers), carried on for 16 ticks of the world not slowed.

| The world not slowed (the exam's discs on a straight flight: food 133, poison 202 at tick 8; 74 and 126 at tick 16) | the food: off its heading by, px a tick (rms) | the food: share of the true way gone | the food: within 2 px at tick 8 | the food: within 2 px at tick 16 | the poison: off its heading by, px a tick (rms) | the poison: share of the true way gone | the poison: within 2 px at tick 8 | the poison: within 2 px at tick 16 |
|---|---|---|---|---|---|---|---|---|
| The exam's ruler: 2 ticks next to each other | .077 | .996 | .985 | .838 | .101 | 1.000 | .946 | .603 |
| A ruler through the first and the last of a window of 8 ticks | .017 | .999 | 1.000 | 1.000 | .022 | 1.003 | 1.000 | 1.000 |
| CS: its dream | .218 | .927 | .677 | .270 | .155 | .884 | .762 | .333 |
| OD: its dream | .388 | .865 | .331 | .108 | .293 | .702 | .406 | .127 |

| The world slowed 4 times (the exam's discs on a straight flight: food 132, poison 191 at tick 8; 83 and 137 at tick 16) | the food: off its heading by, px a tick (rms) | the food: share of the true way gone | the food: within 2 px at tick 8 | the food: within 2 px at tick 16 | the poison: off its heading by, px a tick (rms) | the poison: share of the true way gone | the poison: within 2 px at tick 8 | the poison: within 2 px at tick 16 |
|---|---|---|---|---|---|---|---|---|
| A ruler through 2 world ticks next to each other | .263 | 1.017 | .288 | .048 | .252 | 1.021 | .314 | .080 |
| A ruler through the first and the last of a window of 8 world ticks | .048 | 1.002 | 1.000 | .964 | .054 | .998 | .995 | .927 |
| A ruler through the first and the last of a window of 32 world ticks | .014 | 1.002 | 1.000 | 1.000 | .019 | .998 | 1.000 | 1.000 |
| A ruler through the first and the last of 8 frames 4 ticks apart (the spread window) | .016 | 1.002 | 1.000 | 1.000 | .021 | .999 | 1.000 | 1.000 |
| The exam's ruler: 2 frames 4 ticks apart | .072 | 1.005 | 1.000 | .795 | .093 | .996 | .927 | .599 |
| CS4: its dream | .520 | .738 | .205 | .060 | .336 | .547 | .157 | .015 |
| CS4w: its dream | .473 | .779 | .212 | .072 | .231 | .646 | .288 | .044 |
| CS4L: its dream | .494 | .730 | .182 | .060 | .268 | .764 | .393 | .102 |
| OD4: its dream | .441 | .449 | .038 | .012 | .156 | .108 | .000 | .007 |
| OD4L: its dream | .395 | .689 | .136 | .012 | .185 | .252 | .010 | .000 |

| The world slowed 16 times (the exam's discs on a straight flight: food 128, poison 205 at tick 8; 74 and 122 at tick 16) | the food: off its heading by, px a tick (rms) | the food: share of the true way gone | the food: within 2 px at tick 8 | the food: within 2 px at tick 16 | the poison: off its heading by, px a tick (rms) | the poison: share of the true way gone | the poison: within 2 px at tick 8 | the poison: within 2 px at tick 16 |
|---|---|---|---|---|---|---|---|---|
| A ruler through 2 world ticks next to each other | .584 | 1.020 | .055 | .000 | .493 | .983 | .088 | .041 |
| A ruler through the first and the last of a window of 8 world ticks | .182 | 1.014 | .664 | .297 | .172 | 1.025 | .610 | .262 |
| A ruler through the first and the last of a window of 32 world ticks | .046 | 1.001 | 1.000 | .959 | .052 | 1.002 | 1.000 | .959 |
| A ruler through the first and the last of 8 frames 16 ticks apart (the spread window) | .018 | 1.001 | 1.000 | 1.000 | .020 | 1.001 | 1.000 | 1.000 |
| The exam's ruler: 2 frames 16 ticks apart | .077 | 1.001 | .977 | .797 | .092 | 1.003 | .976 | .656 |
| CS16: its dream | .466 | .298 | .031 | .014 | .070 | .019 | .000 | .000 |
| CS16w: its dream | .422 | .392 | .016 | .000 | .074 | .095 | .005 | .000 |
| OD16: its dream | .062 | .061 | .000 | .014 | .068 | .018 | .000 | .000 |

**Rolled a tick at a time** (`rolled141.py`; added after the independent reading of this report, which showed that the count above is not something a dream can do: it reads the real window once and carries a place and a speed on as numbers). This ruler keeps nothing but its window of sharp frames, as a dream does. At every world tick it reads the disc's place in the frames of its window, draws the disc one tick on with a hard edge, as the world draws it, and slides. It goes one tick on by the first and the last frame, or by a straight line through every frame of the window; it reads a place by the centroid, or by a finer reader (the middle of all the centres that would draw exactly those pixels).

| The world not slowed: the ruler rolled a tick at a time (the exam's discs on a straight flight: food 133, poison 202 at tick 8) | the food: off its heading by, px a tick (rms) | the food: share of the true way gone | the food: within 2 px at tick 8 | the food: within 2 px at tick 16 | the poison: off its heading by, px a tick (rms) | the poison: share of the true way gone | the poison: within 2 px at tick 8 | the poison: within 2 px at tick 16 |
|---|---|---|---|---|---|---|---|---|
| Rolled, a window of 8 ticks, the place read by the centroid, one tick on by the first and the last frame | .037 | .997 | 1.000 | .973 | .048 | 1.009 | 1.000 | .944 |
| Rolled, a window of 8 ticks, the place read by the centroid, one tick on by a line through every frame | .024 | .999 | 1.000 | 1.000 | .026 | 1.004 | 1.000 | 1.000 |
| Rolled, a window of 8 ticks, the place read by the finer reader, one tick on by the first and the last frame | .019 | .999 | 1.000 | 1.000 | .025 | .998 | 1.000 | 1.000 |
| Rolled, a window of 8 ticks, the place read by the finer reader, one tick on by a line through every frame | .012 | 1.001 | 1.000 | 1.000 | .015 | .999 | 1.000 | 1.000 |
| Rolled, a window of 8 ticks, the finer reader, a line through every frame, the poison read from the cells a frame shows | – | – | – | – | .032 | 1.005 | 1.000 | .992 |
| In one go, the exam's ruler (2 frames next to each other), the poison read from the cells a frame shows (centroid) | – | – | – | – | .153 | .976 | .688 | .230 |
| In one go, a window of 8 ticks, the poison read from the cells a frame shows (centroid) | – | – | – | – | .043 | 1.005 | 1.000 | 1.000 |

| The world slowed 4 times: the ruler rolled a tick at a time (the exam's discs on a straight flight: food 132, poison 191 at tick 8) | the food: off its heading by, px a tick (rms) | the food: share of the true way gone | the food: within 2 px at tick 8 | the food: within 2 px at tick 16 | the poison: off its heading by, px a tick (rms) | the poison: share of the true way gone | the poison: within 2 px at tick 8 | the poison: within 2 px at tick 16 |
|---|---|---|---|---|---|---|---|---|
| Rolled, a window of 8 world ticks, the place read by the centroid, one tick on by the first and the last frame | .183 | .947 | .652 | .229 | .117 | .494 | .204 | .044 |
| Rolled, a window of 8 world ticks, the place read by the centroid, one tick on by a line through every frame | .120 | .985 | .917 | .470 | .147 | .895 | .791 | .219 |
| Rolled, a window of 8 world ticks, the place read by the finer reader, one tick on by the first and the last frame | .090 | .997 | .924 | .518 | .108 | 1.028 | .869 | .365 |
| Rolled, a window of 8 world ticks, the place read by the finer reader, one tick on by a line through every frame | .054 | .998 | 1.000 | .843 | .067 | 1.001 | .995 | .664 |
| Rolled, a window of 8 world ticks, the finer reader, a line through every frame, the poison read from the cells a frame shows | – | – | – | – | .145 | .872 | .634 | .124 |
| Rolled, a window of 32 world ticks, the place read by the centroid, one tick on by the first and the last frame | .114 | .973 | .924 | .566 | .093 | .729 | .581 | .197 |
| Rolled, a window of 32 world ticks, the place read by the centroid, one tick on by a line through every frame | .014 | .999 | 1.000 | 1.000 | .027 | .995 | 1.000 | .993 |
| Rolled, a window of 32 world ticks, the place read by the finer reader, one tick on by the first and the last frame | .042 | .998 | 1.000 | .940 | .047 | .999 | .990 | .905 |
| Rolled, a window of 32 world ticks, the place read by the finer reader, one tick on by a line through every frame | .007 | .999 | 1.000 | 1.000 | .009 | 1.001 | 1.000 | 1.000 |
| Rolled, a window of 32 world ticks, the finer reader, a line through every frame, the poison read from the cells a frame shows | – | – | – | – | .024 | .997 | 1.000 | 1.000 |
| Rolled, 8 frames 4 ticks apart (the spread window), the place read by the centroid, one tick on by the first and the last frame | .118 | .972 | .917 | .494 | .092 | .714 | .581 | .270 |
| Rolled, 8 frames 4 ticks apart (the spread window), the place read by the centroid, one tick on by a line through every frame | .017 | .998 | 1.000 | 1.000 | .032 | .986 | 1.000 | .985 |
| Rolled, 8 frames 4 ticks apart (the spread window), the place read by the finer reader, one tick on by the first and the last frame | .043 | .997 | 1.000 | .940 | .048 | .995 | .990 | .876 |
| Rolled, 8 frames 4 ticks apart (the spread window), the place read by the finer reader, one tick on by a line through every frame | .009 | .999 | 1.000 | 1.000 | .011 | 1.002 | 1.000 | 1.000 |
| Rolled, 8 frames 4 ticks apart (the spread window), the finer reader, a line through every frame, the poison read from the cells a frame shows | – | – | – | – | .031 | .986 | 1.000 | .978 |
| In one go, the exam's ruler (2 frames 4 ticks apart), the poison read from the cells a frame shows (centroid) | – | – | – | – | .154 | .992 | .660 | .263 |
| In one go, a window of 8 world ticks, the poison read from the cells a frame shows (centroid) | – | – | – | – | .104 | .997 | .880 | .584 |

| The world slowed 16 times: the ruler rolled a tick at a time (the exam's discs on a straight flight: food 128, poison 205 at tick 8) | the food: off its heading by, px a tick (rms) | the food: share of the true way gone | the food: within 2 px at tick 8 | the food: within 2 px at tick 16 | the poison: off its heading by, px a tick (rms) | the poison: share of the true way gone | the poison: within 2 px at tick 8 | the poison: within 2 px at tick 16 |
|---|---|---|---|---|---|---|---|---|
| Rolled, a window of 8 world ticks, the place read by the centroid, one tick on by the first and the last frame | .112 | .089 | .008 | .000 | .040 | .026 | .000 | .000 |
| Rolled, a window of 8 world ticks, the place read by the centroid, one tick on by a line through every frame | .120 | .177 | .031 | .014 | .047 | .048 | .000 | .000 |
| Rolled, a window of 8 world ticks, the place read by the finer reader, one tick on by the first and the last frame | .414 | .663 | .078 | .014 | .123 | .108 | .000 | .000 |
| Rolled, a window of 8 world ticks, the place read by the finer reader, one tick on by a line through every frame | .318 | .868 | .211 | .041 | .103 | .185 | .015 | .000 |
| Rolled, a window of 8 world ticks, the finer reader, a line through every frame, the poison read from the cells a frame shows | – | – | – | – | .048 | .056 | .000 | .000 |
| Rolled, a window of 32 world ticks, the place read by the centroid, one tick on by the first and the last frame | .075 | .110 | .008 | .000 | .033 | .024 | .000 | .000 |
| Rolled, a window of 32 world ticks, the place read by the centroid, one tick on by a line through every frame | .130 | .957 | .883 | .419 | .149 | .695 | .439 | .041 |
| Rolled, a window of 32 world ticks, the place read by the finer reader, one tick on by the first and the last frame | .100 | .596 | .352 | .135 | .010 | .033 | .000 | .000 |
| Rolled, a window of 32 world ticks, the place read by the finer reader, one tick on by a line through every frame | .036 | .997 | 1.000 | .973 | .069 | .956 | .980 | .697 |
| Rolled, a window of 32 world ticks, the finer reader, a line through every frame, the poison read from the cells a frame shows | – | – | – | – | .112 | .566 | .278 | .033 |
| Rolled, 8 frames 16 ticks apart (the spread window), the place read by the centroid, one tick on by the first and the last frame | .087 | .138 | .008 | .000 | .031 | .025 | .000 | .000 |
| Rolled, 8 frames 16 ticks apart (the spread window), the place read by the centroid, one tick on by a line through every frame | .025 | .986 | 1.000 | 1.000 | .031 | .970 | 1.000 | .992 |
| Rolled, 8 frames 16 ticks apart (the spread window), the place read by the finer reader, one tick on by the first and the last frame | .053 | .573 | .414 | .203 | .010 | .037 | .005 | .000 |
| Rolled, 8 frames 16 ticks apart (the spread window), the place read by the finer reader, one tick on by a line through every frame | .009 | .998 | 1.000 | 1.000 | .011 | .983 | 1.000 | 1.000 |
| Rolled, 8 frames 16 ticks apart (the spread window), the finer reader, a line through every frame, the poison read from the cells a frame shows | – | – | – | – | .036 | .956 | 1.000 | .967 |
| In one go, the exam's ruler (2 frames 16 ticks apart), the poison read from the cells a frame shows (centroid) | – | – | – | – | .156 | .995 | .634 | .221 |
| In one go, a window of 8 world ticks, the poison read from the cells a frame shows (centroid) | – | – | – | – | .254 | 1.024 | .341 | .131 |

- **In one go every window gives the course.** Slowed 4 times the line through the first and the last of 8 consecutive world ticks keeps a food disc within 2 px at tick 8 in 1.000 of the cases and at tick 16 in .964, off its heading by .048 px a tick. Slowed 16 times it keeps it in .664 and .297, off by .182; through a window of 32 ticks in 1.000 and .959; through 8 frames 16 ticks apart in 1.000 and 1.000. Two world ticks next to each other are a poor ruler (slowed 4 times off by .263 px a tick, .288 at tick 8; slowed 16 times .584 and .055) that keeps the pace on average (1.017 and 1.020).
- **Rolled, not slowed and slowed 4 times, the ruler still holds the food far longer than any dream.** Not slowed it holds every food disc at tick 8 by either reader and either way of stepping (the CNN's dream .677, the transformer's .331). Slowed 4 times with 8 consecutive ticks it holds the food at tick 8 in .652 to 1.000 of the cases and at tick 16 in .229 to .843 (the CNN's dreams .182 to .212 and .060 to .072; the transformer's .038 and .136 at tick 8).
- **Rolled, slowed 16 times with 8 consecutive ticks, the ruler stalls as the lives do.** It holds the food at tick 8 in .008 to .211 of the cases (the CNN's dream .031); read by the centroid it goes .089 and .177 of the food's way (the CNN .298). A disc that goes .094 px a tick leaves almost no trace in a frame with a hard edge, and what the real window gave of its course is gone within a few rolled ticks.
- **A longer or a spread window helps a rolled ruler only if it draws its line through the whole window.** Slowed 16 times, stepping on from its newest frame it holds the food at tick 8 in .008 to .414 of the cases with either of the two windows; by a line through every frame in .883 to 1.000.
- **The slower disc meets this limit sooner.** Slowed 4 times the poison goes .19 px a tick: rolled on 8 consecutive ticks, read by the centroid and stepped by the first and the last frame, the ruler goes .494 of its way and holds it at tick 8 in .204 of the cases; with the window of 32 in .581, and by a line through every frame of that window in 1.000. The CNN's poison is the one thing its longer windows helped (section 2).
- **So what limits the dream differs with the speed.** Not slowed, and for the food slowed 4 times, a sharp dream rolled on 8 frames could hold the disc to tick 8 and beyond: what the lives lose there is neither the window's nor the rolling's doing. Slowed 16 times with 8 consecutive ticks, rolling a sharp frame a tick at a time is itself the limit, with a perfect reader.
- **Of what I had told the owner:** "nowhere to keep how far a disc is between two pixels" is what the rolled count shows slowed 16 times. "A window of 8 ticks shows almost no motion" is wrong: the real window gives the course (in one go .664), and it is the dream rolled on it that cannot keep it. And my first reading of the count in one go, that the window is not where the motion is lost, was too wide.
- **What these rulers are told:** which pixels a disc covers, and its radius. For a poison disc that is more than a frame shows (the dark cells of its checker look like the background). Read from the cells a frame shows, the exam's own ruler holds a poison disc on a straight flight at tick 8 in .688, .660 and .634 of the cases in the three worlds, not in .946, .927 and .976, and at tick 16 in .230, .263 and .221, not in .603, .599 and .656; the CNN's dream not slowed holds .762 and .333. The rulers are no models, and they know nothing of turns (these are straight flights).

### 6. As much world time

A slowed life of 60,000 ticks has seen less of the world (section 1). To set that apart, vm-00140's CS is read at 10,000 and 20,000 ticks of its own life; a life slowed 4 times has 15,000 ticks of world time at its end. No new life.

| As much world time (the exam, the sharp dream) | CS not slowed at 10,000 ticks | CS not slowed at 20,000 ticks | CS4 at 60,000 ticks (15,000 of world time) | CS4w at 60,000 | CS4L at 60,000 | CS not slowed at 60,000 |
|---|---|---|---|---|---|---|
| One tick of the world not slowed ahead: skill against copy | .417 | .436 | .267 | .331 | .390 | .257 |
| The food held at dreamed tick 4, every disc | .852 | .881 | .611 | .631 | .604 | .873 |
| The food held at dreamed tick 8, every disc | .330 | .510 | .234 | .201 | .236 | .615 |
| The food held at dreamed tick 16, every disc | .074 | .117 | .057 | .062 | .064 | .193 |
| The food held in most dreams for, ticks | 6 | 8 | 4 | 4 | 4 | 9 |
| A ruler through the last 2 recorded frames of that world holds the food for, ticks | 10 | 10 | 10 | 10 | 10 | 10 |
| The last real frame held still holds the food for, ticks | 1 | 1 | 1 | 1 | 1 | 1 |
| The last real frame held still: the food held at tick 8 | .008 | .008 | .008 | .008 | .008 | .008 |
| The poison held at dreamed tick 4, every disc | .791 | .898 | .674 | .775 | .809 | .949 |
| The poison held at dreamed tick 8, every disc | .387 | .445 | .227 | .344 | .377 | .729 |
| The poison held at dreamed tick 16, every disc | .119 | .137 | .049 | .080 | .074 | .326 |
| The poison held in most dreams for, ticks | 6 | 7 | 4 | 6 | 6 | 11 |
| A ruler through the last 2 recorded frames of that world holds the poison for, ticks | 13 | 13 | 12 | 12 | 12 | 13 |
| The last real frame held still holds the poison for, ticks | 2 | 2 | 2 | 2 | 2 | 2 |
| The last real frame held still: the poison held at tick 8 | .023 | .023 | .018 | .018 | .018 | .023 |
| The food on its course: off its heading by, px a tick (rms) | .250 | .254 | .469 | .458 | .461 | .217 |
| The food on its course: its heading off by, degrees (rms) | 12.2 | 10.5 | 27.1 | 23.7 | 27.8 | 10.4 |
| The food on its course: share of the true way gone | .831 | .956 | .776 | .808 | .770 | .939 |
| The food on its course: held within 2 px at dreamed tick 8 | .259 | .568 | .237 | .215 | .248 | .694 |
| The food on its course: found at dreamed tick 8, of | 294 of 294 | 294 of 294 | 269 of 270 | 269 of 270 | 270 of 270 | 294 of 294 |
| The ruler's food on its course: off its heading by, px a tick | .078 | .078 | .077 | .077 | .077 | .078 |
| The poison on its course: off its heading by, px a tick (rms) | .152 | .234 | .340 | .240 | .277 | .156 |
| The poison on its course: its heading off by, degrees (rms) | 22.0 | 25.6 | 50.3 | 30.9 | 32.8 | 16.2 |
| The poison on its course: share of the true way gone | .641 | .788 | .576 | .684 | .784 | .888 |
| The poison on its course: held within 2 px at dreamed tick 8 | .342 | .450 | .174 | .323 | .400 | .769 |
| The poison on its course: found at dreamed tick 8, of | 342 of 342 | 342 of 342 | 310 of 310 | 310 of 310 | 310 of 310 | 342 of 342 |
| The ruler's poison on its course: off its heading by, px a tick | .098 | .098 | .093 | .093 | .093 | .098 |
| Bright pixels of a frame at dreamed tick 16 | 832 | 797 | 820 | 805 | 813 | 804 |
| The world's bright pixels at that tick | 694 | 694 | 695 | 695 | 695 | 694 |

- **At as much world time the slowed lives are behind for the food.** At 10,000 and 20,000 ticks the life not slowed holds the food for 6 and 8 ticks, off its heading by .250 and .254 px a tick, at tick 8 in .330 and .510 of the dreams. The three lives slowed 4 times hold it for 4 ticks, off by .469, .458 and .461, at tick 8 in .234, .201 and .236: behind the checkpoint at 10,000 ticks in each of these, with six times its steps of learning. So the life slowed 4 times is behind at as many ticks and at as much world time.
- **The poison, with a window over the same world time, is about where the life not slowed was.** It is held for 6 and 7 ticks at 10,000 and 20,000 ticks of the life not slowed, and for 6 and 6 by the spread window and the window of 32 (4 by the window of 8); at tick 8 in .387 and .445 of the dreams against .344 and .377. Its heading is no better than the older checkpoint's (.240 and .277 px a tick against .152 and .234).
- The young checkpoints are the same life as CS at 60,000 ticks, not other lives. Scored on the other card the same two checkpoints give the numbers above to within .003.

### 7. The slowed lives by their ticks

Each slowed life's own checkpoints at 20,000 and 40,000 ticks, on the exam (mine, added after a first reading of the results; no new life).

| The slowed lives by their ticks (the exam) | at 20,000 ticks | at 40,000 ticks | at 60,000 ticks |
|---|---|---|---|
| CS4: the food held in most dreams for, ticks | 2 | 3 | 4 |
| CS4w: the food held in most dreams for, ticks | 1 | 4 | 4 |
| CS4L: the food held in most dreams for, ticks | 2 | 4 | 4 |
| CS16: the food held in most dreams for, ticks | 1 | 1 | 1 |
| CS16w: the food held in most dreams for, ticks | 1 | 1 | 2 |
| OD4: the food held in most dreams for, ticks | 2 | 2 | 2 |
| OD4L: the food held in most dreams for, ticks | 2 | 3 | 4 |
| OD16: the food held in most dreams for, ticks | 1 | 1 | 1 |
| CS4: the food on its course: share of the true way gone | .409 | .592 | .776 |
| CS4w: the food on its course: share of the true way gone | .253 | .700 | .808 |
| CS4L: the food on its course: share of the true way gone | .231 | .652 | .770 |
| CS16: the food on its course: share of the true way gone | .099 | .105 | .336 |
| CS16w: the food on its course: share of the true way gone | .079 | .273 | .426 |
| OD4: the food on its course: share of the true way gone | .225 | .406 | .480 |
| OD4L: the food on its course: share of the true way gone | .314 | .562 | .696 |
| OD16: the food on its course: share of the true way gone | .061 | .060 | .059 |
| CS4: the food on its course: off its heading by, px a tick | .509 | .681 | .469 |
| CS4w: the food on its course: off its heading by, px a tick | .534 | .424 | .458 |
| CS4L: the food on its course: off its heading by, px a tick | .313 | .432 | .461 |
| CS16: the food on its course: off its heading by, px a tick | .183 | .160 | .514 |
| CS16w: the food on its course: off its heading by, px a tick | .125 | .319 | .429 |
| OD4: the food on its course: off its heading by, px a tick | .377 | .430 | .451 |
| OD4L: the food on its course: off its heading by, px a tick | .423 | .447 | .393 |
| OD16: the food on its course: off its heading by, px a tick | .079 | .061 | .058 |
| CS4: the food on its course: its heading off by, degrees | 51.6 | 47.8 | 27.1 |
| CS4w: the food on its course: its heading off by, degrees | 72.4 | 25.5 | 23.7 |
| CS4L: the food on its course: its heading off by, degrees | 59.5 | 29.1 | 27.8 |
| CS16: the food on its course: its heading off by, degrees | 64.4 | 51.9 | 47.2 |
| CS16w: the food on its course: its heading off by, degrees | 61.4 | 50.6 | 34.7 |
| OD4: the food on its course: its heading off by, degrees | 56.8 | 47.3 | 38.9 |
| OD4L: the food on its course: its heading off by, degrees | 52.7 | 34.3 | 23.8 |
| OD16: the food on its course: its heading off by, degrees | 59.0 | 51.8 | 51.6 |
| CS4: the poison held in most dreams for, ticks | 3 | 3 | 4 |
| CS4w: the poison held in most dreams for, ticks | 3 | 4 | 6 |
| CS4L: the poison held in most dreams for, ticks | 3 | 4 | 6 |
| CS16: the poison held in most dreams for, ticks | 2 | 2 | 2 |
| CS16w: the poison held in most dreams for, ticks | 2 | 2 | 3 |
| OD4: the poison held in most dreams for, ticks | 2 | 3 | 3 |
| OD4L: the poison held in most dreams for, ticks | 2 | 3 | 3 |
| OD16: the poison held in most dreams for, ticks | 2 | 2 | 2 |
| CS4: the poison on its course: share of the true way gone | .145 | .278 | .576 |
| CS4w: the poison on its course: share of the true way gone | .150 | .315 | .684 |
| CS4L: the poison on its course: share of the true way gone | .113 | .368 | .784 |
| CS16: the poison on its course: share of the true way gone | .005 | .025 | .022 |
| CS16w: the poison on its course: share of the true way gone | .026 | .129 | .097 |
| OD4: the poison on its course: share of the true way gone | .066 | .079 | .111 |
| OD4L: the poison on its course: share of the true way gone | .102 | .210 | .230 |
| OD16: the poison on its course: share of the true way gone | .021 | .023 | .014 |

| The life's own next picture, one world tick ahead: skill against copy, by 10,000 ticks of the life | ticks 1 to 10,000 | to 20,000 | to 30,000 | to 40,000 | to 50,000 | to 60,000 |
|---|---|---|---|---|---|---|
| CS, not slowed (vm-00140) | .639 | .785 | .810 | .823 | .830 | .838 |
| CS4, slowed 4 | .299 | .555 | .596 | .621 | .628 | .641 |
| CS4w, slowed 4, window spread | .208 | .477 | .521 | .545 | .558 | .571 |
| CS4L, slowed 4, window 32 | .208 | .592 | .640 | .671 | .686 | .697 |
| CS16, slowed 16 | −.431 | .142 | .177 | .181 | .207 | .202 |
| CS16w, slowed 16, window spread | −.500 | .050 | .121 | .140 | .168 | .171 |
| OD4, slowed 4 | −1.971 | .041 | .163 | .244 | .287 | .336 |
| OD4L, slowed 4, window 32 | −4.045 | −.132 | .091 | .210 | .289 | .353 |
| OD16, slowed 16 | −9.022 | −.792 | −.412 | −.339 | −.226 | −.218 |

- **The pace was still rising when the lives ended, in every life slowed 4 times.** The CNN's food goes .409, .592 and .776 of its true way at 20,000, 40,000 and 60,000 ticks, its poison .145, .278 and .576 (held at tick 8 in .031, .061 and .227 of the dreams). With the window of 32 ticks the poison goes .113, .368 and .784 of its way. The transformer's food goes .225, .406 and .480 of its way, and .314, .562 and .696 with the window of 32.
- **The heading was not getting better.** In px a tick the CNN's food is off by .509, .681 and .469 with the window of 8, .534, .424 and .458 with the spread window and .313, .432 and .461 with the window of 32; from 40,000 to 60,000 ticks the spread window's and the window of 32's are off by 25.5 and 23.7 degrees, and 29.1 and 27.8. The life not slowed is off by 10.4 degrees.
- **The ticks held:** the CNN's food for 2, 3 and 4 ticks with the window of 8, and for 4 ticks at 40,000 and at 60,000 with the two other windows; the transformer's for 2 ticks at each of the three with the window of 8 and for 2, 3 and 4 with the window of 32.
- **The lesson of the life itself is nearly level by then:** the picture of the next world tick beats copy by .621, .628 and .641 in the last three stretches of 10,000 ticks of CS4, while its dream's pace goes from .592 to .776.
- **Slowed 16 times the CNN's dream began to move late:** the food goes .099, .105 and .336 of its way (with the spread window .079, .273 and .426). The transformer slowed 16 times does not move at any of the three (.061, .060 and .059).
- **So sections 2 and 3 show where these lives stood at 60,000 ticks, not where they level off.** What a slowed life of as much world time as the lives not slowed (240,000 and 960,000 ticks) would reach is not known. The pace may go on rising; the heading gives no sign of it.

### 8. The soft dream

The dream is rolled a tick at a time, and every dreamed pixel is rounded to its most probable value. When a disc has gone a small part of a pixel, nearly every pixel's likeliest value is the one it had, and the move is dropped. A test of that on the same weights (no new life): every dreamed pixel is fed back as its expected value, not rounded (`score --decode mean`). These nets have never been given such a frame in their lives.

| The soft dream beside the sharp one, the same weights (the exam) | CS, not slowed (vm-00140) | CS4, slowed 4 | CS16, slowed 16 | CS4w, slowed 4, window spread | CS16w, slowed 16, window spread | CS4L, slowed 4, window 32 |
|---|---|---|---|---|---|---|
| One tick of the world not slowed ahead: skill against copy, sharp | .257 | .267 | .069 | .331 | .144 | .390 |
| One tick of the world not slowed ahead: skill against copy, soft | .410 | .324 | .060 | .405 | .184 | .455 |
| The food held in most dreams for, ticks, sharp | 9 | 4 | 1 | 4 | 2 | 4 |
| The food held in most dreams for, ticks, soft | 9 | 4 | 2 | 4 | 2 | 4 |
| The food held at dreamed tick 8, every disc, sharp | .615 | .234 | .039 | .201 | .064 | .236 |
| The food held at dreamed tick 8, every disc, soft | .590 | .176 | .082 | .219 | .090 | .217 |
| The food on its course: share of the true way gone, sharp | .939 | .776 | .336 | .808 | .426 | .770 |
| The food on its course: share of the true way gone, soft | .933 | .736 | .621 | .796 | .712 | .776 |
| The food on its course: off its heading by, px a tick, sharp | .217 | .469 | .514 | .458 | .429 | .461 |
| The food on its course: off its heading by, px a tick, soft | .215 | .483 | .740 | .461 | .692 | .479 |
| The food on its course: found at dreamed tick 8, of, sharp | 294 of 294 | 269 of 270 | 257 of 279 | 269 of 270 | 270 of 279 | 270 of 270 |
| The food on its course: found at dreamed tick 8, of, soft | 294 of 294 | 269 of 270 | 218 of 279 | 270 of 270 | 240 of 279 | 270 of 270 |
| The poison held in most dreams for, ticks, sharp | 11 | 4 | 2 | 6 | 3 | 6 |
| The poison held in most dreams for, ticks, soft | 11 | 5 | 2 | 6 | 4 | 6 |
| The poison held at dreamed tick 8, every disc, sharp | .729 | .227 | .021 | .344 | .027 | .377 |
| The poison held at dreamed tick 8, every disc, soft | .730 | .252 | .113 | .379 | .240 | .342 |
| The poison on its course: share of the true way gone, sharp | .888 | .576 | .022 | .684 | .097 | .784 |
| The poison on its course: share of the true way gone, soft | .892 | .834 | .185 | .940 | .632 | .945 |
| The poison on its course: off its heading by, px a tick, sharp | .156 | .340 | .076 | .240 | .089 | .277 |
| The poison on its course: off its heading by, px a tick, soft | .150 | .424 | .348 | .317 | .287 | .337 |
| The poison on its course: found at dreamed tick 8, of, sharp | 342 of 342 | 310 of 310 | 333 of 333 | 310 of 310 | 333 of 333 | 310 of 310 |
| The poison on its course: found at dreamed tick 8, of, soft | 342 of 342 | 310 of 310 | 333 of 333 | 310 of 310 | 332 of 333 | 310 of 310 |
| The dream at tick 8: skill against copy, sharp | .624 | .293 | −.016 | .382 | .064 | .357 |
| The dream at tick 8: skill against copy, soft | .655 | .286 | .023 | .399 | .099 | .364 |
| Bright pixels of a frame at dreamed tick 16, sharp | 804 | 820 | 797 | 805 | 779 | 813 |
| Bright pixels of a frame at dreamed tick 16, soft | 802 | 831 | 814 | 827 | 836 | 830 |

- **In the world not slowed nothing changes for the discs:** the food held for 9 ticks and the poison for 11 both ways, the pace .939 and .933, .888 and .892.
- **Slowed 16 times the pace comes back in part and the place does not.** The food goes .621 of its way against .336 (with the spread window .712 against .426), the poison .185 against .022 (.632 against .097). But the food is off its heading by .740 px a tick against .514 (.692 against .429), and fewer food discs are found at tick 8 (218 of 279 against 257; 240 against 270): the soft disc smears. Held at tick 8: the food in .082 of the dreams against .039 (.090 against .064), the poison in .113 against .021 (.240 against .027).
- **Slowed 4 times the poison keeps nearly its true pace** with a window over the same world time: .940 (spread) and .945 (32 ticks) of its way against .684 and .784; with the window of 8, .834 against .576. It is not held longer for it (6 and 6 ticks both ways; 5 against 4 with the window of 8), because its heading is worse (.317, .337 and .424 px a tick against .240, .277 and .340).
- **The food slowed 4 times gains nothing:** held for 4 ticks both ways with all three windows, its pace .736, .796 and .776 against .776, .808 and .770, its heading .483, .461 and .479 against .469, .458 and .461.
- **The pixel error prefers the soft frame as always** (one tick ahead in the world not slowed .410 against .257): that is the blur, not a better dream (vm-00119).

So the rounding is one reason a slow disc stands in the dream, clearest for the slowest disc. It is not the food's loss slowed 4 times. And it is a diagnosis, not a remedy: a net fed frames of a kind it never learnt from aims worse.

### 9. One dream a world

![One dream a world beside the world: the CNN that sees not slowed, slowed 4 times with the window of 8 and of 32 ticks, slowed 16 times with the sharp and with the soft dream; the rings are the discs' true places](images/dreams.png)

*The fourth regular start of the exam's first copy in each world, fixed by its number and not picked for what it shows; dreamt by the scored weights on the RTX 3090 (the slowed lives' dreams in the tables were made on the RTX 4090). A sample, not a measure.*

Not slowed, the dreamed discs are in their rings at tick 8. Slowed 4 times they are behind their rings by tick 8 with either window. Slowed 16 times the dreamed discs are off their rings from the second tick on and lose their round shape, in the sharp dream and in the soft one: what the reader still finds there is often no disc.

### 10. The lives' own worlds

Each life's own world after its end (64 starts; 46 to 66 food discs on their course at tick 8): discs the life has lived with.

| The lives' own worlds after their end, the CNN that sees (64 starts; a dreamed tick is a tick of the world not slowed) | CS, not slowed (vm-00140) | CS4, slowed 4 | CS16, slowed 16 | CS4w, slowed 4, window spread | CS16w, slowed 16, window spread | CS4L, slowed 4, window 32 |
|---|---|---|---|---|---|---|
| One tick of the world not slowed ahead: skill against copy | .837 | .714 | .136 | .714 | .373 | .762 |
| The food held in most dreams for, ticks | 9 | 5 | 1 | 4 | 2 | 4 |
| A ruler through the last 2 recorded frames of that world holds the food for, ticks | 8 | 9 | 8 | 9 | 8 | 9 |
| The last real frame held still holds the food for, ticks | 1 | 1 | 1 | 1 | 1 | 1 |
| The poison held in most dreams for, ticks | 13 | 5 | 2 | 6 | 2 | 7 |
| A ruler through the last 2 recorded frames of that world holds the poison for, ticks | 12 | 13 | 13 | 13 | 13 | 13 |
| The last real frame held still holds the poison for, ticks | 2 | 2 | 2 | 2 | 2 | 2 |
| The dream at tick 8: skill against copy | .800 | .500 | .046 | .500 | .145 | .540 |
| The food on its course: off its heading by, px a tick (rms) | .150 | .443 | .610 | .512 | .487 | .455 |
| The food on its course: share of the true way gone | .990 | .884 | .399 | .826 | .443 | .810 |
| The poison on its course: off its heading by, px a tick (rms) | .124 | .415 | .033 | .259 | .049 | .304 |
| The poison on its course: share of the true way gone | .952 | .663 | .018 | .651 | .035 | .780 |

| The lives' own worlds after their end, the transformer on patches (64 starts; a dreamed tick is a tick of the world not slowed) | OD, not slowed (vm-00120) | OD4, slowed 4 | OD16, slowed 16 | OD4L, slowed 4, window 32 |
|---|---|---|---|---|
| One tick of the world not slowed ahead: skill against copy | .656 | .462 | −.002 | .560 |
| The food held in most dreams for, ticks | 5 | 2 | 1 | 4 |
| A ruler through the last 2 recorded frames of that world holds the food for, ticks | 7 | 9 | 8 | 9 |
| The last real frame held still holds the food for, ticks | 1 | 1 | 1 | 1 |
| The poison held in most dreams for, ticks | 5 | 2 | 2 | 3 |
| A ruler through the last 2 recorded frames of that world holds the poison for, ticks | 12 | 13 | 13 | 13 |
| The last real frame held still holds the poison for, ticks | 2 | 2 | 2 | 2 |
| The dream at tick 8: skill against copy | .508 | .189 | .006 | .356 |
| The food on its course: off its heading by, px a tick (rms) | .337 | .433 | .034 | .373 |
| The food on its course: share of the true way gone | .928 | .492 | .062 | .729 |
| The poison on its course: off its heading by, px a tick (rms) | .267 | .125 | .094 | .126 |
| The poison on its course: share of the true way gone | .704 | .097 | .038 | .140 |

- **The same on discs the life knows.** The CNN holds its own food for 9 ticks not slowed, 5 slowed 4 times and 1 slowed 16 times, and its own poison for 13, 5 and 2; the transformer its food for 5, 2 and 1 and its poison for 5, 2 and 2. So what slowing costs is not the meeting with new discs.
- With the window over the same world time the CNN's own poison is held for 6 (spread) and 7 ticks (32 ticks) against 5, its own food for 4 and 4 against 5: as on the exam, within what a set of 64 starts can show. The transformer with the window of 32 holds its own food for 4 ticks against 2 and its own poison for 3 against 2.

### 11. The life itself, one world tick ahead

The picture of a frame before the model learns from it, over the last 10,000 ticks of each life (`pred_score`; vm-00120's OD kept none).

| The lives' logs | OD, not slowed (vm-00120) | OD4, slowed 4 | OD16, slowed 16 | OD4L, slowed 4, window 32 | CS, not slowed (vm-00140) | CS4, slowed 4 | CS16, slowed 16 | CS4w, slowed 4, window spread | CS16w, slowed 16, window spread | CS4L, slowed 4, window 32 |
|---|---|---|---|---|---|---|---|---|---|---|
| The life's own next picture, one world tick ahead, last 10,000 ticks: off by, grey levels a pixel |  | 7.10 | 4.91 | 7.01 | 6.76 | 5.22 | 3.97 | 5.71 | 4.05 | 4.80 |
| Copying the last frame: off by, grey levels a pixel |  | 8.72 | 4.45 | 8.72 | 16.81 | 8.72 | 4.45 | 8.72 | 4.45 | 8.72 |
| That picture's skill against copy |  | .336 | −.218 | .353 | .838 | .641 | .202 | .571 | .171 | .697 |

- **Less changes from one tick to the next, and a smaller share of it is predicted.** Copying the last frame is off by 16.81 grey levels a pixel in the world not slowed, 8.72 slowed 4 times and 4.45 slowed 16 times. The CNN's picture is off by 6.76, 5.22 and 3.97: better in grey levels, and its skill against copy is .838, .641 and .202.
- **How much of it could be predicted falls too.** By the independent reader's rough count, a ruler through the 8 real frames gives .95 to .97 of a food disc's changed pixels in the world not slowed, .80 to .88 slowed 4 times and .28 to .30 slowed 16 times. So the CNN's .202 slowed 16 times is not clearly short of what 8 frames allow; I have not counted that myself.
- **Slowed 16 times the transformer has not learnt to beat copying the last frame** in 60,000 ticks: 4.91 grey levels a pixel against 4.45. Slowed 4 times its skill is .336, and .353 with the window of 32.
- **The spread window sees the next tick worse** (.571 against .641 slowed 4 times, .171 against .202 slowed 16 times) and dreams the poison better (section 2); the window of 32 sees it better (.697).

### 12. What a life costs, and a smaller transformer

| The lives' logs | OD, not slowed (vm-00120) | OD4, slowed 4 | OD16, slowed 16 | OD4L, slowed 4, window 32 | CS, not slowed (vm-00140) | CS4, slowed 4 | CS16, slowed 16 | CS4w, slowed 4, window spread | CS16w, slowed 16, window spread | CS4L, slowed 4, window 32 |
|---|---|---|---|---|---|---|---|---|---|---|
| Ticks a second over the life | 14.6 | 19.1 | 19.1 | 5.4 | 50.6 | 56.2 | 54.4 | 54.3 | 55.4 | 32.5 |
| Minutes | 68.7 | 52.3 | 52.3 | 183.5 | 19.8 | 17.8 | 18.4 | 18.4 | 18.1 | 30.8 |

*As they ran: CS4, CS16, CS4w and CS16w together on the RTX 4090; OD4 and OD16 together on the RTX 3090; CS4L and then nothing beside OD4L on the RTX 4090; OD and CS as in their own experiments (OD one of six on a card). Not timed like for like.*

The owner asked: "does it makes sense to make transformer smaller to speed things up?" Timed like for like, alone on the RTX 3090, 300 to 400 ticks each, the second half counted:

| Ticks a second of the transformer, alone on the RTX 3090, the world slowed 4 times (300 to 400 ticks) | a window of 8 ticks | a window of 32 ticks |
|---|---|---|
| 8 layers, width 128, 87 tokens a tick (the model as it is) | 33.3 (1.0 times) | 3.5 (1.0 times) |
| 4 layers | 58.7 (1.8 times) | 6.7 (1.9 times) |
| 2 layers | 95.5 (2.9 times) | – |
| 8 layers, half the width | – | 3.8 (1.1 times) |
| 8 layers, patches of 16 px (23 tokens a tick) | – | 21.8 (6.2 times) |

- **A window of 32 ticks costs 9.4 times a window of 8** (3.5 ticks a second against 33.3).
- **Half the layers is a little under twice the speed** (1.8 and 1.9 times); a quarter of them 2.9 times.
- **Half the width gains almost nothing at a window of 32 ticks** (1.1 times): the time is in attention over 2,784 tokens, which does not shrink with the width.
- **Fewer tokens a tick is the lever** (6.2 times with patches of 16 px, 23 tokens a tick in place of 87), and a coarser picture of the motion we are trying to keep.
- None of these models was scored: what they cost in the dream is not known, and each would be its own baseline.

## Against the readings set before any life

- **No harm** (at equal distance the food is held as long as in the world not slowed and is as near its heading): in no slowed life. The CNN holds the food for 4 ticks and 1 against 9, the transformer for 2 and 1 against 5.
- **The dream stands** (a food disc on its course goes less than half of its true way): slowed 16 times in every life (the CNN .336, with the spread window .426, the transformer .059), and slowed 4 times in the transformer with the window of 8 (.480; with the window of 32, .696). Not in the CNN slowed 4 times (.776, .808 and .770).
- **The spread window mends it** (CS4w and CS16w hold the food for 8 ticks or more): no. 4 ticks and 2.
- **The caveat set beforehand** (a slowed life has seen less of the world): looked at for the CNN slowed 4 times through the young checkpoints of the life not slowed (section 6): at as much world time the slowed life is behind for the food. But the slowed lives were still changing at their end (section 7), and the lives at equal world time were not run: where a slowed life levels off is not known.

## My expectations (written in the task plan before any life)

- **OD4, "clearly worse (the food held for about 3 ticks, the pace under .7)":** right, and worse than I said (2 ticks, .480).
- **OD16, "the dream nearly stands (the pace under .3)":** right (.059).
- **CS4, "holds most of it (the food held for 7 ticks or more)":** wrong (4 ticks). I had reasoned that 8 frames still show 3 px of the food's way. They do, and a ruler rolled on them holds the food at tick 8 in .652 to 1.000 of the straight flights; the dream holds .205.
- **CS16, "breaks (the pace under .5)":** right (.336). My reason was that its 8 frames span too little. As I said it that is wrong (read once, they give the course); as a statement about a dream rolled on them it holds (the rolled ruler stalls too).
- **CS16w, "better than CS16 by far, and worse than the CNN not slowed":** wrong in "by far" (the food held for 2 ticks against 1, .426 of its way against .336).
- **"In every slowed life the next frame is no better than copy by much":** right slowed 16 times (the CNN's skill one world tick ahead .202 and .171, the transformer below copy), wrong slowed 4 times (the CNN .641, .571 and .697; the transformer .336 and .353).
- **The two lives with the window of 32** were added later and I wrote no expectation for them.
- **Of the three things I had told the owner to expect of a slow world:** "nowhere to keep how far a disc is between two pixels" is what the rolled ruler shows slowed 16 times, and the soft dream points the same way (sections 5 and 8); "a window of 8 ticks shows almost no motion" is wrong (section 5); "a life has fewer events" is true (section 1), and at as much world time the slowed life is still behind (section 6).

## What it says

- **A slower world is easier per tick and harder per distance, and at 60,000 ticks the models have not made up the difference.** Along its course a dream loses about as much at every rolled tick as in the world not slowed (the CNN's food .06 to .09 px; the transformer's .19, or nearly all of the disc's step where that is smaller), while the disc's own step is 4 and 16 times smaller (section 4). So the dreamed disc falls behind 4 and 16 times as far over the same distance, and stands once its step is smaller than the loss.
- **What limits the dream differs with the speed.**
  - **Slowed 16 times, with 8 consecutive ticks, it is the rolling itself:** a ruler that keeps only sharp frames stalls there as the lives do (section 5). Feeding the frame back unrounded brings back a part of the pace (section 8), and frames spread over more world time a little of it (section 2).
  - **Slowed 4 times it is the model:** a ruler rolled on the same 8 frames holds the food where the dreams lose it. A window over the same world time helps the CNN's slower disc and not its faster one; the transformer gains from a longer window, where it is also four times the learning. The pace was still rising at 60,000 ticks; the heading was not.
- **Where a slowed life levels off is not known.** This experiment says how far it has come after as many ticks, and, for the CNN slowed 4 times, that it is behind after as much world time too.
- **Why the lives learn it slowly is my reading, not tested:** the only lesson is the next real frame, and in a slow world that lesson asks for little. Slowed 16 times, repeating the last frame is off by 4.45 grey levels a pixel and the CNN's picture by 3.97; nothing in it asks for a course kept over many ticks. The CNN's next picture is nearly level over the last 30,000 ticks of the life slowed 4 times while its dream's pace still climbs.
- **For the owner's time model:** at 1 ms a tick the food disc would move about .06 px a tick, past this dial's end: as little as the CNN's dream now loses in a rolled tick and a third of what the transformer's loses. I expect the dream as it is built to stand still there, as slowed 16 times. A longer window alone did not mend the CNN's food slowed 4 times; a longer life alone may not either (the heading). What a dream of so slow a thing needs is one of three: somewhere to keep a part of a pixel from one tick to the next (a state that is not a sharp frame; the owner's movement vectors would be one); a window spread over more world time that the model learns to use whole (rolled on 8 frames 16 ticks apart, the ruler holds the disc when it draws its line through all of them, and not when it steps on from its newest frame); or not to be rolled a tick at a time.
- **For speed:** a smaller transformer buys a factor of two; the cost of a long window is in the tokens (section 12).

## Next, for the owner's word

Nothing is started.

1. **The yardstick and the longer life, slowed 4 times** (no new code; my recommendation for a first step). A second run of CS4 and CS4L (20 and 30 minutes) says what two runs of a slowed life differ by, which the reading of the windows needs. A life of CS4 and CS4L of as much world time as the others (240,000 ticks, scored every 40,000; about 75 and 125 minutes at this experiment's speeds) says whether the pace and the heading level off below the dream not slowed (the food held for 9 ticks, off by 10 degrees).
2. **A dream that can keep a part of a pixel, in the CNN:** the dreamed frame fed back soft, with a loss on dreamed ticks and the gradient through the dream (the CNN is a PyTorch model; vm-00138's loss gave the largest gain so far in the world not slowed). It teaches the net the soft frames that section 8 shows it cannot yet use. Slowed 4 times and 16 times, seed 1.
3. **The code model in the slowed world** (vm-00134's and vm-00138's; `latent_wm.py` needs the `--set env.slow` option, a few lines). Its dream runs in a code that is not rounded.
4. **The owner's movement vectors** ("where each part of image is heading"): the heading given to the model as an input and, for a dream, predicted and fed back: a state beside the sharp frame.
5. **A dream that does not roll a slow thing a tick at a time** (the spread window with the net giving the frame as many ticks ahead as its frames are apart): by its build it is the dream not slowed for what moves slowly; what it costs for what moves fast is the question.

Still open from before: vm-00140's list (the step's size held at the freeze, the court, which part of the CNN gives the precision, what the universal model takes from it) and vm-00139's (the dream fed back as the model predicts it).

## Limits

- **One seed, one run a life, and no yardstick for a slowed world.** The dial's effect is far larger than what two runs of one life differ by in the world not slowed. The smaller differences (between the three windows slowed 4 times) are read against that yardstick only, on lives whose pace was still changing by .005 to .021 every 1,000 ticks.
- **Two steps of a dial in one world.** The court was not run. The owner's target, about 25 times slower than the food disc, is past the dial's end.
- **Equal ticks, not equal world time, and lives that had not levelled off.** The control for world time is one life read at two earlier ticks (the CNN, slowed 4 times); nothing sets it apart for the transformer or for the world slowed 16 times (3,750 ticks of world time; the life not slowed kept no checkpoint that early).
- **At equal distance a slowed dream rolls 4 or 16 times the ticks.** That is the question asked, and it is why the same loss a tick costs more.
- **Not an equal comparison of the two models:** the transformer's update has memory in it, the CNN's has none, and the budgets differ (as in vm-00140). The transformer with the window of 32 has four times the learning an update of the one with the window of 8, and no life not slowed with as much.
- **The rulers are told which pixels a disc covers.** For a poison disc that is more than a frame shows: read from the cells a frame shows, the exam's own ruler holds a poison disc on a straight flight at tick 8 in .688, .660 and .634 of the cases in the three worlds, not in .946, .927 and .976. So the poison's "ruler 13, 12 and 12 ticks", here and in the earlier reports, is not a ceiling a model could be asked to reach from its frames.
- **The rolled ruler is one of many ways to roll** (two readers, two ways to step, a hard edge, the true radius given). It says what a dream of sharp frames can keep at best in these ways, not what a network can learn.
- **The soft dream is a test on weights that never learnt from soft frames.** It shows a cause, not what a model trained that way would do. The CNN's `mean` feeds back the unrounded expected values; the universal model's decoding of the same name does not, though their score files share the name.
- **"Held" is the reader's:** a disc within 2 px whatever its size. The CNN paints new discs too large (vm-00140), in every world here (779 to 820 bright pixels at dreamed tick 16 where the world has 694 or 695). Slowed 16 times the dreamed discs lose their shape (section 9), and what the reader finds is often no disc.
- **The pace and the heading are a straight line through the first 8 dreamed ticks** of the discs found at every one of them; slowed 16 times fewer are found (257 of 279 food discs at tick 8), and the reader looks no further than 8 px. Both flatter the worst dreams.
- **A disc "on its course" in a slowed exam has flown straight through its window more often** (57 and 215 ticks between two turns against 15), which favours the slowed lives: the dial's effect is no smaller for it.
- **The exam shows a model the last 64 x s world ticks** before a dream: the same world time in every world, more frames in a slowed one.
- **The timing runs** are 300 to 400 ticks, alone on one card, and say nothing of what a smaller model learns.
- **vm-00120's OD kept no picture of the next frame in its life,** so section 11 has no row for the transformer not slowed.
- **The task plan was not committed before the lives ran,** so that its expectations were written first rests on my word.

## Reproduction

```bash
cd visual-motor-agent/00141-slow-world
make cnn CARD=1 ARMS="CS4 CS16 CS4w CS16w"     # the CNN lives, together on one card (about 20 minutes)
make cnn CARD=1 ARMS="CS4L"                    # the window of 32 (about 30 minutes)
make uni CARD=0 ARMS="OD4 OD16"                # the transformer's lives (about 50 minutes)
make uni CARD=1 ARMS="OD4L"                    # the window of 32 (3 hours alone on the RTX 4090)
make score CARD=1 ARMS="CS4 CS16 CS4w CS16w CS4L"
make score CARD=0 ARMS="OD4 OD16"
make score CARD=1 ARMS="OD4L"                  # 16 minutes
make soft CARD=1                               # the soft dream of the CNN lives and of vm-00140's CS
make young CARD=1                              # vm-00140's CS at 10k and 20k ticks
make ages CARD=1 ARMS="CS4 CS4w CS4L CS16 CS16w OD4L"   # the slowed lives at 20k and 40k ticks (OD4L: 13 minutes a checkpoint)
make ages CARD=0 ARMS="OD4 OD16"
make timing CARD=0                             # the transformer smaller, on a free card
make table; make table SET=home64              # the drift part's tables
make images                                    # images/drift_cnn.png, images/drift_uni.png
make test                                      # 45 tests
```

The lives not slowed are vm-00120's OD (scored in `exp_00139/OD_s1` by vm-00139's `make base`) and vm-00140's CS (`exp_00140/CS_s1`).

The README's tables, the counts without a model and `images/dreams.png` were made by scratch scripts in `exp_00141/scratch/` (not in the repository): `gen141.py` (the tables from the scored files), `meet141.py` (section 1), `window141.py` and `rolled141.py` (section 5), `strip141.py` (the picture of section 9), `build141.py` (this file from its prose and the tables) and `check141.py` (the numbers the sentences quote, counted again from the files: 147 checks, none failed).

An independent reader (one reviewer, read-only) went through the code, the counts and this report. It found no error in the measurement or in a number (it recounted the eleven lives from the raw arrays), and found my reading of the count in one go too wide, with several sentences that said more than their numbers; the rolled ruler, the floor of the last frame held still, the heading by the lives' ticks and the errors for one rolled tick were added after it, and the conclusions rewritten. The rewritten report was not read again.

The whole dev suite: 2,309 passed, 34 skipped.

## Files

- `README.md`: this report.
- `Makefile`: the lives, the scoring, the timing runs, the tables and the pictures.
- `images/drift_cnn.png`, `images/drift_uni.png`: how far a dreamed disc on its course is behind and to the side, by dreamed tick.
- `images/dreams.png`: one dream a world beside the world.
- Code (in `dev/`, kept by the tag): `world/watch_world.py` (`env.slow`), `wm_measures.py` (`Exam(fine=)`, `Fine`, `not_slowed`), `dream_cnn.py` (`--set env.slow`, `--stride`, `score --horizon`, `score --decode mean`), `tests/test_watch.py`, `tests/test_dream_cnn.py`, `tests/test_drift.py`.
- Outputs (not in the repository): `~/data/research/visual-motor-agent/exp_00141/` (the lives, their scores in `<LIFE>_s1/wm/`, the timing runs in `pilot/`, the scratch scripts and their tables in `scratch/`).
