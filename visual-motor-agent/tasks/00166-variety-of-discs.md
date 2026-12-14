# Task 00166: Variety in the Watched Disc World (experiment vm-00153)

**Date:** 2026-12-13
**Status:** Complete (2026-12-13; the report: `00153-variety-of-discs/README.md`; both independent readings changed what is read: see the section on the code's reading below and the report's section 9). Planned the same day (the owner's word 2026-12-13: to "Go ahead with the variety experiment? I would write its task plan first, as always" the owner answered "yes please").

## Context

Asked on 2026-12-13 what I think of the research as a whole, I named as the first thing to do: variety in the watched world. The owner took it.

In the watched disc world (`dev/world/watch_world.py`, task 00132) a life has two food discs and two poison discs. Each disc's size is drawn once, at the world's birth, and kept for ever. A life of 60,000 ticks therefore sees four discs, and the exam asks it about 32 food discs and 32 poison discs it has never seen.

What our own results say about that:

- **A life's level on the exam goes with its own two food sizes** (vm-00145). Seed 2 (own food discs 8.8 and 8.9 px) holds a new disc of 8.8 px for 5.56 of the first 8 dreamed ticks and one of 10.8 px for 1.40. Seed 1 (9.5 and 10.9 px) gains on the exam's larger discs and not on the smaller. Over vm-00120's twelve seeds the exam's food goes with the gap between a life's own two sizes.
- **A life learns its own things, not things in general** (vm-00122: 200k ticks add at home and not on the exam; vm-00150: the CNN's next frame has a skill of .76 to .86 on its own discs and .29 to .43 on new ones).
- So when two arms are compared on the exam, a good part of what is read is the meeting of each life's four discs with the exam's, and seed 1 and seed 2 keep disagreeing (in vm-00150 the 8-frame CNN reads .507 and .544 on seed 1 and .592 on seed 2; in vm-00148 seed 2's lives hold the exam's discs of 10 px and more in a fifth of the cases in every arm).

The question: **if a life's discs are replaced now and then, does it dream new discs better, and do two seeds then agree?** If yes, the world with variety becomes the world later experiments are run in, and the exam measures the model more than the draw of four discs.

## What can be known, before any life

- The exam does not change: it is the world without replacements, the same recorded ticks for every life of every arm. Otherwise the two arms would sit two exams.
- A replacement cannot be predicted (nothing in the frames says when or where). It costs the life one surprising tick in every 500, in both learning and its own log; no reading is made on such a tick.
- A life with variety has lived with any one disc for at most 2,000 ticks, the plain life with its four for 60,000. So the plain life should be ahead on its own discs. That is the cost side, and it is read (reading 3).

## The change to the world

`env.renew = N` (a whole number, 0 by default: never). In `WatchWorld`:

- At every world tick t that is a multiple of N, one disc is due for replacement, in turn (disc 0, 1, 2, 3, 0, ...: food, food, poison, poison), in every copy of the world. A disc of four so lives 4 x N ticks.
- The disc that is due vanishes and a new one of the same kind appears in the same tick: a new radius (uniform in its kind's range, as at birth), a new centre (uniform among the places clear of the other discs by a pixel, as at birth), a new heading (uniform); its speed is its kind's. The other discs and the dots go on as they were.
- If no clear place is found in 1,000 draws the disc stays due and is tried again at the next tick.
- The draws come from a generator of their own (seeded by the world's seed), so that the world's birth, and with `renew = 0` the whole world, is bit for bit what it was. The generator's state is part of `get_state` / `set_state`.
- `info["gt_new"]` ([N, K] bool: replaced at this tick), for scoring only; `stats()` counts the replacements.

`env.renew = 500` in this experiment: a disc lives 2,000 ticks (about as long as an exam world is recorded, 2,300), and a life of 60,000 ticks sees 62 food discs and 62 poison discs in place of 2 and 2 (corrected after the code's reading: 62 and 61; the replacement at tick 60,000 is shown to no life). One value of the dial; another is a proposal for after.

**The exam** (`wm_measures.Exam`): the renewals are switched off where the recording starts (`WatchWorld.stay()`), so the working exam and the spares are the same for every life, and a life's home set (its own world going on after its last tick) is the four discs it has then.

No change to any model, to `lifetime.py` or to `dream_cnn.py`: both already pass `env.*` settings to the world (`--set env.renew=500`).

## Lives

The standard disc world (`configs/W1_discs.json`) at full speed, 60,000 ticks, a checkpoint every 5,000, **seeds 1 and 2, one run each**: 8 lives.

| Arm | Model | World |
|---|---|---|
| CP | the CNN that sees, a window of 8 frames (`dream_cnn.py --sees 1 --tok 0 --extra 0 --window 8`; vm-00150's F8, 964,896 parameters; it learns from the newest tick alone) | as it is |
| CV | the same | `env.renew=500` |
| TP | the universal model watching, one transformer (`lifetime.py --config configs/W1_discs.json`, vm-00120's OD; it learns from the newest window and 7 replayed from all its life) | as it is |
| TV | the same | `env.renew=500` |

The two models are our simplest good dreamer and the universal model in its plain form. Both worlds of a seed start with the same four discs.

Before the lives a pilot of every arm for 3,000 ticks (that it runs with renewals, and what a life costs with four at once on a card); nothing of it is scored for the report. The CNN lives run on the RTX 3090, the transformer lives on the RTX 4090.

## The measures (no part of a model enters them)

All through `wm_measures` (reset, observe, dream): 64 real ticks shown, then the dream; decoding `pair`. Scored at the six checkpoints of the second half (35,000 to 60,000); every number below is the mean over the six, seed 1 and seed 2 apart, the two models apart. The final set (seed 2001) stays unopened.

- **The working exam** (seed 1001; parts regular and drift, 32 dreamed ticks): the standard numbers, as every model of the project has them.
- **Three spare exams** (seeds 3001, 3002, 3003): other discs.
- **Six exams of one food size each** (food radius 8.0, 8.6, 9.2, 9.8, 10.4 and 10.9 px, each `food_radius = [r, r + .1]`, seed 3003; vm-00145's ladder): 32 food discs of that size an exam.
- **Home:** each life's own world going on after its last tick, 64 starts, renewals off. For a plain life these are the discs of its whole life; for a life with variety the four it has at the end (its two food discs 1,000 and 1,500 ticks old, one poison disc 500 ticks old and one replaced at the last tick). And the plain life's home world is also dreamt by the life with variety of the same seed (for it: the discs of its first 500 to 2,000 ticks).
- On every exam the discs are read by the project's reader (held within 2 px) **and by the centre rule** (`twins.centre`) with the painted area beside it, and the share of discs not found at all is kept.
- No-net yardsticks beside every number: the last frame held still and the straight line through the last two frames.

## Readings, set before any life

1. **New discs.** The number: the working exam's food discs held within 2 px at dreamed tick 8 (the project's reader). For each model, the life with variety is **"ahead"** if it is above the plain life by .03 or more on both seeds, **"behind"** if below by .03 or more on both, otherwise **"not told apart"**. The same is read on the three spare exams, and the verdict stands only if at least three of the four exams give it; otherwise the report says "it changes with the exam". Beside it, without a rule: the centre rule, the poison discs, dreamed ticks 4 and 16, the skill of the next frame on new discs.
2. **Do the seeds come together?** On the six one-size exams, a life's profile is its six numbers (food held at dreamed tick 8). D is the mean over the six sizes of the distance between seed 1's number and seed 2's. For each model: the seeds **"come together"** if D with variety is half of D without or less; **"do not"** if it is three quarters or more; **"in part"** between. If D without variety is under .06 the plain lives are not far enough apart for the rule and there is no verdict. Beside it: each plain life's profile against its own two sizes (seed 1: 9.5 and 10.9 px; seed 2: 8.8 and 8.9), and the distance between the seeds on reading 1's number.
3. **What variety costs at home.** On the plain life's home world, the food held at dreamed tick 8: the plain life **"knows its own discs better"** if it is above the life with variety of its seed by .03 or more on both seeds. Beside it: each life on its own home set against the same life on the working exam (how much of a life's level is its own discs).

**Checks, before anything is read:**

- The exam's frames are the same for both worlds (a test), and with `renew = 0` the world is bit for bit the committed one (a test holds a fingerprint).
- Lost discs: if the lives with variety fail to find a food disc at dreamed tick 8 more often than the plain lives by .05 or more on both seeds, the report says so beside reading 1 (a life that has seen discs vanish may dream them away).
- Reading 1's number is not at a floor or a ceiling in the plain arms (vm-00150: about .51 to .59 for the CNN; vm-00139: about .26 to .32 for the plain transformer; a straight line through the last two frames .635, the last frame held still near 0).

**What I expect** (written 2026-12-13, before any life): the lives with variety ahead on new discs in both models, by more in the CNN (it learns from the newest tick alone and its plain life is fit to four discs); the seeds come together; the plain life ahead at home. If variety does not help on new discs, the exam's distance from a straight line is not a matter of how many discs a life has seen, and the size effect of vm-00145 needs another account.

A look: two seeds, one run each. There is no second run of a seed, so nothing finer than the rules above is read.

## Changed after the code's independent reading (2026-12-13, 19:05 to 19:30)

The reader's report came while the transformer lives were still running. The CNN lives had been scored once by then; I had seen a few lines of their scoring logs and no table. The rules above stay as written and are reported as written. What was changed or added:

- **The home set of a life with variety** (the reader's findings 2 and 3). As planned it was one recording from world tick 60,000 for all six checkpoints. Five of the six checkpoints had never met its discs, and one of its poison discs was replaced at tick 60,000 itself and shown to no life. Now each checkpoint at tick T has its own home set: the four discs the world has at the last frame that checkpoint was given (world tick T − 1), going on without replacements. Reading 3's rule does not use it (it reads the plain life's home world), only the numbers beside it.
- **Beside reading 2** (finding 1): the rule takes D from means over six checkpoints. A plain life has the same two food discs at all six, a life with variety six different pairs, so the mean alone brings its seeds together, by about 1 / √6, whether or not each checkpoint is fit to the pair it has then. Added beside the rule: D at each checkpoint with its mean; what two checkpoints of one life differ by (the floor of such a distance); the level beside D; and whether a checkpoint dreams the sizes near its current pair better than the sizes far from it.
- **Beside reading 1** (finding 6): what two runs of one plain life differ by, from the earlier runs of the same lives (vm-00150's F8 on both seeds, vm-00139's OD).
- **Yardsticks** (finding 7) for the home sets, and for each exam of one size.
- **Not changed and said in the report** (finding 5): a life with variety also gets 119 jumps, and new places and headings; no arm replaces a disc by one of the same size. A control (`renew` with the radius kept) is a proposal for after.
- **The world:** a waiting disc now keeps the radius drawn for it (no disc waited in the lives' worlds, which are unchanged to the bit: a test pins them). Tools that make a life's lived ticks again as an exam refuse a world with variety.

## Deliverables

- `dev/world/watch_world.py`: `renew`, `stay()`, `gt_new`; `dev/wm_measures.py`: the exam switches renewals off; tests (`tests/test_renew.py`).
- An independent reading of the code beside the lives, and of the report before anything goes to the owner.
- `00153-variety-of-discs/`: `README.md`, `Makefile` (pilot, lives, score, exams, tables, images, video, test), `images/`.
- A video: exam worlds as the plain life and the life with variety dream them, side by side.
- The row in `README.md`, the entry in `notes/`, the root tables.

## Verification

- `tests/test_renew.py` and the whole of `tests/test_watch.py`, `test_wm_measures.py`, `test_dream_cnn.py` pass.
- The pilot's lives run and write their checkpoints; each life's `info.json` records `env.renew`.
- Every number of the report's tables is counted again from the stored arrays by a second script.
