# Task 00165: A State Carried Between Ticks, Read by Matched Pairs and a Hidden Disc (experiment vm-00152)

**Date:** 2026-12-12
**Status:** Complete (2026-12-13; planned 2026-12-12, the owner's word the same day: "proceed with one experiment you suggested to do"; the report: `00152-carried-state/README.md`). The plan of `ARCHITECTURE.md` section 16, stage A (A1 and the first part of A2).

## Context

The owner gave two documents on 2026-12-12 ("shared recurrent context" and a research plan in six stages); their summary with my push-backs is `ARCHITECTURE.md` section 16. Asked what I would run first, I proposed one experiment, and the owner took it: "lets commit/push and proceed with one experiment you suggested to do".

What I proposed (2026-12-12): "the X net with its shared layer carried from tick to tick. It is given the frame only, and paints the next frame and the movement image. Training: stretches drawn from memory, with some ticks blind"; "Life: a disc world where discs are sometimes hidden. I would use a band they pass behind"; "Exam: matched pairs, with the disc hidden for 1, 4, 8 and 16 ticks. Arms: one frame (the zero), a window of 8 frames (should fail at 16), and the carried state."

It follows vm-00151: from one frame the X net could not tell which way a disc moves (+.011 and +.010 for the food discs, where 1 is the right way), because one frame does not hold it. Short of a window of frames, only something carried between ticks can. It is also the memory step that `ARCHITECTURE.md` section 15 names ("the window, then memory: ... a gap that the discs and the ball pass behind"; measure 8: "what is remembered must be wholly out of the input").

The owner's idea of the same day belongs to it: "how about the idea that we turn off input sometimes and train model on absent of one of the inputs?" Here a part of the input, or all of it, is off at times, and the net has a state to carry the world through.

## What can be known, before any life

- **A net given one frame and no state cannot tell the two stretches of a matched pair apart** once they show the same frame: its paintings are the same picture, so every measure of the way reads exactly chance. This is the test's zero, by construction, and a check of the test.
- **A net given the last 8 frames and no state cannot tell them apart once the disc has been hidden for 8 ticks** in both: the same zero, from then on. Before that it sees the disc come from its side, and should know.
- **A state can know, if training gave it a reason to keep what is hidden.** With the loss on the next frame alone and the input always whole, nothing asks the state to hold a thing it cannot see (vm-00149's state followed and did not predict): the fourth arm tests this.
- **A net that learns from draws of all its life knows its life by heart** (vm-00151): every reading is on worlds the lives have not seen.

## The model

`dev/state_net.py` (PyTorch, beside the universal model; it uses `x_net.py`'s eye and hands and `dream_cnn.py`'s block, losses and decodings):

- **The eye:** vm-00151's (a CNN, 64 x 64 down to 8 x 8 places, 128 channels). It is given, for each of its `frames` ticks (1, or the last 8), the frame with the hidden pixels set to 0 and a second picture that says which pixels are seen (1) and which are hidden (0): a hidden pixel is marked, never guessed.
- **The state:** 8 x 8 places of 32 numbers in −1 .. 1 (2,048 numbers; vm-00151's shared layer). At every tick each place takes a gated step from its neighbourhood: from the eye's output and the state before, one convolution and one block give a proposal (tanh) and a gate g (0 .. 1) for every number, and state = (1 − g) x the state before + g x the proposal. `carry 1`: the state before is the state of the tick before. `carry 0`: the state before is empty (zeros) at every tick, so nothing is carried: the same net and the same number of parameters without a memory.
- **Two hands** (vm-00151's), from the state alone: the chances of the next frame's 32 grey bins and of the next movement image's 33 bins (vm-00150's trail, fade .8, computed from the whole real frames; it is a teacher and is never an input). Nothing goes round the state.
- **The hiding is in the eye** (as `online.blind`), not in the world: a band of columns of the input is hidden (width 12 to 56 px, or all 64), the frame the net is to paint is the whole next frame. So the standard world and the standard exam apply, and the net is taught every tick what was behind the band.
- **The hidings of a life** (`--hide P`, default 1/16; 0: never): while none is on, one begins at a tick with chance P; it lasts 1 to 24 ticks (uniform); its band starts at a column drawn uniformly on the torus and is all 64 columns with chance 1/4, else 12 to 56 columns wide (uniform). The life stores every tick's band; a stored tick is given the band it had. The hidings are drawn from the seed alone, so every arm of a seed has the same ones.
- **Learning:** one AdamW step a tick on `--batch` 4 stretches of `--length` 32 consecutive ticks: the newest (its last painted frame is the newest tick's) and 3 drawn from all the life so far. Every stretch is run from an empty state (and an empty window), and the loss is the mean over all its ticks of the next frame's two-hot cross-entropy and the next movement image's; the gradient goes back through the state along the stretch. Every arm learns from the same stretches (the draws are the seed's). The gradient's norm is clipped at 1.
- **The life's own picture** (the log): a state that is never reset is carried through the whole life with the weights as they are; from it the next frame is painted before the net learns from it (`pred_err`, beside `pred_copy` and `pred_mean`, as the other lives').

## Lives

`configs/W1_discs.json` (the standard disc world, 2 food and 2 poison discs) at full speed, 60,000 ticks, a checkpoint every 5,000, **seeds 1 and 2, one run each**. The court is left out: there one frame tells much of the way by the script's rule (vm-00151), and its things cannot be turned round.

| Arm | Eye | State | Hidings in its life | What it is for |
|---|---|---|---|---|
| S | 1 frame | carried | yes | the carried state |
| W | the last 8 frames | not carried | yes | a window in place of a state: it cannot know more once the disc has been out of its window |
| F | 1 frame | not carried | yes | the zero: one frame and no memory |
| N | 1 frame | carried | none | is training with the input hidden needed for a state to hold what is hidden? |

8 lives (`SD_s1` ...). Before them a pilot of every arm for 3,000 ticks (that it runs, that no life collapses over its whole length, and what a life costs); nothing of it is scored for the report. If a life of 60k ticks would take more than about an hour alone, the learning step is taken every second tick in every arm (said in the report).

## The measures (no part of the model enters them)

**1. Matched pairs with a hidden disc** (`dev/twins.py`, `state_net.py twins`). From the working exam's recorded worlds (seed 1001; three spare seeds at the last checkpoint): a disc that flies free from 7 ticks before a tick T to 17 ticks after it, and whose path turned half round about its place at T is clear of the other discs too. The pair: stretch A is the world as recorded; stretch B is the same world with that one disc on the turned path (at T + k where A has it at T − k). At tick T the two frames are the same picture; before and after, only that disc differs. Up to 256 pairs a kind of disc, the same pairs for every reading.
- The net is run from an empty state on ticks T − 7 to T, whole (8 frames ending with the common frame), then on n more ticks in which a band hides the disc in both stretches (as narrow as hides both paths with a pixel to spare, the same band for both; "all": the whole input), n = 0, 1, 4, 8, 16. Read: the frame it paints for tick T + n + 1, before that frame is given.
- **The side:** of the two real frames of tick T + n + 1 (the pair's), is the painting nearer its own? The share of the 2 x pairs paintings that are (a tie counts a half): .5 is chance, 1 right. Read with the expected value (`mean`), and with `pair` beside it. Two stretches that gave the net the same input have the same painting, and read .5 exactly.
- **The place:** the project's reader on the painting (`pair`): the disc held within 2 px of its true place, lost, and the middle distance in px.
- **The way of the painted movement image** (n = 0, the owner's question of vm-00151 again): the painted image as the nearest a x its own true image + b x the other stretch's; a − b (1 right, 0 none).
- **Yardsticks without a net:** the last whole frame held still (where the disc was last seen), and the straight line through the last two whole frames (exact here: the disc flies free).
- **Controls** (the carried state): the state emptied at tick T + 1, before the first hidden tick (it must then read .5 exactly), and the two stretches' states swapped at tick T + 1 (their paintings must be exchanged to the last bit: the inputs after it are the same). Both are checks that nothing but the state carries the way.

**2. The standard exam's dream** (`wm_measures.py` through an adapter; the working set; parts regular and drift): 64 whole real ticks, then 32 dreamed, in two ways: **the painted frame fed back** as the next input (every arm), and **in the state alone**, the input hidden and no picture fed back (the arms with a carried state). The numbers beside every model of the project on this exam.

**3. The life's own picture** from the state that is never reset, against copying the last frame.

Scored at the six checkpoints of the second half (35,000 to 60,000 ticks); the final set (seed 2001) stays unopened.

## Readings, set before any life

Numbers are means over the six checkpoints, for the food discs unless said, seed 1 and seed 2 apart.

1. **The way from one frame and a state** (n = 0, the side, `mean`). S "has the way" if .90 or more on both seeds; "a part of it" from .60; "none" below. F must read .5 exactly at every n and W from n = 8 on: if not, the test is wrong and is repaired before anything is read.
2. **A thing out of sight** (the band, n = 8; n = 16 beside it). S "keeps it" if the side is .90 or more and the disc is held in half of the paintings or more, on both seeds; "keeps the way and loses the place" if the side is .75 or more and fewer are held; "loses it" below .75. Where the window still sees (n = 0, 1, 4) S is set beside W: a difference counts if it has the same sign on both seeds and is .03 or more on each.
3. **The dream** (the standard exam, the food held at dreamed tick 8, `pair`). In the state alone against the painted frame fed back (S), and S against W with the painted frame fed back: a difference counts if it has the same sign on both seeds and is .03 or more on each; otherwise "not told apart". There is no second run of a seed, so nothing finer is read.
4. **Is the hiding in training needed** (N against S on reading 2 and on the dream in the state alone): "needed" if N is on the other side of reading 2's lines on both seeds.

**What I expect** (written before any life): S has the way at n = 0 (.95 or more); behind the band it keeps the way at n = 8 and n = 16 (.9, .8) and holds the food within 2 px in about half of the paintings at n = 8 and fewer at n = 16; its dream in the state alone is about as good as with the painted frame fed back (within .05), better if anything for the slow discs; N does not hold a hidden disc (it was never asked to); W is as good as S while it sees. I am least sure of the place at n = 16 and of the dream in the state alone.

**Each number of a rule can move both ways** (vm-00151's lesson): the side lies between .5 and 1 and the share held between 0 and 1 for S; the zeros of F and W are checks, not results. Beside every share the picture's error is kept.

## Changed on the findings of the code's independent reader, before any score was read (2026-12-12, 22:45 to 23:02)

The reader's report: `exp_00152/review_code/REPORT.md`. It found **no error in the code the lives run and none in the scoring** (the pairs are possible worlds: stepped again from stretch B's state the world gives B's frames bit for bit in 512 of 512 pairs; no pixel of a hidden disc is seen in any; the zeros read exactly .5 on the pilot's weights), so the lives went on. It found readings that would say less than this plan expected, and 30 of its 58 wrong versions of the code passed the 28 tests. Changed, in a copy of `dev/` beside the running lives (the text a life runs is untouched), before any checkpoint of a life was scored:

- **Reading 4 is withdrawn.** A life without hidings never meets a hidden pixel or the mark that says "hidden"; at the exam every hidden tick is that input for the first time. "N does not hold a hidden disc" cannot be told from "N misreads the mark" (on the pilot's weights N's state did carry the way: exchanged, its reading was exchanged; its picture came out behind the disc). **Clean for N:** the readings with nothing hidden (n = 0), the dream with the painted frame fed back, the life's own picture after whole ticks, and the exchange. The arm that would answer the question (hidings in the input, and no loss under the band: a net that meets the mark and is never told what is behind it) is the one this plan lists under "Not in it"; it is not added.
- **Reading 2, S beside W where the window still sees: the numbers are named.** At n = 4 behind the band: the side, the share held, and the middle distance by the finer reader (`wm_measures.locate_fine`); at n = 1 the middle distance (the share held is at its ceiling there, and at n = 0 it is pinned at 1 by the last frame held still). Read pair by pair on the same pairs.
- **What the side is, said plainly.** For a pair it is one of three outcomes (both paintings nearer their own frame, one, neither): side = .5 + (both − neither) / 2, so .90 is "both" in 80% of the pairs more than "neither". It can be **below .5** (a picture of the disc where it was reads the other stretch's frame: my "the side lies between .5 and 1" was wrong). A faint trace is enough for it (a frame without the disc, 2 grey levels brighter where its own disc is, reads .9 to 1): so beside it now stand the shares of pairs with both and with neither right, the side for stretch A and stretch B apart, and the mean painted grey where only its own disc is and where only the other stretch's is (a disc is 94, the ground 21). "The disc held within 2 px" stays the reading of the place.
- **The place, finer:** the finer reader's middle distance, and the shift along the disc's own way (below 0: behind) and across it.
- **The way of the painted movement image** is read round the disc's place at T, the same for both stretches (round each stretch's own place a tick on, one picture for both read +.020 for the food, not 0).
- **Two yardsticks added:** a straight line through the disc's places as the last two whole frames show them (the plan called the line "exact"; through the frames as seen it is not), and the net's own floor for the place: its state emptied before the common frame, so that it is given that frame and the hidden ticks and nothing of the disc's coming (`blank`).
- **The sample is flights, not pairs.** The working exam's 256 food pairs come from 160 free flights of 32 discs (the poison's 256 from 199 flights), and pairs of one flight overlap; by flights a share near .9 has a standard error of about .024. Flights of 25 free ticks are a fifth of the food's flights, and no pair has a bounce behind the band: "keeps it" is about straight flight. A difference between seeds is split by the disc's size before it is read.
- **The window's zero is the input's doing** (said above as a check, now said as a limit too): W is given no way to carry anything under the band. The fair reading of a state against a window as memories is the dream with the painted frame fed back (reading 3).
- **The state's age:** a look at the last checkpoints with 8, 32, 64 and 256 real ticks before the dream (the lives learn from stretches of 32 ticks from an empty state; the exam shows 64).
- A dream's file now says which way it was dreamed; the pairs' band widths are tied to the lives' by a test.
- **Tests:** 30 (from 28, with many more checks inside them). Wrong versions against them: mine 53, all seen (`mutants152.py`); the reader's 61 (`mutants152_reader.py`): 57 seen, 3 whose place in the code has changed (versions of mine in their place are seen), 1 not seen and not wrong (a disc that stands still would be taken as a pair: no disc stands still).
- Not mended: no second run of a seed (S, F and N of a seed are born with the same weights and share draws and hidings; W is born with other weights, so S less W includes the birth).

## Not in it

The court; a flat state (one vector) as the baseline; a state as tokens beside the transformer's window; a net trained without a pixel loss; a band in the world itself (a net taught only what it sees again); a second sense; local learning rules; more seeds. Each waits for this result and the owner's word.

## Independent readings

One reader of the code beside the lives (can a hidden pixel reach the net; can a frame of the answer; do the pairs differ in nothing but the disc; do the zeros read zero; wrong versions against the tests), one reader of the report with a recount of its own. No lead or finding goes to the owner before the report has had its reading.

## Deliverables

- `dev/state_net.py` (life, twins, dream), `dev/twins.py` (the pairs and their reading), `dev/tests/test_state_net.py`, `dev/tests/test_twins.py`
- `00152-carried-state/` (README, Makefile, images), a video of pairs with the hidden disc beside each arm's paintings
- `README.md` (row, current state), `CLAUDE.md`, `ARCHITECTURE.md` section 16, root tables

## Verification

- The tests (no card): the pairs (the common frame the same picture; the hidden inputs the same; stretch A the exam's own frames; the drawing the world's own); the side reads 1 for the truth, 0 for the other stretch's frame, .5 for a picture between; a net with one frame and no state reads .5 exactly at every n and the window from n = 8; no pixel under a band changes what the net paints; no frame from the answer on changes it; with `carry 0` no gradient passes from one tick to another, with `carry 1` it does; a dream leaves what is carried untouched, and in the state alone reads no painted frame; a stored tick is given its own band.
- Wrong versions of the code against the tests (`exp_00152/scratch/mutants152.py`).
- The report's tables counted again from the stored arrays by a second script.

## Done after the report's independent reading (2026-12-13, 01:50 to 02:50)

The report's reader (`exp_00152/review/REPORT.md`) found every table right by a recount of its own and found the report's framing wrong in its largest point. Each finding was counted again with the project's scoring, on the same checkpoints and with no new life, and the report was rewritten. The rewritten parts and the new readings were not read again.

- **Reading 2 by the rule:** the rule asks both seeds; S reads "keeps the way and loses the place" (my first report had read it by seed).
- **Built for the recount** (`dev/twins.py`, `dev/state_net.py`):
  - `state_net.py twins --feed`: under the hiding a net is given its own sharp painting of the tick, said to be seen (`painter_of(feed=True)`). The window then has a way to carry something, and the life without hidings can be read (it never meets the mark "hidden").
  - `twins.centre` (vm-00145's centre rule) and the painted area, in every reading of the pairs as it is (`centre_held`, `centre_med`, `area`); `gap`, the distance between the two stretches' discs at the tick read.
  - `--after`, `--ticks`, `--modes` (longer hidings: pairs good for 33 ticks after T, the whole input hidden for up to 32 ticks) and `--given` (only the last 4 or 2 whole frames).
  - `twins.ruler(shown=, read=)`: the straight line by the pixels a frame shows of a disc, and its disc drawn and read as a painting is.
  - A reading that is not the standard one is kept under a name of its own (`_fed`, `_long`, `_g4`, `_centre`): the score files the reader verified were not touched.
- **Run:** 288 readings of the pairs (`make after`: S and W and F again with the centre rule, S on four exams; all four arms fed; S given 4 and 2 frames; longer hidings for S, S fed and W fed on four exams), and the last weights frozen on each life's own world after its end (`make replay`). `exp_00152/scratch/after152.py` makes the tables.
- **Checked:** 33 tests (9 and 24); 67 wrong versions of mine, each seen by a test; of the code reader's 61, 56 seen, 4 no longer apply (versions of mine in their place are seen), 1 not wrong. The second script counts every pairs file again from its arrays (360 files, 190,512 numbers, none differs).
- **What changed in the answer:** it does not take a state to keep a hidden disc (a window given its own paintings keeps it as well), the net taught without hidings keeps it best, the hold has a horizon at about 24 hidden ticks, and the project's reader had flattered seed 1.
