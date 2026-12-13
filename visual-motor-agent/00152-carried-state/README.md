# vm-00152: A State Carried Between Ticks, Read by Matched Pairs and a Hidden Disc

**Date:** 2026-12-12 (the lives and the first scores), 2026-12-13 (the other scores, the report, its independent reading and the readings added after it)
**Status:** Complete (2026-12-13; 8 lives, seeds 1 and 2, one run each: a look, not a measurement); the code read independently beside the lives; the report read independently, its findings counted again and the report rewritten after that (section 9; the rewritten parts were not read again)
**Source:** `exp/vm-00152` (code: `visual-motor-agent/dev/`; the lives ran `dev/state_net.py` as kept in `exp_00152/src/state_net_lives.py`; a short life of every arm ends with the same weights to the last bit under both files, and only the scoring was changed after, sections 4 and 9)
**Outputs:** `~/data/research/visual-motor-agent/exp_00152/`
**Task plan:** [`../tasks/00165-carried-state.md`](../tasks/00165-carried-state.md)

## Goal

On 2026-12-12 the owner gave two documents, on a "shared recurrent context" (a state that lasts through the agent's life and goes into its own next value) and a research plan in six stages; their summary is `ARCHITECTURE.md` section 16. Asked what I would run first, I proposed one experiment, and the owner took it: "lets commit/push and proceed with one experiment you suggested to do".

The experiment follows vm-00151. There a net given one frame could not tell which way a disc moves (the way read +.011 and +.010 for the food discs, where 1 is the right way), because one frame does not hold it. Short of a window of frames, only something carried between ticks can. So: **vm-00151's net with its shared layer carried from tick to tick, given the frame only. Does the state hold the way? Does it hold a disc that is out of sight for longer than a window of frames reaches?**

It is also the owner's idea of the same day, "how about the idea that we turn off input sometimes and train model on absent of one of the inputs?", with a state to carry the world through the gap: at times a part of the input, or all of it, is hidden, and the net is still asked for the whole next frame.

## 1. In short

Numbers are for seed 1 and seed 2, means over the six checkpoints of the second half of the lives (35,000 to 60,000 ticks), on worlds no life has seen, unless said otherwise. A look: two seeds, one run each. The points marked "added" were counted after the report's independent reader asked for them (section 9), on the same checkpoints; no rule was set for them and they have had no reading themselves.

- **A carried state holds the way that one frame does not.** Two stretches end on the same frame, with one disc coming from opposite sides. Given frames only, the net with a carried state (S) paints the next frame nearer its own stretch's real frame in 1.000 and .998 of the paintings (.5 is chance). The same net with nothing carried (F) reads .500 and .500 exactly, as it must: it is given the same picture for both. The movement image S paints has the way: .829 and .846 for the food discs, where vm-00151's net given one frame read +.011 and +.010.
- **It keeps a hidden disc's way for about 16 ticks and loses its place sooner.** With the disc hidden behind a band for 8 ticks, S still tells the two stretches apart in .998 and .999 of the paintings, and after 16 ticks in .953 and .973. The food disc it paints is within 2 px of the true place in .618 and .471 of the paintings after 8 hidden ticks by the project's reader and in .433 and .423 by a stricter one; after 16 ticks in .229 and .181 (.131 and .160). The slower poison discs: .655 and .741, then .174 and .236.
- **The project's reader flattered seed 1** (the report's reader's find). Seed 1 paints a hidden food disc at about one and a half times its area, and the project's reader calls a disc held wherever its true outline lies inside the painted one. By the centre of what is painted the two seeds are alike, on four exams.
- **By the reading set before the lives S "keeps the way and loses the place".** The rule asked for the side at .90 or more and the food held in half of the paintings or more at 8 hidden ticks, on both seeds. The side is there on both. The food is held in half on seed 1 only, and by the stricter reader on neither.
- **The place was still being learnt when the lives ended,** by both readers: the food held after 8 hidden ticks rose from .443 and .393 at 35,000 ticks to .756 and .594 at 60,000 (the stricter reader: .221 and .355, then .629 and .541).
- **The hold has a horizon** (added). With longer hidings the slow discs' side is .955 and .976 after 16 hidden ticks, .775 and .867 after 24 and .580 and .688 after 32, when no disc is found at all in half of the paintings. The lives' longest hiding was 24 ticks and they learnt from stretches of 32.
- **It does not take a state to keep a hidden disc** (added; the reader's largest find). The window of 8 frames (W) read .500 exactly from 8 hidden ticks on, by the test's construction: it was given no way to carry anything. Given its own paintings where the input is hidden, so that it dreams through the hiding, the window tells the stretches apart as well as the state does (1.000 and 1.000 after 8 ticks) and places the food better: within 2 px in .827 and .845 of the paintings against .618 and .471 (by the stricter reader .732 and .808 against .433 and .423).
- **The state itself does better given its own paintings** (.823 and .789) than on the mark "hidden" it was taught with. Only for the slow discs with the whole input hidden is the state on its mark level or ahead (.738 and .848 against the window's .739 and .772).
- **The net that never met a hiding keeps a hidden disc best** (added). N is the same net as S in a life without hidings. Given its own paintings it holds the food in .862 and .799 of the paintings after 8 hidden ticks and in .631 and .549 after 16, and the slow discs in .803 and .912, then .498 and .621.
- **The hidings in training cost.** On its own world after its life's end, weights frozen and every tick given whole, S's next frame is off by 7.61 and 7.57 grey levels and N's by 6.62 and 6.39. In the ordinary dream on new worlds N holds the slow discs at dreamed tick 8 more often than S by .160 and .111, at every checkpoint. What the hidings buy is a net that can go on with no input at all, which N cannot.
- **In the ordinary dream the state and the window are not told apart by the rule.** On the standard exam, with the painted frame fed back, the food discs are held at dreamed tick 8 in .622 and .614 of the cases by S and in .651 and .626 by W (a straight line through the last two frames: .635). On seed 1 the window leans ahead at every checkpoint; on seed 2 it does not. So one frame a tick and a state dreams about as 8 frames a tick do.
- **A dream can run in the state alone, with no picture fed back.** It holds the food less often (.564 and .513 against .622 and .614, which counts by the rule) and the slow discs more often (.692 and .752 against .646 and .687).
- **Against a straight line through the last two whole frames:** for the food every net is under it (the line holds .957 after 8 ticks and .688 after 16). For the slow discs it depends on what the line may know: by the pixels a frame shows of a poison disc the line holds .541 and .223, and S is over that after 8 ticks.
- **Whether a net must be told what is behind the band was not answered.** In every life here the net was told at each tick what the whole frame had been. N, read with the mark "hidden", meets it for the first time at the exam (the code reader's finding, before any score; that reading was withdrawn).
- **Checks:** the zeros read exactly .500 (F at every hiding, given its own paintings or not; W on the mark from 8 hidden ticks; every arm with what it carries emptied). With the two stretches' states exchanged the readings are exchanged in all but 22 of 393,216 paintings (near ties, a card's last bits). The report's reader counted about 2,500 numbers of the tables again and painted the pairs again from the weights with a loop of its own: none differs.

Images: the side and the share held by hidden ticks (dashed: the net is given its own paintings under the hiding), and one pair as the nets paint it.

![The side by hidden ticks](images/side.png)

![The share held by hidden ticks, by two readers](images/held.png)

![One pair, as given and as painted](images/pair.png)

## 2. What was run

### The model

`dev/state_net.py` (PyTorch, beside the universal model; it uses the eye and the hands of vm-00151's X net and the blocks, losses and decodings of `dream_cnn.py`).

- **The eye:** a CNN from 64 x 64 pixels down to 8 x 8 places of 128 channels. For each tick it is given two pictures: the frame with every hidden pixel set to 0, and a picture that says which pixels are seen (1) and which are hidden (0). A hidden pixel is marked, never guessed. In arm W the eye is given the pictures of the last 8 ticks at once.
- **The state:** 8 x 8 places of 32 numbers in −1 .. 1 (2,048 numbers; vm-00151's shared layer). At every tick each place takes a gated step from its neighbourhood: one convolution and one block on the eye's output and the state before give, for every number, a proposal and a gate g between 0 and 1, and the state after is (1 − g) x the state before + g x the proposal.
  - `--carry 1`: the state before is the state of the tick before.
  - `--carry 0`: the state before is empty (zeros) at every tick. It is the same net with the same number of parameters, and nothing is carried.
- **Two hands** paint from the state alone: the chances of the next frame's 32 grey bins, and of the next movement image's 33 bins (vm-00150's trail with fade .8, computed from the whole real frames; it is a second thing to paint and is never an input). Nothing goes round the state.
- **The hiding is in the eye, not in the world** (as `online.blind`): at times a band of columns of the input is hidden, or all of it. The frame to paint is always the whole next frame, so the net is told at every tick what was behind the band. The world and the standard exam stay as they are.
- **Learning:** one AdamW step a tick on 4 stretches of 32 consecutive ticks: the newest (its last painted frame is the newest tick's) and 3 drawn from all the life so far. Every stretch is run from an empty state, each tick with the band it had when it was lived; the loss is the mean over all ticks of the next frame's two-hot cross-entropy and the next movement image's; its gradient goes back through the state along the stretch. The gradient's norm is clipped at 1.
- **The life's own picture:** a state that is never reset is carried through the whole life with the weights as they are. From it the next frame is painted before the net learns from that frame (the log's `pred_err`).

### The hidings of a life

While no hiding is on, one begins at a tick with chance 1/16. It lasts 1 to 24 ticks (uniform). So nearly half of a life's ticks have a part of the input hidden (.454 and .458 of them, a quarter of those the whole input), and hidings come back to back: the longest run of hidden ticks is 55 and 57. Its band starts at a column drawn uniformly on the torus and is all 64 columns with chance 1/4, else 12 to 56 columns wide (uniform). The hidings are drawn from the life's seed alone, so every arm of a seed has the same ones, and the stretches drawn from memory are the same for every arm too.

### The arms and the lives

| Arm | The eye is given | The state | Hidings in its life | What it is for |
|---|---|---|---|---|
| S | 1 frame | carried | yes | the carried state |
| W | the last 8 frames | not carried | yes | a window in place of a state: it cannot know more once the disc has been out of its window |
| F | 1 frame | not carried | yes | the zero: one frame and no memory |
| N | 1 frame | carried | none | is training with the input hidden needed for a state to hold what is hidden? |

The standard disc world (`configs/W1_discs.json`: 2 food discs at 1.5 px a tick and 2 poison discs at .75, on a torus) at full speed, 60,000 ticks, a checkpoint every 5,000, seeds 1 and 2, one run each: 8 lives. The court was left out: there one frame tells much of the way by the script's rule (vm-00151), and its things cannot be turned round.

## 3. The measures

No part of a model enters them: a net is read through the pictures it paints.

### Matched pairs with a hidden disc

`dev/twins.py`. From the recorded worlds of an exam (worlds no life has seen):

- **A pair.** A disc is taken at a tick T if it flies free from 7 ticks before T to 17 ticks after it (no turn, no push), and if its path turned half round about its place at T stays clear of the other discs. Stretch A is the world as recorded. Stretch B is the same world with that one disc on the turned path: where A has it k ticks before T, B has it k ticks after T. At tick T the two frames are the same picture. Before and after, only that disc differs: in A it came from one side, in B from the other.
- **What a net is given:** 8 whole frames ending with the common frame (ticks T − 7 to T), from an empty state. Then n more ticks (n = 0, 1, 4, 8, 16) in which the disc is hidden in both stretches, in one of two ways: behind **a band** of columns that is the same for both stretches and as narrow as hides both paths with a pixel to spare (the rest of the world stays in view), or with **the whole input** hidden.
- **What is read:** the frame the net paints for tick T + n + 1, before that frame is given.
- **The side.** The pair has two real frames of tick T + n + 1, one for each stretch. Is the painting nearer its own (by the summed squared error)? The share of paintings that are, a tie counted a half: .5 is chance and 1 is right. It is read with every pixel's expected value (`mean`: what the net knows where it hedges), and with the sharp decoding (`pair`) beside it.
- **The place.** The project's reader on the sharp painting: the disc held within 2 px of its true place, the disc lost (not found within 8 px), and the middle distance of those found.
- **The place by a stricter reader** (added after the report's reading, section 6). The project's reader slides the disc's true outline over the painting and takes the best place nearest the true one, so a disc painted larger than it is reads as in place wherever the true outline lies inside the painted one. The centre rule (vm-00145's; `twins.centre`) takes the centre of all the equally good places. With the disc painted at its own size the two are one. Beside it: the painted area as a share of the disc's own.
- **The way of the painted movement image** (n = 0): the painted image written as a x its own true image + b x the other stretch's; a − b is the way (1 right, 0 none), as in vm-00151, with the other way's image now made by the world itself.

**The zero is built into the test.** Two stretches that give a net the same input get the same painting, and then exactly one of the two paintings is nearer its own frame: the side reads .5 exactly. That is the case for a net with one frame and no state at every n (at T both stretches show the same frame), and for the window of 8 frames from n = 8 on (all 8 frames of its window are then hidden alike).

**Yardsticks without a net:** the last whole frame held still (the disc where it was last seen); and a straight line through the disc's places as the last two whole frames show them, carried on. The line is not exact: a frame shows a place to a fraction of a pixel, and the error grows with the ticks. Its place in a frame is the centroid of the pixels the disc covers, which for a poison disc is more than a frame shows (the checker half of them); the line by the pixels shown, and the line's disc drawn and read as a painting is, are in section 6.

**Readings added after the report's independent reading** (section 6; existing checkpoints, no new life):

- **Given its own paintings under the hiding** (`state_net.py twins --feed`): a pixel that is hidden is given as the net's own sharp painting of that tick and said to be seen, so the net dreams through the hiding. With the whole input hidden it is the ordinary dream with the painted frame fed back. A window then carries its own paintings, and is no longer cut off after 8 hidden ticks.
- **Longer hidings** (`--after 33 --ticks 8 16 24 32 --modes all`): pairs whose disc flies free for 33 ticks after T, on four exams, the whole input hidden for up to 32 ticks.
- **Fewer whole frames** (`--given 4`): the same pairs with the net given only the last 4 or 2 of the 8 whole frames.

**Controls on the carried state:** what is carried is emptied at tick T + 1, before the first hidden tick (the side must then read .5 exactly); and it is exchanged between the two stretches of a pair at tick T + 1 (the two paintings must then be exchanged, since the inputs after it are the same). Both check that nothing but the state carries the way.

### The standard exam's dream

`wm_measures.py` through an adapter (the working set, seed 1001: 64 whole real ticks, then 32 dreamed ticks; 256 starts), in two ways:

- **the painted frame fed back:** the frame the net paints is its next input, given whole (every arm);
- **in the state alone:** the input is hidden and no picture is fed back, so the dream runs in the 2,048 numbers (the arms with a carried state).

### The life's own picture

The next frame painted from the state that is never reset, against copying the frame before (the life's log).

## 4. The readings set before any life, and what was changed

Set in the plan before any life (numbers: means over the six checkpoints, the food discs, each seed apart):

1. **The way from one frame and a state** (nothing hidden; the side, `mean`). S "has the way" if .90 or more on both seeds; "a part of it" from .60; "none" below. F must read .5 exactly at every hiding and W from 8 hidden ticks on; if not, the test is wrong.
2. **A thing out of sight** (the band, 8 hidden ticks; 16 beside it). S "keeps it" if the side is .90 or more and the disc is held in half of the paintings or more, on both seeds; "keeps the way and loses the place" if the side is .75 or more and fewer are held; "loses it" below .75. Where the window still sees, S is set beside W: a difference counts if it has the same sign on both seeds and is .03 or more on each.
3. **The dream** (the standard exam, the food held at dreamed tick 8, `pair`): in the state alone against the painted frame fed back, and S against W with the painted frame fed back; a difference counts as in reading 2.
4. **Is the hiding in training needed** (N against S).

**What I expected** (written before any life): S has the way with nothing hidden (.95 or more); behind the band it keeps the way after 8 and 16 ticks (.9, .8) and holds the food in about half of the paintings after 8 ticks and fewer after 16; its dream in the state alone is about as good as with the painted frame fed back (within .05), better if anything for the slow discs; N does not hold a hidden disc; W is as good as S while it sees.

**Changed on the findings of the code's independent reader, before any checkpoint of a life was scored** (section 9; the task plan has the list):

- **Reading 4 was withdrawn.** A life without hidings never meets a hidden pixel or the mark that says "hidden"; at the exam every hidden tick is that input for the first time. "N does not hold a hidden disc" cannot be told from "N misreads the mark". By the letter of the reading as first written it would have read "needed" (N holds no disc behind the mark). Clean for N: the readings with nothing hidden, the dream with the painted frame fed back, its own picture, and the exchange of states.
- **Reading 2's "S beside W" got its numbers:** after 4 hidden ticks the side, the share held and the finer reader's distance; after 1 tick the distance; pair by pair on the same pairs.
- **The side was said plainly** (section 3) and given company: the pairs with both paintings right and with neither, the two stretches apart, and the painted grey where the disc should be. My plan's "the side lies between .5 and 1" was wrong: a disc painted where it was reads below .5.
- **Two yardsticks were added:** the straight line through the last two whole frames as seen, and the net with its state emptied before the common frame.
- **The way of the painted movement image** is read round the disc's place at T, the same for both stretches (as first written, one picture for both read +.020 for the food, not 0).
- The scoring code was changed in a copy of `dev/` while the lives ran; the text a life runs was not touched (the file the lives ran is kept: `exp_00152/src/state_net_lives.py`).

**Added after the report's independent reading** (section 9), on the same checkpoints, with no new life: the nets given their own paintings under the hiding; a stricter reader of the place; longer hidings; S given fewer whole frames; the dream compared start by start; the last weights replayed on each life's own world. No rule was set for these beforehand, and they have had no independent reading themselves. They are marked where they stand.

## 5. The way from one frame and a state

Nothing is hidden: the net is given 8 whole frames ending with the common frame, and paints the next frame. The side of that painting:

| The side, the food discs, behind the band (.5: chance) | Not hidden (n = 0) | Hidden for 1 tick | Hidden for 4 ticks | Hidden for 8 ticks | Hidden for 16 ticks |
|---|---|---|---|---|---|
| S, the carried state | 1.000 / .998 | 1.000 / 1.000 | 1.000 / .998 | .998 / .999 | .953 / .973 |
| W, a window of 8 frames and no state | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | .500 / .500 | .500 / .500 |
| F, one frame and no state | .500 / .500 | .500 / .500 | .500 / .500 | .500 / .500 | .500 / .500 |
| N, the carried state, a life without hidings | 1.000 / .999 | .478 / .662 | .499 / .508 | .494 / .500 | .448 / .468 |

| The side, the poison discs, behind the band | Not hidden (n = 0) | Hidden for 1 tick | Hidden for 4 ticks | Hidden for 8 ticks | Hidden for 16 ticks |
|---|---|---|---|---|---|
| S, the carried state | .996 / .998 | 1.000 / 1.000 | 1.000 / 1.000 | .996 / .998 | .941 / .951 |
| W, a window of 8 frames and no state | .993 / .999 | 1.000 / 1.000 | .998 / 1.000 | .500 / .500 | .500 / .500 |
| F, one frame and no state | .500 / .500 | .500 / .500 | .500 / .500 | .500 / .500 | .500 / .500 |
| N, the carried state, a life without hidings | .987 / .996 | .513 / .516 | .488 / .505 | .481 / .507 | .499 / .499 |

- **Reading 1: S has the way** (1.000 and .998 for the food, .996 and .998 for the poison; the line was .90). So has W, which sees the disc come, and N.
- **F reads exactly .500 at every hiding and W from 8 hidden ticks on,** on both seeds and for both kinds of disc: the test has its zero. (F still has the food within 2 px in .783 and .609 of its paintings with nothing hidden: it paints the disc about where it is, on both sides at once.)
- The first column is nearly a ceiling for every net with a memory: one tick on, the two stretches' discs are 3 px apart (food), and a net that knows the way at all gets the side right.
- **W's .500 from 8 hidden ticks on is the test's doing, not a finding about windows:** all 8 frames of its window are then hidden marks, the same for both stretches. Section 6 gives it a way to carry something.

The owner's question of vm-00151 again, "will it be able to restore movement if only frame is fed": the movement image the net paints for the next tick, written as a x its own stretch's true image + b x the other stretch's (the way is a − b: 1 right, 0 none; where is a + b):

| Arm | The food: the way | The poison: the way | The food: where | The poison: where |
|---|---|---|---|---|
| S, the carried state | .829 / .846 | .855 / .838 | .632 / .687 | .482 / .481 |
| W, a window of 8 frames and no state | .814 / .848 | .832 / .849 | .648 / .676 | .489 / .476 |
| F, one frame and no state | .000 / .000 | .000 / .000 | .407 / .453 | .207 / .223 |
| N, the carried state, a life without hidings | .840 / .859 | .820 / .863 | .679 / .732 | .476 / .511 |

- **With a state the frame alone gives the movement image its way:** .829 and .846 for the food and .855 and .838 for the poison (S), where vm-00151's net given one frame read +.011 and +.010 for the food. The window gives the same (.814 and .848), and F reads 0, as it must.
- It is not 1. Two things may be in that, neither tested: the "true" image here is the trail begun 7 ticks before T (all a net started 8 ticks ago can know), while the lives were taught the life's whole trail; and "where" (.632 and .687 for the food) says the painted image holds less than the true one has.

## 6. A disc out of sight

### Behind the band, as the lives were taught (a hidden pixel is marked "hidden")

The sides are in section 5's tables. By pair (the share of pairs with both paintings nearer their own frame; after the semicolon, with neither):

| Both right; neither right (the food discs, the band) | Not hidden (n = 0) | Hidden for 1 tick | Hidden for 4 ticks | Hidden for 8 ticks | Hidden for 16 ticks |
|---|---|---|---|---|---|
| S, the carried state | 1.000 / .997; .000 / .000 | 1.000 / .999; .000 / .000 | 1.000 / .997; .000 / .000 | .996 / .998; .000 / .000 | .908 / .945; .002 / .000 |
| W, a window of 8 frames and no state | 1.000 / 1.000; .000 / .000 | 1.000 / 1.000; .000 / .000 | 1.000 / 1.000; .000 / .000 | .000 / .000; .000 / .000 | .000 / .000; .000 / .000 |
| F, one frame and no state | .000 / .000; .000 / .000 | .000 / .000; .000 / .000 | .000 / .000; .000 / .000 | .000 / .000; .000 / .000 | .000 / .000; .000 / .000 |
| N, the carried state, a life without hidings | 1.000 / .997; .000 / .000 | .086 / .369; .131 / .046 | .044 / .028; .045 / .012 | .010 / .007; .022 / .007 | .016 / .003; .121 / .066 |

The place, by the project's reader on the sharp painting (the disc within 2 px of where it really is):

| Held within 2 px, the food discs, behind the band | Not hidden (n = 0) | Hidden for 1 tick | Hidden for 4 ticks | Hidden for 8 ticks | Hidden for 16 ticks |
|---|---|---|---|---|---|
| S, the carried state | 1.000 / .995 | .996 / .992 | .919 / .904 | .618 / .471 | .229 / .181 |
| W, a window of 8 frames and no state | .999 / .996 | .994 / .988 | .900 / .921 | .015 / .005 | .007 / .002 |
| F, one frame and no state | .783 / .609 | .066 / .026 | .027 / .009 | .014 / .009 | .008 / .002 |
| N, the carried state, a life without hidings | .998 / .999 | .002 / .029 | .000 / .000 | .000 / .000 | .001 / .000 |
| S, its state emptied before the common frame | .913 / .884 | .489 / .232 | .130 / .067 | .060 / .027 | .019 / .007 |
| N, its state emptied before the common frame | .886 / .746 | .004 / .000 | .000 / .000 | .000 / .000 | .000 / .000 |
| no net: the last whole frame held still | .979 / .979 | .000 / .000 | .000 / .000 | .000 / .000 | .000 / .000 |
| no net: a straight line through the last two whole frames as seen | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | .969 / .969 | .697 / .697 |

| Held within 2 px, the poison discs, behind the band | Not hidden (n = 0) | Hidden for 1 tick | Hidden for 4 ticks | Hidden for 8 ticks | Hidden for 16 ticks |
|---|---|---|---|---|---|
| S, the carried state | 1.000 / 1.000 | 1.000 / 1.000 | .946 / .976 | .655 / .741 | .174 / .236 |
| W, a window of 8 frames and no state | 1.000 / 1.000 | .999 / 1.000 | .869 / .897 | .019 / .010 | .013 / .006 |
| F, one frame and no state | .987 / .989 | .047 / .019 | .040 / .009 | .031 / .010 | .018 / .007 |
| N, the carried state, a life without hidings | 1.000 / 1.000 | .000 / .000 | .000 / .000 | .000 / .000 | .000 / .000 |
| S, its state emptied before the common frame | .999 / .999 | .715 / .748 | .152 / .152 | .079 / .069 | .018 / .016 |
| N, its state emptied before the common frame | .995 / 1.000 | .000 / .000 | .000 / .000 | .000 / .000 | .000 / .000 |
| no net: the last whole frame held still | 1.000 / 1.000 | .967 / .967 | .000 / .000 | .000 / .000 | .000 / .000 |
| no net: a straight line through the last two whole frames as seen | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | .938 / .938 | .564 / .564 |

- **The way is kept:** after 8 hidden ticks S tells the stretches apart in .998 and .999 of the paintings, with both paintings of a pair right in .996 and .998 of the pairs; after 16 ticks in .953 and .973 (both right in .908 and .945). The side after 16 ticks was still rising: .912 and .945 at 35,000 ticks, .986 and .994 at 60,000 (section 8).
- **The place is kept in part:** the food within 2 px in .919 and .904 of the paintings after 4 hidden ticks, .618 and .471 after 8, .229 and .181 after 16; the poison in .946 and .976, .655 and .741, .174 and .236. These are the project's reader's numbers, and for seed 1's food they are too kind (next subsection).
- **Reading 2: S "keeps the way and loses the place".** The rule asks both seeds. At 8 hidden ticks the side is over .90 on both; the food is held in half of the paintings or more on seed 1 (.618) and not on seed 2 (.471), so S does not read "keeps it". Seed 2 is no near tie made by the exam: .470, .503 and .460 on three exams of other discs. By the stricter reader neither seed has one half (.433 and .423). The poison discs, which the rule did not name, are over one half on both seeds by both readers.
- **The net's own floor:** with its state emptied before the common frame, so that it is given where the disc is and nothing of its coming, S holds the food in .060 and .027 after 8 ticks. Pair by pair the state adds +.558 ± .014 and +.444 ± .016 to that.
- **The last whole frame held still** has the food within 2 px for the first tick only.

What the painting is, where the disc should be: the mean painted grey (as expected values) where only its own stretch's disc is; after the semicolon, where only the other stretch's disc is. A disc is 94 and the ground 21.

| Painted grey: at its own disc; at the other stretch's (the food, the band) | Not hidden (n = 0) | Hidden for 1 tick | Hidden for 4 ticks | Hidden for 8 ticks | Hidden for 16 ticks |
|---|---|---|---|---|---|
| S, the carried state | 93.9 / 87.0; 52.7 / 30.1 | 93.9 / 88.8; 39.5 / 27.4 | 92.9 / 86.8; 28.1 / 23.8 | 86.6 / 76.9; 22.5 / 21.7 | 66.4 / 60.8; 26.6 / 23.4 |
| W, a window of 8 frames and no state | 93.9 / 86.9; 51.9 / 31.4 | 93.9 / 89.6; 38.9 / 27.9 | 92.1 / 87.6; 28.9 / 23.6 | 37.1 / 31.0; 37.1 / 31.0 | 36.0 / 31.1; 36.0 / 31.1 |
| F, one frame and no state | 75.4 / 57.3; 75.4 / 57.3 | 46.1 / 34.3; 46.1 / 34.3 | 44.3 / 34.6; 44.3 / 34.6 | 39.4 / 32.2; 39.4 / 32.2 | 37.5 / 32.1; 37.5 / 32.1 |
| N, the carried state, a life without hidings | 94.0 / 84.1; 57.5 / 28.0 | 23.5 / 25.9; 24.0 / 22.5 | 23.4 / 21.5; 23.4 / 21.5 | 23.7 / 22.8; 23.7 / 22.7 | 25.0 / 23.4; 26.4 / 23.6 |

- **S paints a disc, not a trace:** after 8 hidden ticks 86.6 and 76.9 grey levels where its own disc is and 22.5 and 21.7 where the other stretch's is; after 16 ticks 66.4 and 60.8. (A faint trace would be enough for the side: the code reader's point. It is not what is there.)
- W after 8 hidden ticks paints the same faint grey at both places (37.1 and 31.0): it knows a disc is somewhere near and not on which side.

How far off, by the finer reader (the middle distance in px of the discs found), and split along the disc's own way (below 0: behind) and across it:

| The middle distance (px), the food discs, behind the band | Not hidden (n = 0) | Hidden for 1 tick | Hidden for 4 ticks | Hidden for 8 ticks | Hidden for 16 ticks |
|---|---|---|---|---|---|
| S, the carried state | .29 / .27 | .33 / .38 | .57 / .98 | 1.76 / 2.19 | 4.61 / 4.13 |
| W, a window of 8 frames and no state | .32 / .28 | .35 / .37 | .75 / .88 | 9.34 / 9.38 | 9.23 / 9.33 |
| F, one frame and no state | 1.50 / 1.89 | 7.07 / 6.74 | 9.13 / 9.10 | 9.35 / 9.16 | 9.25 / 8.99 |
| N, the carried state, a life without hidings | .29 / .23 | n/a / n/a | n/a / n/a | 11.20 / 11.12 | 10.84 / 11.12 |
| no net: a straight line through the last two whole frames as seen | .14 / .14 | .22 / .22 | .49 / .49 | .86 / .86 | 1.59 / 1.59 |

| Along the way (below 0: behind); across it (px), the food discs, the band | Not hidden (n = 0) | Hidden for 1 tick | Hidden for 4 ticks | Hidden for 8 ticks | Hidden for 16 ticks |
|---|---|---|---|---|---|
| S, the carried state | .00 / .00; .17 / .16 | −.05 / −.15; .21 / .22 | −.19 / −.45; .37 / .65 | −.82 / −1.13; 1.14 / 1.58 | −1.81 / −1.73; 2.88 / 2.79 |
| W, a window of 8 frames and no state | −.10 / −.02; .20 / .18 | −.15 / −.09; .21 / .20 | −.35 / −.31; .46 / .60 | −5.52 / −5.12; 3.66 / 4.77 | −.76 / −1.95; 3.72 / 4.67 |
| F, one frame and no state | −1.21 / −1.45; .54 / .83 | −2.43 / −2.19; 3.35 / 3.33 | −5.35 / −5.12; 3.78 / 4.10 | −4.78 / −4.49; 4.14 / 4.02 | −.94 / −.80; 3.83 / 3.98 |
| N, the carried state, a life without hidings | −.03 / −.09; .17 / .12 | n/a / n/a; n/a / n/a | n/a / n/a; n/a / n/a | 9.06 / 9.27; 6.03 / 5.81 | 4.44 / 4.39; 6.70 / 7.80 |

| Not found within 8 px, the food discs, behind the band | Not hidden (n = 0) | Hidden for 1 tick | Hidden for 4 ticks | Hidden for 8 ticks | Hidden for 16 ticks |
|---|---|---|---|---|---|
| S, the carried state | .000 / .000 | .000 / .000 | .000 / .004 | .000 / .029 | .120 / .189 |
| W, a window of 8 frames and no state | .000 / .000 | .000 / .000 | .000 / .000 | .644 / .826 | .830 / .932 |
| F, one frame and no state | .000 / .000 | .373 / .711 | .423 / .728 | .571 / .810 | .785 / .904 |
| N, the carried state, a life without hidings | .000 / .000 | .990 / .935 | .998 / .978 | .941 / .863 | .897 / .936 |

- **The hidden disc falls behind and wanders to the side:** after 8 hidden ticks the painted food disc is a middle .82 and 1.13 px behind (.88 and 1.18 px off along its way, ahead or behind alike) and 1.14 and 1.58 px to the side; after 16 ticks 1.81 and 1.73 px behind and 2.88 and 2.79 px to the side. The food has then gone 25.5 px.
- After 16 hidden ticks the food disc is not found within 8 px in .120 and .189 of the paintings.

### The place by a stricter reader (added after the report's reading)

The report's reader found that "held within 2 px" is forgiving exactly where this report leans on it. The project's reader slides the disc's true outline over the painting and, among the places that fit best, takes the one nearest the true place. A disc painted larger than it is fits equally well wherever the true outline lies inside the painted one, so it reads as in place. The centre rule (`twins.centre`; vm-00145's rule) takes the centre of all the equally good places. Beside it: the painted area as a share of the disc's own.

| S, the food discs, behind the band | Not hidden (n = 0) | Hidden for 1 tick | Hidden for 4 ticks | Hidden for 8 ticks | Hidden for 16 ticks |
|---|---|---|---|---|---|
| held within 2 px: the project's reader | 1.000 / .995 | .996 / .992 | .919 / .904 | .618 / .471 | .229 / .181 |
| held within 2 px: by the centre of what is painted | 1.000 / .997 | 1.000 / .992 | .914 / .874 | .433 / .423 | .131 / .160 |
| the centre's middle distance (px) | .12 / .00 | .27 / .00 | .90 / 1.06 | 2.30 / 2.25 | 5.07 / 4.16 |
| the painted area as a share of the disc's own (the middle disc) | 1.31 / 1.07 | 1.35 / 1.08 | 1.43 / 1.08 | 1.47 / 1.06 | 1.34 / 1.02 |
| the finer reader: off along its own way, ahead or behind alike (px, the middle disc); across it | .17 / .15; .17 / .16 | .19 / .22; .21 / .22 | .30 / .53; .37 / .65 | .88 / 1.18; 1.14 / 1.58 | 2.02 / 1.83; 2.88 / 2.79 |
| the same with the whole input hidden: the project's reader; the centre rule | n/a | .996 / .988; 1.000 / .992 | .959 / .956; .971 / .933 | .743 / .710; .620 / .669 | .252 / .252; .157 / .227 |
| no net, the line's disc drawn and read: the project's reader; the centre rule | 1.000; 1.000 | 1.000; 1.000 | 1.000; 1.000 | .957; .955 | .688; .678 |

| Exam (S, the food discs, behind the band) | Held, hidden 8 ticks: the project's reader; the centre rule | Hidden 16 ticks | The painted area, hidden 8 ticks | At 60,000 ticks, hidden 8 ticks: the reader; the centre rule |
|---|---|---|---|---|
| the working exam | .618 / .471; .433 / .423 | .229 / .181; .131 / .160 | 1.47 / 1.06 | .756 / .594; .629 / .541 |
| spare 3001 | .614 / .470; .443 / .424 | .222 / .152; .150 / .130 | 1.33 / .97 | .794 / .614; .652 / .559 |
| spare 3002 | .620 / .503; .440 / .444 | .253 / .183; .150 / .151 | 1.34 / 1.01 | .782 / .615; .648 / .537 |
| spare 3003 | .582 / .460; .459 / .399 | .179 / .186; .122 / .148 | 1.28 / .95 | .764 / .631; .656 / .543 |

| Kind and size (S, hidden 8 ticks behind the band) | Pairs | Held: the project's reader | The centre rule | The painted area |
|---|---|---|---|---|
| food, under 9 px | 161 | .647 / .447 | .396 / .414 | 1.58 / 1.13 |
| food, 9 px and more | 95 | .568 / .511 | .494 / .437 | 1.18 / .90 |
| poison, under 6.5 px | 180 | .631 / .727 | .612 / .705 | 1.29 / 1.02 |
| poison, 6.5 px and more | 76 | .713 / .774 | .683 / .768 | 1.27 / 1.06 |

- **Seed 1 paints a hidden food disc too large:** at 1.47 times its own area after 8 hidden ticks (the middle disc; seed 2: 1.06), and already at 1.31 times with nothing hidden (seed 2: 1.07). The project's reader forgives it: .618 by that reader and .433 by the centre rule. On seed 2 the two readers are .05 apart (.471 and .423).
- **By the centre rule the two seeds are alike, and under one half:** .433 and .423 on the working exam and .440 to .459 and .399 to .444 on three exams of other discs. So seed 1's lead in section 1's first numbers was the reader's.
- **After 16 hidden ticks** the food is within 2 px in .131 and .160 of the paintings by the centre rule (.229 and .181 by the project's reader), the centre a middle 5.07 and 4.16 px from the true place.
- **The centre rule is not harsher on a disc of the right size.** The straight line's disc, drawn at its own size where the line puts it, reads .957 by the project's reader and .955 by the centre rule after 8 ticks, .688 and .678 after 16. For the poison discs, which S paints nearer their size (1.28 and 1.04), the two readers agree within .03 (.655 and .741 against .633 and .723; the appendix).
- **The split by size was the reader's too.** I had written that seed 2's lower share lies on the smaller discs and that I had no reading of it. Seed 1 paints the food discs under 9 px at 1.58 times their area; by the centre rule the seeds are alike on them (.396 and .414) and on the larger ones (.494 and .437).
- **The place was still being learnt, by both readers** (section 8): by the centre rule .221 and .355 at 35,000 ticks and .629 and .541 at 60,000, with the painted area unchanged (1.48 and 1.04, then 1.45 and 1.07). At 60,000 ticks both seeds are over one half on all four exams by both readers (the centre rule: .629 to .656 and .537 to .559). One checkpoint is a sample; the rule's reading is the six-checkpoint mean.

### Given its own paintings under the hiding (added after the report's reading)

The largest finding of the report's reader. As the pairs were first read, a hidden pixel is given as 0 with the mark "hidden", as in the lives. For the window that is no test: after 8 hidden ticks its 8 frames are hidden marks, the same for both stretches, and it is given no way to carry anything. The fair form (`state_net.py twins --feed`): where the input is hidden, each net is given its own sharp painting of that tick, said to be seen. The net dreams through the hiding. Behind a band the rest of the world stays real; with the whole input hidden this is the ordinary dream with the painted frame fed back. The two stretches still get equal inputs from the world: they can differ only through what the net carries, a state or the paintings in its window.

| The food discs, behind the band | The side, hidden 8 ticks | The side, hidden 16 ticks | Held within 2 px, hidden 4 ticks: the project's reader; the centre rule | Hidden 8 ticks | Hidden 16 ticks |
|---|---|---|---|---|---|
| S, as the report reads it (hidden pixels marked hidden) | .998 / .999 | .953 / .973 | .919 / .904; .914 / .874 | .618 / .471; .433 / .423 | .229 / .181; .131 / .160 |
| S, given its own paintings under the hiding | .997 / .998 | .979 / .993 | .930 / .968; .960 / .958 | .823 / .789; .739 / .745 | .471 / .406; .334 / .367 |
| W, as the report reads it | .500 / .500 | .500 / .500 | .900 / .921; .868 / .900 | .015 / .005; .008 / .004 | .007 / .002; .005 / .002 |
| W, given its own paintings under the hiding | 1.000 / 1.000 | .978 / .998 | .938 / .981; .953 / .980 | .827 / .845; .732 / .808 | .492 / .405; .356 / .358 |
| N (a life without hidings), given its own paintings | 1.000 / .993 | .980 / .984 | .895 / .919; .930 / .905 | .862 / .799; .786 / .777 | .631 / .549; .445 / .517 |
| F, given its own paintings | .500 / .500 | .500 / .500 | .056 / .035; .016 / .024 | .005 / .003; .001 / .003 | .006 / .004; .003 / .003 |
| no net: a straight line through the last two whole frames, its disc drawn and read | n/a | n/a | 1.000; 1.000 | .957; .955 | .688; .678 |

| The poison discs, behind the band | The side, hidden 8 ticks | The side, hidden 16 ticks | Held within 2 px, hidden 4 ticks: the project's reader; the centre rule | Hidden 8 ticks | Hidden 16 ticks |
|---|---|---|---|---|---|
| S, as the report reads it (hidden pixels marked hidden) | .996 / .998 | .941 / .951 | .946 / .976; .952 / .977 | .655 / .741; .633 / .723 | .174 / .236; .141 / .214 |
| S, given its own paintings under the hiding | .997 / 1.000 | .963 / .986 | .934 / .965; .944 / .971 | .678 / .741; .668 / .728 | .315 / .372; .291 / .352 |
| W, as the report reads it | .500 / .500 | .500 / .500 | .869 / .897; .870 / .894 | .019 / .010; .014 / .008 | .013 / .006; .007 / .005 |
| W, given its own paintings under the hiding | .998 / 1.000 | .971 / .993 | .945 / .964; .954 / .969 | .738 / .772; .729 / .754 | .384 / .374; .365 / .360 |
| N (a life without hidings), given its own paintings | .993 / 1.000 | .961 / .994 | .949 / .992; .964 / .996 | .803 / .912; .769 / .913 | .498 / .621; .446 / .599 |
| F, given its own paintings | .500 / .500 | .500 / .500 | .100 / .099; .085 / .083 | .010 / .009; .007 / .009 | .005 / .004; .002 / .003 |
| no net: a straight line through the last two whole frames, its disc drawn and read | n/a | n/a | .996; .996 | .928; .934 | .570; .547 |

- **The window, dreaming through the hiding, keeps the hidden disc.** After 8 hidden ticks it tells the stretches apart in 1.000 and 1.000 of the paintings, after 16 in .978 and .998 (the state on its mark: .953 and .973).
- **It places the food better than the state on its mark:** within 2 px in .827 and .845 of the paintings after 8 hidden ticks against .618 and .471 (by the centre rule .732 and .808 against .433 and .423), and in .492 and .405 after 16 against .229 and .181.
- **The state itself does better given its own paintings than on the mark it was taught with** (the food): .823 and .789 after 8 hidden ticks (.739 and .745 by the centre rule), .471 and .406 after 16.
- **Given their own paintings, the state and the window are level for the food** (.823 and .789 against .827 and .845 after 8 ticks; .471 and .406 against .492 and .405 after 16), and the window leans ahead for the slow discs (.738 and .772 against .678 and .741; .384 and .374 against .315 and .372).
- **The slow discs with the whole input hidden are the one case where the state on its mark is level or ahead** (the appendix's table): after 8 ticks .738 and .848, where the state given its own paintings has .681 and .742 and the window .739 and .772. It agrees with the dream (section 7).
- **The net that never met a hiding keeps a hidden disc best.** N, the same net as S in a life without hidings (born with the same weights, taught on the same draws), given its own paintings: the food held in .862 and .799 of the paintings after 8 hidden ticks and .631 and .549 after 16 (the centre rule: .786 and .777, .445 and .517); the slow discs in .803 and .912, then .498 and .621. Given its own paintings N never meets the mark "hidden", so this reading is clean for it.
- **F reads .500 exactly, fed or not:** one frame and nothing carried gives one picture for both stretches. The zero holds in the new reading.
- **So it does not take a state to keep a hidden disc, and it does not take hidings in training.** What a state gives here is the same from one frame a tick as a window gives from 8. What the hidings in training give is a net that can go on with no input at all (N cannot: section 7), and they cost (sections 7 and 8).
- **Limits of this reading:** one run each; no net was taught on its own paintings (nor is any net's ordinary dream), and none had met its own paintings inside a band beside real pixels.

### Longer hidings (added after the report's reading)

Every pair above is read 8 to 24 ticks after an empty state, inside the 32-tick stretches the lives learnt from. Pairs whose disc flies free for 33 ticks after T are few for the food (93 pairs of four exams) and more for the slow discs (490). The whole input is hidden; cells hold the side, the share held by the project's reader, by the centre rule, and the share not found within 8 px.

| The poison discs (490 pairs of four exams; the whole input hidden) | Hidden 8 ticks: the side; held (the reader); held (the centre rule); not found | Hidden 16 ticks: the side; held (the reader); held (the centre rule); not found | Hidden 24 ticks: the side; held (the reader); held (the centre rule); not found | Hidden 32 ticks: the side; held (the reader); held (the centre rule); not found |
|---|---|---|---|---|
| S, as it is (hidden pixels marked hidden) | .999 / .999; .750 / .845; .740 / .836; .000 / .000 | .955 / .976; .277 / .376; .252 / .356; .049 / .044 | .775 / .867; .088 / .133; .069 / .118; .237 / .249 | .580 / .688; .025 / .049; .017 / .040; .487 / .531 |
| S, given its own paintings | .999 / 1.000; .677 / .746; .672 / .732; .000 / .000 | .951 / .971; .274 / .337; .259 / .318; .005 / .003 | .790 / .851; .123 / .167; .111 / .152; .068 / .059 | .635 / .702; .072 / .098; .059 / .085; .159 / .161 |
| W, given its own paintings | 1.000 / 1.000; .737 / .762; .730 / .750; .000 / .000 | .969 / .979; .352 / .368; .336 / .351; .002 / .001 | .835 / .870; .169 / .182; .159 / .170; .049 / .044 | .671 / .718; .093 / .095; .081 / .091; .132 / .137 |
| the two stretches' discs are then this far apart on the torus (px, the mean) | 13.5 | 25.5 | 32.6 | 27.1 |

| The food discs (93 pairs of four exams; the whole input hidden) | Hidden 8 ticks: the side; held (the reader); held (the centre rule); not found | Hidden 16 ticks: the side; held (the reader); held (the centre rule); not found | Hidden 24 ticks: the side; held (the reader); held (the centre rule); not found | Hidden 32 ticks: the side; held (the reader); held (the centre rule); not found |
|---|---|---|---|---|
| S, as it is (hidden pixels marked hidden) | 1.000 / 1.000; .787 / .686; .651 / .650; .000 / .013 | .961 / .975; .241 / .226; .142 / .196; .059 / .081 | .735 / .823; .081 / .082; .045 / .065; .251 / .357 | .583 / .646; .028 / .027; .021 / .023; .494 / .616 |
| S, given its own paintings | .999 / .999; .808 / .797; .698 / .764; .000 / .001 | .959 / .991; .338 / .410; .233 / .379; .034 / .013 | .795 / .901; .147 / .187; .086 / .168; .149 / .085 | .657 / .755; .068 / .103; .041 / .091; .274 / .224 |
| W, given its own paintings | 1.000 / 1.000; .849 / .836; .751 / .809; .000 / .000 | .970 / .995; .456 / .375; .332 / .351; .023 / .007 | .866 / .909; .246 / .173; .171 / .147; .117 / .077 | .724 / .750; .120 / .086; .082 / .074; .224 / .233 |
| the two stretches' discs are then this far apart on the torus (px, the mean) | 27.0 | 29.4 | 18.5 | 22.8 |

- **The hold has a horizon.** The state on its mark tells the slow discs' stretches apart in .955 and .976 of the paintings after 16 hidden ticks, in .775 and .867 after 24, and in .580 and .688 after 32. After 32 ticks it finds no disc at all in .487 and .531 of the paintings.
- **Given their own paintings the state and the window lose the way at about the same pace** (after 32 ticks the side is .635 and .702, and .671 and .718) but go on painting a disc (not found in .159 and .161, and .132 and .137).
- **The place goes first:** the slow discs are within 2 px in .277 and .376 of the paintings after 16 hidden ticks and in .088 and .133 after 24.
- The food's sides after 24 and 32 ticks are partly geometry: on the torus the two stretches' discs have come near each other again (18.5 px apart on average after 24 ticks; a food disc is about 18 px wide). The slow discs are 32.6 px apart then.
- **So "longer than a window of frames reaches" holds for a window of 8 frames, up to about 16 to 24 ticks.** The lives' longest single hiding was 24 ticks and their stretches 32; whether a state taught on longer stretches holds longer was not tried.

### The whole input hidden

| Held within 2 px, the food discs, the whole input hidden | Hidden for 1 tick | Hidden for 4 ticks | Hidden for 8 ticks | Hidden for 16 ticks |
|---|---|---|---|---|
| S, the carried state | .996 / .988 | .959 / .956 | .743 / .710 | .252 / .252 |
| W, a window of 8 frames and no state | .995 / .987 | .944 / .952 | .000 / .000 | .000 / .000 |
| F, one frame and no state | .000 / .000 | .000 / .000 | .000 / .000 | .000 / .000 |
| N, the carried state, a life without hidings | .362 / .521 | .027 / .005 | .007 / .002 | .001 / .000 |
| S, its state emptied before the common frame | .398 / .231 | .044 / .036 | .024 / .017 | .012 / .008 |
| N, its state emptied before the common frame | .169 / .162 | .029 / .008 | .015 / .002 | .001 / .000 |
| no net: the last whole frame held still | .000 / .000 | .000 / .000 | .000 / .000 | .000 / .000 |
| no net: a straight line through the last two whole frames as seen | 1.000 / 1.000 | 1.000 / 1.000 | .969 / .969 | .697 / .697 |

| Held within 2 px, the poison discs, the whole input hidden | Hidden for 1 tick | Hidden for 4 ticks | Hidden for 8 ticks | Hidden for 16 ticks |
|---|---|---|---|---|
| S, the carried state | 1.000 / 1.000 | .976 / .986 | .738 / .848 | .261 / .407 |
| W, a window of 8 frames and no state | 1.000 / 1.000 | .925 / .934 | .000 / .000 | .000 / .000 |
| F, one frame and no state | .000 / .000 | .000 / .000 | .000 / .000 | .000 / .000 |
| N, the carried state, a life without hidings | .803 / .602 | .061 / .033 | .007 / .008 | .004 / .000 |
| S, its state emptied before the common frame | .782 / .784 | .119 / .146 | .033 / .041 | .008 / .009 |
| N, its state emptied before the common frame | .337 / .548 | .086 / .066 | .004 / .017 | .003 / .000 |
| no net: the last whole frame held still | .967 / .967 | .000 / .000 | .000 / .000 | .000 / .000 |
| no net: a straight line through the last two whole frames as seen | 1.000 / 1.000 | 1.000 / 1.000 | .938 / .938 | .564 / .564 |

- **A band is not the easier case.** With everything hidden S holds the food in .743 and .710 of the paintings after 8 ticks, behind a band in .618 and .471 (by the centre rule .620 and .669 against .433 and .423). After 16 ticks half of the food's bands are the whole input anyway (the table of bands below). I did not look into why.
- The side with the whole input hidden is .999 and 1.000 after 8 ticks and .972 and .981 after 16 (the appendix's tables).

### S beside W where the window still sees

Pair by pair on the same pairs, with a standard error that takes a free flight as one case (a flight gives several overlapping pairs):

| Number (the band) | Kind | S less W, seed 1 (± a standard error over flights) | S less W, seed 2 |
|---|---|---|---|
| the side, hidden 1 tick | food | .000 ± .000 | .000 ± .001 |
| the side, hidden 1 tick | poison | .000 ± .000 | +.000 ± .000 |
| held within 2 px, hidden 1 tick | food | +.002 ± .003 | +.004 ± .004 |
| held within 2 px, hidden 1 tick | poison | +.000 ± .000 | +.000 ± .000 |
| the finer reader's distance, px (below 0: S nearer), hidden 1 tick | food | +.01 ± .01 | +.00 ± .01 |
| the finer reader's distance, px (below 0: S nearer), hidden 1 tick | poison | −.01 ± .01 | −.03 ± .01 |
| the side, hidden 4 ticks | food | .000 ± .000 | −.002 ± .001 |
| the side, hidden 4 ticks | poison | +.002 ± .001 | +.000 ± .000 |
| held within 2 px, hidden 4 ticks | food | +.018 ± .010 | −.017 ± .013 |
| held within 2 px, hidden 4 ticks | poison | +.077 ± .011 | +.079 ± .009 |
| the finer reader's distance, px (below 0: S nearer), hidden 4 ticks | food | −.14 ± .03 | +.11 ± .04 |
| the finer reader's distance, px (below 0: S nearer), hidden 4 ticks | poison | −.29 ± .03 | −.32 ± .02 |

| Arm (behind the band) | Food held, hidden 4 ticks: the project's reader; the centre rule | Poison held, hidden 4 ticks | Food: the middle distance (px), hidden 4 ticks | Poison: the middle distance | Food held, hidden 8 ticks | Poison held, hidden 8 ticks |
|---|---|---|---|---|---|---|
| S, given all 8 whole frames | .919 / .904; .914 / .874 | .946 / .976; .952 / .977 | .57 / .98 | .81 / .69 | .618 / .471; .433 / .423 | .655 / .741; .633 / .723 |
| S, given the last 4 | .917 / .878; .908 / .855 | .924 / .960; .932 / .962 | .58 / .99 | .86 / .77 | .604 / .461; .426 / .412 | .638 / .696; .612 / .678 |
| S, given the last 2 | .886 / .806; .834 / .771 | .772 / .812; .765 / .806 | .71 / 1.20 | 1.22 / 1.11 | .535 / .394; .356 / .354 | .451 / .491; .422 / .470 |
| W (its window holds the last 4 whole frames after 4 hidden ticks) | .900 / .921; .868 / .900 | .869 / .897; .870 / .894 | .75 / .88 | 1.08 / .96 | .015 / .005; .008 / .004 | .019 / .010; .014 / .008 |

- **The food discs: not told apart** (after 4 hidden ticks the share held differs by +.018 and −.017).
- **The slow discs: the state holds them more often than the window** after 4 hidden ticks (+.077 and +.079 of the share held, and .29 and .32 px nearer): the same sign on both seeds and over .03, so by the plan's rule it counts.
- **The lead shrinks over the second half of the lives** (the reader's find): +.162 and +.137 at 35,000 ticks, +.047 and +.045 at 60,000 (section 8). The window was still learning this (.758 and .826 held, then .928 and .945).
- **The lead is not the frames S was shown.** After 4 hidden ticks the window holds the last 4 whole frames. Given only those 4, S reads .924 and .960 against the window's .869 and .897; given only 2, .772 and .812. Why the state does better from the same frames was not looked into.

### Against a straight line

| A straight line through the last two whole frames (no net) | Not hidden (n = 0) | Hidden for 1 tick | Hidden for 4 ticks | Hidden for 8 ticks | Hidden for 16 ticks |
|---|---|---|---|---|---|
| by the centroid of the pixels the disc covers: within 2 px | 1.000 | 1.000 | 1.000 | .938 | .564 |
| by the centroid of the pixels the frames show: within 2 px | 1.000 | 1.000 | .902 | .559 | .229 |
| the first, its disc drawn and read: the project's reader; the centre rule | 1.000; 1.000 | 1.000; 1.000 | .996; .996 | .928; .934 | .570; .547 |
| the second, its disc drawn and read: the project's reader; the centre rule | 1.000; 1.000 | .998; .998 | .881; .891 | .541; .535 | .223; .217 |

- **The food: every net is under the line.** A straight line through the disc's places in the last two whole frames, its disc drawn and read as a painting is, holds .957 after 8 ticks and .688 after 16 (the appendix; by its distance alone .969 and .697). The best of the nets, N given its own paintings, has .862 and .799, then .631 and .549.
- **The slow discs: it depends on what the line may know.** The line in the tables above uses the centroid of every pixel a poison disc covers; a frame shows the checker half of them. By the pixels shown the line holds the poison in .559 of the cases after 8 ticks and .229 after 16 (drawn and read: .541 and .223), not .938 and .564. S on its mark (.655 and .741, then .174 and .236) is over that line after 8 ticks and level after 16; under the line that knows the whole outline it is well below. A better observer could fit a circle to the checker, so neither line is the last word.

### The sample, the bands, and the disc's size

| Kind | Pairs | Free flights they come from | Discs | Mean radius of the pairs' discs (px) |
|---|---|---|---|---|
| food | 256 | 162 | 32 | 8.83 |
| poison | 256 | 203 | 32 | 6.12 |

| Kind | n = 1: mean width (px); share with the whole input hidden | n = 4: mean width (px); share with the whole input hidden | n = 8: mean width (px); share with the whole input hidden | n = 16: mean width (px); share with the whole input hidden |
|---|---|---|---|---|
| food | 22.6; .000 | 28.5; .000 | 36.3; .000 | 51.0; .496 |
| poison | 16.2; .000 | 19.2; .000 | 23.2; .000 | 31.2; .000 |

| Kind and size | Pairs | S held, hidden 8 ticks: seed 1 / seed 2 | S held, hidden 16 ticks | W held, hidden 4 ticks |
|---|---|---|---|---|
| food, under 9 px | 161 | .647 / .447 | .242 / .168 | .887 / .942 |
| food, 9 px and more | 95 | .568 / .511 | .209 / .204 | .924 / .885 |
| poison, under 6.5 px | 180 | .631 / .727 | .169 / .221 | .856 / .878 |
| poison, 6.5 px and more | 76 | .713 / .774 | .185 / .272 | .898 / .944 |

- The 256 pairs a kind come from 162 free flights of the food discs and 203 of the poison discs (32 discs a kind; counted from the exam's own record of each disc's steps, after the report's reader found my first count, 168 and 216, to follow a rule of thumb). A share near .9 has a standard error of about .02 by flights.
- "Hidden for 16 ticks behind the band" is the whole input in half of the food pairs: a food disc going 24 px each way across the band needs more than the widest band of the lives.
- By the project's reader seed 2's lower share for the food lies on the smaller discs; by the centre rule there is no such split (the subsection on the stricter reader).

### The controls

| The side with what is carried emptied; the side exchanged plus the side as it is (the food) | Emptied, n = 1 | Emptied, n = 4 | Emptied, n = 8 | Emptied, n = 16 | Exchanged + as it is, n = 1 | Exchanged + as it is, n = 4 | Exchanged + as it is, n = 8 | Exchanged + as it is, n = 16 |
|---|---|---|---|---|---|---|---|---|
| S, the carried state; the band | .500 / .500 | .500 / .500 | .500 / .500 | .500 / .500 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| S, the carried state; the whole input hidden | .500 / .500 | .500 / .500 | .500 / .500 | .500 / .500 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| W, a window of 8 frames and no state; the band | .500 / .500 | .500 / .500 | .500 / .500 | .500 / .500 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| W, a window of 8 frames and no state; the whole input hidden | .500 / .500 | .500 / .500 | .500 / .500 | .500 / .500 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| F, one frame and no state; the band | .500 / .500 | .500 / .500 | .500 / .500 | .500 / .500 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| F, one frame and no state; the whole input hidden | .500 / .500 | .500 / .500 | .500 / .500 | .500 / .500 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| N, the carried state, a life without hidings; the band | .500 / .500 | .500 / .500 | .500 / .500 | .500 / .500 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| N, the carried state, a life without hidings; the whole input hidden | .500 / .500 | .500 / .500 | .500 / .500 | .500 / .500 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |

| Arm | Paintings read with what is carried exchanged | Not the partner's reading | Cells (a seed, a checkpoint, a hiding) with one or more |
|---|---|---|---|
| S, the carried state | 98,304 | 1 | 1 |
| W, a window of 8 frames and no state | 98,304 | 2 | 1 |
| F, one frame and no state | 98,304 | 12 | 6 |
| N, the carried state, a life without hidings | 98,304 | 7 | 6 |
| all four arms | 393,216 | 22 | 14 |

- **With what is carried emptied before the first hidden tick every arm reads .500 exactly.**
- **With it exchanged between the two stretches of a pair the readings are exchanged, up to the last bits of a card:** of 393,216 paintings 22 are not their partner's reading (near ties, decided by the last bits of two passes), in 14 cells; one cell of the appendix's table shows it (1.001). Nothing but what is carried tells the stretches apart: no leak through the order in a pass, the band or the scoring.

## 7. The dream on the standard exam

64 whole real ticks, then 32 dreamed ticks, on the working exam's 256 starts (worlds with all four discs, bounces among them).

| Arm and way to dream | Next-frame skill | Food held at dreamed tick 4 | Tick 8 | Tick 16 | Poison held at dreamed tick 8 | Tick 16 | Food: whole ticks held in most dreams | Poison: whole ticks |
|---|---|---|---|---|---|---|---|---|
| S, the carried state; the painted frame fed back | .167 / .205 | .914 / .850 | .622 / .614 | .198 / .218 | .646 / .687 | .245 / .279 | 9.50 / 9.50 | 9.67 / 10.50 |
| S, the carried state; in the state alone | .167 / .205 | .919 / .829 | .564 / .513 | .151 / .142 | .692 / .752 | .248 / .295 | 8.50 / 7.67 | 10.33 / 12.17 |
| W, a window of 8 frames and no state; the painted frame fed back | .175 / .182 | .906 / .869 | .651 / .626 | .231 / .215 | .685 / .694 | .308 / .298 | 10.17 / 9.67 | 10.67 / 10.83 |
| F, one frame and no state; the painted frame fed back | −.263 / −.242 | .108 / .083 | .023 / .019 | .008 / .011 | .054 / .042 | .015 / .016 | 1.00 / 1.00 | 2.00 / 2.00 |
| N, the carried state, a life without hidings; the painted frame fed back | .036 / .243 | .914 / .783 | .729 / .613 | .328 / .259 | .805 / .798 | .416 / .431 | 11.83 / 10.00 | 13.83 / 14.00 |
| N, the carried state, a life without hidings; in the state alone | .036 / .243 | .031 / .014 | .005 / .005 | .005 / .000 | .008 / .018 | .007 / .000 | 1.00 / 1.50 | 2.00 / 1.67 |
| no net: a ruler through the last two frames | n/a | .807 / .807 | .635 / .635 | .297 / .297 | .750 / .750 | .369 / .369 | 10.00 / 10.00 | 13.00 / 13.00 |
| no net: the last frame held still | 0 | .020 / .020 | .008 / .008 | .006 / .006 | .023 / .023 | .006 / .006 | 1.00 / 1.00 | 2.00 / 2.00 |

| Arm and way to dream | Food: off its heading, px a tick | Food: pace | Poison: off its heading, px a tick | Poison: pace | Food on its course held at dreamed tick 8 | Poison on its course held at dreamed tick 8 |
|---|---|---|---|---|---|---|
| S, the carried state; the painted frame fed back | .195 / .240 | .974 / .992 | .208 / .193 | .958 / .961 | .745 / .742 | .708 / .755 |
| S, the carried state; in the state alone | .188 / .222 | .961 / .998 | .172 / .150 | .951 / .950 | .697 / .647 | .775 / .848 |
| W, a window of 8 frames and no state; the painted frame fed back | .206 / .214 | .960 / .990 | .200 / .188 | .957 / .950 | .756 / .757 | .752 / .777 |
| F, one frame and no state; the painted frame fed back | .529 / .558 | .240 / .272 | .306 / .310 | .078 / .046 | .006 / .009 | .024 / .021 |
| N, the carried state, a life without hidings; the painted frame fed back | .156 / .220 | .959 / .932 | .150 / .140 | .973 / .976 | .879 / .771 | .870 / .910 |
| N, the carried state, a life without hidings; in the state alone | .841 / n/a | 1.107 / n/a | .790 / n/a | 1.449 / n/a | .004 / .003 | .006 / .009 |
| no net: a ruler through the last two frames | .078 / .078 | .999 / .999 | .098 / .098 | 1.001 / 1.001 | .986 / .986 | .950 / .950 |

Two arms start by start (added after the report's reading; a difference with its standard error over the 256 starts, and the number of the six checkpoints at which it has that sign):

| The share held, one arm less another, start by start (± a standard error over the 256 starts; the checkpoints of six with that sign) | Food, dreamed tick 8 | Food, tick 16 | Poison, dreamed tick 8 | Poison, tick 16 |
|---|---|---|---|---|
| N less S (both with the painted frame fed back) | +.107 ± .012 (6 of 6) / .000 ± .015 (3 of 6) | +.130 ± .012 (6 of 6) / +.041 ± .012 (4 of 6) | +.160 ± .012 (6 of 6) / +.111 ± .013 (6 of 6) | +.170 ± .014 (6 of 6) / +.152 ± .014 (6 of 6) |
| W less S (fed back) | +.029 ± .013 (6 of 6) / +.012 ± .013 (3 of 6) | +.033 ± .011 (5 of 6) / −.003 ± .010 (3 of 6) | +.039 ± .014 (6 of 6) / +.007 ± .013 (3 of 6) | +.062 ± .012 (6 of 6) / +.019 ± .012 (3 of 6) |
| N less W (fed back) | +.078 ± .015 (6 of 6) / −.012 ± .017 (5 of 6) | +.097 ± .014 (6 of 6) / +.044 ± .013 (6 of 6) | +.120 ± .013 (6 of 6) / +.104 ± .014 (6 of 6) | +.108 ± .015 (6 of 6) / +.133 ± .014 (6 of 6) |
| S in the state alone less S fed back | −.058 ± .014 (4 of 6) / −.101 ± .016 (6 of 6) | −.047 ± .011 (5 of 6) / −.076 ± .012 (6 of 6) | +.047 ± .014 (5 of 6) / +.064 ± .013 (6 of 6) | +.002 ± .013 (3 of 6) / +.016 ± .014 (4 of 6) |

- **Reading 3, S against W with the painted frame fed back: not told apart by the rule.** The food is held at dreamed tick 8 in .622 and .614 of the cases by S and in .651 and .626 by W (differences of .029 and .012; the rule asks .03 on both seeds, and seed 2 fails it whatever seed 1 reads). Both are at the straight line through the last two frames (.635).
- **On seed 1 the window leans ahead** (the reader's find): at all six checkpoints for the food at dreamed tick 8 (+.029 ± .013) and for the poison (+.039 ± .014; +.062 ± .012 at tick 16). On seed 2 there is no lean (+.012, −.003, +.007 and +.019, at 3 checkpoints of six). W is born with other weights than S, and there is one run.
- **So a net given one frame a tick and a state dreams about as a net given 8 frames does.**
- **Reading 3, in the state alone against the painted frame fed back (S): the food is held less often in the state alone** (.564 and .513 against .622 and .614: .058 and .101 less, so it counts by the rule; at 4 and at 6 of the six checkpoints). I had expected "within .05".
- **The slow discs go the other way:** the poison is held at dreamed tick 8 in .692 and .752 of the cases in the state alone and in .646 and .687 with the painted frame fed back (+.047 ± .014 and +.064 ± .013), and its heading is finer (off by .172 and .150 px a tick against .208 and .193). The rule's number was the food; this stands beside it. It is what I expected for slow things (a sharp frame fed back has no place for a part of a pixel, vm-00141), and that reason was not tested here.
- **The two ways to dream were not taught alike.** A quarter of the lives' hidings hid the whole input, with the whole next frame to paint at every hidden tick: the dream in the state alone is a taught task. The dream with the painted frame fed back was never taught. That makes "less often in the state alone" for the food the firmer.
- **By checkpoint the food's gap closes on seed 1 and not steadily on seed 2** (section 8): at 60,000 ticks the two ways are level on seed 1 (.664 and .664) and .023 apart on seed 2, where it was .129 apart one checkpoint earlier. The six-checkpoint means are the reading.
- **Hidings cost the ordinary dream** (the reader's find). N, the same net in a life without hidings, holds the slow discs at dreamed tick 8 more often than S by .160 ± .012 and .111 ± .013, at all twelve checkpoints, and more often than W by .120 and .104. For the food N is ahead on seed 1 (+.107 ± .012, six of six checkpoints) and level on seed 2 (.000). By the plan's own rule the poison's difference counts on both seeds. N's poison (.805 and .798) is over the straight line's .750.
- **N cannot dream in the state alone at all** (.005 and .005). That is the withdrawn reading 4 again: it has never met an input marked hidden, and what its state would do with one cannot be told from that.
- **Beside the project's other models on this exam** (their reports' numbers; other lives, other budgets). The food held at dreamed tick 8: vm-00151's net given a frame and a movement image .638 and .584; vm-00150's small CNN with 8 frames .507, .544 and .592; the frame-code transformer with a loss on dreamed ticks .600, .584 and .551. S and W are at that level; N is above it on seed 1 (.729). The next frame of new discs: S .167 and .205 and W .175 and .182, where vm-00140's CNN with 8 frames has .257, .262 and .340 and the frame-code transformers of vm-00138 .506 to .603. These nets place a dreamed disc as well as the best and paint the next frame worse than all of them.
- **One frame and no state cannot dream** (F: the food held at dreamed tick 8 in .023 and .019 of the cases, its next frame worse than copying the last, −.263 and −.242): a net that cannot know the way paints both ways, as vm-00151's net given the frame alone did.

Where N's next frame of new discs is worse than S's on seed 1 (skill .036 against .167; on seed 2 N is the better, .243 against .205). The skill by kind of pixel, and N's summed squared error a frame less S's:

| Arm (the dream's first tick, the painted frame fed back) | Skill against copying, in the food discs' pixels: seed 1 / seed 2 | In the poison discs' pixels | In the dots' pixels | The error where nothing is (rms, grey levels; copying has none) |
|---|---|---|---|---|
| S, the carried state | .709 / .365 | .475 / .430 | .334 / .301 | 11.4 / 7.0 |
| W, a window of 8 frames and no state | .701 / .315 | .440 / .417 | .347 / .325 | 11.3 / 7.1 |
| F, one frame and no state | .232 / −.186 | .119 / −.003 | .256 / .281 | 13.0 / 9.2 |
| N, the carried state, a life without hidings | .676 / .436 | .205 / .393 | .304 / .295 | 12.5 / 6.9 |

| The dream's first tick: N's summed squared error a frame less S's | In all | In the food discs' pixels | In the poison discs' pixels | In the dots' pixels | Where nothing is | Where nothing is: rms a pixel, N against S |
|---|---|---|---|---|---|---|
| seed 1 | +144.6k | +19.1k (13%) | +31.9k (22%) | +11.9k (8%) | +81.7k (56%) | 12.5 against 11.4 |
| seed 2 | −41.3k | −40.8k | +4.4k | +2.4k | −7.4k | 6.9 against 7.0 |

- **Most of it is where nothing is** (the reader's correction: I had named the poison discs' pixels, from the skills by kind, which do not weigh the pixels). Of N's extra squared error on seed 1, 56% lies where nothing is (12.5 against 11.4 grey levels over some 3,190 pixels a frame), 22% in the poison discs' pixels, 13% in the food's and 8% in the dots'.
- Every life of seed 1 paints about 11 to 12 grey levels of error where nothing is, and seed 2's lives about 7; why was not looked into. The pixel error and the place say different things, as before (vm-00145).

**Does the state's age matter?** The lives learn from stretches of 32 ticks run from an empty state; the exam shows 64 real ticks first. At 60,000 ticks, with 8, 32, 64 and 256 real ticks before the dream (240 starts):

| Arm, seed and way to dream | 8 real ticks: next-frame skill; food held at dreamed tick 8; poison | 32 real ticks: next-frame skill; food held at dreamed tick 8; poison | 64 real ticks: next-frame skill; food held at dreamed tick 8; poison | 256 real ticks: next-frame skill; food held at dreamed tick 8; poison |
|---|---|---|---|---|
| S, seed 1, the painted frame fed back | .163; .694; .681 | .159; .677; .665 | .158; .675; .667 | .158; .671; .662 |
| S, seed 2, the painted frame fed back | .206; .608; .662 | .197; .606; .671 | .196; .606; .669 | .196; .596; .669 |
| S, seed 1, in the state alone | .163; .683; .742 | .159; .671; .731 | .158; .671; .731 | .158; .671; .731 |
| S, seed 2, in the state alone | .206; .583; .790 | .197; .581; .802 | .196; .581; .798 | .196; .579; .798 |
| W, seed 1, the painted frame fed back | .197; .700; .733 | .197; .700; .733 | .197; .700; .733 | .197; .700; .733 |
| W, seed 2, the painted frame fed back | .186; .679; .710 | .186; .679; .710 | .186; .679; .710 | .186; .679; .710 |
| N, seed 1, the painted frame fed back | .002; .760; .838 | .018; .754; .833 | .019; .750; .838 | .019; .750; .840 |
| N, seed 2, the painted frame fed back | .217; .629; .821 | .214; .606; .808 | .213; .615; .802 | .213; .619; .800 |

- **Not for the dream's first 8 ticks:** from 8 real ticks on, no number of the table moves by more than .023 (S in the state alone: .683, .671, .671 and .671 of the food held at dreamed tick 8 on seed 1). A state 256 ticks old dreams as one 8 ticks old does. W's rows are the same by construction: a window of 8 frames holds nothing older.

## 8. By checkpoint, on other exams, and the lives' own pictures

| The readings' numbers by checkpoint (the food discs) | 35k | 40k | 45k | 50k | 55k | 60k |
|---|---|---|---|---|---|---|
| S, the carried state; the side, hidden 8 ticks (band) | .998 / 1.000 | 1.000 / .998 | .998 / .996 | 1.000 / 1.000 | .994 / 1.000 | .998 / 1.000 |
| S, the carried state; held within 2 px, hidden 8 ticks (band) | .443 / .393 | .596 / .414 | .648 / .408 | .592 / .525 | .672 / .490 | .756 / .594 |
| S, the carried state; the side, not hidden | 1.000 / .998 | 1.000 / .996 | 1.000 / .998 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / .998 |
| S, the carried state; the dream, the painted frame fed back: held at dreamed tick 8 | .568 / .568 | .613 / .586 | .670 / .635 | .635 / .658 | .582 / .629 | .664 / .605 |
| S, the carried state; the dream in the state alone: held at dreamed tick 8 | .385 / .451 | .555 / .504 | .611 / .492 | .557 / .549 | .613 / .500 | .664 / .582 |
| W, a window of 8 frames and no state; the side, hidden 8 ticks (band) | .500 / .500 | .500 / .500 | .500 / .500 | .500 / .500 | .500 / .500 | .500 / .500 |
| W, a window of 8 frames and no state; held within 2 px, hidden 8 ticks (band) | .016 / .004 | .018 / .004 | .018 / .010 | .014 / .008 | .016 / .000 | .010 / .004 |
| W, a window of 8 frames and no state; the side, not hidden | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| W, a window of 8 frames and no state; the dream, the painted frame fed back: held at dreamed tick 8 | .598 / .590 | .625 / .621 | .686 / .586 | .645 / .658 | .662 / .621 | .693 / .678 |
| F, one frame and no state; the side, hidden 8 ticks (band) | .500 / .500 | .500 / .500 | .500 / .500 | .500 / .500 | .500 / .500 | .500 / .500 |
| F, one frame and no state; held within 2 px, hidden 8 ticks (band) | .004 / .004 | .018 / .008 | .012 / .014 | .014 / .012 | .020 / .008 | .016 / .010 |
| F, one frame and no state; the side, not hidden | .500 / .500 | .500 / .500 | .500 / .500 | .500 / .500 | .500 / .500 | .500 / .500 |
| F, one frame and no state; the dream, the painted frame fed back: held at dreamed tick 8 | .018 / .021 | .021 / .023 | .020 / .020 | .020 / .016 | .035 / .018 | .023 / .014 |
| N, the carried state, a life without hidings; the side, hidden 8 ticks (band) | .506 / .500 | .496 / .496 | .486 / .500 | .498 / .506 | .484 / .498 | .494 / .498 |
| N, the carried state, a life without hidings; held within 2 px, hidden 8 ticks (band) | .000 / .000 | .000 / .000 | .000 / .000 | .000 / .000 | .000 / .000 | .000 / .000 |
| N, the carried state, a life without hidings; the side, not hidden | 1.000 / 1.000 | 1.000 / .998 | 1.000 / 1.000 | 1.000 / .998 | 1.000 / .998 | 1.000 / .998 |
| N, the carried state, a life without hidings; the dream, the painted frame fed back: held at dreamed tick 8 | .693 / .639 | .732 / .592 | .732 / .584 | .727 / .635 | .752 / .619 | .740 / .611 |
| N, the carried state, a life without hidings; the dream in the state alone: held at dreamed tick 8 | .012 / .000 | .000 / .012 | .002 / .008 | .000 / .006 | .014 / .002 | .004 / .004 |

| S, behind the band | 35k | 40k | 45k | 50k | 55k | 60k |
|---|---|---|---|---|---|---|
| the food, hidden 8 ticks: the project's reader | .443 / .393 | .596 / .414 | .648 / .408 | .592 / .525 | .672 / .490 | .756 / .594 |
| the food, hidden 8 ticks: the centre rule | .221 / .355 | .389 / .375 | .482 / .350 | .422 / .473 | .453 / .441 | .629 / .541 |
| the food, hidden 8 ticks: the painted area | 1.48 / 1.04 | 1.49 / 1.04 | 1.48 / 1.05 | 1.49 / 1.08 | 1.44 / 1.07 | 1.45 / 1.07 |
| the food, hidden 16 ticks: the project's reader | .105 / .129 | .168 / .193 | .266 / .096 | .170 / .221 | .281 / .160 | .387 / .289 |
| the food, hidden 16 ticks: the centre rule | .049 / .115 | .090 / .172 | .160 / .078 | .090 / .188 | .154 / .150 | .240 / .258 |
| the food, hidden 16 ticks: the painted area | 1.32 / 1.01 | 1.32 / 1.02 | 1.37 / .99 | 1.28 / 1.04 | 1.36 / 1.00 | 1.38 / 1.05 |
| the poison, hidden 8 ticks: the project's reader | .566 / .646 | .631 / .719 | .641 / .713 | .658 / .748 | .688 / .807 | .748 / .814 |
| the poison, hidden 8 ticks: the centre rule | .529 / .623 | .615 / .699 | .627 / .674 | .619 / .740 | .678 / .805 | .730 / .799 |
| the poison, hidden 8 ticks: the painted area | 1.20 / 1.02 | 1.21 / .98 | 1.32 / 1.07 | 1.49 / 1.02 | 1.24 / 1.08 | 1.23 / 1.05 |
| the poison, hidden 16 ticks: the project's reader | .117 / .131 | .141 / .201 | .180 / .195 | .166 / .252 | .197 / .316 | .242 / .322 |
| the poison, hidden 16 ticks: the centre rule | .096 / .105 | .127 / .180 | .139 / .193 | .117 / .227 | .160 / .283 | .205 / .297 |
| the poison, hidden 16 ticks: the painted area | 1.12 / .93 | 1.10 / .94 | 1.28 / .99 | 1.41 / 1.00 | 1.27 / 1.06 | 1.19 / .98 |

| By checkpoint | 35k | 40k | 45k | 50k | 55k | 60k |
|---|---|---|---|---|---|---|
| S less W, the poison held after 4 hidden ticks | +.162 / +.137 | +.107 / +.059 | +.066 / +.074 | +.031 / +.086 | +.049 / +.072 | +.047 / +.045 |
| W, the poison held after 4 hidden ticks | .758 / .826 | .863 / .914 | .867 / .891 | .898 / .898 | .898 / .910 | .928 / .945 |
| S, the poison held after 4 hidden ticks | .920 / .963 | .971 / .973 | .934 / .965 | .930 / .984 | .947 / .982 | .975 / .990 |
| S, the side after 16 hidden ticks (the food) | .912 / .945 | .953 / .969 | .965 / .953 | .943 / .992 | .957 / .982 | .986 / .994 |
| S, the side after 16 hidden ticks (the poison) | .951 / .904 | .895 / .928 | .949 / .951 | .932 / .971 | .947 / .980 | .971 / .973 |
| S, the food held at dreamed tick 8: in the state alone less fed back | −.184 / −.117 | −.059 / −.082 | −.059 / −.143 | −.078 / −.109 | +.031 / −.129 | .000 / −.023 |

- **The place of a hidden disc was still being learnt:** S's share of food discs held after 8 hidden ticks rises from .443 and .393 at 35,000 ticks to .756 and .594 at 60,000 by the project's reader, and from .221 and .355 to .629 and .541 by the centre rule. The painted area does not grow (seed 1: 1.48, then 1.45).
- **The side is at its ceiling throughout after 8 hidden ticks, and still rising after 16** (.912 and .945, then .986 and .994).
- The dream in the state alone rises too (.385 and .451 to .664 and .582) and the fed dream hardly (.568 and .568 to .664 and .605).
- **A six-checkpoint mean can hide a trend:** the state's lead over the window on the slow discs after 4 hidden ticks is +.162 and +.137 at 35,000 ticks and +.047 and +.045 at 60,000.

| At 60,000 ticks, on four exams (the food discs) | The working exam | Spare 3001 | Spare 3002 | Spare 3003 |
|---|---|---|---|---|
| S, the carried state; the side, not hidden | 1.000 / .998 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| S, the carried state; the side, hidden 8 ticks | .998 / 1.000 | 1.000 / 1.000 | .998 / 1.000 | 1.000 / 1.000 |
| S, the carried state; the side, hidden 16 ticks | .986 / .994 | .993 / .995 | .979 / .994 | .989 / .994 |
| S, the carried state; held, hidden 8 ticks | .756 / .594 | .794 / .614 | .782 / .615 | .764 / .631 |
| S, the carried state; held, hidden 16 ticks | .387 / .289 | .367 / .237 | .381 / .298 | .284 / .304 |
| W, a window of 8 frames and no state; the side, not hidden | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| W, a window of 8 frames and no state; the side, hidden 8 ticks | .500 / .500 | .500 / .500 | .500 / .500 | .500 / .500 |
| W, a window of 8 frames and no state; the side, hidden 16 ticks | .500 / .500 | .500 / .500 | .500 / .500 | .500 / .500 |
| W, a window of 8 frames and no state; held, hidden 8 ticks | .010 / .004 | .002 / .005 | .016 / .006 | .003 / .003 |
| W, a window of 8 frames and no state; held, hidden 16 ticks | .004 / .002 | .009 / .007 | .010 / .002 | .006 / .006 |
| F, one frame and no state; the side, not hidden | .500 / .500 | .500 / .500 | .500 / .500 | .500 / .500 |
| F, one frame and no state; the side, hidden 8 ticks | .500 / .500 | .500 / .500 | .500 / .500 | .500 / .500 |
| F, one frame and no state; the side, hidden 16 ticks | .500 / .500 | .500 / .500 | .500 / .500 | .500 / .500 |
| F, one frame and no state; held, hidden 8 ticks | .016 / .010 | .005 / .017 | .012 / .008 | .000 / .006 |
| F, one frame and no state; held, hidden 16 ticks | .000 / .000 | .002 / .000 | .010 / .006 | .003 / .003 |
| N, the carried state, a life without hidings; the side, not hidden | 1.000 / .998 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / .997 |
| N, the carried state, a life without hidings; the side, hidden 8 ticks | .494 / .498 | .483 / .502 | .488 / .504 | .491 / .506 |
| N, the carried state, a life without hidings; the side, hidden 16 ticks | .447 / .443 | .443 / .427 | .457 / .428 | .446 / .426 |
| N, the carried state, a life without hidings; held, hidden 8 ticks | .000 / .000 | .000 / .000 | .000 / .000 | .000 / .000 |
| N, the carried state, a life without hidings; held, hidden 16 ticks | .000 / .000 | .000 / .000 | .000 / .000 | .000 / .000 |

- On three exams of other discs the last weights read as on the working exam: the food held after 8 hidden ticks in .756 to .794 of the paintings on seed 1 and .594 to .631 on seed 2; after 16 ticks .284 to .387 and .237 to .304 (the project's reader; by the centre rule after 8 ticks .629 to .656 and .537 to .559, section 6).

The life's own picture: the next frame painted from the state that is never reset, before the net learns from it, over the last 10,000 ticks (rms a pixel, grey levels):

| Arm | The next frame from the state never reset (rms, grey levels) | Copying the frame before | After a tick given whole | Copying, those ticks | Share of ticks whose last input was hidden | The state's rms |
|---|---|---|---|---|---|---|
| S, the carried state | 12.39 / 12.63 | 16.81 / 16.41 | 8.07 / 7.91 | 16.79 / 16.42 | .454 / .463 | .453 / .432 |
| W, a window of 8 frames and no state | 14.51 / 14.44 | 16.81 / 16.41 | 8.64 / 8.26 | 16.79 / 16.42 | .454 / .463 | .236 / .214 |
| F, one frame and no state | 20.89 / 19.89 | 16.81 / 16.41 | 16.20 / 15.02 | 16.79 / 16.42 | .454 / .463 | .254 / .208 |
| N, the carried state, a life without hidings | 6.64 / 6.46 | 16.81 / 16.41 | 6.64 / 6.46 | 16.81 / 16.41 | .000 / .000 | .307 / .302 |

The same weights at the life's end, frozen, on the life's own world for 6,000 ticks after its end (added after the report's reading: nothing here was learnt from, so no number is flattered by memory; the hidings are drawn by the lives' rule):

| Arm (the last weights, frozen, on the life's own world after its end; rms a pixel, grey levels) | Given every tick whole | Given hidings: after a tick given whole | The 1st whole tick after a hiding | The 2nd | The 3rd | The 4th and later | Given hidings: all ticks | Copying the frame before |
|---|---|---|---|---|---|---|---|---|
| S, the carried state | 7.61 / 7.57 | 7.87 / 7.81 | 10.03 / 9.54 | 8.33 / 8.31 | 8.00 / 7.87 | 7.67 / 7.60 | 12.10 / 11.73 | 16.77 / 16.43 |
| W, a window of 8 frames and no state | 8.11 / 7.70 | 8.47 / 8.14 | 12.06 / 11.44 | 9.07 / 8.92 | 8.61 / 8.23 | 8.12 / 7.74 | 14.66 / 13.83 | 16.77 / 16.43 |
| F, one frame and no state | 17.05 / 15.74 | 17.04 / 15.71 | 16.82 / 15.50 | 17.04 / 15.65 | 16.99 / 15.86 | 17.06 / 15.72 | 21.39 / 20.16 | 16.77 / 16.43 |
| N, the carried state, a life without hidings | 6.62 / 6.39 | 9.75 / 9.94 | 20.69 / 18.60 | 17.56 / 17.56 | 13.99 / 15.09 | 7.29 / 7.39 | 24.03 / 21.28 | 16.77 / 16.43 |

- **A state that is never reset stays sound for a whole life:** after a tick given whole, S's next frame is off by 8.07 and 7.91 grey levels where copying the frame before is off by 16.79 and 16.42. Over all ticks, the hidden ones too, 12.39 and 12.63; the window's 14.51 and 14.44.
- **The hidings cost at the next frame on the life's own discs.** Frozen and given every tick whole, S is off by 7.61 and 7.57 grey levels and N, with no hidings in its life, by 6.62 and 6.39: 1.0 and 1.2 grey levels. Inside a run with hidings S reads 7.87 and 7.81 after a tick given whole; the difference is the first three whole ticks after a hiding (10.03 and 9.54 one tick after, then 8.33 and 8.31, then 8.00 and 7.87; later 7.67 and 7.60).
- On the exam's new discs the next frame shows that cost on seed 2 only (section 7).
- **One frame and no state is at copying** on its own world after the life's end (F: 17.05 and 15.74 against copying's 16.77 and 16.43).
- On a hidden tick of a life the weights are a second way in (each tick's learning step has the whole frame as its target), so the life table's all-ticks column is not a clean reading of the state (the code reader's caveat).

## 9. The independent readings

**The code, beside the lives** (`exp_00152/review_code/REPORT.md`; before any score). The reader found no error in the code the lives run and none in the scoring:

- no hidden pixel reaches the net anywhere, no frame from the answer on, and every stored tick is given its own band;
- stretch B is a possible world: stepped again from its state the world gives its frames bit for bit in 512 of 512 pairs, and no pixel of a hidden disc is seen in any;
- on the pilot's weights the zeros read exactly .500 and the exchange exchanges.

It found readings that would say less than the plan expected (arm N; the side won by a trace; missing yardsticks; the way's zero not exact for the food; the sample being flights), and 30 of its 58 wrong versions of the code passed my 28 tests. All of it was mended before any score (section 4).

**The report** (`exp_00152/review/REPORT.md`): an independent reader with no part in the work read the report as first written (2026-12-13), with the arrays, the logs and the weights at hand.

- **What it found right.** About 2,500 numbers of the tables counted again from the arrays, the logs and the score files: none differs. With a loop of its own from the weights (its own pairs, drawing, net loop and side): the stored pairs in 54 of 54 files; of 464,736 paintings the side differs in 2,295, of which 2,212 lie in the cells that read chance either way; the six-checkpoint means the same at three decimals in 268 of 288 cells and one unit of the third apart in 20. The plan's readings 1 and 3 applied as written; the zeros exact; no leak (the two stretches' inputs under the hiding equal in all its runs).
- **What it found wrong or worded past the evidence:**
  1. the window was never given a way to carry anything; given its own paintings under the hiding it keeps the hidden disc at least as well as the state (its largest finding);
  2. "held within 2 px" forgives a disc painted too large, and seed 1 paints the hidden food disc too large: by the centre of what is painted the seeds are alike and under one half;
  3. reading 2 was read by seed ("seed 1 keeps it") where the rule asks both, and set beside one checkpoint;
  4. the state's hold has a horizon (going by 24 hidden ticks, mostly gone by 32), and every pair is read inside the length the lives learnt from;
  5. the hidings cost the ordinary dream of slow discs too, on both seeds, and "hiding costs" rested on the life's own discs alone;
  6. "not told apart" in the dream hid a lean of the window on seed 1;
  7. a wrong sentence (N's extra error lies mostly where nothing is, not in the poison discs' pixels);
  8. "every number counted again" and "exchanged exactly" said more than was done (my second script covered 462 cells of seven kinds of table; 22 paintings of 393,216 are not exchanged);
  9. six-checkpoint means that hide a trend (the state's lead over the window on slow discs, the side after 16 ticks, the two dreams at the lives' end);
  10. the straight line knows a poison disc's whole outline, which a frame does not show;
  11. numbers set beside nothing (the next frame beside the other models; N above "that level"), three wrong numbers in the text (the flights, 168 and 216 for 162 and 203; "24 px" for 25.5; "within .02" for .023), and smaller things in the cost, the dates, the pictures and the film.
- **What was done with it.** Each finding was counted again with the project's scoring, which was extended for it (`state_net.py twins --feed`, `--after`, `--ticks`, `--modes`, `--given`; the centre rule `twins.centre` and the line's disc drawn and read, in every new pairs file): 288 new score files on the six checkpoints, all counted again from their arrays by the second script (360 pairs files, 190,512 numbers, none differs). The score files the reader had verified were left as they are; 42 of them scored again under other names repeat up to a card's last bits (15 of 764,208 readings by painting differ). My counts agree with the reader's wherever the rule is the same (the fed readings within .003; the flights; the line by the pixels shown; the frozen replay given every tick whole within .04 grey levels; the split of N's error; the 22 paintings). My centre rule is vm-00145's (the centre of the equally good places) and the reader's a centroid of the bright pixels: the food held after 8 hidden ticks reads .433 and .423 by mine and .437 and .428 by the reader's. The report, its pictures and the film were then rewritten. **The rewritten parts and the new readings were not read again.**

**The tests and the wrong versions now** (after the new readings were built): 33 tests (9 of the pairs, 24 of the net), with the painter fed its own paintings, the centre rule and the line's new forms among them. Of my 67 wrong versions of the two files (14 of them of the new readings), each is seen by a test. Of the code reader's 61, 56 are seen, 4 no longer apply to the changed code (a version of mine stands in the place of each and is seen) and 1 is not wrong (a disc that stands still would be taken as a pair: none stands still).

## 10. Limits

- **A look:** two seeds, one run each. S, F and N of a seed are born with the same weights and share draws and hidings; W is born with other weights, so S less W includes the birth. There is no second run to say what two runs differ by.
- **The net is told what was hidden.** At every tick the frame to paint is the whole next frame, so the net is taught where a hidden disc was. Whether a net that is only ever shown what comes out again would keep a hidden disc was not tried; arm N could not answer it.
- **The readings added after the report's reading** (given its own paintings, the centre rule, longer hidings, fewer whole frames, the dream start by start, the frozen replay) had no rule set beforehand and no independent reading. They are the report's reader's findings counted again with the project's scoring, and they changed the answer.
- **No net was taught on its own paintings.** The fed readings ask each net to do what its ordinary dream does; behind a band it is given real pixels beside its own, a mix it has not met.
- **Straight flight only:** every pair is a disc flying free for 25 ticks with nothing near its turned path. A fifth of the food's flights are that long. No pair has a bounce behind the band.
- **The pairs are 162 and 203 flights,** not 512 independent cases, and pairs of one flight overlap. The pairs for longer hidings are fewer still (93 food pairs of four exams).
- **The test never leaves the length the lives learnt from:** a pair is read 8 to 24 ticks after an empty state (up to 40 with the longer hidings), the lives' stretches were 32 ticks.
- **One world** (the discs at full speed). The court was left out.
- **The side is nearly a ceiling with nothing hidden** for any net with a memory, and "held within 2 px" is at its ceiling up to 1 hidden tick: the arms can be told apart from 4 hidden ticks on.
- **"Held within 2 px" by the project's reader forgives a disc painted too large;** every such number of S from 8 hidden ticks on has the centre rule beside it in section 6. The dream's numbers of section 7 are the project's reader's only.
- The hiding is in the eye, not in the world: nothing in the world covers the disc.

## 11. Cost

| Arm | Parameters | Minutes a life | Ticks a second |
|---|---|---|---|
| S, the carried state | 1,960,577 | 112.2 / 112.6 | 8.9 / 8.9 |
| W, a window of 8 frames and no state | 1,964,609 | 112.3 / 112.3 | 8.9 / 8.9 |
| F, one frame and no state | 1,960,577 | 51.7 / 36.9 | 19.3 / 27.1 |
| N, the carried state, a life without hidings | 1,960,577 | 92.3 / 92.3 | 10.8 / 10.8 |

- A life of 60,000 ticks took 112 minutes for S and W (four at once on the RTX 4090) and 92 for N (two at once on the RTX 3090); F ran after them, one life on each card (52 minutes on the RTX 3090, 37 on the RTX 4090, each with the scoring of other lives beside it).
- The pilot's kept logs (3,000 ticks, the learning step compiled): S and W together on the RTX 4090 at 28 and 11 ticks a second, F and N together on the RTX 3090 at 7 each.
- A life holds 4.2 to 5.1 GB of a card: six did not fit the RTX 4090's 24 GB. One F life died for lack of memory; both F lives were then stopped (their folders are in `exp_00152/aside/`) and run after the others.
- Scoring a life (six checkpoints of pairs with controls, three spare exams, the dream fed back and in the state alone): about 17 minutes, four at once. The 288 readings added after the report's reading: 19 minutes, four at once on each card.

## 12. Next

For the owner's word (`ARCHITECTURE.md` section 16 has the order):

1. **Where a state should pay: the slowed disc world.** A sharp frame fed back has no place for a part of a pixel (vm-00141), and here the dream in the state alone is already the better one for the slow discs. S, N and W in the disc world slowed 4 times, the dream fed back and in the state alone. Six lives of 240,000 ticks; no new code.
2. **A net that is only shown what comes out again** (the band hidden in the frame to paint too): does it still keep a hidden disc? It is the question arm N could not answer and the plan's own stricter form. A small change to the loss; two lives, about two hours.
3. **Fewer hidings:** what the cost and the gain are by the share of hidden ticks (a quarter of today's; the whole input only). Two to four lives, no new code.
4. **Two looks at these checkpoints, no new life:** the state's gates by place (do places over scenery keep their state while places under a disc renew it?), and whether the painted chances are wide where the error is large (seed 1's larger discs say they may be).
5. **The state as tokens that stay beside the transformer's window** (the form that fits the universal model).
6. **Dreams as rehearsal:** does a dream keep a world that is no longer watched?

## Reproduce

```bash
cd visual-motor-agent/00152-carried-state
make test                      # 33 tests, no GPU
make pilot                     # every arm for 3,000 ticks
make lives SEED=1 ; make lives SEED=2      # S, W and F on CARD 1, N on CARD 0 (at most five lives on a 24 GB card)
make scores SEED=1 ; make scores SEED=2    # the pairs with controls, three spare exams, the dream both ways
make after SEED=1 ; make after SEED=2      # the readings added after the report's reading (the centre rule, fed, longer hidings, fewer frames)
make replay                    # the last weights, frozen, on each life's own world after its end
make looks ; make tables ; make images ; make video
```

## Appendix: the other tables

| The side with the sharp decoding (`pair`), the food discs, behind the band | Not hidden (n = 0) | Hidden for 1 tick | Hidden for 4 ticks | Hidden for 8 ticks | Hidden for 16 ticks |
|---|---|---|---|---|---|
| S, the carried state | 1.000 / .999 | 1.000 / 1.000 | 1.000 / .998 | .998 / .999 | .936 / .955 |
| W, a window of 8 frames and no state | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | .500 / .500 | .500 / .500 |
| F, one frame and no state | .500 / .500 | .500 / .500 | .500 / .500 | .500 / .500 | .500 / .500 |
| N, the carried state, a life without hidings | 1.000 / .999 | .496 / .632 | .512 / .500 | .507 / .500 | .457 / .497 |

| The side of stretch A; of stretch B (the food discs, the band) | Not hidden (n = 0) | Hidden for 1 tick | Hidden for 4 ticks | Hidden for 8 ticks | Hidden for 16 ticks |
|---|---|---|---|---|---|
| S, the carried state | 1.000 / .999; 1.000 / .997 | 1.000 / .999; 1.000 / 1.000 | 1.000 / .999; 1.000 / .998 | .998 / .999; .998 / .999 | .948 / .972; .958 / .973 |
| W, a window of 8 frames and no state | 1.000 / 1.000; 1.000 / 1.000 | 1.000 / 1.000; 1.000 / 1.000 | 1.000 / 1.000; 1.000 / 1.000 | .500 / .521; .500 / .479 | .460 / .472; .540 / .528 |
| F, one frame and no state | .551 / .495; .449 / .505 | .479 / .495; .521 / .505 | .486 / .497; .514 / .503 | .584 / .495; .416 / .505 | .499 / .491; .501 / .509 |
| N, the carried state, a life without hidings | 1.000 / 1.000; 1.000 / .997 | .493 / .678; .462 / .646 | .495 / .485; .504 / .531 | .504 / .510; .484 / .489 | .429 / .443; .466 / .493 |

| Both right; neither right (the poison discs, the band) | Not hidden (n = 0) | Hidden for 1 tick | Hidden for 4 ticks | Hidden for 8 ticks | Hidden for 16 ticks |
|---|---|---|---|---|---|
| S, the carried state | .992 / .996; .000 / .000 | 1.000 / 1.000; .000 / .000 | 1.000 / 1.000; .000 / .000 | .992 / .996; .000 / .000 | .882 / .902; .000 / .000 |
| W, a window of 8 frames and no state | .987 / .997; .000 / .000 | 1.000 / .999; .000 / .000 | .997 / .999; .000 / .000 | .000 / .000; .000 / .000 | .000 / .000; .000 / .000 |
| F, one frame and no state | .000 / .000; .000 / .000 | .000 / .000; .000 / .000 | .000 / .000; .000 / .000 | .000 / .000; .000 / .000 | .000 / .000; .000 / .000 |
| N, the carried state, a life without hidings | .975 / .993; .000 / .000 | .062 / .047; .037 / .016 | .016 / .015; .039 / .005 | .001 / .014; .039 / .001 | .002 / .002; .003 / .003 |

| Painted grey: at its own disc; at the other stretch's (the poison, the band) | Not hidden (n = 0) | Hidden for 1 tick | Hidden for 4 ticks | Hidden for 8 ticks | Hidden for 16 ticks |
|---|---|---|---|---|---|
| S, the carried state | 86.0 / 81.6; 35.6 / 29.7 | 88.5 / 85.4; 31.2 / 27.3 | 87.9 / 85.7; 27.6 / 24.8 | 82.3 / 79.3; 23.8 / 22.2 | 57.1 / 56.0; 24.1 / 22.4 |
| W, a window of 8 frames and no state | 85.3 / 82.3; 37.6 / 30.6 | 88.6 / 84.8; 32.7 / 27.4 | 86.4 / 81.6; 32.3 / 26.3 | 35.2 / 27.6; 35.2 / 27.6 | 31.9 / 26.9; 31.9 / 26.9 |
| F, one frame and no state | 63.2 / 55.2; 63.2 / 55.2 | 38.0 / 28.0; 38.0 / 28.0 | 40.3 / 29.4; 40.3 / 29.4 | 40.5 / 30.4; 40.5 / 30.4 | 35.3 / 28.8; 35.3 / 28.8 |
| N, the carried state, a life without hidings | 89.4 / 80.1; 40.8 / 26.9 | 24.9 / 21.8; 24.6 / 21.6 | 27.7 / 21.7; 28.0 / 21.6 | 27.7 / 21.6; 27.9 / 21.5 | 25.9 / 21.8; 25.9 / 21.8 |

| The middle distance (px), the poison discs, behind the band | Not hidden (n = 0) | Hidden for 1 tick | Hidden for 4 ticks | Hidden for 8 ticks | Hidden for 16 ticks |
|---|---|---|---|---|---|
| S, the carried state | .34 / .28 | .40 / .36 | .81 / .69 | 1.54 / 1.32 | 4.36 / 3.37 |
| W, a window of 8 frames and no state | .36 / .30 | .41 / .37 | 1.08 / .96 | 8.34 / 8.93 | 9.15 / 9.39 |
| F, one frame and no state | .93 / .90 | 6.60 / 5.64 | 6.97 / 6.53 | 8.08 / 8.49 | 9.15 / 9.02 |
| N, the carried state, a life without hidings | .34 / .25 | 9.92 / n/a | 10.89 / 10.52 | 11.81 / 11.13 | 10.98 / 10.94 |
| no net: a straight line through the last two whole frames as seen | .16 / .16 | .26 / .26 | .58 / .58 | 1.00 / 1.00 | 1.86 / 1.86 |

| Along the way (below 0: behind); across it (px), the poison discs, the band | Not hidden (n = 0) | Hidden for 1 tick | Hidden for 4 ticks | Hidden for 8 ticks | Hidden for 16 ticks |
|---|---|---|---|---|---|
| S, the carried state | .02 / −.01; .21 / .18 | −.03 / −.06; .26 / .23 | −.18 / −.22; .58 / .50 | −.55 / −.48; 1.18 / 1.03 | −2.42 / −1.57; 2.80 / 2.54 |
| W, a window of 8 frames and no state | .01 / .00; .22 / .19 | −.04 / −.07; .25 / .24 | −.52 / −.43; .72 / .66 | −4.38 / −4.88; 3.73 / 4.17 | −4.83 / −6.59; 4.57 / 4.21 |
| F, one frame and no state | −.73 / −.75; .36 / .35 | −1.10 / −1.12; 3.55 / 3.44 | −2.48 / −3.09; 3.64 / 4.17 | −4.39 / −4.86; 3.23 / 3.97 | −4.60 / −4.84; 4.02 / 4.77 |
| N, the carried state, a life without hidings | .00 / .00; .20 / .15 | 1.24 / n/a; 6.91 / n/a | 9.88 / 9.42; 3.90 / 3.49 | 10.03 / 9.10; 6.42 / 6.10 | 8.10 / 8.24; 6.87 / 5.92 |

| Not found within 8 px, the poison discs, behind the band | Not hidden (n = 0) | Hidden for 1 tick | Hidden for 4 ticks | Hidden for 8 ticks | Hidden for 16 ticks |
|---|---|---|---|---|---|
| S, the carried state | .000 / .000 | .000 / .000 | .000 / .000 | .001 / .007 | .140 / .202 |
| W, a window of 8 frames and no state | .000 / .000 | .000 / .000 | .000 / .003 | .553 / .787 | .626 / .774 |
| F, one frame and no state | .000 / .000 | .549 / .854 | .476 / .812 | .447 / .736 | .548 / .791 |
| N, the carried state, a life without hidings | .000 / .000 | .990 / .998 | .995 / .991 | .990 / .980 | .950 / .859 |

| The side, the food discs, the whole input hidden | Hidden for 1 tick | Hidden for 4 ticks | Hidden for 8 ticks | Hidden for 16 ticks |
|---|---|---|---|---|
| S, the carried state | 1.000 / 1.000 | 1.000 / 1.000 | .999 / 1.000 | .972 / .981 |
| W, a window of 8 frames and no state | 1.000 / 1.000 | 1.000 / 1.000 | .500 / .500 | .500 / .500 |
| F, one frame and no state | .500 / .500 | .500 / .500 | .500 / .500 | .500 / .500 |
| N, the carried state, a life without hidings | .757 / .933 | .505 / .340 | .382 / .342 | .410 / .434 |

| The side, the poison discs, the whole input hidden | Hidden for 1 tick | Hidden for 4 ticks | Hidden for 8 ticks | Hidden for 16 ticks |
|---|---|---|---|---|
| S, the carried state | 1.000 / 1.000 | .999 / 1.000 | .996 / .999 | .941 / .977 |
| W, a window of 8 frames and no state | 1.000 / 1.000 | 1.000 / 1.000 | .500 / .500 | .500 / .500 |
| F, one frame and no state | .500 / .500 | .500 / .500 | .500 / .500 | .500 / .500 |
| N, the carried state, a life without hidings | .945 / .658 | .463 / .264 | .525 / .321 | .486 / .452 |

| The middle distance (px), the food discs, the whole input hidden | Hidden for 1 tick | Hidden for 4 ticks | Hidden for 8 ticks | Hidden for 16 ticks |
|---|---|---|---|---|
| S, the carried state | .32 / .34 | .50 / .66 | 1.31 / 1.41 | 4.42 / 3.77 |
| W, a window of 8 frames and no state | .36 / .35 | .72 / .75 | n/a / n/a | n/a / n/a |
| F, one frame and no state | n/a / n/a | n/a / n/a | n/a / n/a | n/a / n/a |
| N, the carried state, a life without hidings | 2.55 / 2.07 | 9.68 / n/a | 9.86 / n/a | 9.89 / n/a |
| no net: a straight line through the last two whole frames as seen | .22 / .22 | .49 / .49 | .86 / .86 | 1.59 / 1.59 |

| S, the poison discs, behind the band | Not hidden (n = 0) | Hidden for 1 tick | Hidden for 4 ticks | Hidden for 8 ticks | Hidden for 16 ticks |
|---|---|---|---|---|---|
| held within 2 px: the project's reader | 1.000 / 1.000 | 1.000 / 1.000 | .946 / .976 | .655 / .741 | .174 / .236 |
| held within 2 px: by the centre of what is painted | 1.000 / 1.000 | 1.000 / 1.000 | .952 / .977 | .633 / .723 | .141 / .214 |
| the centre's middle distance (px) | .00 / .00 | .28 / .00 | .78 / .74 | 1.58 / 1.34 | 4.42 / 3.40 |
| the painted area as a share of the disc's own (the middle disc) | 1.10 / 1.02 | 1.13 / 1.03 | 1.19 / 1.04 | 1.28 / 1.04 | 1.23 / .98 |
| the finer reader: off along its own way, ahead or behind alike (px, the middle disc); across it | .18 / .15; .21 / .18 | .20 / .18; .26 / .23 | .36 / .32; .58 / .50 | .71 / .58; 1.18 / 1.03 | 2.51 / 1.63; 2.80 / 2.54 |
| the same with the whole input hidden: the project's reader; the centre rule | n/a | 1.000 / 1.000; 1.000 / 1.000 | .976 / .986; .980 / .986 | .738 / .848; .732 / .841 | .261 / .407; .239 / .381 |
| no net, the line's disc drawn and read: the project's reader; the centre rule | 1.000; 1.000 | 1.000; 1.000 | .996; .996 | .928; .934 | .570; .547 |

| Exam (S, the poison discs, behind the band) | Held, hidden 8 ticks: the project's reader; the centre rule | Hidden 16 ticks | The painted area, hidden 8 ticks | At 60,000 ticks, hidden 8 ticks: the reader; the centre rule |
|---|---|---|---|---|
| the working exam | .655 / .741; .633 / .723 | .174 / .236; .141 / .214 | 1.28 / 1.04 | .748 / .814; .730 / .799 |
| spare 3001 | .680 / .744; .646 / .726 | .186 / .246; .147 / .219 | 1.28 / 1.03 | .760 / .791; .752 / .783 |
| spare 3002 | .701 / .754; .678 / .748 | .191 / .227; .165 / .213 | 1.20 / .97 | .744 / .816; .729 / .814 |
| spare 3003 | .688 / .759; .668 / .754 | .204 / .235; .177 / .215 | 1.19 / .99 | .791 / .826; .775 / .812 |

| The food discs, the whole input hidden | The side, hidden 8 ticks | The side, hidden 16 ticks | Held within 2 px, hidden 4 ticks: the project's reader; the centre rule | Hidden 8 ticks | Hidden 16 ticks |
|---|---|---|---|---|---|
| S, as the report reads it (hidden pixels marked hidden) | .999 / 1.000 | .972 / .981 | .959 / .956; .971 / .933 | .743 / .710; .620 / .669 | .252 / .252; .157 / .227 |
| S, given its own paintings under the hiding | .999 / .998 | .976 / .993 | .953 / .968; .965 / .959 | .806 / .785; .692 / .741 | .356 / .376; .247 / .337 |
| W, as the report reads it | .500 / .500 | .500 / .500 | .944 / .952; .927 / .939 | .000 / .000; .000 / .000 | .000 / .000; .000 / .000 |
| W, given its own paintings under the hiding | .999 / 1.000 | .980 / .997 | .958 / .982; .960 / .980 | .825 / .837; .713 / .798 | .438 / .371; .327 / .331 |
| N (a life without hidings), given its own paintings | 1.000 / .992 | .980 / .984 | .942 / .922; .970 / .909 | .886 / .871; .841 / .851 | .572 / .571; .418 / .541 |
| F, given its own paintings | .500 / .500 | .500 / .500 | .047 / .036; .020 / .024 | .005 / .004; .001 / .003 | .007 / .002; .003 / .002 |

| The poison discs, the whole input hidden | The side, hidden 8 ticks | The side, hidden 16 ticks | Held within 2 px, hidden 4 ticks: the project's reader; the centre rule | Hidden 8 ticks | Hidden 16 ticks |
|---|---|---|---|---|---|
| S, as the report reads it (hidden pixels marked hidden) | .996 / .999 | .941 / .977 | .976 / .986; .980 / .986 | .738 / .848; .732 / .841 | .261 / .407; .239 / .381 |
| S, given its own paintings under the hiding | .997 / .999 | .942 / .974 | .942 / .960; .945 / .971 | .681 / .742; .670 / .732 | .296 / .338; .273 / .323 |
| W, as the report reads it | .500 / .500 | .500 / .500 | .925 / .934; .933 / .933 | .000 / .000; .000 / .000 | .000 / .000; .000 / .000 |
| W, given its own paintings under the hiding | .998 / 1.000 | .965 / .983 | .946 / .967; .953 / .972 | .739 / .772; .740 / .760 | .346 / .359; .327 / .341 |
| N (a life without hidings), given its own paintings | .998 / 1.000 | .971 / .986 | .979 / .994; .989 / .998 | .868 / .918; .868 / .929 | .525 / .604; .504 / .577 |
| F, given its own paintings | .500 / .500 | .500 / .500 | .097 / .100; .078 / .083 | .013 / .011; .011 / .011 | .016 / .008; .004 / .004 |

| A straight line through the last two whole frames (no net) | Not hidden (n = 0) | Hidden for 1 tick | Hidden for 4 ticks | Hidden for 8 ticks | Hidden for 16 ticks |
|---|---|---|---|---|---|
| by the centroid of the pixels the disc covers: within 2 px | 1.000 | 1.000 | 1.000 | .969 | .697 |
| by the centroid of the pixels the frames show: within 2 px | 1.000 | 1.000 | 1.000 | .969 | .697 |
| the first, its disc drawn and read: the project's reader; the centre rule | 1.000; 1.000 | 1.000; 1.000 | 1.000; 1.000 | .957; .955 | .688; .678 |
| the second, its disc drawn and read: the project's reader; the centre rule | 1.000; 1.000 | 1.000; 1.000 | 1.000; 1.000 | .957; .955 | .688; .678 |

| The side with what is carried emptied; exchanged plus as it is (the poison) | Emptied, n = 1 | Emptied, n = 4 | Emptied, n = 8 | Emptied, n = 16 | Exchanged + as it is, n = 1 | Exchanged + as it is, n = 4 | Exchanged + as it is, n = 8 | Exchanged + as it is, n = 16 |
|---|---|---|---|---|---|---|---|---|
| S, the carried state; the band | .500 / .500 | .500 / .500 | .500 / .500 | .500 / .500 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| S, the carried state; the whole input hidden | .500 / .500 | .500 / .500 | .500 / .500 | .500 / .500 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| W, a window of 8 frames and no state; the band | .500 / .500 | .500 / .500 | .500 / .500 | .500 / .500 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| W, a window of 8 frames and no state; the whole input hidden | .500 / .500 | .500 / .500 | .500 / .500 | .500 / .500 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| F, one frame and no state; the band | .500 / .500 | .500 / .500 | .500 / .500 | .500 / .500 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| F, one frame and no state; the whole input hidden | .500 / .500 | .500 / .500 | .500 / .500 | .500 / .500 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| N, the carried state, a life without hidings; the band | .500 / .500 | .500 / .500 | .500 / .500 | .500 / .500 | 1.001 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| N, the carried state, a life without hidings; the whole input hidden | .500 / .500 | .500 / .500 | .500 / .500 | .500 / .500 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |

| The readings' numbers by checkpoint (the poison discs) | 35k | 40k | 45k | 50k | 55k | 60k |
|---|---|---|---|---|---|---|
| S, the carried state; the side, hidden 8 ticks (band) | .996 / .998 | .998 / .998 | .996 / .996 | .998 / .998 | .994 / .998 | .994 / 1.000 |
| S, the carried state; held within 2 px, hidden 8 ticks (band) | .566 / .646 | .631 / .719 | .641 / .713 | .658 / .748 | .688 / .807 | .748 / .814 |
| S, the carried state; the side, not hidden | .998 / .998 | .996 / .998 | .998 / .998 | .990 / .998 | .994 / .998 | .998 / .998 |
| S, the carried state; the dream, the painted frame fed back: held at dreamed tick 8 | .535 / .674 | .645 / .658 | .693 / .639 | .639 / .727 | .693 / .760 | .668 / .666 |
| S, the carried state; the dream in the state alone: held at dreamed tick 8 | .627 / .684 | .686 / .727 | .686 / .766 | .658 / .758 | .754 / .773 | .742 / .803 |
| W, a window of 8 frames and no state; the side, hidden 8 ticks (band) | .500 / .500 | .500 / .500 | .500 / .500 | .500 / .500 | .500 / .500 | .500 / .500 |
| W, a window of 8 frames and no state; held within 2 px, hidden 8 ticks (band) | .018 / .008 | .029 / .008 | .020 / .016 | .018 / .016 | .014 / .012 | .014 / .000 |
| W, a window of 8 frames and no state; the side, not hidden | .990 / .996 | .994 / 1.000 | .992 / 1.000 | .994 / 1.000 | .994 / .996 | .996 / 1.000 |
| W, a window of 8 frames and no state; the dream, the painted frame fed back: held at dreamed tick 8 | .625 / .646 | .664 / .664 | .725 / .688 | .666 / .715 | .701 / .738 | .729 / .713 |
| F, one frame and no state; the side, hidden 8 ticks (band) | .500 / .500 | .500 / .500 | .500 / .500 | .500 / .500 | .500 / .500 | .500 / .500 |
| F, one frame and no state; held within 2 px, hidden 8 ticks (band) | .012 / .004 | .025 / .004 | .049 / .014 | .033 / .023 | .035 / .008 | .029 / .010 |
| F, one frame and no state; the side, not hidden | .500 / .500 | .500 / .500 | .500 / .500 | .500 / .500 | .500 / .500 | .500 / .500 |
| F, one frame and no state; the dream, the painted frame fed back: held at dreamed tick 8 | .051 / .045 | .037 / .021 | .070 / .049 | .047 / .041 | .049 / .047 | .070 / .047 |
| N, the carried state, a life without hidings; the side, hidden 8 ticks (band) | .498 / .518 | .484 / .506 | .482 / .502 | .484 / .510 | .475 / .500 | .463 / .506 |
| N, the carried state, a life without hidings; held within 2 px, hidden 8 ticks (band) | .000 / .000 | .000 / .000 | .000 / .000 | .000 / .000 | .000 / .000 | .000 / .000 |
| N, the carried state, a life without hidings; the side, not hidden | .988 / .998 | .990 / .998 | .986 / .996 | .980 / .996 | .992 / .994 | .986 / .996 |
| N, the carried state, a life without hidings; the dream, the painted frame fed back: held at dreamed tick 8 | .770 / .760 | .803 / .787 | .789 / .811 | .793 / .811 | .838 / .818 | .840 / .803 |
| N, the carried state, a life without hidings; the dream in the state alone: held at dreamed tick 8 | .027 / .000 | .000 / .016 | .010 / .033 | .004 / .016 | .004 / .020 | .004 / .021 |

| At 60,000 ticks, on four exams (the poison discs) | The working exam | Spare 3001 | Spare 3002 | Spare 3003 |
|---|---|---|---|---|
| S, the carried state; the side, not hidden | .998 / .998 | .998 / 1.000 | .994 / 1.000 | .996 / .998 |
| S, the carried state; the side, hidden 8 ticks | .994 / 1.000 | .998 / 1.000 | 1.000 / .998 | .998 / 1.000 |
| S, the carried state; the side, hidden 16 ticks | .971 / .973 | .979 / .984 | .973 / .980 | .977 / .977 |
| S, the carried state; held, hidden 8 ticks | .748 / .814 | .760 / .791 | .744 / .816 | .793 / .826 |
| S, the carried state; held, hidden 16 ticks | .242 / .322 | .258 / .363 | .252 / .307 | .285 / .330 |
| W, a window of 8 frames and no state; the side, not hidden | .996 / 1.000 | .998 / 1.000 | .996 / 1.000 | .996 / .996 |
| W, a window of 8 frames and no state; the side, hidden 8 ticks | .500 / .500 | .500 / .500 | .500 / .500 | .500 / .500 |
| W, a window of 8 frames and no state; the side, hidden 16 ticks | .500 / .500 | .500 / .500 | .500 / .500 | .500 / .500 |
| W, a window of 8 frames and no state; held, hidden 8 ticks | .014 / .000 | .025 / .010 | .018 / .000 | .010 / .002 |
| W, a window of 8 frames and no state; held, hidden 16 ticks | .004 / .002 | .012 / .000 | .010 / .004 | .008 / .000 |
| F, one frame and no state; the side, not hidden | .500 / .500 | .500 / .500 | .500 / .500 | .500 / .500 |
| F, one frame and no state; the side, hidden 8 ticks | .500 / .500 | .500 / .500 | .500 / .500 | .500 / .500 |
| F, one frame and no state; the side, hidden 16 ticks | .500 / .500 | .500 / .500 | .500 / .500 | .500 / .500 |
| F, one frame and no state; held, hidden 8 ticks | .029 / .010 | .016 / .010 | .010 / .006 | .023 / .002 |
| F, one frame and no state; held, hidden 16 ticks | .021 / .008 | .016 / .012 | .012 / .006 | .014 / .006 |
| N, the carried state, a life without hidings; the side, not hidden | .986 / .996 | .998 / .998 | .996 / .996 | .994 / .996 |
| N, the carried state, a life without hidings; the side, hidden 8 ticks | .463 / .506 | .469 / .502 | .479 / .506 | .477 / .502 |
| N, the carried state, a life without hidings; the side, hidden 16 ticks | .498 / .500 | .504 / .500 | .496 / .500 | .498 / .500 |
| N, the carried state, a life without hidings; held, hidden 8 ticks | .000 / .000 | .000 / .000 | .000 / .000 | .000 / .000 |
| N, the carried state, a life without hidings; held, hidden 16 ticks | .000 / .000 | .000 / .000 | .000 / .000 | .000 / .000 |

| A life's hidings (S, W and F) | Share of the ticks with a part of the input hidden | With the whole input hidden | The longest run of hidden ticks (hidings back to back) | Runs |
|---|---|---|---|---|
| seed 1 | .454 | .112 | 55 | 2049 |
| seed 2 | .458 | .121 | 57 | 2019 |

| Exam | Pairs: food | Pairs: poison |
|---|---|---|
| the working exam (1001) | 256 | 256 |
| spare exam 3001 | 211 | 256 |
| spare exam 3002 | 243 | 256 |
| spare exam 3003 | 176 | 256 |
