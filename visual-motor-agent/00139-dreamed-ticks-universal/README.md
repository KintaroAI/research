# vm-00139: The Loss on Dreamed Ticks in the Universal Model

**Date:** 2026-11-30
**Status:** Complete (seeds 1 and 2, one run a life: a look, not a measurement)
**Source:** `exp/vm-00139` (code: `visual-motor-agent/dev/`)
**Outputs:** `~/data/research/visual-motor-agent/exp_00139/`
**Task plan:** [`../tasks/00152-dreamed-ticks-universal.md`](../tasks/00152-dreamed-ticks-universal.md)

## Goal

The owner's word of 2026-11-29 to the first of my proposals after vm-00138: "lets do #2 yes - lets for same loos in the universal model".

vm-00138 put a loss on dreamed ticks 2 to 8 into the training of the transformer on frame codes. On two seeds its dream held the exam's food disc in most dreams for 9 ticks where it had been 5 or 6 (a ruler through the last two frames: 10), and the food's heading error fell by about two fifths. A control without the gradient through the dream took a part of that gain, of a size that one run on the second seed left open.

The universal model's dream passes through a decoding of pixels and carries no gradient, so what it can have is the control's form. It has had such a training since task 00039: self-forcing. With the one watching transformer (vm-00121) that gained nothing on the disc world's exam over six seeds, and with up to 7 dreamed steps it harmed. vm-00138's report named what differs between the two:

| | The code model's control (vm-00138) | Self-forcing as it was (vm-00121) |
|---|---|---|
| Windows with dreamed ticks | every window of a learning step | 2 of the 7 replayed windows |
| How the dreamed ticks are learned | beside the real ones: every window also gives the usual loss on all its real frames | in their place: the 2 windows get dreamed inputs at their last steps |
| Dreamed ticks | 2 to 8, always | 1 to 3 steps, drawn (up to 7 harmed) |
| Real frames before the dream | 24 | 5 to 7 (with up to 7 dreamed steps: 1 to 7) |
| What is fed back | the predicted code as it is | pixels decoded with `pair` after 2 passes a frame |

Here self-forcing is made like the code model's loss in the first four rows. The fifth stays: it is the universal model's dream.

## In short

Every life here is one run. The differences are read against how far two runs of one life of this model differ (result 1).

- **The transfer did not come.** A gain, by the line set beforehand, was the exam's food off its heading by .058 px a tick less than the baseline with the same window, on both seeds, and held a tick longer. With 8 dreamed ticks after 8 real ones (U8) the food's heading is .328 against the baseline's .295 on seed 1 and .454 against .423 on seed 2. The food is held in most dreams for 7 ticks against 7, and for 4 against 5 (a ruler through the last two frames: 10). The steps in the heading are no more than two runs of one life differ by (.033), and they go the wrong way on both seeds.
- **The next frame pays, and its guard is broken** (no more than .02 below the baseline): clearly on seed 1, where next-frame skill on the exam is .353 against .466; on seed 2 by .031 at 60,000 ticks (.161 against .192), where it had been .023 above at 50,000.
- **At 60,000 ticks the poison is ahead on both seeds.** It is held in most dreams for 10 ticks against 8 and for 8 against 7 (the ruler 13), at dreamed tick 8 in .660 of the dreams against .502 and in .549 against .443 (the ruler .750), where two runs of one life have differed by .041. On seed 2 it was ahead from 40,000 ticks on; on seed 1 it was behind at 40,000 and 50,000, so that lead is the last 10,000 ticks'.
- **Where the food loses, by scratch counts on the drift part's arrays (a lead, not settled):**
  - On both seeds and at every checkpoint, the food's first dreamed tick after a turn (a disc that turned or was pushed inside the last 8 real ticks: 125 of the 294) is further to the side than the baseline's: at 60,000 ticks .504 and .785 px against .319 and .533.
  - On seed 2 the food after a turn is behind in every number (its heading .544 against .416); on a straight flight it is not behind in the heading, the first dreamed tick or the share held, only in its pace. On seed 1 the first dreamed tick is worse on a straight flight too (.324 px against .211), and what the turn adds is not firm.
  - Shown the 8 real ticks its training dream begins from and nothing before them, U8 is ahead of its baseline on both seeds: the food's heading .224 and .280 against .279 and .432 (scored at 60,000 ticks only).
  - Why is not known; result 4 names four readings, none tested.
- **On the lives' own worlds U8 is ahead of its baseline on both seeds,** and the next frame pays nothing there (.718 against .713, .741 against .747). The food is held in most dreams for 8 ticks against 6 and 7 (the ruler 7 and 10), the poison for 11 against 9 and for 9 against 8. A tick is what two runs differ by there, so seed 2's leads are not beyond it; the poison held at dreamed tick 8 is (.742 against .570, .633 against .555; two runs .047).
- **The longer window alone (P16) is a gain I had not expected:** on seed 1 for the food (off its heading by .295 against .391, held for 7 ticks against 5) and the next frame (.466 against .355), on both seeds for the poison (held for 8 ticks against 5, and for 7 against 5). It is not a longer history at the exam. An update of it has twice the replayed ticks, and that was not separated.
- **The cheap form (U3: a dreamed copy of every replayed window, 1 to 3 steps, the window of 8) gains on seed 1 as the old self-forcing did, and on seed 2 it misses the line by .003.**
  - Seed 1: the food's heading .282 against .391, held for 7 ticks against 5.
  - Seed 2: .404 against .459 (lower by .055; the line is .058), held for 5 ticks against 4. Next-frame skill is .304 against .199 and the food is held at tick 8 in .361 of the dreams against .264, both further than two runs of seed 1 differ by. The old form (SD3) has .508 and 4 ticks there.
  - Whether the dreamed steps do it or the doubled weight of the replayed windows is not separated.
- **The crude dream of training does not show as the reason at the end of the lives** (it was the plan's suspect). The exam dreamed with 2 decoding passes a frame, as a training step dreams, is nearly the settled dream in every life: on seed 1 the food's heading is .387 against .391 without dreamed steps, .295 against .295 in the baseline and .318 against .328 in U8. Whether it mattered earlier in a life was not tested.
- **No life is "as in the code model"** (the heading at .22 or below and the food held for 8 ticks, on both seeds). The finest food headings on the exam are .282 on seed 1 and .404 on seed 2 (both U3), the longest reach 7 and 5 ticks. vm-00138's lives with the gradient through the dream have .182 to .223 and 9 ticks.
- **What it cost:** a U8 life took 11.3 and 13.4 hours, a P16 life 2.4, a U3 life 4.6 and 4.7 (cards shared with other lives).

## What was built

**Two options for self-forcing** (`dev/lifetime.py`, `dev/online.py`; with both at 0, the default, a life runs exactly as before).

- **`online.sf_beside = 1`: the dreamed steps are learned beside the real ones.** An update of the watching model has the newest window and 7 replayed ones. Until now self-forcing took `sf_windows` of the 7 and gave them dreamed inputs at their last steps, so those windows' real inputs at those steps were not learned from in that update. With the option the chosen windows are added to the update a second time (`online.sf_copies`), and only the copies get dreamed inputs. Every window of the usual batch keeps its real inputs. With `sf_windows = 7` an update has 15 windows.
- **`online.sf_fixed = 1`: a fixed number of dreamed steps.** Every dreamed window gets exactly `sf_steps` dreamed steps. The default draws a number from 1 to `sf_steps` for each window.
- **Refused when a life starts:** either option without `sf_windows`; `sf_steps` outside 1 to the window less 1; `sf_beside` with more than one transformer or with an update that is given other inputs than the real frames (a blind frame, the mix, noise, clogging, outage, delays, panels, a carried state, fast weights, learnable tokens, a clock).

**The dream of a training step is unchanged** (`online.dream_inputs`, task 00039). A dreamed step's body is the move token's prediction of the step before. Its frame is made in 2 passes that start from the frame before, decoded with `pair`. The moves stay real, and so do the targets. No gradient passes through the dreamed inputs.

**A longer window needs no new code:** `--set model.ctx=16`. A window of 16 ticks is 1,392 tokens (87 a tick).

**What it is not.** A copy's real steps give the same loss as the window it copies, so the replayed windows' real steps count twice beside the newest window's. A loss on the dreamed steps alone would need a mask the model does not have (its step mask also hides a step from the others as a key). With 7 copies of 16 steps, 8 of them dreamed, the dreamed steps are 56 of the 240 step-losses of an update (.23); in the code model dreamed ticks 2 to 8 were 7 of 38 (.18).

## What was run

The one watching transformer (`configs/W1_discs.json`: 8 layers, 2.17M parameters, patches of 8 px, 87 tokens a tick), the disc world, 60,000 ticks, seeds 1 and 2, one run each.

| Arm | Window, ticks | Windows with dreamed steps | Dreamed steps | Real ticks before them |
|---|---|---|---|---|
| OD (vm-00120, from its weights) | 8 | none | – | – |
| SD3 (vm-00121, from its weights) | 8 | 2 of the 7 replayed, in place of their real steps | 1 to 3 | 5 to 7 |
| U3 (mine: the cheap form) | 8 | a copy of each of the 7 replayed, beside them | 1 to 3 | 5 to 7 |
| P16 (the baseline of U8) | 16 | none | – | – |
| U8 (the transfer) | 16 | a copy of each of the 7 replayed, beside them | 8, always | 8 |

- **U8 is the transfer** of vm-00138's loss in the form the universal model's dream allows: every replayed window, beside the real steps, dreamed ticks to the eighth, 8 real ticks before them.
- **P16 is its baseline:** the longer window alone.
- **U3 is the cheap form** in the default window: what "every window" and "beside" do without the depth and without the longer window.
- **OD and SD3** are the lives of vm-00120 and vm-00121, scored again from their weights with today's parts.

**How it is seen.** `wm_measures.py` with `pair`, on the RTX 4090, every life at its end: the exam's working set (256 starts on discs and dots no life has seen: the regular part, the course, the drift part and its warm-ups, the dream of 200 ticks) and the life's own world after its last tick on 64 starts.

**Added after the first lives ended (mine):**

- every life scored at 20,000, 40,000 and 50,000 ticks too (the exam's regular and drift parts; `make ages`), because the transfer looked behind at its first checkpoints;
- the exam dreamed the way a training step dreams, with 2 decoding passes a frame (a scratch count), because the plan had named that crude dream as the suspect if the transfer failed;
- vm-00138's scratch count of the long dreams (patches like a food disc and like a poison disc);
- the universal model's own two runs of seed 1 set side by side (result 1);
- the exam's discs set apart by their past, a straight flight or a turn (result 4; a scratch count on the arrays the scoring kept).

**An independent reading of the report** (one reviewer, given the report, the plan and the scored files; two rounds) found my first account of result 4 too strong and several sentences broader than their numbers. After the first round the split was counted again at every checkpoint, on the lives' own world, by the middle disc and against the exam's own sampling noise, and results 3 to 11 and the closing sections were reworded; the second round cut six more sentences back.

**The readings were set in the task plan before any life ended** and are held against the results below; so are my expectations.
## Results

All numbers are at 60,000 ticks unless a tick is named, decoded with `pair`, scored on the RTX 4090. "The baseline" of U8 is P16; the baseline of U3 and SD3 is OD.

### 1. How far two runs of one life differ in this model

vm-00120's OD and vm-00121's SD3 of seed 1 each have a second run with the same seed and settings: the first 60,000 ticks of vm-00122's long lives. A life on a card does not repeat bit for bit.

| Two runs of one life, seed 1, the exam | none (OD), first run | none (OD), second run | 2 windows, in place (SD3), first run | 2 windows, in place (SD3), second run | the larger difference |
|---|---|---|---|---|---|
| Next frame: skill against copy | .355 | .367 | .461 | .485 | .024 |
| The food held at dreamed tick 8, every disc | .324 | .314 | .463 | .398 | .064 |
| The food held in most dreams for, ticks | 5 | 5 | 7 | 6 | 1 |
| The poison held at dreamed tick 8, every disc | .336 | .346 | .428 | .469 | .041 |
| The poison held in most dreams for, ticks | 5 | 5 | 6 | 7 | 1 |
| The food on its course: off its heading by, px a tick | .391 | .370 | .297 | .329 | .033 |
| The food on its course: share of the true way gone | .872 | .865 | .925 | .913 | .012 |
| The food on its course: held within 2 px at dreamed tick 8 | .344 | .344 | .565 | .469 | .095 |
| The food on its course: to the side at the first dreamed tick, px | .426 | .383 | .257 | .252 | .043 |
| The poison on its course: off its heading by, px a tick | .292 | .284 | .288 | .256 | .032 |
| The poison on its course: share of the true way gone | .687 | .714 | .759 | .817 | .058 |
| The poison on its course: held within 2 px at dreamed tick 8 | .377 | .398 | .427 | .509 | .082 |
| The poison on its course: to the side at the first dreamed tick, px | .366 | .363 | .308 | .282 | .026 |
| Bright pixels at dreamed tick 32 | 802 | 814 | 771 | 784 | 12 |

| Two runs of one life, seed 1, the lives' own world | none (OD), first run | none (OD), second run | 2 windows, in place (SD3), first run | 2 windows, in place (SD3), second run | the larger difference |
|---|---|---|---|---|---|
| Next frame: skill against copy | .656 | .689 | .692 | .722 | .033 |
| The food held at dreamed tick 8, every disc | .344 | .266 | .406 | .375 | .078 |
| The food held in most dreams for, ticks | 5 | 6 | 7 | 7 | 1 |
| The poison held at dreamed tick 8, every disc | .320 | .328 | .523 | .570 | .047 |
| The poison held in most dreams for, ticks | 5 | 5 | 8 | 8 | 0 |
| The food on its course: off its heading by, px a tick | .337 | .365 | .203 | .351 | .149 |
| The food on its course: share of the true way gone | .928 | .905 | .962 | .922 | .040 |
| The food on its course: held within 2 px at dreamed tick 8 | .522 | .390 | .696 | .508 | .187 |
| The food on its course: to the side at the first dreamed tick, px | .239 | .241 | .201 | .212 | .011 |
| The poison on its course: off its heading by, px a tick | .267 | .245 | .223 | .205 | .022 |
| The poison on its course: share of the true way gone | .704 | .697 | .825 | .878 | .053 |
| The poison on its course: held within 2 px at dreamed tick 8 | .362 | .397 | .512 | .641 | .129 |
| The poison on its course: to the side at the first dreamed tick, px | .291 | .252 | .233 | .220 | .039 |
| Bright pixels at dreamed tick 32 | 823 | 819 | 785 | 801 | 16 |

- **On the exam** the two pairs differ by .021 and .033 of the food's heading, by .012 and .024 of next-frame skill, by up to .064 of the food held at tick 8 and .041 of the poison, and by a tick of either reach.
- **On a life's own world** (64 starts, 46 food discs on their course) by far more in what is read from the discs on their course: .149 of the food's heading.
- **The plan's sentence was not exact.** It gave .058 of the food's heading as what two runs of the universal model differ by. That number is vm-00137's largest difference over six lives run twice, four of them the code model's. The readings are held as they were set (.058); this table is what I read single runs against.
- **It is a floor, not a bound:** two pairs, both with the window of 8, both on seed 1.

### 2. The exam at the end of the lives

| Seed 1, the exam (256 starts; on their course at tick 8: food 294, poison 342) | none (OD) | 2 windows, in place (SD3) | every window, beside (U3) | window 16 (P16) | window 16, 8 dreamed (U8) | a ruler through the last 2 frames |
|---|---|---|---|---|---|---|
| Next frame: skill against copy | .355 | .461 | .473 | .466 | .353 | – |
| The food held at dreamed tick 4, every disc | .676 | .773 | .818 | .812 | .807 | .807 |
| The food held at dreamed tick 8, every disc | .324 | .463 | .455 | .445 | .475 | .635 |
| The food held at dreamed tick 16, every disc | .084 | .113 | .123 | .131 | .148 | .297 |
| The food held in most dreams for, ticks | 5 | 7 | 7 | 7 | 7 | 10 |
| The poison held at dreamed tick 4, every disc | .734 | .824 | .836 | .879 | .891 | .904 |
| The poison held at dreamed tick 8, every disc | .336 | .428 | .477 | .502 | .660 | .750 |
| The poison held at dreamed tick 16, every disc | .096 | .135 | .131 | .168 | .303 | .369 |
| The poison held in most dreams for, ticks | 5 | 6 | 7 | 8 | 10 | 13 |
| The dream beats copy and the mean frame for, ticks | 9 | 12 | 12 | 12 | 12 | – |
| The dream at tick 8: skill against copy | .453 | .587 | .590 | .602 | .577 | – |
| The food on its course: off its heading by, px a tick (rms) | .391 | .297 | .282 | .295 | .328 | .078 |
| The food on its course: share of the true way gone | .872 | .925 | .908 | .936 | .933 | .999 |
| The food on its course: held within 2 px at dreamed tick 8 | .344 | .565 | .582 | .537 | .568 | .986 |
| The food on its course: found at dreamed tick 8, of 294 | 293 | 294 | 294 | 294 | 293 | 294 |
| The food on its course: to the side at the first dreamed tick, px (rms) | .426 | .257 | .253 | .262 | .409 | .113 |
| The food on its course: behind at the first dreamed tick, px | .176 | .096 | .116 | .064 | .076 | −.001 |
| The food on its course: what dreamed tick 8 adds to the side, px (rms) | .774 | .549 | .594 | .524 | .659 | .071 |
| The poison on its course: off its heading by, px a tick (rms) | .292 | .288 | .248 | .224 | .200 | .098 |
| The poison on its course: share of the true way gone | .687 | .759 | .762 | .846 | .862 | 1.001 |
| The poison on its course: held within 2 px at dreamed tick 8 | .377 | .427 | .474 | .564 | .708 | .950 |
| The poison on its course: found at dreamed tick 8, of 342 | 342 | 342 | 342 | 342 | 342 | 342 |
| The poison on its course: to the side at the first dreamed tick, px (rms) | .366 | .308 | .285 | .281 | .356 | .139 |
| The poison on its course: behind at the first dreamed tick, px | .159 | .144 | .166 | .091 | .107 | .000 |
| The poison on its course: what dreamed tick 8 adds to the side, px (rms) | .877 | .812 | .709 | .593 | .794 | .089 |
| Bright pixels at dreamed tick 32 (the world 695) | 802 | 771 | 781 | 779 | 794 | – |

| Seed 2, the exam (256 starts; on their course at tick 8: food 294, poison 342) | none (OD) | 2 windows, in place (SD3) | every window, beside (U3) | window 16 (P16) | window 16, 8 dreamed (U8) | a ruler through the last 2 frames |
|---|---|---|---|---|---|---|
| Next frame: skill against copy | .199 | .218 | .304 | .192 | .161 | – |
| The food held at dreamed tick 4, every disc | .609 | .588 | .693 | .646 | .588 | .807 |
| The food held at dreamed tick 8, every disc | .264 | .250 | .361 | .318 | .289 | .635 |
| The food held at dreamed tick 16, every disc | .055 | .072 | .078 | .090 | .084 | .297 |
| The food held in most dreams for, ticks | 4 | 4 | 5 | 5 | 4 | 10 |
| The poison held at dreamed tick 4, every disc | .689 | .754 | .816 | .795 | .859 | .904 |
| The poison held at dreamed tick 8, every disc | .297 | .311 | .459 | .443 | .549 | .750 |
| The poison held at dreamed tick 16, every disc | .059 | .072 | .158 | .164 | .160 | .369 |
| The poison held in most dreams for, ticks | 5 | 6 | 7 | 7 | 8 | 13 |
| The dream beats copy and the mean frame for, ticks | 9 | 9 | 11 | 10 | 10 | – |
| The dream at tick 8: skill against copy | .442 | .454 | .525 | .484 | .510 | – |
| The food on its course: off its heading by, px a tick (rms) | .459 | .508 | .404 | .423 | .454 | .078 |
| The food on its course: share of the true way gone | .890 | .914 | .956 | .930 | .856 | .999 |
| The food on its course: held within 2 px at dreamed tick 8 | .333 | .327 | .452 | .384 | .347 | .986 |
| The food on its course: found at dreamed tick 8, of 294 | 290 | 291 | 292 | 288 | 285 | 294 |
| The food on its course: to the side at the first dreamed tick, px (rms) | .554 | .563 | .399 | .545 | .635 | .113 |
| The food on its course: behind at the first dreamed tick, px | .181 | .094 | .062 | .176 | .236 | −.001 |
| The food on its course: what dreamed tick 8 adds to the side, px (rms) | .810 | .830 | .778 | .724 | .685 | .071 |
| The poison on its course: off its heading by, px a tick (rms) | .288 | .297 | .270 | .285 | .214 | .098 |
| The poison on its course: share of the true way gone | .706 | .750 | .835 | .829 | .805 | 1.001 |
| The poison on its course: held within 2 px at dreamed tick 8 | .336 | .365 | .494 | .526 | .635 | .950 |
| The poison on its course: found at dreamed tick 8, of 342 | 340 | 337 | 342 | 342 | 342 | 342 |
| The poison on its course: to the side at the first dreamed tick, px (rms) | .370 | .342 | .323 | .379 | .406 | .139 |
| The poison on its course: behind at the first dreamed tick, px | .145 | .104 | .081 | .105 | .204 | .000 |
| The poison on its course: what dreamed tick 8 adds to the side, px (rms) | .918 | 1.196 | .986 | 1.011 | .502 | .089 |
| Bright pixels at dreamed tick 32 (the world 695) | 616 | 609 | 613 | 628 | 605 | – |

![Seed 1: where a dreamed disc is, by dreamed tick](images/drift_s1.png)

*Seed 1, the exam: how far a dreamed disc on a straight course is behind its true place and to the side of it, by dreamed tick. The line at 2 px is the edge of "held".*

![Seed 2: where a dreamed disc is, by dreamed tick](images/drift_s2.png)

*Seed 2, the same.*

Seed 2's lives meet the exam's new discs worse than seed 1's in every arm (next-frame skill .161 to .304 against .353 to .473), as in vm-00121.

![Seed 1: one dream of the exam, a row a life](images/strip_s1.png)

*Seed 1: the first of the exam's 32 long dreams at dreamed ticks 1 to 32, the world's own continuation in the first row. One dream, a sample.*

![Seed 2: one dream of the exam, a row a life](images/strip_s2.png)

*Seed 2, the same stretch.*

### 3. The transfer: 8 dreamed ticks after 8 real ones (U8 against P16)

| Seed 1, the exam (256 starts; on their course at tick 8: food 294, poison 342) | window 16 (P16) | window 16, 8 dreamed (U8) | a ruler through the last 2 frames |
|---|---|---|---|
| Next frame: skill against copy | .466 | .353 | – |
| The food held at dreamed tick 8, every disc | .445 | .475 | .635 |
| The food held in most dreams for, ticks | 7 | 7 | 10 |
| The poison held at dreamed tick 8, every disc | .502 | .660 | .750 |
| The poison held in most dreams for, ticks | 8 | 10 | 13 |
| The food on its course: off its heading by, px a tick (rms) | .295 | .328 | .078 |
| The food on its course: share of the true way gone | .936 | .933 | .999 |
| The food on its course: to the side at the first dreamed tick, px (rms) | .262 | .409 | .113 |
| The poison on its course: off its heading by, px a tick (rms) | .224 | .200 | .098 |
| The poison on its course: share of the true way gone | .846 | .862 | 1.001 |
| The poison on its course: to the side at the first dreamed tick, px (rms) | .281 | .356 | .139 |

| Seed 2, the exam (256 starts; on their course at tick 8: food 294, poison 342) | window 16 (P16) | window 16, 8 dreamed (U8) | a ruler through the last 2 frames |
|---|---|---|---|
| Next frame: skill against copy | .192 | .161 | – |
| The food held at dreamed tick 8, every disc | .318 | .289 | .635 |
| The food held in most dreams for, ticks | 5 | 4 | 10 |
| The poison held at dreamed tick 8, every disc | .443 | .549 | .750 |
| The poison held in most dreams for, ticks | 7 | 8 | 13 |
| The food on its course: off its heading by, px a tick (rms) | .423 | .454 | .078 |
| The food on its course: share of the true way gone | .930 | .856 | .999 |
| The food on its course: to the side at the first dreamed tick, px (rms) | .545 | .635 | .113 |
| The poison on its course: off its heading by, px a tick (rms) | .285 | .214 | .098 |
| The poison on its course: share of the true way gone | .829 | .805 | 1.001 |
| The poison on its course: to the side at the first dreamed tick, px (rms) | .379 | .406 | .139 |

- **The food does not gain on either seed.** Its heading is .328 against .295 on seed 1 and .454 against .423 on seed 2; it is held in most dreams for 7 ticks against 7 and for 4 against 5, at dreamed tick 8 in .475 of the dreams against .445 and in .289 against .318. None of these steps is beyond what two runs of one life differ by.
- **The food's first dreamed tick is further to the side on both seeds:** .409 px against .262, and .635 against .545 (two runs have differed by .043).
- **The later dreamed ticks pay too.** On seed 1 each of dreamed ticks 2 to 8 adds more to the side by its root mean square (.435 to .684 px against .324 to .524), though the mean distance to the side is level from tick 4 on (.898 against .867): a tail of discs, not all. On seed 2 every dreamed tick is slower (what a tick adds along the course: −.219 to −.328 px against −.113 to −.210), and the food goes .856 of its true way against .930.
- **The next frame pays:** clearly on seed 1 (next-frame skill .353 against .466), and on seed 2 by .031 at 60,000 ticks (.161 against .192), where it had been .023 above the baseline's at 50,000 (result 8).
- **At 60,000 ticks the poison is ahead on both seeds:** held in most dreams for 10 ticks against 8 and for 8 against 7; at dreamed tick 8 in .660 of the dreams against .502 and in .549 against .443; a poison disc on its course is within 2 px at tick 8 in .708 of the cases against .564, and in .635 against .526 (two runs have differed by .082).
- **On seed 1 that lead is the last 10,000 ticks'.** At 40,000 and 50,000 ticks U8's poison was behind (held at tick 8 in .332 of the dreams against .404, and in .471 against .504); on seed 2 it was ahead from 40,000 ticks on (.477 against .375, .523 against .383). U8's own step from 50,000 to 60,000 on seed 1 (.189) is larger than its lead (.158).
- **The discs do not dissolve** (the risk I had named): a food disc on its course is still found at dreamed tick 8 in 293 and 285 of 294 cases.

### 4. A look for where U8's food loses: by a disc's past (scratch counts; a lead, not settled)

The drift part reads every disc that keeps the course of its last two real frames. Here those discs are set apart by their past, with the tool's own `drift_stats` on the arrays the scoring kept: the course was the same through the last 8 real ticks ("a straight flight"), or the disc turned or was pushed inside them ("after a turn"). The world has no walls, so every turn is a meeting with another disc.

| Seed 1: the exam's discs on their course, by their past | none (OD) | 2 windows, in place (SD3) | every window, beside (U3) | window 16 (P16) | window 16, 8 dreamed (U8) |
|---|---|---|---|---|---|
| The food, the same course through the last 8 real ticks (169 at tick 8): off its heading by, px a tick | .390 | .276 | .245 | .272 | .252 |
| The food, the same course through the last 8 real ticks: held within 2 px at dreamed tick 8 | .343 | .586 | .592 | .568 | .609 |
| The food, the same course through the last 8 real ticks: to the side at the first dreamed tick, px | .407 | .234 | .223 | .211 | .324 |
| The food, the same course through the last 8 real ticks: share of the true way gone | .875 | .924 | .912 | .940 | .945 |
| The food, a turn or a push inside the last 8 real ticks (125 at tick 8): off its heading by, px a tick | .391 | .322 | .325 | .324 | .408 |
| The food, a turn or a push inside the last 8 real ticks: held within 2 px at dreamed tick 8 | .344 | .536 | .568 | .496 | .512 |
| The food, a turn or a push inside the last 8 real ticks: to the side at the first dreamed tick, px | .452 | .285 | .289 | .319 | .504 |
| The food, a turn or a push inside the last 8 real ticks: share of the true way gone | .868 | .926 | .903 | .930 | .916 |
| The poison, the same course through the last 8 real ticks (238 at tick 8): off its heading by, px a tick | .289 | .280 | .228 | .214 | .186 |
| The poison, the same course through the last 8 real ticks: held within 2 px at dreamed tick 8 | .387 | .454 | .513 | .626 | .756 |
| The poison, the same course through the last 8 real ticks: to the side at the first dreamed tick, px | .347 | .286 | .270 | .264 | .317 |
| The poison, the same course through the last 8 real ticks: share of the true way gone | .696 | .773 | .787 | .869 | .872 |
| The poison, a turn or a push inside the last 8 real ticks (104 at tick 8): off its heading by, px a tick | .298 | .307 | .288 | .244 | .230 |
| The poison, a turn or a push inside the last 8 real ticks: held within 2 px at dreamed tick 8 | .356 | .365 | .385 | .423 | .596 |
| The poison, a turn or a push inside the last 8 real ticks: to the side at the first dreamed tick, px | .410 | .358 | .319 | .321 | .437 |
| The poison, a turn or a push inside the last 8 real ticks: share of the true way gone | .665 | .726 | .703 | .793 | .840 |

| Seed 2: the exam's discs on their course, by their past | none (OD) | 2 windows, in place (SD3) | every window, beside (U3) | window 16 (P16) | window 16, 8 dreamed (U8) |
|---|---|---|---|---|---|
| The food, the same course through the last 8 real ticks (169 at tick 8): off its heading by, px a tick | .464 | .503 | .387 | .427 | .375 |
| The food, the same course through the last 8 real ticks: held within 2 px at dreamed tick 8 | .314 | .331 | .485 | .402 | .426 |
| The food, the same course through the last 8 real ticks: to the side at the first dreamed tick, px | .563 | .556 | .396 | .553 | .501 |
| The food, the same course through the last 8 real ticks: share of the true way gone | .886 | .908 | .963 | .934 | .892 |
| The food, a turn or a push inside the last 8 real ticks (125 at tick 8): off its heading by, px a tick | .454 | .515 | .426 | .416 | .544 |
| The food, a turn or a push inside the last 8 real ticks: held within 2 px at dreamed tick 8 | .360 | .320 | .408 | .360 | .240 |
| The food, a turn or a push inside the last 8 real ticks: to the side at the first dreamed tick, px | .541 | .572 | .403 | .533 | .785 |
| The food, a turn or a push inside the last 8 real ticks: share of the true way gone | .895 | .922 | .948 | .924 | .807 |
| The poison, the same course through the last 8 real ticks (238 at tick 8): off its heading by, px a tick | .273 | .296 | .262 | .270 | .182 |
| The poison, the same course through the last 8 real ticks: held within 2 px at dreamed tick 8 | .366 | .399 | .508 | .517 | .714 |
| The poison, the same course through the last 8 real ticks: to the side at the first dreamed tick, px | .367 | .325 | .311 | .370 | .371 |
| The poison, the same course through the last 8 real ticks: share of the true way gone | .722 | .777 | .854 | .840 | .850 |
| The poison, a turn or a push inside the last 8 real ticks (104 at tick 8): off its heading by, px a tick | .318 | .299 | .288 | .316 | .275 |
| The poison, a turn or a push inside the last 8 real ticks: held within 2 px at dreamed tick 8 | .269 | .288 | .462 | .548 | .452 |
| The poison, a turn or a push inside the last 8 real ticks: to the side at the first dreamed tick, px | .376 | .383 | .354 | .403 | .482 |
| The poison, a turn or a push inside the last 8 real ticks: share of the true way gone | .670 | .688 | .790 | .803 | .702 |

The middle disc beside the root mean square above:

| Seed 1: the exam's discs by their past, the middle disc (the median) | none (OD) | 2 windows, in place (SD3) | every window, beside (U3) | window 16 (P16) | window 16, 8 dreamed (U8) |
|---|---|---|---|---|---|
| The food, one course through the last 8 real ticks: off its heading by, px a tick, the median | .246 | .162 | .131 | .177 | .112 |
| The food, a turn or a push inside the last 8 real ticks: off its heading by, px a tick, the median | .192 | .189 | .164 | .182 | .191 |
| The poison, one course through the last 8 real ticks: off its heading by, px a tick, the median | .185 | .167 | .164 | .148 | .108 |
| The poison, a turn or a push inside the last 8 real ticks: off its heading by, px a tick, the median | .186 | .252 | .193 | .173 | .146 |

| Seed 2: the exam's discs by their past, the middle disc (the median) | none (OD) | 2 windows, in place (SD3) | every window, beside (U3) | window 16 (P16) | window 16, 8 dreamed (U8) |
|---|---|---|---|---|---|
| The food, one course through the last 8 real ticks: off its heading by, px a tick, the median | .278 | .309 | .226 | .266 | .221 |
| The food, a turn or a push inside the last 8 real ticks: off its heading by, px a tick, the median | .277 | .325 | .254 | .251 | .366 |
| The poison, one course through the last 8 real ticks: off its heading by, px a tick, the median | .180 | .209 | .172 | .181 | .106 |
| The poison, a turn or a push inside the last 8 real ticks: off its heading by, px a tick, the median | .233 | .198 | .189 | .188 | .180 |

How far two runs of one life differ on these parts (the second runs of result 1, split the same way), and what the exam's own sampling leaves of U8's difference to its baseline (the 256 starts drawn again with replacement 2,000 times, the same draw for both lives; that is not what two runs differ by):

| Two runs of one life, seed 1: the exam's discs by their past | none (OD), first run | none (OD), second run | 2 windows, in place (SD3), first run | 2 windows, in place (SD3), second run | the larger difference |
|---|---|---|---|---|---|
| The food, the same course through the last 8 real ticks: off its heading by, px a tick | .390 | .365 | .276 | .308 | .031 |
| The food, the same course through the last 8 real ticks: held within 2 px at dreamed tick 8 | .343 | .325 | .586 | .497 | .089 |
| The food, the same course through the last 8 real ticks: to the side at the first dreamed tick, px | .407 | .379 | .234 | .250 | .027 |
| The food, a turn or a push inside the last 8 real ticks: off its heading by, px a tick | .391 | .376 | .322 | .356 | .034 |
| The food, a turn or a push inside the last 8 real ticks: held within 2 px at dreamed tick 8 | .344 | .368 | .536 | .432 | .104 |
| The food, a turn or a push inside the last 8 real ticks: to the side at the first dreamed tick, px | .452 | .389 | .285 | .255 | .064 |
| The poison, the same course through the last 8 real ticks: off its heading by, px a tick | .289 | .282 | .280 | .246 | .034 |
| The poison, the same course through the last 8 real ticks: held within 2 px at dreamed tick 8 | .387 | .370 | .454 | .521 | .067 |
| The poison, the same course through the last 8 real ticks: to the side at the first dreamed tick, px | .347 | .354 | .286 | .274 | .011 |
| The poison, a turn or a push inside the last 8 real ticks: off its heading by, px a tick | .298 | .290 | .307 | .278 | .028 |
| The poison, a turn or a push inside the last 8 real ticks: held within 2 px at dreamed tick 8 | .356 | .462 | .365 | .481 | .115 |
| The poison, a turn or a push inside the last 8 real ticks: to the side at the first dreamed tick, px | .410 | .386 | .358 | .300 | .058 |

| U8 less P16 on the exam, with the exam's own sampling noise | seed 1 | seed 1, from | seed 1, to | seed 2 | seed 2, from | seed 2, to |
|---|---|---|---|---|---|---|
| The food's heading, px a tick; every disc on its course | .033 | −.015 | .082 | .032 | −.018 | .082 |
| The food's heading, px a tick; one course through the last 8 real ticks | −.020 | −.064 | .025 | −.052 | −.121 | .011 |
| The food's heading, px a tick; a turn or a push inside the last 8 real ticks | .084 | .000 | .169 | .128 | .053 | .204 |
| The food's first dreamed tick to the side, px; every disc on its course | .147 | .105 | .192 | .091 | .020 | .157 |
| The food's first dreamed tick to the side, px; one course through the last 8 real ticks | .113 | .067 | .160 | −.052 | −.154 | .036 |
| The food's first dreamed tick to the side, px; a turn or a push inside the last 8 real ticks | .185 | .117 | .262 | .252 | .158 | .341 |
| The food held within 2 px at dreamed tick 8; every disc on its course | .031 | −.048 | .105 | −.037 | −.107 | .034 |
| The food held within 2 px at dreamed tick 8; one course through the last 8 real ticks | .041 | −.065 | .148 | .024 | −.075 | .116 |
| The food held within 2 px at dreamed tick 8; a turn or a push inside the last 8 real ticks | .016 | −.097 | .136 | −.120 | −.232 | −.007 |
| The poison held within 2 px at dreamed tick 8; every disc on its course | .143 | .074 | .214 | .108 | .038 | .179 |
| The poison held within 2 px at dreamed tick 8; one course through the last 8 real ticks | .130 | .051 | .219 | .197 | .119 | .279 |
| The poison held within 2 px at dreamed tick 8; a turn or a push inside the last 8 real ticks | .173 | .051 | .297 | −.096 | −.219 | .034 |

The same split at every checkpoint, and on the lives' own world (few discs):

| Seed 1: the exam's food by its past and the life's ticks | none (OD) | 2 windows, in place (SD3) | every window, beside (U3) | window 16 (P16) | window 16, 8 dreamed (U8) |
|---|---|---|---|---|---|
| The food, one course through the last 8 real ticks: off its heading by, px a tick; at 20,000 ticks of life | .555 | .519 | .374 | .368 | .490 |
| The food, one course through the last 8 real ticks: off its heading by, px a tick; at 40,000 ticks of life | .399 | .397 | .323 | .313 | .351 |
| The food, one course through the last 8 real ticks: off its heading by, px a tick; at 50,000 ticks of life | .400 | .316 | .303 | .323 | .371 |
| The food, one course through the last 8 real ticks: off its heading by, px a tick; at 60,000 ticks of life | .390 | .276 | .245 | .272 | .252 |
| The food, a turn or a push inside the last 8 real ticks: off its heading by, px a tick; at 20,000 ticks of life | .502 | .500 | .425 | .422 | .536 |
| The food, a turn or a push inside the last 8 real ticks: off its heading by, px a tick; at 40,000 ticks of life | .381 | .455 | .405 | .375 | .480 |
| The food, a turn or a push inside the last 8 real ticks: off its heading by, px a tick; at 50,000 ticks of life | .449 | .414 | .367 | .381 | .446 |
| The food, a turn or a push inside the last 8 real ticks: off its heading by, px a tick; at 60,000 ticks of life | .391 | .322 | .325 | .324 | .408 |
| The food, one course through the last 8 real ticks: to the side at the first dreamed tick, px; at 20,000 ticks of life | .378 | .335 | .264 | .252 | .459 |
| The food, one course through the last 8 real ticks: to the side at the first dreamed tick, px; at 40,000 ticks of life | .351 | .263 | .230 | .231 | .454 |
| The food, one course through the last 8 real ticks: to the side at the first dreamed tick, px; at 50,000 ticks of life | .362 | .233 | .224 | .209 | .483 |
| The food, one course through the last 8 real ticks: to the side at the first dreamed tick, px; at 60,000 ticks of life | .407 | .234 | .223 | .211 | .324 |
| The food, a turn or a push inside the last 8 real ticks: to the side at the first dreamed tick, px; at 20,000 ticks of life | .417 | .354 | .333 | .334 | .572 |
| The food, a turn or a push inside the last 8 real ticks: to the side at the first dreamed tick, px; at 40,000 ticks of life | .387 | .295 | .320 | .302 | .627 |
| The food, a turn or a push inside the last 8 real ticks: to the side at the first dreamed tick, px; at 50,000 ticks of life | .378 | .287 | .311 | .309 | .615 |
| The food, a turn or a push inside the last 8 real ticks: to the side at the first dreamed tick, px; at 60,000 ticks of life | .452 | .285 | .289 | .319 | .504 |

| Seed 2: the exam's food by its past and the life's ticks | none (OD) | 2 windows, in place (SD3) | every window, beside (U3) | window 16 (P16) | window 16, 8 dreamed (U8) |
|---|---|---|---|---|---|
| The food, one course through the last 8 real ticks: off its heading by, px a tick; at 20,000 ticks of life | .490 | .570 | .504 | .475 | .550 |
| The food, one course through the last 8 real ticks: off its heading by, px a tick; at 40,000 ticks of life | .494 | .563 | .395 | .445 | .476 |
| The food, one course through the last 8 real ticks: off its heading by, px a tick; at 50,000 ticks of life | .472 | .541 | .362 | .442 | .355 |
| The food, one course through the last 8 real ticks: off its heading by, px a tick; at 60,000 ticks of life | .464 | .503 | .387 | .427 | .375 |
| The food, a turn or a push inside the last 8 real ticks: off its heading by, px a tick; at 20,000 ticks of life | .446 | .590 | .520 | .547 | .588 |
| The food, a turn or a push inside the last 8 real ticks: off its heading by, px a tick; at 40,000 ticks of life | .501 | .565 | .428 | .461 | .606 |
| The food, a turn or a push inside the last 8 real ticks: off its heading by, px a tick; at 50,000 ticks of life | .487 | .481 | .420 | .458 | .517 |
| The food, a turn or a push inside the last 8 real ticks: off its heading by, px a tick; at 60,000 ticks of life | .454 | .515 | .426 | .416 | .544 |
| The food, one course through the last 8 real ticks: to the side at the first dreamed tick, px; at 20,000 ticks of life | .609 | .558 | .432 | .575 | .637 |
| The food, one course through the last 8 real ticks: to the side at the first dreamed tick, px; at 40,000 ticks of life | .568 | .546 | .468 | .572 | .627 |
| The food, one course through the last 8 real ticks: to the side at the first dreamed tick, px; at 50,000 ticks of life | .552 | .578 | .424 | .590 | .392 |
| The food, one course through the last 8 real ticks: to the side at the first dreamed tick, px; at 60,000 ticks of life | .563 | .556 | .396 | .553 | .501 |
| The food, a turn or a push inside the last 8 real ticks: to the side at the first dreamed tick, px; at 20,000 ticks of life | .569 | .522 | .486 | .587 | .655 |
| The food, a turn or a push inside the last 8 real ticks: to the side at the first dreamed tick, px; at 40,000 ticks of life | .561 | .609 | .485 | .531 | .826 |
| The food, a turn or a push inside the last 8 real ticks: to the side at the first dreamed tick, px; at 50,000 ticks of life | .560 | .560 | .464 | .594 | .730 |
| The food, a turn or a push inside the last 8 real ticks: to the side at the first dreamed tick, px; at 60,000 ticks of life | .541 | .572 | .403 | .533 | .785 |

| Seed 1, the lives' own world: the food by its past | none (OD) | 2 windows, in place (SD3) | every window, beside (U3) | window 16 (P16) | window 16, 8 dreamed (U8) |
|---|---|---|---|---|---|
| The food, one course through the last 8 real ticks: discs at dreamed tick 8 | 27 | 27 | 27 | 27 | 27 |
| The food, one course through the last 8 real ticks: off its heading by, px a tick | .360 | .165 | .177 | .190 | .187 |
| The food, one course through the last 8 real ticks: to the side at the first dreamed tick, px | .204 | .194 | .171 | .152 | .175 |
| The food, a turn or a push inside the last 8 real ticks: discs at dreamed tick 8 | 19 | 19 | 19 | 19 | 19 |
| The food, a turn or a push inside the last 8 real ticks: off its heading by, px a tick | .301 | .247 | .257 | .309 | .248 |
| The food, a turn or a push inside the last 8 real ticks: to the side at the first dreamed tick, px | .289 | .212 | .188 | .198 | .230 |

| Seed 2, the lives' own world: the food by its past | none (OD) | 2 windows, in place (SD3) | every window, beside (U3) | window 16 (P16) | window 16, 8 dreamed (U8) |
|---|---|---|---|---|---|
| The food, one course through the last 8 real ticks: discs at dreamed tick 8 | 45 | 45 | 45 | 45 | 45 |
| The food, one course through the last 8 real ticks: off its heading by, px a tick | .315 | .267 | .200 | .245 | .209 |
| The food, one course through the last 8 real ticks: to the side at the first dreamed tick, px | .235 | .215 | .171 | .202 | .208 |
| The food, a turn or a push inside the last 8 real ticks: discs at dreamed tick 8 | 26 | 26 | 26 | 26 | 26 |
| The food, a turn or a push inside the last 8 real ticks: off its heading by, px a tick | .522 | .324 | .313 | .362 | .358 |
| The food, a turn or a push inside the last 8 real ticks: to the side at the first dreamed tick, px | .379 | .254 | .260 | .239 | .242 |

- **What holds on both seeds and at every checkpoint: after a turn the food's first dreamed tick is further to the side than the baseline's.** At 60,000 ticks .504 and .785 px against .319 and .533; the exam's sampling leaves .117 to .262 and .158 to .341 of that difference, and two runs have differed by .064. At 20,000, 40,000 and 50,000 ticks the difference is .238, .325 and .306 px on seed 1 and .068, .295 and .136 on seed 2 (the .068 is no more than two runs differ by).
- **Seed 2: after a turn the food is behind in every number; on a straight flight, late in the life, only in its pace.** After a turn its heading is .544 against .416 (the middle disc .366 against .251) and it is within 2 px at dreamed tick 8 in .240 of the cases against .360. From a straight flight to a turn U8's heading is worse by .130, .162 and .169 at 40,000, 50,000 and 60,000 ticks, where no other life has more than .058. On a straight flight its heading is .375 against .427 (the exam's sampling leaves −.121 to .011 of that), but it goes .892 of its true way against .934, and at 20,000 and 40,000 ticks it was behind there in the heading too (.550 against .475, .476 against .445).
- **Seed 1: the first dreamed tick is worse on a straight flight too, and what the turn adds is not firm.** On a straight flight the first dreamed tick is .324 px to the side against .211, and it was worse at every checkpoint (.459, .454 and .483 against .252, .231 and .209). After a turn the heading is .408 against .324 by its root mean square, .191 against .182 for the middle disc, and the share within 2 px at tick 8 is not behind (.512 against .496); the exam's sampling leaves .000 to .169 of the heading's difference. That the straight flight's heading is level (.252 against .272) is the last checkpoint's: before it U8 was behind there by .122, .038 and .048.
- **On the lives' own world there is no such split against the baseline** (19 and 26 food discs after a turn): the heading after a turn is .248 against .309 and .358 against .362.

And the dream when only the last real ticks are shown (the part `driftwarm`, scored at 60,000 ticks only; the discs on a straight flight):

| Seed 1: off its heading by, px a tick, by the real ticks shown before the dream (the exam; a straight past) | none (OD) | 2 windows, in place (SD3) | every window, beside (U3) | window 16 (P16) | window 16, 8 dreamed (U8) | a ruler through those frames |
|---|---|---|---|---|---|---|
| The food, the last 2 real ticks shown | .451 | .366 | .367 | .368 | .437 | .076 |
| The food, the last 3 real ticks shown | .395 | .320 | .275 | .298 | .338 | .046 |
| The food, the last 4 real ticks shown | .394 | .304 | .270 | .277 | .295 | .029 |
| The food, the last 8 real ticks shown | .390 | .276 | .245 | .279 | .224 | .017 |
| The food, the last 32 real ticks shown | .390 | .276 | .245 | .272 | .252 |  |
| The poison, the last 2 real ticks shown | .326 | .312 | .336 | .321 | .340 | .099 |
| The poison, the last 3 real ticks shown | .293 | .289 | .262 | .264 | .245 | .051 |
| The poison, the last 4 real ticks shown | .285 | .271 | .246 | .228 | .191 | .037 |
| The poison, the last 8 real ticks shown | .289 | .280 | .228 | .213 | .166 | .022 |
| The poison, the last 32 real ticks shown | .289 | .280 | .228 | .214 | .186 |  |

| Seed 2: off its heading by, px a tick, by the real ticks shown before the dream (the exam; a straight past) | none (OD) | 2 windows, in place (SD3) | every window, beside (U3) | window 16 (P16) | window 16, 8 dreamed (U8) | a ruler through those frames |
|---|---|---|---|---|---|---|
| The food, the last 2 real ticks shown | .559 | .548 | .491 | .529 | .432 | .076 |
| The food, the last 3 real ticks shown | .512 | .535 | .408 | .460 | .330 | .046 |
| The food, the last 4 real ticks shown | .476 | .524 | .419 | .438 | .316 | .029 |
| The food, the last 8 real ticks shown | .464 | .503 | .387 | .432 | .280 | .017 |
| The food, the last 32 real ticks shown | .464 | .503 | .387 | .427 | .375 |  |
| The poison, the last 2 real ticks shown | .324 | .347 | .339 | .358 | .305 | .099 |
| The poison, the last 3 real ticks shown | .293 | .302 | .297 | .304 | .240 | .051 |
| The poison, the last 4 real ticks shown | .274 | .316 | .278 | .285 | .207 | .037 |
| The poison, the last 8 real ticks shown | .273 | .296 | .262 | .267 | .171 | .022 |
| The poison, the last 32 real ticks shown | .273 | .296 | .262 | .270 | .182 |  |

| Seed 1: held within 2 px at dreamed tick 8, by the real ticks shown before the dream (the exam; a straight past: food 169, poison 238) | none (OD) | 2 windows, in place (SD3) | every window, beside (U3) | window 16 (P16) | window 16, 8 dreamed (U8) | a ruler through those frames |
|---|---|---|---|---|---|---|
| The food, the last 2 real ticks shown | .302 | .408 | .456 | .373 | .373 | .988 |
| The food, the last 4 real ticks shown | .314 | .503 | .538 | .544 | .509 | 1.000 |
| The food, the last 8 real ticks shown | .343 | .586 | .592 | .562 | .657 | 1.000 |
| The food, the last 32 real ticks shown | .343 | .586 | .592 | .568 | .609 |  |
| The poison, the last 2 real ticks shown | .294 | .357 | .332 | .420 | .332 | .950 |
| The poison, the last 4 real ticks shown | .324 | .454 | .479 | .576 | .714 | 1.000 |
| The poison, the last 8 real ticks shown | .387 | .454 | .513 | .622 | .773 | 1.000 |
| The poison, the last 32 real ticks shown | .387 | .454 | .513 | .626 | .756 |  |

| Seed 2: held within 2 px at dreamed tick 8, by the real ticks shown before the dream (the exam; a straight past: food 169, poison 238) | none (OD) | 2 windows, in place (SD3) | every window, beside (U3) | window 16 (P16) | window 16, 8 dreamed (U8) | a ruler through those frames |
|---|---|---|---|---|---|---|
| The food, the last 2 real ticks shown | .284 | .308 | .379 | .337 | .396 | .988 |
| The food, the last 4 real ticks shown | .284 | .349 | .432 | .420 | .538 | 1.000 |
| The food, the last 8 real ticks shown | .314 | .331 | .485 | .432 | .527 | 1.000 |
| The food, the last 32 real ticks shown | .314 | .331 | .485 | .402 | .426 |  |
| The poison, the last 2 real ticks shown | .269 | .324 | .357 | .357 | .395 | .950 |
| The poison, the last 4 real ticks shown | .345 | .366 | .492 | .525 | .605 | 1.000 |
| The poison, the last 8 real ticks shown | .366 | .399 | .508 | .559 | .723 | 1.000 |
| The poison, the last 32 real ticks shown | .366 | .399 | .508 | .517 | .714 |  |

![Seed 1: the heading's error by the real ticks shown](images/history_s1.png)

*Seed 1: off its heading by, px a tick, by the number of real ticks shown before the dream (a logarithmic scale).*

![Seed 2: the heading's error by the real ticks shown](images/history_s2.png)

*Seed 2, the same.*

- **In the setting of its training dream U8 is ahead of its baseline on both seeds.** Shown the last 8 real ticks and nothing before them (a training dream begins after exactly 8 real ticks), its food is off by .224 and .280 px a tick, the baseline's by .279 and .432. The food is then within 2 px at dreamed tick 8 in .657 and .527 of the cases against .562 and .432, the poison in .773 and .723 against .622 and .559. These are the finest food headings of the five lives in that setting; on seed 1 U3 is near (.245), on seed 2 no life is (U3 .387).
- **With a full window of real ticks before the dream it loses a part of that.** Shown 32 real ticks (its window is the last 16) the food's heading is .252 and .375: seed 1's step from .224 is inside what two runs differ by, seed 2's is not. The first dreamed tick shows it more plainly: for the same discs it is .246 px to the side with 8 real ticks shown and .324 with a full window on seed 1, .371 and .501 on seed 2. The baseline's does not change (.210 and .211, .562 and .553). Two things could do this, neither tested: a turn 9 to 16 ticks back lies inside the full window, and a full window of real ticks before a dream is a layout the training dreams never have.
- **On seed 1 it uses more of the history than any other life:** from 4 real ticks shown to 8 its food's heading falls by .071, where no other life gains more than .028. On seed 2 it falls by .036, hardly more than U3's .032.
- **The poison** gains on a straight flight, where the food hardly does: within 2 px at dreamed tick 8 in .756 and .714 of the cases against .626 and .517. After a turn its first dreamed tick is worse too (.437 and .482 px to the side against .321 and .403), and it is held more often on seed 1 (.596 against .423) and less often on seed 2 (.452 against .548). Why a poison disc on a straight flight gains and a food disc does not is not known; the poison moves half as fast.
- **Readings, mine, none tested:**
  1. *It leans on the older real frames.* A dream's own frames are a little wrong, so in a dreamed window the real ticks further back say more about a disc's course, and a turn then misleads. Against it: no such split on the lives' own world.
  2. *The other disc.* After a turn another disc was touching this one a few ticks ago; the turn and the neighbour were not separated.
  3. *Few frames of the present course.* On seed 1 U8 is worse than its baseline when shown only 2, 3 or 4 real ticks of a straight flight (.437, .338, .295 against .368, .298, .277), and a disc after a turn has 2 to 7 frames of its present course. On seed 2 U8 is ahead at every length, so this is not all of it.
  4. *The weights of an update.* A step of the second half of a window with real inputs (8 to 15 real ticks before it) is 64 of the 240 step-losses of U8's update and 64 of the 128 of the baseline's; the exam's first dreamed tick from a full window stands at the last of those places. Against it: U3's update shifts the same way and its next frame and first dreamed tick gain; and at home U8's next frame pays nothing.

### 5. The longer window alone (P16 against OD)

- **On seed 1 the window of 16 is ahead of the window of 8, mostly by far more than two runs differ by:** next-frame skill .466 against .355, the food off its heading by .295 px a tick against .391 and held for 7 ticks against 5, the poison held for 8 ticks against 5 and at tick 8 in .502 of the dreams against .336.
- **On seed 2 it is ahead for the poison only:** the poison is held for 7 ticks against 5 and at tick 8 in .443 of the dreams against .297, and goes .829 of its true way against .706. The food's heading is lower by .036 (.423 against .459; two runs .033, the plan's line .058); the food held at tick 8 (.318 against .264) and next-frame skill (.192 against .199) are inside what two runs differ by.
- **So, by the plan's rule, U8 is read against P16 only.**
- **It is not a longer history at the exam.** Shown only the last 8 real ticks, P16's food is off its heading by .279 px a tick on seed 1 and .432 on seed 2; shown 32 (a full window of 16) by .272 and .427. On seed 1 the life with the longer window dreams better from a short history.
- **What does it is not separated.** An update of P16 learns from 8 windows of 16 ticks, twice the replayed ticks of an update of OD, and every tick is predicted with up to 15 ticks before it. A life with the window of 8 and twice the batch was not run.

### 6. The cheap form (U3 against OD, beside SD3)

- **Seed 1: a gain, of SD3's size.** The food is off its heading by .282 px a tick against OD's .391 (SD3 .297) and held for 7 ticks against 5 (SD3 7). Between U3 and SD3 I see nothing I would read from one run each: the largest step is the poison held at tick 8, .477 against .428, where two runs of one life have differed by .041.
- **Seed 2: by the line set beforehand not a gain, by .003.** The food's heading is .404 against OD's .459: lower by .055, where the line is .058. The food is held a tick longer (5 against 4).
- **Yet seed 2 moved in most other numbers by more than two runs of seed 1 differ by:** next-frame skill .304 against .199, the food held at tick 8 in .361 of the dreams against .264, the food's first dreamed tick .399 px to the side against .554, the poison held for 7 ticks against 5 and at tick 8 in .459 of the dreams against .297. At 40,000 and 50,000 ticks its food's heading was ahead of OD's by .089 and .090 (result 8).
- **SD3, the old form, gains nothing on seed 2,** as in vm-00121: the food's heading .508 against .459, held for 4 ticks against 4, and behind OD in the heading at every checkpoint.
- **What makes the difference between U3 and SD3 on seed 2 is not separated.** U3 differs in two things. Every replayed window has a dreamed copy (7 against 2). And the copies are added, so an update has 15 windows and the replayed windows' real steps count twice: more learning from memory with no dream in it. P16 also has twice the replayed ticks and no dreamed step, and on seed 2's poison it gains as much as U3 (.443 and .459 against .297). Copies without dreamed steps were not run.
- **With 1 to 3 dreamed steps the first dreamed tick is nearer, not further behind:** the food is .116 and .062 px behind at the first dreamed tick against OD's .176 and .181 (SD3 .096 and .094).

### 7. The lives' own world

Each life on its own four discs and its own dots, from the tick after its last on, 64 starts. Few discs: read against the second table of result 1.

| Seed 1, the lives' own world after their end (64 starts; on their course at tick 8: food 46, poison 80) | none (OD) | 2 windows, in place (SD3) | every window, beside (U3) | window 16 (P16) | window 16, 8 dreamed (U8) | a ruler through the last 2 frames |
|---|---|---|---|---|---|---|
| Next frame: skill against copy | .656 | .692 | .709 | .713 | .718 | – |
| The food held at dreamed tick 4, every disc | .672 | .812 | .805 | .836 | .852 | .766 |
| The food held at dreamed tick 8, every disc | .344 | .406 | .461 | .406 | .547 | .469 |
| The food held at dreamed tick 16, every disc | .039 | .086 | .133 | .109 | .109 | .156 |
| The food held in most dreams for, ticks | 5 | 7 | 7 | 6 | 8 | 7 |
| The poison held at dreamed tick 4, every disc | .758 | .906 | .914 | .906 | .961 | .914 |
| The poison held at dreamed tick 8, every disc | .320 | .523 | .562 | .570 | .742 | .727 |
| The poison held at dreamed tick 16, every disc | .086 | .148 | .164 | .164 | .305 | .367 |
| The poison held in most dreams for, ticks | 5 | 8 | 8 | 9 | 11 | 12 |
| The dream beats copy and the mean frame for, ticks | 10 | 13 | 14 | 13 | 16 | – |
| The dream at tick 8: skill against copy | .508 | .634 | .640 | .623 | .691 | – |
| The food on its course: off its heading by, px a tick (rms) | .337 | .203 | .214 | .246 | .214 | .071 |
| The food on its course: share of the true way gone | .928 | .962 | .950 | .963 | 1.001 | .993 |
| The food on its course: held within 2 px at dreamed tick 8 | .522 | .696 | .696 | .587 | .696 | .978 |
| The food on its course: found at dreamed tick 8, of 46 | 46 | 46 | 46 | 46 | 46 | 46 |
| The food on its course: to the side at the first dreamed tick, px (rms) | .239 | .201 | .177 | .171 | .198 | .096 |
| The food on its course: behind at the first dreamed tick, px | .064 | .059 | .034 | .037 | .024 | .004 |
| The food on its course: what dreamed tick 8 adds to the side, px (rms) | .669 | .438 | .437 | .548 | .368 | .066 |
| The poison on its course: off its heading by, px a tick (rms) | .267 | .223 | .200 | .199 | .162 | .084 |
| The poison on its course: share of the true way gone | .704 | .825 | .857 | .861 | .926 | 1.005 |
| The poison on its course: held within 2 px at dreamed tick 8 | .362 | .512 | .650 | .700 | .825 | .988 |
| The poison on its course: found at dreamed tick 8, of 80 | 80 | 80 | 80 | 80 | 80 | 80 |
| The poison on its course: to the side at the first dreamed tick, px (rms) | .291 | .233 | .224 | .225 | .223 | .114 |
| The poison on its course: behind at the first dreamed tick, px | .099 | .114 | .077 | .089 | .070 | −.007 |
| The poison on its course: what dreamed tick 8 adds to the side, px (rms) | .417 | .414 | .406 | .288 | .279 | .077 |
| Bright pixels at dreamed tick 32 (the world 823) | 823 | 785 | 786 | 782 | 792 | – |

| Seed 2, the lives' own world after their end (64 starts; on their course at tick 8: food 71, poison 80) | none (OD) | 2 windows, in place (SD3) | every window, beside (U3) | window 16 (P16) | window 16, 8 dreamed (U8) | a ruler through the last 2 frames |
|---|---|---|---|---|---|---|
| Next frame: skill against copy | .722 | .736 | .747 | .747 | .741 | – |
| The food held at dreamed tick 4, every disc | .766 | .781 | .852 | .867 | .859 | .852 |
| The food held at dreamed tick 8, every disc | .320 | .375 | .477 | .445 | .516 | .641 |
| The food held at dreamed tick 16, every disc | .055 | .094 | .086 | .125 | .133 | .281 |
| The food held in most dreams for, ticks | 6 | 6 | 7 | 7 | 8 | 10 |
| The poison held at dreamed tick 4, every disc | .797 | .805 | .836 | .867 | .922 | .938 |
| The poison held at dreamed tick 8, every disc | .375 | .383 | .547 | .555 | .633 | .789 |
| The poison held at dreamed tick 16, every disc | .062 | .102 | .141 | .164 | .227 | .383 |
| The poison held in most dreams for, ticks | 6 | 6 | 8 | 8 | 9 | 14 |
| The dream beats copy and the mean frame for, ticks | 10 | 11 | 12 | 13 | 15 | – |
| The dream at tick 8: skill against copy | .536 | .602 | .645 | .648 | .698 | – |
| The food on its course: off its heading by, px a tick (rms) | .403 | .289 | .247 | .293 | .273 | .058 |
| The food on its course: share of the true way gone | .906 | .976 | .976 | .940 | .953 | .987 |
| The food on its course: held within 2 px at dreamed tick 8 | .451 | .521 | .690 | .620 | .704 | 1.000 |
| The food on its course: found at dreamed tick 8, of 71 | 71 | 71 | 71 | 71 | 71 | 71 |
| The food on its course: to the side at the first dreamed tick, px (rms) | .289 | .228 | .204 | .215 | .219 | .091 |
| The food on its course: behind at the first dreamed tick, px | .048 | .023 | .037 | .027 | .066 | .009 |
| The food on its course: what dreamed tick 8 adds to the side, px (rms) | .631 | .519 | .445 | .473 | .507 | .053 |
| The poison on its course: off its heading by, px a tick (rms) | .253 | .277 | .257 | .255 | .180 | .086 |
| The poison on its course: share of the true way gone | .753 | .775 | .875 | .816 | .858 | .989 |
| The poison on its course: held within 2 px at dreamed tick 8 | .463 | .375 | .613 | .575 | .738 | 1.000 |
| The poison on its course: found at dreamed tick 8, of 80 | 80 | 80 | 80 | 80 | 80 | 80 |
| The poison on its course: to the side at the first dreamed tick, px (rms) | .290 | .284 | .266 | .308 | .273 | .118 |
| The poison on its course: behind at the first dreamed tick, px | .130 | .087 | .071 | .076 | .125 | .012 |
| The poison on its course: what dreamed tick 8 adds to the side, px (rms) | .507 | .512 | .379 | .459 | .383 | .080 |
| Bright pixels at dreamed tick 32 (the world 648) | 619 | 606 | 613 | 624 | 600 | – |

- **U8 holds both kinds of disc longest of the five lives, on both seeds, by a tick or two.** The food in most dreams for 8 ticks (the baseline 6 and 7; the ruler 7 and 10), the poison for 11 and 9 (the baseline 9 and 8; the ruler 12 and 14). Two runs of one life have differed by a tick of the food's reach there.
- **Against its baseline at dreamed tick 8:** the poison is held in .742 of the dreams against .570 and in .633 against .555 (two runs have differed by .047); the food in .547 against .406 and in .516 against .445 (two runs: .078, so seed 2's step is inside it).
- **The next frame pays nothing at home:** .718 against .713, and .741 against .747.
- **The food's first dreamed tick pays far less at home than on the exam:** on seed 1 it is .027 px further to the side than the baseline's (.198 against .171; two runs differ there by .011) where the exam has .147; on seed 2 it is level (.219 against .215).
- **U3 and P16 lead OD at home too:** the food held for 7 ticks against 5 on seed 1 (P16 6) and for 7 against 6 on seed 2, the poison for 8 or 9 against 5 and 6.

### 8. The lives by their ticks

The exam's regular and drift parts at 20,000, 40,000 and 50,000 ticks of every life (`make ages`).

| Seed 1: the lives by their ticks (the exam) | none (OD) | 2 windows, in place (SD3) | every window, beside (U3) | window 16 (P16) | window 16, 8 dreamed (U8) |
|---|---|---|---|---|---|
| The food on its course: off its heading by, px a tick; at 20,000 ticks of life | .533 | .511 | .396 | .392 | .510 |
| The food on its course: off its heading by, px a tick; at 40,000 ticks of life | .391 | .422 | .360 | .340 | .412 |
| The food on its course: off its heading by, px a tick; at 50,000 ticks of life | .421 | .361 | .332 | .349 | .405 |
| The food on its course: off its heading by, px a tick; at 60,000 ticks of life | .391 | .297 | .282 | .295 | .328 |
| The food held in most dreams for, ticks; at 20,000 ticks of life | 3 | 4 | 5 | 5 | 4 |
| The food held in most dreams for, ticks; at 40,000 ticks of life | 5 | 5 | 5 | 6 | 4 |
| The food held in most dreams for, ticks; at 50,000 ticks of life | 4 | 6 | 6 | 6 | 5 |
| The food held in most dreams for, ticks; at 60,000 ticks of life | 5 | 7 | 7 | 7 | 7 |
| The poison held in most dreams for, ticks; at 20,000 ticks of life | 4 | 4 | 5 | 5 | 5 |
| The poison held in most dreams for, ticks; at 40,000 ticks of life | 5 | 6 | 6 | 7 | 5 |
| The poison held in most dreams for, ticks; at 50,000 ticks of life | 5 | 7 | 6 | 8 | 7 |
| The poison held in most dreams for, ticks; at 60,000 ticks of life | 5 | 6 | 7 | 8 | 10 |
| Next frame: skill against copy; at 20,000 ticks of life | .324 | .396 | .437 | .409 | .291 |
| Next frame: skill against copy; at 40,000 ticks of life | .354 | .448 | .449 | .453 | .239 |
| Next frame: skill against copy; at 50,000 ticks of life | .357 | .457 | .470 | .454 | .251 |
| Next frame: skill against copy; at 60,000 ticks of life | .355 | .461 | .473 | .466 | .353 |

| Seed 2: the lives by their ticks (the exam) | none (OD) | 2 windows, in place (SD3) | every window, beside (U3) | window 16 (P16) | window 16, 8 dreamed (U8) |
|---|---|---|---|---|---|
| The food on its course: off its heading by, px a tick; at 20,000 ticks of life | .472 | .578 | .511 | .507 | .566 |
| The food on its course: off its heading by, px a tick; at 40,000 ticks of life | .498 | .564 | .409 | .451 | .534 |
| The food on its course: off its heading by, px a tick; at 50,000 ticks of life | .478 | .517 | .388 | .449 | .431 |
| The food on its course: off its heading by, px a tick; at 60,000 ticks of life | .459 | .508 | .404 | .423 | .454 |
| The food held in most dreams for, ticks; at 20,000 ticks of life | 3 | 3 | 4 | 4 | 3 |
| The food held in most dreams for, ticks; at 40,000 ticks of life | 4 | 3 | 5 | 4 | 3 |
| The food held in most dreams for, ticks; at 50,000 ticks of life | 4 | 4 | 5 | 5 | 5 |
| The food held in most dreams for, ticks; at 60,000 ticks of life | 4 | 4 | 5 | 5 | 4 |
| The poison held in most dreams for, ticks; at 20,000 ticks of life | 4 | 5 | 5 | 4 | 5 |
| The poison held in most dreams for, ticks; at 40,000 ticks of life | 4 | 5 | 6 | 6 | 7 |
| The poison held in most dreams for, ticks; at 50,000 ticks of life | 5 | 5 | 6 | 6 | 8 |
| The poison held in most dreams for, ticks; at 60,000 ticks of life | 5 | 6 | 7 | 7 | 8 |
| Next frame: skill against copy; at 20,000 ticks of life | .188 | .230 | .270 | .161 | .138 |
| Next frame: skill against copy; at 40,000 ticks of life | .185 | .217 | .262 | .178 | .111 |
| Next frame: skill against copy; at 50,000 ticks of life | .197 | .222 | .296 | .169 | .192 |
| Next frame: skill against copy; at 60,000 ticks of life | .199 | .218 | .304 | .192 | .161 |

![The lives by their ticks](images/ages.png)

*The food's heading error on the exam (left; lower is better) and next-frame skill (right) at four ages of every life, a row a seed.*

- **U8 was behind its baseline for most of its life.** At 20,000 and 40,000 ticks its food's heading was .510 and .412 against .392 and .340 on seed 1, and .566 and .534 against .507 and .451 on seed 2; its next-frame skill was the lowest of all lives at 40,000 ticks on both seeds (.239 and .111).
- **It was still changing fast late in its life.** Seed 1, from 50,000 to 60,000 ticks: the food's heading .405 to .328, next-frame skill .251 to .353, the poison's reach 7 ticks to 10. Seed 2, from 40,000 to 50,000: the heading .534 to .431, next-frame skill .111 to .192; by 60,000 a part of that was gone again (.454, .161).
- **On seed 1 its distance to the baseline in the food's heading shrank at every checkpoint** (.118, .072, .056, .033); on seed 2 it did not (.059, .083, −.018, .031). Whether a longer life would pass the baseline is not known.
- **U3 is ahead of OD on seed 2 from 40,000 ticks on** (the food's heading .409, .388 and .404 against .498, .478 and .459), and its next-frame skill there is the highest of the five lives at every checkpoint.
- **P16 is ahead of OD on seed 1 from the first checkpoint** (the food's heading .392 against .533 at 20,000 ticks).

### 9. The training's dream against the exam's

A training step makes each dreamed frame in 2 decoding passes that start from the frame before. The exam repeats the passes until the frame stops changing (8 to 11 a tick here). The plan named that difference as the suspect if the transfer failed. So the exam's regular and drift parts were scored once more with the passes held at 2 (a scratch count: `Pieces.max_passes = 2`; the weights of 60,000 ticks).

| Seed 1: the exam's dream made as a training step makes it (2 passes a frame) | none (OD), settled | none (OD), 2 passes | every window, beside (U3), settled | every window, beside (U3), 2 passes | window 16 (P16), settled | window 16 (P16), 2 passes | window 16, 8 dreamed (U8), settled | window 16, 8 dreamed (U8), 2 passes |
|---|---|---|---|---|---|---|---|---|
| Decoding passes a dreamed tick | 10.7 | 2.0 | 8.8 | 2.0 | 7.9 | 2.0 | 8.2 | 2.0 |
| The food held at dreamed tick 8, every disc | .324 | .281 | .455 | .438 | .445 | .430 | .475 | .486 |
| The food on its course: off its heading by, px a tick | .391 | .387 | .282 | .267 | .295 | .295 | .328 | .318 |
| The food on its course: share of the true way gone | .872 | .833 | .908 | .896 | .936 | .921 | .933 | .917 |
| The food on its course: behind at the first dreamed tick, px | .176 | .322 | .116 | .147 | .064 | .104 | .076 | .115 |
| The poison held at dreamed tick 8, every disc | .336 | .314 | .477 | .449 | .502 | .518 | .660 | .629 |

| Seed 2: the exam's dream made as a training step makes it (2 passes a frame) | none (OD), settled | none (OD), 2 passes | every window, beside (U3), settled | every window, beside (U3), 2 passes | window 16 (P16), settled | window 16 (P16), 2 passes | window 16, 8 dreamed (U8), settled | window 16, 8 dreamed (U8), 2 passes |
|---|---|---|---|---|---|---|---|---|
| Decoding passes a dreamed tick | 10.3 | 2.0 | 8.7 | 2.0 | 8.8 | 2.0 | 8.5 | 2.0 |
| The food held at dreamed tick 8, every disc | .264 | .225 | .361 | .357 | .318 | .285 | .289 | .275 |
| The food on its course: off its heading by, px a tick | .459 | .423 | .404 | .399 | .423 | .408 | .454 | .435 |
| The food on its course: share of the true way gone | .890 | .841 | .956 | .927 | .930 | .888 | .856 | .840 |
| The food on its course: behind at the first dreamed tick, px | .181 | .364 | .062 | .138 | .176 | .300 | .236 | .304 |
| The poison held at dreamed tick 8, every disc | .297 | .297 | .459 | .451 | .443 | .424 | .549 | .527 |

- **With 2 passes the dream is nearly the settled dream, in every life.** The food's heading on seed 1: .387 against .391 (OD), .267 against .282 (U3), .295 against .295 (P16), .318 against .328 (U8). On seed 2: .423 against .459, .399 against .404, .408 against .423, .435 against .454.
- **What 2 passes cost is the pace:** the food is further behind at the first dreamed tick (OD .322 px against .176 on seed 1, .364 against .181 on seed 2; U8 .115 against .076, and .304 against .236).
- **So at the end of the lives the crude dream does not set the exam apart from a training step:** the heading is within .02 of the settled dream's on seed 1 and within .04 on seed 2, the pace lower. Whether it mattered earlier in a life, when U8 was furthest behind, or whether an exact dream in training would change a life, was not tested: no life was trained with one.

### 10. The long dream

vm-00138's scratch count on the exam's 32 dreams of 200 ticks: a patch "like a food disc" is a solid bright patch that a square of 7 px fits into, "like a poison disc" what is left of the bright pixels that a square of 5 px fits into.

| Seed 1: the long dreams (the exam, 32 dreams of 200 ticks) | none (OD) | 2 windows, in place (SD3) | every window, beside (U3) | window 16 (P16) | window 16, 8 dreamed (U8) | the world |
|---|---|---|---|---|---|---|
| Tick 32: bright pixels | 781 | 770 | 784 | 791 | 793 | 694 |
| Tick 200: bright pixels | 804 | 772 | 769 | 765 | 786 | 693 |
| Tick 200: patches like a food disc | 2.06 | 1.97 | 1.94 | 1.84 | 1.94 | 1.97 |
| Tick 200: patches like a poison disc | 1.66 | 1.62 | 1.59 | 1.53 | 1.84 | 1.97 |

| Seed 2: the long dreams (the exam, 32 dreams of 200 ticks) | none (OD) | 2 windows, in place (SD3) | every window, beside (U3) | window 16 (P16) | window 16, 8 dreamed (U8) | the world |
|---|---|---|---|---|---|---|
| Tick 32: bright pixels | 625 | 607 | 617 | 625 | 604 | 694 |
| Tick 200: bright pixels | 559 | 582 | 602 | 627 | 597 | 693 |
| Tick 200: patches like a food disc | 1.69 | 1.91 | 1.94 | 2.06 | 2.00 | 1.97 |
| Tick 200: patches like a poison disc | 1.62 | 1.41 | 1.56 | 1.72 | 1.62 | 1.97 |

- **Every life keeps most of its food to the end of the dream** (1.84 to 2.06 patches like a food disc at tick 200, OD of seed 2 1.69; the world 1.97), as the universal model did before (vm-00122).
- **The poison discs thin out in every life** (1.41 to 1.84 patches against the world's 1.97), least in U8 on seed 1 (1.84) and in P16 on seed 2 (1.72).
- **The amount of bright pixels follows the seed, not the arm:** seed 1's dreams grow (765 to 804 at tick 200; the world 693), seed 2's shrink (559 to 627).
- Nothing here sets the arms apart.

### 11. What it costs

| Seed 1, the lives' logs | none (OD) | 2 windows, in place (SD3) | every window, beside (U3) | window 16 (P16) | window 16, 8 dreamed (U8) |
|---|---|---|---|---|---|
| Ticks a second over the life | 14.6 | 6.0 | 3.6 | 6.9 | 1.5 |
| Windows with dreamed steps in the last 1,000 ticks | 0 | 2000 | 7000 | 0 | 7000 |

| Seed 2, the lives' logs | none (OD) | 2 windows, in place (SD3) | every window, beside (U3) | window 16 (P16) | window 16, 8 dreamed (U8) |
|---|---|---|---|---|---|
| Ticks a second over the life | 14.6 | 6.0 | 3.6 | 6.9 | 1.2 |
| Windows with dreamed steps in the last 1,000 ticks | 0 | 2000 | 7000 | 0 | 7000 |

- **In the lives** (cards shared with other lives and with the scoring): U8 took 11.3 hours on the RTX 4090 and 13.4 on the RTX 3090, U3 4.6 and 4.7, P16 2.4.
- **Alone on a card** (short runs before the lives): a plain life runs 54 ticks a second with the window of 8 and 21 with 16 (RTX 4090); U8 2.3 (RTX 4090) and 1.3 (RTX 3090); U3 7.7 (RTX 3090).
- **So the 8 dreamed steps cost about nine times the baseline's time a tick** (21 against 2.3 on one card). They gave the exam's food and next frame less than the two cheap arms gave; the poison, at 60,000 ticks, about as much over their baseline as the cheap arms gave over theirs.

## Against the readings set before the lives

| Reading (task 00152) | Result |
|---|---|
| A gain, U8 against P16: the food's heading on the exam lower by more than .058 on both seeds, and the food held a tick longer | No. Seed 1: .328 against .295, 7 ticks against 7. Seed 2: .454 against .423, 4 ticks against 5 |
| A gain, U3 against OD: the same | Seed 1 yes: .282 against .391, 7 ticks against 5. Seed 2 no, by .003: .404 against .459 (lower by .055), 5 ticks against 4 |
| As in the code model: the heading at .22 or below and the food held for 8 ticks or more, on both seeds | No life. The finest headings are .282 and .404 (U3), the longest reach 7 and 5 ticks |
| Guard: a food disc on its course found at dreamed tick 8 in .93 or more of the cases | Held in every life: U8 293 and 285 of 294, U3 294 and 292, P16 294 and 288 |
| Guard: next-frame skill on the exam not more than .02 below the baseline's | U8: broken on both seeds (.353 against .466, .161 against .192; seed 2 by .031, at 60,000 ticks only). U3: held (.473 against .355, .304 against .199) |
| The longer window alone: if P16 is better than OD by more than the yardsticks, U8 is read against P16 only | It is, on seed 1 and for the poison on seed 2: U8 is read against P16 only |
| Seed 1 against seed 2: a gain on seed 1 alone is not a transfer | U8 gains on neither. U3 gains by the line on seed 1 alone; on seed 2 it is .003 short and ahead in most other numbers |

The plan's "What follows" for this outcome: the universal model's dream in training (2 passes, `pair`) is the suspect, and an exact dream in training or a state that is fed back as it is the next question. At the end of the lives the suspect does not show (result 9); earlier in a life it was not tested. The plan's follow-up stands whole.

## My expectations (written in the task plan before any life)

- **Right:** U3 on seed 1 ("a gain of about SD3's size or a little more, the heading at .28 to .32": .282).
- **Half right:** U3 on seed 2 ("little or none"): by the line none, but more moved than I had thought (next-frame skill, the food held at tick 8, the poison).
- **Wrong:** U8 ("a gain on both seeds, the heading .26 to .32 where P16 has about .37, the food held for 6 or 7 ticks"; I gave it even odds). The food gains on neither seed, and P16 was at .295 and .423, not .37.
- **Wrong:** P16 "as OD, within the yardsticks, a little better at the next frame". It is far ahead on seed 1 and for the poison on both seeds.
- **Wrong:** "the first dreamed tick falls further behind with dreamed steps". With 1 to 3 dreamed steps it is nearer (result 6). With 8 it is not further behind on seed 1 (.076 px against .064) and is on seed 2 (.236 against .176); what grows on both seeds is its error to the side.
- **The risk I named did not happen:** that pixels decoded after 2 passes blur and 7 steps of that teach the model to dissolve a disc. The discs are found (result 3), and at the end of the lives the 2-pass dream is nearly the settled one (result 9).
- **Not foreseen:** that the food's next frame and first dreamed tick would pay (results 3 and 4); that U8 holds the lives' own discs longest; that it would still be changing fast at 60,000 ticks.

## What it says about the next step

- **Dreamed steps without a gradient have now been tried in the universal model in three forms:** 2 windows in place (vm-00121), a copy of every window with 1 to 3 steps (U3), and 8 steps after 8 real ticks (U8). On the exam the food is held at best for 7 ticks on seed 1 and 5 on seed 2, where the plain model has 5 and 4 and a ruler 10. The plain model with the longer window has 7 and 5 too: no form of dreamed steps holds the exam's food longer than P16. The code model with the gradient through its dream holds it for 9 on both seeds (vm-00138).
- **Depth did not help the food.** Eight dreamed steps gave the exam's food nothing over their baseline, where 1 to 3 steps gave it something over theirs (in another window: the two were not run in the same one). For the poison the 8 steps added to the longer window at 60,000 ticks about what 1 to 3 steps added to the short one (at dreamed tick 8 a gain of .158 and .106 against .141 and .162).
- **The code model's control gained without a gradient where U8 did not:** clearly on seed 1, less on seed 2's one run (vm-00138). What still differs between the two: codes fed back as they are against decoded pixels; 24 real frames before the dream against 8; the dream learned in every window of a step against 7 copies; and the model itself. Which of these matters is not known.
- **What U8 pays on the exam:** its next frame and its first dreamed tick are worse, and the later dreamed ticks pay too (results 3 and 4). The first dreamed tick has a wholly real history, but it is not outside the dreamed loss: the first dreamed step of every copy trains it, with the dreamed frame as the frame's own input. Whether the cost comes from the dreamed steps or from the copies' weight in an update is not known.
- **The two cheap arms gained what was gained, and neither is explained.** Both give an update more to learn from memory (P16 twice the replayed ticks, U3 15 windows). That cannot be the whole of it on seed 1, where SD3 has no more to learn from and ends where they do (the food's heading .297 against .282 and .295, held for 7 ticks). On seed 2, where only U3 and P16 move, it could be.
- **The focus's line** (a dreamed disc held as long as the ruler holds it) is not near in the universal model: 7 and 5 ticks of the ruler's 10 for the food, 10 and 8 of 13 for the poison.

## Next, for the owner's word

1. **The dream fed back as the model predicts it** (the plan's follow-up, and what I would do next). The model's input already reads a value as its two bins (`model.in_bins`), so a dreamed frame can be given as the predicted chances of its values in place of decoded pixels: the state fed back as it is, as in the code model's control. With that in place the loss on a dreamed tick can also pass back through the dream, as in vm-00138's arm, which is the one difference no form of self-forcing can close. It is the larger build (a soft input, then a backward pass through a fed-back frame; `update_pairs` does a like thing for a carried state). First without the gradient, then with it. Such a life keeps the copies, so it is read against a life with the copies and no dreamed step (below), not against P16 alone.
2. **While that is built, on the free cards: the missing yardstick and two controls.** A second run of P16 on each seed (2.4 hours each): there is no two-run number for the window of 16 or for seed 2, and without it a difference of U3's and P16's size on seed 2 (.055 and .036 of the food's heading, where two runs of seed 1 differ by .033) cannot be read. The window of 16 with its 7 copies and no dreamed step (a small change: `sf_beside` refuses that now): is what U8 pays the copies' weight or the dream? And the window of 8 with twice the batch, no dreamed step: is P16's gain only more learning from memory?
3. **More from the files at hand before any new U8 life:** the split of result 4 by the ticks since the turn and by the nearest other disc, and the lives' own world on more starts. A U8 life with its dream beginning at a drawn place (half a day a life) only if that look still points there.
4. **A longer U8 life** (it was still changing at 60,000 ticks): 13 hours for every 60,000 ticks. I would not do this first.

## Limits

- One run a life, two seeds. The yardstick (result 1) is two pairs of runs, both with the window of 8 and on seed 1; there is none for the window of 16 and none for seed 2.
- In vm-00121 seed 1 was the only one of six seeds where dreamed steps gained on the exam. Seeds 3 to 6 were not run.
- The split by a disc's past (result 4) is a scratch count on the arrays the scoring kept. "A straight flight" is one course through the last 8 real ticks: a turn 9 to 16 ticks back is inside a window of 16 and counted as straight. Every turn is a meeting with another disc. After a turn there are 125 food discs on the exam and 19 and 26 on the lives' own worlds. The exam's sampling noise given there is not what two runs differ by; the two-run numbers for the parts come from window-8 lives of seed 1. None of the readings is tested.
- The dream by the real ticks shown (`driftwarm`) and the lives' own world were scored at 60,000 ticks only; U8's numbers moved much in its last 10,000 ticks, so a statement about U8 at 60,000 ticks is about that tick.
- P16's and U3's gains are not separated from more learning a tick: P16 has twice the replayed ticks an update, U3 has 15 windows an update against 8.
- U8 was given 11 to 13 hours and no other life as much. It was still changing at 60,000 ticks.
- The 2-pass dream was made with the weights of 60,000 ticks. Early in a life a training step's dream may be cruder than the exam's by more.
- A life's own world has few discs on their course (46 and 71 food discs at tick 8): two runs differ there by up to .149 of the food's heading.
- The disc world only, 60,000 ticks only, one transformer. The court was not run.
- The lives shared their cards with other lives and with the scoring: their speeds are not like for like.
- The long dreams are a scratch count; nothing in it tests for a round shape or a checker.
- The dreams were made on the RTX 4090. A strip shows one dream of its stretch.

## Reproduction

```bash
cd visual-motor-agent/00139-dreamed-ticks-universal
make runs CARD=1 ARMS="U8" SEEDS="1"     # about 7 hours alone on the RTX 4090 (11 beside the other lives)
make runs CARD=0 ARMS="U8" SEEDS="2"     # about 13 hours on the RTX 3090
make runs CARD=1 ARMS="P16"              # two lives together, about 2.5 hours
make runs CARD=1 ARMS="U3"               # two lives together, about 5 hours
make base CARD=1                         # OD and SD3 of seeds 1 and 2 from their weights, with today's parts
make score CARD=1                        # the exam and each life's own world (a window of 16: about 8 minutes a life)
make ages CARD=1                         # every life at 20,000, 40,000 and 50,000 ticks
make table                               # the drift part's tables; SET=home64: the lives' own world
make images                              # images/drift_s1.png, drift_s2.png, history_s1.png, history_s2.png
make test                                # tests/test_self_forcing.py (17), tests/test_drift.py (7)
```

Scratch (not reproduced by the Makefile), in `exp_00139/scratch/`: `gen139.py`, `ages139.py`, `twice139.py` (these tables from the scored files), `turned139.py` and `past139.py` (the discs by their past: at 60,000 ticks and two runs; at every checkpoint, at home, the middle disc, the exam's sampling), `passes139.py` (the exam with 2 decoding passes), `long139.py` (the long dreams' count, `images/strip_s1.png`, `strip_s2.png`), `agesfig139.py` (`images/ages.png`), `check139.py` (the numbers this report quotes, counted again from the files: 144 checks, none failed).

The whole dev suite with this experiment's code: 2,289 passed, 34 skipped.

## Files

- `dev/online.py`: `sf_beside`, `sf_fixed` (defaults 0), `sf_copies`.
- `dev/lifetime.py`: the copies added to an update, the fixed number of dreamed steps, the refusals.
- `dev/tests/test_self_forcing.py` (17).
- `00139-dreamed-ticks-universal/Makefile`, `images/`.
