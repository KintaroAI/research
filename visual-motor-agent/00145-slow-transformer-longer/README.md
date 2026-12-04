# vm-00145: The Transformer in a Slowed World, Another Seed and Twice as Long

**Date:** 2026-12-02 (the seed-2 life), 2026-12-03 (the seed-1 life)
**Status:** Complete (2026-12-03; two lives, one run each: a look, not a measurement). The seed-2 life (the owner's word) was written up and read by an independent reader on 2026-12-02; the seed-1 life (mine) ended in the night after, and its parts were read by a second independent reader. Both readers' findings are worked in; the rewritten parts were not read again
**Source:** `exp/vm-00145` (code: `visual-motor-agent/dev/`; no new code: vm-00141's)
**Outputs:** `~/data/research/visual-motor-agent/exp_00145/`
**Task plan:** [`../tasks/00158-slow-transformer-longer.md`](../tasks/00158-slow-transformer-longer.md)

## Goal

vm-00144 answered the owner's question ("we need to understand if transformer keep learning or there is a plateu happening") for one life: the one watching transformer in the disc world slowed 4 times, with a window of 16 ticks, seed 1, 240,000 ticks. By the reading set beforehand it was still learning at its end. It left open whether the food was still rising at the very end, where the life levels off, and whether another seed says the same.

I proposed: "the same window-16 life on seed 2 for 480k ticks: about 7 hours on the 4090, no new code. It tests the verdict on an independent seed and shows whether the gain goes on past 240k; it may still not show the final level. Seed 1 for 480k could run beside it on the 3090." The owner (2026-12-02): "#2 lets do that as well (480k ticks)".

So the life is read for this: **on another seed and for twice as long, does the transformer keep learning in the slowed world, or does it level off, and where.** A second question came with the seed. vm-00143 and vm-00144 found that a life dreams the exam's smaller food discs worse and could not say whether small discs or sizes the life has not seen were the matter, because seed 1's own two food discs are both large. Seed 2's are both small.

## In short

Two lives of the one watching transformer in the disc world slowed 4 times, a window of 16 ticks, 480,000 ticks, one run each: seed 2 (the owner's word) and seed 1 (mine: vm-00144's life run again and twice as long). Every checkpoint 10,000 ticks apart is scored on the exam's new discs; a stretch is six checkpoints (60,000 ticks); a "tick" of a dream is a tick of the world not slowed. An independent reader read the first report, which had the seed-2 life only; what they found is worked in and named where it stands. A second independent reader then read the seed-1 parts (section 6 and what is said of seed 1 here and in the conclusions); what they found is worked in, named where it stands and listed at the end of this section.

| OD4Mxx_s2: seed 2 by stretches of 60,000 ticks: the mean of six checkpoints (the exam) | 10,000 to 60,000 | 70,000 to 120,000 | 130,000 to 180,000 | 190,000 to 240,000 | 250,000 to 300,000 | 310,000 to 360,000 | 370,000 to 420,000 | 430,000 to 480,000 |
|---|---|---|---|---|---|---|---|---|
| The food held at dreamed tick 8, every disc | .045 | .112 | .170 | .178 | .190 | .217 | .217 | .228 |
| The food: dreamed ticks held from the first on (the finer count) | 2.36 | 3.38 | 4.01 | 4.24 | 4.25 | 4.60 | 4.63 | 4.72 |
| The poison held at dreamed tick 8, every disc | .027 | .024 | .047 | .087 | .103 | .125 | .163 | .182 |
| One tick of the world not slowed ahead: skill against copy | .084 | .113 | .119 | .119 | .103 | .121 | .123 | .129 |

| OD4Mxx_s1: seed 1 by stretches of 60,000 ticks: the mean of six checkpoints (the exam) | 10,000 to 60,000 | 70,000 to 120,000 | 130,000 to 180,000 | 190,000 to 240,000 | 250,000 to 300,000 | 310,000 to 360,000 | 370,000 to 420,000 | 430,000 to 480,000 |
|---|---|---|---|---|---|---|---|---|
| The food held at dreamed tick 8, every disc | .046 | .223 | .296 | .373 | .386 | .416 | .374 | .411 |
| The food: dreamed ticks held from the first on (the finer count) | 2.56 | 4.95 | 5.89 | 6.75 | 6.83 | 7.11 | 6.81 | 7.14 |
| The poison held at dreamed tick 8, every disc | .024 | .051 | .137 | .222 | .278 | .316 | .352 | .349 |
| One tick of the world not slowed ahead: skill against copy | .241 | .408 | .442 | .444 | .439 | .436 | .421 | .412 |

| OD4Mxx_s2: seed 2, the exam's food in three groups by the radius of the disc, by stretches of 60,000 ticks (added after the independent reading; the life's own food discs are 8.8 and 8.9 px) | 10,000 to 60,000 | 70,000 to 120,000 | 130,000 to 180,000 | 190,000 to 240,000 | 250,000 to 300,000 | 310,000 to 360,000 | 370,000 to 420,000 | 430,000 to 480,000 |
|---|---|---|---|---|---|---|---|---|
| The 14 discs under 9 px: the finer count of the ticks held | 2.46 | 3.92 | 4.84 | 5.28 | 5.46 | 6.08 | 6.19 | 6.46 |
| The 8 discs of 9.08 to 9.53 px: the finer count of the ticks held | 2.34 | 3.64 | 4.61 | 4.76 | 4.74 | 5.04 | 5.10 | 5.18 |
| The 10 discs of 9.84 px and more: the finer count of the ticks held | 2.24 | 2.43 | 2.39 | 2.35 | 2.18 | 2.18 | 2.05 | 1.93 |

A ruler through the last two frames holds the food at dreamed tick 8 in .590 of the cases; a frame held still in .008. vm-00143's CNN with 16 frames, seed 1, has .545 (8.28 ticks) at 190,000 to 240,000 ticks, and vm-00144's seed-1 life had .347 (6.41 ticks).

- **The owner's question, over both seeds:** on neither did the last 120,000 ticks add more than a few hundredths to the share of new food discs held at dreamed tick 8, and both lives are far under the CNN's .545. Seed 1: .401, then .393 by the quarters of its second half (−.008 ± .015; .010 ± .017 and −.009 ± .014 on two exams of other discs): "a plateau", by the plan's words, at .39 and 7.0 ticks. Seed 2: .203, then .223 (.019 ± .010): "not settled", by the plan's rule; its finer count of the ticks held still rises slowly (4.43, then 4.67: 0.25 ± 0.10). The two steps at dreamed tick 8 cannot be told apart (they differ by .028 ± .018).
- **Each life's level on this exam is a mean over the sizes of the discs, and what a life goes on learning is the sizes near its own two.** Seed 2 (own food discs 8.8 and 8.9 px) holds the exam's discs under 9 px for 6.3 ticks over its last quarter and those a pixel and more larger for about 2. Seed 1 (own 9.5 and 10.9 px) holds the discs of 9 px or more for 7.7 ticks and the smaller for 6.0, and what its second 240,000 ticks added is on the first only.
- **Beside the CNN (seed 1): about two thirds of the transformer's distance lies on the food discs smaller than its own, and the distance is smaller than the project's reader says.** The CNN with 16 frames holds a small new disc by repainting it to about its own size, which that reader forgives (found by the second reader). Read by the centre of what is painted, the CNN's lead is 1.07 ± 0.33 ticks where the project's reader has 1.39, and .101 ± .036 at dreamed tick 8 where it has .162; on an exam of small discs it is about half at dreamed tick 8. At equal ticks the CNN was two ticks ahead on every size.
- **The poison is far from a ruler's level on both seeds** (held at dreamed tick 8 in .349 and .182 of the cases at the end; a ruler .705): still rising on seed 2, and on seed 1 still learning through the second half with no rise read at its end.

**The seed-2 life (the owner's word).** As this block stood when it was read; where it says "seed 1", vm-00144's life of 240,000 ticks is meant.

- **Over the exam as a whole the food's dream improves only slowly by 480,000 ticks, and by the plan's rule the verdict is "not settled".** The last quarter is ahead of the one before by .019 ± .010 at dreamed tick 8 (.203, then .223): 1.97 standard errors, where the reading set beforehand asks for more than two. On two exams of other discs the same step is .021 ± .008 and .004 ± .009; the exams disagree, which the plan calls "not settled". A line through the last quarter's 24 checkpoints rises by .029 ± .013 for 100,000 ticks, which passes the plan's line for "still rising at its end" (2.16 standard errors) and not without one low checkpoint. Over the second half the food rises by about .01 to .02 for 100,000 ticks, most of it before 310,000 ticks; from there on no rise can be read (.217, .217 and .228 by stretches of 60,000 ticks).
- **vm-00144's verdict does not repeat on seed 2 by its own number:** from 130,000 to 180,000 ticks to 190,000 to 240,000 the food at dreamed tick 8 goes from .170 to .178 (.008 ± .011). The second 240,000 ticks still added .049 ± .009, a little over a quarter of what the first had reached.
- **A finer count of the ticks held does pass the plan's lines** on the working exam (4.24 ticks at 190,000 to 240,000, 4.72 at the end; the last quarter less the one before 0.25 ± 0.10), and on one of the two spare exams.
- **That mean is of three things** (the second table; the third group was set apart by the independent reader). The exam's 14 food discs under 9 px, seed 2's own size and up to .7 px smaller, are held for 6.46 ticks at the end and were still being learned (1.17 ± 0.17 ticks more in the second 240,000 ticks; "still rising at its end" by the plan's reading of the finer count). Its 8 discs up to .6 px larger than seed 2's own are held for 5.18 ticks and were still being learned more slowly (0.42 ± 0.14). Its 10 discs a pixel and more larger are held for 1.93 ticks and got worse on the working exam through the life (−0.42 ± 0.09; held at the first dreamed tick in .96 of the cases early in the life and in .73 at its end); the two spare exams do not show that fall.
- **A life holds the new food discs near its own sizes and loses the others, on both sides.** Seed 2's own two are 8.8 and 8.9 px. By the plan's reading "sizes the life has not seen are the matter", not small discs: over the last quarter the exam's discs of 9 px or more are behind by 2.93 ± 0.14 ticks, at every checkpoint and on all three exams; seed 1, whose own are 9.5 and 10.9 px, has the other sign (0.71 ± 0.10). On exams of one food size each (the independent reader's ladder, dreamed again here; one checkpoint a life) the loss is on both sides: seed 2 holds a new disc of 8.8 px for 5.56 of the first 8 dreamed ticks, one of 7.8 px for 4.89 and one of 6.8 px for 2.59, one of 9.8 px for 2.68 and one of 10.8 px for 1.40 (a ruler 5.6 to 6.6). The exam's smallest food disc is only .7 px under seed 2's own, so on the exam only the larger side shows; from it I had first written "larger than its own, not every size it has not seen", which was wrong.
- **Two exams of chosen sizes, predicted before they were scored, say the same:** on an exam of small discs seed 2 holds the food at dreamed tick 8 in .352 of the cases, on one of large discs in .116 (I had written .28 or more and .18 or less); seed 1 is ahead on the large one by .043 ± .018.
- **A life paints a new food disc at the size of its own, and a disc it shrinks stands still meanwhile** (the painted size predicted beforehand; the standing still found by the reader). By dreamed tick 8 seed 2 paints every food disc at 8.8 to 8.9 px whatever its true size; seed 1 paints toward its own two sizes. On their course the exam's discs of 10.5 px and more have gone .17 of their true way by dreamed tick 4 in seed 2's dream and those of 9.84 to 10.5 px .43, where the discs near its own size go .88 to .89 and every size in seed 1's dream .88 or more.
- **It is not the transformer's and not the slowed world's** (files at hand; found by the reader). In the world not slowed every model that lived on seed 2 loses the same ten discs (the CNN that sees holds the exam's food for 10.4 and 10.2 ticks in the two nearer groups and for 5.2 in the far one), and none does on seed 1. Over vm-00120's twelve seeds a life's food on the exam goes with the gap between its own two food sizes by a rank correlation of .91.
- **The sizes are not all of seed 2's distance from seed 1:** at 190,000 to 240,000 ticks it holds the discs like its own for 5.28 ticks where seed 1 holds the discs like its own for 6.84, and the poison for 3.90 ticks against 5.08.
- **The exam's next frame is poor on seed 2** (skill .13 where seed 1 has .42), and it too is a mean: .270 at the end and still improving in the exam's 6 worlds whose food discs are near its own size, about .05 through the whole life in the 10 worlds with a disc a pixel and more larger. On the exam of large discs it is worse than copying the last frame (−.104).
- **The poison is still learning at 480,000 ticks** by every reading and on every exam: at dreamed tick 8 in .087 of the cases at 190,000 to 240,000 ticks and .182 at the end (a ruler .705).
- **What the life lives in:** its own next tick still improves at the end (skill .613, then .662). The dream of its own two food discs gained between 240,000 and 360,000 ticks and not after (4.80, 5.34, 6.57 and 6.59 ticks at 120,000, 240,000, 360,000 and 480,000 ticks; the last step 0.02 ± 0.37 over its 64 starts); its own poison still gained in the last step.
- **No sign that the two seeds swing together** (a correlation of −.51 between the checkpoints' distances from their lines for seed 2 and vm-00144's seed-1 life, which one shuffled order in ten reaches; +.24 and +.20 with the seed-1 life of 480,000 ticks).
- **My expectations for seed 2:** seed 2 weaker than seed 1, and weaker than I wrote (.178 at 190,000 to 240,000 ticks, where I had .18 to .30); that vm-00144's verdict would repeat on it (two chances in three), wrong by the number named; "sizes the life has not seen", which I had given one chance in four.
- **The cost:** 7.05 hours for 480,000 ticks alone on the RTX 4090 (18.9 ticks a second).

**The seed-1 life (mine; section 6):**

- **"A plateau", by the plan's words.** The exam's food is held at dreamed tick 8 in .373 of the cases at 190,000 to 240,000 ticks, then in .386, .416, .374 and .411; the last quarter less the one before is −.008 ± .015 (B), and a line through the last quarter rises by .006 ± .024 for 100,000 ticks (C). The level, the last quarter's mean, is .393 (6.97 ticks by the finer count, in both quarters of the second half). On two exams of other discs the step is .010 ± .017 and −.009 ± .014.
- **vm-00144's "still learning at 240,000 ticks" repeats in this second run of its seed** (A: .076 ± .017), **and the second 240,000 ticks added about .03 to .04 over the whole exam** (E: .039 ± .018, about two standard errors with a low checkpoint in its earlier six; .027 ± .014 without it; disc by disc .039 ± .013). When, the stretches do not say. By size it is the discs of 9 px or more, between the second quarter and the third (1.06 ± 0.17 ticks; the smaller discs 0.13 ± 0.21).
- **How firm:** a step the size of seed 2's (.019) lies 1.8 of B's standard errors above what seed 1 showed, just inside two, so the two seeds' words differ and their numbers cannot be told apart. Neighbouring checkpoints go against each other (−.41), so the standard errors are not too small by that count. The three exams share the life's checkpoints (a checkpoint low on one exam is low on the others: correlations of .77 to .91), so the spare exams guard against the working exam's discs and add no checkpoints.
- **What the second 240,000 ticks added is on the sizes near the life's own** (9.5 and 10.9 px). The exam's 18 food discs of 9 px or more gained 0.87 ± 0.18 ticks (7.02, then 7.89; 17 of the 18 discs), its 14 discs under 9 px nothing (6.40, then 6.17: −0.23 ± 0.29). Over the last quarter the larger are ahead by 1.71 ± 0.16 ticks, and by 1.67 and 1.66 on the two spare exams.
- **Two exams of chosen sizes say the same, the earlier six checkpoints predicted** (with the later six and the other run's at the same ticks known): on an exam of large discs the second 240,000 ticks added 0.97 ± 0.12 ticks, on one of small discs nothing (−0.29 ± 0.30).
- **On exams of one size each nothing can be read between the two ages.** One checkpoint an age gave half a tick more at 8.8 px and 0.84 fewer at 11.8 px, which I had written here; six checkpoints an age (the second reader's dreams) give 0.06 ± 0.12 and −0.05 ± 0.16.
- **Beside the CNN, by size.** By the project's reader vm-00143's CNN with 16 frames holds the sizes nearly alike (8.08 ticks on the discs under 9 px, 8.56 on the others), and over its last quarter the transformer is 2.07 ± 0.34 ticks behind it on the smaller discs and 0.84 ± 0.34 on the larger: two thirds of its distance (1.38 ticks) lies on the 14 smaller discs. Three things stand beside that (the second reader's): if the transformer held the smaller discs as it holds the larger, two fifths of the distance would go (a third at dreamed tick 8); at equal ticks (130,000 to 240,000) the CNN was two ticks ahead on every size (2.12 ± 0.35 and 1.96 ± 0.36); and the CNN repaints a small new disc to about its own size (1.55 px larger by dreamed tick 8; the transformer 1.09), which the project's reader forgives.
- **Read by the centre of what is painted,** the CNN holds the smaller discs for 6.94 ticks and the larger for 8.21, and its lead over the transformer is 1.07 ± 0.33 ticks (1.71 ± 0.36 on the smaller discs, 0.58 ± 0.34 on the larger) and .101 ± .036 at dreamed tick 8, where the project's reader has 1.39 and .162 on the same dreams; on an exam of small discs it is about half at dreamed tick 8 (.119 ± .051 against .231 ± .045). About two thirds of the distance still lies on the smaller discs (.70). What the transformer gained after 240,000 ticks reads the same by that rule (0.91 ± 0.18 ticks on the discs of 9 px or more, −0.36 ± 0.26 on the smaller).
- **What it paints.** At 480,000 ticks the life paints a new disc in the range of its own two at its size (10.17 px where the discs are 10.14) and grows a smaller one to about its smaller own (8.42 px to 9.48 by dreamed tick 8). It starts on the small ones sooner late in its life (painted .238 px too large at the first dreamed tick at 190,000 to 240,000 ticks, .324 at the end: .087 ± .011). That it "keeps the size by 480,000 ticks" where it did not at 240,000, as I had written, cannot be read: the other run of this seed at 240,000 ticks paints as this one does at 480,000.
- **The exam's next frame gets worse through the second half** (skill .444 at 190,000 to 240,000 ticks, .412 at the end; B −.021 ± .003, and on both spare exams), **while the life's own next tick still improves** (.603, then .661). About half of the added error lies at the edge of the food discs smaller than the life's own (18.9 grey levels a pixel at 190,000 to 240,000 ticks, 22.8 at the end: 4.0 ± 0.4, by stretches of six checkpoints), where the dream paints disc on background; .43 of it lies further than 2 px from every disc. vm-00144's run of this seed stood at 190,000 to 240,000 ticks about where this run ends (21.2; skill .421).
- **The poison was still learning through the second half, with no rise read at its end** (.222 at 190,000 to 240,000 ticks, then .278, .316, .352 and .349; B .053 ± .010, and .042 and .041 on the spare exams).
- **What the life lives in:** the dream of its own two food discs gained up to 360,000 ticks (5.45, 7.26, 8.19 and 8.24 ticks at 120,000, 240,000, 360,000 and 480,000 ticks); of the last 120,000 nothing can be read (0.05 ± 0.43 ticks over its 64 starts; .062 ± .050 at dreamed tick 8). At 480,000 ticks it is level with a ruler through the last two frames at dreamed tick 8 (.570 against .539; 128 cases) and behind it from dreamed tick 10 on (.359 against .461; 8.24 ticks held against 9.01); on the cases that keep their course it holds .818 where the ruler holds all.
- **Two runs of seed 1** (this life's first 240,000 ticks and vm-00144's) differ by up to .032 in the food held at dreamed tick 8 by stretches of 60,000 ticks, and by .121 at one checkpoint. The new run does not share the swing of the three earlier lives of its seed (a mean correlation of −.16 with them, against their .45 among themselves); whether two runs swing together, twelve checkpoints cannot say (+.15, with an interval from −.46 to +.67).
- **My expectations for seed 1:** that it would still be learning in its second half (three chances in four), wrong; its end (.38 to .46 at dreamed tick 8, 6.6 to 7.4 ticks, not the CNN's level), right (.411 and 7.14); that the two runs would agree to within .03 on each stretch (two chances in three), on three of the four (.032 on the second); that they would swing together (two chances in three), not shown.
- **The cost:** 17.63 hours for 480,000 ticks on the RTX 3090, beside the scoring.


- **An independent reader** found the measurement and the plan's readings applied as written, and found my account of the sizes wrong in one place ("larger than its own, not every size it has not seen") and too coarse in another (the larger discs "have not moved"), my rate for the food's rise too high, and a dozen smaller things; they added the ladder of sizes, the third group, the standing still, the other models and seeds, and the 24th checkpoint. Everything was counted again here and the report rewritten; the rewritten report was not read again.
- **A second independent reader** read the seed-1 parts and found every number they recounted right, the plan's readings applied as written and "a plateau" a fair word for seed 1. They found too strong or wrong: the comparison with the CNN by size (the CNN "holds every size alike" by repainting a small disc, which the project's reader forgives); "two thirds of the distance" made the ground for a world with more sizes; readings taken from one checkpoint an age (the ladder at 8.8 and 11.8 px, the painted size); "more ticks do not move it" and "a plateau on both seeds", where seed 2's finer count and poison still rise; the own world "as often as a ruler" and "not after 360,000 ticks"; "a tenth more, before 360,000 ticks"; "the two runs do not swing together"; and smaller things. They added dreams at every checkpoint, the reading by the centre of what is painted, and the CNN at equal ticks. Everything was counted again here and rewritten; the rewritten parts were not read again.

## What was run

No new code. The one watching transformer (`configs/W1_discs.json`: 8 layers, width 128, every 8 px patch of the 64 x 64 frame a token, 2,167,202 parameters with its window of 16 ticks), the disc world slowed 4 times (`--set env.slow=4`: the food moves .375 px a tick and the poison .19), 480,000 ticks, `online.pred_score = 1`, a checkpoint every 5,000 ticks (`online.save_every = 5000`; a checkpoint is written from the weights and changes nothing in the life). It is vm-00144's OD4Mx but for the seed, the length and the checkpoints kept.

| Life | Seed | The life's own food discs | Card | Whose |
|---|---|---|---|---|
| OD4Mxx_s2 | 2 | 8.8 and 8.9 px | the RTX 4090, alone | the owner's word |
| OD4Mxx_s1 | 1 | 9.5 and 10.9 px | the RTX 3090 | mine |

- **Why the second life (mine).** It is the option I named in the proposal. It costs the RTX 4090 nothing. Its first 240,000 ticks are a second run of vm-00144's OD4Mx, and its second 240,000 say whether seed 1's gain went on.
- **The two seeds' own discs** were counted before the lives (the plan): the exam's food discs are 8.0 to 10.9 px, 14 of its 32 under 9 px and 18 of 9 px or more. Seed 2's own two are both small and nearly one size; seed 1's are both large and 1.3 px apart. So on seed 2 "smaller discs" and "sizes the life has not seen" part: the exam's smaller discs are about its own size, and the larger ones are sizes it has not seen.

**Scored** as in vm-00144: every checkpoint 10,000 ticks apart (48 a life) on the exam of the world slowed 4 times (its working set: 16 worlds of new discs, 256 starts), the sharp dream, 16 dreamed ticks. The exam reads the slowed world at every 4th world tick, so **a dreamed tick is a tick of the world not slowed**. Then, as the plan set: each life's own world (64 starts) dreamed by its checkpoints at 120,000, 240,000, 360,000 and 480,000 ticks; the seed-2 life's 24 checkpoints of its second half on the two spare exams of vm-00144 (seeds 3001 and 3002); the checkpoints between those of the last quarter, 5,000 ticks apart. The seed-2 life's exam scores were made on the RTX 3090 while that life ran (so that the RTX 4090 ran it alone), everything after on the RTX 4090. Added by me after the lives, for the seed-1 life as for seed 2's: its second half on the same two spare exams (the plan set that for the seed-2 life only; scored on both cards), the two exams of chosen sizes at its last six checkpoints and, with a prediction written before (`exp_00145/sizes_prediction_s1.md`), at its six from 190,000 to 240,000 ticks, the painted sizes and the ladder of sizes at 240,000 and at 480,000 ticks, and two counts of where its next frame is wrong (section 6).

**The numbers.**

- *Held at dreamed tick 8:* the share of the discs of a kind within 2 px of their true place at that tick. The first number of the verdict.
- *The finer count of the ticks held:* the mean number of dreamed ticks a disc is held from the first on (a case ends at its first miss). It stands in for the whole ticks held, which are 3 or 4 at nearly every checkpoint here and are reported without a standard error.
- *On its course:* the share of the true way gone (1 keeps the speed) and the heading's error, as in vm-00144.
- *Next frame, skill against copy:* 1 less the squared error for the next tick of the world not slowed over that of copying the last frame.
- *The life's own next tick* (from its log): the same skill for the picture the life makes of its next tick, one tick of the slowed world ahead, each patch predicted with the real patches before it in the same frame (vm-00144).

**The readings, set in the task plan before any life.** A life's 48 checkpoints are cut into eight stretches of six (60,000 ticks) and four quarters of 12. A standard error is the spread of a stretch's checkpoints.

- **A. vm-00144's verdict repeats:** the stretch from 190,000 to 240,000 ticks is better than the one from 130,000 to 180,000 by more than two standard errors.
- **B. Still learning in its second half:** the last quarter (370,000 to 480,000 ticks) is better than the one before it (250,000 to 360,000) by more than two standard errors.
- **C. Still rising at its end:** a straight line through the last quarter's checkpoints 5,000 ticks apart rises by more than two of its own standard errors.
- **The words:** "still rising at its end" (C holds); "still learning, no rise read at its end" (B holds, C does not); "a plateau" (neither; the level is the last quarter's mean); "getting worse".
- **E. What the second 240,000 ticks added:** the stretch from 430,000 to 480,000 ticks less the one from 190,000 to 240,000.
- **The verdict** is on the exam's food held at dreamed tick 8 for the seed-2 life; B is read on the two spare exams as well, and if the exams disagree on B the verdict is "not settled".
- **By the size of the disc, on seed 2:** over its last quarter, the exam's food discs of 9 px or more less those under 9 px at the same checkpoints. Above zero by more than two standard errors: "small discs are the matter". Below zero by as much: "sizes the life has not seen are the matter". Otherwise neither.

**The last quarter's 24 checkpoints.** The plan speaks of the last quarter's "24 checkpoints 5,000 ticks apart" and of "12 between": the checkpoints after 360,000 ticks, from 365,000 to 480,000. My first report read 23 of them, from 370,000 ticks on, and called the plan's count a miscount; the independent reader pointed out that the 24th is the checkpoint at 365,000 ticks. It was scored after the reading, and the 24 are read.

The readings and my expectations were written into the task plan before the lives started (a copy with its time on disk: `exp_00145/plan_before_lives.md`, 07:17:18; the lives started at 07:17:22). What was added after the lives is marked as such where it stands.

## Results

A number in the text is a mean over the checkpoints named; "±" is a standard error from the spread of those checkpoints, taken as independent inside one life, unless another sample is named. Sections 1 to 5 are the seed-2 life (the owner's word), as they stood when the independent reader had read them and their findings were worked in; where those sections say "seed 1" they mean vm-00144's life of 240,000 ticks. The seed-1 life of 480,000 ticks (mine) is section 6, written after it ended; its rows in the tables of section 5 and its line in the first two pictures came with it.

### 1. The seed-2 life on the exam, by its ticks

![The lives by their ticks on the exam](images/learning.png)

*The exam's new discs by the ticks of the life. Orange: the seed-2 life of 480,000 ticks (a dot a checkpoint, the line the mean of six). Blue: the seed-1 life of 480,000 ticks (section 6). Green: vm-00144's seed-1 life of 240,000 ticks. Dark: vm-00143's CNN with 16 frames, seed 1. Dashed: a ruler through the last two frames.*

| OD4Mxx_s2: seed 2 by stretches of 60,000 ticks: the mean of six checkpoints (the exam) | 10,000 to 60,000 | 70,000 to 120,000 | 130,000 to 180,000 | 190,000 to 240,000 | 250,000 to 300,000 | 310,000 to 360,000 | 370,000 to 420,000 | 430,000 to 480,000 |
|---|---|---|---|---|---|---|---|---|
| The food held at dreamed tick 8, every disc | .045 | .112 | .170 | .178 | .190 | .217 | .217 | .228 |
| The food: dreamed ticks held from the first on (the finer count) | 2.36 | 3.38 | 4.01 | 4.24 | 4.25 | 4.60 | 4.63 | 4.72 |
| The food held in most dreams for, whole ticks | 1.83 | 3.00 | 3.17 | 3.33 | 3.50 | 4.00 | 3.83 | 4.00 |
| The food on its course: share of the true way gone | .423 | .677 | .757 | .823 | .816 | .823 | .828 | .843 |
| The food on its course: off its heading by, px a tick (rms; less is better) | .475 | .543 | .532 | .543 | .553 | .531 | .505 | .515 |
| The food on its course: its heading off by, degrees (rms; less is better) | 46.6 | 34.4 | 31.1 | 28.3 | 29.7 | 28.6 | 28.0 | 27.2 |
| The poison held at dreamed tick 8, every disc | .027 | .024 | .047 | .087 | .103 | .125 | .163 | .182 |
| The poison: dreamed ticks held from the first on (the finer count) | 2.86 | 3.14 | 3.55 | 3.90 | 4.12 | 4.28 | 4.53 | 4.72 |
| The poison held in most dreams for, whole ticks | 2.83 | 3.00 | 3.00 | 3.67 | 4.00 | 4.00 | 4.00 | 4.17 |
| The poison on its course: share of the true way gone | .122 | .192 | .272 | .358 | .404 | .427 | .477 | .517 |
| The poison on its course: its heading off by, degrees (rms; less is better) | 75.9 | 64.9 | 61.3 | 56.6 | 56.4 | 54.2 | 52.6 | 50.9 |
| One tick of the world not slowed ahead: skill against copy | .084 | .113 | .119 | .119 | .103 | .121 | .123 | .129 |

| OD4Mxx_s2: seed 2, the whole ticks held at each checkpoint, by stretch (reported, not read with a standard error) | 10,000 to 60,000 | 70,000 to 120,000 | 130,000 to 180,000 | 190,000 to 240,000 | 250,000 to 300,000 | 310,000 to 360,000 | 370,000 to 420,000 | 430,000 to 480,000 |
|---|---|---|---|---|---|---|---|---|
| The food held in most dreams for, whole ticks | 1, 2, 2, 2, 2, 2 | 3, 3, 3, 3, 3, 3 | 3, 3, 3, 3, 3, 4 | 3, 4, 4, 3, 3, 3 | 4, 3, 4, 3, 3, 4 | 4, 4, 4, 4, 4, 4 | 3, 4, 4, 4, 4, 4 | 4, 4, 4, 4, 4, 4 |
| The poison held in most dreams for, whole ticks | 2, 3, 3, 3, 3, 3 | 3, 3, 3, 3, 3, 3 | 3, 3, 3, 3, 3, 3 | 3, 3, 4, 4, 4, 4 | 4, 4, 4, 4, 4, 4 | 4, 4, 4, 4, 4, 4 | 4, 4, 4, 4, 4, 4 | 4, 4, 4, 4, 5, 4 |

| OD4Mxx_s2: seed 2 by the readings set before any life (the exam; a difference or a slope ± its standard error) | A: 190,000 to 240,000 ticks less 130,000 to 180,000 | A holds (better by more than two standard errors) | B: the last quarter (370,000 to 480,000) less the one before (250,000 to 360,000) | B holds | C: the slope for 100,000 ticks of a line through the last quarter's 24 checkpoints 5,000 ticks apart | the same through its 12 checkpoints 10,000 apart | the reading | E: 430,000 to 480,000 ticks less 190,000 to 240,000 |
|---|---|---|---|---|---|---|---|---|
| The food held at dreamed tick 8, every disc | .008 ± .011 | no | .019 ± .010 | no | .029 ± .013 | .024 ± .016 | still rising at its end | .049 ± .009 |
| The food: dreamed ticks held from the first on (the finer count) | 0.22 ± 0.09 | yes | 0.25 ± 0.10 | yes | 0.28 ± 0.11 | 0.27 ± 0.16 | still rising at its end | 0.49 ± 0.09 |
| The food on its course: share of the true way gone | .066 ± .016 | yes | .016 ± .008 | yes | .021 ± .011 | .021 ± .013 | still learning, no rise read at its end | .020 ± .007 |
| The food on its course: off its heading by, px a tick (rms; less is better) | .010 ± .011 | no | −.032 ± .009 | yes | −.003 ± .013 | −.014 ± .021 | still learning, no rise read at its end | −.028 ± .011 |
| The food on its course: its heading off by, degrees (rms; less is better) | −2.8 ± 1.0 | yes | −1.6 ± 0.7 | yes | −1.2 ± 1.2 | −1.9 ± 1.5 | still learning, no rise read at its end | −1.1 ± 0.9 |
| The poison held at dreamed tick 8, every disc | .039 ± .008 | yes | .059 ± .007 | yes | .042 ± .009 | .032 ± .013 | still rising at its end | .095 ± .010 |
| The poison: dreamed ticks held from the first on (the finer count) | 0.35 ± 0.08 | yes | 0.43 ± 0.07 | yes | 0.33 ± 0.08 | 0.28 ± 0.13 | still rising at its end | 0.82 ± 0.09 |
| The poison on its course: share of the true way gone | .086 ± .020 | yes | .082 ± .011 | yes | .078 ± .012 | .060 ± .016 | still rising at its end | .159 ± .013 |
| The poison on its course: its heading off by, degrees (rms; less is better) | −4.7 ± 1.1 | yes | −3.5 ± 1.0 | yes | −4.5 ± 1.4 | −2.7 ± 1.7 | still rising at its end | −5.7 ± 1.0 |
| One tick of the world not slowed ahead: skill against copy | .000 ± .007 | no | .014 ± .005 | yes | .012 ± .007 | .009 ± .011 | still learning, no rise read at its end | .011 ± .008 |

| OD4Mxx_s2: seed 2 by quarters of its life, and the first stretch of 60,000 ticks whose mean is within two standard errors of the last quarter's (the exam) | 10,000 to 120,000 ticks | 130,000 to 240,000 ticks | 250,000 to 360,000 ticks | 370,000 to 480,000 ticks | within two standard errors of the last quarter from tick |
|---|---|---|---|---|---|
| The food held at dreamed tick 8, every disc | .079 | .174 | .203 | .223 | 300,001 |
| The food: dreamed ticks held from the first on (the finer count) | 2.87 | 4.12 | 4.43 | 4.67 | 300,001 |
| The poison held at dreamed tick 8, every disc | .025 | .067 | .114 | .173 | 360,001 |
| The poison: dreamed ticks held from the first on (the finer count) | 3.00 | 3.73 | 4.20 | 4.63 | 360,001 |

- **The food held at dreamed tick 8, the first number of the verdict.** By stretches of 60,000 ticks: .045, .112, .170, .178, .190, .217, .217, .228.
  - **A does not hold:** the stretch from 190,000 to 240,000 ticks less the one before is .008 ± .011. vm-00144's verdict for seed 1 ("still learning" at 240,000 ticks, by this number) does not repeat on seed 2.
  - **B misses the plan's line by a hair:** the last quarter less the one before is .019 ± .010 (.203, then .223): 1.97 standard errors, where the plan asks for more than two.
  - **C holds:** a line through the last quarter's 24 checkpoints rises by .029 ± .013 for 100,000 ticks, 2.16 standard errors (through the 12 that are 10,000 apart: .024 ± .016). It rests on one checkpoint (section 2).
  - **E:** the last stretch less the one from 190,000 to 240,000 ticks is .049 ± .009. The second 240,000 ticks added a little over a quarter of what the first had reached (.178).
  - **The reading by the plan's words:** the working exam reads "still rising at its end" (C holds), on one low checkpoint. The verdict takes the spare exams too, and is "not settled" (section 2).
- **The finer count of the ticks held** says more than the share at one tick: 2.36, 3.38, 4.01, 4.24, 4.25, 4.60, 4.63, 4.72 ticks. A holds (0.22 ± 0.09), B holds (0.25 ± 0.10), and C holds (0.28 ± 0.11 ticks for 100,000 ticks): "still rising at its end"; E is 0.49 ± 0.09 ticks.
- **The whole ticks held** are 3 or 4 at every checkpoint from 70,000 ticks on, and 4 at 17 of the last 18.
- **On its course** the food keeps .82 to .84 of its true way from 190,000 ticks on (E .020 ± .007) and its heading improves a little in the second half (off by .543 px a tick at 190,000 to 240,000 ticks, .515 at the end: −.028 ± .011).
- **The poison is still improving by every reading:** held at dreamed tick 8 in .027, .024, .047, .087, .103, .125, .163, .182 of the cases; A (.039 ± .008) and B (.059 ± .007) hold; C holds too (.042 ± .009 for 100,000 ticks, more than four standard errors): "still rising at its end". For its first 120,000 ticks it stays near the floor of a frame held still (.018).
- **The next frame of the exam's discs is poor:** skill against copy .103 to .129 by stretch from 70,000 ticks on (.119 at 190,000 to 240,000 ticks, .129 at the end; B holds by the letter, .014 ± .005). vm-00144's seed-1 life has .42 on the same exam. That number too is a mean of two things (section 3): in the exam's worlds whose food discs are near the life's own sizes the next frame is still improving, in the others it is near copying the last frame throughout.

### 2. How firm the reading of the food is

**B on exams of other discs** (the plan: "if the exams disagree on B, the verdict is 'not settled'"). The 24 checkpoints of the second half, scored again on the two spare exams of vm-00144 by the project's scoring:

| OD4Mxx_s2 on exams of other discs, its second half (the project's own scoring; the spare seeds are neither the working set nor the final set) | the food held at dreamed tick 8: the quarter from 250,000 to 360,000 ticks, then the last | the food held at dreamed tick 8: B, the last quarter less the one before ± its standard error | the food held at dreamed tick 8: B holds | the food held at dreamed tick 8: the slope for 100,000 ticks through the last quarter's 12 checkpoints ± its standard error |
|---|---|---|---|---|
| The working exam (seed 1001) | .203, then .223 | .019 ± .010 | no | .024 ± .016 |
| A spare exam (seed 3001) | .179, then .200 | .021 ± .008 | yes | .024 ± .014 |
| A spare exam (seed 3002) | .198, then .202 | .004 ± .009 | no | .027 ± .016 |
| The two spare exams together (the mean of the two at each checkpoint) | .189, then .201 | .012 ± .007 | no | .026 ± .011 |

| OD4Mxx_s2 on exams of other discs, its second half (the project's own scoring; the spare seeds are neither the working set nor the final set) | the food: dreamed ticks held from the first on (the finer count): the quarter from 250,000 to 360,000 ticks, then the last | the food: dreamed ticks held from the first on (the finer count): B, the last quarter less the one before ± its standard error | the food: dreamed ticks held from the first on (the finer count): B holds | the food: dreamed ticks held from the first on (the finer count): the slope for 100,000 ticks through the last quarter's 12 checkpoints ± its standard error |
|---|---|---|---|---|
| The working exam (seed 1001) | 4.43, then 4.67 | 0.25 ± 0.10 | yes | 0.27 ± 0.16 |
| A spare exam (seed 3001) | 3.90, then 4.14 | 0.24 ± 0.07 | yes | 0.26 ± 0.10 |
| A spare exam (seed 3002) | 4.21, then 4.36 | 0.15 ± 0.08 | no | 0.27 ± 0.12 |
| The two spare exams together (the mean of the two at each checkpoint) | 4.06, then 4.25 | 0.19 ± 0.07 | yes | 0.26 ± 0.09 |

| OD4Mxx_s2 on exams of other discs, its second half (the project's own scoring; the spare seeds are neither the working set nor the final set) | the poison held at dreamed tick 8: the quarter from 250,000 to 360,000 ticks, then the last | the poison held at dreamed tick 8: B, the last quarter less the one before ± its standard error | the poison held at dreamed tick 8: B holds | the poison held at dreamed tick 8: the slope for 100,000 ticks through the last quarter's 12 checkpoints ± its standard error |
|---|---|---|---|---|
| The working exam (seed 1001) | .114, then .173 | .059 ± .007 | yes | .032 ± .013 |
| A spare exam (seed 3001) | .111, then .144 | .034 ± .007 | yes | .030 ± .009 |
| A spare exam (seed 3002) | .132, then .180 | .047 ± .008 | yes | .038 ± .012 |
| The two spare exams together (the mean of the two at each checkpoint) | .122, then .162 | .040 ± .007 | yes | .034 ± .008 |

- **The exams disagree on B for the food at dreamed tick 8,** so by the plan's rule the verdict is "not settled": .019 ± .010 on the working exam (1.97 standard errors), .021 ± .008 on the spare exam 3001, where it holds, and .004 ± .009 on the spare exam 3002; on the two spare exams together .012 ± .007.
- **By the finer count of the ticks held** B holds on the working exam (0.25 ± 0.10), on 3001 (0.24 ± 0.07) and on the two spare exams together (0.19 ± 0.07), and misses on 3002 (0.15 ± 0.08).
- **How large the rise is** (rewritten after the independent reading; my first account, "about .02 to .03 for 100,000 ticks", was too high). The last quarter is ahead of the one before by .004 to .021 at shares of .18 to .22; the quarters are 120,000 ticks apart, so that is .003 to .017 for 100,000 ticks. The lines through the last quarter's 12 checkpoints (.024, .024 and .027 for 100,000 ticks, each ± .014 to .016) rest on one checkpoint, as the next table shows. The three exams are the same checkpoints of the same life, so they are not three samples of it.
- **The poison passes B on every exam** (.059 ± .007, .034 ± .007 and .047 ± .008).

**By the exam's worlds** (added after the lives). The checkpoints of a life are one sample; the exam's 16 worlds are another. Over the worlds the last quarter is better than the one before by .019 ± .008 for the food (11 worlds better, 4 worse; drawn again, the middle 95 in a hundred of the difference run from .004 to .035) and by .059 ± .007 for the poison (16 of 16).

| The last quarter less the one before by the exam's 16 worlds (each world: two discs of the kind and 16 starts; the worlds as the sample) | the difference ± its standard error over the 16 worlds | worlds where the last quarter is the better | worlds where it is the worse | the middle 95 in a hundred of the difference when the 16 worlds are drawn again (20,000 draws) |
|---|---|---|---|---|
| OD4Mxx_s2: seed 2: the food held at dreamed tick 8 | .019 ± .008 | 11 | 4 | .004 to .035 |
| OD4Mxx_s2: seed 2: the poison held at dreamed tick 8 | .059 ± .007 | 16 | 0 | .046 to .073 |

**Counted other ways** (added after the independent reading; the reader's counts, made again here):

| The end of the seed-2 life counted other ways: the food held at dreamed tick 8 (added after the independent reading) | B: the last quarter less the one before ± its standard error (the checkpoints) | B in standard errors | B for 100,000 ticks (the quarters are 120,000 ticks apart) | the checkpoint at 370,000 ticks | the quarter's other 11 checkpoints | the slope for 100,000 ticks through the quarter's 12 checkpoints ± | the same without the checkpoint at 370,000 ticks ± | B over the exam's food discs ± (the discs as the sample) | the discs | B over the exam's worlds ± (the worlds as the sample) | the worlds |
|---|---|---|---|---|---|---|---|---|---|---|---|
| The working exam (seed 1001) | .019 ± .010 | 1.97 | .016 | .164 | .228 | .024 ± .016 | −.001 ± .009 | .019 ± .008 | 22 up, 10 down | .019 ± .008 | 11 up, 4 down |
| A spare exam (seed 3001) | .021 ± .008 | 2.55 | .017 | .172 | .202 | .024 ± .014 | .016 ± .015 | .021 ± .009 | 19 up, 12 down | .021 ± .011 | 11 up, 5 down |
| A spare exam (seed 3002) | .004 ± .009 | 0.46 | .003 | .160 | .206 | .027 ± .016 | .013 ± .016 | .004 ± .009 | 18 up, 13 down | .004 ± .008 | 9 up, 6 down |
| The three exams together (their mean at each checkpoint; their discs and worlds pooled) | .015 ± .007 | 2.11 | .012 | .165 | .212 | .025 ± .012 | .009 ± .009 | .015 ± .005 | 59 up, 35 down | .015 ± .005 | 31 up, 15 down |

| The seed-2 life's food held at dreamed tick 8 on the working exam: is there a rise, by a line and by ranks (the checkpoints 10,000 ticks apart; added after the independent reading) | the slope for 100,000 ticks ± its standard error | in standard errors | the rank correlation of a checkpoint's number with its tick | the share of 20,000 shuffled orders with one at least as large |
|---|---|---|---|---|
| The second half: 24 checkpoints from 250,000 ticks | .018 ± .007 | 2.72 | 0.51 | .005 |
| From 310,000 ticks: 18 checkpoints | .009 ± .010 | 0.92 | 0.16 | .257 |
| The last quarter: 12 checkpoints from 370,000 ticks | .024 ± .016 | 1.47 | 0.18 | .291 |

- **One checkpoint carries the lines through the last quarter.** The checkpoint at 370,000 ticks is low on all three exams (.164, .172 and .160, where the quarter's other 11 have .228, .202 and .206), so it goes with that checkpoint's weights and not with one exam's discs. Without it the lines through the quarter's checkpoints 10,000 ticks apart rise by −.001 ± .009, .016 ± .015 and .013 ± .016 for 100,000 ticks.
- **From 310,000 ticks on no rise can be read on the working exam:** .217, .217 and .228 by stretches of 60,000 ticks, a line through those 18 checkpoints .009 ± .010 for 100,000 ticks, and the checkpoints' order goes with their ticks by a rank correlation of .16 (one shuffled order in four has as much). Over the whole second half there is a rise (.018 ± .007 for 100,000 ticks; rank correlation .51, which six shuffled orders in a thousand reach): most of it lies before 310,000 ticks.
- **With the three exams taken together B holds, barely:** the mean of the three at each checkpoint gives .015 ± .007 (2.11 standard errors), their 96 food discs .015 ± .005 (60 up, 35 down) and their 48 worlds .015 ± .005 (33 up, 15 down). The plan's rule reads each exam by itself, and by it the verdict stays "not settled".
- **Are a quarter's checkpoints independent?** Neighbouring checkpoints' distances from a line do not go together (correlations of −.20 to −.04 for the food at dreamed tick 8 over the third quarter, the last and the second half; the reader's count, made again), so taking them as independent is defensible here.

**Inside the last quarter.**

![The second half of the seed-2 life](images/last_quarter.png)

*The second half of a life on the exam: orange squares the seed-2 life, blue circles the seed-1 life (section 6). A filled mark: a checkpoint 10,000 ticks apart; an open one: a checkpoint between, in the last quarter. Thin lines: the means of the two quarters (reading B). Thick line: the straight line through the last quarter's 24 checkpoints (reading C).*

- **The food at dreamed tick 8 passes C, on one checkpoint.** The line through the 24 checkpoints rises by .029 ± .013 for 100,000 ticks: 2.16 standard errors. The checkpoint at 370,000 ticks (.164) is the lowest of the 24, and it is low on the two spare exams as well. Without it the line rises by .018 ± .012 (1.48 standard errors), and leaving out one checkpoint at a time C holds in 20 of the 24 cases (counted after the lives).
- **The finer count passes more firmly** (0.28 ± 0.11 ticks for 100,000 ticks; it holds with any one checkpoint left out but the one at 370,000 ticks).
- **The poison rises inside the last quarter by any count** (.042 ± .009; with any one checkpoint left out).
- So for the food at dreamed tick 8 the two readings that look at the end of the life both sit near the plan's line, B a hair under it and C over it on one low checkpoint.
- **The 24th checkpoint.** My first report read 23 checkpoints, from 370,000 ticks on, and called the plan's 24 a miscount. The quarter is the ticks after 360,000 and holds the checkpoint at 365,000 ticks, as the independent reader pointed out; it was scored after the reading (.213 at dreamed tick 8, the same as the reader's own dream of it gave). On the 23 the line was .029 ± .014 (2.02 standard errors).

**Where it would level off** (a description after the fact, as in vm-00144). Two families of curves with a level, fitted to the 48 checkpoints:

| A curve with a level through a life's 48 checkpoints, in two families (least squares; a description after the fact, not a reading of the plan) | the mean of the last quarter | the rest shrinks by the same share in every tick: the level of the best curve | the levels of the curves of that family that fit nearly as well | that family's best curve misses a checkpoint by (rms) | the rest shrinks ever more slowly (a power of the ticks): the level of the best curve | the levels of the curves of that family that fit nearly as well | that family's best curve misses a checkpoint by (rms) |
|---|---|---|---|---|---|---|---|
| OD4Mxx_s2: the food held at dreamed tick 8 | .223 | .231 | .219 to .248 | .0187 | none | .790 to no upper end | .0201 |
| OD4Mxx_s2: the food: dreamed ticks held from the first on (the finer count) | 4.67 | 4.68 | 4.59 to 4.78 | .190 | 15.96 | 8.34 to no upper end | .181 |
| OD4Mxx_s2: the poison held at dreamed tick 8 | .173 | none | .853 to no upper end | .0148 | none | .720 to no upper end | .0330 |
| OD4Mxx_s2, the exam's food discs under 9 px: held at dreamed tick 8 | .324 | .365 | .331 to .436 | .0360 | none | 1.331 to no upper end | .0408 |
| OD4Mxx_s2, the exam's food discs under 9 px: the finer count of the ticks held | 6.32 | 6.60 | 6.33 to 6.99 | .327 | none | 28.27 to no upper end | .333 |
| OD4Mxx_s2, the exam's food discs of 9 px or more: held at dreamed tick 8 | .144 | .140 | .137 to .144 | .0133 | .243 | .179 to .998 | .0146 |
| OD4Mxx_s2, the exam's food discs of 9 px or more: the finer count of the ticks held | 3.39 | 3.41 | 3.38 to 3.44 | .146 | 3.81 | 3.59 to 4.25 | .158 |

- For the food on the whole exam the two families fit alike (the best curve of each misses a checkpoint by .019 and .020 at dreamed tick 8), and they disagree: one puts the level at .231 (.219 to .248), where the life is, the other has none in reach. The checkpoints do not choose.
- The two size groups of section 3 differ: for the exam's food discs of 9 px or more both families give a level near where the life is (the finer count 3.41 and 3.81 ticks; it stands at 3.39); that group is two groups moving opposite ways, section 3), and for the discs under 9 px one family gives a level a little above it (6.60 ticks, 6.33 to 6.99; it stands at 6.32) and the other none.
- For the poison neither family has a level in reach.

### 3. By the size of the disc: seed 2 holds the new food discs near its own size and loses the others

![The exam's food by the size of the disc](images/by_size.png)

*Left: the seed-2 life by its ticks, the exam's food discs in three groups by their radius (the split added after the independent reading). Right: each of the exam's 32 food discs by its radius, over a life's last 12 checkpoints; the bars at the foot are each life's own two food discs.*

**The plan's reading.** Seed 2's own food discs are 8.8 and 8.9 px; over its last quarter, the exam's food discs of 9 px or more less those under 9 px at the same checkpoints:

| Seed 2, whose own food discs are small (8.8 and 8.9 px): the exam's food discs of 9 px or more (sizes it has not seen) less those under 9 px, over its last quarter, by the plan's reading | held at dreamed tick 8: the larger less the smaller ± its standard error | the reading | the finer count of the ticks: the larger less the smaller ± its standard error | the reading | of the 12 checkpoints, the larger discs ahead at (the finer count) | the exam's food discs under 9 px and of 9 px or more |
|---|---|---|---|---|---|---|
| The working exam (seed 1001) | −.181 ± .014 | sizes the life has not seen are the matter | −2.93 ± 0.14 | sizes the life has not seen are the matter | 0 | 14 and 18 |
| A spare exam (seed 3001) | −.141 ± .013 | sizes the life has not seen are the matter | −2.58 ± 0.14 | sizes the life has not seen are the matter | 0 | 9 and 23 |
| A spare exam (seed 3002) | −.156 ± .012 | sizes the life has not seen are the matter | −2.83 ± 0.10 | sizes the life has not seen are the matter | 0 | 13 and 19 |

- On the working exam the larger discs are behind by .181 ± .014 at dreamed tick 8 (.144 against .324) and by 2.93 ± 0.14 ticks of the finer count (3.39 against 6.32), at every one of the 12 checkpoints. By the plan's words: **"sizes the life has not seen are the matter"**, not "small discs". The two spare exams say the same (−.141 ± .013 and −.156 ± .012 at dreamed tick 8, −2.58 ± 0.14 and −2.83 ± 0.10 ticks; the larger discs ahead at none of the 12 checkpoints on either).
- **Seed 1 has the other sign** (vm-00144's life, its last 12 checkpoints; its own discs are 9.5 and 10.9 px): the larger discs ahead by .026 ± .013 and 0.71 ± 0.10 ticks. The world itself makes the exam's larger discs harder, so seed 1's lead on them is larger than that (the end of this section).

| The exam's food by the size of the disc: the discs of 9 px or more less those under 9 px at the same checkpoints, over a life's last quarter of 12 checkpoints (the exam's 32 food discs: 14 under 9 px and 18 of 9 px or more; seed 1's own two are 9.5 and 10.9 px, seed 2's 8.8 and 8.9) | held at dreamed tick 8: the discs under 9 px | the discs of 9 px or more | the larger less the smaller ± its standard error | the finer count of the ticks held: the discs under 9 px | the discs of 9 px or more | the larger less the smaller ± its standard error |
|---|---|---|---|---|---|---|
| OD4Mxx_s2: seed 2 | .324 | .144 | −.181 ± .014 | 6.32 | 3.39 | −2.93 ± 0.14 |
| vm-00144's OD4Mx: seed 1, its first run (240,000 ticks) (its last 12 checkpoints: 130,000 to 240,000 ticks) | .304 | .329 | .026 ± .013 | 5.69 | 6.40 | 0.71 ± 0.10 |

**By the ticks of the life** (added after the lives: the plan read the last quarter's difference only). The gap opens through the whole life, because one group keeps improving and the other stops:

| OD4Mxx_s2: seed 2, the exam's food by the size of the disc, by stretches of 60,000 ticks (the life's own food discs are 8.8 and 8.9 px) | 10,000 to 60,000 | 70,000 to 120,000 | 130,000 to 180,000 | 190,000 to 240,000 | 250,000 to 300,000 | 310,000 to 360,000 | 370,000 to 420,000 | 430,000 to 480,000 |
|---|---|---|---|---|---|---|---|---|
| The discs under 9 px: held at dreamed tick 8 | .045 | .135 | .218 | .240 | .263 | .324 | .310 | .339 |
| The discs under 9 px: the finer count of the ticks held | 2.46 | 3.92 | 4.84 | 5.28 | 5.46 | 6.08 | 6.19 | 6.46 |
| The discs of 9 px or more: held at dreamed tick 8 | .045 | .094 | .133 | .130 | .133 | .134 | .146 | .141 |
| The discs of 9 px or more: the finer count of the ticks held | 2.28 | 2.97 | 3.37 | 3.42 | 3.31 | 3.45 | 3.41 | 3.38 |

| The exam's food by the size of the disc, each group by the plan's readings (added after the lives; a difference or a slope ± its standard error) | A: 190,000 to 240,000 ticks less 130,000 to 180,000 | A holds | B: the last quarter less the one before | B holds | C: the slope for 100,000 ticks through the last quarter's checkpoints | the reading | E: 430,000 to 480,000 ticks less 190,000 to 240,000 |
|---|---|---|---|---|---|---|---|
| OD4Mxx_s2, the discs under 9 px: held at dreamed tick 8 | .022 ± .017 | no | .031 ± .021 | no | .050 ± .026 | a plateau | .099 ± .014 |
| OD4Mxx_s2, the discs under 9 px: the finer count of the ticks held | 0.45 ± 0.17 | yes | 0.55 ± 0.19 | yes | 0.54 ± 0.22 | still rising at its end | 1.17 ± 0.17 |
| OD4Mxx_s2, the discs of 9 px or more: held at dreamed tick 8 | −.002 ± .010 | no | .010 ± .005 | yes | .012 ± .013 | still learning, no rise read at its end | .011 ± .010 |
| OD4Mxx_s2, the discs of 9 px or more: the finer count of the ticks held | 0.05 ± 0.08 | no | 0.01 ± 0.06 | no | 0.08 ± 0.11 | a plateau | −0.04 ± 0.09 |

- **The discs under 9 px** are held for 2.46, 3.92, 4.84, 5.28, 5.46, 6.08, 6.19, 6.46 ticks (the finer count). A, B and C hold for it (0.45 ± 0.17, 0.55 ± 0.19, and a line through the last quarter rising by 0.54 ± 0.22 ticks for 100,000 ticks: "still rising at its end"); the second 240,000 ticks added 1.17 ± 0.17 ticks. At dreamed tick 8 they go from .240 to .339 (E .099 ± .014); there A, B and C are each inside two standard errors (C .050 ± .026; with the 23 checkpoints of my first report it was .064 ± .027 and held).
- **The discs of 9 px or more** look level from 130,000 ticks on: 3.37, 3.42, 3.31, 3.45, 3.41, 3.38 ticks over the last six stretches (E −0.04 ± 0.09), and .130 to .146 at dreamed tick 8. I first read that as "stopped learning at about 130,000 ticks". It is not: the plan's line at 9 px lumps two groups that move opposite ways.

**Three groups** (found by the independent reader; counted again here). The exam has no food disc between 9.53 and 9.84 px, and the 18 discs of 9 px or more are 8 of 9.08 to 9.53 px, up to .6 px larger than seed 2's own, and 10 of 9.84 px and more, a pixel and more larger:

| OD4Mxx_s2: seed 2, the exam's food in three groups by the radius of the disc, by stretches of 60,000 ticks (added after the independent reading; the life's own food discs are 8.8 and 8.9 px) | 10,000 to 60,000 | 70,000 to 120,000 | 130,000 to 180,000 | 190,000 to 240,000 | 250,000 to 300,000 | 310,000 to 360,000 | 370,000 to 420,000 | 430,000 to 480,000 |
|---|---|---|---|---|---|---|---|---|
| The 14 discs under 9 px: the finer count of the ticks held | 2.46 | 3.92 | 4.84 | 5.28 | 5.46 | 6.08 | 6.19 | 6.46 |
| The 14 discs under 9 px: held at dreamed tick 8 | .045 | .135 | .218 | .240 | .263 | .324 | .310 | .339 |
| The 14 discs under 9 px: held at dreamed tick 1 | .986 | .996 | .999 | .996 | .990 | .997 | .999 | 1.000 |
| The 8 discs of 9.08 to 9.53 px: the finer count of the ticks held | 2.34 | 3.64 | 4.61 | 4.76 | 4.74 | 5.04 | 5.10 | 5.18 |
| The 8 discs of 9.08 to 9.53 px: held at dreamed tick 8 | .039 | .116 | .180 | .188 | .207 | .207 | .217 | .230 |
| The 8 discs of 9.08 to 9.53 px: held at dreamed tick 1 | .977 | .992 | .987 | .991 | .987 | .990 | .987 | .992 |
| The 10 discs of 9.84 px and more: the finer count of the ticks held | 2.24 | 2.43 | 2.39 | 2.35 | 2.18 | 2.18 | 2.05 | 1.93 |
| The 10 discs of 9.84 px and more: held at dreamed tick 8 | .050 | .077 | .095 | .084 | .073 | .075 | .089 | .070 |
| The 10 discs of 9.84 px and more: held at dreamed tick 1 | .960 | .936 | .865 | .839 | .772 | .781 | .761 | .734 |

| The three groups by the plan's readings, the finer count of the ticks held (added after the independent reading; a difference ± its standard error) | A: 190,000 to 240,000 ticks less 130,000 to 180,000 (the checkpoints as the sample) | B: the last quarter less the one before (the checkpoints) | E: 430,000 to 480,000 ticks less 190,000 to 240,000 (the checkpoints) | E disc by disc (the group's discs as the sample) | E: the group's discs | B disc by disc (the discs as the sample) | B: the group's discs | the spare exam 3001: the quarter from 250,000 to 360,000 ticks, then the last | the spare exam 3001: B (the checkpoints) | the spare exam 3001: discs in the group | the spare exam 3002: the quarter from 250,000 to 360,000 ticks, then the last | the spare exam 3002: B (the checkpoints) | the spare exam 3002: discs in the group |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| OD4Mxx_s2, the 14 discs under 9 px | 0.45 ± 0.17 | 0.55 ± 0.19 | 1.17 ± 0.17 | 1.17 ± 0.13 | 14 up, 0 down | 0.55 ± 0.06 | 14 up, 0 down | 5.51, then 6.00 | 0.49 ± 0.19 | 9 | 5.75, then 6.04 | 0.30 ± 0.16 | 13 |
| OD4Mxx_s2, the 8 discs of 9.08 to 9.53 px | 0.15 ± 0.15 | 0.25 ± 0.09 | 0.42 ± 0.14 | 0.42 ± 0.12 | 8 up, 0 down | 0.25 ± 0.11 | 7 up, 1 down | 5.71, then 5.96 | 0.25 ± 0.11 | 9 | 4.99, then 5.25 | 0.27 ± 0.16 | 7 |
| OD4Mxx_s2, the 10 discs of 9.84 px and more | −0.04 ± 0.11 | −0.18 ± 0.06 | −0.42 ± 0.09 | −0.42 ± 0.13 | 0 up, 10 down | −0.18 ± 0.10 | 3 up, 7 down | 1.71, then 1.78 | 0.07 ± 0.04 | 14 | 2.10, then 2.02 | −0.08 ± 0.04 | 12 |

- **The 8 discs just above its own size are still being learned,** more slowly than the smaller ones: 4.76 ticks at 190,000 to 240,000 ticks and 5.18 at the end (E 0.42 ± 0.14 by the checkpoints; every one of the 8 discs up), and the last quarter is ahead of the one before on all three exams (0.25 ± 0.09, 0.25 ± 0.11 and 0.27 ± 0.16 ticks; on the spare exams the group is their discs of 9.0 to 9.7 px).
- **The 10 discs a pixel and more above its own got worse on the working exam:** 2.43 ticks at 70,000 to 120,000 ticks, 2.35 at 190,000 to 240,000 and 1.93 at the end (E −0.42 ± 0.09; every one of the 10 discs down). They go wrong sooner and sooner: held at the first dreamed tick in .960, .936, .865, .839, .772, .781, .761 and .734 of the cases by stretch, where a frame held still holds every one of them at that tick.
- **The two spare exams do not show that fall** over the second half, the only part they were scored for: their discs of 9.7 px and more are held for 1.71 and then 1.78 ticks on one (0.07 ± 0.04) and for 2.10 and then 2.02 on the other (−0.08 ± 0.04).
- So the slow food of section 1 is a mean of three things: discs of the life's own size and a little smaller, still being learned at 480,000 ticks; discs up to .6 px larger, still being learned more slowly; and discs a pixel and more larger, not learned and, on the working exam, lost sooner as the life went on.

vm-00144's seed-1 life, for the same splits (every group was still improving at 240,000 ticks):

| vm-00144's OD4Mx: seed 1, its first run (240,000 ticks), the exam's food by the size of the disc, by stretches of 60,000 ticks (the life's own food discs are 9.5 and 10.9 px) | 10,000 to 60,000 | 70,000 to 120,000 | 130,000 to 180,000 | 190,000 to 240,000 | 250,000 to 300,000 | 310,000 to 360,000 | 370,000 to 420,000 | 430,000 to 480,000 |
|---|---|---|---|---|---|---|---|---|
| The discs under 9 px: held at dreamed tick 8 | .050 | .228 | .287 | .320 |  |  |  |  |
| The discs under 9 px: the finer count of the ticks held | 2.74 | 4.98 | 5.52 | 5.86 |  |  |  |  |
| The discs of 9 px or more: held at dreamed tick 8 | .048 | .163 | .291 | .367 |  |  |  |  |
| The discs of 9 px or more: the finer count of the ticks held | 2.63 | 4.63 | 5.97 | 6.84 |  |  |  |  |

| vm-00144's OD4Mx: seed 1, its first run (240,000 ticks), the exam's food in three groups by the radius of the disc, by stretches of 60,000 ticks (added after the independent reading; the life's own food discs are 9.5 and 10.9 px) | 10,000 to 60,000 | 70,000 to 120,000 | 130,000 to 180,000 | 190,000 to 240,000 | 250,000 to 300,000 | 310,000 to 360,000 | 370,000 to 420,000 | 430,000 to 480,000 |
|---|---|---|---|---|---|---|---|---|
| The 14 discs under 9 px: the finer count of the ticks held | 2.74 | 4.98 | 5.52 | 5.86 |  |  |  |  |
| The 14 discs under 9 px: held at dreamed tick 8 | .050 | .228 | .287 | .320 |  |  |  |  |
| The 14 discs under 9 px: held at dreamed tick 1 | .987 | .998 | 1.000 | 1.000 |  |  |  |  |
| The 8 discs of 9.08 to 9.53 px: the finer count of the ticks held | 2.47 | 4.54 | 5.92 | 6.60 |  |  |  |  |
| The 8 discs of 9.08 to 9.53 px: held at dreamed tick 8 | .049 | .163 | .299 | .345 |  |  |  |  |
| The 8 discs of 9.08 to 9.53 px: held at dreamed tick 1 | .980 | .996 | 1.000 | .999 |  |  |  |  |
| The 10 discs of 9.84 px and more: the finer count of the ticks held | 2.75 | 4.70 | 6.00 | 7.02 |  |  |  |  |
| The 10 discs of 9.84 px and more: held at dreamed tick 8 | .047 | .163 | .284 | .385 |  |  |  |  |
| The 10 discs of 9.84 px and more: held at dreamed tick 1 | .994 | 1.000 | 1.000 | 1.000 |  |  |  |  |

**Which sizes** (added after the lives). The same discs in bands of half a pixel of radius, and one by one:

| The exam's food by the radius of the disc, in bands of half a pixel, over a life's last 12 checkpoints (added after the lives) | 8.0 to 8.5 px | 8.5 to 9.0 px | 9.0 to 9.5 px | 9.5 to 10.0 px | 10.0 to 10.5 px | 10.5 to 11.0 px |
|---|---|---|---|---|---|---|
| The exam's food discs in the band | 8 | 6 | 7 | 2 | 5 | 4 |
| OD4Mxx_s2 (own food discs 8.8 and 8.9 px): the finer count of the ticks held | 6.37 | 6.27 | 5.16 | 3.86 | 2.21 | 1.54 |
| OD4Mxx_s2 (own food discs 8.8 and 8.9 px): held at dreamed tick 8 | .327 | .320 | .220 | .164 | .093 | .062 |
| vm-00144's OD4Mx (own food discs 9.5 and 10.9 px): the finer count of the ticks held | 5.39 | 6.10 | 6.18 | 6.89 | 6.44 | 6.51 |
| vm-00144's OD4Mx (own food discs 9.5 and 10.9 px): held at dreamed tick 8 | .281 | .334 | .315 | .398 | .317 | .335 |

| Over the exam's 32 food discs, a life's last 12 checkpoints: how a disc is held (the finer count of the ticks) against its radius, and against its distance from the nearer of the life's own two sizes (rank correlations) | the life's own food discs, px | the radius with the ticks held: rank correlation | the share of 20,000 shufflings with one as far from zero | the distance from the life's own sizes with the ticks held: rank correlation | the share of shufflings | the ticks held: the 16 discs nearer the life's own sizes | the 16 further from them |
|---|---|---|---|---|---|---|---|
| OD4Mxx_s2: seed 2 | 8.8 and 8.9 | −0.89 | .000 | −0.64 | .000 | 5.87 | 3.48 |
| vm-00144's OD4Mx: seed 1, its first run (240,000 ticks) | 9.5 and 10.9 | 0.52 | .004 | −0.49 | .004 | 6.33 | 5.85 |

- **On the exam seed 2 loses the discs a pixel and more larger than its own.** The exam's 8 food discs of 8.0 to 8.5 px, up to .7 px smaller than its own, are held as long as the 6 of about its own size (6.37 ticks against 6.27). The 22 discs of up to 9.53 px are each held for 4.80 to 7.33 ticks, and the 10 of 9.84 px or more for 1.44 to 2.74. The exam has no food disc between 9.53 and 9.84 px, so where between them the break lies is not seen.
- **The exam cannot show the smaller side:** its smallest food disc is .7 px under seed 2's own. From these counts I had written "seed 2 loses the discs larger than its own, not every size it has not seen". That was wrong, as the ladder below shows (found by the independent reader).
- Over the 32 discs the radius goes with the ticks held by a rank correlation of −.89 in seed 2 and +.52 in seed 1.
- **Seed 1 has no such break:** the discs of 8.0 to 8.5 px, a pixel and more under its smaller own disc, are held for 5.39 ticks against 6.10 to 6.89 in the other bands.

**A ladder of sizes** (the independent reader's, dreamed again here through the project's dream). Six exams on a fresh spare seed (3003), every food disc of one size: 6.8, 7.8, 8.8, 9.8, 10.8 or 11.8 px (each up to .1 px more; the world's own range is 8 to 11 px, so three of the six are sizes no life has in its world). Each life's last checkpoint dreams their 256 starts for 8 ticks:

![A ladder of sizes, and twelve lives by their own sizes](images/ladder.png)

*Left: exams of one food size each; the dreamed ticks a food disc is held of the first 8, a life's last checkpoint; the bars at the foot are each life's own two food discs. Right: vm-00120's twelve lives of 60,000 ticks in the world not slowed, each by the gap between its own two food sizes and the share of the exam's dreams that hold the food at dreamed tick 4 (a number is a seed).*

| A ladder of exams of one food size each (the independent reader's: the spare seed 3003, every food disc of the size named; the world's own range is 8 to 11 px), a life's last checkpoint, dreamed again here through the project's dream; 256 starts, 8 dreamed ticks | seed 2 at 480,000 ticks (own 8.78 and 8.90 px): dreamed ticks held of the first 8 | seed 2 at 480,000 ticks (own 8.78 and 8.90 px): held at dreamed tick 8 | seed 2 at 480,000 ticks (own 8.78 and 8.90 px): painted at dreamed tick 1, px | seed 2 at 480,000 ticks (own 8.78 and 8.90 px): painted at dreamed tick 8, px | seed 2 at 480,000 ticks (own 8.78 and 8.90 px): cases of the painted radius at dreamed tick 8 | seed 2 at 480,000 ticks (own 8.78 and 8.90 px): on its course, the share of the true way gone by dreamed tick 4 | vm-00144's seed 1 at 240,000 ticks (own 9.54 and 10.85 px): dreamed ticks held of the first 8 | vm-00144's seed 1 at 240,000 ticks (own 9.54 and 10.85 px): held at dreamed tick 8 | vm-00144's seed 1 at 240,000 ticks (own 9.54 and 10.85 px): painted at dreamed tick 1, px | vm-00144's seed 1 at 240,000 ticks (own 9.54 and 10.85 px): painted at dreamed tick 8, px | vm-00144's seed 1 at 240,000 ticks (own 9.54 and 10.85 px): cases of the painted radius at dreamed tick 8 | vm-00144's seed 1 at 240,000 ticks (own 9.54 and 10.85 px): on its course, the share of the true way gone by dreamed tick 4 | a ruler through the last two true places: dreamed ticks held of the first 8 | a ruler: held at dreamed tick 8 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Every food disc 6.8 to 6.9 px | 2.59 | .104 | 7.27 | 8.80 | 130 | 0.42 | 2.99 | .156 | 7.12 | 8.54 | 160 | 0.62 | 6.59 | .709 |
| Every food disc 7.8 to 7.9 px | 4.89 | .289 | 8.42 | 8.83 | 173 | 0.80 | 4.13 | .240 | 8.21 | 9.51 | 175 | 0.77 | 6.45 | .654 |
| Every food disc 8.8 to 8.9 px | 5.56 | .354 | 8.85 | 8.85 | 184 | 0.95 | 5.50 | .350 | 9.07 | 9.70 | 185 | 0.89 | 6.28 | .607 |
| Every food disc 9.8 to 9.9 px | 2.68 | .129 | 9.24 | 8.84 | 144 | 0.45 | 5.76 | .385 | 9.89 | 10.07 | 179 | 0.95 | 6.08 | .582 |
| Every food disc 10.8 to 10.9 px | 1.40 | .041 | 9.93 | 9.02 | 105 | 0.15 | 5.37 | .316 | 10.80 | 10.48 | 159 | 0.95 | 5.55 | .475 |
| Every food disc 11.8 to 11.9 px | 1.06 | .031 | 11.02 | 9.12 | 83 | 0.08 | 4.56 | .248 | 11.49 | 10.66 | 132 | 0.93 | 5.66 | .500 |

- **The loss is on both sides of a life's own sizes.** Seed 2 at 480,000 ticks (own discs 8.8 and 8.9 px) holds a new food disc of 8.8 px for 5.56 of the first 8 dreamed ticks (a ruler through the last two true places: 6.28), one of 7.8 px for 4.89 and one of 6.8 px for 2.59; one of 9.8 px for 2.68, of 10.8 px for 1.40 and of 11.8 px for 1.06. A pixel above its own costs about as much as two pixels below.
- **Seed 1 holds what lies between and around its two sizes** (vm-00144's life at 240,000 ticks; own discs 9.5 and 10.9 px): 5.50, 5.76 and 5.37 ticks at 8.8, 9.8 and 10.8 px; 4.56 at 11.8 px, a pixel above its larger disc; 4.13 and 2.99 at 7.8 and 6.8 px, 1.7 and 2.7 px under its smaller one.
- **Each life paints the ladder's discs toward its own sizes.** By dreamed tick 8 seed 2 paints the six sizes at 8.80, 8.83, 8.85, 8.84, 9.02 and 9.12 px, and seed 1 at 8.54, 9.51, 9.70, 10.07, 10.48 and 10.66 px.
- **A disc that is being repainted lags on its course, whether it is grown or shrunk.** By dreamed tick 4 seed 2's discs of 6.8 and 7.8 px have gone .42 and .80 of their true way, those of 8.8 px .95, and those of 9.8, 10.8 and 11.8 px .45, .15 and .08. In seed 1's dream the discs from 8.8 px up go .89 to .95 of their way and those of 6.8 and 7.8 px .62 and .77.
- **The two dreams are the same dream:** the frames of the reader's dream loop and of the project's dream are equal in 256 of 256 stretches of each of the six exams, for both lives.
- The reader's caveats hold here too: one checkpoint a life, one spare seed, and the sizes 6.8, 7.8 and 11.8 px are outside the range any life's world has.

**How they are lost** (added after the lives). Either side of the exam's break, by dreamed tick:

| How the exam's food discs are lost in the dream, either side of the break in seed 2, over a life's last 12 checkpoints (added after the lives) | within 2 px of its place at dreamed tick 1 | at dreamed tick 2 | at dreamed tick 4 | at dreamed tick 8 | found at all at dreamed tick 8 (within the reader's reach of 8 px) | the found at dreamed tick 4: px from their place (the middle disc) | the found at dreamed tick 8: px from their place (the middle disc) |
|---|---|---|---|---|---|---|---|
| OD4Mxx_s2, the 22 discs of up to 9.53 px | .996 | .942 | .690 | .288 | .986 | 1.4 | 3.2 |
| OD4Mxx_s2, the 10 discs of 9.84 px or more | .748 | .415 | .190 | .079 | .731 | 5.4 | 7.3 |
| vm-00144's OD4Mx, the 22 discs of up to 9.53 px | 1.000 | .959 | .699 | .310 | .996 | 1.4 | 3.6 |
| vm-00144's OD4Mx, the 10 discs of 9.84 px or more | 1.000 | .960 | .788 | .335 | .999 | 1.0 | 3.2 |

| The food on its course by the size of the disc: the share of the true way gone by a dreamed tick (1 keeps the speed; the finer reader's stored places, the mean over the discs found; a life's last 12 checkpoints; added after the independent reading) | by dreamed tick 1 | by dreamed tick 2 | by dreamed tick 4 | by dreamed tick 8 | found at dreamed tick 8 |
|---|---|---|---|---|---|
| OD4Mxx_s2, the 14 discs under 9 px | 0.89 | 0.88 | 0.88 | 0.87 | .993 |
| OD4Mxx_s2, the 8 discs of 9.08 to 9.53 px | 0.89 | 0.91 | 0.89 | 0.87 | .982 |
| OD4Mxx_s2, the 5 discs of 9.84 to 10.5 px | 0.46 | 0.43 | 0.43 | 0.73 | .748 |
| OD4Mxx_s2, the 5 discs of 10.5 px and more | 0.12 | 0.12 | 0.17 | 0.65 | .647 |
| vm-00144's OD4Mx, the 14 discs under 9 px | 0.91 | 0.89 | 0.88 | 0.83 | .995 |
| vm-00144's OD4Mx, the 8 discs of 9.08 to 9.53 px | 0.96 | 0.94 | 0.94 | 0.91 | 1.000 |
| vm-00144's OD4Mx, the 5 discs of 9.84 to 10.5 px | 0.99 | 0.99 | 0.97 | 0.92 | 1.000 |
| vm-00144's OD4Mx, the 5 discs of 10.5 px and more | 0.97 | 0.96 | 0.95 | 0.91 | 1.000 |

- **The larger discs go wrong at once.** At the first dreamed tick a quarter of them are already more than 2 px from their place (.748 within 2 px against .996 for the others); at the fourth the middle one of those found is 5.4 px away; by the eighth one in four is not found within the reader's reach of 8 px (.731 found against .986). In the seed-1 life the same ten discs are held like the others.
- On the 22 discs of up to 9.53 px the seed-2 life at 480,000 ticks dreams about as the seed-1 life did at 240,000 (within 2 px at dreamed tick 8 in .288 of the cases against .310).
- **The larger discs stand still while they are repainted** (found by the independent reader; counted again from the drift part's stored places). Of the discs that keep their course, those of 10.5 px and more have gone .12, .12 and .17 of their true way by dreamed ticks 1, 2 and 4, and those of 9.84 to 10.5 px .46, .43 and .43; the discs of up to 9.53 px go .88 to .91 of it, and in the seed-1 life every size goes .88 to .99. (By dreamed tick 8 the larger discs still found have gone .65 and .73 of their way: by then a quarter to a third of them are out of the reader's reach, and those are the ones furthest behind.) So a disc that seed 2 shrinks is lost by falling behind, not by being put somewhere else. That the standing still is the cause of the loss is a reading: both are counted, the one is not shown to make the other.

**Two exams of chosen sizes, with a prediction written before they were scored** (added after the lives; mine). The split above was read on the exam after its scores were seen. vm-00143's two exams on the spare seed 3001 (every food disc 8.0 to 8.8 px, "small"; every food disc 9.3 to 11.0 px, "large") were scored for the seed-2 life's last six checkpoints and for the last six of vm-00144's seed-1 life. Written beforehand (`exp_00145/sizes_prediction.md`): seed 2 holds the food at dreamed tick 8 in .28 or more of the cases on the small exam and in .18 or less on the large one, the small exam ahead by .10 or more and by 1.5 ticks or more; seed 1 has the large exam ahead (by 0 or more at dreamed tick 8 and half a tick or more), by less than seed 2's gap.

| Two exams of chosen food sizes (vm-00143's, on the spare seed 3001: every food disc 8.0 to 8.8 px, "small"; every food disc 9.3 to 11.0 px, "large"); the prediction was written before they were scored | the food held at dreamed tick 8: the small exam | the large exam | the large less the small ± its standard error (the six checkpoints) | the finer count of the ticks held: the small exam | the large exam | the large less the small ± its standard error | the whole ticks held at the six checkpoints: the small exam | the large exam | bright pixels at dreamed tick 8: the small exam | the large exam | next-frame skill: the small exam | the large exam |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| OD4Mxx_s2 (own food discs 8.8 and 8.9 px), its last six checkpoints | .352 | .116 | −.236 ± .012 | 6.62 | 2.83 | −3.79 ± 0.13 | 5, 6, 6, 6, 6, 6 | 2, 1, 2, 2, 2, 2 | 638 (the world 605) | 640 (the world 812) | .275 | −.104 |
| vm-00144's OD4Mx (own food discs 9.5 and 10.9 px), its last six checkpoints | .320 | .363 | .043 ± .018 | 5.89 | 6.81 | 0.92 ± 0.15 | 6, 4, 6, 5, 5, 5 | 6, 6, 6, 6, 6, 6 | 739 (the world 605) | 807 (the world 812) | .293 | .471 |
| A ruler through the last two frames (no model) | .676 | .549 |  |  |  |  |  |  |  |  |  |  |

- **Every line of the prediction holds.** Seed 2: .352 on the small exam and .116 on the large (.236 ± .012 apart), 6.62 ticks against 2.83 (3.79 ± 0.13); the whole ticks held are 5 or 6 on the small exam and 1 or 2 on the large. Seed 1: the large exam ahead by .043 ± .018 and 0.92 ± 0.15 ticks.
- On the large exam the seed-2 life's next frame is worse than copying the last frame (skill −.104; .275 on the small exam).

**What is painted** (added after the lives).

| What is painted, over a life's last 12 checkpoints: the bright pixels of a dreamed frame, and the next frame's skill by the kind of thing (the exam) | bright pixels at dreamed tick 1 | at dreamed tick 8 | at dreamed tick 16 | the world's at dreamed tick 8 | next-frame skill on the food discs' pixels | on the poison discs' pixels | on the whole frame |
|---|---|---|---|---|---|---|---|
| OD4Mxx_s2: seed 2 | 662 | 632 | 628 | 695 | .400 | .313 | .126 |
| vm-00144's OD4Mx: seed 1, its first run (240,000 ticks) | 700 | 765 | 780 | 695 | .820 | .433 | .420 |
| vm-00143's CS4Mx: the CNN that sees, 16 frames, seed 1 (240,000 ticks) | 724 | 803 | 797 | 695 | .844 | .525 | .392 |

- The seed-2 life's dreamed frames have fewer bright pixels than the world's (632 at dreamed tick 8 against 695 on the exam), where the seed-1 life and the CNN paint more (765 and 803). On the two exams of chosen sizes its count is the same whatever the discs' sizes: 638 where the world has 605, and 640 where the world has 812.
- Its next frame is lost on the food discs' own pixels (skill .400 there against .820 in the seed-1 life).

**How large a dreamed disc is painted, with a prediction written before the count** (added after the lives; mine). The bright pixels above suggest that the seed-2 life paints a food disc at its own size whatever the disc's size; that was not counted on a disc. The count: each life's last checkpoint dreams the regular starts of the working exam and of the two exams of chosen sizes again (the project's own dream), and for every food disc that the reader finds, with no other disc within 6 px, the pixels at the food's grey around the found place are counted and turned into a radius. On real frames the count gives the true radius to .01 px. Written beforehand (`exp_00145/painted_prediction.md`): seed 2 paints 8.6 to 9.1 px at dreamed tick 8 on the small exam and on the large one alike, the painted radius rising by less than .3 px for a px of true radius, and is within .5 px of that already at dreamed tick 1; seed 1 paints inside 9.3 to 11.0 px and paints the small exam's discs larger than they are by .5 px or more.

![How large a dreamed food disc is painted](images/painted.png)

*Each of the working exam's 32 food discs: its true radius and the radius the dream paints it at, at dreamed tick 1 (left) and 8 (right), for each life's last checkpoint. Dashed: painted as large as it is. The bars at the left are each life's own two food discs.*

| How large a dreamed food disc is painted, a life's last checkpoint (the pixels at the food's grey around the place the reader found, as a radius; discs the reader found with no other disc within 6 px; the prediction was written before the count) | the discs' true radius, px (the cases of dreamed tick 8) | the same count on the real frame | painted at dreamed tick 1 | at dreamed tick 4 | at dreamed tick 8 | a px of true radius adds to the painted one, at dreamed tick 1 | at dreamed tick 8 | cases at dreamed tick 8 |
|---|---|---|---|---|---|---|---|---|
| OD4Mxx_s2 at 480,000 ticks (own food discs 8.8 and 8.9 px), the exam of small discs | 8.42 | 8.43 | 8.67 | 8.84 | 8.85 | 0.42 | 0.01 | 228 |
| OD4Mxx_s2 at 480,000 ticks (own food discs 8.8 and 8.9 px), the exam of large discs | 10.06 | 10.07 | 9.46 | 8.93 | 8.90 | 0.69 | 0.12 | 141 |
| OD4Mxx_s2 at 480,000 ticks (own food discs 8.8 and 8.9 px), the working exam | 9.07 | 9.08 | 8.98 | 8.89 | 8.86 | 0.51 | 0.02 | 192 |
| vm-00144's OD4Mx at 240,000 ticks (own food discs 9.5 and 10.9 px), the exam of small discs | 8.42 | 8.42 | 8.71 | 9.30 | 9.61 | 0.92 | 0.35 | 229 |
| vm-00144's OD4Mx at 240,000 ticks (own food discs 9.5 and 10.9 px), the exam of large discs | 10.14 | 10.15 | 10.14 | 10.20 | 10.21 | 0.95 | 0.75 | 166 |
| vm-00144's OD4Mx at 240,000 ticks (own food discs 9.5 and 10.9 px), the working exam | 9.22 | 9.23 | 9.27 | 9.72 | 9.93 | 0.90 | 0.56 | 218 |

| The painted radius at dreamed tick 8 by the disc's true radius, the working exam (px) | true radius 8.0 to 8.5 px | true radius 8.5 to 9.0 px | true radius 9.0 to 9.5 px | true radius 9.5 to 10.0 px | true radius 10.0 to 10.5 px | true radius 10.5 to 11.0 px |
|---|---|---|---|---|---|---|
| OD4Mxx_s2 at 480,000 ticks (own food discs 8.8 and 8.9 px) | 8.85 | 8.86 | 8.81 | 8.86 | 8.89 | 8.90 |
| vm-00144's OD4Mx at 240,000 ticks (own food discs 9.5 and 10.9 px) | 9.54 | 9.55 | 9.65 | 9.94 | 10.65 | 10.88 |

- **Seed 2 paints every food disc at its own size.** At dreamed tick 8 the painted radius is 8.85 px on the small exam (the discs are 8.42) and 8.90 on the large one (10.06; counted on the 141 of its 512 cases in which the reader still finds the disc with no other near); over the working exam a px of true radius adds .02 px to the painted one, and every band of true radius is painted at 8.81 to 8.90 px. Its own discs are 8.8 and 8.9 px. The small discs are grown and the large ones shrunk.
- **Seed 1 paints toward its own two sizes** (9.5 and 10.9 px): the working exam's discs under 9.5 px at 9.54 to 9.65, those of 10.5 px or more at 10.88; the small exam's discs at 9.61 where they are 8.42, the large exam's at 10.21 where they are 10.14. A px of true radius still adds .56 px at dreamed tick 8.
- **The prediction holds but for one line** (read on the exams' means; two of the working exam's 32 discs are painted by seed 1 just under its range, at 9.2 and 9.3 px)**:** on the large exam seed 2's discs at dreamed tick 1 (9.46 px) are .56 px from where they are at tick 8, not within .5. The repainting takes more than one dreamed tick for a large disc: 9.46, 8.93, 8.90 px at dreamed ticks 1, 4 and 8.
- **I had written here that a disc that is shrunk is lost and one that is grown is held,** from the two exams of chosen sizes: seed 1 grows the small exam's discs by 1.2 px and holds them for 0.92 ticks fewer than the large exam's (5.89 against 6.81), and seed 2 shrinks the large exam's discs by as much and holds them for 3.79 ticks fewer (2.83 against 6.62). The ladder shows that this is not general (found by the independent reader): seed 2 grows a disc of 6.8 px to 8.8 px and loses it (2.59 ticks of 8), and seed 1 shrinks one of 11.8 px to 10.7 px and holds it for 4.56. What goes with the loss in both lives is how far the disc's size lies from the life's own sizes, of which seed 1 has two, 1.3 px apart.

**Other models, and other seeds** (files at hand; found by the independent reader, counted again here). The lives of earlier experiments on seeds 2 and 1 were scored on the same working exam (the exam's discs do not depend on the slowing), in the world not slowed, at 60,000 ticks:

| Other models' lives of 60,000 ticks in the world not slowed, on the same working exam (files at hand; found by the independent reader, counted again): the food's dreamed ticks held, of the first 16, by the size of the disc | seed 2 (own food discs 8.8 and 8.9 px): the discs under 9 px | seed 2: the discs of 9.08 to 9.53 px | seed 2: the discs of 9.84 px and more | seed 2: the radius with the ticks held, rank correlation | seed 1 (own 9.5 and 10.9 px): the discs under 9 px | seed 1: the discs of 9.08 to 9.53 px | seed 1: the discs of 9.84 px and more | seed 1: the radius with the ticks held, rank correlation |
|---|---|---|---|---|---|---|---|---|
| The CNN that sees (vm-00140's CS) | 10.4 | 10.2 | 5.2 | −0.71 | 7.4 | 10.5 | 10.1 | 0.66 |
| The code model (vm-00138's and vm-00134's AD16) | 7.1 | 7.5 | 5.1 | −0.57 | 4.6 | 6.2 | 6.8 | 0.66 |
| The code model with the loss on dreamed ticks (vm-00138's FD8) | 9.7 | 10.1 | 6.2 | −0.53 | 8.0 | 9.6 | 9.4 | 0.50 |
| The transformer with a window of 16 ticks (vm-00139's P16) | 6.2 | 7.7 | 3.0 | −0.45 | 6.9 | 7.5 | 7.9 | 0.36 |
| The transformer (vm-00120's OD) | 5.6 | 5.6 | 3.8 | −0.49 | 5.6 | 5.8 | 5.8 | 0.13 |

- **Every model that lived on seed 2 loses the same ten discs:** the CNN that sees holds the exam's food for 10.4 and 10.2 ticks in the two groups up to 9.53 px and for 5.2 in the group of 9.84 px and more; the code model 7.1, 7.5 and 5.1; with the loss on dreamed ticks 9.7, 10.1 and 6.2; the transformer with a window of 16 ticks 6.2, 7.7 and 3.0; with its window of 8 5.6, 5.6 and 3.8. On seed 1 none of them does (the discs under 9 px are the ones held shortest there, in every model).
- **So it is not the transformer's and not the slowed world's.** It goes with the seed, that is, with the two food discs a life lives with.

vm-00120's twelve lives of the one transformer (the world not slowed, 60,000 ticks) give twelve pairs of own sizes:

| vm-00120's twelve lives (OD: the one transformer, the world not slowed, 60,000 ticks, seeds 1 to 12), in the order of the gap between a life's own two food sizes (found by the independent reader, counted again) | seed 10 | seed 12 | seed 8 | seed 9 | seed 1 | seed 4 | seed 11 | seed 7 | seed 6 | seed 3 | seed 2 | seed 5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| The life's own two food discs, px | 8.62 and 10.87 | 8.75 and 10.84 | 8.98 and 10.96 | 8.86 and 10.61 | 9.54 and 10.85 | 9.53 and 10.83 | 8.39 and 9.50 | 9.88 and 10.69 | 9.03 and 9.61 | 8.26 and 8.71 | 8.78 and 8.90 | 10.42 and 10.42 |
| The gap between them, px | 2.24 | 2.09 | 1.98 | 1.75 | 1.32 | 1.30 | 1.11 | 0.82 | 0.58 | 0.45 | 0.11 | 0.01 |
| The exam's food held at dreamed tick 4 (vm-00120's number) | .682 | .734 | .768 | .797 | .676 | .639 | .639 | .623 | .631 | .627 | .609 | .570 |
| The exam's food: dreamed ticks held, of the first 16 | 5.77 | 6.32 | 6.18 | 6.98 | 5.71 | 5.54 | 5.04 | 5.48 | 5.46 | 5.42 | 5.07 | 4.38 |
| The exam's poison held at dreamed tick 4 | .742 | .619 | .771 | .773 | .734 | .709 | .652 | .738 | .570 | .629 | .689 | .658 |

| Over vm-00120's twelve lives: rank correlations with a life's level on the exam | with the food held at dreamed tick 4 | the share of 20,000 shufflings with one as far from zero | with the food's dreamed ticks held | the share of shufflings | with the poison held at dreamed tick 4 | the share of shufflings |
|---|---|---|---|---|---|---|
| The gap between the life's own two food sizes | 0.91 | .0001 | 0.87 | .0004 | 0.45 | .1410 |
| Its larger food disc | 0.64 | .0293 | 0.71 | .0120 | 0.56 | .0621 |
| Its smaller food disc | −0.28 | .3658 | −0.07 | .8343 | 0.22 | .5038 |

| Over vm-00120's twelve lives and the exam's 32 food discs: what a pixel outside the life's own sizes costs (the dreamed ticks held, of the first 16; each disc's mean over the lives and each life's mean over the discs taken out; ± from leaving out a life at a time) | for a px that the exam's disc is larger than the life's larger own disc | for a px that it is smaller than the life's smaller own disc | seed 5 (own food discs 10.42 and 10.42 px): the exam's 25 discs more than .3 px under its own | seed 5: the other 7 |
|---|---|---|---|---|
| Dreamed ticks held | −1.39 ± 0.30 | −0.96 ± 0.41 | 4.01 | 5.69 |

- **A life's level on the exam goes with how far apart its own two food sizes are:** over the twelve lives the exam's food held at dreamed tick 4 (vm-00120's own number) has a rank correlation of .91 with the gap between the life's two food sizes (fewer than one shuffled order in a thousand is as far from zero), and the dreamed ticks held one of .87. The four lives whose two sizes are 1.75 px and more apart hold the food at dreamed tick 4 in .682 to .797 of the dreams, the five with less than 1 px between them in .570 to .631. The poison's level does not go with it clearly (.45). Among the four widest gaps the level falls again as the gap grows (.797, .768, .734 and .682 at 1.75, 1.98, 2.09 and 2.24 px): four lives, and not looked into.
- **Both sides cost:** with each disc's mean over the lives and each life's mean over the discs taken out, a pixel that an exam disc is larger than the life's larger own disc costs 1.39 ± 0.30 dreamed ticks, and a pixel that it is smaller than the life's smaller one 0.96 ± 0.41. Seed 5, whose two food discs are both 10.42 px, holds the exam's 25 discs more than .3 px under its own for 4.01 ticks and the other 7 for 5.69.
- This is one model and one count made after the fact, over lives that were not run for it; the sizes were not set by hand in any life.

**How hard the world makes the larger discs** (found by the independent reader; counted again). The exam's larger food discs meet another disc sooner, whatever dreams them:

| The exam's food discs by their size: how hard the world itself makes them, and the split on the cases that keep their course (no turn and no push up to that dreamed tick; a life's last 12 checkpoints; found by the independent reader, counted again) | on their course through dreamed tick 4, share of the starts | through dreamed tick 8 | a ruler through the last two true places: dreamed ticks held, of 16 | a ruler: held at dreamed tick 8 | OD4Mxx_s2: held at dreamed tick 8, the cases on their course | OD4Mxx_s2: held at dreamed tick 8, every case | vm-00144's OD4Mx: held at dreamed tick 8, the cases on their course | vm-00144's OD4Mx: held at dreamed tick 8, every case |
|---|---|---|---|---|---|---|---|---|
| The 14 discs under 9 px | 0.79 | 0.60 | 10.82 | .674 | .397 | .324 | .347 | .304 |
| The 8 discs of 9.08 to 9.53 px | 0.67 | 0.48 | 8.98 | .539 | .335 | .224 | .444 | .322 |
| The 10 discs of 9.84 px and more | 0.68 | 0.47 | 9.09 | .531 | .104 | .079 | .448 | .335 |
| The 18 discs of 9 px or more (the plan's larger group) | 0.67 | 0.47 | 9.05 | .535 | .208 | .144 | .446 | .329 |

- The discs of 9 px or more keep their course through dreamed tick 8 in .47 of the starts, the smaller ones in .60, and a ruler through the last two true places holds them for 9.05 ticks against 10.82. So a model that dreamed every size alike would still hold the larger discs for a shorter time.
- **On the cases that keep their course,** seed 2 holds the three groups at dreamed tick 8 in .397, .335 and .104 of the cases (the group just above its own size close to the smaller ones, the far group lost), and seed 1 in .347, .444 and .448: seed 1's loss on the discs smaller than its own is about .10 there, where every case together showed .026.

### 4. What the seed-2 life lives in: its own next tick and its own world

| OD4Mxx_s2: seed 2: the life's own picture of its next tick (from the life's log; one tick of the slowed world ahead; the stretches of 10,000 ticks as the checkpoints) | 10,000 to 60,000 | 70,000 to 120,000 | 130,000 to 180,000 | 190,000 to 240,000 | 250,000 to 300,000 | 310,000 to 360,000 | 370,000 to 420,000 | 430,000 to 480,000 | B: the last quarter less the one before ± its standard error | B holds | the slope for 100,000 ticks through the last quarter's 12 stretches of 10,000 ticks ± its standard error | the reading |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Skill against copy | −.073 | .513 | .577 | .613 | .628 | .643 | .653 | .662 | .022 ± .003 | yes | .019 ± .002 | still rising at its end |
| The picture, grey levels a pixel (rms; less is better) | 8.30 | 5.95 | 5.55 | 5.31 | 5.20 | 5.09 | 5.03 | 4.95 | −0.15 ± 0.02 | yes | −0.15 ± 0.02 | still rising at its end |

| OD4Mxx_s2: seed 2 on the life's own world (the world after its last tick, 64 starts; dreamed by four checkpoints) | the checkpoint at 120,000 ticks | the checkpoint at 240,000 ticks | the checkpoint at 360,000 ticks | the checkpoint at 480,000 ticks |
|---|---|---|---|---|
| The food held at dreamed tick 8, every disc | .203 | .203 | .344 | .383 |
| The food: dreamed ticks held from the first on (the finer count) | 4.80 | 5.34 | 6.57 | 6.59 |
| The food held in most dreams for, whole ticks | 4 | 5 | 5 | 7 |
| The food on its course: share of the true way gone | .808 | .919 | .926 | .941 |
| The food on its course: off its heading by, px a tick (rms; less is better) | .517 | .422 | .347 | .338 |
| The poison held at dreamed tick 8, every disc | .039 | .078 | .141 | .227 |
| The poison: dreamed ticks held from the first on (the finer count) | 3.38 | 4.48 | 4.89 | 5.65 |
| The poison held in most dreams for, whole ticks | 3 | 4 | 5 | 5 |
| The poison on its course: share of the true way gone | .208 | .390 | .494 | .645 |
| One tick of the world not slowed ahead: skill against copy | .660 | .736 | .762 | .787 |
| A ruler through the last two frames: the food held at dreamed tick 8; the poison | .641; .797 | .641; .797 | .641; .797 | .641; .797 |

- **The life's own next tick is still improving at its end** (skill .613 at 190,000 to 240,000 ticks, .662 at the end; B .022 ± .003; the line through the last quarter rises by .019 ± .002 for 100,000 ticks). As in vm-00144, this number predicts each patch with the real patches before it in the same frame, one tick of the slowed world ahead; it is not the dream's.
- **The dream of its own discs improved through the life, its food not in the last step** (one world, 64 starts, four checkpoints: a look). The food is held at dreamed tick 8 in .203, .203, .344 and .383 of the cases at 120,000, 240,000, 360,000 and 480,000 ticks, for 4.80, 5.34, 6.57 and 6.59 ticks by the finer count; the poison in .039, .078, .141 and .227. With the 64 starts as the sample (the reader's count, made again; the table below), the food's gain lies between 240,000 and 360,000 ticks (1.23 ± 0.32 ticks) and the last step is nil (0.02 ± 0.37 ticks; .039 ± .051 at dreamed tick 8); the poison's last step is 0.76 ± 0.29 ticks. A ruler through the last two frames holds .641 and .797 there, where it holds .590 and .705 on the exam: the two sets' numbers do not stand beside each other.
- The next frame of its own world has a skill of .787 at its end, against .129 on the exam.

| OD4Mxx_s2: seed 2 on the life's own world, from one checkpoint to the next (the 64 starts as the sample; found by the independent reader, counted again) | the food held at dreamed tick 8 ± its standard error | the food: dreamed ticks held ± | the poison held at dreamed tick 8 ± | the poison: dreamed ticks held ± |
|---|---|---|---|---|
| The checkpoint at 240,000 ticks less the one at 120,000 | .000 ± .046 | 0.54 ± 0.31 | .039 ± .030 | 1.10 ± 0.24 |
| The checkpoint at 360,000 ticks less the one at 240,000 | .141 ± .044 | 1.23 ± 0.32 | .062 ± .036 | 0.41 ± 0.23 |
| The checkpoint at 480,000 ticks less the one at 360,000 | .039 ± .051 | 0.02 ± 0.37 | .086 ± .045 | 0.76 ± 0.29 |

**The exam's next frame by world** (found by the independent reader; counted again). The exam's 16 worlds, by whether both of a world's food discs are within .6 px above seed 2's own or one is a pixel and more above:

| The exam's next frame by world (skill against copy over a world's 16 starts; found by the independent reader, counted again) | 10,000 to 60,000 | 70,000 to 120,000 | 130,000 to 180,000 | 190,000 to 240,000 | 250,000 to 300,000 | 310,000 to 360,000 | 370,000 to 420,000 | 430,000 to 480,000 | B: the last quarter less the one before ± its standard error |
|---|---|---|---|---|---|---|---|---|---|
| OD4Mxx_s2, the 6 worlds whose food discs are both up to 9.53 px | .130 | .203 | .227 | .237 | .245 | .253 | .261 | .270 | .017 ± .003 |
| OD4Mxx_s2, the 10 worlds with a food disc of 9.84 px or more | .060 | .063 | .057 | .051 | .022 | .045 | .044 | .048 | .013 ± .008 |
| vm-00144's OD4Mx, the 6 worlds whose food discs are both up to 9.53 px | .149 | .302 | .333 | .331 |  |  |  |  |  |
| vm-00144's OD4Mx, the 10 worlds with a food disc of 9.84 px or more | .289 | .438 | .471 | .474 |  |  |  |  |  |

- In the 6 worlds whose food discs are both up to 9.53 px seed 2's next frame is still improving at the end (skill .237 at 190,000 to 240,000 ticks, .270 at the end; the last quarter less the one before .017 ± .003); in the 10 worlds with a food disc of 9.84 px or more it is near copying the last frame through the whole life (.022 to .063).
- Seed 1 at 190,000 to 240,000 ticks has .331 and .474 in the same two sets of worlds.

### 5. Beside seed 1 and the CNN

| The lives side by side, by stretches of 60,000 ticks: the food held at dreamed tick 8, every disc (the means of six checkpoints; the exam) | 10,000 to 60,000 | 70,000 to 120,000 | 130,000 to 180,000 | 190,000 to 240,000 | 250,000 to 300,000 | 310,000 to 360,000 | 370,000 to 420,000 | 430,000 to 480,000 |
|---|---|---|---|---|---|---|---|---|
| OD4Mxx_s2: seed 2 | .045 | .112 | .170 | .178 | .190 | .217 | .217 | .228 |
| OD4Mxx_s1: seed 1 | .046 | .223 | .296 | .373 | .386 | .416 | .374 | .411 |
| vm-00144's OD4Mx: seed 1, its first run (240,000 ticks) | .049 | .191 | .289 | .347 |  |  |  |  |
| vm-00143's CS4Mx: the CNN that sees, 16 frames, seed 1 (240,000 ticks) | .173 | .350 | .563 | .545 |  |  |  |  |

| The lives side by side, by stretches of 60,000 ticks: the food: dreamed ticks held from the first on (the finer count) (the means of six checkpoints; the exam) | 10,000 to 60,000 | 70,000 to 120,000 | 130,000 to 180,000 | 190,000 to 240,000 | 250,000 to 300,000 | 310,000 to 360,000 | 370,000 to 420,000 | 430,000 to 480,000 |
|---|---|---|---|---|---|---|---|---|
| OD4Mxx_s2: seed 2 | 2.36 | 3.38 | 4.01 | 4.24 | 4.25 | 4.60 | 4.63 | 4.72 |
| OD4Mxx_s1: seed 1 | 2.56 | 4.95 | 5.89 | 6.75 | 6.83 | 7.11 | 6.81 | 7.14 |
| vm-00144's OD4Mx: seed 1, its first run (240,000 ticks) | 2.68 | 4.78 | 5.77 | 6.41 |  |  |  |  |
| vm-00143's CS4Mx: the CNN that sees, 16 frames, seed 1 (240,000 ticks) | 4.01 | 6.49 | 8.42 | 8.28 |  |  |  |  |

| The lives side by side, by stretches of 60,000 ticks: the food held in most dreams for, whole ticks (the means of six checkpoints; the exam) | 10,000 to 60,000 | 70,000 to 120,000 | 130,000 to 180,000 | 190,000 to 240,000 | 250,000 to 300,000 | 310,000 to 360,000 | 370,000 to 420,000 | 430,000 to 480,000 |
|---|---|---|---|---|---|---|---|---|
| OD4Mxx_s2: seed 2 | 1.83 | 3.00 | 3.17 | 3.33 | 3.50 | 4.00 | 3.83 | 4.00 |
| OD4Mxx_s1: seed 1 | 2.17 | 4.17 | 4.83 | 6.17 | 6.00 | 6.17 | 5.83 | 6.33 |
| vm-00144's OD4Mx: seed 1, its first run (240,000 ticks) | 2.50 | 4.17 | 5.17 | 5.83 |  |  |  |  |
| vm-00143's CS4Mx: the CNN that sees, 16 frames, seed 1 (240,000 ticks) | 3.33 | 6.00 | 8.50 | 8.00 |  |  |  |  |

| The lives side by side, by stretches of 60,000 ticks: the food on its course: share of the true way gone (the means of six checkpoints; the exam) | 10,000 to 60,000 | 70,000 to 120,000 | 130,000 to 180,000 | 190,000 to 240,000 | 250,000 to 300,000 | 310,000 to 360,000 | 370,000 to 420,000 | 430,000 to 480,000 |
|---|---|---|---|---|---|---|---|---|
| OD4Mxx_s2: seed 2 | .423 | .677 | .757 | .823 | .816 | .823 | .828 | .843 |
| OD4Mxx_s1: seed 1 | .393 | .799 | .897 | .924 | .928 | .935 | .930 | .934 |
| vm-00144's OD4Mx: seed 1, its first run (240,000 ticks) | .433 | .791 | .884 | .905 |  |  |  |  |
| vm-00143's CS4Mx: the CNN that sees, 16 frames, seed 1 (240,000 ticks) | .654 | .873 | .926 | .936 |  |  |  |  |

| The lives side by side, by stretches of 60,000 ticks: the food on its course: off its heading by, px a tick (rms; less is better) (the means of six checkpoints; the exam) | 10,000 to 60,000 | 70,000 to 120,000 | 130,000 to 180,000 | 190,000 to 240,000 | 250,000 to 300,000 | 310,000 to 360,000 | 370,000 to 420,000 | 430,000 to 480,000 |
|---|---|---|---|---|---|---|---|---|
| OD4Mxx_s2: seed 2 | .475 | .543 | .532 | .543 | .553 | .531 | .505 | .515 |
| OD4Mxx_s1: seed 1 | .400 | .462 | .395 | .333 | .358 | .328 | .373 | .357 |
| vm-00144's OD4Mx: seed 1, its first run (240,000 ticks) | .413 | .463 | .444 | .388 |  |  |  |  |
| vm-00143's CS4Mx: the CNN that sees, 16 frames, seed 1 (240,000 ticks) | .499 | .341 | .201 | .207 |  |  |  |  |

| The lives side by side, by stretches of 60,000 ticks: the poison held at dreamed tick 8, every disc (the means of six checkpoints; the exam) | 10,000 to 60,000 | 70,000 to 120,000 | 130,000 to 180,000 | 190,000 to 240,000 | 250,000 to 300,000 | 310,000 to 360,000 | 370,000 to 420,000 | 430,000 to 480,000 |
|---|---|---|---|---|---|---|---|---|
| OD4Mxx_s2: seed 2 | .027 | .024 | .047 | .087 | .103 | .125 | .163 | .182 |
| OD4Mxx_s1: seed 1 | .024 | .051 | .137 | .222 | .278 | .316 | .352 | .349 |
| vm-00144's OD4Mx: seed 1, its first run (240,000 ticks) | .023 | .042 | .134 | .228 |  |  |  |  |
| vm-00143's CS4Mx: the CNN that sees, 16 frames, seed 1 (240,000 ticks) | .125 | .283 | .406 | .309 |  |  |  |  |

| The lives side by side, by stretches of 60,000 ticks: one tick of the world not slowed ahead: skill against copy (the means of six checkpoints; the exam) | 10,000 to 60,000 | 70,000 to 120,000 | 130,000 to 180,000 | 190,000 to 240,000 | 250,000 to 300,000 | 310,000 to 360,000 | 370,000 to 420,000 | 430,000 to 480,000 |
|---|---|---|---|---|---|---|---|---|
| OD4Mxx_s2: seed 2 | .084 | .113 | .119 | .119 | .103 | .121 | .123 | .129 |
| OD4Mxx_s1: seed 1 | .241 | .408 | .442 | .444 | .439 | .436 | .421 | .412 |
| vm-00144's OD4Mx: seed 1, its first run (240,000 ticks) | .239 | .388 | .419 | .421 |  |  |  |  |
| vm-00143's CS4Mx: the CNN that sees, 16 frames, seed 1 (240,000 ticks) | .260 | .395 | .400 | .385 |  |  |  |  |

| The exam's ruler and its floor (no model) | the food | the poison |
|---|---|---|
| A straight line through the last two frames: held in most dreams for, whole ticks | 10 | 12 |
| A straight line through the last two frames: held at dreamed tick 8 | .590 | .705 |
| The last frame held still: held at dreamed tick 8 | .008 | .018 |

- **Seed 2 is far behind seed 1 on the exam from the second stretch on.** At 190,000 to 240,000 ticks: the food at dreamed tick 8 in .178 of the cases against .347, 4.24 ticks against 6.41, the next frame .119 against .421. At 480,000 ticks seed 2 (.228, 4.72 ticks) has not reached where seed 1 was at 130,000 to 180,000 ticks (.289, 5.77).
- **The CNN with 16 frames on seed 1** is at .545 and 8.28 ticks at 190,000 to 240,000 ticks. No CNN was run on seed 2 in the slowed world; in the world not slowed the CNN that sees loses the same ten discs on seed 2 as the transformer does (section 3), so a part of seed 2's distance from the CNN of seed 1 is the seed's.
- On the exam's food discs under 9 px alone, seed 2 at its end (6.46 ticks, .339) is about where seed 1's larger discs were at 240,000 ticks (6.84, .367).
- **The sizes are not all of seed 2's distance from seed 1** (the reader's point; counted again). At 190,000 to 240,000 ticks seed 2 holds the discs like its own (under 9 px) for 5.28 ticks where seed 1 holds the discs like its own (9 px or more) for 6.84, and it holds the poison, whose sizes are no issue (its own poison discs are 5.3 and 7.4 px; the exam's lie between 5 and 8 px), for 3.90 ticks against 5.08.

**Do the two seeds swing together** (the plan's question)? No sign of it:

| Do two lives swing together: the correlation between two lives of a checkpoint's distance from its life's straight line over the stretch named (the exam) | the food held at dreamed tick 8: the correlation | the share of 20,000 shufflings with one as far from zero | the food's pace: the correlation | the share of shufflings |
|---|---|---|---|---|
| OD4Mxx_s2 and vm-00144's OD4Mx, over 130,000 to 240,000 ticks (12 checkpoints) | −0.51 | .095 | −0.30 | .345 |
| OD4Mxx_s2 and vm-00143's CS4Mx, over 130,000 to 240,000 ticks (12 checkpoints) | −0.29 | .369 | −0.19 | .541 |
| vm-00144's OD4Mx and vm-00143's CS4Mx, over 130,000 to 240,000 ticks (12 checkpoints) | 0.39 | .212 | 0.46 | .127 |

- Over 130,000 to 240,000 ticks a checkpoint's distance from its life's line correlates by −.51 between the seed-2 life and vm-00144's seed-1 life for the food at dreamed tick 8 (a shuffled order gives one as far from zero in about one case in ten) and by −.29 between seed 2 and the CNN of seed 1; vm-00144's seed-1 life and the CNN of seed 1 by +.39 (one shuffled order in five is as far from zero). So there is no sign that the two seeds swing together; twelve checkpoints cannot show that the swing vm-00144 found belongs to one seed.

### 6. The seed-1 life of 480,000 ticks (mine)

Written after the independent reading of sections 1 to 5, and read by a second independent reader, whose findings are worked in here: where a sentence was changed for them it says so, and the list is under Reproduction. The life is vm-00144's OD4Mx again and twice as long: seed 1, whose own food discs are 9.5 and 10.9 px, on the RTX 3090. Its first 240,000 ticks are a second run of that life. The readings are the plan's, as for seed 2; the plan gives its verdict on the seed-2 life and reads this one "beside it".

**On the exam, by its ticks.**

| OD4Mxx_s1: seed 1 by stretches of 60,000 ticks: the mean of six checkpoints (the exam) | 10,000 to 60,000 | 70,000 to 120,000 | 130,000 to 180,000 | 190,000 to 240,000 | 250,000 to 300,000 | 310,000 to 360,000 | 370,000 to 420,000 | 430,000 to 480,000 |
|---|---|---|---|---|---|---|---|---|
| The food held at dreamed tick 8, every disc | .046 | .223 | .296 | .373 | .386 | .416 | .374 | .411 |
| The food: dreamed ticks held from the first on (the finer count) | 2.56 | 4.95 | 5.89 | 6.75 | 6.83 | 7.11 | 6.81 | 7.14 |
| The food held in most dreams for, whole ticks | 2.17 | 4.17 | 4.83 | 6.17 | 6.00 | 6.17 | 5.83 | 6.33 |
| The food on its course: share of the true way gone | .393 | .799 | .897 | .924 | .928 | .935 | .930 | .934 |
| The food on its course: off its heading by, px a tick (rms; less is better) | .400 | .462 | .395 | .333 | .358 | .328 | .373 | .357 |
| The food on its course: its heading off by, degrees (rms; less is better) | 44.9 | 25.6 | 17.8 | 14.8 | 15.3 | 13.9 | 16.0 | 15.3 |
| The poison held at dreamed tick 8, every disc | .024 | .051 | .137 | .222 | .278 | .316 | .352 | .349 |
| The poison: dreamed ticks held from the first on (the finer count) | 2.82 | 3.69 | 4.49 | 5.22 | 5.73 | 6.07 | 6.44 | 6.49 |
| The poison held in most dreams for, whole ticks | 2.67 | 3.33 | 4.00 | 4.67 | 5.17 | 5.00 | 5.83 | 6.00 |
| The poison on its course: share of the true way gone | .113 | .284 | .442 | .574 | .660 | .700 | .739 | .760 |
| The poison on its course: its heading off by, degrees (rms; less is better) | 73.8 | 55.0 | 52.7 | 46.8 | 41.8 | 40.1 | 37.9 | 36.4 |
| One tick of the world not slowed ahead: skill against copy | .241 | .408 | .442 | .444 | .439 | .436 | .421 | .412 |

| OD4Mxx_s1: seed 1, the whole ticks held at each checkpoint, by stretch (reported, not read with a standard error) | 10,000 to 60,000 | 70,000 to 120,000 | 130,000 to 180,000 | 190,000 to 240,000 | 250,000 to 300,000 | 310,000 to 360,000 | 370,000 to 420,000 | 430,000 to 480,000 |
|---|---|---|---|---|---|---|---|---|
| The food held in most dreams for, whole ticks | 1, 2, 2, 2, 3, 3 | 3, 4, 4, 4, 5, 5 | 4, 5, 5, 5, 5, 5 | 6, 6, 6, 6, 7, 6 | 6, 6, 6, 6, 6, 6 | 6, 6, 6, 6, 7, 6 | 6, 6, 6, 5, 6, 6 | 7, 6, 6, 6, 6, 7 |
| The poison held in most dreams for, whole ticks | 2, 2, 3, 3, 3, 3 | 3, 3, 3, 3, 4, 4 | 4, 4, 4, 4, 4, 4 | 4, 4, 5, 5, 5, 5 | 5, 5, 5, 5, 6, 5 | 5, 5, 5, 5, 5, 5 | 6, 5, 6, 6, 6, 6 | 6, 6, 6, 6, 6, 6 |

| OD4Mxx_s1: seed 1 by the readings set before any life (the exam; a difference or a slope ± its standard error) | A: 190,000 to 240,000 ticks less 130,000 to 180,000 | A holds (better by more than two standard errors) | B: the last quarter (370,000 to 480,000) less the one before (250,000 to 360,000) | B holds | C: the slope for 100,000 ticks of a line through the last quarter's 24 checkpoints 5,000 ticks apart | the same through its 12 checkpoints 10,000 apart | the reading | E: 430,000 to 480,000 ticks less 190,000 to 240,000 |
|---|---|---|---|---|---|---|---|---|
| The food held at dreamed tick 8, every disc | .076 ± .017 | yes | −.008 ± .015 | no | .006 ± .024 | .044 ± .037 | a plateau | .039 ± .018 |
| The food: dreamed ticks held from the first on (the finer count) | 0.86 ± 0.19 | yes | 0.00 ± 0.14 | no | −0.06 ± 0.22 | 0.39 ± 0.36 | a plateau | 0.39 ± 0.19 |
| The food on its course: share of the true way gone | .027 ± .010 | yes | .000 ± .003 | no | −.003 ± .005 | .002 ± .008 | a plateau | .010 ± .005 |
| The food on its course: off its heading by, px a tick (rms; less is better) | −.061 ± .021 | yes | .022 ± .013 | no | .037 ± .022 | −.009 ± .031 | a plateau | .023 ± .015 |
| The food on its course: its heading off by, degrees (rms; less is better) | −3.1 ± 1.1 | yes | 1.0 ± 0.6 | no | 1.9 ± 1.0 | −0.1 ± 1.6 | a plateau | 0.6 ± 0.7 |
| The poison held at dreamed tick 8, every disc | .085 ± .020 | yes | .053 ± .010 | yes | .012 ± .015 | −.005 ± .017 | still learning, no rise read at its end | .127 ± .015 |
| The poison: dreamed ticks held from the first on (the finer count) | 0.74 ± 0.20 | yes | 0.57 ± 0.10 | yes | 0.29 ± 0.11 | 0.14 ± 0.17 | still rising at its end | 1.27 ± 0.15 |
| The poison on its course: share of the true way gone | .132 ± .036 | yes | .069 ± .012 | yes | .044 ± .010 | .034 ± .017 | still rising at its end | .186 ± .024 |
| The poison on its course: its heading off by, degrees (rms; less is better) | −6.0 ± 1.4 | yes | −3.8 ± 1.0 | yes | −3.7 ± 1.1 | −2.6 ± 1.6 | still rising at its end | −10.4 ± 1.4 |
| One tick of the world not slowed ahead: skill against copy | .002 ± .004 | no | −.021 ± .003 | no | −.019 ± .004 | −.016 ± .005 | getting worse | −.031 ± .004 |

| OD4Mxx_s1: seed 1 by quarters of its life, and the first stretch of 60,000 ticks whose mean is within two standard errors of the last quarter's (the exam) | 10,000 to 120,000 ticks | 130,000 to 240,000 ticks | 250,000 to 360,000 ticks | 370,000 to 480,000 ticks | within two standard errors of the last quarter from tick |
|---|---|---|---|---|---|
| The food held at dreamed tick 8, every disc | .135 | .334 | .401 | .393 | 180,001 |
| The food: dreamed ticks held from the first on (the finer count) | 3.75 | 6.32 | 6.97 | 6.97 | 180,001 |
| The poison held at dreamed tick 8, every disc | .038 | .179 | .297 | .350 | 360,001 |
| The poison: dreamed ticks held from the first on (the finer count) | 3.25 | 4.85 | 5.90 | 6.46 | 360,001 |

- **The food held at dreamed tick 8: "a plateau", by the plan's words.** By stretches of 60,000 ticks: .046, .223, .296, .373, .386, .416, .374, .411; by quarters .135, .334, .401, .393.
  - **A holds** (.076 ± .017). vm-00144's verdict for this seed, "still learning" at 240,000 ticks, repeats in a second run (vm-00144's own run: .057 ± .023).
  - **B does not hold** (the last quarter less the one before: −.008 ± .015) **and C does not** (the line through the last quarter's 24 checkpoints: .006 ± .024 for 100,000 ticks). By the plan that is "a plateau": the level is the last quarter's mean, .393, and the first stretch of 60,000 ticks within two standard errors of it is the one from 190,000 to 240,000 ticks (.373).
  - **E:** the last stretch less the one from 190,000 to 240,000 ticks is .039 ± .018: about two standard errors, and its earlier six hold a low checkpoint (below). So the second 240,000 ticks added about .03 to .04 over the whole exam; when, the stretches do not say (.386, .416, .374 and .411, where two runs of this life differ by up to .032 at one stretch). By size it is plainer (below): the discs of 9 px or more gained between the second quarter and the third.
  - **What this "plateau" can exclude:** B is −.008 ± .015, so a step of the size of seed 2's (.019 ± .010) lies 1.8 standard errors above what was seen: just inside two, and not ruled out. The two seeds' steps differ by .028 ± .018.
- **The finer count of the ticks held says the same:** 6.75 ticks at 190,000 to 240,000 ticks, then 6.83, 7.11, 6.81 and 7.14; by quarters 3.75, 6.32, 6.97 and 6.97 (B 0.00 ± 0.14, C −0.06 ± 0.22, E 0.39 ± 0.19). The whole ticks held are 6 at 25 of the 30 checkpoints from 190,000 ticks on (7 at four, 5 at one).
- **On its course** the food goes .924 to .935 of its true way from 190,000 ticks on, and its heading is no finer at the end than at 190,000 to 240,000 ticks (off by .357 px a tick against .333).
- **The poison is still learning.** It is held at dreamed tick 8 in .222, .278, .316, .352 and .349 of the cases from 190,000 ticks on: B holds (.053 ± .010) and C does not (.012 ± .015), "still learning, no rise read at its end". By the finer count (5.22 ticks, then 5.73, 6.07, 6.44 and 6.49) both hold (B 0.57 ± 0.10; C 0.29 ± 0.11 for 100,000 ticks), and a poison disc on its course goes .574 of its true way at 190,000 to 240,000 ticks and .760 at the end.
- **The next frame of the exam's discs gets worse** (below): skill against copy .444 at 190,000 to 240,000 ticks, then .439, .436, .421 and .412. B is −.021 ± .003 and the line through the last quarter falls by .019 ± .004 for 100,000 ticks: "getting worse", by the plan's words.

**How firm the plateau is** (the counts that section 2 makes for seed 2).

| The last quarter less the one before by the exam's 16 worlds (each world: two discs of the kind and 16 starts; the worlds as the sample) | the difference ± its standard error over the 16 worlds | worlds where the last quarter is the better | worlds where it is the worse | the middle 95 in a hundred of the difference when the 16 worlds are drawn again (20,000 draws) |
|---|---|---|---|---|
| OD4Mxx_s1: seed 1: the food held at dreamed tick 8 | −.008 ± .011 | 6 | 9 | −.028 to .013 |
| OD4Mxx_s1: seed 1: the poison held at dreamed tick 8 | .053 ± .012 | 13 | 3 | .030 to .076 |

| The seed-1 life's food held at dreamed tick 8 on the working exam: is there a rise, by a line and by ranks (the checkpoints 10,000 ticks apart; added after the independent reading) | the slope for 100,000 ticks ± its standard error | in standard errors | the rank correlation of a checkpoint's number with its tick | the share of 20,000 shuffled orders with one at least as large |
|---|---|---|---|---|
| The second half: 24 checkpoints from 250,000 ticks | .007 ± .011 | 0.61 | 0.21 | .155 |
| From 310,000 ticks: 18 checkpoints | −.002 ± .019 | −0.12 | −0.05 | .572 |
| The last quarter: 12 checkpoints from 370,000 ticks | .044 ± .037 | 1.17 | 0.22 | .243 |

- **By the exam's worlds** the last quarter is no better than the one before: −.008 ± .011 for the food (6 worlds better, 9 worse). The poison: .053 ± .012 (13 better, 3 worse).
- **Disc by disc** (the exam's 32 food discs as the sample, the finer count; the last row of the table of the four groups, below): the second half's step is 0.00 ± 0.10 ticks (15 discs up, 17 down), and what the second 240,000 ticks added is 0.39 ± 0.15 ticks (23 up, 9 down).
- **By a line and by ranks** no rise can be read in the second half: .007 ± .011 for 100,000 ticks through its 24 checkpoints (a rank correlation of .21 between a checkpoint's number and its tick; about one shuffled order in six has as much), and −.002 ± .019 from 310,000 ticks on.
- **What the second 240,000 ticks added, counted several ways** (found by the second reader, counted again):

| Seed 1: what the second 240,000 ticks added to the exam's food held at dreamed tick 8, counted several ways (the second reader's count, made again) | the difference ± its standard error | in standard errors | the discs |
|---|---|---|---|
| E as the plan sets it: 430,000 to 480,000 ticks less 190,000 to 240,000 (six checkpoints each) | .039 ± .018 | 2.2 |  |
| The same without the checkpoint at 240,000 ticks (six less five) | .027 ± .014 | 1.9 |  |
| The second half's 24 checkpoints less 190,000 to 240,000 ticks | .024 ± .015 | 1.6 |  |
| 370,000 to 420,000 ticks less 190,000 to 240,000 | .001 ± .025 | 0.1 |  |
| The plan's later six less both runs' checkpoints at 190,000 to 240,000 ticks (twelve) | .052 ± .016 | 3.2 |  |
| E disc by disc (each disc's mean over the six checkpoints; the exam's 32 food discs as the sample) | .039 ± .013 | 2.9 | 23 up, 8 down |

| Seed 1: the stretches from 190,000 ticks on with the spread of their six checkpoints, and the checkpoint at 240,000 ticks (the second reader's count, made again) | 190,000 to 240,000 ticks | 250,000 to 300,000 | 310,000 to 360,000 | 370,000 to 420,000 | 430,000 to 480,000 | the checkpoint at 240,000 ticks | its place among the 30 checkpoints from 190,000 ticks on, from the lowest | the other five of its stretch | on the exam of small discs, the finer count: the checkpoint at 240,000 ticks | the other five of its stretch |
|---|---|---|---|---|---|---|---|---|---|---|
| The food held at dreamed tick 8: the mean ± its standard error | .373 ± .013 | .386 ± .008 | .416 ± .009 | .374 ± .022 | .411 ± .012 | .312 | 2 | .361 to .402 | 5.61 | 6.45 to 7.02 |

  - The checkpoint at 240,000 ticks is the second lowest of the 30 from 190,000 ticks on (.312, where the other five of its stretch have .361 to .402). Without it E is .027 ± .014; against the whole second half the stretch from 190,000 to 240,000 ticks is behind by .024 ± .015, and against the stretch from 370,000 to 420,000 ticks by .001 ± .025.
  - What speaks for a gain: disc by disc it is .039 ± .013 (23 of the exam's 32 food discs up, 8 down), and with both runs' checkpoints at 190,000 to 240,000 ticks as the earlier twelve .052 ± .016.
- **Neighbouring checkpoints go against each other,** so the standard errors are not too small by that count (section 2's count for seed 2; added by the second reader):

| Do neighbouring checkpoints of the seed-1 life go together: the correlation of a checkpoint's distance from the line with the next one's, the food held at dreamed tick 8 (section 2's count for seed 2; the second reader's count, made again) | the second half's 24 checkpoints | the share of 20,000 shuffled orders with one as negative | the quarter from 250,000 to 360,000 ticks | the last quarter | the last quarter's 24 checkpoints 5,000 ticks apart | B with neighbours taken in pairs (six a quarter) ± its standard error |
|---|---|---|---|---|---|---|
| The seed-1 life | −0.41 | .025 | −0.66 | −0.60 | −0.13 | −.008 ± .014 |

  - A checkpoint's distance from the second half's line correlates by −.41 with the next one's (−.66 and −.60 inside the two quarters; −.13 over the last quarter's checkpoints 5,000 ticks apart). With neighbours taken in pairs B is −.008 ± .014.
- **Two exams of other discs say the same** (the spare seeds 3001 and 3002, the 24 checkpoints of the second half; the plan set that reading for seed 2 only):

| OD4Mxx_s1 on exams of other discs, its second half (the project's own scoring; the spare seeds are neither the working set nor the final set) | the food held at dreamed tick 8: the quarter from 250,000 to 360,000 ticks, then the last | the food held at dreamed tick 8: B, the last quarter less the one before ± its standard error | the food held at dreamed tick 8: B holds | the food held at dreamed tick 8: the slope for 100,000 ticks through the last quarter's 12 checkpoints ± its standard error | the food: dreamed ticks held from the first on (the finer count): the quarter from 250,000 to 360,000 ticks, then the last | the food: dreamed ticks held from the first on (the finer count): B, the last quarter less the one before ± its standard error | the food: dreamed ticks held from the first on (the finer count): B holds | the food: dreamed ticks held from the first on (the finer count): the slope for 100,000 ticks through the last quarter's 12 checkpoints ± its standard error | the poison held at dreamed tick 8: the quarter from 250,000 to 360,000 ticks, then the last | the poison held at dreamed tick 8: B, the last quarter less the one before ± its standard error | the poison held at dreamed tick 8: B holds | the poison held at dreamed tick 8: the slope for 100,000 ticks through the last quarter's 12 checkpoints ± its standard error | the poison: dreamed ticks held from the first on (the finer count): the quarter from 250,000 to 360,000 ticks, then the last | the poison: dreamed ticks held from the first on (the finer count): B, the last quarter less the one before ± its standard error | the poison: dreamed ticks held from the first on (the finer count): B holds | the poison: dreamed ticks held from the first on (the finer count): the slope for 100,000 ticks through the last quarter's 12 checkpoints ± its standard error | next frame: skill against copy: the quarter from 250,000 to 360,000 ticks, then the last | next frame: skill against copy: B, the last quarter less the one before ± its standard error | next frame: skill against copy: B holds | next frame: skill against copy: the slope for 100,000 ticks through the last quarter's 12 checkpoints ± its standard error |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| The working exam (seed 1001) | .401, then .393 | −.008 ± .015 | no | .044 ± .037 | 6.97, then 6.97 | 0.00 ± 0.14 | no | 0.39 ± 0.36 | .297, then .350 | .053 ± .010 | yes | −.005 ± .017 | 5.90, then 6.46 | 0.57 ± 0.10 | yes | 0.14 ± 0.17 | .438, then .417 | −.021 ± .003 | no | −.016 ± .005 |
| A spare exam (seed 3001) | .384, then .395 | .010 ± .017 | no | .065 ± .038 | 6.91, then 6.96 | 0.05 ± 0.15 | no | 0.53 ± 0.33 | .257, then .300 | .042 ± .012 | yes | .024 ± .023 | 5.57, then 5.98 | 0.41 ± 0.10 | yes | 0.15 ± 0.21 | .428, then .411 | −.017 ± .002 | no | −.012 ± .004 |
| A spare exam (seed 3002) | .442, then .433 | −.009 ± .014 | no | .044 ± .029 | 7.43, then 7.43 | −0.01 ± 0.13 | no | 0.46 ± 0.29 | .323, then .365 | .041 ± .014 | yes | .046 ± .026 | 6.20, then 6.63 | 0.42 ± 0.13 | yes | 0.54 ± 0.21 | .457, then .436 | −.021 ± .002 | no | −.013 ± .004 |
| The two spare exams together (the mean of the two at each checkpoint) | .413, then .414 | .001 ± .014 | no | .055 ± .031 | 7.17, then 7.19 | 0.02 ± 0.14 | no | 0.50 ± 0.30 | .290, then .332 | .042 ± .012 | yes | .035 ± .022 | 5.89, then 6.31 | 0.42 ± 0.11 | yes | 0.34 ± 0.19 | .442, then .423 | −.019 ± .002 | no | −.012 ± .004 |

| The end of the seed-1 life counted other ways: the food held at dreamed tick 8 (added after the independent reading) | B: the last quarter less the one before ± its standard error (the checkpoints) | B in standard errors | B for 100,000 ticks (the quarters are 120,000 ticks apart) | the slope for 100,000 ticks through the quarter's 12 checkpoints ± | B over the exam's food discs ± (the discs as the sample) | the discs | B over the exam's worlds ± (the worlds as the sample) | the worlds |
|---|---|---|---|---|---|---|---|---|
| The working exam (seed 1001) | −.008 ± .015 | −0.54 | −.007 | .044 ± .037 | −.008 ± .011 | 15 up, 17 down | −.008 ± .011 | 6 up, 9 down |
| A spare exam (seed 3001) | .010 ± .017 | 0.63 | .009 | .065 ± .038 | .010 ± .011 | 20 up, 11 down | .010 ± .014 | 11 up, 5 down |
| A spare exam (seed 3002) | −.009 ± .014 | −0.67 | −.008 | .044 ± .029 | −.009 ± .007 | 9 up, 21 down | −.009 ± .007 | 6 up, 8 down |
| The three exams together (their mean at each checkpoint; their discs and worlds pooled) | −.002 ± .014 | −0.16 | −.002 | .051 ± .033 | −.002 ± .006 | 44 up, 49 down | −.002 ± .006 | 23 up, 22 down |

  - The last quarter less the one before is .010 ± .017 and −.009 ± .014 at dreamed tick 8 (.384, then .395; .442, then .433) and 0.05 ± 0.15 and −0.01 ± 0.13 ticks of the finer count: B holds on none of the three exams. Over the three together it is −.002 ± .014 by the checkpoints, and −.002 ± .006 with their 96 food discs as the sample (44 up, 49 down).
  - The poison's step repeats on both (.042 ± .012 and .041 ± .014 at dreamed tick 8), and so does the fall of the next frame (−.017 ± .002 and −.021 ± .002).
  - A line through the last quarter's 12 checkpoints rises on each of the three exams by less than two of its standard errors (.044 ± .037, .065 ± .038 and .044 ± .029 for 100,000 ticks). The same sign three times is not three findings:

| Do the three exams share a life's checkpoints: the correlation between two exams of a checkpoint's distance from its exam's straight line over the second half (24 checkpoints; added after the lives) | the working exam and the spare exam 3001 | the working exam and the spare exam 3002 | the two spare exams | a checkpoint's distance from the working exam's line (rms) |
|---|---|---|---|---|
| OD4Mxx_s2: the food held at dreamed tick 8 | 0.33 | 0.59 | 0.17 | .023 |
| OD4Mxx_s2: the poison held at dreamed tick 8 | −0.15 | 0.12 | 0.35 | .015 |
| OD4Mxx_s1: the food held at dreamed tick 8 | 0.91 | 0.79 | 0.77 | .037 |
| OD4Mxx_s1: the poison held at dreamed tick 8 | 0.59 | 0.19 | 0.62 | .023 |

  - **The three exams share the life's checkpoints.** A checkpoint that is low on one exam is low on the others: its distance from its exam's line correlates by .77 to .91 between two exams for the food at dreamed tick 8 (seed 2's three exams: .17 to .59). So the spare exams say that the reading does not hang on the working exam's 32 discs; they do not add checkpoints, and the standard errors above are each of the same 24.
- **What the three exams together still cannot exclude** is what one cannot: a step of about .02 a quarter.

**Where it levels off** (curves through the 48 checkpoints: a description after the fact, as in section 2).

| A curve with a level through a life's 48 checkpoints, in two families (least squares; a description after the fact, not a reading of the plan) | the mean of the last quarter | the rest shrinks by the same share in every tick: the level of the best curve | the levels of the curves of that family that fit nearly as well | that family's best curve misses a checkpoint by (rms) | the rest shrinks ever more slowly (a power of the ticks): the level of the best curve | the levels of the curves of that family that fit nearly as well | that family's best curve misses a checkpoint by (rms) |
|---|---|---|---|---|---|---|---|
| OD4Mxx_s1: the food held at dreamed tick 8 | .393 | .414 | .401 to .430 | .0340 | none | .933 to no upper end | .0437 |
| OD4Mxx_s1: the food: dreamed ticks held from the first on (the finer count) | 6.97 | 7.11 | 7.02 to 7.22 | .302 | 17.11 | 11.27 to no upper end | .429 |
| OD4Mxx_s1: the poison held at dreamed tick 8 | .350 | .559 | .465 to .749 | .0264 | none | 2.256 to no upper end | .0537 |

- For the food at dreamed tick 8 the family with a level in reach puts it at .414 (.401 to .430) and fits better than the family that has none (its best curve misses a checkpoint by .034, the other's by .044); for the finer count it gives 7.11 ticks (7.02 to 7.22). On seed 2 the two families fitted alike (section 2).
- For the poison the first family gives a level of about .56 (.47 to .75), far above where the life is (.350); the other has none in reach.

**The next frame gets worse where nothing moves** (added after the lives).

| OD4Mxx_s1: seed 1: the exam's next frame by the kind of thing, by stretches of 60,000 ticks (added after the lives) | 10,000 to 60,000 | 70,000 to 120,000 | 130,000 to 180,000 | 190,000 to 240,000 | 250,000 to 300,000 | 310,000 to 360,000 | 370,000 to 420,000 | 430,000 to 480,000 | B: the last quarter less the one before ± its standard error | E: 430,000 to 480,000 ticks less 190,000 to 240,000 ± |
|---|---|---|---|---|---|---|---|---|---|---|
| The whole frame: skill against copy | .241 | .408 | .442 | .444 | .439 | .436 | .421 | .412 | −.021 ± .003 | −.031 ± .004 |
| The food discs' pixels: skill against copy | .559 | .780 | .826 | .846 | .848 | .850 | .846 | .845 | −.004 ± .002 | −.001 ± .003 |
| The poison discs' pixels: skill against copy | .233 | .397 | .452 | .477 | .486 | .482 | .478 | .475 | −.007 ± .005 | −.002 ± .008 |
| The dots' pixels: skill against copy | .244 | .253 | .247 | .241 | .240 | .241 | .234 | .236 | −.006 ± .002 | −.006 ± .002 |
| The rest of the frame, where copying the last frame is exact: the error, grey levels a pixel (rms; less is better) | 7.56 | 6.87 | 6.73 | 6.96 | 7.10 | 7.22 | 7.43 | 7.62 | 0.37 ± 0.06 | 0.66 ± 0.06 |

| The exam's next frame by world (skill against copy over a world's 16 starts; found by the independent reader, counted again) | 10,000 to 60,000 | 70,000 to 120,000 | 130,000 to 180,000 | 190,000 to 240,000 | 250,000 to 300,000 | 310,000 to 360,000 | 370,000 to 420,000 | 430,000 to 480,000 | B: the last quarter less the one before ± its standard error |
|---|---|---|---|---|---|---|---|---|---|
| OD4Mxx_s1, the 6 worlds whose food discs are both up to 9.53 px | .161 | .347 | .377 | .375 | .363 | .358 | .339 | .321 | −.030 ± .005 |
| OD4Mxx_s1, the 10 worlds with a food disc of 9.84 px or more | .286 | .446 | .481 | .486 | .487 | .483 | .471 | .467 | −.016 ± .003 |

- On the food discs' own pixels the next frame is level through the second half (skill .846 at 190,000 to 240,000 ticks and .845 at the end), and on the poison discs' (.477 and .475).
- **What grows is the error on the rest of the frame,** the pixels of no disc and no dot in the last frame or the next, where copying the last frame is exact: 6.96 grey levels a pixel at 190,000 to 240,000 ticks, then 7.10, 7.22, 7.43 and 7.62 (E 0.66 ± 0.06). It was lowest at 130,000 to 180,000 ticks (6.73).
- It costs more in the exam's worlds with smaller food discs: in the 6 worlds whose food discs are both up to 9.53 px the next frame's skill goes from .375 at 190,000 to 240,000 ticks to .321 at the end (B −.030 ± .005), in the 10 worlds with a food disc of 9.84 px or more from .486 to .467 (−.016 ± .003).
- **By the number of a world's food discs under 9 px** (the second reader's count, made again):

| Seed 1: the exam's next frame by the number of a world's food discs under 9 px (skill against copy; the second reader's count, made again) | 190,000 to 240,000 ticks | 250,000 to 360,000 ticks | 370,000 to 480,000 ticks | 430,000 to 480,000 ticks | E: 430,000 to 480,000 ticks less 190,000 to 240,000 ± its standard error (the group's worlds as the sample) | worlds worse at the end | B: the last quarter less the one before ± (the checkpoints as the sample) |
|---|---|---|---|---|---|---|---|
| The 6 worlds with no food discs under 9 px | .486 | .491 | .476 | .477 | −.009 ± .005 | 5 of 6 | −.015 ± .003 |
| The 6 worlds with one food disc under 9 px | .430 | .417 | .398 | .392 | −.037 ± .007 | 6 of 6 | −.020 ± .003 |
| The 4 worlds with two food discs under 9 px | .404 | .391 | .357 | .346 | −.058 ± .012 | 4 of 4 | −.033 ± .005 |

| Seed 1: a world's change of next-frame skill from 190,000 to 240,000 ticks to 430,000 to 480,000 and its smaller food disc (16 worlds) | the rank correlation of the change with the radius of the world's smaller food disc | of the squared error added between the two stretches, the share in the 10 worlds with a food disc under 9 px |
|---|---|---|
| The 16 worlds of the exam | 0.89 | 0.91 |

  - From 190,000 to 240,000 ticks to the end the next frame falls by .009 ± .005 in the 6 worlds with no food disc under 9 px, by .037 ± .007 in the 6 with one and by .058 ± .012 in the 4 with two. A world's fall goes with the radius of its smaller food disc (a rank correlation of .89 over the 16 worlds), and .91 of the squared error added lies in the 10 worlds with a food disc under 9 px.
- Seed 2 has no such rise (8.59 grey levels on the rest of the frame at 190,000 to 240,000 ticks, 8.64 at the end).
- **By its distance from the nearest disc** (a scratch count, `rest145.py`: one dreamed tick from the exam's regular starts at four checkpoints of the life): within 2 px of a disc (381 px a frame) the error is 12.8 grey levels a pixel at 180,000 ticks and 15.9 at 480,000; from 2 to 5 px away 4.7 and 5.6; further away 5.5 and 5.9.
- **Half of the added error is at the rims of the food discs smaller than the life's own** (`rims145.py`: the same dreamed tick, the rest's pixels up to 2 px from each disc's shape). I first dreamed four checkpoints; the second reader dreamed all 36 from 130,000 ticks on and found that my four overstate the growth (the first is a high checkpoint of its stretch and the last the lowest of the life). By stretches of six checkpoints, their dreams read with my masks:

| Seed 1: the next frame's rims by stretches of six checkpoints, one dreamed tick at each of the 36 checkpoints from 130,000 ticks on (the second reader's dreams, which equal mine at the four checkpoints I dreamed: yes; my masks; the rest's pixels up to 2 px from a disc's shape) | 130,000 to 180,000 ticks | 190,000 to 240,000 ticks | 250,000 to 300,000 ticks | 310,000 to 360,000 ticks | 370,000 to 420,000 ticks | 430,000 to 480,000 ticks | 430,000 to 480,000 ticks less 190,000 to 240,000 ± its standard error | vm-00144's run: 130,000 to 180,000 ticks | vm-00144's run: 190,000 to 240,000 ticks |
|---|---|---|---|---|---|---|---|---|---|
| The rims of the 14 food discs under 9 px: the error, grey levels a pixel (rms) | 18.3 | 18.9 | 19.3 | 20.2 | 21.6 | 22.8 | 4.0 ± 0.4 | 20.5 | 21.2 |
| The rims of the 14 food discs under 9 px: the dreamed grey less the real one, the mean | 4.5 | 4.8 | 5.0 | 5.5 | 6.3 | 7.0 | 2.2 ± 0.2 | 5.7 | 6.1 |
| The rims of the 18 food discs of 9 px or more: the error (rms) | 13.1 | 13.5 | 12.8 | 13.1 | 13.3 | 13.4 | −0.1 ± 0.2 | 14.4 | 14.4 |
| The rims of the poison discs: the error (rms) | 10.9 | 11.3 | 11.5 | 11.9 | 11.8 | 12.1 | 0.8 ± 0.2 | 12.1 | 12.5 |
| The exam of small discs, the first dreamed tick: the painted radius less the real one, px | .217 | .238 | .231 | .255 | .279 | .324 | .087 ± .011 | .267 | .292 |
| The whole frame: skill against copy (this dream) | .442 | .444 | .439 | .436 | .421 | .412 | −.031 ± .004 | .419 | .421 |

| Seed 1: of the squared error that the rest of the frame added between 190,000 to 240,000 ticks and 430,000 to 480,000, where it lies (the same dreams) | at the rims of the food discs under 9 px | at the rims of the food discs of 9 px or more | at the rims of the poison discs | further than 2 px from every disc |
|---|---|---|---|---|
| The share | 0.50 | −0.01 | 0.10 | 0.43 |

  - At the rims of the exam's 14 food discs under 9 px the error is 18.3 grey levels a pixel at 130,000 to 180,000 ticks, then 18.9, 19.3, 20.2, 21.6 and 22.8 (4.0 ± 0.4 more at the end than at 190,000 to 240,000 ticks). The dreamed grey there is above the real one by 4.8 levels at 190,000 to 240,000 ticks and by 7.0 at the end, where the background is 21 and a food disc 94: the dream paints disc on background.
  - At the rims of the 18 food discs of 9 px or more nothing is added (13.5, then 13.4: −0.1 ± 0.2), at the poison discs' a little (11.3, then 12.1: 0.8 ± 0.2).
  - Of the squared error that the rest of the frame added between 190,000 to 240,000 ticks and the end, .50 lies at the smaller food discs' rims, .10 at the poison discs', none at the larger food discs', and .43 further than 2 px from every disc.
- **The four checkpoints disc by disc** (my own dreams; they show that every one of the 14 smaller discs is concerned, and they overstate the size of the growth):

| Seed 1: whose rims the exam's next frame is wrong at (a scratch count: one dreamed tick from the exam's regular starts at four checkpoints; the rest's pixels at most 2 px from a disc's shape; the background's grey is 21, a food disc's 94; added after the lives) | discs | pixels a frame | the error at 180,000 ticks, grey levels a pixel (rms) | at 240,000 | at 360,000 | at 480,000 | the dreamed grey less the real one, the mean: at 180,000 ticks | at 240,000 | at 360,000 | at 480,000 | 480,000 less 180,000, the error ± its standard error (a disc's 16 starts together; the discs as the sample) | discs worse at 480,000 than at 180,000 | of the squared error the rest added between 180,000 and 480,000 ticks, the share | 480,000 less 240,000, the error ± its standard error | discs worse at 480,000 than at 240,000 | of the squared error the rest added between 240,000 and 480,000 ticks, the share |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| The rest's pixels up to 2 px from the food discs under 9 px | 14 | 93 | 17.3 | 19.6 | 20.3 | 23.5 | 4.1 | 5.2 | 5.5 | 7.4 | 6.1 ± 0.6 | 14 of 14 | 0.45 | 3.8 ± 0.5 | 14 of 14 | 0.44 |
| The rest's pixels up to 2 px from the food discs of 9 px or more | 18 | 137 | 11.6 | 13.7 | 12.9 | 13.7 | 1.7 | 2.5 | 2.2 | 2.4 | 2.2 ± 0.4 | 16 of 18 | 0.14 | 0.0 ± 0.3 | 11 of 18 | 0.00 |
| The rest's pixels up to 2 px from the poison discs | 32 | 158 | 10.8 | 11.0 | 11.8 | 12.1 | 1.5 | 1.5 | 1.8 | 1.8 | 0.8 ± 0.5 | 20 of 32 | 0.09 | 0.8 ± 0.4 | 20 of 32 | 0.11 |
| The rest of the frame, all of it |  | 3189 | 6.6 | 7.0 | 7.2 | 7.8 |  |  |  |  |  |  | 1.00 |  |  | 1.00 |

  - At the smaller food discs' rims 17.3 grey levels a pixel at 180,000 ticks, 19.6 at 240,000, 20.3 at 360,000 and 23.5 at 480,000 (6.1 ± 0.6 more, at every one of the 14 discs), where the stretches around the first and the last have 18.3 and 22.8.
- **The life paints a small new food disc larger at the first dreamed tick late in its life than early.** On the exam of small discs the painted radius is above the real one by .217, .238, .231, .255, .279 and .324 px by stretches of six checkpoints from 130,000 ticks on (the same dreams; .087 ± .011 more at the end than at 190,000 to 240,000 ticks). Between the two checkpoints I had painted (the tables are below): .083 ± .007 px more on the exam of small discs (every one of its 32 discs), .093 ± .012 on the working exam's 14 discs under 9 px, and not on its larger discs (−.013 ± .010 and .004 ± .008).
- **vm-00144's run of this seed stood at 190,000 to 240,000 ticks about where this run ends** (found by the second reader): the smaller discs' rims at 21.2 grey levels a pixel (this run then 18.9, at its end 22.8), the small discs painted .292 px too large at the first dreamed tick (.238, then .324), the next frame's skill .421 (.444, then .412). So "getting worse" is this life's course, not a level that the age sets.
- So about half of what the exam's next frame lost through the second half lies at the edge of the food discs smaller than the life's own, which the life repaints toward its own size sooner than before. That the repainting makes the loss is a reading: both are counted at the same dreamed tick on the same starts. The other half (further than 2 px from every disc, and the poison discs' rims) is not accounted for by it.

**Two runs of seed 1** (the plan's reading: the new life's first 24 checkpoints against vm-00144's OD4Mx at the same ticks).

| Two runs of seed 1: the new life's first 240,000 ticks less vm-00144's OD4Mx at the same checkpoints (the exam) | the difference of the means over 10,000 to 60,000 | the difference of the means over 70,000 to 120,000 | the difference of the means over 130,000 to 180,000 | the difference of the means over 190,000 to 240,000 | at a checkpoint, the mean difference without its sign | the largest | the mean difference over 130,000 to 240,000 ticks ± its standard error |
|---|---|---|---|---|---|---|---|
| The food held at dreamed tick 8, every disc | −.003 | .032 | .007 | .026 | .032 | .121 | .016 ± .014 |
| The food: dreamed ticks held from the first on (the finer count) | −0.12 | 0.17 | 0.12 | 0.34 | 0.30 | 1.23 | 0.23 ± 0.12 |
| The food on its course: share of the true way gone | −.040 | .009 | .013 | .019 | .028 | .091 | .016 ± .005 |
| The food on its course: off its heading by, px a tick (rms; less is better) | −.013 | −.001 | −.049 | −.054 | .044 | .150 | −.052 ± .011 |
| The food on its course: its heading off by, degrees (rms; less is better) | 4.0 | 1.2 | −2.4 | −2.6 | 3.1 | 9.0 | −2.5 ± 0.6 |
| The poison held at dreamed tick 8, every disc | .001 | .009 | .003 | −.006 | .010 | .039 | −.002 ± .006 |
| The poison: dreamed ticks held from the first on (the finer count) | 0.03 | 0.23 | 0.18 | 0.14 | 0.18 | 0.43 | 0.16 ± 0.05 |
| The poison on its course: share of the true way gone | .009 | .044 | .021 | .014 | .031 | .089 | .017 ± .011 |
| The poison on its course: its heading off by, degrees (rms; less is better) | −1.1 | −6.1 | −0.4 | −0.4 | 3.1 | 10.3 | −0.4 ± 0.9 |
| One tick of the world not slowed ahead: skill against copy | .002 | .020 | .022 | .023 | .020 | .033 | .022 ± .001 |

| Do two lives swing together: the correlation between two lives of a checkpoint's distance from its life's straight line over the stretch named (the exam) | the food held at dreamed tick 8: the correlation | the share of 20,000 shufflings with one as far from zero | the food's pace: the correlation | the share of shufflings |
|---|---|---|---|---|
| OD4Mxx_s1 and vm-00144's OD4Mx, over 130,000 to 240,000 ticks (12 checkpoints) | 0.15 | .639 | 0.46 | .132 |
| OD4Mxx_s1 and vm-00143's CS4Mx, over 130,000 to 240,000 ticks (12 checkpoints) | −0.39 | .205 | −0.12 | .717 |
| OD4Mxx_s2 and OD4Mxx_s1, over 130,000 to 240,000 ticks (12 checkpoints) | 0.24 | .452 | −0.18 | .585 |
| OD4Mxx_s2 and OD4Mxx_s1, over 250,000 to 480,000 ticks (24 checkpoints) | 0.20 | .361 | 0.22 | .303 |

- **By stretches of 60,000 ticks the two runs differ by up to .032 in the food held at dreamed tick 8** (the new run less vm-00144's: −.003, .032, .007 and .026) and by up to 0.34 ticks of the finer count; at one checkpoint by .032 on average and by .121 at most.
- **Over 130,000 to 240,000 ticks the new run is ahead in three numbers by more than their spread:** the exam's next frame (.022 ± .001), the food's heading (finer by .052 ± .011 px a tick) and the food's pace (.016 ± .005). In the food held at dreamed tick 8 it is not (.016 ± .014), and not in the poison (−.002 ± .006). Twelve checkpoints of two lives: the two runs are not two samples of anything but themselves.
- **The new run does not share the swing of the three earlier lives of its seed; whether two runs swing together, twelve checkpoints cannot say.**

| Does the new run of seed 1 share the swing of the three earlier lives of its seed: the correlation between two lives of a checkpoint's distance from its life's straight line, the food held at dreamed tick 8 over 130,000 to 240,000 ticks (12 checkpoints; the second reader's count, made again) | with vm-00144's run (the window of 16 ticks) | with vm-00144's life with the window of 8 ticks | with vm-00143's CNN with 16 frames | the mean of the three | the middle 95 in a hundred of that mean over 20,000 shuffled orders of the new run | the 95 in a hundred interval of the first correlation alone (12 checkpoints) |
|---|---|---|---|---|---|---|
| The seed-1 life of 480,000 ticks (its first 240,000) | 0.15 | −0.25 | −0.39 | −0.16 | −0.45 to 0.47 | −0.46 to 0.67 |
| The three earlier lives among themselves (the two transformers; each with the CNN) | 0.36 | 0.39 | 0.59 | 0.45 |  |  |

  - A checkpoint's distance from its life's line correlates by +.15 between the two runs for the food at dreamed tick 8 (two shuffled orders in three are as far from zero) and by +.46 for the food's pace (about one in eight). Over 12 checkpoints +.15 has an interval from −.46 to +.67, which holds vm-00144's .45: I had written "the two runs do not swing together", which this cannot show (found by the second reader).
  - With the three earlier lives of this seed the new run correlates by +.15, −.25 (the window of 8 ticks) and −.39 (the CNN): a mean of −.16, where those three have .36, .39 and .59 among themselves (a mean of .45) and shuffled orders of the new run give −.45 to +.47. So the swing that vm-00144 read among the lives of seed 1 does not show again in a fourth life; that is all that can be said.
- **Seeds 1 and 2:** +.24 over 130,000 to 240,000 ticks and +.20 over the 24 checkpoints of the second half (a shuffled order is as far from zero in .45 and .36 of the cases): no sign that the two seeds swing together, as section 5 found with vm-00144's run.

**By the size of the disc: seed 1 too goes on learning only the sizes near its own.** Seed 1's own food discs are 9.5 and 10.9 px. The exam's 32 food discs in four groups: 8 of 8.0 to 8.5 px, a pixel and more under its smaller disc; 6 of 8.5 to 9 px; 8 of 9.08 to 9.53 px, about its smaller disc's size; 10 of 9.84 px and more, between its two discs and up to its larger.

![The seed-1 life by the size of the disc](images/seed1.png)

*Left: the seed-1 life of 480,000 ticks by its ticks, the exam's food discs in four groups by their radius (a dot a checkpoint, a line the mean of six); dashed: vm-00144's run of the same seed. Right: the exams of one food size each (section 3), the dreamed ticks held of the first 8 by the same life at 240,000 ticks (hollow) and at 480,000 (filled); dashed: a ruler; the squares with a line at 8.8 and 11.8 px: the mean and the range of six checkpoints an age (hollow: 190,000 to 240,000 ticks; filled: 430,000 to 480,000; the second reader's dreams). The circles are one checkpoint an age, and between the two ages nothing is read from them: with six checkpoints an age the differences at 8.8 and 11.8 px are not there (below).*

| The exam's food by the size of the disc: the discs of 9 px or more less those under 9 px at the same checkpoints, over a life's last quarter of 12 checkpoints (the exam's 32 food discs: 14 under 9 px and 18 of 9 px or more; seed 1's own two are 9.5 and 10.9 px, seed 2's 8.8 and 8.9) | held at dreamed tick 8: the discs under 9 px | the discs of 9 px or more | the larger less the smaller ± its standard error | the finer count of the ticks held: the discs under 9 px | the discs of 9 px or more | the larger less the smaller ± its standard error |
|---|---|---|---|---|---|---|
| OD4Mxx_s1: seed 1 | .323 | .447 | .125 ± .016 | 6.01 | 7.72 | 1.71 ± 0.16 |
| vm-00144's OD4Mx: seed 1, its first run (240,000 ticks) (its last 12 checkpoints: 130,000 to 240,000 ticks) | .304 | .329 | .026 ± .013 | 5.69 | 6.40 | 0.71 ± 0.10 |

| OD4Mxx_s1: seed 1, the exam's food in four groups by the radius of the disc, by stretches of 60,000 ticks (added after the lives; the life's own food discs are 9.5 and 10.9 px) | 10,000 to 60,000 | 70,000 to 120,000 | 130,000 to 180,000 | 190,000 to 240,000 | 250,000 to 300,000 | 310,000 to 360,000 | 370,000 to 420,000 | 430,000 to 480,000 |
|---|---|---|---|---|---|---|---|---|
| The 8 discs of 8.0 to 8.5 px: the finer count of the ticks held | 2.68 | 5.02 | 5.27 | 6.08 | 5.56 | 5.84 | 5.29 | 5.61 |
| The 8 discs of 8.0 to 8.5 px: held at dreamed tick 8 | .053 | .255 | .267 | .306 | .288 | .318 | .254 | .286 |
| The 6 discs of 8.5 to 9 px: the finer count of the ticks held | 2.57 | 5.16 | 5.84 | 6.82 | 6.39 | 6.83 | 6.61 | 6.91 |
| The 6 discs of 8.5 to 9 px: held at dreamed tick 8 | .045 | .255 | .286 | .387 | .344 | .380 | .377 | .408 |
| The 8 discs of 9.08 to 9.53 px: the finer count of the ticks held | 2.40 | 4.82 | 6.30 | 7.05 | 7.45 | 7.66 | 7.50 | 8.12 |
| The 8 discs of 9.08 to 9.53 px: held at dreamed tick 8 | .049 | .219 | .337 | .405 | .436 | .464 | .424 | .487 |
| The 10 discs of 9.84 px and more: the finer count of the ticks held | 2.56 | 4.87 | 6.09 | 7.00 | 7.64 | 7.86 | 7.59 | 7.71 |
| The 10 discs of 9.84 px and more: held at dreamed tick 8 | .037 | .182 | .293 | .392 | .450 | .477 | .428 | .453 |

| OD4Mxx_s1: seed 1, the four groups by the plan's readings, the finer count of the ticks held (added after the lives; a difference or a slope ± its standard error) | A: 190,000 to 240,000 ticks less 130,000 to 180,000 (the checkpoints as the sample) | B: the last quarter less the one before (the checkpoints) | C: the slope for 100,000 ticks through the last quarter's checkpoints | E: 430,000 to 480,000 ticks less 190,000 to 240,000 (the checkpoints) | E disc by disc (the group's discs as the sample) | E: the group's discs | B disc by disc (the discs as the sample) | B: the group's discs | the spare exam 3001: the quarter from 250,000 to 360,000 ticks, then the last | the spare exam 3001: B (the checkpoints) | the spare exam 3001: discs in the group | the spare exam 3002: the quarter from 250,000 to 360,000 ticks, then the last | the spare exam 3002: B (the checkpoints) | the spare exam 3002: discs in the group |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| The 8 discs of 8.0 to 8.5 px | 0.81 ± 0.27 | −0.25 ± 0.19 | −0.58 ± 0.39 | −0.47 ± 0.28 | −0.47 ± 0.31 | 3 up, 5 down | −0.25 ± 0.17 | 2 up, 6 down | 5.26, then 5.14 | −0.12 ± 0.16 | 5 | 6.06, then 5.85 | −0.21 ± 0.18 | 8 |
| The 6 discs of 8.5 to 9 px | 0.99 ± 0.39 | 0.15 ± 0.24 | −0.45 ± 0.40 | 0.09 ± 0.36 | 0.09 ± 0.28 | 3 up, 3 down | 0.15 ± 0.25 | 4 up, 2 down | 6.38, then 6.52 | 0.14 ± 0.29 | 4 | 7.25, then 7.40 | 0.15 ± 0.26 | 5 |
| The 8 discs of 9.08 to 9.53 px | 0.75 ± 0.18 | 0.26 ± 0.21 | 0.39 ± 0.33 | 1.07 ± 0.24 | 1.07 ± 0.16 | 8 up, 0 down | 0.26 ± 0.26 | 6 up, 2 down | 7.86, then 7.68 | −0.18 ± 0.18 | 9 | 8.28, then 8.45 | 0.17 ± 0.16 | 7 |
| The 10 discs of 9.84 px and more | 0.90 ± 0.23 | −0.10 ± 0.13 | 0.24 ± 0.22 | 0.71 ± 0.19 | 0.71 ± 0.16 | 9 up, 1 down | −0.10 ± 0.13 | 3 up, 7 down | 7.04, then 7.27 | 0.23 ± 0.16 | 14 | 7.94, then 7.90 | −0.04 ± 0.15 | 12 |
| The 32 discs of every size | 0.86 ± 0.19 | 0.00 ± 0.14 | −0.06 ± 0.22 | 0.39 ± 0.19 | 0.39 ± 0.15 | 23 up, 9 down | 0.00 ± 0.10 | 15 up, 17 down | 6.91, then 6.96 | 0.05 ± 0.15 | 32 | 7.43, then 7.43 | −0.01 ± 0.13 | 32 |

| The exam's food by the radius of the disc, in bands of half a pixel, over a life's last 12 checkpoints (added after the lives) | 8.0 to 8.5 px | 8.5 to 9.0 px | 9.0 to 9.5 px | 9.5 to 10.0 px | 10.0 to 10.5 px | 10.5 to 11.0 px |
|---|---|---|---|---|---|---|
| The exam's food discs in the band | 8 | 6 | 7 | 2 | 5 | 4 |
| OD4Mxx_s1 (own food discs 9.5 and 10.9 px): the finer count of the ticks held | 5.45 | 6.76 | 7.82 | 7.68 | 7.41 | 7.95 |
| OD4Mxx_s1 (own food discs 9.5 and 10.9 px): held at dreamed tick 8 | .270 | .392 | .464 | .409 | .419 | .473 |
| vm-00144's OD4Mx (own food discs 9.5 and 10.9 px): the finer count of the ticks held | 5.39 | 6.10 | 6.18 | 6.89 | 6.44 | 6.51 |
| vm-00144's OD4Mx (own food discs 9.5 and 10.9 px): held at dreamed tick 8 | .281 | .334 | .315 | .398 | .317 | .335 |

- **After 240,000 ticks the discs of 9 px or more gained and the smaller ones did not.** By the finer count the 18 discs of 9 px or more go from 7.02 ticks at 190,000 to 240,000 ticks to 7.89 at the end (E 0.87 ± 0.18), the 14 under 9 px from 6.40 to 6.17 (−0.23 ± 0.29). The larger discs' lead is 1.71 ± 0.16 ticks over the last quarter, at every one of its 12 checkpoints (.447 against .323 at dreamed tick 8); at 190,000 to 240,000 ticks it was 0.62 in this run and 0.97 in vm-00144's.
- **By quarters of the life** (the second reader's count, made again): the discs of 9 px or more gained 1.06 ± 0.17 ticks from the second quarter to the third (6.60, then 7.66) and 0.06 ± 0.13 from the third to the last; the smaller ones 0.13 ± 0.21 and −0.08 ± 0.20. So the gain after 240,000 ticks came by 360,000.

| Seed 1: the two groups by quarters of the life, the finer count of the ticks held (the second reader's count, made again) | 10,000 to 120,000 ticks | 130,000 to 240,000 ticks | 250,000 to 360,000 ticks | 370,000 to 480,000 ticks | the third quarter less the second ± its standard error | the fourth less the third ± |
|---|---|---|---|---|---|---|
| The 14 discs under 9 px | 3.86 | 5.96 | 6.09 | 6.01 | 0.13 ± 0.21 | −0.08 ± 0.20 |
| The 18 discs of 9 px or more | 3.67 | 6.60 | 7.66 | 7.72 | 1.06 ± 0.17 | 0.06 ± 0.13 |

- **By group:** the discs of 8.0 to 8.5 px 6.08 ticks at 190,000 to 240,000 ticks and 5.61 at the end (E −0.47 ± 0.28; 3 of the 8 discs up, 5 down); those of 8.5 to 9 px 6.82 and 6.91 (0.09 ± 0.36); those of 9.08 to 9.53 px 7.05 and 8.12 (1.07 ± 0.24; 8 of 8 up); those of 9.84 px and more 7.00 and 7.71 (0.71 ± 0.19; 9 of 10 up).
- **In the second half no group moves by more than two standard errors** (B: −0.25 ± 0.19, 0.15 ± 0.24, 0.26 ± 0.21 and −0.10 ± 0.13 ticks; C within two standard errors for each). The group about its smaller disc's size has its best stretch at the very end (8.12).
- **So seed 1's level is a mean too:** .323 at dreamed tick 8 on the exam's discs under 9 px and .447 on those of 9 px or more, over the last quarter. Unlike seed 2 it loses no group at the first dreamed ticks (every group is held at dreamed tick 1 in .996 or more of the cases through the second half), and its far discs, a pixel and more smaller than its own, are held for 5.45 ticks over the last quarter where seed 2's far discs, a pixel and more larger than its own, are held for 1.99.
- **On the cases that keep their course** (no turn and no push up to dreamed tick 8, about half of the starts; a ruler holds every one of them; the world makes the larger discs' other cases harder, section 3) **the split is wider:**

| Seed 1: the exam's food held at dreamed tick 8 on the cases that keep their course through dreamed tick 8 (no turn and no push), by the size of the disc (added after the lives; the means of 12 checkpoints) | the exam's food discs | on their course through dreamed tick 8, share of the starts | OD4Mxx_s1, 130,000 to 240,000 ticks | OD4Mxx_s1, 250,000 to 360,000 ticks | OD4Mxx_s1, 370,000 to 480,000 ticks | vm-00144's OD4Mx, 130,000 to 240,000 ticks | vm-00143's CS4Mx (the CNN that sees, 16 frames), 130,000 to 240,000 ticks | a ruler through the last two true places |
|---|---|---|---|---|---|---|---|---|
| The discs of 8.0 to 8.5 px | 8 | 0.62 | .345 | .345 | .283 | .322 | .670 | 1.000 |
| The discs of 8.5 to 9 px | 6 | 0.56 | .392 | .418 | .448 | .384 | .656 | 1.000 |
| The discs of 9.08 to 9.53 px | 8 | 0.48 | .522 | .615 | .631 | .444 | .683 | 1.000 |
| The discs of 9.84 px and more | 10 | 0.47 | .464 | .629 | .616 | .448 | .718 | 1.000 |
| The discs under 9 px | 14 | 0.60 | .364 | .374 | .350 | .347 | .664 | 1.000 |
| The discs of 9 px or more | 18 | 0.47 | .490 | .623 | .623 | .446 | .702 | 1.000 |
| Every size | 32 | 0.53 | .427 | .499 | .487 | .397 | .683 | 1.000 |

  - The life holds the exam's discs of 9 px or more at dreamed tick 8 in .490 of those cases over 130,000 to 240,000 ticks and in .623 and .623 over the two quarters of its second half; the discs under 9 px in .364, .374 and .350.
  - The CNN with 16 frames holds .702 and .664 of them (130,000 to 240,000 ticks). So on its course a new food disc of about the life's own sizes is held .08 less often than by the CNN at the end, and a smaller one .31 less often: four fifths (.80) of the transformer's distance from the CNN over these cases lies on the smaller discs, and three fifths (.59) of it would go if the smaller were held as near the CNN as the larger are. Both shares are by the project's reader, which forgives the CNN's repainting of a small disc (below).

**Two exams of chosen sizes at 190,000 to 240,000 ticks and at the end, the earlier six checkpoints predicted** (added after the lives; mine). The gain by size above was read on the working exam after its scores were seen, and the spare exams were scored for the second half only. vm-00143's two exams on the spare seed 3001 (every food disc 8.0 to 8.8 px, "small"; every food disc 9.3 to 11.0 px, "large"; section 3) were scored for the life's last six checkpoints, and then, the prediction written (`exp_00145/sizes_prediction_s1.md`), for its six from 190,000 to 240,000 ticks. Written beforehand, if what the life learned after 240,000 ticks is the sizes near its own and not the working exam's discs: the large exam at 190,000 to 240,000 ticks at 6.6 to 7.4 ticks and .36 to .44 at dreamed tick 8; the small exam at 5.75 to 6.75 ticks and .285 to .385; and what the second 240,000 ticks added larger on the large exam than on the small one by 0.4 ticks or more.

**What was known when it was written** (the file names it; the second reader weighed it): the later six checkpoints on the same two exams, and vm-00144's run at the same six earlier ticks on them (5.89 and 6.81 ticks). The first two lines come to "this run is then like the other run, give or take half a tick", and with the other run's numbers for the earlier six the two gains would differ by 0.70 ticks, against the line of 0.4. So the risk was modest; it was not nothing (this run came out 0.66 ticks above the other on the small exam and 0.09 on the large; the other way round, the third line would have failed).

| OD4Mxx_s1: seed 1 on the two exams of chosen food sizes (the spare seed 3001) at 190,000 to 240,000 ticks and at 430,000 to 480,000 (six checkpoints each; added after the lives; the prediction for the earlier six was written before they were scored) | the finer count of the ticks held: 190,000 to 240,000 ticks | 430,000 to 480,000 ticks | what the second 240,000 ticks added ± its standard error | the food held at dreamed tick 8: 190,000 to 240,000 ticks | 430,000 to 480,000 ticks | what the second 240,000 ticks added ± its standard error | the whole ticks held at the six checkpoints: 190,000 to 240,000 ticks | 430,000 to 480,000 ticks |
|---|---|---|---|---|---|---|---|---|
| The exam of small discs (every food disc 8.0 to 8.8 px) | 6.55 | 6.25 | −0.29 ± 0.30 | .375 | .335 | −.040 ± .029 | 6, 6, 6, 6, 6, 5 | 6, 6, 5, 6, 5, 5 |
| The exam of large discs (every food disc 9.3 to 11.0 px) | 6.90 | 7.87 | 0.97 ± 0.12 | .375 | .474 | .099 ± .016 | 6, 6, 6, 6, 7, 6 | 7, 7, 7, 8, 7, 7 |
| The large exam less the small one at the same checkpoints | 0.36 ± 0.22 | 1.62 ± 0.27 | 1.26 ± 0.35 | .000 ± .025 | .139 ± .024 | .139 ± .034 |  |  |
| vm-00144's run of this seed at 190,000 to 240,000 ticks, the exam of small discs | 5.89 |  |  | .320 |  |  |  |  |
| vm-00144's run of this seed at 190,000 to 240,000 ticks, the exam of large discs | 6.81 |  |  | .363 |  |  |  |  |

- **Every line of the prediction holds.** On the large exam the second 240,000 ticks added 0.97 ± 0.12 ticks (6.90, then 7.87) and .099 ± .016 at dreamed tick 8 (.375, then .474); on the small exam nothing (6.55 ticks, then 6.25: −0.29 ± 0.30; .375, then .335: −.040 ± .029). The large exam's gain is the larger by 1.26 ± 0.35 ticks.
- At 190,000 to 240,000 ticks the two exams were level at dreamed tick 8 (.375 and .375); at the end the large one is ahead by .139 ± .024 and by 1.62 ± 0.27 ticks.
- vm-00144's run at 190,000 to 240,000 ticks held the small exam's food for 5.89 ticks and the large exam's for 6.81; the new run at the same ticks holds the small exam's for 0.66 ticks more: the two runs of this seed differ by as much as that at one age.
- **One checkpoint an age would have misled here:** on the small exam the checkpoints at 240,000 and at 480,000 ticks alone differ by 0.79 ticks the other way (5.61, the lowest of its six, and 6.40), where six checkpoints an age give −0.29 ± 0.30 (found by the second reader).

**Beside the CNN, by size.** vm-00143's CNN with 16 frames, seed 1, the same world, read over 130,000 to 240,000 ticks of its life of 240,000. The second reader found what I had made of this part too much in three ways (what a share of the distance says, the CNN's level, and the reader's leniency to what the CNN paints); it is rewritten, with their counts made again and one added.

| Seed 1's lives beside the CNN that sees, by the size of the disc: the exam's food over 12 checkpoints (added after the lives; seed 1's own food discs are 9.5 and 10.9 px) | the 8 discs of 8.0 to 8.5 px: dreamed ticks held | the 6 discs of 8.5 to 9 px: dreamed ticks held | the 8 discs of 9.08 to 9.53 px: dreamed ticks held | the 10 discs of 9.84 px and more: dreamed ticks held | the 14 discs under 9 px: dreamed ticks held | the 18 discs of 9 px or more: dreamed ticks held | all 32 discs: dreamed ticks held |
|---|---|---|---|---|---|---|---|
| vm-00143's CS4Mx (the CNN that sees, 16 frames), 130,000 to 240,000 ticks | 7.88 | 8.35 | 8.58 | 8.55 | 8.08 | 8.56 | 8.35 |
| vm-00144's OD4Mx, 130,000 to 240,000 ticks | 5.39 | 6.10 | 6.26 | 6.51 | 5.69 | 6.40 | 6.09 |
| OD4Mxx_s1, 130,000 to 240,000 ticks | 5.68 | 6.33 | 6.67 | 6.55 | 5.96 | 6.60 | 6.32 |
| OD4Mxx_s1, 250,000 to 360,000 ticks | 5.70 | 6.61 | 7.55 | 7.75 | 6.09 | 7.66 | 6.97 |
| OD4Mxx_s1, 370,000 to 480,000 ticks | 5.45 | 6.76 | 7.81 | 7.65 | 6.01 | 7.72 | 6.97 |

| Seed 1's lives beside the CNN that sees, by the size of the disc: the exam's food over 12 checkpoints (added after the lives; seed 1's own food discs are 9.5 and 10.9 px) | the 8 discs of 8.0 to 8.5 px: held at dreamed tick 8 | the 6 discs of 8.5 to 9 px: held at dreamed tick 8 | the 8 discs of 9.08 to 9.53 px: held at dreamed tick 8 | the 10 discs of 9.84 px and more: held at dreamed tick 8 | the 14 discs under 9 px: held at dreamed tick 8 | the 18 discs of 9 px or more: held at dreamed tick 8 | all 32 discs: held at dreamed tick 8 |
|---|---|---|---|---|---|---|---|
| vm-00143's CS4Mx (the CNN that sees, 16 frames), 130,000 to 240,000 ticks | .555 | .551 | .547 | .560 | .554 | .554 | .554 |
| vm-00144's OD4Mx, 130,000 to 240,000 ticks | .281 | .334 | .322 | .335 | .304 | .329 | .318 |
| OD4Mxx_s1, 130,000 to 240,000 ticks | .286 | .337 | .371 | .342 | .308 | .355 | .334 |
| OD4Mxx_s1, 250,000 to 360,000 ticks | .303 | .362 | .450 | .464 | .328 | .457 | .401 |
| OD4Mxx_s1, 370,000 to 480,000 ticks | .270 | .392 | .456 | .441 | .323 | .447 | .393 |

- **By the project's reader the CNN holds the sizes nearly alike** (.547 to .560 at dreamed tick 8 in the four groups; 8.08 ticks on the discs under 9 px and 8.56 on the others, 0.48 ± 0.13 apart). The transformer over its last quarter is behind it by 0.84 ± 0.34 ticks on the exam's discs of 9 px or more (7.72 against 8.56; .447 against .554 at dreamed tick 8; the CNN ahead on 15 of the 18 discs) and by 2.07 ± 0.34 ticks on those under 9 px (6.01 against 8.08; .323 against .554; on 14 of the 14). The errors are from the two lives' 12 checkpoints each, the CNN's being the wider. So by this reader two thirds (.66) of the transformer's distance from the CNN on this exam (1.38 ticks over the 32 discs) lies on the 14 discs smaller than its own.
- **That says where the distance lies, not what the sizes account for** (the second reader's counts, made again):

| Seed 1's transformer beside the CNN with 16 frames by the size of the disc, at equal ticks and at the transformer's end (12 checkpoints each; the second reader's count, made again) | dreamed ticks held: the CNN, 130,000 to 240,000 ticks | dreamed ticks held: the transformer at the same ticks | dreamed ticks held: the CNN less the transformer at equal ticks ± its standard error | dreamed ticks held: the transformer, 370,000 to 480,000 ticks | dreamed ticks held: the CNN less the transformer's last quarter ± | held at dreamed tick 8: the CNN, 130,000 to 240,000 ticks | held at dreamed tick 8: the transformer at the same ticks | held at dreamed tick 8: the CNN less the transformer at equal ticks ± its standard error | held at dreamed tick 8: the transformer, 370,000 to 480,000 ticks | held at dreamed tick 8: the CNN less the transformer's last quarter ± |
|---|---|---|---|---|---|---|---|---|---|---|
| The 14 discs under 9 px | 8.08 | 5.96 | 2.12 ± 0.35 | 6.01 | 2.07 ± 0.34 | .554 | .308 | .246 ± .036 | .323 | .231 ± .037 |
| The 18 discs of 9 px or more | 8.56 | 6.60 | 1.96 ± 0.36 | 7.72 | 0.84 ± 0.34 | .554 | .355 | .199 ± .037 | .447 | .107 ± .036 |
| All 32 discs | 8.35 | 6.32 | 2.03 ± 0.34 | 6.97 | 1.38 ± 0.33 | .554 | .334 | .220 ± .035 | .393 | .161 ± .034 |

| What the sizes account for in the transformer's distance from the CNN on the exam (the CNN at 130,000 to 240,000 ticks less the transformer's last quarter; the second reader's count, made again) | the distance on the discs under 9 px | on the discs of 9 px or more | over all the discs (or cases) | the share of it that lies on the discs under 9 px | what would be left if the smaller discs were as near the CNN as the larger are | the share of the distance that would go |
|---|---|---|---|---|---|---|
| Dreamed ticks held, every case | 2.07 | 0.84 | 1.38 | 0.66 | 0.84 | 0.39 |
| Held at dreamed tick 8, every case | .231 | .107 | .161 | 0.63 | .107 | 0.34 |
| Held at dreamed tick 8, the cases that keep their course through dreamed tick 8 | .315 | .080 | .196 | 0.80 | .080 | 0.59 |

| The CNN's level, and the transformer's distance from it on the sizes it lives with (the second reader's count, made again) | the value |
|---|---|
| The CNN's food, the finer count: the slope for 100,000 ticks through its 12 checkpoints from 130,000 ticks ± its standard error | 0.08 ± 0.92 |
| The CNN on the 18 discs of 9 px or more: its lowest and its highest checkpoint of those 12, ticks held | 6.4 to 10.3 |
| The CNN by the project's reader: the discs of 9 px or more less those under 9 px, ticks held ± its standard error (checkpoint by checkpoint) | 0.48 ± 0.13 |
| The discs of 9 px or more at dreamed tick 8, the 136 cases that keep their course: the CNN less the transformer's last quarter ± | .080 ± .050 |
| The discs of 9 px or more at dreamed tick 8, the 152 cases with a turn or a push: the CNN less the transformer's last quarter ± | .132 ± .028 |

  - If the transformer held the smaller discs as near the CNN as it holds the larger, 0.84 of the 1.38 ticks would remain: two fifths of the distance would go (.39), a third at dreamed tick 8 (.107 of .161 would remain), and three fifths on the cases that keep their course.
  - **At equal ticks the distance has no size in it:** over 130,000 to 240,000 ticks the CNN is ahead of this run by 2.12 ± 0.35 ticks on the discs under 9 px and by 1.96 ± 0.36 on the others (.246 and .199 at dreamed tick 8). The pattern by size is what the transformer gained after 240,000 ticks, set beside a CNN that was not run after them.
  - **The CNN's "level" is loosely known:** a line through its 12 checkpoints from 130,000 ticks gives 0.08 ± 0.92 ticks for 100,000 ticks, and its checkpoints run from 6.4 to 10.3 ticks on the larger discs.
  - **On the sizes the transformer lives with, what can be read of the distance is the turns:** over the last quarter, on the discs of 9 px or more, it is .080 ± .050 behind the CNN at dreamed tick 8 on the 136 cases that keep their course and .132 ± .028 behind on the 152 with a turn or a push.
- **The CNN repaints a small new disc to about its own size, more and sooner than the transformer does** (found by the second reader):

| What the CNN with 16 frames and the seed-1 transformer paint on the exams of chosen sizes (painted145's count on the second reader's frames; the bright pixels from the stored scores) | the exam of small discs: the painted radius less the real one at dreamed tick 1, px | the exam of small discs: at dreamed tick 4 | the exam of small discs: at dreamed tick 8 | the exam of small discs: bright pixels of a dreamed frame at dreamed tick 1 (the stored scores) | the exam of small discs: at dreamed tick 4 | the exam of small discs: at dreamed tick 8 | the exam of small discs: the world's at dreamed tick 8 | the exam of large discs: the painted radius less the real one at dreamed tick 1, px | the exam of large discs: at dreamed tick 4 | the exam of large discs: at dreamed tick 8 | the exam of large discs: bright pixels of a dreamed frame at dreamed tick 1 (the stored scores) | the exam of large discs: at dreamed tick 4 | the exam of large discs: at dreamed tick 8 | the exam of large discs: the world's at dreamed tick 8 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| vm-00143's CNN with 16 frames, 190,000 to 240,000 ticks | 0.43 | 1.27 | 1.55 | 663 | 770 | 812 | 605 | 0.02 | 0.05 | 0.09 | 811 | 808 | 805 | 812 |
| The seed-1 transformer, 430,000 to 480,000 ticks | 0.32 | 0.83 | 1.09 | 631 | 687 | 718 | 605 | 0.01 | 0.04 | 0.07 | 802 | 801 | 803 | 812 |

  - On the exam of small discs (8.42 px) the CNN's painted radius is above the real one by .43 px at the first dreamed tick, 1.27 at the fourth and 1.55 at the eighth (the transformer at 430,000 to 480,000 ticks: .32, .83 and 1.09). Its dreamed frames have 663, 770 and 812 bright pixels at those ticks where the world has 605 (the transformer's 631, 687 and 718). On the exam of large discs neither repaints (.09 and .07 px by dreamed tick 8).
  - **The project's reader forgives that.** Among equally good places it takes the nearest to the true one, and a true outline fits inside a larger painted disc at many places, so it reads such a disc as in place up to the difference of the two radii (Limits). So the dreamed frames are read here by a second rule as well, the second reader's: the centre of the equally good places (those whose gain is within 150 of the best, about two pixels of a food disc on background; `centre145.py`), which is the painted disc's centre whatever its size. Where nothing is repainted the two rules are one. What the place of a repainted disc is, is a choice; this is one.

| Read by two rules: the CNN with 16 frames and the seed-1 transformer on the two exams of chosen food sizes, six checkpoints each (the second reader's dreamed frames, 8 dreamed ticks, read again by code of my own; my reading by the project's rule equals the stored one in 98304 of 98304 cells) | the exam of small discs: dreamed ticks held, of the first 8 | the exam of small discs: held at dreamed tick 8 | the exam of large discs: dreamed ticks held, of the first 8 | the exam of large discs: held at dreamed tick 8 | the large exam less the small one, ticks ± its standard error | the large exam less the small one, at dreamed tick 8 ± |
|---|---|---|---|---|---|---|
| vm-00143's CNN with 16 frames, 190,000 to 240,000 ticks: the project's rule (the nearest of the equally good places) | 6.42 | .566 | 6.59 | .512 | 0.18 ± 0.24 | −.054 ± .064 |
| vm-00143's CNN with 16 frames, 190,000 to 240,000 ticks: the centre of the equally good places | 5.55 | .344 | 6.53 | .488 | 0.98 ± 0.34 | .144 ± .071 |
| The seed-1 transformer, 430,000 to 480,000 ticks: the project's rule (the nearest of the equally good places) | 5.19 | .335 | 6.30 | .474 | 1.12 ± 0.12 | .139 ± .021 |
| The seed-1 transformer, 430,000 to 480,000 ticks: the centre of the equally good places | 4.53 | .225 | 6.29 | .467 | 1.76 ± 0.14 | .243 ± .021 |
| The CNN less the transformer: the project's rule | 1.23 ± 0.22 | .231 ± .045 | 0.29 ± 0.15 | .038 ± .051 |  |  |
| The CNN less the transformer: the centre | 1.02 ± 0.33 | .119 ± .051 | 0.24 ± 0.16 | .021 ± .054 |  |  |

| The centre rule's allowance: the places taken as equally good are those whose gain is within an allowance of the best (150: about two pixels of a food disc on background); the small exam read with half and with twice that | equally good places at dreamed tick 8, the small exam (allowance 150) | the large exam | the small exam, ticks held of 8: allowance 150 | allowance 75 | allowance 300 | the small exam, held at dreamed tick 8: allowance 150 | allowance 75 | allowance 300 |
|---|---|---|---|---|---|---|---|---|
| vm-00143's CNN with 16 frames, 190,000 to 240,000 ticks | 11.1 | 1.6 | 5.55 | 5.49 | 5.58 | .344 | .341 | .348 |
| The seed-1 transformer, 430,000 to 480,000 ticks | 5.1 | 1.2 | 4.53 | 4.54 | 4.53 | .225 | .224 | .231 |

  - **On the two exams of chosen sizes** (the second reader's frames, 8 dreamed ticks, six checkpoints each: the CNN at 190,000 to 240,000 ticks, the transformer at 430,000 to 480,000; read again here by code of my own, whose reading by the project's rule equals the stored one in every cell): by the centre the CNN holds the small exam's food for 5.55 of the first 8 ticks and the large exam's for 6.53 (0.98 ± 0.34 apart; .344 against .488 at dreamed tick 8), where the project's rule has 6.42 and 6.59. Its lead over the transformer on the small exam is 1.02 ± 0.33 ticks by the centre against 1.23 ± 0.22, and at dreamed tick 8 .119 ± .051 against .231 ± .045: about half. On the large exam no lead can be read by either rule (.038 ± .051 and .021 ± .054 at dreamed tick 8). The transformer's own split is wider by the centre (the large exam ahead by 1.76 ± 0.14 ticks, against 1.12 ± 0.12). Half or twice the allowance gives the same (the CNN on the small exam: 5.49 and 5.58 ticks).

| Read by two rules on the working exam: the CNN with 16 frames and the seed-1 transformer by the size of the disc (dreams of 16 ticks made again with the frames kept, frames145.py; a dream made again equals the life's stored score in 8,189 to 8,192 of 8,192 cells a checkpoint for the transformer and in 8,119 to 8,172 for the CNN) | the 14 discs under 9 px: dreamed ticks held | the 18 discs of 9 px or more: dreamed ticks held | all 32 discs: dreamed ticks held | the 14 discs under 9 px: held at dreamed tick 8 | the 18 discs of 9 px or more: held at dreamed tick 8 | all 32 discs: held at dreamed tick 8 | the discs of 9 px or more less those under 9 px, ticks ± its standard error | the same at dreamed tick 8 ± |
|---|---|---|---|---|---|---|---|---|
| vm-00143's CNN with 16 frames, 130,000 to 240,000 ticks: the project's rule | 8.08 | 8.57 | 8.36 | .555 | .555 | .555 | 0.49 ± 0.43 | .000 ± .046 |
| vm-00143's CNN with 16 frames, 130,000 to 240,000 ticks: the centre | 6.94 | 8.21 | 7.66 | .375 | .510 | .451 | 1.27 ± 0.46 | .134 ± .050 |
| The seed-1 transformer, 370,000 to 480,000 ticks: the project's rule | 6.01 | 7.72 | 6.97 | .323 | .447 | .393 | 1.71 ± 0.22 | .125 ± .022 |
| The seed-1 transformer, 370,000 to 480,000 ticks: the centre | 5.23 | 7.64 | 6.59 | .234 | .440 | .349 | 2.41 ± 0.18 | .206 ± .020 |
| The seed-1 transformer, 190,000 to 240,000 ticks: the project's rule | 6.40 | 7.02 | 6.75 | .341 | .398 | .373 | 0.62 ± 0.21 | .057 ± .026 |
| The seed-1 transformer, 190,000 to 240,000 ticks: the centre | 5.68 | 6.90 | 6.37 | .259 | .377 | .326 | 1.21 ± 0.19 | .118 ± .024 |
| The seed-1 transformer, 430,000 to 480,000 ticks: the project's rule | 6.17 | 7.89 | 7.14 | .339 | .468 | .411 | 1.72 ± 0.27 | .130 ± .023 |
| The seed-1 transformer, 430,000 to 480,000 ticks: the centre | 5.32 | 7.80 | 6.72 | .245 | .460 | .366 | 2.48 ± 0.25 | .215 ± .026 |
| The CNN less the transformer's last quarter: the project's rule | 2.07 ± 0.35 | 0.85 ± 0.34 | 1.39 ± 0.33 | .233 ± .036 | .107 ± .036 | .162 ± .034 |  |  |
| The CNN less the transformer's last quarter: the centre | 1.71 ± 0.36 | 0.58 ± 0.34 | 1.07 ± 0.33 | .142 ± .039 | .070 ± .037 | .101 ± .036 |  |  |
| The transformer, 430,000 to 480,000 ticks less 190,000 to 240,000: the project's rule | −0.23 ± 0.29 | 0.87 ± 0.18 | 0.39 ± 0.19 | −.002 ± .031 | .071 ± .017 | .039 ± .018 |  |  |
| The transformer, 430,000 to 480,000 ticks less 190,000 to 240,000: the centre | −0.36 ± 0.26 | 0.91 ± 0.18 | 0.35 ± 0.17 | −.014 ± .029 | .083 ± .020 | .040 ± .018 |  |  |

| The transformer's distance from the CNN on the working exam by the two rules, and what the sizes account for | dreamed ticks held: the CNN less the transformer's last quarter on the discs under 9 px | dreamed ticks held: on the discs of 9 px or more | dreamed ticks held: over all 32 discs | dreamed ticks held: the share of the distance that lies on the discs under 9 px | dreamed ticks held: the share that would go if the smaller discs were as near the CNN as the larger are | held at dreamed tick 8: the CNN less the transformer's last quarter on the discs under 9 px | held at dreamed tick 8: on the discs of 9 px or more | held at dreamed tick 8: over all 32 discs | held at dreamed tick 8: the share of the distance that lies on the discs under 9 px | held at dreamed tick 8: the share that would go if the smaller discs were as near the CNN as the larger are |
|---|---|---|---|---|---|---|---|---|---|---|
| The project's rule | 2.07 | 0.85 | 1.39 | 0.65 | 0.39 | .233 | .107 | .162 | 0.63 | 0.34 |
| The centre of the equally good places | 1.71 | 0.58 | 1.07 | 0.70 | 0.46 | .142 | .070 | .101 | 0.61 | 0.31 |

  - **On the working exam** (mine, after the second reading: dreams of 16 ticks made again with the frames kept, `frames145.py`; the CNN's 12 checkpoints from 130,000 ticks, the transformer's last 12 and its six from 190,000 to 240,000): by the centre the CNN holds the discs under 9 px for 6.94 ticks and those of 9 px or more for 8.21 (1.27 ± 0.46 apart; .375 against .510 at dreamed tick 8), where the project's rule has 8.08 and 8.57. The transformer's last quarter: 5.23 and 7.64 by the centre (.234 and .440), 6.01 and 7.72 by the project's rule.
  - **The CNN's lead by the centre** is 1.07 ± 0.33 ticks over the 32 discs, where the project's rule has 1.39 ± 0.33 on the same dreams: 1.71 ± 0.36 on the discs under 9 px (2.07 ± 0.35) and 0.58 ± 0.34 on those of 9 px or more (0.85 ± 0.34). At dreamed tick 8 it is .101 ± .036 (.162 ± .034): .142 ± .039 on the smaller discs (.233 ± .036) and .070 ± .037 on the larger (.107 ± .036).
  - **The share of the distance on the smaller discs stays about two thirds by either rule** (.70 of the ticks by the centre, .65 by the project's rule; .61 and .63 at dreamed tick 8), and what would go if the smaller discs were held as the larger are is .46 of the ticks (.39) and .31 at dreamed tick 8 (.34).
  - **What the seed-1 life gained after 240,000 ticks reads the same by the centre:** 0.91 ± 0.18 ticks on the discs of 9 px or more and −0.36 ± 0.26 on the smaller (0.87 ± 0.18 and −0.23 ± 0.29 by the project's rule).
  - A dream made again does not equal the stored one cell for cell where it was first made on the other card: the transformer's in 8,189 to 8,192 of a checkpoint's 8,192 cells, the CNN's in 8,119 to 8,172, so the project's rule on these frames reads 8.57 ticks and 1.39 where the stored scores give 8.56 and 1.38.
- **So:** the CNN does not hold every size alike; it holds a small new disc by repainting it, and by the centre of what it paints it holds the smaller discs for about a tick fewer than the larger. The transformer's distance from it is a quarter smaller in ticks by that rule and over a third smaller at dreamed tick 8 (1.07 against 1.39 ticks; .101 against .162), about half as large on an exam of small discs at dreamed tick 8, and on the larger discs within two standard errors of nothing. About two thirds of it still lies on the discs smaller than the transformer's own. The CNN's numbers are of 130,000 to 240,000 ticks of a life of 240,000; it was not run longer, and at equal ticks it was two ticks ahead on every size.

**What the seed-1 life paints at 240,000 and at 480,000 ticks** (the count of section 3 for two checkpoints of the same life; added after the lives).

| Seed 1 (own food discs 9.5 and 10.9 px): how large a dreamed food disc is painted at 240,000 and at 480,000 ticks (the count of section 3: the pixels at the food's grey around the place the reader found, as a radius; discs the reader found with no other disc within 6 px) | the discs' true radius, px (the cases of dreamed tick 8) | painted at dreamed tick 1 | at dreamed tick 4 | at dreamed tick 8 | painted less true at dreamed tick 1 | painted less true at dreamed tick 8 | a px of true radius adds to the painted one, at dreamed tick 1 | at dreamed tick 8 | cases at dreamed tick 1 | cases at dreamed tick 8 |
|---|---|---|---|---|---|---|---|---|---|---|
| OD4Mxx_s1 at 240,000 ticks, the exam of small discs | 8.42 | 8.66 | 9.18 | 9.52 | 0.26 | 1.10 | 0.87 | 0.36 | 231 | 228 |
| OD4Mxx_s1 at 240,000 ticks, the exam of large discs | 10.14 | 10.16 | 10.25 | 10.28 | 0.04 | 0.14 | 0.96 | 0.84 | 184 | 167 |
| OD4Mxx_s1 at 240,000 ticks, the working exam | 9.22 | 9.25 | 9.65 | 9.91 | 0.15 | 0.69 | 0.91 | 0.59 | 214 | 217 |
| OD4Mxx_s1 at 480,000 ticks, the exam of small discs | 8.42 | 8.74 | 9.23 | 9.48 | 0.34 | 1.06 | 0.76 | 0.17 | 231 | 229 |
| OD4Mxx_s1 at 480,000 ticks, the exam of large discs | 10.14 | 10.14 | 10.18 | 10.17 | 0.02 | 0.02 | 0.97 | 0.95 | 184 | 167 |
| OD4Mxx_s1 at 480,000 ticks, the working exam | 9.22 | 9.30 | 9.66 | 9.84 | 0.20 | 0.62 | 0.86 | 0.58 | 214 | 218 |
| vm-00144's OD4Mx at 240,000 ticks, the exam of small discs | 8.42 | 8.71 | 9.30 | 9.61 | 0.31 | 1.20 | 0.92 | 0.35 | 231 | 229 |
| vm-00144's OD4Mx at 240,000 ticks, the exam of large discs | 10.14 | 10.14 | 10.20 | 10.21 | 0.02 | 0.07 | 0.95 | 0.75 | 184 | 166 |
| vm-00144's OD4Mx at 240,000 ticks, the working exam | 9.22 | 9.27 | 9.72 | 9.93 | 0.18 | 0.71 | 0.90 | 0.56 | 214 | 218 |

| Seed 1: the painted radius by the disc's true radius, the working exam (px) | true radius 8.0 to 8.5 px | true radius 8.5 to 9.0 px | true radius 9.0 to 9.5 px | true radius 9.5 to 10.0 px | true radius 10.0 to 10.5 px | true radius 10.5 to 11.0 px |
|---|---|---|---|---|---|---|
| OD4Mxx_s1 at 240,000 ticks: painted at dreamed tick 8 | 9.46 | 9.54 | 9.67 | 9.93 | 10.59 | 10.94 |
| OD4Mxx_s1 at 240,000 ticks: painted at dreamed tick 1 | 8.46 | 8.88 | 9.29 | 9.74 | 10.31 | 10.81 |
| OD4Mxx_s1 at 480,000 ticks: painted at dreamed tick 8 | 9.44 | 9.49 | 9.49 | 9.65 | 10.64 | 10.85 |
| OD4Mxx_s1 at 480,000 ticks: painted at dreamed tick 1 | 8.57 | 8.94 | 9.29 | 9.70 | 10.32 | 10.82 |
| vm-00144's OD4Mx at 240,000 ticks: painted at dreamed tick 8 | 9.54 | 9.55 | 9.65 | 9.94 | 10.65 | 10.88 |
| vm-00144's OD4Mx at 240,000 ticks: painted at dreamed tick 1 | 8.48 | 8.92 | 9.31 | 9.76 | 10.33 | 10.81 |

| Seed 1: the same discs painted by the checkpoint at 240,000 ticks and by the one at 480,000 (the cases in which the reader finds the disc with no other near in both dreams; added after the lives) | the discs' true radius, px | painted at 240,000 ticks | painted at 480,000 ticks | 480,000 less 240,000 ± its standard error (each disc's mean; the discs as the sample) | discs painted larger at 480,000 | cases |
|---|---|---|---|---|---|---|
| The exam of small discs, dreamed tick 1 | 8.40 | 8.66 | 8.74 | .083 ± .007 | 32 of 32 | 231 |
| The exam of small discs, dreamed tick 4 | 8.40 | 9.18 | 9.23 | .056 ± .015 | 22 of 32 | 236 |
| The exam of small discs, dreamed tick 8 | 8.42 | 9.52 | 9.49 | −.019 ± .022 | 14 of 32 | 228 |
| The exam of large discs, dreamed tick 1 | 10.13 | 10.16 | 10.14 | −.022 ± .008 | 9 of 32 | 184 |
| The exam of large discs, dreamed tick 4 | 10.15 | 10.25 | 10.18 | −.068 ± .014 | 5 of 32 | 170 |
| The exam of large discs, dreamed tick 8 | 10.14 | 10.28 | 10.17 | −.112 ± .021 | 6 of 32 | 167 |
| The working exam, dreamed tick 1 | 9.10 | 9.25 | 9.30 | .039 ± .011 | 20 of 32 | 214 |
| The working exam, dreamed tick 4 | 9.19 | 9.65 | 9.66 | .006 ± .016 | 18 of 32 | 202 |
| The working exam, dreamed tick 8 | 9.22 | 9.91 | 9.84 | −.082 ± .023 | 7 of 32 | 217 |
| The working exam's discs under 9 px, dreamed tick 1 | 8.40 | 8.62 | 8.72 | .093 ± .012 | 13 of 14 | 110 |
| The working exam's discs under 9 px, dreamed tick 8 | 8.42 | 9.49 | 9.46 | −.039 ± .020 | 4 of 14 | 103 |
| The working exam's discs of 9.08 to 9.53 px, dreamed tick 1 | 9.23 | 9.33 | 9.32 | −.013 ± .010 | 2 of 8 | 48 |
| The working exam's discs of 9.08 to 9.53 px, dreamed tick 8 | 9.24 | 9.69 | 9.48 | −.202 ± .044 | 0 of 8 | 46 |
| The working exam's discs of 9.84 px and more, dreamed tick 1 | 10.35 | 10.40 | 10.40 | .004 ± .008 | 5 of 10 | 56 |
| The working exam's discs of 9.84 px and more, dreamed tick 8 | 10.43 | 10.69 | 10.67 | −.046 ± .045 | 3 of 10 | 68 |

| The painted radius in two runs and at two ages of seed 1 (px; the cases both dreams read, each disc's mean, the discs as the sample; the second reader's count, made again) | this run at 240,000 ticks | vm-00144's run at 240,000 ticks | vm-00144's run less this run, both at 240,000 ticks ± its standard error | discs painted larger by vm-00144's run | this run at 480,000 ticks (the cases it shares with vm-00144's run) | this run at 480,000 ticks less vm-00144's run at 240,000 ± | discs painted larger by this run at 480,000 | this run at 480,000 ticks less this run at 240,000 ± | discs painted larger at 480,000 |
|---|---|---|---|---|---|---|---|---|---|
| The exam of large discs, dreamed tick 8 | 10.29 | 10.21 | −.089 ± .031 | 6 of 32 | 10.17 | −.023 ± .036 | 11 of 32 | −.112 ± .021 | 6 of 32 |
| The exam of small discs, dreamed tick 8 | 9.52 | 9.62 | .120 ± .027 | 24 of 32 | 9.48 | −.146 ± .026 | 4 of 32 | −.019 ± .022 | 14 of 32 |
| The exam of small discs, dreamed tick 1 | 8.66 | 8.71 | .051 ± .009 | 26 of 32 | 8.74 | .032 ± .011 | 22 of 32 | .083 ± .007 | 32 of 32 |
| The working exam's discs of 9.08 to 9.53 px, dreamed tick 8 | 9.69 | 9.64 | −.043 ± .042 | 3 of 8 | 9.48 | −.160 ± .060 | 1 of 8 | −.202 ± .044 | 0 of 8 |

- **At 480,000 ticks it paints a new disc in the range of its own two at its size, and grows a smaller one.** On the exam of large discs (9.3 to 11.0 px) the painted radius at dreamed tick 8 is 10.17 px where the discs are 10.14, and a px of true radius adds .95 px to the painted one. The small exam's discs (8.42 px) are painted at 9.48 px by dreamed tick 8: about the size of its smaller own disc.
- **Whether that changed with the life's age, one checkpoint an age does not say.** At 240,000 ticks this run painted the large exam's discs at 10.28 px (to 480,000 ticks −.112 ± .021 over the same discs; a px of true radius added .84 px then), and I had written "by 480,000 ticks it keeps the size". vm-00144's run at 240,000 ticks paints them at 10.21 px, .089 ± .031 under this run at the same age, and this run at 480,000 ticks is .023 ± .036 under that: two runs at one age differ by as much as this run's two ages (found by the second reader). On the small exam at dreamed tick 8 likewise (9.52 px, then 9.48; vm-00144's run 9.61).
- **What holds beside the other run too:** the working exam's 8 discs of 9.08 to 9.53 px (9.24 px) are painted at 9.48 px at 480,000 ticks, against 9.69 by this run and 9.64 by vm-00144's at 240,000 (−.202 ± .044, every one of the 8 painted smaller, and −.160 ± .060, 7 of the 8); and the small discs are painted larger at the first dreamed tick late in the life (by stretches of six checkpoints, above).

**The ladder at 240,000 and at 480,000 ticks of the same life** (section 3's exams of one food size each; one checkpoint each; the picture's right panel).

| Seed 1 on the ladder of exams of one food size each (the spare seed 3003; 256 starts, 8 dreamed ticks) at 240,000 and at 480,000 ticks of the same life (own food discs 9.5 and 10.9 px; added after the lives) | dreamed ticks held of the first 8: OD4Mxx_s1 at 240,000 ticks | OD4Mxx_s1 at 480,000 ticks | 480,000 less 240,000 ± its standard error (the exam's 16 worlds as the sample) | worlds held longer at 480,000 | vm-00144's OD4Mx at 240,000 ticks | a ruler through the last two true places | held at dreamed tick 8: OD4Mxx_s1 at 240,000 ticks | held at dreamed tick 8: OD4Mxx_s1 at 480,000 ticks | held at dreamed tick 8: vm-00144's OD4Mx at 240,000 ticks | held at dreamed tick 8: a ruler | painted at dreamed tick 1, px: at 240,000 ticks | painted at dreamed tick 8, px: at 240,000 ticks | painted at dreamed tick 1, px: at 480,000 ticks | painted at dreamed tick 8, px: at 480,000 ticks |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Every food disc 6.8 to 6.9 px | 2.94 | 2.74 | −0.20 ± 0.08 | 3 of 16 | 2.99 | 6.59 | .098 | .148 | .156 | .709 | 7.13 | 8.57 | 7.30 | 8.87 |
| Every food disc 7.8 to 7.9 px | 4.20 | 4.01 | −0.19 ± 0.11 | 6 of 16 | 4.13 | 6.45 | .209 | .203 | .240 | .654 | 8.16 | 9.40 | 8.31 | 9.37 |
| Every food disc 8.8 to 8.9 px | 5.39 | 5.90 | 0.51 ± 0.10 | 13 of 16 | 5.50 | 6.28 | .348 | .486 | .350 | .607 | 9.04 | 9.66 | 9.07 | 9.54 |
| Every food disc 9.8 to 9.9 px | 5.70 | 5.81 | 0.11 ± 0.11 | 9 of 16 | 5.76 | 6.08 | .361 | .387 | .385 | .582 | 9.90 | 10.07 | 9.86 | 9.88 |
| Every food disc 10.8 to 10.9 px | 5.84 | 5.93 | 0.10 ± 0.13 | 9 of 16 | 5.37 | 5.55 | .400 | .428 | .316 | .475 | 10.85 | 10.73 | 10.80 | 10.67 |
| Every food disc 11.8 to 11.9 px | 5.30 | 4.47 | −0.84 ± 0.09 | 0 of 16 | 4.56 | 5.66 | .340 | .238 | .248 | .500 | 11.70 | 10.99 | 11.50 | 10.78 |

| The ladder at six checkpoints an age: the seed-1 life on the exams of one food size at 190,000 to 240,000 ticks and at 430,000 to 480,000, the dreamed ticks held of the first 8 (the second reader's dreams of two sizes, read again here) | the six checkpoints from 190,000 to 240,000 ticks | their mean | the six from 430,000 to 480,000 ticks | their mean | the later less the earlier ± its standard error (the checkpoints as the sample) | the checkpoint at 240,000 ticks among its six, from the lowest | the checkpoint at 480,000 ticks among its six, from the lowest | cases with the same count as my own dream at 240,000 and at 480,000 ticks |
|---|---|---|---|---|---|---|---|---|
| Every food disc 8.8 px | 5.71, 5.92, 5.79, 5.65, 5.81, 5.39 | 5.71 | 6.11, 5.62, 5.58, 5.91, 5.50, 5.90 | 5.77 | 0.06 ± 0.12 | 1 | 4 | 512 of 512 and 512 of 512 |
| Every food disc 11.8 px | 4.82, 4.72, 5.16, 5.15, 5.11, 5.30 | 5.04 | 5.00, 5.30, 5.41, 4.93, 4.88, 4.47 | 5.00 | −0.05 ± 0.16 | 6 | 1 | 512 of 512 and 512 of 512 |

| On the ladder at 240,000 ticks, two runs of seed 1: the new run less vm-00144's, the dreamed ticks held of the first 8 ± its standard error (the exam's 16 worlds as the sample) | every food disc 6.8 px | every food disc 7.8 px | every food disc 8.8 px | every food disc 9.8 px | every food disc 10.8 px | every food disc 11.8 px |
|---|---|---|---|---|---|---|
| The new run less vm-00144's run, both at 240,000 ticks | −0.04 ± 0.10 | 0.07 ± 0.15 | −0.11 ± 0.11 | −0.06 ± 0.12 | 0.47 ± 0.11 | 0.74 ± 0.12 |

- **Between the two ages nothing can be read from one checkpoint each.** The two checkpoints give 0.51 ± 0.10 ticks more at 8.8 px (5.39 of the first 8 dreamed ticks, then 5.90) and 0.84 ± 0.09 fewer at 11.8 px (5.30, then 4.47), where the "±" is over the exam's 16 worlds and leaves the checkpoint out; I had written "the life gained at 8.8 px and lost at the sizes outside its range". The second reader dreamed those two sizes at six checkpoints an age: 5.71 ticks at 190,000 to 240,000 ticks and 5.77 at 430,000 to 480,000 at 8.8 px (0.06 ± 0.12), 5.04 and 5.00 at 11.8 px (−0.05 ± 0.16). The checkpoint at 240,000 ticks is the lowest of its six at 8.8 px and the highest at 11.8 px, and the one at 480,000 ticks the lowest of its six at 11.8 px. Their dream gives the same count as mine in each of the 512 cases at both checkpoints.
- **Two runs at one age differ as much:** at 240,000 ticks the new run holds a disc of 10.8 px for 0.47 ± 0.11 ticks longer than vm-00144's run and one of 11.8 px for 0.74 ± 0.12 (5.30 against 4.56).
- **What the ladder shows at either age is its shape:** the sizes from 8.8 to 10.8 px are held for 5.39 to 5.93 of the first 8 dreamed ticks (a ruler 5.55 to 6.28), a disc of 7.8 px for 4.20 and 4.01, one of 6.8 px for 2.94 and 2.74, and one of 11.8 px for 5.30 and 4.47 (a ruler 5.66).
- By dreamed tick 8 the life at 480,000 ticks paints the six sizes at 8.87, 9.37, 9.54, 9.88, 10.67 and 10.78 px (at 240,000 ticks: 8.57, 9.40, 9.66, 10.07, 10.73 and 10.99).

**What the seed-1 life lives in.**

| OD4Mxx_s1: seed 1: the life's own picture of its next tick (from the life's log; one tick of the slowed world ahead; the stretches of 10,000 ticks as the checkpoints) | 10,000 to 60,000 | 70,000 to 120,000 | 130,000 to 180,000 | 190,000 to 240,000 | 250,000 to 300,000 | 310,000 to 360,000 | 370,000 to 420,000 | 430,000 to 480,000 | B: the last quarter less the one before ± its standard error | B holds | the slope for 100,000 ticks through the last quarter's 12 stretches of 10,000 ticks ± its standard error | the reading |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Skill against copy | −.176 | .485 | .568 | .603 | .624 | .640 | .651 | .661 | .024 ± .003 | yes | .017 ± .002 | still rising at its end |
| The picture, grey levels a pixel (rms; less is better) | 8.99 | 6.28 | 5.75 | 5.51 | 5.36 | 5.25 | 5.17 | 5.09 | −0.17 ± 0.02 | yes | −0.13 ± 0.02 | still rising at its end |

| OD4Mxx_s1: seed 1 on the life's own world (the world after its last tick, 64 starts; dreamed by four checkpoints) | the checkpoint at 120,000 ticks | the checkpoint at 240,000 ticks | the checkpoint at 360,000 ticks | the checkpoint at 480,000 ticks |
|---|---|---|---|---|
| The food held at dreamed tick 8, every disc | .258 | .422 | .508 | .570 |
| The food: dreamed ticks held from the first on (the finer count) | 5.45 | 7.26 | 8.19 | 8.24 |
| The food held in most dreams for, whole ticks | 5 | 6 | 8 | 8 |
| The food on its course: share of the true way gone | .911 | .960 | .983 | .977 |
| The food on its course: off its heading by, px a tick (rms; less is better) | .360 | .274 | .229 | .211 |
| The poison held at dreamed tick 8, every disc | .070 | .359 | .367 | .430 |
| The poison: dreamed ticks held from the first on (the finer count) | 3.97 | 6.84 | 6.88 | 7.58 |
| The poison held in most dreams for, whole ticks | 3 | 6 | 6 | 7 |
| The poison on its course: share of the true way gone | .274 | .727 | .778 | .808 |
| One tick of the world not slowed ahead: skill against copy | .698 | .757 | .779 | .783 |
| A ruler through the last two frames: the food held at dreamed tick 8; the poison | .539; .758 | .539; .758 | .539; .758 | .539; .758 |

| OD4Mxx_s1: seed 1 on the life's own world, from one checkpoint to the next (the 64 starts as the sample; found by the independent reader, counted again) | the food held at dreamed tick 8 ± its standard error | the food: dreamed ticks held ± | the poison held at dreamed tick 8 ± | the poison: dreamed ticks held ± |
|---|---|---|---|---|
| The checkpoint at 240,000 ticks less the one at 120,000 | .164 ± .050 | 1.80 ± 0.38 | .289 ± .050 | 2.88 ± 0.37 |
| The checkpoint at 360,000 ticks less the one at 240,000 | .086 ± .060 | 0.93 ± 0.46 | .008 ± .054 | 0.03 ± 0.39 |
| The checkpoint at 480,000 ticks less the one at 360,000 | .062 ± .050 | 0.05 ± 0.43 | .062 ± .053 | 0.70 ± 0.43 |

- **The life's own next tick is still improving at its end** (skill .603 at 190,000 to 240,000 ticks, .661 at the end; B .024 ± .003; the line through the last quarter rises by .017 ± .002 for 100,000 ticks), while the exam's next frame gets worse: the two part further through the second half.
- **The dream of its own two food discs gained up to 360,000 ticks; of the last 120,000 nothing can be read** (one world, 64 starts, four checkpoints: a look). The food is held at dreamed tick 8 in .258, .422, .508 and .570 of the cases at 120,000, 240,000, 360,000 and 480,000 ticks, for 5.45, 7.26, 8.19 and 8.24 ticks by the finer count; with the 64 starts as the sample the steps are 1.80 ± 0.38, 0.93 ± 0.46 and 0.05 ± 0.43 ticks. At dreamed tick 8 the last step (.062 ± .050) is as large as the one before (.086 ± .060). I had written "and not after", which one pair of checkpoints on 128 cases cannot carry (found by the second reader).
- **At 480,000 ticks it is level with a ruler through the last two frames at dreamed tick 8 and behind it from dreamed tick 10 on** (the second reader's count, made again; I had written "about as often as a ruler", from dreamed tick 8 alone):

| Seed 1 on its own world beside a ruler through the last two frames as seen, by dreamed tick: the food held by the life against the ruler, and the life less the ruler ± its standard error (the 64 starts as the sample; the second reader's count, made again) | dreamed tick 4 | dreamed tick 6 | dreamed tick 7 | dreamed tick 8 | dreamed tick 9 | dreamed tick 10 | dreamed tick 12 | the finer count of the ticks held: the life | the ruler |
|---|---|---|---|---|---|---|---|---|---|
| The checkpoint at 240,000 ticks | .820 against .773: .047 ± .041 | .594 against .672: −.078 ± .049 | .484 against .641: −.156 ± .050 | .422 against .539: −.117 ± .049 | .414 against .500: −.086 ± .050 | .320 against .461: −.141 ± .054 | .242 against .383: −.141 ± .050 | 7.26 | 9.01 |
| The checkpoint at 360,000 ticks | .891 against .773: .117 ± .043 | .711 against .672: .039 ± .042 | .578 against .641: −.062 ± .042 | .508 against .539: −.031 ± .046 | .438 against .500: −.062 ± .045 | .398 against .461: −.062 ± .047 | .242 against .383: −.141 ± .053 | 8.19 | 9.01 |
| The checkpoint at 480,000 ticks | .875 against .773: .102 ± .034 | .742 against .672: .070 ± .033 | .602 against .641: −.039 ± .041 | .570 against .539: .031 ± .044 | .484 against .500: −.016 ± .046 | .359 against .461: −.102 ± .047 | .219 against .383: −.164 ± .046 | 8.24 | 9.01 |

| Seed 1 on its own world at dreamed tick 8, the cases that keep their course and the others (the second reader's count, made again) | held at dreamed tick 8: the checkpoint at 240,000 ticks | held at dreamed tick 8: the checkpoint at 360,000 ticks | held at dreamed tick 8: the checkpoint at 480,000 ticks | a ruler | 480,000 less 360,000 ticks ± its standard error (the cases as the sample) | the finer count of the ticks held: the checkpoint at 240,000 ticks | the finer count of the ticks held: the checkpoint at 360,000 ticks | the finer count of the ticks held: the checkpoint at 480,000 ticks |
|---|---|---|---|---|---|---|---|---|
| The 55 cases that keep their course through dreamed tick 8 | .636 | .673 | .818 | 1.000 | .145 ± .075 | 9.18 | 9.98 | 10.55 |
| The 73 cases with a turn or a push | .260 | .384 | .384 | .192 | .000 ± .068 | 5.81 | 6.84 | 6.51 |

  - At dreamed tick 8 it holds its own food discs in .570 of the cases against the ruler's .539 (.031 ± .044); at tick 6 it is ahead (.742 against .672: .070 ± .033), at ticks 7 and 9 no difference can be read, at tick 10 it is behind (.359 against .461: −.102 ± .047) and at tick 12 further (−.164 ± .046). By the finer count it holds them for 8.24 ticks and the ruler for 9.01.
  - **Level at dreamed tick 8 is two unlike things added.** On the 55 cases that keep their course the life holds .818 where the ruler holds every one; on the 73 with a turn or a push it holds .384 where the ruler holds .192.
  - On the cases that keep their course the last step is the largest (.673 at 360,000 ticks, .818 at 480,000: .145 ± .075; 9.98 ticks, then 10.55); on the others the finer count falls (6.84, then 6.51).
  - On the exam's discs of 9 px or more the life is at .447 at dreamed tick 8 over the last quarter, where the ruler has .535.
- **Its own poison:** .070, .359, .367 and .430 at dreamed tick 8 (a ruler .758), the last step 0.70 ± 0.43 ticks.

**Beside seed 2 at 480,000 ticks** (the tables of section 5).

- At their ends seed 1 holds the exam's food at dreamed tick 8 in .411 of the cases and for 7.14 ticks, seed 2 in .228 and for 4.72; the poison in .349 against .182; the next frame .412 against .129.
- **On the discs like its own each seed is ahead of where it is on the others, and the two differ there too:** over the last quarter seed 1 holds the exam's discs of 9 px or more for 7.72 ticks, with no step inside its second half (7.66 ticks the quarter before), and seed 2 holds those under 9 px for 6.32 ticks and was still rising (B 0.55 ± 0.19).
- The CNN with 16 frames of seed 1 (.545 and 8.28 ticks at 190,000 to 240,000 ticks) is ahead of both at 480,000 ticks.

### 7. The lives themselves, and the scoring

| The lives themselves | parameters | the card | hours for 480,000 ticks | ticks a second | the picture of the next tick over the last quarter of the life, grey levels a pixel (rms) | copying the last frame |
|---|---|---|---|---|---|---|
| OD4Mxx_s2: seed 2 | 2,167,202 | the RTX 4090, alone | 7.05 | 18.9 | 4.99 | 8.53 |
| OD4Mxx_s1: seed 1 | 2,167,202 | the RTX 3090, beside the scoring for its first 7 hours | 17.63 | 7.6 | 5.13 | 8.75 |

- A scoring job beside a life on the same card slows the life to about a third: the seed-1 life ran at a median of 3.6 ticks a second on the RTX 3090 while the seed-2 life's checkpoints were scored there, and at 10.2 alone. It took 17.63 hours.
- One checkpoint on the exam took a median of 8.6 minutes on the RTX 3090 beside that life, and 6.3 on the RTX 4090 with two scoring jobs at a time (`--chunk 16`).

Every checkpoint:

| OD4Mxx_s2: seed 2 by its ticks (the exam) | the food held at dreamed tick 8 | the food: dreamed ticks held from the first on (the finer count) | the food held in most dreams for, whole ticks | the food: share of the true way gone | the food: off its heading by, px a tick | the poison held at dreamed tick 8 | the poison: dreamed ticks held from the first on (the finer count) | the poison held in most dreams for, whole ticks | the poison: share of the true way gone | next frame: skill against copy |
|---|---|---|---|---|---|---|---|---|---|---|
| 10,000 | .008 | 1.40 | 1 | .160 | .346 | .031 | 2.44 | 2 | .037 | −.001 |
| 20,000 | .027 | 2.08 | 2 | .343 | .472 | .025 | 2.75 | 3 | .112 | .099 |
| 30,000 | .055 | 2.58 | 2 | .459 | .485 | .029 | 2.95 | 3 | .126 | .119 |
| 40,000 | .061 | 2.65 | 2 | .500 | .484 | .023 | 2.93 | 3 | .144 | .091 |
| 50,000 | .053 | 2.68 | 2 | .508 | .545 | .025 | 3.01 | 3 | .152 | .096 |
| 60,000 | .068 | 2.79 | 2 | .567 | .520 | .025 | 3.08 | 3 | .163 | .103 |
| 70,000 | .090 | 3.01 | 3 | .621 | .576 | .029 | 3.10 | 3 | .177 | .111 |
| 80,000 | .107 | 3.35 | 3 | .676 | .512 | .025 | 3.12 | 3 | .189 | .114 |
| 90,000 | .107 | 3.31 | 3 | .664 | .520 | .025 | 3.10 | 3 | .198 | .108 |
| 100,000 | .113 | 3.39 | 3 | .679 | .562 | .021 | 3.13 | 3 | .174 | .112 |
| 110,000 | .111 | 3.48 | 3 | .683 | .545 | .027 | 3.17 | 3 | .207 | .118 |
| 120,000 | .145 | 3.77 | 3 | .738 | .547 | .016 | 3.22 | 3 | .205 | .116 |
| 130,000 | .154 | 3.97 | 3 | .772 | .519 | .033 | 3.34 | 3 | .219 | .125 |
| 140,000 | .145 | 3.90 | 3 | .694 | .550 | .031 | 3.38 | 3 | .232 | .118 |
| 150,000 | .168 | 3.90 | 3 | .738 | .566 | .051 | 3.67 | 3 | .307 | .131 |
| 160,000 | .186 | 4.06 | 3 | .767 | .527 | .051 | 3.49 | 3 | .262 | .118 |
| 170,000 | .182 | 4.07 | 3 | .776 | .505 | .066 | 3.79 | 3 | .320 | .101 |
| 180,000 | .186 | 4.18 | 4 | .794 | .527 | .051 | 3.64 | 3 | .294 | .120 |
| 190,000 | .164 | 4.01 | 3 | .807 | .566 | .082 | 3.87 | 3 | .356 | .122 |
| 200,000 | .203 | 4.51 | 4 | .843 | .524 | .078 | 3.80 | 3 | .338 | .119 |
| 210,000 | .193 | 4.37 | 4 | .838 | .528 | .068 | 3.84 | 4 | .317 | .137 |
| 220,000 | .156 | 4.00 | 3 | .812 | .551 | .092 | 3.86 | 4 | .372 | .102 |
| 230,000 | .191 | 4.30 | 3 | .817 | .541 | .107 | 4.06 | 4 | .378 | .131 |
| 240,000 | .162 | 4.23 | 3 | .824 | .546 | .092 | 4.00 | 4 | .385 | .100 |
| 250,000 | .201 | 4.42 | 4 | .826 | .545 | .100 | 4.23 | 4 | .419 | .099 |
| 260,000 | .186 | 4.18 | 3 | .808 | .546 | .107 | 4.13 | 4 | .395 | .108 |
| 270,000 | .215 | 4.34 | 4 | .821 | .546 | .102 | 4.10 | 4 | .391 | .111 |
| 280,000 | .168 | 4.13 | 3 | .794 | .572 | .098 | 3.98 | 4 | .390 | .113 |
| 290,000 | .166 | 4.06 | 3 | .802 | .567 | .100 | 4.07 | 4 | .402 | .085 |
| 300,000 | .203 | 4.39 | 4 | .846 | .539 | .111 | 4.21 | 4 | .427 | .105 |
| 310,000 | .238 | 4.80 | 4 | .854 | .525 | .104 | 4.19 | 4 | .399 | .134 |
| 320,000 | .209 | 4.61 | 4 | .816 | .502 | .109 | 4.10 | 4 | .395 | .127 |
| 330,000 | .254 | 4.84 | 4 | .836 | .542 | .154 | 4.42 | 4 | .438 | .130 |
| 340,000 | .172 | 4.20 | 4 | .790 | .555 | .131 | 4.51 | 4 | .438 | .123 |
| 350,000 | .215 | 4.52 | 4 | .831 | .533 | .135 | 4.36 | 4 | .461 | .103 |
| 360,000 | .213 | 4.64 | 4 | .813 | .530 | .117 | 4.11 | 4 | .428 | .109 |
| 370,000 | .164 | 4.10 | 3 | .798 | .555 | .164 | 4.56 | 4 | .468 | .108 |
| 380,000 | .227 | 4.83 | 4 | .849 | .499 | .176 | 4.62 | 4 | .477 | .133 |
| 390,000 | .213 | 4.60 | 4 | .833 | .513 | .160 | 4.49 | 4 | .480 | .119 |
| 400,000 | .234 | 4.71 | 4 | .822 | .481 | .152 | 4.57 | 4 | .469 | .130 |
| 410,000 | .229 | 4.65 | 4 | .817 | .492 | .146 | 4.29 | 4 | .453 | .112 |
| 420,000 | .238 | 4.87 | 4 | .849 | .490 | .182 | 4.65 | 4 | .517 | .138 |
| 430,000 | .236 | 4.55 | 4 | .836 | .550 | .166 | 4.69 | 4 | .512 | .142 |
| 440,000 | .229 | 4.79 | 4 | .860 | .526 | .174 | 4.60 | 4 | .523 | .111 |
| 450,000 | .225 | 4.77 | 4 | .845 | .513 | .156 | 4.46 | 4 | .480 | .131 |
| 460,000 | .240 | 4.83 | 4 | .848 | .521 | .203 | 4.83 | 4 | .531 | .136 |
| 470,000 | .213 | 4.69 | 4 | .833 | .487 | .207 | 4.99 | 5 | .536 | .141 |
| 480,000 | .225 | 4.72 | 4 | .836 | .494 | .186 | 4.75 | 4 | .519 | .115 |

| OD4Mxx_s2: seed 2, the last quarter's checkpoints 5,000 ticks apart (the exam) | the food held at dreamed tick 8 | the food: dreamed ticks held from the first on (the finer count) | the poison held at dreamed tick 8 | the poison: dreamed ticks held from the first on (the finer count) | next frame: skill against copy |
|---|---|---|---|---|---|
| 365,000 | .213 | 4.58 | .121 | 4.24 | .108 |
| 370,000 | .164 | 4.10 | .164 | 4.56 | .108 |
| 375,000 | .234 | 4.76 | .148 | 4.34 | .126 |
| 380,000 | .227 | 4.83 | .176 | 4.62 | .133 |
| 385,000 | .232 | 4.45 | .158 | 4.51 | .118 |
| 390,000 | .213 | 4.60 | .160 | 4.49 | .119 |
| 395,000 | .172 | 4.30 | .193 | 4.77 | .128 |
| 400,000 | .234 | 4.71 | .152 | 4.57 | .130 |
| 405,000 | .215 | 4.60 | .172 | 4.63 | .137 |
| 410,000 | .229 | 4.65 | .146 | 4.29 | .112 |
| 415,000 | .260 | 4.87 | .174 | 4.83 | .136 |
| 420,000 | .238 | 4.87 | .182 | 4.65 | .138 |
| 425,000 | .223 | 4.77 | .182 | 4.66 | .137 |
| 430,000 | .236 | 4.55 | .166 | 4.69 | .142 |
| 435,000 | .271 | 4.98 | .182 | 4.80 | .145 |
| 440,000 | .229 | 4.79 | .174 | 4.60 | .111 |
| 445,000 | .225 | 4.61 | .180 | 4.71 | .123 |
| 450,000 | .225 | 4.77 | .156 | 4.46 | .131 |
| 455,000 | .217 | 4.53 | .193 | 4.72 | .117 |
| 460,000 | .240 | 4.83 | .203 | 4.83 | .136 |
| 465,000 | .256 | 5.04 | .186 | 4.67 | .148 |
| 470,000 | .213 | 4.69 | .207 | 4.99 | .141 |
| 475,000 | .262 | 4.86 | .211 | 4.83 | .131 |
| 480,000 | .225 | 4.72 | .186 | 4.75 | .115 |

| OD4Mxx_s1: seed 1 by its ticks (the exam) | the food held at dreamed tick 8 | the food: dreamed ticks held from the first on (the finer count) | the food held in most dreams for, whole ticks | the food: share of the true way gone | the food: off its heading by, px a tick | the poison held at dreamed tick 8 | the poison: dreamed ticks held from the first on (the finer count) | the poison held in most dreams for, whole ticks | the poison: share of the true way gone | next frame: skill against copy |
|---|---|---|---|---|---|---|---|---|---|---|
| 10,000 | .006 | 1.29 | 1 | .110 | .256 | .031 | 2.39 | 2 | .044 | −.005 |
| 20,000 | .012 | 1.90 | 2 | .241 | .294 | .025 | 2.56 | 2 | .056 | .182 |
| 30,000 | .025 | 2.40 | 2 | .407 | .442 | .018 | 2.69 | 3 | .094 | .266 |
| 40,000 | .033 | 2.78 | 2 | .411 | .427 | .025 | 2.96 | 3 | .126 | .304 |
| 50,000 | .086 | 3.30 | 3 | .559 | .512 | .029 | 3.13 | 3 | .180 | .329 |
| 60,000 | .113 | 3.66 | 3 | .631 | .469 | .018 | 3.21 | 3 | .177 | .369 |
| 70,000 | .123 | 3.71 | 3 | .640 | .546 | .025 | 3.29 | 3 | .199 | .374 |
| 80,000 | .180 | 4.48 | 4 | .760 | .494 | .039 | 3.55 | 3 | .260 | .393 |
| 90,000 | .193 | 4.81 | 4 | .806 | .480 | .041 | 3.62 | 3 | .284 | .407 |
| 100,000 | .232 | 5.21 | 4 | .840 | .443 | .047 | 3.64 | 3 | .285 | .423 |
| 110,000 | .293 | 5.60 | 5 | .862 | .399 | .066 | 3.88 | 4 | .328 | .425 |
| 120,000 | .318 | 5.88 | 5 | .886 | .411 | .088 | 4.11 | 4 | .351 | .428 |
| 130,000 | .250 | 5.21 | 4 | .858 | .472 | .102 | 4.17 | 4 | .374 | .429 |
| 140,000 | .328 | 6.20 | 5 | .896 | .354 | .100 | 4.09 | 4 | .376 | .444 |
| 150,000 | .301 | 6.04 | 5 | .914 | .359 | .133 | 4.27 | 4 | .412 | .444 |
| 160,000 | .295 | 5.79 | 5 | .900 | .420 | .141 | 4.67 | 4 | .469 | .443 |
| 170,000 | .287 | 5.86 | 5 | .888 | .404 | .152 | 4.67 | 4 | .468 | .436 |
| 180,000 | .316 | 6.25 | 5 | .926 | .360 | .195 | 5.03 | 4 | .554 | .452 |
| 190,000 | .361 | 6.62 | 6 | .914 | .336 | .182 | 4.92 | 4 | .514 | .445 |
| 200,000 | .395 | 6.89 | 6 | .917 | .317 | .191 | 4.91 | 4 | .521 | .434 |
| 210,000 | .383 | 6.81 | 6 | .938 | .330 | .217 | 5.22 | 5 | .589 | .452 |
| 220,000 | .383 | 6.97 | 6 | .927 | .333 | .229 | 5.14 | 5 | .557 | .444 |
| 230,000 | .402 | 6.97 | 7 | .929 | .314 | .246 | 5.41 | 5 | .597 | .445 |
| 240,000 | .312 | 6.22 | 6 | .919 | .371 | .266 | 5.75 | 5 | .665 | .441 |
| 250,000 | .373 | 6.79 | 6 | .918 | .374 | .223 | 5.30 | 5 | .596 | .447 |
| 260,000 | .387 | 6.78 | 6 | .930 | .358 | .271 | 5.61 | 5 | .676 | .449 |
| 270,000 | .369 | 6.68 | 6 | .925 | .340 | .295 | 5.86 | 5 | .638 | .435 |
| 280,000 | .379 | 6.86 | 6 | .929 | .354 | .271 | 5.74 | 5 | .667 | .431 |
| 290,000 | .424 | 7.14 | 6 | .933 | .330 | .312 | 6.04 | 6 | .697 | .434 |
| 300,000 | .385 | 6.75 | 6 | .931 | .394 | .293 | 5.84 | 5 | .686 | .441 |
| 310,000 | .424 | 7.16 | 6 | .933 | .329 | .314 | 5.94 | 5 | .684 | .440 |
| 320,000 | .373 | 6.83 | 6 | .930 | .354 | .326 | 6.29 | 5 | .711 | .442 |
| 330,000 | .426 | 7.15 | 6 | .937 | .306 | .307 | 6.03 | 5 | .703 | .438 |
| 340,000 | .414 | 7.02 | 6 | .935 | .342 | .305 | 5.87 | 5 | .675 | .425 |
| 350,000 | .424 | 7.34 | 7 | .935 | .311 | .326 | 6.17 | 5 | .729 | .433 |
| 360,000 | .434 | 7.18 | 6 | .939 | .324 | .320 | 6.10 | 5 | .699 | .438 |
| 370,000 | .328 | 6.44 | 6 | .915 | .408 | .336 | 6.14 | 6 | .715 | .418 |
| 380,000 | .395 | 7.03 | 6 | .946 | .338 | .328 | 6.24 | 5 | .723 | .434 |
| 390,000 | .422 | 7.18 | 6 | .936 | .342 | .387 | 6.70 | 6 | .729 | .414 |
| 400,000 | .301 | 6.06 | 5 | .926 | .424 | .350 | 6.40 | 6 | .738 | .421 |
| 410,000 | .436 | 7.29 | 6 | .933 | .326 | .354 | 6.39 | 6 | .740 | .421 |
| 420,000 | .363 | 6.83 | 6 | .922 | .401 | .355 | 6.77 | 6 | .789 | .420 |
| 430,000 | .451 | 7.63 | 7 | .938 | .311 | .340 | 6.36 | 6 | .760 | .425 |
| 440,000 | .385 | 6.78 | 6 | .934 | .367 | .377 | 6.69 | 6 | .768 | .414 |
| 450,000 | .418 | 7.15 | 6 | .934 | .368 | .355 | 6.62 | 6 | .781 | .408 |
| 460,000 | .439 | 7.41 | 6 | .945 | .335 | .359 | 6.58 | 6 | .765 | .417 |
| 470,000 | .385 | 6.71 | 6 | .925 | .394 | .342 | 6.39 | 6 | .741 | .409 |
| 480,000 | .391 | 7.15 | 7 | .927 | .366 | .320 | 6.30 | 6 | .742 | .401 |

| OD4Mxx_s1: seed 1, the last quarter's checkpoints 5,000 ticks apart (the exam) | the food held at dreamed tick 8 | the food: dreamed ticks held from the first on (the finer count) | the poison held at dreamed tick 8 | the poison: dreamed ticks held from the first on (the finer count) | next frame: skill against copy |
|---|---|---|---|---|---|
| 365,000 | .383 | 6.96 | .354 | 6.21 | .431 |
| 370,000 | .328 | 6.44 | .336 | 6.14 | .418 |
| 375,000 | .400 | 7.21 | .312 | 6.06 | .423 |
| 380,000 | .395 | 7.03 | .328 | 6.24 | .434 |
| 385,000 | .432 | 7.37 | .324 | 6.23 | .424 |
| 390,000 | .422 | 7.18 | .387 | 6.70 | .414 |
| 395,000 | .369 | 7.01 | .377 | 6.51 | .418 |
| 400,000 | .301 | 6.06 | .350 | 6.40 | .421 |
| 405,000 | .439 | 7.32 | .385 | 6.46 | .434 |
| 410,000 | .436 | 7.29 | .354 | 6.39 | .421 |
| 415,000 | .439 | 7.32 | .344 | 6.48 | .420 |
| 420,000 | .363 | 6.83 | .355 | 6.77 | .420 |
| 425,000 | .416 | 7.08 | .395 | 6.70 | .432 |
| 430,000 | .451 | 7.63 | .340 | 6.36 | .425 |
| 435,000 | .340 | 6.47 | .396 | 6.81 | .420 |
| 440,000 | .385 | 6.78 | .377 | 6.69 | .414 |
| 445,000 | .342 | 6.68 | .371 | 6.39 | .419 |
| 450,000 | .418 | 7.15 | .355 | 6.62 | .408 |
| 455,000 | .354 | 6.53 | .324 | 6.40 | .414 |
| 460,000 | .439 | 7.41 | .359 | 6.58 | .417 |
| 465,000 | .389 | 6.68 | .379 | 6.68 | .409 |
| 470,000 | .385 | 6.71 | .342 | 6.39 | .409 |
| 475,000 | .404 | 7.02 | .375 | 6.72 | .398 |
| 480,000 | .391 | 7.15 | .320 | 6.30 | .401 |
## Against the readings set before any life

- **The verdict (the seed-2 life, the exam's food held at dreamed tick 8): "not settled", by the plan's rule.** A does not hold (.008 ± .011). B is .019 ± .010 on the working exam, 1.97 standard errors where the plan asks for more than two; it holds on one spare exam (.021 ± .008) and not on the other (.004 ± .009), and the plan says: "if the exams disagree on B, the verdict is 'not settled'". C holds on the working exam (.029 ± .013 for 100,000 ticks: 2.16 standard errors, and not without the checkpoint at 370,000 ticks), which by the plan's words alone reads "still rising at its end". The size of what there is is plainer than its word: the last 120,000 ticks added about .02 to a share of .20, and the second 240,000 ticks .049 ± .009 (E); from 310,000 ticks on no rise can be read (section 2).
- **Beside it, the finer count of the ticks held:** "still rising at its end": C holds (0.28 ± 0.11 ticks for 100,000 ticks). A and B hold on the working exam (0.22 ± 0.09 and 0.25 ± 0.10); on the spare exams B holds on one, misses on the other and holds on the two together.
- **The poison:** "still rising at its end" (C: .042 ± .009 for 100,000 ticks). A and B hold, B on every exam.
- **The exam's next frame:** B holds by the letter (.014 ± .005), at a level of .13 where seed 1 has .42.
- **The life's own next tick:** B holds (.022 ± .003) and it rises inside the last quarter.
- **By the size of the disc: "sizes the life has not seen are the matter",** on the working exam (the larger discs behind by .181 ± .014 at dreamed tick 8 and by 2.93 ± 0.14 ticks) and on both spare exams. Added after the lives and the independent reading: the sizes on both sides of its own (section 3).
- **E, what the second 240,000 ticks added:** .049 ± .009 at dreamed tick 8 and 0.49 ± 0.09 ticks for the food; .095 ± .010 for the poison.
- **The seed-1 life, read beside the verdict (section 6):** "a plateau" for the food at dreamed tick 8. A holds (.076 ± .017: vm-00144's verdict repeats in a second run of its seed); B does not (−.008 ± .015; .010 ± .017 and −.009 ± .014 on the two spare exams) and C does not (.006 ± .024 for 100,000 ticks); the level is .393, and the first stretch within two standard errors of it is the one from 190,000 to 240,000 ticks. The finer count reads the same (B 0.00 ± 0.14 ticks). The poison: "still learning, no rise read at its end" at dreamed tick 8 (B .053 ± .010) and "still rising at its end" by the finer count. The exam's next frame: "getting worse" (B −.021 ± .003). The life's own next tick: B holds (.024 ± .003). E: .039 ± .018 at dreamed tick 8 (.027 ± .014 without the low checkpoint at 240,000 ticks) and 0.39 ± 0.19 ticks for the food, .127 ± .015 for the poison.
- **Two runs of seed 1** (the plan: "what they differ by (by stretch and at a checkpoint), and whether a checkpoint's distance from its life's line goes with the other run's"): by stretches of 60,000 ticks the new life's first 240,000 ticks and vm-00144's run differ by up to .032 in the food held at dreamed tick 8, and by .121 at one checkpoint; over 130,000 to 240,000 ticks the new run is ahead in the exam's next frame by .022 ± .001. Their checkpoints' distances from their lines correlate by +.15, which over 12 checkpoints says neither that they swing together nor that they do not (an interval from −.46 to +.67); with the three earlier lives of its seed the new run correlates by −.16 on average, where those three have .45 among themselves.
- **What the plan said this decides.** Neither of the plan's two clean cases came, and the two seeds do not read alike (I had called the first case "the nearest" for both, which the second reader found too much for seed 2). Seed 1 reads "a plateau" at dreamed tick 8 and by the finer count, far under the CNN: for that seed the plan's first case, "the universal model's dream in the slow world has a level that a longer life does not move; the next step is what the CNN has and the transformer has not, or another model". Seed 2 is "not settled" on the verdict's number and "still rising at its end" on the two others the plan names beside it, the finer count (0.25 ± 0.10 ticks a quarter, five sixths of the step before) and the poison: nearer the plan's second case, "the level is beyond what a life of this cost shows". Its rise is slow, about a tenth of its level a quarter, and on the sizes near its own. Two things the plan did not foresee stand beside this: a life's level on this exam is a mean over disc sizes, set in good part by its own two; and the reader forgives a repainted disc, which favours the CNN where the two models are set side by side by size. The plan's third line applies to the number it names: seed 2 does not repeat vm-00144's verdict (A: .008 ± .011); on seed 1, where it repeats, the second 240,000 ticks added about .03 to .04 over the exam as a whole, and no step can be read inside the second half.

## My expectations (written in the task plan before any life)

- **"Seed 2 at 190,000 to 240,000 ticks holds the food at dreamed tick 8 in .18 to .30 of the cases (two chances in three)":** .178, just under the range.
- **"A, vm-00144's verdict repeats on seed 2: two chances in three":** wrong for the number named (.008 ± .011); it holds for the finer count.
- **"B, still learning in its second half, for the food: three chances in four on each seed":** on seed 2 a hair short on the working exam, yes on one spare exam, no on the other; on seed 1 wrong (−.008 ± .015; .010 ± .017 and −.009 ± .014 on the two spare exams).
- **"C, still rising at its end, for the food: one chance in three on each seed; for the poison one in two":** on seed 2 it holds for both by the letter: for the food on one low checkpoint, for the poison firmly. On seed 1 it does not hold for the food (.006 ± .024), and for the poison not at dreamed tick 8 (.012 ± .015) and by the finer count it does (0.29 ± 0.11 ticks).
- **"By size on seed 2: 'neither' (one chance in two); 'small' one in four; 'unseen' one in four":** "unseen", which I gave one chance in four, and by a wide margin.
- **"Seeds 1 and 2 do not swing together (a correlation under .3: two chances in three)":** right (−.51 between the seed-2 life and vm-00144's seed-1 life; +.24 and +.20 with the seed-1 life of 480,000 ticks).
- **"Seed 1 at 430,000 to 480,000 ticks: the food at dreamed tick 8 in .38 to .46 of the cases, the finer count 6.6 to 7.4 ticks. That it reaches the CNN's .55: one chance in ten":** .411 and 7.14 ticks, inside both ranges; it does not reach the CNN's.
- **"Two runs of seed 1 agree in the food at dreamed tick 8 to within .03 on each stretch of the first 240,000 ticks (two chances in three)":** on three of the four stretches (.003, .007 and .026); on the second they differ by .032.
- **"Their checkpoints swing together (a correlation above .3: two chances in three)":** not shown (+.15, which twelve checkpoints cannot tell from .3 or from none; the new run does not share the earlier lives' swing).
- **The three predictions written after the lives and before their counts:** the exams of chosen sizes for seed 2, every line right; the painted sizes, right but for one line (section 3); the seed-1 life's checkpoints from 190,000 to 240,000 ticks on the exams of chosen sizes, every line right (section 6).

## What it says

- **The owner's question: on neither seed did the last 120,000 ticks add more than a few hundredths to the share of the exam's new food discs held at dreamed tick 8, and both lives are far under the CNN.** Seed 1 holds the food at dreamed tick 8 in .135, .334, .401 and .393 of the cases by quarters of its life (7.0 ticks by the finer count in both quarters of the second half): "a plateau", by the plan's words. Seed 2 in .079, .174, .203 and .223 (4.7 ticks at the end): "not settled", by the plan's rule; its finer count still rises (4.43 ticks, then 4.67 by the quarters of its second half: 0.25 ± 0.10), and so does its poison. The steps behind the two words, −.008 ± .015 and .019 ± .010 a quarter, cannot be told apart (they differ by .028 ± .018). vm-00143's CNN with 16 frames, seed 1, is at .545 (8.3 ticks) from 130,000 ticks on, and a ruler at .590. On two exams of other discs seed 1's step is .010 ± .017 and −.009 ± .014.
- **vm-00144's "still learning at 240,000 ticks" holds for seed 1 in a second run, and inside the second half no step can be read:** A holds again (.076 ± .017). The second 240,000 ticks added about .03 to .04 over the whole exam (.039 ± .018, about two standard errors with a low checkpoint in its earlier six; .027 ± .014 without it; disc by disc .039 ± .013). By size it is the discs of 9 px or more, between the second quarter and the third (1.06 ± 0.17 ticks; the smaller discs 0.13 ± 0.21).
- **Each seed's level is a mean over sizes.** Seed 2 (own food discs 8.8 and 8.9 px): the exam's discs under 9 px are held for 6.3 ticks in the last quarter and were still being learned (the second 240,000 ticks added 1.17 ± 0.17 ticks); those up to .6 px larger than its own were still being learned more slowly (0.42 ± 0.14); those a pixel and more larger are held for about 2 ticks, were not learned, and on the working exam were lost sooner as the life went on. Seed 1 (own 9.5 and 10.9 px): after 240,000 ticks the exam's discs of 9 px or more gained 0.87 ± 0.18 ticks and those under 9 px nothing (−0.23 ± 0.29); over its last quarter it holds the first for 7.7 ticks and the second for 6.0.
- **On what is like what it lives with the two seeds differ.** Seed 2 had not reached a plateau on the discs near its own size at 480,000 ticks (B 0.55 ± 0.19 ticks). Seed 1's discs near its own sizes gained after 240,000 ticks and show no step inside the second half (7.66 ticks, then 7.72 by its quarters); on its own two discs at home nothing can be read of its last 120,000 ticks (0.05 ± 0.43 ticks by the finer count, .062 ± .050 at dreamed tick 8), and at 480,000 ticks it is level with a ruler through the last two frames at dreamed tick 8 (.570 against .539; 128 cases) and behind it from dreamed tick 10 on (8.24 ticks held against 9.01). What is far from a life's sizes: seed 2's far discs were learned a little in its first 120,000 to 240,000 ticks and not after (about 2 ticks); seed 1's far discs, a pixel and more under its smaller own, are held for 5.45 ticks over the last quarter, where its near ones have 7.7. vm-00122 saw that in the world not slowed between a life's own discs and the exam's; here the line runs through the exam, by the size of the disc.
- **Beside the CNN, on seed 1: about two thirds of the transformer's distance lies on the food discs smaller than its own, and the distance is smaller than the project's reader says.** By that reader vm-00143's CNN with 16 frames (its 130,000 to 240,000 ticks) holds the sizes nearly alike, and the transformer's last quarter is 2.07 ± 0.34 ticks behind it on the exam's 14 discs under 9 px and 0.84 ± 0.34 on the 18 larger. But the CNN holds a small new disc by repainting it to about its own size (1.55 px larger by dreamed tick 8; the transformer 1.09), and the reader counts a repainted disc as in place wherever the true outline lies inside the painted one. Read by the centre of what is painted, the CNN holds the smaller discs for about a tick fewer than the larger (6.94 ticks against 8.21), and its lead over the transformer is 1.07 ± 0.33 ticks against 1.39 and .101 ± .036 at dreamed tick 8 against .162 (1.71 ± 0.36 ticks on the smaller discs, 0.58 ± 0.34 on the larger); on an exam of small discs it is about half at dreamed tick 8 (.119 ± .051 against .231 ± .045). **The sizes account for less than "two thirds" sounds:** if the transformer held the smaller discs as it holds the larger, two fifths of the distance would go (a third at dreamed tick 8); at equal ticks the CNN was two ticks ahead on every size; and the CNN lived with the same two sizes. No CNN was run for 480,000 ticks, and none on seed 2 in the slowed world.
- **The question left by vm-00143 and vm-00144, small discs or sizes the life has not seen: every count here says the sizes** (no life was run with its own discs set by hand, which would be the test). A life holds the new food discs near its own sizes and loses the others, on both sides. On exams of one size each seed 2 (own 8.8 and 8.9 px) holds a disc of 8.8 px for 5.6 of 8 dreamed ticks, a pixel smaller for 4.9, two pixels smaller for 2.6, a pixel larger for 2.7 and two pixels larger for 1.4; seed 1 (own 9.5 and 10.9 px) holds the sizes from 8.8 to 10.8 px for 5.4 to 5.8 ticks and loses what lies further out. Two exams of chosen sizes, predicted beforehand, say the same for the larger side.
- **A life paints a new food disc at the size of its own.** By dreamed tick 8 seed 2 paints every food disc of the exam at 8.8 to 8.9 px, and the ladder's discs of 6.8 to 11.8 px at 8.8 to 9.1 px; seed 1 paints toward its own two sizes: at 480,000 ticks a new disc in the range of its own two is painted at its size (10.17 px where the discs are 10.14) and a smaller one is grown to about its smaller own (8.42 to 9.48 px). vm-00143's CNN with 16 frames grows a small new disc more than the transformer does (1.55 px by dreamed tick 8 against 1.09). A disc that is being repainted lags on its course, and one that seed 2 shrinks by a pixel and more hardly moves: it is lost by falling behind.
- **It goes with the seed's two food discs, in every model looked at.** In the world not slowed the CNN that sees, the code model and the transformer all lose the same ten of the exam's discs on seed 2 and none of them on seed 1; over vm-00120's twelve seeds a life's food on the exam goes with the gap between its own two food sizes (rank correlation .91). So the levels of two lives on this exam cannot be set beside each other without their own sizes, and a good part of what earlier reports called "the seed" on this exam may be this.
- **The sizes are not all of it:** seed 2 is behind seed 1 on the poison too, and on the discs like its own (at 190,000 to 240,000 ticks 5.28 ticks against 6.84 in vm-00144's run; over the last quarter 6.3 against 7.7 in the seed-1 life of 480,000 ticks).
- **The poison is far from a ruler's level on both seeds** (.182 and .349 at dreamed tick 8 at the end; a ruler .705). On seed 2 it still rises at 480,000 ticks by every reading; on seed 1 it was still learning through the second half with no rise read at its end (.316, .352 and .349 by its last three stretches).
- **The exam's next frame and the life's own part:** on both seeds the life's own next tick improves to the end; on seed 1 the next frame of the exam's discs gets worse through the second half (skill .444, then .412), about half of the added error lying at the edge of the food discs smaller than its own, which it repaints toward its own size sooner than before; vm-00144's run of this seed stood at 240,000 ticks about where this run ends. On seed 2 it is poor throughout (.13).
- **Two runs of one seed** differ by up to .03 in the food held at dreamed tick 8 by stretches of 60,000 ticks (.12 at one checkpoint). The swing that vm-00144 read among the lives of seed 1 does not show again in the new run (a mean correlation of −.16 with the three earlier lives, against their .45); whether two runs of a seed swing together, twelve checkpoints cannot say.
- **One checkpoint an age is not a reading between two ages.** Three things I had read that way are withdrawn (found by the second reader): on the ladder a gain at 8.8 px and a loss at 11.8 px (six checkpoints an age: 0.06 ± 0.12 and −0.05 ± 0.16 ticks), and "by 480,000 ticks it keeps the size" of a disc in its own range (the other run of this seed at 240,000 ticks paints as this one does at 480,000). The checkpoint at 240,000 ticks is the second lowest of the 30 from 190,000 ticks on.
- **The cost:** 7.05 hours for 480,000 ticks alone on the RTX 4090 (seed 2); 17.63 hours on the RTX 3090 (seed 1).

## Next, for the owner's word

Nothing was started. The order is the second reader's, which I take: the cheap tests of what this report leans on come first.

1. **What the CNN with 16 frames does with a size it has not seen, read by a rule that does not forgive a repainted disc** (my recommendation; no new life, scratch work on weights at hand). A part is answered here: that CNN repaints a small new disc to about its own size, more than the transformer does, and the project's reader counts it as held. Left to do: the ladder of one-size exams on vm-00143's checkpoints, six checkpoints a size, and the centre rule as a second reading in `wm_measures.py` wherever two models are set side by side by size (vm-00143's other windows, the seed-2 life). It says how much of "the CNN holds what the transformer loses" is the reader's, and so what the universal model would have to take from the CNN.
2. **A seed whose two food sizes are far apart** (no new code): the same life on seed 9, whose own food discs are 8.86 and 10.61 px and which was the best of vm-00120's twelve on the exam. If a life's level on this exam is set by the sizes it lives with, that life holds the exam's discs of every size about as seed 1 holds those of 9 px or more (7.7 ticks, .45 at dreamed tick 8) and is far ahead of seed 2; the prediction would be written before the life. About 4.4 hours for 300,000 ticks alone on the RTX 4090. It tests the count over the twelve lives, which was made after the fact, and it is the cheap test of what 3 rests on.
3. **A watched world that shows more sizes** (a little new code in the disc world, with tests; then lives of about 300,000 ticks on seeds 1 and 2). If 2 holds, a world in which a food disc is replaced now and then by one of another size says whether the transformer then dreams new discs of every size as it dreams its own. What it would not close by itself: if the transformer held the smaller discs as it holds the larger, two fifths of seed 1's distance from the CNN would go (.39 by the project's reader, .46 by the centre rule; a third at dreamed tick 8), at equal ticks the distance had no size in it, and the CNN lived with the same two sizes. The proposal has waited since vm-00121 ("the disc world with variety").
4. **Sizes set by hand** (no new code): seed 2's world with its food discs' range moved to large (`env.food_radius = [10.0, 11.0]`: the same places and speeds, its own two discs then 10.3 px; their meetings differ). By the ladder that life should hold the exam's large discs and lose the small ones too. vm-00120's seed 5 (both discs 10.42 px) already is such a life in the world not slowed, so this adds the slowed world only.
5. Still open from before: a faster model; the window of 32 ticks in the transformer; the dial's next step (slowed 16 times); and, new here, why the CNN learns the same discs in fewer ticks (at equal ticks it is two ticks ahead on every size). A life longer than 480,000 ticks is not proposed: both lives are far under the CNN, seed 1 shows no step inside its second half, and seed 2's rise is a quarter of a tick a quarter.

## Limits

- **Two seeds, one run of each life; slowed 4 times, the window of 16 ticks, the transformer on patches only.** No CNN was run for 480,000 ticks, and none on seed 2 in the slowed world.
- **Seed 1's "plateau" and seed 2's "not settled" are the plan's words for two steps that cannot be told apart** (−.008 ± .015 and .019 ± .010 a quarter at dreamed tick 8). Neither life shows a level that more ticks would not move by a few hundredths, and on seed 2 the finer count of the ticks held and the poison still rise at the end. Seed 1's three exams share the life's 24 checkpoints (a checkpoint low on one exam is low on the others), so the spare exams guard against the working exam's discs and do not make the standard error smaller.
- **The verdict on seed 2's food sits on the plan's line.** B on the working exam is 1.97 standard errors where the plan asks for more than two; the reading turns on that hair. A standard error here is the spread of a quarter's 12 checkpoints taken as independent; neighbouring checkpoints of one life need not be.
- **C is read on checkpoints 5,000 ticks apart,** which are closer in the life than the others and need not be independent either; the line through the 12 that are 10,000 apart is told beside it. For the food at dreamed tick 8 one low checkpoint (370,000 ticks) carries it.
- **The split by size.** Set before the lives: the last quarter's difference between the exam's food discs of 9 px or more and those under 9 px. Added after the lives: the split by the ticks of the life, each group by the readings, the bands and the single discs, the curves. Added after the lives with a prediction written before the count: the two exams of chosen sizes, and the painted sizes. Added after the independent reading, none of it predicted: the three groups, the ladder of sizes, the way gone on the course, the other models and seeds from files at hand, the cases that keep their course.
- **"Sizes the life has not seen" rests on lives that were not run for it:** the two lives here, the ladder at one checkpoint of each on one spare seed, five earlier models on seeds 1 and 2, and vm-00120's twelve seeds, all counted after the fact. Two seeds' worlds differ in more than the sizes of their food discs. What speaks for the sizes: the sign turns between the seeds in every model, the ladder falls off on both sides of a life's own sizes, exams of chosen sizes predicted beforehand say the same for the larger side, and over twelve seeds the level goes with the gap between the own sizes. No life was run with its own discs set to chosen sizes; that would be the test.
- **The ladder** is one checkpoint a life and one spare seed, and three of its six sizes (6.8, 7.8 and 11.8 px) lie outside the world's own range of 8 to 11 px. It shows a shape by size; between two ages of one life nothing is read from it (six checkpoints an age at two of its sizes show no change where one checkpoint an age showed half a tick and more).
- **One checkpoint an age.** The seed-1 life's painted sizes and its ladder are one checkpoint at 240,000 ticks and one at 480,000, and the first is the second lowest of the 30 checkpoints from 190,000 ticks on by the exam's food at dreamed tick 8. What I had read between the two ages was withdrawn after the second reading; what is read between ages now rests on six checkpoints an age or more.
- **The exam's larger food discs are harder by the world itself** (they meet another disc sooner; a ruler holds them for 9.05 ticks against 10.82): a split by size over every case mixes that in. The cases that keep their course are told beside it (section 3).
- **The far group's fall through the life** (the discs a pixel and more above seed 2's own) is on the working exam; the two spare exams, scored for the second half only, do not show it.
- **"Held" is the reader's:** a disc within 2 px of its true place. Among places that fit equally well the reader takes the nearest to the true one, so a disc painted at another size than the true one reads as in place wherever the smaller of the two outlines lies inside the larger: the reader is lenient to a repainted disc, whether it was shrunk or grown (I had written "too small" only). By a reader of their own that knows nothing of the true size (the centre of the painted blob) the independent reader counts up to a tick and a half fewer on the ladder where a disc is repainted (seed 2 at 7.8 px: 3.84 ticks of 8 against 4.89; seed 1 at 7.8 px: 2.66 against 4.13), and the same picture.
- **The CNN beside seed 1 by size** is vm-00143's life of 240,000 ticks, read over 130,000 to 240,000 ticks, where the transformer is read over 370,000 to 480,000; that CNN's "level" rests on 12 checkpoints whose line gives 0.08 ± 0.92 ticks for 100,000 ticks, and it was not run longer. Its checkpoints swing more than the transformer's (6.4 to 10.3 ticks on the larger discs), and the errors given for its lead are from 12 checkpoints of each life. At equal ticks its lead has no size in it.
- **The reading by the centre of the equally good places** is one choice of what the place of a repainted disc is (an allowance of 150 for "equally good"; half and twice give the same). It was made on dreams made again with the frames kept, which equal the stored scores in 8,189 to 8,192 of a checkpoint's 8,192 cells for the transformer and in 8,119 to 8,172 for the CNN, and on the second reader's frames for the exams of chosen sizes. Everything else in this report is by the project's reader alone. Seed 2 repaints as well (it paints every food disc at its own size), so its numbers on the sizes far from its own are, if anything, generous.
- **The seed-1 life's groups by size** (four, cut at 8.5, 9 and 9.7 px) were chosen after its scores were seen, as seed 2's three were.
- **Two runs of seed 1** ran on different cards beside different jobs; they are two lives, not two samples of one, and what they differ by is told for 24 checkpoints only.
- **Where the next frame is wrong** (the rims of the food discs smaller than the life's own) is one dreamed tick at each of the 36 checkpoints from 130,000 ticks on of one life (the second reader's dreams, which equal mine at the four checkpoints I dreamed, read with my masks). The other run of this seed had as much error there at half the age. A rim is the pixels up to 2 px from a disc's shape; the rims of two discs share .04 of their pixels. That the earlier repainting of small discs makes the loss is a reading; about half of the added error is not at those rims.
- **No CNN was run on seed 2 in the slowed world.** In the world not slowed the CNN that sees loses the same discs on seed 2 (files at hand, section 3); how much of seed 2's distance from vm-00143's CNN that is was not measured.
- **The exam is the working set at every checkpoint;** the spare exams are read for each life's second half only, and the exams of chosen sizes for its last six checkpoints.
- **The life's own world** is one world (seed 2's with two food discs of nearly one size), dreamed by four checkpoints from the same 64 starts: a look. For seed 1, "level with a ruler" holds at dreamed tick 8 and at no later tick, and of its last 120,000 ticks nothing can be read.
- **Memory holds 100,000 ticks,** as before; whether that bounds what the life learns was not tested.
- **The seed-2 life's exam scores were made on the RTX 3090 while it ran, the seed-1 life's spare exams and its exams of chosen sizes on both cards, everything else on the RTX 4090.** In vm-00144 one checkpoint of this model scored on both cards gave the same numbers; here two checkpoints were by chance scored on both (the seed-1 life at 190,000 and at 200,000 ticks on the exam of large discs): the food held at dreamed tick 8 in .348 and .348, and in .354 and .355.
- **The last quarter's first checkpoint, at 365,000 ticks, was scored after the independent reading.** I had read 23 checkpoints from 370,000 ticks on and called the plan's 24 a miscount; the quarter is the ticks after 360,000, and the reader pointed it out. The 24 are read now.
- **The counts over other lives** (five models on two seeds; vm-00120's twelve) are from scores made for other reports, in the world not slowed, at 60,000 ticks, one run each.
- **The plan was written before the lives started and not committed before them** (commits wait for the owner's word): a copy with its time on disk is beside the lives' logs (`exp_00145/plan_before_lives.md`, 07:17:18; the lives started at 07:17:22). The three predictions made after the lives are dated files beside it (`sizes_prediction.md`, `painted_prediction.md`; `sizes_prediction_s1.md`, 02:42:14 on 2026-12-03, where its first score file is of 03:02:57). The third was written with the seed-1 life's last six checkpoints on the same two exams already known, and with vm-00144's run at the same six earlier ticks on them known too (5.89 and 6.81 ticks); the file names both, and its lines came to little more than "like the other run then, give or take half a tick".

## Reproduction

```bash
cd visual-motor-agent/00145-slow-transformer-longer
make lives                 # the two lives, each on its own card (seed 2: 7.05 hours alone on the RTX 4090; seed 1: 17.63 on the RTX 3090)
make score                 # the exam at every checkpoint 10,000 ticks apart of both lives (a score at hand is kept)
make score STEPS="365000 $(seq -s ' ' 375000 10000 475000)"   # the checkpoints between, in the last quarter, both lives
make home                  # each life's own world dreamed by its checkpoints at 120k, 240k, 360k and 480k ticks
make test                  # 27 tests
```

The README's tables and pictures were made by scratch scripts in `exp_00145/scratch/` (not in the repository): `gen145.py` (the tables from the scored files and the lives' logs), `common145.py` (the plan's readings as code), `fig145.py` (the pictures), `build145.py` (this file from its prose and the tables) and `check145.py` (the numbers the sentences quote, counted again from the files by code of its own: 551 checks, none failed). While the lives ran, `follow145.sh` scored each checkpoint as it appeared, one job at a time on a card. Scored by scripts, which no target of the Makefile makes: the seed-2 life's second half on the two spare exams (`spare145.py 3001 2 STEP`, `spare145.py 3002 2 STEP`: `wm_measures.score` with a ready exam), the two exams of chosen sizes (`sizes145.py s2 430000 ... 480000`, `sizes145.py old 190000 ... 240000`: `Exam(dict(env, food_radius=[8.0, 8.8]), seed=3001, fine=4)` and `[9.3, 11.0]`), the painted sizes (`painted145.py s2 480000`, `painted145.py old 240000`), and, after the independent reading, the reader's ladder of exams of one food size (`ladder145.py s2 480000`, `ladder145.py old 240000`: `Exam(dict(env, food_radius=[r, r + .1]), seed=3003, fine=4)` for r = 6.8 to 11.8, dreamed through `wm_measures.dreams`). `after145.py` made the reader's counts again before they went into the tables. For the seed-1 life, after it ended: its second half on the two spare exams (`spare_s1.sh CARD`, which calls `spare145.py 3001 1 STEP` and `spare145.py 3002 1 STEP`), `sizes145.py s1 430000 ... 480000` and `sizes145.py s1 190000 ... 240000`, `painted145.py s1 480000` and `painted145.py s1 240000`, `ladder145.py s1 480000` and `ladder145.py s1 240000`, and where the next frame is wrong (`rest145.py s1 180000 240000 360000 480000`, `rest145.py s2 480000`: one dreamed tick from the exam's regular starts, the squared error of the pixels of no disc and no dot by their distance from the nearest disc; `rims145.py s1 STEP` for the same four checkpoints: the same pixels up to 2 px from each disc's shape). The checks of section 6 are `checks145_s1.txt`. After the second independent reading: `frames145.py LIFE STEP` (dreams of 16 ticks on the working exam with the frames kept: the seed-1 life at 190,000 to 240,000 and at 370,000 to 480,000 ticks, vm-00143's CNN with 16 frames at 130,000 to 240,000), `centre145.py` (those frames and the second reader's, read by two rules), `after2_145.py` (the second reader's counts made again, as tables) and `checks145_r2.txt` (the numbers of the rewritten sentences).

**An independent reader** (one reviewer, given the first report, the plan, the code and the files, not my conclusions) read the first version of this report (kept as `exp_00145/scratch/README_before_review.md`). Their scripts, logs and dreams are in `exp_00145/review/`, with their report as it was returned (`report_as_returned.md`).

- **Found right, by counts of their own:**
  - The plan's readings (A, B, C, E, the words, the rule for the spare exams) were applied as written, and the standard errors are what they are said to be.
  - The dated plan equals the task file but for the time note and is 4 seconds older than the lives' start; the two predictions are older than their first result files (14:26:02 against 14:31:15; 17:46:20 against 17:59:51), and the counts carry them.
  - The measurement: all 135 score files of the life are of one exam a set, with no unsettled frame; the ruler's numbers in the stored summaries equal those of exams they rebuilt. With a dream loop of their own the stored errors of seed 2 at 480,000 ticks and of vm-00144's life at 240,000 come back in 2,048 of 2,048 cells each, and the reader's distances in 8,192 of 8,192.
  - The lives' settings differ from vm-00144's in the seed, the length and the checkpoints kept only.
  - Neighbouring checkpoints do not go together, so taking them as independent is defensible.
  - Every table they recounted: both tables of "In short", the readings, the spare exams, the exam's worlds, the plan's size reading on three exams, the bands, disc by disc, how the discs are lost, what is painted, the exams of chosen sizes, the painted sizes, the own next tick, the own world, the lives side by side, the cost.
  - The split by size survives the cases without a turn, the other disc's size, a reader blind to the true size, and the next frame by world.
- **Added by them, and the strongest things in this report that are not mine:**
  - The ladder of exams of one size, which shows the loss on both sides of a life's own sizes (dreamed again here through the project's dream; section 3).
  - The third group: the discs just above seed 2's own size are still being learned, the far ones got worse (section 3).
  - That a disc seed 2 shrinks stands still meanwhile (section 3).
  - The other models on seed 2 and vm-00120's twelve seeds, from files at hand (section 3).
  - The checkpoint at 365,000 ticks, the plan's 24th of the last quarter (sections 1 and 2).
- **Found wrong or too strong, and rewritten** (each counted again here: `after145.py`, then the tables and the checks):
  1. "Seed 2 loses the discs larger than its own, not every size it has not seen" and "a disc that is shrunk is lost and one that is grown as much is held": wrong. The exam has no food disc more than .7 px under seed 2's own; on exams of one size the smaller side is lost too (section 3).
  2. "have not moved since about 130,000 ticks", "stopped early on what is not": the exam's discs of 9 px or more are two groups that move opposite ways, and the "poor and nearly level" next frame is a mean of two things as well (sections 3 and 4).
  3. Missing: how the larger discs are lost (section 3).
  4. "a slow rise, of about .02 to .03 for 100,000 ticks", "the three exams agree on the size of what there is": too high. The step is between quarters 120,000 ticks apart, the lines rest on the checkpoint at 370,000 ticks, and from 310,000 ticks on no rise can be read (section 2).
  5. Missing: files at hand that answer my third proposal and carry the size claim on many more lives (section 3; Next).
  6. "the exam as it stands measures mostly that": seed 2 is behind seed 1 where sizes are not at issue too (section 5).
  7. The split by size mixes in the world's own difficulty: the exam's larger discs meet another disc sooner, and on the cases that keep their course seed 1's loss on the smaller discs is about .10, not .026 (section 3).
  8. "The swing that vm-00144 found is a thing of the lives of one seed": twelve checkpoints cannot show that (section 5).
  9. "What the life lives in still improves ... the dream of its own two food discs": the food's last step at home is nil (section 4).
  10. "the reader is lenient to a disc painted too small": it is lenient to one painted larger as well (Limits).
  11. "One miscount in the plan": the plan's 24 checkpoints are right (sections 1 and 2).
  12. Smaller things: the painted size on the large exam is counted on 141 of its 512 cases; exams of other food sizes on one seed do not share their starting places (the small and the large exam on the spare seed 3001 share them in 5 of 16 worlds; seed 2's own world with its food range moved keeps its places and speeds, checked again).
- **Not checked by them:** the test suites, `check145.py`'s own count, the curves with a level and the resampling interval of the table by the exam's worlds, the pictures other than `by_size.png`, the other documents, the memory and the update code in `lifetime.py`, and the seed-1 life, which was still running.
- The rewritten report was not read again.

**A second independent reader** (one reviewer, given the report with the seed-1 parts in it, the plan, the code and the files, not my conclusions) read the seed-1 parts on 2026-12-03; the copy they read is kept as `exp_00145/scratch/README_before_review2.md`. Their scripts, logs and dreams are in `exp_00145/review2/`, with their report as it was returned (`report_as_returned.md`: the harness refused their own write of that file, and I saved their final message there unchanged).

- **Found right, by counts of their own:**
  - The plan's readings for seed 1 (A, B, C, E, the quarters, the words, the first stretch within two standard errors) from the raw arrays, and the spare exams; "a plateau" is a fair word for seed 1.
  - The counts of "How firm" (by discs, by worlds, both drawn again, a line, the curves with a level) and the three exams' shared checkpoints.
  - The split by size: every number of the groups and bands; the gain holds disc by disc, without a cut (a rank correlation of .54 between a disc's gain and its radius), without the checkpoint at 240,000 ticks, and on the spare exams.
  - The exams of chosen sizes (the prediction is older than its scores; every line holds), the cases that keep their course, the CNN's tables and their arithmetic, the next frame by kind and by world, the rest and rims files, the own next tick, the own world's table, the two runs' table, the hours.
  - The measurement: their one-tick dream equals the stored error in 256 of 256 starts at 48 checkpoints; their ladder dream equals mine in 512 of 512 cases at two checkpoints; their dream of 8 ticks equals the transformer's stored scores in 4,096 of 4,096 cells at the checkpoint compared, and the CNN's in 4,082 to 4,094.
  - The seeds named in "Next" (seed 9's own discs 10.61 and 8.86 px; seed 5's 10.42 twice; seed 2's with the range moved 10.26 and 10.30).
- **Added by them:**
  - Dreams at more checkpoints: one dreamed tick at all 36 checkpoints from 130,000 ticks on and at the other run's 12, two sizes of the ladder at six checkpoints an age, and dreams of 8 ticks with the frames kept for the CNN and the transformer on the exams of chosen sizes.
  - A reading by the centre of the equally good places, which showed how the CNN "holds every size alike".
  - The CNN beside the transformer at equal ticks, and what the sizes account for; the own world beside the ruler by dreamed tick; the next frame by the number of a world's small food discs; the new run against all three earlier lives of its seed; the neighbour count for seed 1.
- **Found wrong or too strong, and rewritten** (each counted again here: `after2_145.py`, `centre145.py`, `frames145.py`; then the tables and the checks):
  1. "The CNN with 16 frames holds every size alike": that is by the project's reader, which forgives a repainted disc. The CNN repaints a small new disc more than the transformer does, and by the centre of what it paints it holds the smaller discs for about a tick fewer than the larger; its lead over the transformer on the smaller discs is still there by that rule and about half as large at dreamed tick 8 (In short, section 6, What it says, Next, Limits).
  2. "Two thirds of the distance lies on the smaller discs" as the ground for "variety closes the distance": it says where the distance lies, not what the sizes account for (two fifths of it; a third at dreamed tick 8); at equal ticks the distance had no size in it; the CNN's "level" rests on 12 checkpoints; and the CNN lived with the same two sizes (section 6, Next).
  3. Readings from one checkpoint an age: the ladder's gain at 8.8 px and its loss at 11.8 px are not there with six checkpoints an age, and "by 480,000 ticks it keeps the size" passes over a difference between two runs at one age that is as large (In short, section 6, What it says, Limits).
  4. "More ticks do not move it" and "a plateau on both seeds": seed 2's finer count and its poison still rise (What the plan said this decides, Next).
  5. The own world "as often as a ruler" (true at dreamed tick 8 and at no later tick) and "not after 360,000 ticks" (it cannot be read) (In short, section 6, What it says).
  6. "A tenth more ... which by the stretches came before 360,000 ticks": E is about two standard errors with a low checkpoint in its earlier six, and the stretches differ by no more than two runs do (In short, section 6, What it says).
  7. The next frame's rims: right, with three reservations: they are half of the added error, which the summaries did not say; my four checkpoints overstate the growth; and the other run of this seed stood there at 240,000 ticks (In short, section 6, What it says).
  8. "Predicted before they were scored": the earlier six checkpoints were, with the later six and the other run's at the same ticks known (In short, section 6, Limits).
  9. "They do not swing together": twelve checkpoints cannot show that; "the earlier lives' swing does not show again" is fair (section 6, Against the readings, What it says).
  10. Smaller things: "inside B's standard error" (seed 2's step is 1.8 standard errors above what seed 1 showed); the neighbour count that was missing for seed 1; the poison on seed 1 ("still learning, no rise read at its end", where I had "still being learned at 480,000 ticks on both seeds"); seed 1's far discs, which are held for 5.45 ticks and not "learned a little and not after"; "is answered: the sizes" beside the Limits' "that would be the test"; the third seed-1 expectation, left out of "In short"; section 3's "held shortest there, in every model" beside section 6's "holds every size alike".
  11. "Next": they put the cheap tests first (what the CNN does with a size it has not seen, then seed 9) and the world with more sizes after them; the section is rewritten that way.
- **Not checked by them:** the test suites, `check145.py`, the pictures, the other documents, the life's code, the working exam under the centre rule (done here after their reading, `frames145.py`), the CNN on the ladder, whether a CNN run past 240,000 ticks stays level, and sections 1 to 5 beyond what touches seed 1.
- The parts rewritten after this reading were not read again.

The whole dev suite: not run again for this report: `dev/` has not changed since vm-00144, where 2,309 passed and 34 were skipped; the experiment's tests (`make test`): 27 passed.

## Files

- `README.md`: this report.
- `Makefile`: the lives and the scoring.
- `images/learning.png`: the lives by their ticks on the exam.
- `images/last_quarter.png`: the second half of the life, with the plan's line through the last quarter.
- `images/by_size.png`: the exam's food by the size of the disc.
- `images/painted.png`: how large a dreamed food disc is painted.
- `images/ladder.png`: the ladder of exams of one food size, and vm-00120's twelve lives by their own sizes.
- `images/seed1.png`: the seed-1 life by the size of the disc, and its ladder at 240,000 and at 480,000 ticks.
- Code (in `dev/`, unchanged since `exp/vm-00141`): `lifetime.py`, `wm_measures.py`, `world/watch_world.py`, `configs/W1_discs.json`.
- Outputs (not in the repository): `~/data/research/visual-motor-agent/exp_00145/` (the two lives with a checkpoint every 5,000 ticks, their scores in `OD4Mxx_s<seed>/wm/`, the seed-2 life's on the spare exams there as `step_<N>_pair_spare3001.json` and `_spare3002.json`, the exams of chosen sizes in `sizes/`, the painted sizes in `painted/`, the ladder in `ladder/`, where the next frame is wrong in `rest/`, the dreamed frames kept for the reading by two rules in `frames/`, the independent readers' scripts and dreams in `review/` and `review2/`, the plan's dated copy and the three dated predictions, the scratch scripts and their tables in `scratch/`).
