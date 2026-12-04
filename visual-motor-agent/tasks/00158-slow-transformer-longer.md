# Task 00158: The Transformer in a Slowed World, Another Seed and Twice as Long (experiment vm-00145)

**Date:** 2026-12-02
**Status:** Complete, tagged `exp/vm-00145` (2026-12-03; the owner's word of 2026-12-02 to my proposal at the end of vm-00144: "#2 lets do that as well (480k ticks)"; the report: `../00145-slow-transformer-longer/README.md`)

## Context

vm-00144 (task 00157) answered the owner's question ("we need to understand if transformer keep learning or there is a plateu happening") for one life: the one watching transformer in the disc world slowed 4 times, with a window of 16 ticks, seed 1, 240,000 ticks. By the reading set beforehand it was still learning at its end (the exam's food held at dreamed tick 8 in .347 of the cases in its last quarter against .289 in the third: .057 ± .023; the same step on two exams of other discs). It left open:

1. **Whether the food was still rising at the very end.** Inside the last quarter no rise could be read (a slope of .037 ± .110 for 100,000 ticks).
2. **Where the life levels off.** Not seen; curves gave anything.
3. **Whether another seed says the same.** One run of one seed; and the checkpoints of the lives of seed 1 swing together, so a second run of seed 1 would not be an independent look.

I proposed: "the same window-16 life on seed 2 for 480k ticks: about 7 hours on the 4090, no new code. It tests the verdict on an independent seed and shows whether the gain goes on past 240k; it may still not show the final level. Seed 1 for 480k could run beside it on the 3090." The owner: "#2 lets do that as well (480k ticks)".

## What is run

No new code. The one watching transformer (`configs/W1_discs.json`), the disc world slowed 4 times (`env.slow = 4`), a window of 16 ticks (`model.ctx = 16`), 480,000 ticks, `online.pred_score = 1`, a checkpoint every 5,000 ticks (`online.save_every = 5000`; a checkpoint is written from the weights and changes nothing in the life).

| Life | Seed | Card | Whose |
|---|---|---|---|
| OD4Mxx_s2 | 2 | the RTX 4090, alone | the owner's word |
| OD4Mxx_s1 | 1 | the RTX 3090, beside the scoring | mine |

**Why the second life (mine).** It is the option I named in the proposal. It costs the RTX 4090 nothing. Its first 240,000 ticks are a second run of vm-00144's OD4Mx (what two runs of this life differ by is not known), and its second 240,000 say whether seed 1's gain went on. It is slow: alone on the RTX 3090 the life runs at 10.4 ticks a second (a pilot of 600 ticks), and the scoring runs beside it.

**The two seeds' own discs differ in a way that matters** (counted before the lives): seed 1's own food discs are 9.5 and 10.9 px, seed 2's are 8.8 and 8.9 px (the range is 8 to 11). vm-00143 and vm-00144 could not tell "smaller discs" from "sizes the life has not seen", because seed 1's own discs are both large. On seed 2 the two part: the exam's 14 food discs under 9 px are about its own size, and the 18 of 9 px or more are sizes it has not seen.

**Scored:** every checkpoint 10,000 ticks apart (48 a life) on the exam of the world slowed 4 times, as in vm-00144 (the sharp dream, 16 dreamed ticks of the world not slowed, the parts regular, course and drift). The seed-2 life's scores come first. On the RTX 3090 while the seed-2 life runs (so that the RTX 4090 runs it alone), on the RTX 4090 after. Then, in this order:

- each life's own world (64 starts) dreamed by its checkpoints at 120,000, 240,000, 360,000 and 480,000 ticks;
- the seed-2 life's 24 checkpoints of its second half (250,000 to 480,000 ticks) on the two spare exams of vm-00144 (seeds 3001 and 3002; `wm_measures.score` with a ready exam);
- the 12 checkpoints between those of the last quarter (375,000 to 475,000 ticks, 5,000 apart), on the exam, for each life.

## Readings, set before any life

Changed from vm-00144's by what its independent reader found: the whole ticks held are not read with a standard error (they are 5 or 6 at every checkpoint); a comparison of two stretches is not called "rising at the end"; nothing is read between two lives of one seed as if they were independent.

**The numbers,** at each checkpoint, on the exam: the food held at dreamed tick 8 (the share of the discs within 2 px; the first number of the verdict); the finer count of the ticks held (the mean number of dreamed ticks a disc is held from the first on); the food's pace and heading; the same for the poison; next-frame skill. From the life's log: its own next tick by stretches of 10,000 ticks. The whole ticks held are reported.

**The stretches:** a life of 48 checkpoints is cut into eight stretches of six (60,000 ticks each) and four quarters of 12. A standard error is the spread of a stretch's checkpoints, taken as independent inside one life.

For a number, in a life:

- **A. vm-00144's verdict repeats:** the stretch from 190,000 to 240,000 ticks is better than the one from 130,000 to 180,000 by more than two standard errors.
- **B. Still learning in its second half:** the last quarter (370,000 to 480,000 ticks) is better than the quarter before it (250,000 to 360,000) by more than two standard errors.
- **C. Still rising at its end:** a straight line through the checkpoints of the last quarter rises by more than two of its own standard errors. It is read on the 24 checkpoints 5,000 ticks apart; the line through the 12 that are 10,000 apart is told beside it.
- **The words:** "still rising at its end" (C holds); "still learning, no rise read at its end" (B holds, C does not); "a plateau" (neither: the report names the level, the mean of the last quarter, and the first stretch of 60,000 ticks whose mean is within two standard errors of it); "getting worse" (the last quarter is worse than the one before by more than two standard errors, or the line falls by more than two).
- **E. What the second 240,000 ticks added:** the stretch from 430,000 to 480,000 ticks less the one from 190,000 to 240,000, with its standard error.

**The verdict for the owner** is given on the exam's food held at dreamed tick 8, for the seed-2 life, with the finer count of the ticks held, the poison and the seed-1 life beside it. B is then read for the seed-2 life on the two spare exams as well (the 24 checkpoints of the second half); if the exams disagree on B, the verdict is "not settled" and says so.

**By the size of the disc (seed 2):** over the seed-2 life's last quarter, the exam's food discs of 9 px or more less those under 9 px at the same checkpoints (the share held at dreamed tick 8 and the finer count of the ticks). In vm-00144 seed 1, whose own discs are large, held the smaller ones for about a tick fewer.

- **"Small discs are the matter":** seed 2 too holds the smaller ones worse (the difference above zero by more than two standard errors).
- **"Sizes the life has not seen are the matter":** seed 2 holds the larger ones worse, the sizes it has not seen (below zero by more than two standard errors).
- **Neither:** within two standard errors.
- The two seeds' worlds differ in more than the sizes of their discs, so this is a look.

**Two runs of seed 1:** the new life's first 24 checkpoints against vm-00144's OD4Mx at the same ticks: what they differ by (by stretch and at a checkpoint), and whether a checkpoint's distance from its life's line goes with the other run's (the reader's swing).

**Beside them:** vm-00144's OD4Mx by its quarters; the CNN with 16 frames in the same world (level at 8.0 to 8.5 whole ticks and .55 at dreamed tick 8 from 130,000 ticks on); a ruler through the last two frames (10 ticks, .590).

## My expectations (written before any life)

- **Seed 2 at 190,000 to 240,000 ticks holds the food at dreamed tick 8 in .18 to .30 of the cases,** under seed 1's .347 (two chances in three): in the world not slowed seed 2 was the weaker (vm-00139: 5 ticks against 7).
- **A, vm-00144's verdict repeats on seed 2:** two chances in three.
- **B, still learning in its second half, for the food:** three chances in four on each seed.
- **C, still rising at its end, for the food:** one chance in three on each seed; for the poison one in two.
- **Seed 1 at 430,000 to 480,000 ticks:** the food at dreamed tick 8 in .38 to .46 of the cases, the finer count 6.6 to 7.4 ticks. That it reaches the CNN's .55: one chance in ten.
- **By size on seed 2:** "neither" (one chance in two); "small" one in four; "unseen" one in four.
- **Two runs of seed 1** agree in the food at dreamed tick 8 to within .03 on each stretch of the first 240,000 ticks (two chances in three), and their checkpoints swing together (a correlation above .3: two chances in three). **Seeds 1 and 2 do not swing together** (a correlation under .3: two chances in three).
- I have been wrong about the slowed lives four times running (vm-00141 to vm-00144), so these are loose.

## What it decides

- **A plateau on both seeds, well under the CNN:** the universal model's dream in the slow world has a level that a longer life does not move; the next step is what the CNN has and the transformer has not, or another model.
- **Still rising at 480,000 ticks:** the level is beyond what a life of this cost shows; a faster model or another way of learning, for the owner's word.
- **Seed 2 does not repeat vm-00144's verdict:** "it keeps learning" was a thing of seed 1, and the report says so.

## Added on the way (2026-12-02 and 2026-12-03, after the lives had ended)

- **Counts beside the plan's readings (mine):** the step by the exam's 16 worlds and disc by disc, the second half by a line and by ranks, curves with a level, the exam's food by the size of the disc through the life (groups, bands of half a pixel, single discs), how the larger discs are lost, what is painted, the next frame by the kind of thing and by world.
- **With a prediction written before the count** (dated files beside the logs): two exams of chosen food sizes on the spare seed 3001 for the seed-2 life and vm-00144's (`sizes_prediction.md`), how large a dreamed food disc is painted (`painted_prediction.md`), and the seed-1 life's checkpoints from 190,000 to 240,000 ticks on the exams of chosen sizes (`sizes_prediction_s1.md`).
- **After the first independent reading** (the reader's findings, counted again): the ladder of exams of one food size each (the spare seed 3003), the third group of discs, the way gone on the course, other models and seeds from files at hand, the cases that keep their course, and the last quarter's 24th checkpoint (365,000 ticks).
- **For the seed-1 life (mine):** its second half on the two spare exams (the plan set that for seed 2 only), its painted sizes and the ladder at 240,000 and at 480,000 ticks, and where its next frame is wrong (`rest145.py`, `rims145.py`).
- **After the second independent reading** (of the seed-1 parts; the reader's findings, counted again by `after2_145.py`): the reader's dreams at every checkpoint (the next frame's rims by stretches, two sizes of the ladder at six checkpoints an age), dreams with the frames kept read by two rules (`frames145.py`, `centre145.py`: the project's reader and the centre of the equally good places), the CNN beside the transformer at equal ticks, and the own world beside the ruler by dreamed tick.

## What came of it (2026-12-03)

- **The owner's question:** on neither seed did the last 120k ticks add more than a few hundredths to the share of the exam's new food discs held at dreamed tick 8: seed 1 .401, then .393 by the quarters of its second half (−.008 ± .015; .010 ± .017 and −.009 ± .014 on two exams of other discs), "a plateau" by the plan's words, at 7.0 ticks; seed 2 .203, then .223 (.019 ± .010), "not settled" by the plan's rule, 4.7 ticks at its end, its finer count (0.25 ± 0.10 ticks a quarter) and its poison still rising; the two steps cannot be told apart (.028 ± .018), and both lives are far under vm-00143's CNN with 16 frames (.545, 8.3 ticks; a ruler .590).
- **By the readings set here:** seed 2: A does not hold (.008 ± .011), B is .019 ± .010 on the working exam (1.97 standard errors) and the two spare exams disagree, so "not settled"; C holds by the letter on one low checkpoint. Seed 1: A holds (.076 ± .017), B and C do not (−.008 ± .015; .006 ± .024), "a plateau" at .393. The poison: still rising on seed 2, "still learning, no rise read at its end" on seed 1.
- **By the size of the disc (seed 2): "sizes the life has not seen are the matter"** (the larger discs behind by .181 ± .014 at dreamed tick 8 and 2.93 ± 0.14 ticks, on all three exams). Seed 2 (own food discs 8.8 and 8.9 px) holds the exam's 14 food discs under 9 px for 6.3 ticks over its last quarter and was still learning them (1.17 ± 0.17 ticks more in its second 240k ticks), its 8 discs up to .6 px larger more slowly (0.42 ± 0.14), and its 10 discs a pixel and more larger for about 2 ticks, getting worse on the working exam; seed 1 (own 9.5 and 10.9 px) gained 0.87 ± 0.18 ticks after 240k ticks on the exam's 18 discs of 9 px or more and nothing on the 14 smaller (−0.23 ± 0.29; 7.7 against 6.0 ticks over its last quarter, and the same lead on two exams of other discs); on two exams of chosen sizes (the earlier checkpoints predicted beforehand) seed 1's second 240k ticks added 0.97 ± 0.12 ticks on the large discs and nothing on the small (−0.29 ± 0.30), and seed 2 holds the small discs at dreamed tick 8 in .352 of the cases and the large in .116. On exams of one food size each (the first independent reader's ladder; one checkpoint a life) the loss is on both sides of a life's own sizes: seed 2 at 480k ticks holds a new disc of 8.8 px for 5.56 of the first 8 dreamed ticks, one of 7.8 px for 4.89, one of 6.8 px for 2.59, one of 9.8 px for 2.68 and one of 10.8 px for 1.40 (a ruler 5.6 to 6.6); so by these counts vm-00143's question, small discs or sizes the life has not seen, goes to the sizes (no life was run with its own sizes set by hand, which would be the test).
- **Beside the CNN:** by the project's reader vm-00143's CNN with 16 frames holds the sizes nearly alike (8.1 and 8.6 ticks) and seed 1's transformer over its last quarter is 2.07 ± 0.34 ticks behind it on the exam's 14 discs under 9 px and 0.84 ± 0.34 on the 18 larger; but the CNN holds a small new disc by repainting it to about its own size (1.55 px larger by dreamed tick 8, the transformer 1.09), which that reader forgives (found by the second reader): by the centre of what is painted the CNN holds the smaller discs for about a tick fewer than the larger (6.94 ticks against 8.21) and its lead is 1.07 ± 0.33 ticks against 1.39 and .101 ± .036 at dreamed tick 8 against .162, about half on an exam of small discs; about two thirds of the distance still lies on the smaller discs, two fifths of it would go if they were held as the larger are, and at equal ticks the CNN was two ticks ahead on every size; no CNN was run for 480k ticks or on seed 2 in the slowed world.
- **Two runs of seed 1:** two runs of seed 1 (the new life's first 240k ticks and vm-00144's) differ by up to .032 in the food held at dreamed tick 8 by stretches of 60k ticks and by .121 at one checkpoint; the new run does not share the swing that vm-00144 read among the three earlier lives of its seed (a mean correlation of −.16 with them, against their .45), and whether two runs of a seed swing together 12 checkpoints cannot say.
- **By "What it decides":** neither of the two clean cases came, and the two seeds do not read alike: seed 1 is the first case ("a plateau ... well under the CNN"), seed 2 is "not settled" on the verdict's number and nearer the second case on the finer count and the poison, which still rise slowly. Two things were not foreseen here: a life's level on this exam is a mean over disc sizes set in good part by its own two, and the reader forgives a repainted disc, which favours the CNN where the two models are set side by side by size. The third line applies to the number it names: seed 2 does not repeat vm-00144's verdict.
- **My expectations:** seed 2 weaker than seed 1, and weaker than I wrote; A on seed 2 wrong by the number named; B wrong on seed 1 and a hair short on seed 2; "sizes the life has not seen", which I gave one chance in four, right by a wide margin; seed 1's end inside my ranges; the two runs of seed 1 swinging together, not shown (twelve checkpoints cannot say).
- **The independent readings:** two independent readers, one of the seed-2 report and one of the seed-1 parts, found the measurement sound and the plan's readings applied as written; the first found my account of the sizes wrong in one place and added the ladder of sizes, the third group and the other models and seeds; the second found the comparison with the CNN by size leaning on the reader's leniency to a repainted disc, three readings taken from one checkpoint an age (the ladder at two ages, the painted size), "more ticks do not move it" too much for seed 2 and a dozen smaller things, and added dreams at every checkpoint and the stricter reading; everything was counted again and rewritten, and the rewritten parts were not read again. The report: `../00145-slow-transformer-longer/README.md`.
- **Next, for the owner's word:** in the second reader's order, the cheap tests first: what the CNN with 16 frames does with a size it has not seen, read by a rule that does not forgive a repainted disc (its ladder on vm-00143's checkpoints, and the centre rule beside the project's reader wherever two models are set side by side by size: no new life; my recommendation); a seed whose two food sizes are far apart (seed 9: no new code, 4.4 hours for 300k ticks, a prediction first); then a watched world that shows more sizes (a little new code, lives of about 300k ticks on seeds 1 and 2); sizes set by hand; still open: a faster model, the window of 32 ticks in the transformer, the dial's next step, and why the CNN learns the same discs in fewer ticks.

## Deliverables

- `visual-motor-agent/00145-slow-transformer-longer/`: `README.md` (the report), `Makefile` (lives, score, home, test), `images/`.
- The row in the topic README, the current state, `CLAUDE.md`, `ARCHITECTURE.md` section 15, the root tables.
- Outputs: `~/data/research/visual-motor-agent/exp_00145/`.
- An independent reading of the report before any reading of it goes to the owner as a finding.

## Limits known beforehand

- Two seeds, one run of each at 480,000 ticks; slowed 4 times only; one window.
- The seed-1 life runs on the other card, beside the scoring: its speed says nothing, and lives on a card do not repeat bit for bit in any case.
- The checkpoints of a life are taken as independent; the lives of one seed share a swing (vm-00144), so the two runs of seed 1 are not two independent samples.
- Memory holds 100,000 ticks (`online.replay`), as before.
- The exam is the working set at every checkpoint; the spare exams are read for the seed-2 life's second half only.
- This plan is written before the lives start and is not committed before them (commits wait for the owner's word); a copy with its time on disk is kept beside the lives' logs (`exp_00145/plan_before_lives.md`, 07:17:18; the lives started at 07:17:22).
