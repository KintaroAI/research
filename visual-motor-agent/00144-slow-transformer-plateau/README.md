# vm-00144: The Transformer in a Slowed World, Run Long: Does It Keep Learning?

**Date:** 2026-12-01
**Status:** Complete (seed 1; two lives of 240,000 ticks, one run each: a look, not a measurement)
**Source:** `exp/vm-00144` (code: `visual-motor-agent/dev/`; no new code: vm-00141's)
**Outputs:** `~/data/research/visual-motor-agent/exp_00144/`
**Task plan:** [`../tasks/00157-slow-transformer-plateau.md`](../tasks/00157-slow-transformer-plateau.md)

## Goal

The owner's time model (2026-11-30): one tick is about 1 ms of virtual time, so the worlds move far slower per tick. The first step of that dial, the disc world slowed 4 times, is mapped in the CNN that sees: a window of 16 consecutive ticks and a life of 240,000 ticks dream the exam's food as a window of 32 does, for 8.25 dreamed ticks (vm-00142, vm-00143).

The universal model had not been run long in a slowed world. vm-00141's transformer lives were 60,000 ticks: with its window of 8 ticks it held the exam's food for 2 dreamed ticks and with a window of 32 for 4 (not slowed: 5), both still young, and the window of 32 ran 9.4 times slower.

I proposed: "the transformer in the 4x-slower world with a window of 16 ticks: no new code, a little over 3 hours for a 240k-tick life alone on the 4090. It tells us whether the universal model's dream mends at half the cost of the 32-tick window." The owner (2026-12-01): "yes to both and we need to understand if transformer keep learning or there is a plateu happening". So the life is read first for that: **by its ticks, does the transformer keep learning, or does it level off, and where.**

## In short

Seed 1, one run of each life. The one watching transformer, the disc world slowed 4 times, 240,000 ticks, with a window of 16 ticks (the owner's word) and with its window of 8 (mine, so that the window can be told from the longer life). Every checkpoint (10,000 ticks apart) is scored on the exam's new discs; a quarter of a life is six checkpoints; a "tick" of a dream is a tick of the world not slowed.

| By quarters of the life (the exam) | 10,000 to 60,000 ticks | 70,000 to 120,000 | 130,000 to 180,000 | 190,000 to 240,000 |
|---|---|---|---|---|
| The window of 16 ticks: the food held at dreamed tick 8 | .049 | .191 | .289 | .347 |
| The window of 16 ticks: the food held for, ticks | 2.50 | 4.17 | 5.17 | 5.83 |
| The window of 16 ticks: the poison held at dreamed tick 8 | .023 | .042 | .134 | .228 |
| The window of 16 ticks: the next frame, skill against copy | .239 | .388 | .419 | .421 |
| The window of 8 ticks: the food held at dreamed tick 8 | .024 | .057 | .086 | .117 |
| The window of 8 ticks: the food held for, ticks | 1.67 | 2.00 | 2.33 | 3.00 |
| The CNN that sees, 16 frames (vm-00143): the food held for, ticks | 3.33 | 6.00 | 8.50 | 8.00 |

A ruler through the last two frames holds the food for 10 ticks (.590 at dreamed tick 8); a frame held still for 1.

- **The owner's question: no plateau was reached in 240,000 ticks.** By the reading set before the lives ("still learning at its end": the last quarter better than the third by more than two standard errors), the life with the window of 16 ticks holds the exam's food at dreamed tick 8 in .347 of the cases in its last quarter against .289 in the third (.057 ± .023).
- **It holds on other discs.** On two exams of discs this report had not used the step from the third quarter to the last repeats: .085 ± .013 and .067 ± .023 at dreamed tick 8 (.267, then .352; .282, then .349). The independent reader found this with a dream loop of their own; it is scored again here by the project's scoring. The same checkpoints of the same life: it says the step is not a matter of the working exam's discs, not what another run or seed would do.
- **Whether the food was still rising at the very end cannot be read** (found by the independent reader). Inside the last quarter its six checkpoints show a slope of .037 ± .110 for 100,000 ticks: a life that went level near 190,000 ticks and one still rising fit alike. The poison, the slower disc, leaves the floor late and was still rising inside the last quarter (.138 ± .059).
- **The gains have shrunk since the first quarter** (.142, .098 and .057 a quarter at dreamed tick 8; the last less the first −.085 ± .034), and **where the life would level off is not seen:** curves fitted to the 24 checkpoints give anything from where it is now to above the CNN's level, by the curve taken.
- **The plan's second number, the whole ticks held, is coarse:** 5.83 against 5.17 passes the plan's line (0.67 ± 0.24), but the food is held for 5 or 6 ticks at every checkpoint of the second half, one 6 in the third quarter and five in the last (one chance in 25). A finer count of the ticks held agrees (5.77, then 6.41: 0.64 ± 0.22).
- **What it has reached:** 5.83 ticks of the food over its last quarter. The CNN with 16 frames in the same slowed world is level at 8.0 to 8.5 ticks from 130,000 ticks on. The transformer not slowed (another exam, one run each, at 40,000 to 60,000 ticks) holds the food for 6.33 ticks with a window of 16 and for 4.67 with its window of 8: the slowed life is in between, by differences no larger than two runs differ by.
- **Not everything is still learning.** The next frame of new discs has levelled off (skill .419 and .421 in the last two quarters). What the life lives in still improves: its own next tick (skill .574, then .616), a number that predicts each patch with the real patches before it in the same frame.
- **The window of 16 ticks does far more than the window of 8:** over the second half the food is held for 5.50 ticks against 2.67 (2.83 ± 0.17 checkpoint by checkpoint), at every one of the 12 checkpoints. The lead opens in the first half of the life; in the second half it still grows for the poison and not, that can be read, for the food. With the longer window an update also learns from twice the ticks of memory; the two are not separated.
- **With the window of 8 ticks the life is still learning its food too,** in even small steps (.033, .028 and .031 a quarter at dreamed tick 8; 3.00 ticks at its end). Its poison stays near the floor at dreamed tick 8 (.035; a frame held still .018), and in this run its next frame of new discs gets worse in the second half (skill .174, .151, .128) while its own next tick improves.
- **By the size of the disc** (corrected by the independent reader): the window's lead is not the CNN's split of vm-00143, since the window of 8 ticks is behind on food discs of every size. But in its last quarter the life with the window of 16 ticks holds the discs smaller than its own for about a tick fewer than the larger ones (5.00 against 6.17: 1.17 ± 0.17), where the CNN with 16 frames holds both alike (8.17 and 8.17).
- **What one run of one seed can say:** the checkpoints of the three lives of this seed swing together by the moment of the life (a mean correlation of .45 between two lives), so a second run of seed 1 would not be an independent look; and two runs of one slowed life (this window of 8 and vm-00141's, the first 60,000 ticks) differ on the exam's next frame by up to .123 of skill while alike in what they live in.
- **My expectation was wrong.** I had given a plateau or a slowing by the plan's readings two chances in three and "still learning at its end" one in four.
- **The cost:** 3.5 hours for 240,000 ticks alone on the RTX 4090 (19.0 ticks a second). A life twice as long would be about 7 hours; it is a new life, since a checkpoint holds the weights and not the memory.
- **Videos of the dreams** (added on the owner's word): `exp_00144/videos/`, four of them (section 9).
- **An independent reader** dreamed the checkpoints again with a loop of their own, found the measurement and the verdict sound, and found the wording around it too strong in a dozen places and one sentence wrong (the split by size); all of it is rewritten here, with their counts made again.

## What was run

No new code. The one watching transformer (`configs/W1_discs.json`: 8 layers, width 128, every 8 px patch of the 64 x 64 frame a token, 2.17M parameters), the disc world slowed 4 times (`--set env.slow=4`: every speed divided by 4, so the food moves .375 px a tick and the poison .19), seed 1, 240,000 ticks: as much world time as a life not slowed has at 60,000. `online.pred_score = 1`: the model's picture of every frame, made before it learns from that frame, is scored in the life's log.

| Life | Options | Ticks in the window | Parameters | Card | Whose |
|---|---|---|---|---|---|
| OD4Mx | `--set model.ctx=16` | 16 | 2,167,202 | the RTX 4090, alone | the owner's word |
| OD4x | | 8 | 2,166,178 | the RTX 3090, beside the scoring | mine |

- **Why a second life (mine).** Without a life of the same length and the window of 8 ticks, whatever the window of 16 does cannot be told from what a longer life does: vm-00141's two transformer lives slowed 4 times were both 60,000 ticks. It ran on the other card and cost no time. OD4x is vm-00141's OD4 run for 240,000 ticks (the same command but for the number of ticks), so its first 60,000 ticks are a second run of that life.
- **What a longer window changes besides the window.** An update learns from the newest window and from 7 windows drawn from memory (`online.batch = 8`), and memory holds the last 100,000 ticks (`online.replay`). With the window of 16 ticks an update therefore learns from twice the ticks, and a tick costs more: the two are not separated here (as in vm-00139 and vm-00141).
- **Memory holds 100,000 ticks:** from tick 100,000 on the oldest ticks go. In this slowed world that is a quarter of the world time the same memory holds in the world not slowed.

**Scored:** every checkpoint of both lives (10,000 ticks apart, 24 a life) on the exam of the world slowed 4 times (its working set: 16 worlds of new discs, 256 starts), the sharp dream (`--decode pair`), 16 dreamed ticks. The exam reads the slowed world at every 4th world tick, so **a dreamed tick is a tick of the world not slowed** (the food 1.5 px, the poison .75): the model rolls 4 of its own ticks for one. All scoring ran on the RTX 3090, one job at a time, so that the life on the RTX 4090 ran alone. After each life ended: its own world (the world after its last tick, 64 starts) dreamed by its checkpoints at 60,000, 120,000, 180,000 and 240,000 ticks.

**The numbers.**

- *Held at dreamed tick 8:* the share of the discs of a kind within 2 px of their true place at that tick. The plan names this, for the food, as the first number of the verdict: it is the finest of them.
- *Held in most dreams for N ticks:* the first N dreamed ticks at each of which half or more of the discs of that kind are within 2 px. It is a whole number at a checkpoint. A ruler through the last two frames holds the food for 10 ticks and the poison for 12 on this exam.
- *On its course:* the discs that keep the course of the last two real frames through dreamed tick 8. *Share of the true way gone:* 1 keeps the speed. *Off its heading:* the steady sideways error of the first 8 dreamed ticks, px a tick (root mean square over the discs). A dreamed disc that stands still has no sideways error, so this number is read beside the pace.
- *Next frame, skill against copy:* 1 less the model's squared error for the next tick of the world not slowed over the squared error of copying the last frame (on the exam: 4 rolled ticks ahead).
- *The life's own next tick* (from the life's log): the same skill for the picture the life makes of its next tick, one tick of the slowed world ahead, before it learns from it; by stretches of 10,000 ticks.

**The readings, set in the task plan before any life.** A life is cut into four quarters of six checkpoints. For a number, with the standard error of each quarter's mean from the spread of its six checkpoints, and two quarters taken as independent:

- **Still learning at its end:** the last quarter (190,000 to 240,000 ticks) is better than the third (130,000 to 180,000) by more than two standard errors.
- **A plateau:** it is not, and the third is not better than the second (70,000 to 120,000) by more than two standard errors either.
- **Slowing:** the third is better than the second by more than two standard errors and the last is not better than the third.
- **Getting worse:** the last is worse than the third by more than two standard errors.

The verdict was to be given on the exam's food held at dreamed tick 8 and its ticks held, for OD4Mx, with the other numbers and the other life beside it; and the window was to be read as OD4Mx less OD4x at the same checkpoints over the second half of the life.

The readings and my expectations were written into the task plan before the lives started (a copy with its time on disk: `exp_00144/plan_before_lives.md`, 16:22:13; the lives started at 16:22:16). What was added after the lives is marked as such where it stands.

## Results

A "tick" of a dream is a tick of the world not slowed. A quarter of a life is six checkpoints; "the second half" is the 12 checkpoints from 130,000 to 240,000 ticks. Everything is one seed and one run of each life. Sections 2, 5 and 7, and the parts marked so elsewhere, were added after the lives; what the independent reader found is marked as theirs and was counted again here.

### 1. Does the life with the window of 16 ticks keep learning? The exam

![The two lives by their ticks on the exam](images/learning.png)

*The two transformer lives by their ticks on the exam's new discs; grey: vm-00143's CNN with 16 frames in the same slowed world; dashed: a ruler through the last two frames.*

| OD4Mx by quarters of its life: the mean of six checkpoints (the least to the most; the exam) | 10,000 to 60,000 ticks | 70,000 to 120,000 ticks | 130,000 to 180,000 ticks | 190,000 to 240,000 ticks |
|---|---|---|---|---|
| The food held in most dreams for, ticks | 2.50 (1 to 3) | 4.17 (4 to 5) | 5.17 (5 to 6) | 5.83 (5 to 6) |
| The food held at dreamed tick 8, every disc | .049 (.012 to .100) | .191 (.139 to .264) | .289 (.229 to .334) | .347 (.273 to .396) |
| The food on its course: share of the true way gone | .433 (.137 to .646) | .791 (.682 to .889) | .884 (.868 to .900) | .905 (.876 to .920) |
| The food on its course: off its heading by, px a tick (rms; less is better) | .413 (.258 to .510) | .463 (.446 to .499) | .444 (.391 to .481) | .388 (.360 to .467) |
| The food on its course: its heading off by, degrees (rms; less is better) | 40.9 (32.7 to 62.0) | 24.4 (21.7 to 28.1) | 20.2 (17.6 to 22.0) | 17.4 (16.0 to 21.4) |
| The poison held in most dreams for, ticks | 2.67 (2 to 3) | 3.00 (3 to 3) | 4.00 (4 to 4) | 4.67 (4 to 5) |
| The poison held at dreamed tick 8, every disc | .023 (.020 to .025) | .042 (.027 to .070) | .134 (.072 to .189) | .228 (.182 to .266) |
| The poison on its course: share of the true way gone | .103 (.036 to .148) | .240 (.192 to .317) | .421 (.322 to .483) | .560 (.527 to .590) |
| The poison on its course: off its heading by, px a tick (rms; less is better) | .120 (.109 to .134) | .183 (.150 to .224) | .247 (.218 to .273) | .286 (.265 to .302) |
| The poison on its course: its heading off by, degrees (rms; less is better) | 74.9 (60.8 to 98.5) | 61.1 (55.4 to 65.9) | 53.2 (51.2 to 55.6) | 47.1 (45.1 to 49.6) |
| One tick of the world not slowed ahead: skill against copy | .239 (−.028 to .352) | .388 (.356 to .412) | .419 (.404 to .429) | .421 (.416 to .431) |

| OD4Mx by the readings set before any life: each quarter less the one before it ± the standard error (the two quarters taken as independent), the reading, and a straight line through the 12 checkpoints from 130,000 to 240,000 ticks (the exam) | the second quarter less the first | the third less the second | the last less the third | the reading | the line's slope for 100,000 ticks ± its standard error |
|---|---|---|---|---|---|
| The food held in most dreams for, ticks | 1.67 ± 0.38 | 1.00 ± 0.24 | 0.67 ± 0.24 | still learning at its end | 0.84 ± 0.37 |
| The food held at dreamed tick 8, every disc | .142 ± .024 | .098 ± .026 | .057 ± .023 | still learning at its end | .075 ± .036 |
| The food on its course: share of the true way gone | .357 ± .082 | .093 ± .032 | .021 ± .008 | still learning at its end | .029 ± .012 |
| The food on its course: off its heading by, px a tick (rms; less is better) | .050 ± .040 | −.019 ± .017 | −.057 ± .022 | still learning at its end | −.087 ± .030 |
| The food on its course: its heading off by, degrees (rms; less is better) | −16.5 ± 4.6 | −4.2 ± 1.2 | −2.8 ± 1.1 | still learning at its end | −4.2 ± 1.6 |
| The poison held in most dreams for, ticks | 0.33 ± 0.21 | 1.00 ± 0.00 | 0.67 ± 0.21 | still learning at its end | 1.12 ± 0.25 |
| The poison held at dreamed tick 8, every disc | .019 ± .007 | .092 ± .018 | .094 ± .021 | still learning at its end | .160 ± .016 |
| The poison on its course: share of the true way gone | .137 ± .028 | .181 ± .031 | .138 ± .025 | still learning at its end | .220 ± .023 |
| The poison on its course: off its heading by, px a tick (rms; less is better) | .062 ± .013 | .064 ± .015 | .039 ± .010 | getting worse | .066 ± .009 |
| The poison on its course: its heading off by, degrees (rms; less is better) | −13.8 ± 5.7 | −7.9 ± 1.9 | −6.0 ± 1.0 | still learning at its end | −8.5 ± 1.6 |
| One tick of the world not slowed ahead: skill against copy | .149 ± .058 | .031 ± .010 | .002 ± .005 | slowing | .003 ± .007 |

- **The verdict by the plan: still learning at its end.** The food is held at dreamed tick 8 in .347 of the cases in the last quarter against .289 in the third (.057 ± .023: 2.5 standard errors). The plan's second number, the whole ticks held, passes its line too (5.83 against 5.17: 0.67 ± 0.24), but it is a whole number that is 5 or 6 at every checkpoint of the second half, and a standard error says little of it; section 2 counts it another way. The life did not reach a plateau by the plan's reading.
- **What the reading says is that the last quarter is better than the third.** Whether the food was still rising inside the last quarter is another question, and six checkpoints do not answer it (section 2).
- **The gains have shrunk since the first quarter.** The food at dreamed tick 8 gains .142, .098 and .057 from quarter to quarter, the ticks held 1.67, 1.00 and 0.67. The last gain is smaller than the first by .085 ± .034 (1.00 ± 0.45 ticks); that it is smaller than the one before it is within one standard error (.041 ± .042; 0.33 ± 0.41 ticks).
- **The food's pace hardly moves in the second half:** .884 of the true way in the third quarter and .905 in the last (.021 ± .008). Its heading is the better in the last quarter (.444 px a tick, then .388; 20.2 degrees, then 17.4).
- **The poison, the slower disc, is still climbing at an even rate.** At dreamed tick 8 it stays near the floor of a frame held still (.018) for about 100,000 ticks (.027 at 100,000), and then gains .092 and .094 a quarter (.134 in the third quarter, .228 in the last) and .181 and .138 of its pace (.421, then .560). By the plan's reading its heading in px a tick is "getting worse" (.247, then .286): a dreamed disc that hardly moves has little sideways error, and this one moves more and more of its way. In degrees its heading improves (53.2, then 47.1).
- **The next frame has levelled off** ("slowing" by the plan's reading): skill against copy .388, .419 and .421 in the last three quarters (the last step .002 ± .005).

By stretches of 30,000 ticks:

| By stretches of 30,000 ticks: the food held in most dreams for, ticks (three checkpoints each; the exam) | to 30,000 | to 60,000 | to 90,000 | to 120,000 | to 150,000 | to 180,000 | to 210,000 | to 240,000 |
|---|---|---|---|---|---|---|---|---|
| OD4Mx: the window of 16 ticks | 2.00 | 3.00 | 4.00 | 4.33 | 5.33 | 5.00 | 5.67 | 6.00 |
| OD4x: the window of 8 ticks | 1.33 | 2.00 | 2.00 | 2.00 | 2.33 | 2.33 | 3.00 | 3.00 |

| By stretches of 30,000 ticks: the food held at dreamed tick 8, every disc (three checkpoints each; the exam) | to 30,000 | to 60,000 | to 90,000 | to 120,000 | to 150,000 | to 180,000 | to 210,000 | to 240,000 |
|---|---|---|---|---|---|---|---|---|
| OD4Mx: the window of 16 ticks | .024 | .074 | .148 | .234 | .301 | .277 | .345 | .348 |
| OD4x: the window of 8 ticks | .022 | .026 | .050 | .064 | .077 | .094 | .111 | .122 |

| By stretches of 30,000 ticks: the poison held at dreamed tick 8, every disc (three checkpoints each; the exam) | to 30,000 | to 60,000 | to 90,000 | to 120,000 | to 150,000 | to 180,000 | to 210,000 | to 240,000 |
|---|---|---|---|---|---|---|---|---|
| OD4Mx: the window of 16 ticks | .023 | .023 | .033 | .051 | .105 | .163 | .210 | .246 |
| OD4x: the window of 8 ticks | .023 | .020 | .021 | .022 | .029 | .035 | .036 | .035 |

| By stretches of 30,000 ticks: one tick of the world not slowed ahead: skill against copy (three checkpoints each; the exam) | to 30,000 | to 60,000 | to 90,000 | to 120,000 | to 150,000 | to 180,000 | to 210,000 | to 240,000 |
|---|---|---|---|---|---|---|---|---|
| OD4Mx: the window of 16 ticks | .150 | .328 | .371 | .406 | .417 | .421 | .425 | .417 |
| OD4x: the window of 8 ticks | .047 | .178 | .186 | .163 | .168 | .135 | .136 | .120 |

### 2. How firm "still learning" is (added after the lives; none of it is a reading of the plan)

**The whole ticks held are a coarse number.** (Found by the independent reader.)

| The whole ticks held at the 12 checkpoints of the second half, and how many of the 924 ways of putting six of the 12 checkpoints last give the last six as many of the higher value or more | 130,000 to 180,000 ticks | 190,000 to 240,000 ticks | splits as lopsided |
|---|---|---|---|
| OD4Mx: the food | 5, 6, 5, 5, 5, 5 | 6, 5, 6, 6, 6, 6 | 37 of 924 (one in 25) |
| OD4Mx: the poison | 4, 4, 4, 4, 4, 4 | 4, 4, 5, 5, 5, 5 | 28 of 924 (one in 33) |
| OD4x: the food | 2, 2, 3, 2, 2, 3 | 3, 3, 3, 3, 3, 3 | 28 of 924 (one in 33) |
| OD4x: the poison | 3, 3, 3, 3, 3, 3 | 3, 3, 3, 3, 3, 3 | all alike |

| A finer count of the ticks held: the mean number of dreamed ticks a disc is held from the first on (a case ends at its first miss; the exam; by quarters of the life) | 10,000 to 60,000 ticks | 70,000 to 120,000 ticks | 130,000 to 180,000 ticks | 190,000 to 240,000 ticks | the last quarter less the third ± its standard error | the plan's reading on this count |
|---|---|---|---|---|---|---|
| OD4Mx: the food | 2.68 | 4.78 | 5.77 | 6.41 | 0.64 ± 0.22 | still learning at its end |
| OD4Mx: the poison | 2.80 | 3.46 | 4.30 | 5.08 | 0.78 ± 0.16 | still learning at its end |
| OD4x: the food | 1.90 | 2.48 | 2.95 | 3.49 | 0.54 ± 0.11 | still learning at its end |
| OD4x: the poison | 2.52 | 2.65 | 2.78 | 2.88 | 0.09 ± 0.03 | still learning at its end |

- In the second half the food is held for 5 or 6 ticks at every checkpoint: one 6 in the third quarter and five in the last. Of the 924 ways of putting six of the 12 checkpoints last, 37 are as lopsided: one chance in 25. The "0.67 ± 0.24" of section 1 is that count and no more.
- **A finer count carries it:** the mean number of dreamed ticks a food disc is held from the first on is 5.77 in the third quarter and 6.41 in the last (0.64 ± 0.22), and for the poison 4.30 and 5.08 (0.78 ± 0.16).

**Inside the last quarter** (found by the independent reader):

| Inside the last quarter, and the gains against each other (the exam) | a straight line through the six checkpoints from 190,000 to 240,000 ticks: its slope for 100,000 ticks ± its standard error | the last quarter's gain less the gain before it ± its standard error | the last quarter's gain less the first gain ± its standard error |
|---|---|---|---|
| OD4Mx: the food held at dreamed tick 8 | .037 ± .110 | −.041 ± .042 | −.085 ± .034 |
| OD4Mx: the food held in most dreams for, ticks | 0.86 ± 1.00 | −0.33 ± 0.41 | −1.00 ± 0.45 |
| OD4Mx: the food: share of the true way gone | .015 ± .039 | −.073 ± .034 | −.337 ± .083 |
| OD4Mx: the poison held at dreamed tick 8 | .138 ± .059 | .002 ± .036 | .075 ± .022 |
| OD4Mx: the poison held in most dreams for, ticks | 2.29 ± 0.77 | −0.33 ± 0.21 | 0.33 ± 0.30 |
| OD4Mx: the poison: share of the true way gone | .110 ± .056 | −.043 ± .051 | .002 ± .038 |
| OD4Mx: next frame: skill against copy | −.017 ± .016 | −.030 ± .013 | −.148 ± .058 |
| OD4x: the food held at dreamed tick 8 | .070 ± .050 | .003 ± .017 | −.002 ± .013 |
| OD4x: the food held in most dreams for, ticks | 0.00 ± 0.00 | 0.33 ± 0.42 | 0.33 ± 0.30 |
| OD4x: the food: share of the true way gone | .008 ± .093 | −.026 ± .047 | −.128 ± .054 |
| OD4x: the poison held at dreamed tick 8 | −.015 ± .018 | −.006 ± .006 | .003 ± .004 |
| OD4x: the poison held in most dreams for, ticks | 0.00 ± 0.00 | −0.83 ± 0.17 | −0.17 ± 0.17 |
| OD4x: the poison: share of the true way gone | .047 ± .055 | .005 ± .013 | .003 ± .014 |
| OD4x: next frame: skill against copy | −.058 ± .013 | −.001 ± .018 | −.086 ± .039 |

- **The food shows no rise inside the last quarter that six checkpoints can read:** at dreamed tick 8 it is .365, .273, .396, .346, .334 and .365, a slope of .037 ± .110 for 100,000 ticks. A life that went level near 190,000 ticks and one still rising fit these six alike.
- **The poison does still rise inside it:** .138 ± .059 at dreamed tick 8, and its pace .110 ± .056.

**Other samples than the checkpoints:**

| The last quarter less the third by the exam's 16 worlds (each world: two discs of the kind and 16 starts; the worlds as the sample, where the readings take the checkpoints) | 130,000 to 180,000 ticks | 190,000 to 240,000 ticks | the difference ± its standard error over the 16 worlds | worlds where the last quarter is the better | worlds where it is the worse | the middle 95 in a hundred of the difference when the 16 worlds are drawn again (20,000 draws) |
|---|---|---|---|---|---|---|
| OD4Mx: the food held at dreamed tick 8 | .289 | .347 | .057 ± .015 | 14 | 1 | .029 to .085 |
| OD4Mx: the poison held at dreamed tick 8 | .134 | .228 | .094 ± .014 | 16 | 0 | .066 to .121 |
| OD4x: the food held at dreamed tick 8 | .086 | .117 | .031 ± .008 | 13 | 2 | .016 to .046 |
| OD4x: the poison held at dreamed tick 8 | .032 | .035 | .004 ± .004 | 9 | 5 | −.003 to .011 |

| The second half by ranks: over the 12 checkpoints from 130,000 to 240,000 ticks, the pairs of checkpoints of which the later is the better less those of which it is the worse (66 pairs; every number turned so that more is better) | later better less later worse | the share of 200,000 shufflings of the 12 that give as much or more | the correlation of one checkpoint's distance from the straight line with the next one's |
|---|---|---|---|
| OD4Mx: the food held at dreamed tick 8 | 23 | .066 | −0.13 |
| OD4Mx: the food held in most dreams for, ticks | 24 | .032 | −0.23 |
| OD4Mx: the food: share of the true way gone | 28 | .032 | −0.23 |
| OD4Mx: the food: off its heading by, px a tick | 38 | .004 | −0.24 |
| OD4Mx: the poison held at dreamed tick 8 | 56 | .000 | −0.39 |
| OD4Mx: the poison held in most dreams for, ticks | 32 | .002 | 0.43 |
| OD4Mx: the poison: share of the true way gone | 54 | .000 | −0.21 |
| OD4Mx: next frame: skill against copy | −4 | .632 | −0.31 |
| OD4x: the food held at dreamed tick 8 | 47 | .000 | −0.28 |
| OD4x: the food held in most dreams for, ticks | 28 | .008 | −0.15 |
| OD4x: the food: share of the true way gone | 40 | .003 | 0.05 |
| OD4x: the food: off its heading by, px a tick | 10 | .274 | −0.09 |
| OD4x: the poison held at dreamed tick 8 | 14 | .189 | −0.19 |
| OD4x: the poison held in most dreams for, ticks | 0 | 1.000 | 0.92 |
| OD4x: the poison: share of the true way gone | 40 | .003 | −0.43 |
| OD4x: next frame: skill against copy | −50 | 1.000 | −0.05 |

- **By the exam's worlds** (the 16 worlds as the sample): the food's step from the third quarter to the last is .057 ± .015 for OD4Mx, in 14 of the 16 worlds, and the poison's .094 ± .014, in all 16.
- **By ranks over the 12 checkpoints of the second half** (no quarters; OD4Mx): for the poison's share held at dreamed tick 8 and its pace fewer than one order of the 12 checkpoints in 40,000 gives as steady a rise (counted exactly). For the food held at dreamed tick 8 about one shuffling in 15 does (.066), for its ticks held one in 30 (.032), for its heading one in 230 (.004).

**On exams of other discs.** The independent reader dreamed the 12 checkpoints of the second half on two exams of discs this report had not used (the spare seeds 3001 and 3002), with a dream loop of their own that gives this report's stored numbers back on the working exam (section 8). Scored again here through the project's own scoring (`spare144.py`):

| OD4Mx on exams of other discs: the third quarter of the life and the last (the project's own scoring; the spare seeds are neither the working set nor the final set) | the food held at dreamed tick 8: the third quarter, then the last | the food held for, whole ticks: the third quarter, then the last | the food: the finer count of the ticks held: the third quarter, then the last | the poison held at dreamed tick 8: the third quarter, then the last | the poison held for, whole ticks: the third quarter, then the last | the next frame: skill against copy: the third quarter, then the last |
|---|---|---|---|---|---|---|
| The working exam (seed 1001) | .289, then .347 | 5.17, then 5.83 | 5.77, then 6.41 | .134, then .228 | 4.00, then 4.67 | .419, then .421 |
| A spare exam (seed 3001) | .267, then .352 | 5.00, then 5.83 | 5.71, then 6.42 | .117, then .184 | 4.00, then 4.00 | .408, then .408 |
| A spare exam (seed 3002) | .282, then .349 | 5.33, then 5.83 | 5.85, then 6.68 | .139, then .215 | 3.83, then 4.50 | .442, then .440 |
| The spare exams together (the mean of their shares at each checkpoint) | .274, then .351 |  |  |  |  |  |

| OD4Mx on exams of other discs: the third quarter of the life and the last (the project's own scoring; the spare seeds are neither the working set nor the final set) | the food held at dreamed tick 8: the last less the third ± its standard error | the food held for, whole ticks: the last less the third ± its standard error | the food: the finer count of the ticks held: the last less the third ± its standard error | the poison held at dreamed tick 8: the last less the third ± its standard error | the poison held for, whole ticks: the last less the third ± its standard error | the next frame: skill against copy: the last less the third ± its standard error |
|---|---|---|---|---|---|---|
| The working exam (seed 1001) | .057 ± .023 | 0.67 ± 0.24 | 0.64 ± 0.22 | .094 ± .021 | 0.67 ± 0.21 | .002 ± .005 |
| A spare exam (seed 3001) | .085 ± .013 | 0.83 ± 0.17 | 0.72 ± 0.14 | .067 ± .014 | 0.00 ± 0.00 | .000 ± .003 |
| A spare exam (seed 3002) | .067 ± .023 | 0.50 ± 0.27 | 0.83 ± 0.20 | .076 ± .015 | 0.67 ± 0.28 | −.001 ± .004 |
| The spare exams together (the mean of their shares at each checkpoint) | .076 ± .016 |  |  |  |  |  |

| OD4Mx on exams of other discs: the third quarter of the life and the last (the project's own scoring; the spare seeds are neither the working set nor the final set) | the last quarter: the food discs of 9 px or more less those under 9 px, whole ticks ± its standard error | the food discs under 9 px, held at dreamed tick 8: the last quarter less the third ± its standard error | inside the last quarter: the slope of the food held at dreamed tick 8 for 100,000 ticks ± its standard error |
|---|---|---|---|
| The working exam (seed 1001) | 1.17 ± 0.17 | .033 ± .027 | .037 ± .110 |
| A spare exam (seed 3001) | 1.33 ± 0.21 | .074 ± .031 | −.025 ± .048 |
| A spare exam (seed 3002) | 1.33 ± 0.33 | .050 ± .029 | .098 ± .124 |
| The spare exams together (the mean of their shares at each checkpoint) |  |  | .036 ± .083 |

- **The step repeats on both:** the food held at dreamed tick 8 goes from .267 to .352 on one (.085 ± .013) and from .282 to .349 on the other (.067 ± .023), .076 ± .016 on the two together; the finer count of the ticks held rises by 0.72 ± 0.14 and 0.83 ± 0.20. The whole ticks pass the plan's line on one of the two (0.83 ± 0.17 and 0.50 ± 0.27).
- **The poison's share held at dreamed tick 8 rises on both** (.067 ± .014 and .076 ± .015); its whole ticks do not move on one of them (4.00 and 4.00).
- **The next frame is level on both** (.408 and .408; .442 and .440).
- **Inside the last quarter the food's slope is read as little there** (−.025 ± .048 and .098 ± .124 for 100,000 ticks; .036 ± .083 on the two together).
- **What this adds and what it does not:** these are the same 12 checkpoints of the same life, so the spare exams say that the step is not a matter of the working exam's 32 food discs. They do not say what another run or another seed would do.
- The reader's numbers from their own dreams are the same as these to three decimals at dreamed tick 8. By a reader of a disc's place of their own they count steps of .047 ± .022, .075 ± .012 and .066 ± .022 on the three exams (their count, not made again here).

**The checkpoints of the three lives of this seed swing together.** (Found by the independent reader.)

| Do the three lives of seed 1 swing together: the correlation between two lives of a checkpoint's distance from its life's straight line, over the 12 checkpoints from 130,000 to 240,000 ticks (the exam) | OD4Mx and OD4x | OD4Mx and the CNN (CS4Mx) | OD4x and the CNN | the mean of the three | the share of 20,000 shufflings with as high a mean |
|---|---|---|---|---|---|
| The food held at dreamed tick 8 | 0.36 | 0.39 | 0.59 | 0.45 | .008 |
| The food: share of the true way gone | 0.59 | 0.46 | 0.56 | 0.53 | .003 |

| OD4Mx's last step with the swing it shares with the CNN taken out (the food held at dreamed tick 8; the CNN's distance from its own straight line, scaled by least squares, taken off each checkpoint) | the last quarter less the third ± its standard error |
|---|---|
| OD4Mx | .060 ± .021 |

| What the correlation of one checkpoint's distance from the straight line with the next one's reads on 12 independent points (20,000 made-up series) | the mean | the middle 90 in a hundred |
|---|---|---|
| 12 independent points off their own straight line | −0.17 | −0.56 to 0.24 |

- A checkpoint's distance from its life's straight line goes with the same checkpoint's in the other two lives of seed 1, the CNN among them: a mean correlation of .45 for the food held at dreamed tick 8 (one shuffling in 125 gives as much: .008) and .53 for its pace (.003). The three lives share their world, so something of the moment of the life is in every checkpoint (vm-00142 found such a thing in the CNN: section 7).
- **For the verdict:** with the CNN's swing taken out of OD4Mx's checkpoints the last step is .060 ± .021, as before. **For the standard errors:** inside one life they stand; but two lives of one seed are not independent samples, so the "± taking the lives as independent" of section 4 is not the right alternative, and a second run of seed 1 would share a part of this swing. Another seed would not.
- In the first version of this report I read the correlation of one checkpoint's distance from the line with the next one's (−.39 to −.13 for OD4Mx; table "The second half by ranks") as "no sign that the standard errors are too small". The reader showed that this count cannot show it: 12 independent points off their own line read −.17 on average, and anything from −.56 to .24.

**Where it would level off is not seen.** A curve with a level, fitted through the 24 checkpoints:

| A curve with a level through the 24 checkpoints, in two families (least squares; a description after the fact, not a reading of the plan) | the mean of the last six checkpoints | the rest shrinks by the same share in every tick: the level of the best curve | the levels of the curves of that family that fit nearly as well | the rest shrinks ever more slowly (a power of the ticks): the level of the best curve | the levels of the curves of that family that fit nearly as well | the first family's squared error as a share of a straight line's through all 24 | the second family's |
|---|---|---|---|---|---|---|---|
| OD4Mx: the food held at dreamed tick 8 | .347 | .481 | .382 to .901 | none | 1.184 to no upper end | 0.65 | 1.29 |
| OD4Mx: the food held in most dreams for, ticks | 5.83 | 6.46 | 5.75 to 8.50 | none | 13.53 to no upper end | 0.57 | 0.58 |
| OD4Mx: the poison held at dreamed tick 8 | .228 | none | .856 to no upper end | none | .433 to no upper end | 1.03 | 3.86 |
| OD4Mx: next frame: skill against copy | .421 | .413 | .408 to .420 | .462 | .447 to .479 | 0.07 | 0.02 |
| OD4Mx: the life's own next tick: skill against copy (from 20,000 ticks on) | .616 | .624 | .616 to .633 | .948 | .894 to 1.001 | 0.02 | 0.01 |
| OD4x: the food held at dreamed tick 8 | .117 | none | .211 to no upper end | none | .275 to no upper end | 1.01 | 2.87 |
| OD4x: the food held in most dreams for, ticks | 3.00 | none | 2.94 to no upper end | none | 3.40 to no upper end | 1.00 | 1.15 |
| OD4x: the poison held at dreamed tick 8 | .035 | .436 | .035 to no upper end | .312 | .034 to no upper end | 1.00 | 1.36 |
| OD4x: next frame: skill against copy | .128 | .155 | .154 to .158 | .156 | .150 to .170 | 0.31 | 0.39 |
| OD4x: the life's own next tick: skill against copy (from 20,000 ticks on) | .531 | .550 | .537 to .568 | 1.146 | 1.033 to 1.353 | 0.06 | 0.01 |

Two families of curves that fit the food about as well give levels of .481 at dreamed tick 8 and none (a rest that shrinks by the same share in every tick; a rest that shrinks ever more slowly), and of 6.46 ticks and none. Within the first family alone the levels that fit nearly as well run from .382 to .901 and from 5.75 to 8.50 ticks: from where the life already is to above the CNN. For the poison neither family finds a level (its curve is no better than a straight line). The curves say only that these 24 checkpoints do not hold the answer.

### 3. What the life lives in: its own next tick and its own world

![The life's own next tick and its own world](images/own.png)

*Left: the life's picture of its next tick while it lives, by stretches of 10,000 ticks. Middle and right: the life's own world (after its last tick) dreamed by four checkpoints; dotted, the exam at the same checkpoints.*

| The life's own next tick by the readings set before any life (the stretches of 10,000 ticks as the checkpoints: six a quarter) | the mean over 10,000 to 60,000 ticks | the mean over 70,000 to 120,000 ticks | the mean over 130,000 to 180,000 ticks | the mean over 190,000 to 240,000 ticks | the second quarter less the first | the third less the second | the last less the third | the reading | the line's slope for 100,000 ticks over the second half ± its standard error |
|---|---|---|---|---|---|---|---|---|---|
| OD4Mx: skill against copy | −.194 | .483 | .574 | .616 | .677 ± .439 | .091 ± .020 | .042 ± .009 | still learning at its end | .072 ± .004 |
| OD4Mx: the picture, grey levels a pixel (less is better) | 9.01 | 6.29 | 5.71 | 5.42 | −2.71 ± 1.45 | −0.59 ± 0.12 | −0.29 ± 0.06 | still learning at its end | −0.49 ± 0.03 |
| OD4x: skill against copy | −.150 | .391 | .486 | .531 | .541 ± .363 | .094 ± .017 | .045 ± .010 | still learning at its end | .077 ± .005 |
| OD4x: the picture, grey levels a pixel (less is better) | 8.97 | 6.83 | 6.27 | 5.99 | −2.14 ± 1.24 | −0.56 ± 0.10 | −0.28 ± 0.06 | still learning at its end | −0.48 ± 0.04 |

- **Both lives are still learning their own next tick at their end:** skill against copy .574 in the third quarter and .616 in the last with the window of 16 ticks (.042 ± .009), .486 and .531 with the window of 8 (.045 ± .010). Each of these steps is about half the one before it (.091 and .094).
- **What this number is** (made exact by the independent reader): one pass of the model with the real frame as the window's last step, each patch read from the place before it. So every patch is predicted from the window's earlier frames and from the real patches before it in the same frame; it is not a frame made without being shown. It is one tick of the slowed world ahead, a quarter of the exam's "next frame", on the discs the life has always seen: it does not stand beside the exam's number. The reader made both pictures on the life's own world after its end, with the weights at 120,000, 180,000 and 240,000 ticks: skill .535, .593 and .636 the log's way and .485, .545 and .590 with the frame decoded without being shown (their count, not made again here). The trend is the same either way.

The life's own world, dreamed by four of its checkpoints (64 starts; the same world and starts for all four):

| OD4Mx on the life's own world (the world after its last tick, 64 starts; dreamed by four checkpoints) | the checkpoint at 60,000 ticks | the checkpoint at 120,000 ticks | the checkpoint at 180,000 ticks | the checkpoint at 240,000 ticks |
|---|---|---|---|---|
| The food held in most dreams for, ticks | 3 | 5 | 5 | 6 |
| The food held at dreamed tick 8, every disc | .062 | .195 | .273 | .398 |
| The food on its course: share of the true way gone | .654 | .947 | .969 | .962 |
| The food on its course: off its heading by, px a tick (rms; less is better) | .504 | .384 | .308 | .272 |
| The food on its course: its heading off by, degrees (rms; less is better) | 29.8 | 15.5 | 12.1 | 10.9 |
| The poison held in most dreams for, ticks | 3 | 4 | 5 | 5 |
| The poison held at dreamed tick 8, every disc | .008 | .094 | .203 | .305 |
| The poison on its course: share of the true way gone | .143 | .365 | .559 | .659 |
| The poison on its course: off its heading by, px a tick (rms; less is better) | .183 | .209 | .276 | .287 |
| The poison on its course: its heading off by, degrees (rms; less is better) | 52.7 | 50.2 | 49.8 | 38.7 |
| One tick of the world not slowed ahead: skill against copy | .544 | .673 | .713 | .738 |
| Food discs on their course through dreamed tick 8 | 45 | 45 | 45 | 45 |
| A ruler through the last two frames: the food held for, ticks; the poison | 6; 14 | 6; 14 | 6; 14 | 6; 14 |

| OD4x on the life's own world (the world after its last tick, 64 starts; dreamed by four checkpoints) | the checkpoint at 60,000 ticks | the checkpoint at 120,000 ticks | the checkpoint at 180,000 ticks | the checkpoint at 240,000 ticks |
|---|---|---|---|---|
| The food held in most dreams for, ticks | 2 | 2 | 3 | 3 |
| The food held at dreamed tick 8, every disc | .023 | .016 | .070 | .172 |
| The food on its course: share of the true way gone | .438 | .591 | .716 | .765 |
| The food on its course: off its heading by, px a tick (rms; less is better) | .460 | .742 | .569 | .590 |
| The food on its course: its heading off by, degrees (rms; less is better) | 43.5 | 47.5 | 33.8 | 35.2 |
| The poison held in most dreams for, ticks | 2 | 2 | 3 | 3 |
| The poison held at dreamed tick 8, every disc | .031 | .016 | .016 | .016 |
| The poison on its course: share of the true way gone | .056 | .096 | .071 | .158 |
| The poison on its course: off its heading by, px a tick (rms; less is better) | .094 | .230 | .148 | .176 |
| The poison on its course: its heading off by, degrees (rms; less is better) | 77.3 | 72.4 | 75.9 | 73.8 |
| One tick of the world not slowed ahead: skill against copy | .365 | .472 | .552 | .585 |
| Food discs on their course through dreamed tick 8 | 45 | 45 | 45 | 45 |
| A ruler through the last two frames: the food held for, ticks; the poison | 6; 14 | 6; 14 | 6; 14 | 6; 14 |

| The life's own world: the checkpoint at 240,000 ticks less the one at 180,000, with the 64 starts as the sample (the weights' own swing from checkpoint to checkpoint is not in this standard error) | the checkpoint at 180,000 ticks | at 240,000 ticks | the difference ± its standard error over the starts | cases (two discs a start) |
|---|---|---|---|---|
| OD4Mx: the food held at dreamed tick 8 | .273 | .398 | .125 ± .047 | 128 |
| OD4Mx: the poison held at dreamed tick 8 | .203 | .305 | .102 ± .045 | 128 |
| OD4x: the food held at dreamed tick 8 | .070 | .172 | .102 ± .042 | 128 |
| OD4x: the poison held at dreamed tick 8 | .016 | .016 | .000 ± .016 | 128 |

- **With the window of 16 ticks the life's own discs are dreamed better at each of the four checkpoints:** the food held at dreamed tick 8 in .062, .195, .273 and .398 of the cases, the poison in .008, .094, .203 and .305, and the next frame's skill .544, .673, .713 and .738. On the exam the next frame is level from 130,000 ticks on (section 1).
- **The last of these steps is one pair of checkpoints on 128 cases:** .125 ± .047 for the food with the 64 starts as the sample, and the swing of the weights from checkpoint to checkpoint is not in that standard error. What stands firmly on what the life lives in is the log's number above.
- **These ticks do not stand beside the exam's:** a ruler through the last two frames holds this world's food for 6 ticks, where it holds the exam's for 10 (vm-00143). It is one world with two food discs, and four checkpoints are too few for the plan's readings.
- With the window of 8 ticks the life's own food is held at dreamed tick 8 in .023, .016, .070 and .172 of the cases and its own poison stays at the floor (.016).

| The life's own picture of its next tick, by stretches of 10,000 ticks (from the life's log: read before it learns from the frame; one tick of the slowed world ahead; grey levels a pixel, rms) | OD4Mx: the picture | OD4Mx: copying the last frame | OD4Mx: skill against copy | OD4x: the picture | OD4x: copying the last frame | OD4x: skill against copy |
|---|---|---|---|---|---|---|
| 1 to 10,000 | 16.12 | 8.77 | −2.376 | 15.08 | 8.77 | −1.954 |
| 10,001 to 20,000 | 8.52 | 8.73 | .047 | 8.45 | 8.73 | .061 |
| 20,001 to 30,000 | 7.86 | 8.73 | .190 | 7.99 | 8.73 | .163 |
| 30,001 to 40,000 | 7.47 | 8.74 | .270 | 7.66 | 8.74 | .232 |
| 40,001 to 50,000 | 7.18 | 8.76 | .327 | 7.43 | 8.76 | .281 |
| 50,001 to 60,000 | 6.88 | 8.72 | .377 | 7.20 | 8.72 | .318 |
| 60,001 to 70,000 | 6.69 | 8.76 | .417 | 7.10 | 8.76 | .343 |
| 70,001 to 80,000 | 6.50 | 8.74 | .447 | 6.98 | 8.74 | .362 |
| 80,001 to 90,000 | 6.33 | 8.75 | .476 | 6.86 | 8.75 | .385 |
| 90,001 to 100,000 | 6.19 | 8.76 | .501 | 6.77 | 8.76 | .403 |
| 100,001 to 110,000 | 6.08 | 8.76 | .519 | 6.68 | 8.76 | .419 |
| 110,001 to 120,000 | 5.96 | 8.77 | .538 | 6.58 | 8.77 | .437 |
| 120,001 to 130,000 | 5.88 | 8.75 | .548 | 6.45 | 8.75 | .456 |
| 130,001 to 140,000 | 5.82 | 8.76 | .559 | 6.38 | 8.76 | .470 |
| 140,001 to 150,000 | 5.75 | 8.74 | .568 | 6.32 | 8.74 | .478 |
| 150,001 to 160,000 | 5.64 | 8.76 | .585 | 6.19 | 8.76 | .501 |
| 160,001 to 170,000 | 5.62 | 8.72 | .585 | 6.18 | 8.72 | .498 |
| 170,001 to 180,000 | 5.53 | 8.74 | .600 | 6.11 | 8.74 | .511 |
| 180,001 to 190,000 | 5.47 | 8.70 | .605 | 6.04 | 8.70 | .519 |
| 190,001 to 200,000 | 5.47 | 8.73 | .608 | 6.05 | 8.73 | .520 |
| 200,001 to 210,000 | 5.45 | 8.75 | .611 | 6.03 | 8.75 | .526 |
| 210,001 to 220,000 | 5.44 | 8.77 | .615 | 6.01 | 8.77 | .531 |
| 220,001 to 230,000 | 5.35 | 8.79 | .629 | 5.93 | 8.79 | .544 |
| 230,001 to 240,000 | 5.31 | 8.73 | .630 | 5.89 | 8.73 | .545 |

### 4. The window: 16 ticks against 8

| The window: the two lives over the 12 checkpoints from 130,000 to 240,000 ticks (the exam; the mean, the least to the most), and the window of 16 ticks less the window of 8 at the same checkpoints | OD4Mx: the window of 16 ticks | OD4x: the window of 8 ticks | OD4Mx less OD4x: the mean difference ± its standard error checkpoint by checkpoint (± taking the lives as independent) | of the 12 checkpoints, OD4Mx the better at | the difference over 10,000 to 60,000 ticks | the difference over 70,000 to 120,000 ticks | the difference over 130,000 to 180,000 ticks | the difference over 190,000 to 240,000 ticks |
|---|---|---|---|---|---|---|---|---|
| The food held in most dreams for, ticks | 5.50 (5 to 6) | 2.67 (2 to 3) | 2.83 ± 0.17 (± 0.21) | 12 | 0.83 | 2.17 | 2.83 | 2.83 |
| The food held at dreamed tick 8, every disc | .318 (.229 to .396) | .101 (.059 to .146) | .217 ± .011 (± .016) | 12 | .025 | .134 | .204 | .230 |
| The food on its course: share of the true way gone | .894 (.868 to .920) | .598 (.516 to .675) | .296 ± .012 (± .016) | 12 | .180 | .333 | .323 | .268 |
| The food on its course: off its heading by, px a tick (rms; less is better) | .416 (.360 to .481) | .558 (.504 to .594) | −.142 ± .017 (± .016) | 12 | .009 | −.093 | −.115 | −.169 |
| The food on its course: its heading off by, degrees (rms; less is better) | 18.8 (16.0 to 22.0) | 40.8 (36.1 to 46.2) | −22.0 ± 0.5 (± 1.0) | 12 | −17.8 | −24.2 | −22.0 | −22.0 |
| The poison held in most dreams for, ticks | 4.33 (4 to 5) | 3.00 (3 to 3) | 1.33 ± 0.14 (± 0.14) | 12 | 0.67 | 0.83 | 1.00 | 1.67 |
| The poison held at dreamed tick 8, every disc | .181 (.072 to .266) | .033 (.023 to .045) | .148 ± .017 (± .018) | 12 | .002 | .020 | .103 | .193 |
| The poison on its course: share of the true way gone | .491 (.322 to .590) | .137 (.110 to .178) | .353 ± .021 (± .025) | 12 | .024 | .138 | .297 | .409 |
| The poison on its course: off its heading by, px a tick (rms; less is better) | .266 (.218 to .302) | .194 (.159 to .234) | .073 ± .006 (± .010) | 0 | −.035 | −.003 | .069 | .077 |
| The poison on its course: its heading off by, degrees (rms; less is better) | 50.1 (45.1 to 55.6) | 81.4 (76.6 to 85.4) | −31.3 ± 1.0 (± 1.3) | 12 | −11.8 | −22.3 | −28.9 | −33.6 |
| One tick of the world not slowed ahead: skill against copy | .420 (.404 to .431) | .140 (.115 to .171) | .281 ± .006 (± .006) | 12 | .127 | .214 | .268 | .293 |

- **The window of 16 ticks is far ahead, at every checkpoint of the second half.** The food is held for 5.50 ticks against 2.67 (2.83 ± 0.17 checkpoint by checkpoint) and at dreamed tick 8 in .318 of the cases against .101; it goes .894 of its true way against .598. The poison is held for 4.33 ticks against 3.00, at dreamed tick 8 in .181 against .033. The next frame's skill is .420 against .140.
- **Not separated:** with the window of 16 ticks an update also learns from twice the ticks of memory (section "What was run").

| The window's lead (OD4Mx less OD4x at the same checkpoints) in the two quarters of the second half (the exam) | 130,000 to 180,000 ticks | 190,000 to 240,000 ticks | the last quarter's lead less the third's ± its standard error |
|---|---|---|---|
| the food held in most dreams for, ticks | 2.83 | 2.83 | 0.00 ± 0.35 |
| the food held at dreamed tick 8 | .204 | .230 | .026 ± .022 |
| the food: share of the true way gone | .323 | .268 | −.055 ± .017 |
| the poison held in most dreams for, ticks | 1.00 | 1.67 | 0.67 ± 0.21 |
| the poison held at dreamed tick 8 | .103 | .193 | .090 ± .022 |
| the poison: share of the true way gone | .297 | .409 | .112 ± .025 |
| next frame: skill against copy | .268 | .293 | .025 ± .010 |

- **The lead opens in the first half of the life; in the second half it still grows for the poison and not, that can be read, for the food.** For the food at dreamed tick 8 it is .025, .134, .204 and .230 by quarters (the last less the third .026 ± .022), in whole ticks 2.83 and 2.83, and in the pace it shrinks (.323, then .268). For the poison at dreamed tick 8 it is .002, .020, .103 and .193 (the last less the third .090 ± .022).

The life with the window of 8 ticks, by the same readings:

| OD4x by quarters of its life: the mean of six checkpoints (the least to the most; the exam) | 10,000 to 60,000 ticks | 70,000 to 120,000 ticks | 130,000 to 180,000 ticks | 190,000 to 240,000 ticks |
|---|---|---|---|---|
| The food held in most dreams for, ticks | 1.67 (1 to 2) | 2.00 (2 to 2) | 2.33 (2 to 3) | 3.00 (3 to 3) |
| The food held at dreamed tick 8, every disc | .024 (.016 to .031) | .057 (.033 to .066) | .086 (.059 to .102) | .117 (.092 to .146) |
| The food on its course: share of the true way gone | .254 (.120 to .375) | .458 (.336 to .587) | .560 (.516 to .620) | .636 (.586 to .675) |
| The food on its course: off its heading by, px a tick (rms; less is better) | .404 (.305 to .518) | .556 (.460 to .728) | .559 (.504 to .583) | .557 (.520 to .594) |
| The food on its course: its heading off by, degrees (rms; less is better) | 58.7 (50.6 to 72.4) | 48.6 (44.7 to 53.8) | 42.2 (40.0 to 46.2) | 39.3 (36.1 to 40.9) |
| The poison held in most dreams for, ticks | 2.00 (2 to 2) | 2.17 (2 to 3) | 3.00 (3 to 3) | 3.00 (3 to 3) |
| The poison held at dreamed tick 8, every disc | .021 (.018 to .025) | .022 (.020 to .025) | .032 (.023 to .043) | .035 (.025 to .045) |
| The poison on its course: share of the true way gone | .079 (.042 to .094) | .103 (.087 to .116) | .124 (.110 to .139) | .151 (.121 to .178) |
| The poison on its course: off its heading by, px a tick (rms; less is better) | .155 (.107 to .189) | .185 (.157 to .220) | .179 (.159 to .201) | .209 (.186 to .234) |
| The poison on its course: its heading off by, degrees (rms; less is better) | 86.7 (82.3 to 96.3) | 83.4 (80.9 to 86.0) | 82.1 (79.0 to 85.4) | 80.7 (76.6 to 83.7) |
| One tick of the world not slowed ahead: skill against copy | .112 (−.023 to .188) | .174 (.148 to .209) | .151 (.132 to .171) | .128 (.115 to .148) |

| OD4x by the readings set before any life: each quarter less the one before it ± the standard error (the two quarters taken as independent), the reading, and a straight line through the 12 checkpoints from 130,000 to 240,000 ticks (the exam) | the second quarter less the first | the third less the second | the last less the third | the reading | the line's slope for 100,000 ticks ± its standard error |
|---|---|---|---|---|---|
| The food held in most dreams for, ticks | 0.33 ± 0.21 | 0.33 ± 0.21 | 0.67 ± 0.21 | still learning at its end | 0.98 ± 0.30 |
| The food held at dreamed tick 8, every disc | .033 ± .006 | .028 ± .008 | .031 ± .011 | still learning at its end | .056 ± .012 |
| The food on its course: share of the true way gone | .204 ± .050 | .103 ± .036 | .076 ± .020 | still learning at its end | .110 ± .030 |
| The food on its course: off its heading by, px a tick (rms; less is better) | .152 ± .055 | .003 ± .046 | −.002 ± .016 | a plateau | −.016 ± .023 |
| The food on its course: its heading off by, degrees (rms; less is better) | −10.0 ± 3.7 | −6.4 ± 1.6 | −2.9 ± 1.2 | still learning at its end | −4.5 ± 1.7 |
| The poison held in most dreams for, ticks | 0.17 ± 0.17 | 0.83 ± 0.17 | 0.00 ± 0.00 | slowing | 0.00 ± 0.00 |
| The poison held at dreamed tick 8, every disc | .001 ± .001 | .010 ± .003 | .004 ± .004 | slowing | .005 ± .006 |
| The poison on its course: share of the true way gone | .024 ± .009 | .021 ± .006 | .026 ± .010 | still learning at its end | .044 ± .013 |
| The poison on its course: off its heading by, px a tick (rms; less is better) | .031 ± .015 | −.007 ± .012 | .030 ± .010 | getting worse | .047 ± .013 |
| The poison on its course: its heading off by, degrees (rms; less is better) | −3.3 ± 2.3 | −1.3 ± 1.2 | −1.4 ± 1.5 | a plateau | −3.1 ± 2.0 |
| One tick of the world not slowed ahead: skill against copy | .062 ± .038 | −.023 ± .012 | −.024 ± .009 | getting worse | −.046 ± .008 |

- **Its food is still learning at its end too, in even steps:** .033, .028 and .031 a quarter at dreamed tick 8 (.117 in the last quarter), and 3.00 ticks held against 2.33 (2, 2, 3, 2, 2 and 3 ticks at the checkpoints of the third quarter, 3 at each of the last). Its last quarter (3.00 ticks, .117) is about where the window of 16 ticks is at 60,000 ticks (3 ticks, .100).
- **Its poison is near the floor at dreamed tick 8 to the end** (.035; a frame held still: .018), and held for 3 ticks from 130,000 ticks on, where a frame held still is held for 2 ("slowing" by the reading). By the finer count it still gains a little (2.78, then 2.88 ticks).
- **In this run its next frame on the exam gets worse** ("getting worse" by the reading): skill .174, .151 and .128 in the last three quarters, while its own next tick goes on improving (section 3). It is one run, and the other run of this life was .091 higher at 60,000 ticks (section 6). The life with the window of 16 ticks does not show it.

### 5. The exam's food by the size of the disc

vm-00143 found that the CNN with fewer than 16 consecutive frames loses the exam's food discs smaller than the life's own two (9.5 and 10.9 px). The same split here (from the stored arrays):

![The exam's food by the size of the disc](images/by_size.png)

| The exam's food by the size of the disc, by quarters of the life (the exam's 32 food discs: 14 under 9 px (8.0 to 8.8) and 18 of 9 px or more (9.1 to 10.9); the life's own two are 9.5 and 10.9 px) | 10,000 to 60,000 ticks | 70,000 to 120,000 ticks | 130,000 to 180,000 ticks | 190,000 to 240,000 ticks |
|---|---|---|---|---|
| OD4Mx, food discs under 9 px: held in most dreams for, ticks | 2.50 (1 to 3) | 4.17 (4 to 5) | 4.83 (4 to 5) | 5.00 (4 to 6) |
| OD4Mx, food discs under 9 px: held at dreamed tick 8 | .050 | .228 | .287 | .320 |
| OD4Mx, food discs 9 px or more: held in most dreams for, ticks | 2.33 (1 to 3) | 4.00 (3 to 5) | 5.33 (5 to 6) | 6.17 (5 to 7) |
| OD4Mx, food discs 9 px or more: held at dreamed tick 8 | .048 | .163 | .291 | .367 |
| OD4x, food discs under 9 px: held in most dreams for, ticks | 1.83 (1 to 2) | 1.83 (1 to 2) | 2.00 (2 to 2) | 2.83 (2 to 3) |
| OD4x, food discs under 9 px: held at dreamed tick 8 | .033 | .076 | .109 | .123 |
| OD4x, food discs 9 px or more: held in most dreams for, ticks | 1.67 (1 to 2) | 2.00 (2 to 2) | 2.67 (2 to 3) | 3.00 (3 to 3) |
| OD4x, food discs 9 px or more: held at dreamed tick 8 | .017 | .043 | .067 | .112 |

| The window by the size of the food disc, over the 12 checkpoints from 130,000 to 240,000 ticks (the exam) | OD4Mx: the window of 16 ticks | OD4x: the window of 8 ticks | OD4Mx less OD4x ± its standard error checkpoint by checkpoint (± taking the lives as independent) |
|---|---|---|---|
| Food discs under 9 px: held in most dreams for, ticks | 4.92 | 2.42 | 2.50 ± 0.23 (± 0.21) |
| Food discs under 9 px: held at dreamed tick 8 | .304 | .116 | .188 ± .015 (± .016) |
| Food discs 9 px or more: held in most dreams for, ticks | 5.75 | 2.83 | 2.92 ± 0.23 (± 0.24) |
| Food discs 9 px or more: held at dreamed tick 8 | .329 | .089 | .240 ± .011 (± .019) |

- **The window's lead is not the CNN's split:** the life with the window of 8 ticks is behind on discs of every size (by 2.50 ticks on the smaller and 2.92 on the larger over the second half), and at dreamed tick 8 it holds the smaller ones a little more often than the larger (.116 against .089).

| The exam's food discs of 9 px or more less those under 9 px, at the same checkpoints (whole ticks held; the three lives have the same seed and so the same own discs of 9.5 and 10.9 px) | the difference over 10,000 to 60,000 ticks | the difference over 70,000 to 120,000 ticks | the difference over 130,000 to 180,000 ticks | the difference over 190,000 to 240,000 ticks | the last quarter's difference ± its standard error | of its six checkpoints, the larger discs ahead at | the last quarter: the smaller discs held for, ticks | the last quarter: the larger discs held for, ticks | the last quarter: the difference at dreamed tick 8 ± its standard error | the last quarter, over the 32 discs: the rank correlation of a disc's radius with the dreamed ticks at which it is held | the share of 20,000 shufflings with as strong a correlation |
|---|---|---|---|---|---|---|---|---|---|---|---|
| OD4Mx: the window of 16 ticks | −0.17 | −0.17 | 0.50 | 1.17 | 1.17 ± 0.17 | 6 | 5.00 | 6.17 | .048 ± .012 | 0.40 | .025 |
| OD4x: the window of 8 ticks | −0.17 | 0.17 | 0.67 | 0.17 | 0.17 ± 0.17 | 1 | 2.83 | 3.00 | −.011 ± .007 | 0.27 | .137 |
| vm-00143's CS4Mx: the CNN that sees, 16 frames every tick | 0.00 | 0.17 | 0.00 | 0.00 | 0.00 ± 0.37 | 2 | 8.17 | 8.17 | −.010 ± .024 | −0.11 | .532 |

- **But the life with the window of 16 ticks does hold the smaller discs for fewer ticks at its end** (found by the independent reader; the first version of this report said "neither transformer life shows the CNN's split", which was wrong for this life). In its last quarter the 14 discs under 9 px are held for 5.00 ticks and the 18 larger for 6.17: 1.17 ± 0.17 at the same checkpoints, the larger ahead at 6 of 6. The difference opens in the second half (−0.17, −0.17, 0.50 and 1.17 by quarters). Over the 32 discs a larger one is held at more dreamed ticks in the last quarter (a rank correlation of .40; one shuffling in 40 gives as much). On the two spare exams the difference in the last quarter is 1.33 ± 0.21 and 1.33 ± 0.33 ticks.
- **The CNN with the same 16 frames, in the same world, holds both alike** (8.17 and 8.17 ticks in its last quarter: 0.00 ± 0.37; a rank correlation of −.11).

| The exam's food by the size of the disc, by the readings set before any life | the second quarter less the first | the third less the second | the last less the third | the reading |
|---|---|---|---|---|
| OD4Mx, food discs under 9 px: held in most dreams for, ticks | 1.67 ± 0.38 | 0.67 ± 0.24 | 0.17 ± 0.31 | slowing |
| OD4Mx, food discs under 9 px: held at dreamed tick 8 | .178 ± .028 | .060 ± .031 | .033 ± .027 | a plateau |
| OD4Mx, food discs 9 px or more: held in most dreams for, ticks | 1.67 ± 0.42 | 1.33 ± 0.33 | 0.83 ± 0.37 | still learning at its end |
| OD4Mx, food discs 9 px or more: held at dreamed tick 8 | .115 ± .025 | .128 ± .028 | .076 ± .026 | still learning at its end |
| OD4x, food discs under 9 px: held in most dreams for, ticks | 0.00 ± 0.24 | 0.17 ± 0.17 | 0.83 ± 0.17 | still learning at its end |
| OD4x, food discs under 9 px: held at dreamed tick 8 | .043 ± .010 | .033 ± .012 | .013 ± .014 | slowing |
| OD4x, food discs 9 px or more: held in most dreams for, ticks | 0.33 ± 0.21 | 0.67 ± 0.21 | 0.33 ± 0.21 | slowing |
| OD4x, food discs 9 px or more: held at dreamed tick 8 | .025 ± .007 | .024 ± .011 | .045 ± .013 | still learning at its end |

| The last quarter less the third on the exam's food discs under 9 px and of 9 px or more, and the two steps against each other (the larger discs less the smaller at the same checkpoints) | the step on the discs under 9 px | the step on the discs of 9 px or more | the second step less the first ± its standard error (from the differences at the same checkpoints, the two quarters taken as independent) | the larger discs less the smaller over the 12 checkpoints from 130,000 to 240,000 ticks ± its standard error |
|---|---|---|---|---|
| OD4Mx: the food held at dreamed tick 8 | .033 | .076 | .044 ± .025 | .026 ± .013 |
| OD4x: the food held at dreamed tick 8 | .013 | .045 | .031 ± .013 | −.027 ± .008 |

- **The last quarter's gain is larger on the larger discs; that the smaller ones have stopped is not shown.** With the window of 16 ticks the step at dreamed tick 8 is .076 on the discs of 9 px or more ("still learning" by the reading) and .033 on the smaller ("a plateau"; its ticks held "slowing"). The two steps differ by .044 ± .025, under two standard errors. On the two spare exams the smaller discs still gain at dreamed tick 8 (.074 ± .031 and .050 ± .029).
- As in vm-00143, this seed's own food discs are both large, so "smaller" and "of a size the life has not seen" are not told apart.

### 6. Beside the CNN, and beside the transformer not slowed

The CNN that sees with 16 frames every tick lived in the same slowed world with the same seed (vm-00143's CS4Mx), and was scored on the same exam:

| Beside the CNN in the same slowed world, by quarters of the life: the food held in most dreams for, ticks (the means of six checkpoints; the exam) | 10,000 to 60,000 ticks | 70,000 to 120,000 ticks | 130,000 to 180,000 ticks | 190,000 to 240,000 ticks |
|---|---|---|---|---|
| OD4Mx: the window of 16 ticks | 2.50 | 4.17 | 5.17 | 5.83 |
| OD4x: the window of 8 ticks | 1.67 | 2.00 | 2.33 | 3.00 |
| vm-00143's CS4Mx: the CNN that sees, 16 frames every tick | 3.33 | 6.00 | 8.50 | 8.00 |

| Beside the CNN in the same slowed world, by quarters of the life: the food held at dreamed tick 8, every disc (the means of six checkpoints; the exam) | 10,000 to 60,000 ticks | 70,000 to 120,000 ticks | 130,000 to 180,000 ticks | 190,000 to 240,000 ticks |
|---|---|---|---|---|
| OD4Mx: the window of 16 ticks | .049 | .191 | .289 | .347 |
| OD4x: the window of 8 ticks | .024 | .057 | .086 | .117 |
| vm-00143's CS4Mx: the CNN that sees, 16 frames every tick | .173 | .350 | .563 | .545 |

| Beside the CNN in the same slowed world, by quarters of the life: the food on its course: off its heading by, px a tick (rms; less is better) (the means of six checkpoints; the exam) | 10,000 to 60,000 ticks | 70,000 to 120,000 ticks | 130,000 to 180,000 ticks | 190,000 to 240,000 ticks |
|---|---|---|---|---|
| OD4Mx: the window of 16 ticks | .413 | .463 | .444 | .388 |
| OD4x: the window of 8 ticks | .404 | .556 | .559 | .557 |
| vm-00143's CS4Mx: the CNN that sees, 16 frames every tick | .499 | .341 | .201 | .207 |

| Beside the CNN in the same slowed world, by quarters of the life: the poison held in most dreams for, ticks (the means of six checkpoints; the exam) | 10,000 to 60,000 ticks | 70,000 to 120,000 ticks | 130,000 to 180,000 ticks | 190,000 to 240,000 ticks |
|---|---|---|---|---|
| OD4Mx: the window of 16 ticks | 2.67 | 3.00 | 4.00 | 4.67 |
| OD4x: the window of 8 ticks | 2.00 | 2.17 | 3.00 | 3.00 |
| vm-00143's CS4Mx: the CNN that sees, 16 frames every tick | 3.83 | 5.67 | 6.50 | 5.67 |

| Beside the CNN in the same slowed world, by quarters of the life: one tick of the world not slowed ahead: skill against copy (the means of six checkpoints; the exam) | 10,000 to 60,000 ticks | 70,000 to 120,000 ticks | 130,000 to 180,000 ticks | 190,000 to 240,000 ticks |
|---|---|---|---|---|
| OD4Mx: the window of 16 ticks | .239 | .388 | .419 | .421 |
| OD4x: the window of 8 ticks | .112 | .174 | .151 | .128 |
| vm-00143's CS4Mx: the CNN that sees, 16 frames every tick | .260 | .395 | .400 | .385 |

| The exam's ruler and its floor (no model) | the food | the poison |
|---|---|---|
| A straight line through the last two frames: held in most dreams for, ticks | 10 | 12 |
| A straight line through the last two frames: held at dreamed tick 8 | .590 | .705 |
| The last frame held still: held in most dreams for, ticks | 1 | 2 |
| The last frame held still: held at dreamed tick 8 | .008 | .018 |

- **The CNN is level from its third quarter on at 8.50 and 8.00 ticks of the food** (.563 and .545 at dreamed tick 8); the transformer with the same 16 ticks has 5.17 and 5.83 (.289 and .347). In its last quarter the transformer holds the food about as the CNN did in its second (6.00 ticks, .350).
- The transformer's food is off its heading by .388 px a tick in the last quarter, the CNN's by .207. The transformer's next-frame skill is a little higher (.421 against .385), a difference smaller than what two runs of one transformer life differed by on this number in their first 60,000 ticks (below).

The transformer in the world not slowed (one run each), and vm-00141's two slowed lives of 60,000 ticks:

| The transformer in the world not slowed at 40,000, 50,000 and 60,000 ticks (one run each; the exam of the world not slowed) | the food held for, ticks | the mean of the three | the food held at dreamed tick 8 | the mean of the three | the poison held for, ticks | the mean of the three |
|---|---|---|---|---|---|---|
| vm-00139's P16: a window of 16 ticks, the world not slowed | 6, 6, 7 | 6.33 | .395, .359, .445 | .400 | 7, 8, 8 | 7.67 |
| vm-00120's OD: the window of 8 ticks, the world not slowed (scored in vm-00139) | 5, 4, 5 | 4.67 | .279, .258, .324 | .287 | 5, 5, 5 | 5.00 |
| A ruler through the last two frames on that exam (the world not slowed) | 10 |  | .635 |  | 13 |  |
| A ruler through the last two frames on this experiment's exam (the world slowed 4 times) | 10 |  | .590 |  | 12 |  |

| The first 60,000 ticks beside the lives of earlier experiments: the food held in most dreams for, ticks (the exam; one run each) | at 20,000 ticks | at 40,000 ticks | at 60,000 ticks |
|---|---|---|---|
| OD4x: the window of 8 ticks | 1 | 2 | 2 |
| OD4Mx: the window of 16 ticks | 2 | 3 | 3 |
| vm-00141's OD4: the window of 8 ticks, slowed 4 times (the same command as OD4x but for its 60,000 ticks) | 2 | 2 | 2 |
| vm-00141's OD4L: a window of 32 ticks, slowed 4 times | 2 | 3 | 4 |
| vm-00120's OD: the window of 8 ticks, the world not slowed (scored in vm-00139) | 3 | 5 | 5 |
| vm-00139's P16: a window of 16 ticks, the world not slowed | 5 | 6 | 7 |

| The first 60,000 ticks beside the lives of earlier experiments: the food held at dreamed tick 8, every disc (the exam; one run each) | at 20,000 ticks | at 40,000 ticks | at 60,000 ticks |
|---|---|---|---|
| OD4x: the window of 8 ticks | .031 | .021 | .031 |
| OD4Mx: the window of 16 ticks | .020 | .059 | .100 |
| vm-00141's OD4: the window of 8 ticks, slowed 4 times (the same command as OD4x but for its 60,000 ticks) | .029 | .035 | .064 |
| vm-00141's OD4L: a window of 32 ticks, slowed 4 times | .035 | .070 | .146 |
| vm-00120's OD: the window of 8 ticks, the world not slowed (scored in vm-00139) | .129 | .279 | .324 |
| vm-00139's P16: a window of 16 ticks, the world not slowed | .260 | .395 | .445 |

| The first 60,000 ticks beside the lives of earlier experiments: the poison held in most dreams for, ticks (the exam; one run each) | at 20,000 ticks | at 40,000 ticks | at 60,000 ticks |
|---|---|---|---|
| OD4x: the window of 8 ticks | 2 | 2 | 2 |
| OD4Mx: the window of 16 ticks | 2 | 3 | 3 |
| vm-00141's OD4: the window of 8 ticks, slowed 4 times (the same command as OD4x but for its 60,000 ticks) | 2 | 3 | 3 |
| vm-00141's OD4L: a window of 32 ticks, slowed 4 times | 2 | 3 | 3 |
| vm-00120's OD: the window of 8 ticks, the world not slowed (scored in vm-00139) | 4 | 5 | 5 |
| vm-00139's P16: a window of 16 ticks, the world not slowed | 5 | 7 | 8 |

| The first 60,000 ticks beside the lives of earlier experiments: one tick of the world not slowed ahead: skill against copy (the exam; one run each) | at 20,000 ticks | at 40,000 ticks | at 60,000 ticks |
|---|---|---|---|
| OD4x: the window of 8 ticks | .022 | .173 | .188 |
| OD4Mx: the window of 16 ticks | .207 | .295 | .352 |
| vm-00141's OD4: the window of 8 ticks, slowed 4 times (the same command as OD4x but for its 60,000 ticks) | .146 | .244 | .279 |
| vm-00141's OD4L: a window of 32 ticks, slowed 4 times | .053 | .240 | .295 |
| vm-00120's OD: the window of 8 ticks, the world not slowed (scored in vm-00139) | .324 | .354 | .355 |
| vm-00139's P16: a window of 16 ticks, the world not slowed | .409 | .453 | .466 |

- **Beside the transformer not slowed, at about as much world time, the slowed life with the window of 16 ticks is in between its two windows, and neither difference is larger than what two runs differ by.** Over its last quarter it holds the food for 5.83 ticks (.347 at dreamed tick 8). The life not slowed with a window of 16 ticks holds it for 6, 6 and 7 ticks at 40,000, 50,000 and 60,000 ticks (6.33; .400), and the one with the window of 8 for 5, 4 and 5 (4.67; .287). The poison is further behind: 4.67 ticks against 7.67 and 5.00.
- **This comparison is not like for like** (made exact by the independent reader; the first version of this report set one checkpoint, each life's best, beside the mean of six). It is another exam: a ruler holds its food at dreamed tick 8 in .635 of the cases where it holds this one's in .590, and its poison for 13 ticks against 12. A window of 16 ticks spans four times the world time there. And at as much world time the slowed life has had four times the updates.
- At 60,000 ticks the slowed lives order by their window: the food held for 2 and 2 ticks with 8 ticks (the two runs), 3 with 16 and 4 with 32 (.031 and .064, .100, .146 at dreamed tick 8).

**Two runs of one slowed life** (OD4x's first 60,000 ticks and vm-00141's OD4: the same command):

| What two runs of the slowed life with the window of 8 ticks differ by (OD4x and vm-00141's OD4; the exam) | at 20,000 ticks | at 40,000 ticks | at 60,000 ticks | the largest of the three |
|---|---|---|---|---|
| The food held in most dreams for, ticks | 1.00 | 0.00 | 0.00 | 1.00 |
| The food held at dreamed tick 8, every disc | .002 | .014 | .033 | .033 |
| The food on its course: share of the true way gone | .030 | .136 | .106 | .136 |
| The food on its course: off its heading by, px a tick (rms; less is better) | .046 | .006 | .068 | .068 |
| The food on its course: its heading off by, degrees (rms; less is better) | 1.0 | 8.6 | 11.8 | 11.8 |
| The poison held in most dreams for, ticks | 0.00 | 1.00 | 1.00 | 1.00 |
| The poison held at dreamed tick 8, every disc | .010 | .008 | .002 | .010 |
| The poison on its course: share of the true way gone | .028 | .016 | .028 | .028 |
| The poison on its course: off its heading by, px a tick (rms; less is better) | .001 | .045 | .012 | .045 |
| The poison on its course: its heading off by, degrees (rms; less is better) | 2.4 | 0.3 | 5.0 | 5.0 |
| One tick of the world not slowed ahead: skill against copy | .123 | .071 | .091 | .123 |
| The life's own next tick, skill against copy (from the two logs; the 10,000 ticks before; not the exam) | .021 | .012 | .019 | .021 |

| The two runs of the slowed life with the window of 8 ticks: what they live in and the exam | at 20,000 ticks | at 40,000 ticks | at 60,000 ticks |
|---|---|---|---|
| OD4x: the life's own next tick, skill against copy | .061 | .232 | .318 |
| vm-00141's OD4: the life's own next tick, skill against copy | .041 | .244 | .336 |
| OD4x: the exam's next frame, skill against copy | .022 | .173 | .188 |
| vm-00141's OD4: the exam's next frame, skill against copy | .146 | .244 | .279 |

- **The two runs are alike in what they live in and differ on the exam's next frame.** Their own next tick differs by .012 to .021 of skill; the exam's next frame by .071 to .123 (.188 against .279 at 60,000 ticks), the food's pace by up to .136, the food held at dreamed tick 8 by up to .033, the ticks held by one tick at one of three checkpoints. vm-00141's stored numbers were made again from its checkpoint with today's code and came out the same, so the difference is the runs'.
- The window's lead in the second half is far larger than these (.281 of next-frame skill, .217 of the food at dreamed tick 8). The yardstick is for the window of 8 ticks and the first 60,000 ticks only.

### 7. The drift that dreamed discs share (vm-00142's count, on the way)

vm-00142 found that a part of the CNN's heading error is one drift that all dreamed discs of a kind share, tied to the moment of the life, and could not say whether a model with memory in its update has it.

| The drift that the dreamed food discs share, over the 12 checkpoints from 130,000 to 240,000 ticks (vm-00142's count on the scored files; px a dreamed tick) | the drift's size, the mean | the least to the most | off the heading (rms over the checkpoints) | the same with the drift taken off | the drift's share of the squared heading error | discs in the fit |
|---|---|---|---|---|---|---|
| OD4Mx: the window of 16 ticks | .189 | .103 to .308 | .418 | .365 | 0.24 | 268 to 270 |
| OD4x: the window of 8 ticks | .211 | .070 to .312 | .559 | .526 | 0.11 | 259 to 270 |
| vm-00143's CS4Mx: the CNN that sees, 16 frames every tick | .107 | .020 to .222 | .209 | .170 | 0.34 | 269 to 270 |

| The drift that the dreamed poison discs share, over the 12 checkpoints from 130,000 to 240,000 ticks (vm-00142's count on the scored files; px a dreamed tick) | the drift's size, the mean | the least to the most | off the heading (rms over the checkpoints) | the same with the drift taken off | the drift's share of the squared heading error | discs in the fit |
|---|---|---|---|---|---|---|
| OD4Mx: the window of 16 ticks | .060 | .020 to .088 | .268 | .263 | 0.03 | 309 to 310 |
| OD4x: the window of 8 ticks | .030 | .010 to .071 | .195 | .194 | 0.01 | 309 to 310 |
| vm-00143's CS4Mx: the CNN that sees, 16 frames every tick | .151 | .047 to .295 | .235 | .181 | 0.41 | 310 to 310 |

| The shared drift in two lives at the same checkpoint: the cosine between the two vectors over the 12 checkpoints from 130,000 to 240,000 ticks (the three lives have the same seed, so the same own world at a tick) | the mean cosine | of the 12 checkpoints, the two point the same way (a cosine above 0) at | the least | the most |
|---|---|---|---|---|
| The food: OD4Mx and OD4x | 0.37 | 10 | −0.73 | 0.99 |
| The food: OD4Mx and CS4Mx | 0.09 | 6 | −1.00 | 1.00 |
| The food: OD4x and CS4Mx | −0.08 | 5 | −1.00 | 0.99 |
| The poison: OD4Mx and OD4x | −0.35 | 3 | −0.97 | 0.88 |
| The poison: OD4Mx and CS4Mx | −0.19 | 6 | −0.99 | 0.88 |
| The poison: OD4x and CS4Mx | 0.38 | 9 | −0.99 | 0.96 |

- **The transformer's dreamed food discs share a drift too:** .24 of the squared heading error with the window of 16 ticks and .11 with the window of 8 (the CNN: .34). Its dreamed poison discs share next to none (.03 and .01; the CNN .41).
- **It does not point where the CNN's points at the same tick** (mean cosines of .09 and −.08 over the 12 checkpoints; the three lives share their seed and so their world). The two transformer lives' food drifts point the same way at 10 of the 12 checkpoints (a mean cosine of .37). What the drift goes with was not looked for here.

### 8. The lives themselves, and the scoring

| The lives themselves | parameters | ticks in the window | the card | hours for 240,000 ticks | ticks a second | the picture of the next tick over the last quarter of the life, grey levels a pixel (rms) | copying the last frame |
|---|---|---|---|---|---|---|---|
| OD4Mx: the window of 16 ticks | 2,167,202 | 16 | the RTX 4090, alone | 3.51 | 19.0 | 5.42 | 8.75 |
| OD4x: the window of 8 ticks | 2,166,178 | 8 | the RTX 3090, beside the scoring of both lives | 5.28 | 12.6 | 5.99 | 8.75 |

- The life with the window of 16 ticks ran alone on the RTX 4090 at 19.0 ticks a second. The life with the window of 8 ran on the RTX 3090 beside the scoring of both lives (12.6 ticks a second over all; about 29 while no scoring ran beside it): the two speeds are not like for like.
- **The numbers read do not move with the card or with the windows scored in one pass:** OD4x at 120,000 ticks, scored again on the RTX 4090 with 16 windows a pass in place of 64 on the RTX 3090, gives the same ticks held, the same shares held at dreamed tick 8 and the same next-frame skill; 11 of the 4,096 stored errors differ, and the food's pace is .5866 against .5867.
- **The independent reader dreamed checkpoints again with a loop of their own** (their own stepping of the slowed world, the last 16 world ticks shown, every 4th dreamed frame read): at 240,000 ticks the stored errors of OD4Mx come back in 4,096 of 4,096 cells, over the 12 checkpoints of the second half on the other card in 24,533 of 24,576, and the share held at dreamed tick 8 to within .004 (their count; `exp_00144/review/`).

Every checkpoint:

| OD4Mx by its ticks: the food (the exam) | the food held in most dreams for, ticks | the food held at dreamed tick 8 | the food: share of the true way gone | the food: off its heading by, px a tick | the food: heading off by, degrees | next frame: skill against copy |
|---|---|---|---|---|---|---|
| 10,000 | 1 | .012 | .137 | .258 | 62.0 | −.028 |
| 20,000 | 2 | .020 | .286 | .348 | 43.7 | .207 |
| 30,000 | 3 | .041 | .497 | .406 | 35.2 | .271 |
| 40,000 | 3 | .059 | .502 | .458 | 35.1 | .295 |
| 50,000 | 3 | .062 | .531 | .510 | 36.8 | .338 |
| 60,000 | 3 | .100 | .646 | .498 | 32.7 | .352 |
| 70,000 | 4 | .139 | .682 | .454 | 28.1 | .356 |
| 80,000 | 4 | .150 | .726 | .456 | 25.2 | .360 |
| 90,000 | 4 | .156 | .774 | .499 | 25.6 | .396 |
| 100,000 | 4 | .207 | .828 | .446 | 22.5 | .412 |
| 110,000 | 4 | .230 | .844 | .473 | 23.2 | .399 |
| 120,000 | 5 | .264 | .889 | .451 | 21.7 | .406 |
| 130,000 | 5 | .291 | .875 | .481 | 22.0 | .404 |
| 140,000 | 6 | .334 | .897 | .391 | 17.6 | .429 |
| 150,000 | 5 | .279 | .887 | .440 | 19.5 | .419 |
| 160,000 | 5 | .229 | .868 | .478 | 21.4 | .420 |
| 170,000 | 5 | .273 | .876 | .458 | 21.9 | .416 |
| 180,000 | 5 | .330 | .900 | .417 | 18.6 | .429 |
| 190,000 | 6 | .365 | .910 | .381 | 16.7 | .427 |
| 200,000 | 5 | .273 | .876 | .467 | 21.4 | .416 |
| 210,000 | 6 | .396 | .920 | .370 | 16.0 | .431 |
| 220,000 | 6 | .346 | .908 | .383 | 17.3 | .418 |
| 230,000 | 6 | .334 | .908 | .360 | 16.0 | .416 |
| 240,000 | 6 | .365 | .904 | .366 | 16.7 | .419 |

| OD4Mx by its ticks: the poison (the exam) | the poison held in most dreams for, ticks | the poison held at dreamed tick 8 | the poison: share of the true way gone | the poison: off its heading by, px a tick | the poison: heading off by, degrees |
|---|---|---|---|---|---|
| 10,000 | 2 | .025 | .036 | .126 | 98.5 |
| 20,000 | 2 | .025 | .073 | .111 | 81.2 |
| 30,000 | 3 | .020 | .103 | .109 | 72.1 |
| 40,000 | 3 | .023 | .115 | .125 | 69.9 |
| 50,000 | 3 | .025 | .144 | .134 | 67.1 |
| 60,000 | 3 | .020 | .148 | .116 | 60.8 |
| 70,000 | 3 | .031 | .192 | .167 | 65.9 |
| 80,000 | 3 | .031 | .194 | .161 | 65.5 |
| 90,000 | 3 | .037 | .209 | .150 | 62.2 |
| 100,000 | 3 | .027 | .233 | .178 | 60.4 |
| 110,000 | 3 | .055 | .297 | .216 | 55.4 |
| 120,000 | 3 | .070 | .317 | .224 | 57.1 |
| 130,000 | 4 | .072 | .322 | .218 | 55.6 |
| 140,000 | 4 | .115 | .417 | .237 | 54.3 |
| 150,000 | 4 | .127 | .426 | .240 | 51.8 |
| 160,000 | 4 | .154 | .422 | .253 | 53.4 |
| 170,000 | 4 | .146 | .458 | .262 | 52.6 |
| 180,000 | 4 | .189 | .483 | .273 | 51.2 |
| 190,000 | 4 | .182 | .528 | .276 | 47.2 |
| 200,000 | 4 | .191 | .527 | .283 | 48.9 |
| 210,000 | 5 | .256 | .590 | .291 | 46.2 |
| 220,000 | 5 | .234 | .548 | .265 | 45.6 |
| 230,000 | 5 | .266 | .590 | .297 | 45.1 |
| 240,000 | 5 | .238 | .576 | .302 | 49.6 |

| OD4x by its ticks: the food (the exam) | the food held in most dreams for, ticks | the food held at dreamed tick 8 | the food: share of the true way gone | the food: off its heading by, px a tick | the food: heading off by, degrees | next frame: skill against copy |
|---|---|---|---|---|---|---|
| 10,000 | 1 | .020 | .120 | .305 | 72.4 | −.023 |
| 20,000 | 1 | .031 | .195 | .331 | 57.8 | .022 |
| 30,000 | 2 | .016 | .237 | .415 | 64.6 | .142 |
| 40,000 | 2 | .021 | .269 | .424 | 55.9 | .173 |
| 50,000 | 2 | .025 | .325 | .432 | 50.6 | .172 |
| 60,000 | 2 | .031 | .375 | .518 | 50.7 | .188 |
| 70,000 | 2 | .033 | .336 | .460 | 53.8 | .174 |
| 80,000 | 2 | .066 | .428 | .492 | 48.3 | .174 |
| 90,000 | 2 | .051 | .444 | .536 | 47.9 | .209 |
| 100,000 | 2 | .061 | .469 | .469 | 44.7 | .185 |
| 110,000 | 2 | .066 | .482 | .653 | 50.6 | .155 |
| 120,000 | 2 | .066 | .587 | .728 | 46.6 | .148 |
| 130,000 | 2 | .059 | .532 | .570 | 43.3 | .161 |
| 140,000 | 2 | .082 | .562 | .579 | 40.0 | .171 |
| 150,000 | 3 | .092 | .573 | .551 | 41.8 | .171 |
| 160,000 | 2 | .082 | .516 | .504 | 46.2 | .132 |
| 170,000 | 2 | .098 | .559 | .583 | 41.6 | .138 |
| 180,000 | 3 | .102 | .620 | .568 | 40.4 | .136 |
| 190,000 | 3 | .092 | .639 | .594 | 40.0 | .148 |
| 200,000 | 3 | .102 | .621 | .548 | 40.9 | .132 |
| 210,000 | 3 | .141 | .675 | .584 | 38.5 | .127 |
| 220,000 | 3 | .119 | .623 | .542 | 39.7 | .126 |
| 230,000 | 3 | .100 | .586 | .520 | 40.9 | .115 |
| 240,000 | 3 | .146 | .675 | .553 | 36.1 | .118 |

| OD4x by its ticks: the poison (the exam) | the poison held in most dreams for, ticks | the poison held at dreamed tick 8 | the poison: share of the true way gone | the poison: off its heading by, px a tick | the poison: heading off by, degrees |
|---|---|---|---|---|---|
| 10,000 | 2 | .021 | .042 | .107 | 96.3 |
| 20,000 | 2 | .025 | .094 | .150 | 88.9 |
| 30,000 | 2 | .021 | .076 | .151 | 85.6 |
| 40,000 | 2 | .018 | .094 | .174 | 82.3 |
| 50,000 | 2 | .020 | .084 | .189 | 84.2 |
| 60,000 | 2 | .021 | .083 | .158 | 82.6 |
| 70,000 | 2 | .020 | .087 | .157 | 83.2 |
| 80,000 | 2 | .025 | .101 | .161 | 84.0 |
| 90,000 | 3 | .020 | .116 | .194 | 80.9 |
| 100,000 | 2 | .020 | .095 | .184 | 86.0 |
| 110,000 | 2 | .023 | .109 | .196 | 82.5 |
| 120,000 | 2 | .023 | .109 | .220 | 83.6 |
| 130,000 | 3 | .033 | .119 | .159 | 85.4 |
| 140,000 | 3 | .023 | .110 | .164 | 82.6 |
| 150,000 | 3 | .029 | .122 | .201 | 79.0 |
| 160,000 | 3 | .027 | .126 | .172 | 83.3 |
| 170,000 | 3 | .033 | .139 | .181 | 80.1 |
| 180,000 | 3 | .043 | .128 | .193 | 82.3 |
| 190,000 | 3 | .037 | .126 | .195 | 83.4 |
| 200,000 | 3 | .041 | .156 | .208 | 83.7 |
| 210,000 | 3 | .029 | .157 | .217 | 76.6 |
| 220,000 | 3 | .045 | .165 | .234 | 78.8 |
| 230,000 | 3 | .025 | .121 | .186 | 82.6 |
| 240,000 | 3 | .033 | .178 | .213 | 79.3 |

### 9. Videos (added on the owner's word of 2026-12-02: "generate videos")

In `~/data/research/visual-motor-agent/exp_00144/videos/` (not in the repository).

- **A frame is one tick of the slowed world,** the model's own tick. The exam counts in ticks of the world not slowed, so its dreamed tick 8 is tick +32 of a video and its 16 dreamed ticks are the 64 of a video.
- Every model is given the 256 world ticks before a stretch, as at the exam, and then dreams tick by tick; the last 16 watched ticks are shown, and the true places of the discs are outlined on the dreams.
- Each video has four stretches, fixed by rule and not chosen by looking (copies spread over the set, the regular starts in turn from the second on). They are the exam's worlds at other moments than the exam's 256 starts: a video is four cases to look at, not a count.

| Video | What is dreamed | Columns |
|---|---|---|
| `slow_new_discs.mp4` | the exam's worlds (new discs), the weights at 240,000 ticks; 64 dreamed ticks | the world; the transformer with the window of 8 ticks; with the window of 16; vm-00143's CNN with 16 frames |
| `slow_by_age.mp4` | the same four stretches, the life with the window of 16 ticks | the world; that life's weights at 60,000, 120,000, 180,000 and 240,000 ticks |
| `slow_own_discs.mp4` | the lives' own world after their last tick (the three lives share seed 1), the weights at 240,000 ticks; 64 dreamed ticks | as the first |
| `slow_long_dream.mp4` | the exam's worlds: 16 watched ticks, then a dream of 800 (200 ticks of the world not slowed); the true places outlined on the first 64 | as the first |

They were made by a scratch script (`video144.py`) with `wm_video.py`'s own drawing: `wm_video.py` takes one checkpoint for all its runs and does not know the CNN. Nothing in this report is read from the videos.


## Against the readings set before any life

- **The verdict (OD4Mx, the exam's food): still learning at its end,** by both numbers the plan named: held at dreamed tick 8, the last quarter less the third .057 ± .023; the whole ticks held, 0.67 ± 0.24. Not "a plateau", not "slowing". The second of the two is a coarse number (one chance in 25 by a count of the checkpoints; section 2), so the verdict stands on the first, and on the finer count of the ticks held added after the lives (0.64 ± 0.22).
- **Beside it, for OD4Mx:** the food's pace and heading "still learning" (the pace by .021 ± .008); the poison's share held, ticks held and pace "still learning"; the poison's heading in px a tick "getting worse", which goes with its growing pace (section 1); the exam's next frame "slowing" (level from 130,000 ticks on).
- **The life's own next tick: "still learning" in both lives.**
- **OD4x (the window of 8 ticks):** the food's share held, ticks held and pace "still learning"; its heading in px a tick "a plateau"; the poison's share held and ticks held "slowing"; the exam's next frame "getting worse".
- **The window:** OD4Mx less OD4x over the second half is 2.83 ± 0.17 ticks of the food and .217 ± .011 at dreamed tick 8, checkpoint by checkpoint. The plan also asked for the standard error "taking the lives as independent" (± 0.21 and ± .016); the two lives share their seed and their swing (section 2), so that one is not the right alternative.
- **What the plan said this decides:** "Still learning at 240,000 ticks: the level is not seen; a longer life, or a faster model, is for the owner's word." It is neither of the other two outcomes named ("a plateau well below the world not slowed", the food 4 ticks or fewer; "level with the world not slowed", 7 ticks or more).
- **What a longer life would cost** (the plan asked for it in this case): a life of 480,000 ticks with the window of 16 ticks is about 7 hours alone on the RTX 4090 at this life's 19.0 ticks a second, and its 48 checkpoints about 5 hours of scoring on the other card beside it. A checkpoint holds the weights only (8.7 MB): this life cannot be taken up where it stopped with its memory, so a longer life is a new life.
- **What the plan's readings do not say** (section 2, after the lives): whether the food was still rising inside the last quarter; and where the life would level off.

## My expectations (written in the task plan before any life)

- **"OD4Mx at 60,000 ticks: the food held for 2 to 4 ticks":** 3. Right.
- **"It keeps improving on the exam through about 120,000 ticks and then levels off: a plateau or 'slowing' by the readings above, two chances in three. Still learning at its end: one in four":** wrong. By the readings it is still learning at its end, the outcome I gave one chance in four.
- **"Its level for the food: 4 to 6 ticks, at dreamed tick 8 in .15 to .35 of the cases":** its last quarter is at the top of both (5.83 ticks, .347) and is not shown to be a level. **"That it reaches 7 ticks: one chance in four. That it reaches the CNN's 8: one in ten":** neither in 240,000 ticks (6 at the most at a checkpoint).
- **"OD4x: levels off at 2 to 4 ticks, behind OD4Mx by a tick or more over the second half (two chances in three)":** behind by 2.83 ticks, and at 2.33 and 3.00 ticks in its last two quarters; but by the readings it does not level off for the food either.
- **"The life's own next tick keeps getting better to the end in both lives (four chances in five)":** right.
- I had the life levelling off because vm-00122's life in the world not slowed stopped gaining on new discs after 60,000 ticks. In the slowed world 240,000 ticks are that much world time, and this life was still gaining in its last quarter.

## What it says

- **The owner's question: the transformer did not reach a plateau in 240,000 ticks.** In the disc world slowed 4 times, with a window of 16 ticks, its dream of discs it has never seen is better in the last quarter of its life than in the third, by the reading set beforehand: the food is held at dreamed tick 8 in .347 of the cases against .289. On two exams of other discs the step repeats (.085 ± .013 and .067 ± .023).
- **Whether the food was still rising at the very end is not known.** Inside the last quarter six checkpoints show no rise that can be read (a slope of .037 ± .110 for 100,000 ticks); a life that went level near 190,000 ticks would look the same. The poison, which starts later, was still rising inside it.
- **The gains have shrunk since the first quarter** (1.67, 1.00 and 0.67 ticks; .142, .098 and .057 at dreamed tick 8), and where the life would level off is not seen: curves fitted to the 24 checkpoints give levels from where it is now to above the CNN's, by the curve taken.
- **What it has reached:** 5.83 ticks of the food over its last quarter. That is well under the CNN with 16 frames in the same slowed world, which is level at 8.0 to 8.5 ticks from 130,000 ticks on. Beside the transformer not slowed it is in between the two windows (6.33 ticks with 16, 4.67 with 8), by differences no larger than two runs differ by, on another exam.
- **Not everything is still learning.** The next frame of new discs has levelled off (.42 from 130,000 ticks on) while the dream of the same discs was still improving, and while the life's own next tick goes on improving.
- **The window of 16 ticks does far more than the window of 8** (5.50 ticks against 2.67 over the second half, at every checkpoint). The lead opens in the first half of the life; in the second half it still grows for the poison and not, that can be read, for the food. With the longer window an update also learns from twice the ticks of memory, which is not separated.
- **With the window of 8 ticks the life is still learning its food too,** in even small steps, and holds it for 3.00 ticks at its end. Its poison stays near the floor at dreamed tick 8 (.035 against .018), and in this run its next frame of new discs gets worse in the second half.
- **By the size of the disc:** the window's lead is not the CNN's split, since the window of 8 ticks is behind on food discs of every size. But in its last quarter the life with the window of 16 ticks holds the discs smaller than its own for about a tick fewer than the larger ones (5.00 against 6.17), where the CNN with 16 frames holds both alike.
- **The checkpoints of the lives of one seed swing together,** the CNN's with the transformers'. So a second run of this seed would not be an independent look at the verdict; another seed would.
- **Two runs of one slowed life** are alike in what they live in and differ on the exam's next frame by up to .123 of skill in the first 60,000 ticks: a single early checkpoint's next-frame skill on new discs is a sample.

## Next, for the owner's word

Nothing was started when this was written. **Since (2026-12-02):** the owner took the first ("#2 lets do that as well (480k ticks)"); it is the next experiment (task 00158).

1. **Does the gain go on, and does another seed say the same?** (my recommendation; no new code) The life with the window of 16 ticks for 480,000 ticks on seed 2, read by the same readings: about 7 hours alone on the RTX 4090. It is a second seed for the verdict (a second run of seed 1 would share this seed's swing), and twice the length. It would show whether the food's gain goes on after 240,000 ticks; it may not show the level (the best-fitting curve has the food within .024 of its level by 480,000 ticks, the slowest curve that fits nearly as well is still .285 under it). Seed 1 for 480,000 ticks could run beside it on the RTX 3090, more slowly; checkpoints 5,000 ticks apart in the last part of a life would tighten the reading at the cost of scoring only.
2. **A faster model** (the plan's other way): vm-00141 timed a transformer with half the layers at 1.8 to 1.9 times the speed and one with patches of 16 px at 6.2 times, and scored neither. Whether a faster model learns this world as well is not known.
3. **Is 16 ticks enough for the transformer too?** In the CNN a window of 32 ticks added nothing over 16 for the food (the poison was 1.25 ticks behind with 16; vm-00143). The transformer with a window of 32 ticks for 240,000 ticks would say it for the universal model; vm-00141's life with that window ran at 5.4 ticks a second, so 240,000 ticks are about half a day.
4. **Why the CNN is ahead in the same world** (8 ticks from 130,000 ticks on, where the transformer has 5.8 over its last quarter): the two differ in many things (pixels against patches and bins, no memory against memory, the size). It needs a plan of its own before anything is run.
5. Still open from before: small or unseen sizes in the CNN, windows of 10 to 14 frames, memory in the CNN's update, the dial's next step (slowed 16 times).

## Limits

- **One seed, one world, one run of each life.** What a second run differs by is known only for the window of 8 ticks and the first 60,000 ticks (section 6): there the ticks held differ by a tick at one checkpoint of three and the exam's next-frame skill by up to .123.
- **"Still learning" is a reading on two quarters of six checkpoints.** It says the last quarter is better than the third. It does not say the life was still rising at its last tick, and it says nothing of the level.
- **Of the plan's two numbers the whole ticks are coarse** (5 or 6 at every checkpoint of the second half); the verdict stands on the share held at dreamed tick 8 and on a finer count added after the lives.
- **The three lives of seed 1 share a swing by the moment of the life** (section 2). The standard errors hold inside one life; no comparison between two of these lives, and no second run of this seed, is a comparison of independent samples.
- **The exams are sets of new discs made from three seeds** (the working exam, and two spare ones after the reading), each the same at every checkpoint.
- **The window is not separated from the learning an update:** with 16 ticks an update learns from twice the ticks of memory. The two lives ran on different cards; one checkpoint scored on both cards gave the same numbers read (section 8).
- **Memory holds 100,000 ticks,** a quarter of the world time it holds in the world not slowed. Whether that bounds what the life learns was not tested.
- **The comparison with the transformer not slowed is not like for like:** another exam, a window that spans four times the world time, a quarter of the updates at as much world time, one run each. **The comparison with the CNN** is on the same exam and world, between two kinds of model of different size (967 thousand parameters against 2.17 million), one without memory in its update.
- **The life's own world** is one world with two food discs, dreamed by four checkpoints from the same 64 starts; its ticks do not stand beside the exam's. The log's "own next tick" predicts each patch with the real patches before it in the same frame.
- **The videos were made after the independent reading** and were not read by the reader; they are for looking, and no number here comes from them.
- **Sections 2, 5 and 7, the two-run table and the scores on the spare exams were added after the lives,** much of it after the independent reading: the finer count, the last quarter's slope, the exam's worlds, the ranks, the curves, the split by size, the shared swing, the shared drift. None is a reading of the plan.
- **The split by size was read after the fact** on the exam the tables were made from, and then on the two spare exams. This seed's own discs are both large.
- **"Held" is the reader's:** a disc within 2 px of its true place, whatever it looks like. By a reader of their own the independent reader counted a smaller step for the food on the working exam (.047 ± .022 where the project's reader has .057 ± .023).
- **Slowed 4 times only, the transformer on patches only.**
- **The plan was written before the lives started and not committed before them** (commits wait for the owner's word): a copy with its time on disk is beside the lives' logs (`exp_00144/plan_before_lives.md`, 16:22:13; the lives started 16:22:16).

## Reproduction

```bash
cd visual-motor-agent/00144-slow-transformer-plateau
make lives                 # the two lives, each on its own card (3.5 hours on the RTX 4090; 5.3 on the RTX 3090 beside the scoring)
make score                 # the exam at every checkpoint of both lives (a score at hand is kept)
make home                  # each life's own world dreamed by its checkpoints at 60k, 120k, 180k and 240k ticks
make test                  # 27 tests
```

The README's tables and pictures were made by scratch scripts in `exp_00144/scratch/` (not in the repository): `gen144.py` (the tables from the scored files and the lives' logs), `more144.py` (the counts added after the lives), `after144.py` (the counts added after the independent reading), `common144.py` (the readings as code), `fig144.py` (the pictures), `build144.py` (this file from its prose and the tables) and `check144.py` (the numbers the sentences quote, counted again from the files by code of its own: 163 checks, none failed). While the lives ran, `follow144.sh` scored each checkpoint as it appeared. Scored by hand, which no target of the Makefile makes: OD4x at 120,000 ticks on the other card with 16 windows a pass (`wm_measures.py score ... --out exp_00144/chunkcheck/`), vm-00141's OD4 at 60,000 ticks again (`exp_00144/rescore141/`), and OD4Mx's 12 checkpoints of the second half on the two spare exams (`spare144.py 3001`, `spare144.py 3002`: `wm_measures.score` with a ready exam, `Exam(env, seed=3001, fine=4)`; the command line does not offer an exam of another seed). The videos: `video144.py cnn` with a CUDA PyTorch (the CNN's dreams), then `video144.py videos` with the project's python.

**An independent reader** (one reviewer, given the report, the plan, the code and the files, not my conclusions) read the first version of this report. Their scripts, logs and dreams are in `exp_00144/review/`.

- **Found right, by counts of their own:** the plan's reading was applied as written and both of its numbers come out as reported. The measurement: with a dream loop of their own (their own stepping of the slowed world, only the last 16 world ticks shown, every 4th dreamed frame read) the stored errors of OD4Mx at 240,000 ticks come back in 4,096 of 4,096 cells, and those of the 12 checkpoints of the second half on the other card in 24,533 of 24,576; OD4x at 160,000 and 240,000 ticks in 2,047 and 2,048 of 2,048. Every table they sampled; that the two lives differ in the window only and OD4x and vm-00141's OD4 in the length only; that all 48 scores are of the same exam.
- **Added by them, and the strongest thing in this report that is not mine:** the 12 checkpoints of the second half dreamed on two exams of other discs (spare seeds 3001 and 3002), where the step from the third quarter to the last repeats (.085 ± .013 and .067 ± .023 at dreamed tick 8 by the project's reader on their frames). Scored again here through the project's own scoring, which gives the same numbers (section 2).
- **Found too strong or wrong, and rewritten** (each counted again here, `after144.py`):
  1. "still getting better at 240,000 ticks", "No plateau is seen": the reading compares two quarters; inside the last quarter the food shows no rise that can be read (section 2).
  2. "Neither transformer life shows the CNN's split": wrong for the window of 16 ticks, which holds the smaller discs for about a tick fewer than the larger in its last quarter (section 5).
  3. The comparison with the world not slowed: another exam, a window that spans four times the world time, and one checkpoint, each life's best, set beside a mean of six (section 6).
  4. "no sign that the standard errors are too small": the count I gave cannot show it, and the checkpoints of the three lives of this seed swing together (section 2).
  5. "2.8 standard errors" for the whole ticks held, a number that is 5 or 6 at every checkpoint (section 2).
  6. "It is slowing": the plan uses that word for another reading, and the last gain is smaller than the one before it only within one standard error; the gains have shrunk since the first quarter (section 1).
  7. "its lead grows through the life": not for the food in the second half (section 4).
  8. "its poison never leaves the floor": at dreamed tick 8 it stays near it; it is held for 3 ticks against the floor's 2 (section 4).
  9. "What the life lives in still improves": the own world's last step is one pair of checkpoints, and the log's number predicts each patch with the real patches before it in the same frame (section 3).
  10. "It says where the dream of new discs levels off" (of a longer life): not assured by the report's own curves; and another seed would say more than a second run of this one (Next).
  11. Two differences read below the two-run yardstick: the transformer's next frame against the CNN's, and OD4x's falling next frame, which is one run (sections 4 and 6).
  12. Smaller things: the CNN's parameters (967,200, not 965 thousand), "does not depend on the card" (11 of 4,096 stored errors differ), "nearly where it will be" (a forecast), "5.8 at 240,000" (the last quarter's mean).
- **Not checked by them:** the test suites, `check144.py`'s own count, the pictures, the other documents; the own-world scores were recounted from their files and not dreamed again; the memory and the update in `lifetime.py`.
- The rewritten report was not read again.

The whole dev suite: 2,309 passed, 34 skipped (the experiment's own tests among them: 27 passed).

## Files

- `README.md`: this report.
- `Makefile`: the lives and the scoring.
- `images/learning.png`: the two lives by their ticks on the exam.
- `images/own.png`: the life's own next tick and its own world.
- `images/by_size.png`: the exam's food by the size of the disc.
- Code (in `dev/`, unchanged since `exp/vm-00141`): `lifetime.py`, `wm_measures.py`, `world/watch_world.py`, `configs/W1_discs.json`.
- Outputs (not in the repository): `~/data/research/visual-motor-agent/exp_00144/` (the two lives, their scores in `<LIFE>_s1/wm/`, among them OD4Mx's on the spare exams as `step_<N>_pair_spare3001.json` and `_spare3002.json`, the two scores made by hand, the four videos in `videos/`, the scratch scripts and their tables in `scratch/`, the independent reader's scripts, logs and dreams in `review/`).
