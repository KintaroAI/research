# vm-00143: Which Window a Slowed World Needs

**Date:** 2026-12-01
**Status:** Complete (seed 1; four lives of 240,000 ticks beside vm-00142's two, one run each: a look, not a measurement)
**Source:** `exp/vm-00143` (code: `visual-motor-agent/dev/`; no new code: vm-00141's)
**Outputs:** `~/data/research/visual-motor-agent/exp_00143/`
**Task plan:** [`../tasks/00156-slow-which-window.md`](../tasks/00156-slow-which-window.md)

## Goal

The owner's time model (2026-11-30): one tick is about 1 ms of virtual time, so the worlds move far slower per tick. vm-00142 took the first step of that dial to its end in the CNN that sees: in the disc world slowed 4 times a window of 32 ticks and a life of 240,000 ticks dream the exam's food as the life not slowed does, and a window of 8 ticks levels off at about 5 ticks. That was two windows. It named what it could not say:

1. **Whether the cost of a window of 32 is needed.** No window between 8 and 32 ticks was tried.
2. **Whether the same world time can be shown in fewer frames.** vm-00141's spread window (8 frames 4 ticks apart: the cost of a window of 8 over 29 ticks) was never run long.

In the CNN a window costs nothing. In the transformer a window of 32 ticks ran 9.4 times slower than a window of 8 (vm-00141), so which of the two counts, the ticks a window spans or the frames it holds, decides what the next step of the dial costs in the universal model.

I proposed: "running the spread window (8 frames, 4 ticks apart, same cost as a window of 8) and a window of 16 for 240k ticks each: about 76 minutes, no new code. It tells us whether the full cost of a 32-tick window is needed, which is what will bind in the transformer." The owner (2026-12-01): "do #1 and lest do #2" (#1 was committing vm-00142).

## In short

Seed 1, one run of each life. The CNN that sees, the disc world slowed 4 times, 240,000 ticks, six windows: the four run here and vm-00142's two. Every number is a mean over the 12 checkpoints of the second half of the life, on the exam; a "tick" of a dream is a tick of the world not slowed.

| The window | The food held for, ticks | The food off its heading by, px a tick | The poison held for, ticks |
|---|---|---|---|
| 8 frames, every tick (8 ticks; vm-00142) | 5.25 | .370 | 3.67 |
| 8 frames, 2 ticks apart (15 ticks; mine) | 5.50 | .311 | 5.50 |
| 8 frames, 4 ticks apart (29 ticks; the owner's word) | 5.25 | .361 | 6.33 |
| 16 frames, every tick (16 ticks; the owner's word) | 8.25 | .204 | 6.08 |
| 16 frames, 2 ticks apart (31 ticks; mine) | 6.58 | .300 | 6.50 |
| 32 frames, every tick (32 ticks; vm-00142) | 8.33 | .212 | 7.33 |
| The life not slowed, 8 frames (its six moments) | 7.8 | .250 | 8.5 |

- **The cost of a window of 32 ticks is not needed for the food: with 16 ticks, a frame every tick, no difference is seen** in the ticks held (8.25 against 8.33: 0.08 ± 0.26 by the checkpoints, ± 0.45 taking the two lives as independent), in the share held at dreamed tick 8 or in the heading (.204 px a tick against .212). The finer numbers lean a little to the window of 32: the pace (.931 against .946), the next frame (.392 against .416) and the first dreamed tick. A difference of under about a tick is not excluded. 16 ticks are half as much world time as the window of the life not slowed holds.
- **The cheap window does not do it for the food.** 8 frames hold the food for 5.2 to 5.5 ticks whether they span 8, 15 or 29 ticks: the spread window (8 frames over 29 ticks) is 3.08 ticks behind the window of 32 (± 0.19, or ± 0.38). And 16 frames 2 ticks apart, over 31 ticks, hold it for 6.58: 1.67 fewer (± 0.50) than the same 16 frames every tick over half the span.
- **Where it is lost: on the food discs smaller than the life's own** (found by the independent reader; counted again here). The lives' own two food discs are 9.5 and 10.9 px; 14 of the exam's 32 are under 9 px. On those the two lives with 16 or more consecutive frames hold the food for 8.3 and 8.6 ticks and the other four for 3.7 to 5.6, the 8 frames every tick among them, and these four are still getting worse there at 240,000 ticks. On the 18 discs of 9 px or more, 8 frames 2 ticks apart hold the food for 7.2 ticks, 1.7 more than 8 frames every tick (± 0.28) and 1.1 fewer than 16 every tick; 16 frames 2 ticks apart hold it for 7.3, 0.9 fewer than 16 every tick (± 0.47). Two exams of chosen sizes on another seed say the same: with every food disc of 8.0 to 8.8 px the two hold it for 8.5 and 8.3 ticks and the other four for 3.2 to 4.0; with every food disc of 9.3 px or more the six hold it for 5.8, 6.8, 7.7, 6.0, 7.5 and 8.0 ticks (in the table's order), 16 frames 2 ticks apart level with 16 every tick.
- **So what 16 or more consecutive frames give is a dream that holds a disc whatever its size.** In those two lives a disc's size does not go with how well it is held (rank correlations of .02 and −.18 over the exam's 32 discs); in the other four it does (.55 to .68). The life not slowed, with its 8 frames, does not have this (7.5 ticks on the smaller discs, 7.75 on the others). This seed's own discs are both large, so "smaller" and "of a size the life has not seen" are not told apart, and why consecutive frames matter for it is not known.
- **The poison, the slower disc:** the window of 8 ticks is far behind every longer one (3.67 ticks against 5.50 to 7.33). Among the five longer windows more span and more frames each add 0.2 to 0.8 ticks, and the two are not told apart. The spread window holds it for 6.33 ticks and the window of 16 ticks for 6.08, each about a tick behind the window of 32 (1.00 ± 0.35 and 1.25 ± 0.25; ± 0.50 and ± 0.46 taking the lives as independent).
- **By the readings set before any life** (on the whole exam): the 16 frames every tick are "as good as the window of 32" for the food, the spread window "no better than the window of 8", my two lives "between"; no life is still rising. "The span counts" fails for the food. "The frames count" holds by its letter (at about 30 ticks 8 frames are behind 16 and 16 behind 32) and is not the whole of it, since 16 frames every tick do as well as 32.
- **My expectation was wrong for the food.** I had the lives ordering by their span, the spread window at 7.5 ticks with one chance in two of matching the window of 32, and the window of 16 ticks between.
- **A reading of mine was wrong too, and I had sent it to the owner as a lead:** that a part of the cost is "the meeting with new discs". It came from setting the lives' own world beside the exam, whose ticks do not compare (a ruler holds the own world's food for 6 ticks and the exam's for 10). On the exam's discs of about their own sizes the six lives order as on their own discs.
- **The ticks held part late, the finer numbers earlier.** From 70,000 to 120,000 ticks the six lives hold the food for 5.0 to 6.3 ticks; from 130,000 on the two with 16 or more frames every tick hold it for about 8. Their heading is the better from the first quarter of the life on.
- **For the owner's time model:** slowed 4 times, the window that dreams the exam's food as well as the window of 32 is one of 16 consecutive ticks, twice the window of the world not slowed and not 4 times; the cheap window is no way round it on this exam, in this CNN. That is one slowing, one seed and one net; nothing was tried between 8 and 16 frames; the poison is about a tick behind with 16; and what the cheap windows lack shows on discs smaller than this life's own two, so a watched world whose discs change may read otherwise.
- **Next, for the owner's word** (nothing started): the transformer on patches slowed 4 times with a window of 16 ticks (no new code; a little over 3 hours for a life of 240,000 ticks alone on the RTX 4090), which says whether the universal model's dream mends at half the cost of the window of 32.

## What was run

No new code. The CNN that sees (vm-00140's CS: `dream_cnn.py life --tok 0 --extra 0 --sees 1`, 964,896 parameters with a window of 8 frames), the disc world slowed 4 times (`--set env.slow=4`: every speed divided by 4, so the food moves .375 px a tick and the poison .19), seed 1, 240,000 ticks: as much world time as the life not slowed has at 60,000. The net is shown the frames of its window and gives the next tick's frame; it learns from the newest tick only (no memory in its update).

| Life | Options | Frames in the window | Ticks between two frames | Ticks the window spans | Whose |
|---|---|---|---|---|---|
| CS4x (vm-00142) | | 8 | 1 | 8 | |
| CS4hx | `--stride 2` | 8 | 2 | 15 | mine |
| CS4Mx | `--window 16` | 16 | 1 | 16 | the owner's word |
| CS4wx | `--stride 4` | 8 | 4 | 29 | the owner's word (vm-00141's CS4w run long) |
| CS4Mhx | `--window 16 --stride 2` | 16 | 2 | 31 | mine |
| CS4Lx (vm-00142) | `--window 32` | 32 | 1 | 32 | |

- **Why two lives more than the two I named.** The two named lives differ in two things at once: one has 8 frames over 29 ticks, the other 16 frames over 16 ticks. With the two more, 8 frames stand at three spans (8, 15 and 29 ticks), 16 frames at two (16 and 31), and about 30 ticks are shown in 8, 16 and 32 frames. Four lives together on one card take the time two take.
- **A window with a stride** holds the newest frame, the one 2 or 4 ticks before it, and so on. The net still gives the next tick's frame. The frames between are carried and not read; in a dream a dreamed frame joins them and is read when its place comes.
- **The four new lives ran together on the RTX 4090**, as vm-00142's four did. CS4wx's first 60,000 ticks are a second run of vm-00141's CS4w (the same seed and world; lives on a card do not repeat bit for bit).

**Scored** as in vm-00142: every checkpoint of every life (10,000 ticks apart, 24 a life) on the exam of the world slowed 4 times (its working set: 16 worlds of new discs, 256 starts), the sharp dream, 16 dreamed ticks. The exam reads the slowed world at every 4th world tick, so **a dreamed tick is a tick of the world not slowed** (the food 1.5 px, the poison .75), and the numbers stand beside those of the life not slowed. Also vm-00141's CS4w at 10,000, 30,000 and 50,000 ticks (`make first`), and the lives' own world after their last tick (64 starts; the same world for all six lives, which share their seed), dreamed by the last six checkpoints of each of the six lives (`make home`, `make homes`; the five checkpoints before the last were added after the first tables were seen: mine).

**The numbers.**

- *Held in most dreams for N ticks:* the first N dreamed ticks at each of which half or more of the discs of that kind are within 2 px of their true place. A ruler through the last two frames holds the food for 10 ticks and the poison for 12 on this exam.
- *Held at dreamed tick 8:* the share of the discs within 2 px at that tick.
- *On its course:* the discs that keep the course of the last two real frames through dreamed tick 8. *Share of the true way gone:* 1 keeps the speed. *Off its heading:* the steady sideways error of the first 8 dreamed ticks, px a tick (root mean square over the discs).
- **The stretch read is the second half of the life:** the 12 checkpoints from 130,000 to 240,000 ticks, where both of vm-00142's lives are level for the food. One checkpoint of this CNN swings by up to 4 ticks of the food's reach (vm-00142), so every number below is a mean over checkpoints, with the least and the most beside it.
- **Two standard errors** are given for a difference between two lives. The first takes the 12 differences at the same checkpoints (the lives share their world and its moments). The second takes the two lives as independent. Both take the checkpoints of a life as independent, which they may not be.

The readings and my expectations were written into the task plan before the lives started (a copy with its time on disk: `exp_00143/plan_before_lives.md`, 13:27:13; the lives started at 13:27:18).

## Results

Every number is from the exam of the world slowed 4 times unless a line says otherwise, and a dreamed tick is a tick of the world not slowed. The tables name a life by its window: "8 frames over 29 ticks" is CS4wx.

### 1. The six windows

| The six windows over the second half of the life: the mean of the 12 checkpoints from 130,000 to 240,000 ticks (the least to the most; the exam) | CS4x: 8 frames over 8 ticks | CS4hx: 8 frames over 15 ticks | CS4Mx: 16 frames over 16 ticks | CS4wx: 8 frames over 29 ticks | CS4Mhx: 16 frames over 31 ticks | CS4Lx: 32 frames over 32 ticks |
|---|---|---|---|---|---|---|
| The food held in most dreams for, ticks | 5.2 (4 to 7) | 5.5 (4 to 7) | 8.2 (6 to 10) | 5.2 (4 to 6) | 6.6 (4 to 8) | 8.3 (7 to 10) |
| The food held at dreamed tick 8, every disc | .276 (.141 to .428) | .342 (.207 to .438) | .554 (.318 to .729) | .303 (.135 to .395) | .419 (.156 to .566) | .560 (.436 to .676) |
| The food on its course: share of the true way gone | .807 (.705 to .895) | .783 (.682 to .843) | .931 (.849 to .963) | .799 (.735 to .866) | .867 (.774 to .927) | .946 (.912 to .973) |
| The food on its course: off its heading by, px a tick (rms) | .370 (.280 to .489) | .311 (.261 to .366) | .204 (.142 to .314) | .361 (.295 to .529) | .300 (.237 to .464) | .212 (.170 to .279) |
| The food on its course: its heading off by, degrees (rms) | 21.7 (15.5 to 31.7) | 20.7 (16.9 to 27.5) | 9.0 (6.3 to 15.3) | 22.9 (15.6 to 37.4) | 17.8 (12.2 to 26.9) | 9.5 (7.8 to 13.2) |
| The poison held in most dreams for, ticks | 3.7 (3 to 4) | 5.5 (4 to 7) | 6.1 (5 to 7) | 6.3 (5 to 8) | 6.5 (5 to 8) | 7.3 (5 to 9) |
| The poison held at dreamed tick 8, every disc | .148 (.115 to .172) | .316 (.195 to .463) | .357 (.230 to .477) | .375 (.207 to .529) | .398 (.260 to .506) | .487 (.340 to .627) |
| The poison on its course: share of the true way gone | .379 (.266 to .473) | .636 (.539 to .735) | .711 (.603 to .806) | .710 (.525 to .829) | .722 (.635 to .792) | .780 (.601 to .866) |
| The poison on its course: off its heading by, px a tick (rms) | .298 (.218 to .420) | .255 (.201 to .353) | .231 (.168 to .328) | .240 (.198 to .283) | .222 (.187 to .285) | .194 (.159 to .231) |
| The poison on its course: its heading off by, degrees (rms) | 63.8 (48.1 to 88.3) | 37.8 (27.5 to 52.3) | 28.6 (20.3 to 42.6) | 33.8 (22.9 to 53.6) | 30.3 (21.6 to 40.7) | 23.3 (16.5 to 32.9) |
| One tick of the world not slowed ahead: skill against copy | .291 (.236 to .336) | .188 (.125 to .270) | .392 (.316 to .422) | .170 (.107 to .243) | .259 (.186 to .340) | .416 (.369 to .443) |

| The life not slowed over its six moments (vm-00140's CS at 10,000 to 60,000 ticks, both runs; the exam of the world not slowed) | CS not slowed, both runs |
|---|---|
| The food held in most dreams for, ticks | 7.8 (6 to 10) |
| The food held at dreamed tick 8, every disc | .493 (.303 to .668) |
| The food on its course: share of the true way gone | .917 (.831 to .956) |
| The food on its course: off its heading by, px a tick (rms) | .250 (.171 to .328) |
| The poison held in most dreams for, ticks | 8.5 (6 to 12) |
| The poison held at dreamed tick 8, every disc | .553 (.355 to .760) |
| One tick of the world not slowed ahead: skill against copy | .354 (.257 to .436) |

![The six windows by the ticks they span](images/windows.png)

*The mean of the 12 checkpoints from 130,000 to 240,000 ticks, with the least and the most of the 12. The colour and the marker give the frames in the window, the place along the axis the ticks it spans.*

- **The food.** Three lives hold it for 5.2 to 5.5 ticks: all three windows of 8 frames, whether they span 8, 15 or 29 ticks. Two hold it for 8.2 and 8.3: the windows of 16 and of 32 frames with a frame every tick. The window of 16 frames 2 ticks apart is between, at 6.6. The heading, the pace and the share held at dreamed tick 8 order the lives the same way, but for the 8 frames 2 ticks apart, whose heading is a little better than that of the other two windows of 8 frames (.311 px a tick against .370 and .361) while its pace is not.
- **The poison.** Every window longer than 8 ticks is well above the window of 8 (3.7 ticks), and none reaches the window of 32 (7.3). The means order by the ticks the windows span (5.5 with 15 ticks, 6.1 with 16, 6.3 with 29, 6.5 with 31), but the four in the middle are 0.2 to 0.6 ticks apart, which decides nothing.
- **The next frame** (one tick of the world not slowed ahead, which is 4 rolled ticks) is best with a frame every tick (.416, .392 and .291 with 32, 16 and 8 frames) and worse with frames apart (.259 with 16 frames; .188 and .170 with 8).

### 2. Against the two lives of vm-00142

| Each life less the window of 32 ticks (CS4Lx) over the 12 checkpoints from 130,000 to 240,000 ticks: the mean difference ± its standard error checkpoint by checkpoint (± the standard error taking the two lives as independent) | CS4x: 8 frames over 8 ticks | CS4hx: 8 frames over 15 ticks | CS4Mx: 16 frames over 16 ticks | CS4wx: 8 frames over 29 ticks | CS4Mhx: 16 frames over 31 ticks |
|---|---|---|---|---|---|
| The food held in most dreams for, ticks | −3.08 ± 0.26 (± 0.42) | −2.83 ± 0.27 (± 0.37) | −0.08 ± 0.26 (± 0.45) | −3.08 ± 0.19 (± 0.38) | −1.75 ± 0.35 (± 0.47) |
| The food held at dreamed tick 8, every disc | −.284 ± .018 (± .033) | −.217 ± .018 (± .029) | −.006 ± .023 (± .037) | −.257 ± .012 (± .030) | −.141 ± .027 (± .040) |
| The food on its course: share of the true way gone | −.139 ± .012 (± .016) | −.162 ± .012 (± .015) | −.015 ± .006 (± .010) | −.146 ± .012 (± .014) | −.079 ± .014 (± .017) |
| The food on its course: off its heading by, px a tick (rms) | .158 ± .018 (± .022) | .098 ± .009 (± .014) | −.008 ± .012 (± .016) | .149 ± .017 (± .025) | .088 ± .016 (± .021) |
| The poison held in most dreams for, ticks | −3.67 ± 0.33 (± 0.40) | −1.83 ± 0.32 (± 0.44) | −1.25 ± 0.25 (± 0.46) | −1.00 ± 0.35 (± 0.50) | −0.83 ± 0.30 (± 0.44) |
| The poison held at dreamed tick 8, every disc | −.339 ± .026 (± .029) | −.171 ± .022 (± .036) | −.129 ± .014 (± .039) | −.111 ± .021 (± .040) | −.089 ± .018 (± .036) |
| The poison on its course: share of the true way gone | −.401 ± .022 (± .028) | −.144 ± .019 (± .030) | −.069 ± .015 (± .029) | −.070 ± .019 (± .032) | −.057 ± .015 (± .026) |
| The poison on its course: off its heading by, px a tick (rms) | .104 ± .014 (± .020) | .061 ± .010 (± .014) | .037 ± .009 (± .016) | .047 ± .005 (± .011) | .028 ± .005 (± .012) |

| Each life less the window of 8 ticks (CS4x) over the 12 checkpoints from 130,000 to 240,000 ticks: the mean difference ± its standard error checkpoint by checkpoint (± the standard error taking the two lives as independent) | CS4hx: 8 frames over 15 ticks | CS4Mx: 16 frames over 16 ticks | CS4wx: 8 frames over 29 ticks | CS4Mhx: 16 frames over 31 ticks | CS4Lx: 32 frames over 32 ticks |
|---|---|---|---|---|---|
| The food held in most dreams for, ticks | 0.25 ± 0.28 (± 0.38) | 3.00 ± 0.25 (± 0.46) | 0.00 ± 0.21 (± 0.39) | 1.33 ± 0.43 (± 0.49) | 3.08 ± 0.26 (± 0.42) |
| The food held at dreamed tick 8, every disc | .066 ± .022 (± .034) | .278 ± .023 (± .042) | .027 ± .017 (± .036) | .142 ± .034 (± .044) | .284 ± .018 (± .033) |
| The food on its course: share of the true way gone | −.024 ± .018 (± .020) | .124 ± .010 (± .017) | −.008 ± .015 (± .020) | .060 ± .019 (± .022) | .139 ± .012 (± .016) |
| The food on its course: off its heading by, px a tick (rms) | −.059 ± .022 (± .023) | −.166 ± .014 (± .024) | −.009 ± .019 (± .031) | −.070 ± .024 (± .028) | −.158 ± .018 (± .022) |
| The poison held in most dreams for, ticks | 1.83 ± 0.17 (± 0.27) | 2.42 ± 0.15 (± 0.30) | 2.67 ± 0.26 (± 0.36) | 2.83 ± 0.17 (± 0.27) | 3.67 ± 0.33 (± 0.40) |
| The poison held at dreamed tick 8, every disc | .168 ± .020 (± .023) | .209 ± .023 (± .027) | .227 ± .026 (± .029) | .250 ± .021 (± .023) | .339 ± .026 (± .029) |
| The poison on its course: share of the true way gone | .257 ± .017 (± .027) | .332 ± .012 (± .026) | .331 ± .016 (± .029) | .343 ± .020 (± .023) | .401 ± .022 (± .028) |
| The poison on its course: off its heading by, px a tick (rms) | −.043 ± .010 (± .023) | −.068 ± .009 (± .024) | −.058 ± .015 (± .021) | −.076 ± .012 (± .021) | −.104 ± .014 (± .020) |

Two standard errors stand in every cell. The first is of the 12 differences at the same checkpoints; the second takes the two lives as independent. The lives share their world and swing together by the moment of the life (section 4), so the first is the smaller. Neither knows of a second run: every long life was run once.

- **16 frames over 16 ticks against the window of 32, the food:** no difference is seen. 0.08 ticks fewer (± 0.26, or ± 0.45), .006 less of the food held at dreamed tick 8 (± .023), the heading .008 px a tick better (± .012). Its pace is a little lower (.931 against .946: −.015 ± .006, or ± .010).
- **16 frames over 16 ticks, the poison:** behind the window of 32 by 1.25 ticks (± 0.25, or ± 0.46) and by .129 of the poison held at dreamed tick 8 (± .014, or ± .039).
- **8 frames over 29 ticks against 8 frames over 8 ticks, the food:** no difference is seen in any of the four numbers (0.00 ± 0.21 ticks; .027 ± .017 held at tick 8; the heading −.009 ± .019). Against the window of 32 it is 3.08 ticks behind (± 0.19).
- **8 frames over 29 ticks, the poison:** 2.67 ticks ahead of the window of 8 (± 0.26) and 1.00 behind the window of 32 (± 0.35, or ± 0.50).

| Of the 12 checkpoints from 130,000 to 240,000 ticks, at how many a life is ahead (the exam) | the food held at dreamed tick 8: above CS4x (8 ticks) | the food held at dreamed tick 8: above CS4Lx (32 ticks) | the food held for more ticks than CS4x | the food held for as many ticks as CS4Lx or more | the poison held at dreamed tick 8: above CS4x | the poison held at dreamed tick 8: above CS4Lx |
|---|---|---|---|---|---|---|
| CS4hx: 8 frames over 15 ticks | 11 | 0 | 3 | 0 | 12 | 1 |
| CS4Mx: 16 frames over 16 ticks | 12 | 6 | 12 | 9 | 12 | 1 |
| CS4wx: 8 frames over 29 ticks | 8 | 0 | 3 | 0 | 12 | 0 |
| CS4Mhx: 16 frames over 31 ticks | 11 | 0 | 8 | 3 | 12 | 1 |

### 3. Frames against span

| Frames against span: the food held in most dreams for, ticks (the mean of the 12 checkpoints from 130,000 to 240,000 ticks; the exam) | the window spans 8 ticks | the window spans 15 or 16 ticks | the window spans 29, 31 or 32 ticks |
|---|---|---|---|
| 8 frames | 5.25 (CS4x) | 5.50 (CS4hx) | 5.25 (CS4wx) |
| 16 frames |  | 8.25 (CS4Mx) | 6.58 (CS4Mhx) |
| 32 frames |  |  | 8.33 (CS4Lx) |

| Frames against span: the food on its course: off its heading by, px a tick (rms) (the mean of the 12 checkpoints from 130,000 to 240,000 ticks; the exam) | the window spans 8 ticks | the window spans 15 or 16 ticks | the window spans 29, 31 or 32 ticks |
|---|---|---|---|
| 8 frames | .370 (CS4x) | .311 (CS4hx) | .361 (CS4wx) |
| 16 frames |  | .204 (CS4Mx) | .300 (CS4Mhx) |
| 32 frames |  |  | .212 (CS4Lx) |

| Frames against span: the food held at dreamed tick 8, every disc (the mean of the 12 checkpoints from 130,000 to 240,000 ticks; the exam) | the window spans 8 ticks | the window spans 15 or 16 ticks | the window spans 29, 31 or 32 ticks |
|---|---|---|---|
| 8 frames | .276 (CS4x) | .342 (CS4hx) | .303 (CS4wx) |
| 16 frames |  | .554 (CS4Mx) | .419 (CS4Mhx) |
| 32 frames |  |  | .560 (CS4Lx) |

| Frames against span: the food on its course: share of the true way gone (the mean of the 12 checkpoints from 130,000 to 240,000 ticks; the exam) | the window spans 8 ticks | the window spans 15 or 16 ticks | the window spans 29, 31 or 32 ticks |
|---|---|---|---|
| 8 frames | .807 (CS4x) | .783 (CS4hx) | .799 (CS4wx) |
| 16 frames |  | .931 (CS4Mx) | .867 (CS4Mhx) |
| 32 frames |  |  | .946 (CS4Lx) |

| Frames against span: the poison held in most dreams for, ticks (the mean of the 12 checkpoints from 130,000 to 240,000 ticks; the exam) | the window spans 8 ticks | the window spans 15 or 16 ticks | the window spans 29, 31 or 32 ticks |
|---|---|---|---|
| 8 frames | 3.67 (CS4x) | 5.50 (CS4hx) | 6.33 (CS4wx) |
| 16 frames |  | 6.08 (CS4Mx) | 6.50 (CS4Mhx) |
| 32 frames |  |  | 7.33 (CS4Lx) |

| Frames against span: the poison held at dreamed tick 8, every disc (the mean of the 12 checkpoints from 130,000 to 240,000 ticks; the exam) | the window spans 8 ticks | the window spans 15 or 16 ticks | the window spans 29, 31 or 32 ticks |
|---|---|---|---|
| 8 frames | .148 (CS4x) | .316 (CS4hx) | .375 (CS4wx) |
| 16 frames |  | .357 (CS4Mx) | .398 (CS4Mhx) |
| 32 frames |  |  | .487 (CS4Lx) |

The pairs of lives that differ in one thing:

| Pairs of lives that differ in one thing, over the 12 checkpoints from 130,000 to 240,000 ticks: the mean difference ± its standard error checkpoint by checkpoint (± the standard error taking the two lives as independent; the exam) | 16 frames: every tick (16 ticks) less 2 ticks apart (31 ticks) | 8 frames: 2 ticks apart (15 ticks) less 4 ticks apart (29 ticks) | 15 or 16 ticks: 16 frames less 8 frames | 29 or 31 ticks: 16 frames less 8 frames | 31 or 32 ticks: 32 frames less 16 frames | 16 frames every tick (16 ticks) less 8 frames 4 ticks apart (29 ticks) |
|---|---|---|---|---|---|---|
| The food held in most dreams for, ticks | 1.67 ± 0.50 (± 0.52) | 0.25 ± 0.28 (± 0.34) | 2.75 ± 0.37 (± 0.42) | 1.33 ± 0.38 (± 0.45) | 1.75 ± 0.35 (± 0.47) | 3.00 ± 0.17 (± 0.43) |
| The food held at dreamed tick 8, every disc | .135 ± .042 (± .047) | .040 ± .022 (± .032) | .212 ± .032 (± .038) | .116 ± .028 (± .042) | .141 ± .027 (± .040) | .251 ± .017 (± .040) |
| The food on its course: share of the true way gone | .064 ± .018 (± .018) | −.016 ± .013 (± .019) | .148 ± .014 (± .016) | .068 ± .016 (± .021) | .079 ± .014 (± .017) | .132 ± .011 (± .015) |
| The food on its course: off its heading by, px a tick (rms) | −.096 ± .023 (± .023) | −.050 ± .023 (± .026) | −.107 ± .017 (± .017) | −.061 ± .020 (± .030) | −.088 ± .016 (± .021) | −.157 ± .017 (± .027) |
| The poison held in most dreams for, ticks | −0.42 ± 0.19 (± 0.35) | −0.83 ± 0.24 (± 0.41) | 0.58 ± 0.15 (± 0.35) | 0.17 ± 0.27 (± 0.41) | 0.83 ± 0.30 (± 0.44) | −0.25 ± 0.22 (± 0.42) |
| The poison held at dreamed tick 8, every disc | −.041 ± .019 (± .035) | −.059 ± .019 (± .036) | .042 ± .015 (± .035) | .023 ± .021 (± .036) | .089 ± .018 (± .036) | −.018 ± .019 (± .039) |
| The poison on its course: share of the true way gone | −.012 ± .015 (± .024) | −.074 ± .018 (± .031) | .075 ± .011 (± .028) | .013 ± .017 (± .028) | .057 ± .015 (± .026) | .001 ± .013 (± .030) |
| The poison on its course: off its heading by, px a tick (rms) | .009 ± .007 (± .018) | .015 ± .012 (± .015) | −.025 ± .009 (± .019) | −.019 ± .008 (± .013) | −.028 ± .005 (± .012) | −.010 ± .010 (± .017) |
| One tick of the world not slowed ahead: skill against copy | .133 ± .011 (± .016) | .018 ± .006 (± .018) | .204 ± .011 (± .017) | .090 ± .007 (± .018) | .157 ± .009 (± .015) | .223 ± .010 (± .015) |

**The food.**

- *More ticks spanned by the same frames do not help.* 8 frames hold the food for 5.25, 5.50 and 5.25 ticks over 8, 15 and 29 ticks. 16 frames hold it for 8.25 ticks over 16 ticks and for 6.58 over 31: the longer span is the worse by 1.67 ticks (± 0.50), by .135 of the food held at dreamed tick 8 (± .042) and by .096 px a tick of the heading (± .023).
- *More frames help, up to 16 with a frame every tick.* At 15 or 16 ticks 16 frames are 2.75 ticks ahead of 8 (± 0.37); at about 30 ticks 16 frames are 1.33 ahead of 8 (± 0.38) and 32 frames 1.75 ahead of 16 (± 0.35). With a frame every tick 8, 16 and 32 frames hold the food for 5.25, 8.25 and 8.33 ticks.
- So over the whole exam neither the span nor the number of frames says how well the food is dreamed. What the six lives have in common is this: **the two that hold the food for about 8 ticks have 16 or more frames with no tick between them**, and of the two windows of 16 frames the one with a tick between its frames is the worse. Whether a gap costs by itself, or a window needs some number of consecutive ticks, these six lives do not tell apart (one pair of lives carries it).
- **These are means over the exam's 32 food discs, and by the size of the disc they come apart** (section 6): on the discs of about the lives' own sizes a longer span does help 8 frames, and the loss is on the smaller discs.

**The poison.**

- *The window of 8 ticks is far behind every longer one:* by 1.83 ticks (8 frames over 15 ticks) to 3.67 (32 over 32).
- *Among the five longer windows span and frames are not told apart.* More span at equal frames adds 0.83 ticks (8 frames, 15 to 29 ticks; ± 0.24) and 0.42 (16 frames, 16 to 31; ± 0.19, or ± 0.35). More frames at about equal span add 0.58 (15 or 16 ticks; ± 0.15, or ± 0.35), 0.17 (about 30 ticks; ± 0.27) and 0.83 (32 frames against 16 over 31 ticks; ± 0.30, or ± 0.44), and that last lead is the third quarter's (section 4). The plan set no reading of span against frames for the poison.
- The cheap window does most of what the long one does for the poison: 8 frames over 29 ticks are 2.67 ticks ahead of 8 frames over 8, and a tick behind 32 frames over 32 (1.00 ± 0.35, or ± 0.50).

### 4. By the ticks of the life

![The six lives by their ticks](images/by_ticks.png)

*Every checkpoint (faint) and the mean of three (a line), in three groups of span. Dashed: the mean of the six moments of the life not slowed.*

| By quarters of the life: the food held in most dreams for, ticks (the mean of six checkpoints, the least to the most; the exam) | 10,000 to 60,000 ticks | 70,000 to 120,000 ticks | 130,000 to 180,000 ticks | 190,000 to 240,000 ticks |
|---|---|---|---|---|
| CS4x: 8 frames over 8 ticks | 2.8 (1 to 4) | 5.5 (4 to 7) | 5.5 (4 to 7) | 5.0 (4 to 6) |
| CS4hx: 8 frames over 15 ticks | 3.0 (1 to 5) | 5.7 (3 to 7) | 6.0 (5 to 7) | 5.0 (4 to 6) |
| CS4Mx: 16 frames over 16 ticks | 3.3 (1 to 6) | 6.0 (4 to 9) | 8.5 (6 to 10) | 8.0 (7 to 10) |
| CS4wx: 8 frames over 29 ticks | 2.7 (1 to 5) | 5.0 (4 to 6) | 5.5 (4 to 6) | 5.0 (4 to 6) |
| CS4Mhx: 16 frames over 31 ticks | 3.0 (1 to 5) | 6.0 (5 to 7) | 6.8 (5 to 8) | 6.3 (4 to 8) |
| CS4Lx: 32 frames over 32 ticks | 3.5 (1 to 6) | 6.3 (4 to 8) | 8.5 (8 to 10) | 8.2 (7 to 10) |

| By quarters of the life: the food on its course: off its heading by, px a tick (rms) (the mean of six checkpoints, the least to the most; the exam) | 10,000 to 60,000 ticks | 70,000 to 120,000 ticks | 130,000 to 180,000 ticks | 190,000 to 240,000 ticks |
|---|---|---|---|---|
| CS4x: 8 frames over 8 ticks | .600 (.471 to .913) | .387 (.289 to .467) | .355 (.280 to .489) | .385 (.329 to .457) |
| CS4hx: 8 frames over 15 ticks | .556 (.419 to .902) | .342 (.237 to .540) | .291 (.261 to .355) | .330 (.299 to .366) |
| CS4Mx: 16 frames over 16 ticks | .499 (.334 to .809) | .341 (.195 to .457) | .201 (.148 to .314) | .207 (.142 to .263) |
| CS4wx: 8 frames over 29 ticks | .635 (.424 to .864) | .442 (.319 to .566) | .355 (.298 to .448) | .368 (.295 to .529) |
| CS4Mhx: 16 frames over 31 ticks | .569 (.400 to .870) | .327 (.250 to .429) | .282 (.237 to .359) | .319 (.244 to .464) |
| CS4Lx: 32 frames over 32 ticks | .475 (.270 to .879) | .331 (.223 to .504) | .204 (.174 to .225) | .220 (.170 to .279) |

| By quarters of the life: the poison held in most dreams for, ticks (the mean of six checkpoints, the least to the most; the exam) | 10,000 to 60,000 ticks | 70,000 to 120,000 ticks | 130,000 to 180,000 ticks | 190,000 to 240,000 ticks |
|---|---|---|---|---|
| CS4x: 8 frames over 8 ticks | 3.0 (2 to 4) | 3.3 (3 to 4) | 3.8 (3 to 4) | 3.5 (3 to 4) |
| CS4hx: 8 frames over 15 ticks | 3.8 (2 to 6) | 4.7 (4 to 5) | 5.7 (5 to 6) | 5.3 (4 to 7) |
| CS4Mx: 16 frames over 16 ticks | 3.8 (2 to 6) | 5.7 (5 to 7) | 6.5 (5 to 7) | 5.7 (5 to 7) |
| CS4wx: 8 frames over 29 ticks | 3.8 (2 to 6) | 5.3 (4 to 7) | 6.5 (5 to 8) | 6.2 (5 to 8) |
| CS4Mhx: 16 frames over 31 ticks | 3.7 (2 to 5) | 5.5 (5 to 6) | 6.7 (6 to 7) | 6.3 (5 to 8) |
| CS4Lx: 32 frames over 32 ticks | 3.5 (2 to 6) | 6.0 (5 to 7) | 8.2 (7 to 9) | 6.5 (5 to 8) |

| By stretches of 30,000 ticks: the food held in most dreams for, ticks (three checkpoints each; the exam) | to 30,000 | to 60,000 | to 90,000 | to 120,000 | to 150,000 | to 180,000 | to 210,000 | to 240,000 |
|---|---|---|---|---|---|---|---|---|
| CS4x: 8 frames over 8 ticks | 2.0 | 3.7 | 5.7 | 5.3 | 5.7 | 5.3 | 5.0 | 5.0 |
| CS4hx: 8 frames over 15 ticks | 1.7 | 4.3 | 6.0 | 5.3 | 6.3 | 5.7 | 5.0 | 5.0 |
| CS4Mx: 16 frames over 16 ticks | 1.3 | 5.3 | 5.7 | 6.3 | 8.7 | 8.3 | 7.7 | 8.3 |
| CS4wx: 8 frames over 29 ticks | 1.7 | 3.7 | 5.3 | 4.7 | 5.7 | 5.3 | 5.0 | 5.0 |
| CS4Mhx: 16 frames over 31 ticks | 1.7 | 4.3 | 6.0 | 6.0 | 6.3 | 7.3 | 7.0 | 5.7 |
| CS4Lx: 32 frames over 32 ticks | 2.0 | 5.0 | 7.0 | 5.7 | 8.7 | 8.3 | 8.0 | 8.3 |

- **No life is still rising.** In every life the last six checkpoints hold the food for fewer ticks than the six before (by 0.3 to 1.0), none by more than two standard errors but the 8 frames over 15 ticks (−1.00 ± 0.37). The reading on the last six checkpoints alone is the same for every life:

| The two quarters of the second half apart (the means of six checkpoints; the exam) | the food held for, ticks, 190,000 to 240,000 | the food off its heading by, px a tick, 190,000 to 240,000 | the poison held for, ticks, 190,000 to 240,000 | the food held for, ticks, 130,000 to 180,000 | the food off its heading by, px a tick, 130,000 to 180,000 | the poison held for, ticks, 130,000 to 180,000 |
|---|---|---|---|---|---|---|
| CS4x: 8 frames over 8 ticks | 5.00 | .385 | 3.50 | 5.50 | .355 | 3.83 |
| CS4hx: 8 frames over 15 ticks | 5.00 | .330 | 5.33 | 6.00 | .291 | 5.67 |
| CS4Mx: 16 frames over 16 ticks | 8.00 | .207 | 5.67 | 8.50 | .201 | 6.50 |
| CS4wx: 8 frames over 29 ticks | 5.00 | .368 | 6.17 | 5.50 | .355 | 6.50 |
| CS4Mhx: 16 frames over 31 ticks | 6.33 | .319 | 6.33 | 6.83 | .282 | 6.67 |
| CS4Lx: 32 frames over 32 ticks | 8.17 | .220 | 6.50 | 8.50 | .204 | 8.17 |

- **The ticks held part at about 130,000 ticks, the finer numbers earlier.** From 70,000 to 120,000 ticks the six lives hold the food for 5.0 to 6.3 ticks; then the two windows with 16 or more frames every tick go to 8.5 and the others stay at 5.5 to 6.8. The heading of those two is the better from the first quarter on (.499 and .475 px a tick against .556 to .635 for the three windows of 8 frames; .341 and .331 against .342 to .442 in the second quarter).
- **The poison of the window of 32 has a peak in the third quarter** (8.2 ticks, then 6.5; vm-00142 could not explain it). No other life has it: the three windows of about 30 ticks hold the poison for 6.5, 6.7 and 8.2 ticks in the third quarter and for 6.2, 6.3 and 6.5 in the last. So what the window of 32 has over the others in the 12 checkpoints is that peak; in the last quarter the three are 0.3 ticks apart (a stretch read after the fact).
- **The lives swing together by the moment of the life,** as vm-00142's did: over the 18 checkpoints from 70,000 ticks on the food held at dreamed tick 8 goes together in every pair of lives (correlations of .43 to .73).

| Do the lives swing together: the correlation of the food held at dreamed tick 8 between two lives over the 18 checkpoints from 70,000 ticks on (the exam) | CS4x | CS4hx | CS4Mx | CS4wx | CS4Mhx | CS4Lx |
|---|---|---|---|---|---|---|
| CS4x: 8 frames over 8 ticks |  | 0.67 | 0.53 | 0.65 | 0.47 | 0.43 |
| CS4hx: 8 frames over 15 ticks | 0.67 |  | 0.44 | 0.49 | 0.58 | 0.58 |
| CS4Mx: 16 frames over 16 ticks | 0.53 | 0.44 |  | 0.62 | 0.49 | 0.70 |
| CS4wx: 8 frames over 29 ticks | 0.65 | 0.49 | 0.62 |  | 0.62 | 0.73 |
| CS4Mhx: 16 frames over 31 ticks | 0.47 | 0.58 | 0.49 | 0.62 |  | 0.60 |
| CS4Lx: 32 frames over 32 ticks | 0.43 | 0.58 | 0.70 | 0.73 | 0.60 |  |

### 5. The spread window's first 60,000 ticks in two runs

CS4wx's first 60,000 ticks are a second run of vm-00141's CS4w (the same seed and world).

| The spread window (8 frames 4 ticks apart) in two runs to 60,000 ticks (the exam) | at 10,000 ticks | at 20,000 ticks | at 30,000 ticks | at 40,000 ticks | at 50,000 ticks | at 60,000 ticks |
|---|---|---|---|---|---|---|
| vm-00141's CS4w: the food on its course: off its heading by, px a tick (rms) | .861 | .534 | .787 | .424 | .504 | .458 |
| CS4wx: the food on its course: off its heading by, px a tick (rms) | .864 | .660 | .808 | .503 | .550 | .424 |

| What the two runs of the spread window differ by (the exam) | at 60,000 ticks | the mean over the six checkpoints | the largest of the six |
|---|---|---|---|
| The food held in most dreams for, ticks | 1 | 0.67 | 1 |
| The food held at dreamed tick 8, every disc | .061 | .015 | .061 |
| The food on its course: share of the true way gone | .026 | .036 | .088 |
| The food on its course: off its heading by, px a tick (rms) | .034 | .052 | .126 |
| The food on its course: its heading off by, degrees (rms) | 2.2 | 3.5 | 9.5 |
| The poison held in most dreams for, ticks | 0 | 0.17 | 1 |
| The poison held at dreamed tick 8, every disc | .020 | .016 | .031 |
| The poison on its course: share of the true way gone | .032 | .038 | .085 |
| The poison on its course: off its heading by, px a tick (rms) | .024 | .034 | .061 |
| One tick of the world not slowed ahead: skill against copy | .006 | .009 | .019 |

The two runs hold the food for 4 and 5 ticks at 60,000 ticks and the poison for 6 and 6; over the six checkpoints they differ by a tick of the food's reach at four of them and by up to .126 px a tick of its heading. vm-00141's reading of this window at 60,000 ticks (level with the window of 32 for the poison, not for the food) is what the long lives show too.

### 6. Where the food is lost: on the smaller discs

This section was added after the independent reading (Reproduction, below). My first form of it set each life's own discs beside the exam's and read the difference as "the meeting with new discs". The reader split the exam's food discs by their size and found that reading wrong: what the lives with fewer than 16 consecutive frames lose, they lose on food discs smaller than their own two. I counted it again from the stored arrays (`sizetab143.py`) and scored the six lives on two exams of chosen sizes through the project's own scoring (`sizes143.py`).

**The exam's food discs by their size.** The lives' own two food discs have radii of 9.5 and 10.9 px. The exam's 32 food discs run from 8.0 to 10.9 px: 14 are under 9 px, smaller than both.

| The exam's food by the size of the disc, over the 12 checkpoints from 130,000 to 240,000 ticks (the working exam's 32 food discs: 14 under 9 px (8.0 to 8.8) and 18 of 9 px or more (9.1 to 10.9); the lives' own two are 9.5 and 10.9 px) | CS4x: 8 frames over 8 ticks | CS4hx: 8 frames over 15 ticks | CS4Mx: 16 frames over 16 ticks | CS4wx: 8 frames over 29 ticks | CS4Mhx: 16 frames over 31 ticks | CS4Lx: 32 frames over 32 ticks |
|---|---|---|---|---|---|---|
| Food discs under 9 px: held in most dreams for, ticks | 4.58 (4 to 6) | 3.67 (3 to 5) | 8.25 (6 to 10) | 4.08 (3 to 5) | 5.58 (3 to 8) | 8.58 (7 to 10) |
| Food discs under 9 px: held at dreamed tick 8 | .235 | .205 | .554 | .233 | .358 | .579 |
| Food discs 9 px or more: held in most dreams for, ticks | 5.50 (4 to 7) | 7.17 (6 to 9) | 8.25 (6 to 11) | 6.25 (4 to 7) | 7.33 (5 to 9) | 7.92 (7 to 9) |
| Food discs 9 px or more: held at dreamed tick 8 | .308 | .449 | .554 | .357 | .466 | .545 |

![The food by the size of the disc](images/by_size.png)

*The working exam's food discs set apart by their radius; the mean of the 12 checkpoints from 130,000 to 240,000 ticks with the least and the most.*

| Pairs of lives by the size of the food disc, over the 12 checkpoints from 130,000 to 240,000 ticks: the mean difference ± its standard error checkpoint by checkpoint (the exam) | 8 frames: 2 ticks apart less every tick | 8 frames: 4 ticks apart less every tick | 16 frames: 2 ticks apart less every tick | 16 frames every tick less 8 frames 2 apart | every tick: 16 frames less 8 | every tick: 32 frames less 16 |
|---|---|---|---|---|---|---|
| Food discs under 9 px: held in most dreams for, ticks | −0.92 ± 0.26 | −0.50 ± 0.23 | −2.67 ± 0.64 | 4.58 ± 0.31 | 3.67 ± 0.26 | 0.33 ± 0.26 |
| Food discs under 9 px: held at dreamed tick 8 | −.030 ± .025 | −.003 ± .015 | −.196 ± .052 | .348 ± .032 | .318 ± .029 | .025 ± .027 |
| Food discs 9 px or more: held in most dreams for, ticks | 1.67 ± 0.28 | 0.75 ± 0.25 | −0.92 ± 0.47 | 1.08 ± 0.38 | 2.75 ± 0.30 | −0.33 ± 0.33 |
| Food discs 9 px or more: held at dreamed tick 8 | .141 ± .029 | .049 ± .023 | −.088 ± .040 | .105 ± .034 | .246 ± .022 | −.009 ± .022 |

- **On the smaller discs only the two lives with 16 or more consecutive frames hold the food:** for 8.25 and 8.58 ticks, against 3.67 to 5.58 in the other four, the 8 frames every tick among them (4.58).
- **On the discs of 9 px or more the windows with ticks between their frames do better than on the whole exam.** 8 frames 2 ticks apart hold the food for 7.17 ticks, 1.67 more than 8 frames every tick (± 0.28) and 1.08 fewer than 16 frames every tick (± 0.38). 8 frames 4 ticks apart: 6.25, 0.75 more than 8 every tick (± 0.25). 16 frames 2 ticks apart: 7.33, 0.92 fewer than 16 every tick (± 0.47).
- So the "5.2 to 5.5 ticks whatever the span" of section 1 is the mean of two opposite things: on discs of about the lives' own sizes a longer span helps a window of 8 frames, and on smaller discs it does not or harms (−0.92 ± 0.26 with 2 ticks apart).
- **The 16 and the 32 frames every tick hold a disc as long whatever its size.** Over the 32 discs a larger disc is held better in the four other lives (rank correlations of .55 to .68 between a disc's radius and its share held at dreamed tick 8) and not in these two (.02 and −.18).

| Does a larger food disc hold better: the rank correlation, over the exam's 32 food discs, of a disc's radius with its share held at dreamed tick 8 (the 12 checkpoints from 130,000 to 240,000 ticks) | rank correlation |
|---|---|
| CS4x: 8 frames over 8 ticks | 0.55 |
| CS4hx: 8 frames over 15 ticks | 0.68 |
| CS4Mx: 16 frames over 16 ticks | 0.02 |
| CS4wx: 8 frames over 29 ticks | 0.68 |
| CS4Mhx: 16 frames over 31 ticks | 0.59 |
| CS4Lx: 32 frames over 32 ticks | −0.18 |

- **On the smaller discs the four lives are still getting worse when they end.** By quarters from 70,000 ticks on they hold them for 5.7, 5.0 and 4.2 ticks (8 frames every tick), 5.0, 4.0 and 3.3 (2 apart), 4.7, 4.3 and 3.8 (4 apart) and 5.7, 6.3 and 4.8 (16 frames 2 apart). "No life is still rising" (section 4) is true and hides this.

| The food by the size of the disc and by quarters of the life: held in most dreams for, ticks (the mean of six checkpoints; the exam) | 10,000 to 60,000 ticks | 70,000 to 120,000 ticks | 130,000 to 180,000 ticks | 190,000 to 240,000 ticks |
|---|---|---|---|---|
| CS4x: 8 frames over 8 ticks, food discs under 9 px | 2.8 | 5.7 | 5.0 | 4.2 |
| CS4hx: 8 frames over 15 ticks, food discs under 9 px | 2.8 | 5.0 | 4.0 | 3.3 |
| CS4Mx: 16 frames over 16 ticks, food discs under 9 px | 3.3 | 5.8 | 8.3 | 8.2 |
| CS4wx: 8 frames over 29 ticks, food discs under 9 px | 2.8 | 4.7 | 4.3 | 3.8 |
| CS4Mhx: 16 frames over 31 ticks, food discs under 9 px | 3.0 | 5.7 | 6.3 | 4.8 |
| CS4Lx: 32 frames over 32 ticks, food discs under 9 px | 4.0 | 6.7 | 8.7 | 8.5 |
| CS4x: 8 frames over 8 ticks, food discs 9 px or more | 2.8 | 5.5 | 5.7 | 5.3 |
| CS4hx: 8 frames over 15 ticks, food discs 9 px or more | 2.8 | 6.3 | 7.7 | 6.7 |
| CS4Mx: 16 frames over 16 ticks, food discs 9 px or more | 3.3 | 6.0 | 8.3 | 8.2 |
| CS4wx: 8 frames over 29 ticks, food discs 9 px or more | 2.2 | 4.8 | 6.5 | 6.0 |
| CS4Mhx: 16 frames over 31 ticks, food discs 9 px or more | 2.8 | 6.0 | 7.2 | 7.5 |
| CS4Lx: 32 frames over 32 ticks, food discs 9 px or more | 3.3 | 6.5 | 8.0 | 7.8 |

- **The life not slowed does not have it:** with its 8 frames it holds the smaller discs for 7.50 ticks and the others for 7.75.

| The life not slowed by the size of the food disc (its six moments, both runs; the exam of the world not slowed, whose discs have the same sizes) | held in most dreams for, ticks | held at dreamed tick 8 |
|---|---|---|
| Food discs under 9 px | 7.50 (6 to 11) | .472 |
| Food discs 9 px or more | 7.75 (5 to 11) | .508 |

**Two exams of chosen sizes** (the reader's test, with its prediction written before the run; here scored again through the project's adapter). The world slowed 4 times on a spare seed (3001: neither the working set nor the final one), once with every food radius between 8.0 and 8.8 px and once between 9.3 and 11.0 px; the poison's radii as always. The six lives at their six checkpoints from 190,000 to 240,000 ticks.

| An exam with every food disc 8.0 to 8.8 px (the spare seed 3001; the six checkpoints from 190,000 to 240,000 ticks; a ruler through the last two frames holds its food for 11 ticks, at dreamed tick 8 in .676 of the cases, and its poison for 14) | CS4x: 8 frames over 8 ticks | CS4hx: 8 frames over 15 ticks | CS4Mx: 16 frames over 16 ticks | CS4wx: 8 frames over 29 ticks | CS4Mhx: 16 frames over 31 ticks | CS4Lx: 32 frames over 32 ticks |
|---|---|---|---|---|---|---|
| The food held in most dreams for, ticks | 3.83 (3 to 4) | 3.17 (3 to 4) | 8.50 (7 to 11) | 3.50 (3 to 5) | 4.00 (3 to 6) | 8.33 (7 to 10) |
| The food held at dreamed tick 8, every disc | .188 | .159 | .569 | .190 | .258 | .589 |
| The food on its course: share of the true way gone | .630 | .556 | .896 | .599 | .688 | .923 |
| The food on its course: off its heading by, px a tick (rms) | .411 | .397 | .216 | .415 | .407 | .224 |
| The food at the first dreamed tick: behind, px | .447 | .592 | .192 | .535 | .526 | .161 |
| The poison held in most dreams for, ticks | 3.50 (3 to 4) | 4.67 (4 to 6) | 5.83 (5 to 7) | 5.67 (4 to 8) | 5.67 (5 to 7) | 7.00 (5 to 9) |
| One tick of the world not slowed ahead: skill against copy | −.014 | −.276 | .172 | −.237 | −.179 | .196 |
| Bright pixels of a frame at dreamed tick 1 (the world: 605) | 709 | 755 | 663 | 743 | 725 | 668 |

| An exam with every food disc 9.3 to 11.0 px (the spare seed 3001; the six checkpoints from 190,000 to 240,000 ticks; a ruler through the last two frames holds its food for 8 ticks, at dreamed tick 8 in .549 of the cases, and its poison for 12) | CS4x: 8 frames over 8 ticks | CS4hx: 8 frames over 15 ticks | CS4Mx: 16 frames over 16 ticks | CS4wx: 8 frames over 29 ticks | CS4Mhx: 16 frames over 31 ticks | CS4Lx: 32 frames over 32 ticks |
|---|---|---|---|---|---|---|
| The food held in most dreams for, ticks | 5.83 (4 to 7) | 6.83 (6 to 8) | 7.67 (6 to 10) | 6.00 (4 to 8) | 7.50 (5 to 9) | 8.00 (7 to 10) |
| The food held at dreamed tick 8, every disc | .309 | .401 | .512 | .352 | .486 | .534 |
| The food on its course: share of the true way gone | .934 | .953 | .968 | .928 | .980 | .978 |
| The food on its course: off its heading by, px a tick (rms) | .328 | .263 | .193 | .335 | .232 | .202 |
| The food at the first dreamed tick: behind, px | .040 | .039 | .027 | .063 | .001 | .004 |
| The poison held in most dreams for, ticks | 3.33 (3 to 4) | 5.33 (4 to 7) | 5.50 (5 to 7) | 6.17 (4 to 8) | 6.50 (5 to 9) | 6.83 (6 to 9) |
| One tick of the world not slowed ahead: skill against copy | .499 | .452 | .488 | .437 | .465 | .513 |
| Bright pixels of a frame at dreamed tick 1 (the world: 811) | 810 | 813 | 811 | 808 | 809 | 811 |

| Pairs of lives on the two exams of chosen sizes, over the six checkpoints from 190,000 to 240,000 ticks: the mean difference ± its standard error checkpoint by checkpoint | 8 frames: 2 ticks apart less every tick | 8 frames: 4 ticks apart less every tick | 16 frames: 2 ticks apart less every tick | 16 frames every tick less 8 frames 2 apart | every tick: 16 frames less 8 | every tick: 32 frames less 16 |
|---|---|---|---|---|---|---|
| The exam with every food disc 8.0 to 8.8 px: the food held in most dreams for, ticks | −0.67 ± 0.33 | −0.33 ± 0.42 | −4.50 ± 0.76 | 5.33 ± 0.61 | 4.67 ± 0.67 | −0.17 ± 0.31 |
| The exam with every food disc 8.0 to 8.8 px: the food held at dreamed tick 8 | −.029 ± .028 | .002 ± .029 | −.311 ± .050 | .410 ± .037 | .381 ± .041 | .019 ± .018 |
| The exam with every food disc 8.0 to 8.8 px: the food off its heading by, px a tick | −.013 ± .026 | .004 ± .030 | .191 ± .039 | −.182 ± .025 | −.195 ± .011 | .009 ± .010 |
| The exam with every food disc 9.3 to 11.0 px: the food held in most dreams for, ticks | 1.00 ± 0.26 | 0.17 ± 0.54 | −0.17 ± 0.40 | 0.83 ± 0.31 | 1.83 ± 0.48 | 0.33 ± 0.21 |
| The exam with every food disc 9.3 to 11.0 px: the food held at dreamed tick 8 | .092 ± .027 | .043 ± .055 | −.027 ± .048 | .112 ± .028 | .203 ± .041 | .021 ± .024 |
| The exam with every food disc 9.3 to 11.0 px: the food off its heading by, px a tick | −.065 ± .027 | .006 ± .049 | .039 ± .026 | −.070 ± .014 | −.136 ± .029 | .009 ± .008 |

- **On the exam of small discs** the two lives with 16 or more consecutive frames hold the food for 8.50 and 8.33 ticks and the other four for 3.17 to 4.00; 16 frames 2 ticks apart are 4.50 ticks behind 16 every tick (± 0.76). The four are behind by about a third of the way at the first dreamed tick (.45 to .59 px of 1.5; the two .19 and .16), go .56 to .69 of the true way against .90 and .92, and their next frame is no better than the last frame held still (skill −.28 to −.01 against .17 and .20).
- **On the exam of large discs the windows stand closer:** 5.83 ticks with 8 frames every tick, 6.83 and 6.00 with 8 frames 2 and 4 ticks apart, 7.67 and 7.50 with 16 frames every tick and 2 apart, 8.00 with 32. 16 frames 2 ticks apart are level with 16 every tick (−0.17 ± 0.40); 8 frames 2 apart are a tick ahead of 8 every tick (1.00 ± 0.26) and 0.83 behind 16 every tick (± 0.31); 8 frames 4 apart are level with 8 every tick (0.17 ± 0.54). No life is behind at the first dreamed tick (.00 to .06 px), every pace is .93 to .98, and the next frame is alike (.44 to .51).
- **Every life paints a small disc larger within the first dreamed tick** (663 to 755 bright pixels where the world has 605) and a large one as it is (808 to 813 where the world has 811). The two lives with 16 or more consecutive frames add the least (58 and 63 pixels), the 8 frames every tick 104, the lives with ticks between their frames 120 to 150. vm-00140 saw this CNN repaint a new disc toward the size of its own. That this is how the place is lost is a reading; no life tested it.
- **The poison is the same on both exams** (its radii were not changed): 3.50 and 3.33 ticks with the window of 8 ticks, 4.67 to 7.00 and 5.33 to 6.83 with the longer ones.
- The reader's own count of the same two exams, by a dream loop of its own that takes only the net's weights from the project, gave the same ticks in 11 of these 12 cells and 3.33 for 3.17 in the twelfth (`review/t5_table.txt`); its prediction was written before its run (`review/t5_prediction.txt`).
- A ruler holds the small discs for 11 ticks and the large for 8: the two exams are different draws of courses, so a life is set beside the other lives on the same exam, not beside itself on the other.

**The first dreamed tick, a rolled tick, and what the dream paints** (the whole working exam):

| The first dreamed tick (4 rolled ticks from a wholly real window), over the 12 checkpoints from 130,000 to 240,000 ticks (px; the exam) | the food: behind | the food: to the side (rms) | the poison: behind | the poison: to the side (rms) |
|---|---|---|---|---|
| CS4x: 8 frames over 8 ticks | .206 | .305 | .257 | .356 |
| CS4hx: 8 frames over 15 ticks | .301 | .320 | .202 | .322 |
| CS4Mx: 16 frames over 16 ticks | .101 | .216 | .134 | .263 |
| CS4wx: 8 frames over 29 ticks | .284 | .346 | .171 | .332 |
| CS4Mhx: 16 frames over 31 ticks | .218 | .311 | .177 | .292 |
| CS4Lx: 32 frames over 32 ticks | .071 | .229 | .119 | .255 |

| For every tick a dream rolls: the steady error of the first 8 dreamed ticks divided by the 4 world ticks in one (the mean of the 12 checkpoints from 130,000 to 240,000 ticks; px a rolled tick) | the food: behind | the food: to the side | the poison: behind | the poison: to the side |
|---|---|---|---|---|
| CS4x: 8 frames over 8 ticks | .072 | .093 | .116 | .075 |
| CS4hx: 8 frames over 15 ticks | .081 | .078 | .068 | .064 |
| CS4Mx: 16 frames over 16 ticks | .026 | .051 | .054 | .058 |
| CS4wx: 8 frames over 29 ticks | .075 | .090 | .054 | .060 |
| CS4Mhx: 16 frames over 31 ticks | .050 | .075 | .052 | .055 |
| CS4Lx: 32 frames over 32 ticks | .020 | .053 | .041 | .048 |
| CS not slowed (its six moments, both runs; a rolled tick is a tick of its world) | .124 | .250 | .146 | .186 |

| What the dream paints on the exam, over the 12 checkpoints from 130,000 to 240,000 ticks (a dreamed tick is 4 rolled ticks) | one tick of the world not slowed ahead: skill against copy | its error, grey levels a pixel (rms) | copying the last frame | bright pixels of a frame at dreamed tick 1 | at dreamed tick 8 | at dreamed tick 16 | the world's at tick 16 |
|---|---|---|---|---|---|---|---|
| CS4x: 8 frames over 8 ticks | .291 | 13.73 | 16.31 | 747 | 809 | 806 | 695 |
| CS4hx: 8 frames over 15 ticks | .188 | 14.70 | 16.31 | 767 | 809 | 805 | 695 |
| CS4Mx: 16 frames over 16 ticks | .392 | 12.72 | 16.31 | 724 | 803 | 797 | 695 |
| CS4wx: 8 frames over 29 ticks | .170 | 14.86 | 16.31 | 766 | 808 | 802 | 695 |
| CS4Mhx: 16 frames over 31 ticks | .259 | 14.04 | 16.31 | 750 | 798 | 789 | 695 |
| CS4Lx: 32 frames over 32 ticks | .416 | 12.46 | 16.31 | 724 | 802 | 801 | 695 |

- At the first dreamed tick (4 rolled ticks from a wholly real window) the food is .21 px behind with 8 frames every tick, .30 and .28 with 8 frames 2 and 4 ticks apart, .22 with 16 frames 2 apart, and .10 and .07 with 16 and 32 frames every tick (the food's way in those ticks is 1.5 px).
- For every rolled tick the three windows of 8 frames lose about the same (the food .072 to .081 px behind, .078 to .093 to the side); the 16 and 32 frames every tick lose about a third of that along the course (.026 and .020) and a little over half to the side (.051 and .053).
- At the first dreamed tick the lives have painted more onto the exam's discs than the world has (695 bright pixels): 724 and 724 with 16 and 32 frames every tick, 747 with 8, and 750 to 767 with ticks between the frames.
- **On the exam the next frame of the lives with ticks between their frames gets worse through the second half of the life** (.300, .221 and .155 by quarters from 70,000 ticks on with 8 frames 2 ticks apart; .284, .195 and .144 with 4 ticks apart; .312, .293 and .225 with 16 frames 2 ticks apart), where the lives with a frame every tick keep theirs (.336, .297 and .286; .395, .400 and .385; .413, .425 and .408). While they live, on their own world, their next tick keeps getting better (4.56 and 4.39 grey levels a pixel in the last quarter with 8 and 16 frames 2 ticks apart, against 4.81 and 4.32 with a frame every tick; 5.17 with 4 ticks apart).

| By quarters of the life: one tick of the world not slowed ahead: skill against copy (the mean of six checkpoints, the least to the most; the exam) | 10,000 to 60,000 ticks | 70,000 to 120,000 ticks | 130,000 to 180,000 ticks | 190,000 to 240,000 ticks |
|---|---|---|---|---|
| CS4x: 8 frames over 8 ticks | .209 (−.003 to .307) | .336 (.272 to .375) | .297 (.236 to .336) | .286 (.240 to .314) |
| CS4hx: 8 frames over 15 ticks | .220 (−.007 to .334) | .300 (.160 to .368) | .221 (.176 to .270) | .155 (.125 to .204) |
| CS4Mx: 16 frames over 16 ticks | .260 (.012 to .402) | .395 (.302 to .448) | .400 (.365 to .422) | .385 (.316 to .418) |
| CS4wx: 8 frames over 29 ticks | .217 (.091 to .337) | .284 (.232 to .333) | .195 (.161 to .243) | .144 (.107 to .199) |
| CS4Mhx: 16 frames over 31 ticks | .232 (.084 to .349) | .312 (.247 to .367) | .293 (.271 to .340) | .225 (.186 to .273) |
| CS4Lx: 32 frames over 32 ticks | .268 (.022 to .442) | .413 (.364 to .464) | .425 (.412 to .443) | .408 (.369 to .436) |

| The lives' own next tick while they live: the picture of the next tick of their own world, grey levels a pixel (rms), by quarters of the life | ticks 1 to 60,000 | 60,001 to 120,000 | 120,001 to 180,000 | 180,001 to 240,000 | copying the last frame (the last quarter) |
|---|---|---|---|---|---|
| CS4x: 8 frames over 8 ticks | 5.82 | 5.08 | 4.92 | 4.81 | 8.75 |
| CS4hx: 8 frames over 15 ticks | 5.71 | 4.87 | 4.67 | 4.56 | 8.75 |
| CS4Mx: 16 frames over 16 ticks | 5.65 | 4.63 | 4.43 | 4.32 | 8.75 |
| CS4wx: 8 frames over 29 ticks | 6.31 | 5.55 | 5.30 | 5.17 | 8.75 |
| CS4Mhx: 16 frames over 31 ticks | 5.86 | 4.73 | 4.51 | 4.39 | 8.75 |
| CS4Lx: 32 frames over 32 ticks | 5.65 | 4.58 | 4.35 | 4.21 | 8.75 |

**The lives' own world** (after their last tick; the same world for all six: 64 starts, 45 food discs on their course through dreamed tick 8, both of 9 px or more), dreamed by the six checkpoints from 190,000 to 240,000 ticks:

| The lives' own world (64 starts of the world after the lives' last tick, the same for all six) and the exam, dreamed by the six checkpoints from 190,000 to 240,000 ticks: the mean (the least to the most) | CS4x: 8 frames over 8 ticks | CS4hx: 8 frames over 15 ticks | CS4Mx: 16 frames over 16 ticks | CS4wx: 8 frames over 29 ticks | CS4Mhx: 16 frames over 31 ticks | CS4Lx: 32 frames over 32 ticks |
|---|---|---|---|---|---|---|
| The food held in most dreams for, ticks: own discs | 5.7 (4 to 7) | 7.0 (6 to 9) | 7.5 (6 to 9) | 6.0 (4 to 8) | 7.2 (5 to 9) | 7.5 (6 to 10) |
| The food held at dreamed tick 8, every disc: own discs | .299 (.148 to .398) | .426 (.289 to .562) | .462 (.305 to .586) | .342 (.133 to .531) | .444 (.164 to .562) | .492 (.367 to .719) |
| The food on its course: off its heading by, px a tick (rms): own discs | .346 (.267 to .447) | .233 (.174 to .296) | .196 (.142 to .260) | .336 (.256 to .522) | .233 (.155 to .418) | .196 (.120 to .275) |
| The poison held in most dreams for, ticks: own discs | 4.0 (3 to 5) | 6.5 (5 to 8) | 6.5 (5 to 9) | 7.0 (5 to 9) | 6.8 (5 to 8) | 7.7 (6 to 10) |
| The poison held at dreamed tick 8, every disc: own discs | .151 (.109 to .188) | .385 (.234 to .547) | .391 (.242 to .633) | .421 (.227 to .648) | .435 (.219 to .602) | .507 (.406 to .734) |
| The poison on its course: off its heading by, px a tick (rms): own discs | .344 (.266 to .451) | .252 (.165 to .351) | .244 (.150 to .351) | .235 (.177 to .289) | .235 (.186 to .282) | .206 (.175 to .237) |
| One tick of the world not slowed ahead: skill against copy: own discs | .786 (.751 to .801) | .816 (.796 to .839) | .833 (.822 to .854) | .761 (.727 to .782) | .828 (.797 to .853) | .844 (.830 to .867) |

- The order on the lives' own discs is that of the exam's discs of 9 px or more: the food held for 5.7 ticks with 8 frames every tick, 7.0 and 6.0 with 8 frames 2 and 4 ticks apart, 7.2 with 16 frames 2 apart, 7.5 and 7.5 with 16 and 32 frames every tick.
- **The ticks of this set do not stand beside the exam's:** a ruler through the last two frames holds the own world's food for 6 ticks and the exam's for 10 (its discs turn sooner), which is why the best lives hold fewer ticks here than on the exam.

### 7. The shared drift

vm-00142 found that at a checkpoint all dreamed discs of a kind are off the same way. The same count on the six lives:

| The drift that the dreamed food discs share, over the 12 checkpoints from 130,000 to 240,000 ticks (counts on the scored files; px a dreamed tick) | the drift's size, the mean | the least to the most | off the heading (rms over the checkpoints) | the same with the drift taken off | the drift's share of the squared heading error | the correlation of the drift's size with the ticks the food is held |
|---|---|---|---|---|---|---|
| CS4x: 8 frames over 8 ticks | .243 | .084 to .430 | .376 | .287 | 0.42 | −0.81 |
| CS4hx: 8 frames over 15 ticks | .189 | .065 to .303 | .313 | .264 | 0.29 | −0.57 |
| CS4Mx: 16 frames over 16 ticks | .107 | .020 to .222 | .209 | .170 | 0.34 | −0.89 |
| CS4wx: 8 frames over 29 ticks | .233 | .106 to .451 | .369 | .284 | 0.41 | −0.89 |
| CS4Mhx: 16 frames over 31 ticks | .191 | .095 to .384 | .306 | .246 | 0.35 | −0.85 |
| CS4Lx: 32 frames over 32 ticks | .108 | .012 to .183 | .214 | .178 | 0.31 | −0.78 |
| CS not slowed (its six moments, both runs) | .137 | .041 to .247 | .255 | .205 | 0.35 | −0.95 |

| The drift that the dreamed poison discs share, over the 12 checkpoints from 130,000 to 240,000 ticks (counts on the scored files; px a dreamed tick) | the drift's size, the mean | the least to the most | off the heading (rms over the checkpoints) | the same with the drift taken off | the drift's share of the squared heading error | the correlation of the drift's size with the ticks the poison is held |
|---|---|---|---|---|---|---|
| CS4x: 8 frames over 8 ticks | .219 | .033 to .506 | .305 | .238 | 0.39 | −0.83 |
| CS4hx: 8 frames over 15 ticks | .166 | .024 to .347 | .259 | .209 | 0.35 | −0.85 |
| CS4Mx: 16 frames over 16 ticks | .151 | .047 to .295 | .235 | .181 | 0.41 | −0.90 |
| CS4wx: 8 frames over 29 ticks | .162 | .030 to .274 | .242 | .194 | 0.36 | −0.83 |
| CS4Mhx: 16 frames over 31 ticks | .129 | .012 to .256 | .224 | .187 | 0.30 | −0.68 |
| CS4Lx: 32 frames over 32 ticks | .099 | .020 to .199 | .195 | .167 | 0.26 | −0.46 |
| CS not slowed (its six moments, both runs) | .097 | .023 to .227 | .190 | .164 | 0.26 | −0.79 |

| The food's shared drift in two lives at the same checkpoint: the mean cosine between the two vectors over the 12 checkpoints from 130,000 to 240,000 ticks | CS4x | CS4hx | CS4Mx | CS4wx | CS4Mhx | CS4Lx |
|---|---|---|---|---|---|---|
| CS4x: 8 frames over 8 ticks |  | 0.62 | 0.61 | 0.43 | 0.65 | 0.64 |
| CS4hx: 8 frames over 15 ticks | 0.62 |  | 0.71 | 0.65 | 0.69 | 0.54 |
| CS4Mx: 16 frames over 16 ticks | 0.61 | 0.71 |  | 0.68 | 0.72 | 0.70 |
| CS4wx: 8 frames over 29 ticks | 0.43 | 0.65 | 0.68 |  | 0.73 | 0.59 |
| CS4Mhx: 16 frames over 31 ticks | 0.65 | 0.69 | 0.72 | 0.73 |  | 0.45 |
| CS4Lx: 32 frames over 32 ticks | 0.64 | 0.54 | 0.70 | 0.59 | 0.45 |  |

- The drift is there in every life, and it is about a third of the squared heading error in every one (.29 to .42 for the food). It is half the size in the two lives that dream the food well (.107 and .108 px a dreamed tick against .189 to .243).
- **With the drift taken off, the order of the lives stays:** the food is off its heading by .170 and .178 px a tick with 16 and 32 frames every tick and by .246 to .287 in the other four.
- Two lives have a like drift at the same checkpoint (mean cosines of .43 to .73 between the food's vectors), whatever their windows. That is less alike than vm-00142's runs of one life (.80 to 1.00).

### 8. The lives themselves

| The lives themselves | parameters | frames in the window | ticks between two frames | ticks the window spans | minutes for 240,000 ticks (four lives together on the RTX 4090) | ticks a second | the picture of the next tick over the last quarter of the life, grey levels a pixel (rms) | copying the last frame |
|---|---|---|---|---|---|---|---|---|
| CS4x: 8 frames over 8 ticks | 964,896 | 8 | 1 | 8 | 77 | 52.3 | 4.81 | 8.75 |
| CS4hx: 8 frames over 15 ticks | 964,896 | 8 | 2 | 15 | 77 | 51.9 | 4.56 | 8.75 |
| CS4Mx: 16 frames over 16 ticks | 967,200 | 16 | 1 | 16 | 77 | 52.2 | 4.32 | 8.75 |
| CS4wx: 8 frames over 29 ticks | 964,896 | 8 | 4 | 29 | 77 | 51.8 | 5.17 | 8.75 |
| CS4Mhx: 16 frames over 31 ticks | 967,200 | 16 | 2 | 31 | 77 | 51.7 | 4.39 | 8.75 |
| CS4Lx: 32 frames over 32 ticks | 971,808 | 32 | 1 | 32 | 76 | 52.4 | 4.21 | 8.75 |

Every life took 76 or 77 minutes: in this CNN a window costs nothing, and the window's frames enter only its first layer (6,912 parameters more with 32 frames than with 8). What a window costs in the transformer was not measured here; vm-00141 timed a window of 32 ticks at 9.4 times a window of 8.

The four new lives at every checkpoint:

| CS4hx by its ticks: the food (the exam) | held in most dreams for, ticks | held at dreamed tick 8 | share of the true way gone | off its heading by, px a tick | heading off by, degrees |
|---|---|---|---|---|---|
| 10,000 | 1 | .068 | .693 | .902 | 45.8 |
| 20,000 | 2 | .027 | .323 | .498 | 59.5 |
| 30,000 | 2 | .082 | .486 | .670 | 58.5 |
| 40,000 | 5 | .260 | .746 | .429 | 27.5 |
| 50,000 | 4 | .223 | .813 | .419 | 23.0 |
| 60,000 | 4 | .244 | .767 | .420 | 25.4 |
| 70,000 | 5 | .283 | .813 | .391 | 22.5 |
| 80,000 | 6 | .359 | .849 | .272 | 15.1 |
| 90,000 | 7 | .408 | .897 | .299 | 17.2 |
| 100,000 | 7 | .461 | .855 | .237 | 13.4 |
| 110,000 | 3 | .137 | .655 | .540 | 39.1 |
| 120,000 | 6 | .344 | .858 | .310 | 16.4 |
| 130,000 | 6 | .352 | .819 | .298 | 17.7 |
| 140,000 | 6 | .334 | .797 | .355 | 24.8 |
| 150,000 | 7 | .436 | .803 | .262 | 17.1 |
| 160,000 | 6 | .398 | .792 | .261 | 17.4 |
| 170,000 | 6 | .438 | .792 | .263 | 18.1 |
| 180,000 | 5 | .289 | .730 | .309 | 22.8 |
| 190,000 | 5 | .283 | .821 | .349 | 19.2 |
| 200,000 | 5 | .377 | .815 | .322 | 23.0 |
| 210,000 | 5 | .330 | .779 | .346 | 23.1 |
| 220,000 | 4 | .207 | .682 | .299 | 21.0 |
| 230,000 | 5 | .250 | .726 | .366 | 27.5 |
| 240,000 | 6 | .416 | .843 | .299 | 16.9 |

| CS4hx by its ticks: the poison (the exam) | held in most dreams for, ticks | held at dreamed tick 8 | share of the true way gone | off its heading by, px a tick | heading off by, degrees |
|---|---|---|---|---|---|
| 10,000 | 2 | .061 | .377 | .446 | 86.0 |
| 20,000 | 3 | .018 | .150 | .097 | 66.3 |
| 30,000 | 4 | .090 | .389 | .249 | 57.5 |
| 40,000 | 4 | .100 | .310 | .198 | 54.0 |
| 50,000 | 4 | .066 | .310 | .158 | 46.1 |
| 60,000 | 6 | .352 | .777 | .270 | 32.3 |
| 70,000 | 4 | .109 | .381 | .239 | 56.3 |
| 80,000 | 5 | .275 | .646 | .238 | 34.5 |
| 90,000 | 5 | .256 | .579 | .221 | 33.0 |
| 100,000 | 5 | .246 | .551 | .178 | 31.0 |
| 110,000 | 4 | .107 | .376 | .202 | 56.4 |
| 120,000 | 5 | .225 | .531 | .303 | 50.0 |
| 130,000 | 5 | .211 | .595 | .271 | 40.5 |
| 140,000 | 6 | .391 | .723 | .259 | 30.7 |
| 150,000 | 5 | .297 | .637 | .258 | 35.7 |
| 160,000 | 6 | .344 | .735 | .254 | 29.3 |
| 170,000 | 6 | .344 | .619 | .201 | 30.8 |
| 180,000 | 6 | .377 | .701 | .229 | 27.5 |
| 190,000 | 5 | .291 | .542 | .212 | 44.2 |
| 200,000 | 6 | .354 | .622 | .231 | 39.3 |
| 210,000 | 5 | .244 | .619 | .353 | 48.9 |
| 220,000 | 4 | .195 | .539 | .323 | 52.3 |
| 230,000 | 5 | .281 | .564 | .239 | 43.9 |
| 240,000 | 7 | .463 | .732 | .231 | 31.0 |

| CS4Mx by its ticks: the food (the exam) | held in most dreams for, ticks | held at dreamed tick 8 | share of the true way gone | off its heading by, px a tick | heading off by, degrees |
|---|---|---|---|---|---|
| 10,000 | 1 | .070 | .582 | .809 | 51.8 |
| 20,000 | 1 | .018 | .307 | .493 | 62.7 |
| 30,000 | 2 | .072 | .558 | .616 | 41.4 |
| 40,000 | 4 | .178 | .732 | .405 | 23.1 |
| 50,000 | 6 | .359 | .880 | .334 | 16.0 |
| 60,000 | 6 | .338 | .864 | .339 | 16.4 |
| 70,000 | 4 | .270 | .776 | .412 | 22.2 |
| 80,000 | 5 | .205 | .802 | .355 | 17.1 |
| 90,000 | 8 | .506 | .961 | .228 | 9.4 |
| 100,000 | 9 | .605 | .926 | .195 | 8.7 |
| 110,000 | 5 | .256 | .859 | .457 | 23.6 |
| 120,000 | 5 | .256 | .917 | .400 | 16.5 |
| 130,000 | 8 | .602 | .945 | .188 | 7.7 |
| 140,000 | 9 | .594 | .959 | .183 | 7.7 |
| 150,000 | 9 | .629 | .943 | .182 | 8.0 |
| 160,000 | 6 | .318 | .849 | .314 | 15.3 |
| 170,000 | 9 | .600 | .935 | .190 | 8.1 |
| 180,000 | 10 | .637 | .927 | .148 | 6.5 |
| 190,000 | 7 | .480 | .929 | .224 | 9.4 |
| 200,000 | 8 | .568 | .928 | .211 | 10.3 |
| 210,000 | 8 | .578 | .946 | .196 | 8.2 |
| 220,000 | 8 | .506 | .918 | .208 | 9.0 |
| 230,000 | 7 | .408 | .932 | .263 | 11.6 |
| 240,000 | 10 | .729 | .963 | .142 | 6.3 |

| CS4Mx by its ticks: the poison (the exam) | held in most dreams for, ticks | held at dreamed tick 8 | share of the true way gone | off its heading by, px a tick | heading off by, degrees |
|---|---|---|---|---|---|
| 10,000 | 2 | .074 | .398 | .417 | 83.2 |
| 20,000 | 3 | .039 | .248 | .132 | 62.3 |
| 30,000 | 4 | .152 | .350 | .180 | 49.8 |
| 40,000 | 4 | .088 | .361 | .197 | 52.3 |
| 50,000 | 4 | .047 | .316 | .117 | 37.9 |
| 60,000 | 6 | .350 | .720 | .250 | 27.2 |
| 70,000 | 5 | .170 | .517 | .214 | 35.2 |
| 80,000 | 5 | .273 | .626 | .185 | 28.7 |
| 90,000 | 7 | .420 | .752 | .221 | 23.5 |
| 100,000 | 5 | .232 | .543 | .183 | 30.0 |
| 110,000 | 5 | .178 | .551 | .214 | 32.5 |
| 120,000 | 7 | .424 | .720 | .194 | 30.7 |
| 130,000 | 5 | .266 | .676 | .245 | 30.8 |
| 140,000 | 7 | .477 | .806 | .206 | 20.3 |
| 150,000 | 6 | .328 | .684 | .227 | 26.7 |
| 160,000 | 7 | .465 | .761 | .186 | 22.0 |
| 170,000 | 7 | .438 | .741 | .196 | 24.2 |
| 180,000 | 7 | .461 | .776 | .189 | 22.2 |
| 190,000 | 6 | .316 | .654 | .203 | 31.0 |
| 200,000 | 6 | .350 | .659 | .168 | 24.0 |
| 210,000 | 5 | .287 | .760 | .328 | 33.2 |
| 220,000 | 5 | .244 | .635 | .300 | 42.6 |
| 230,000 | 5 | .230 | .603 | .282 | 42.3 |
| 240,000 | 7 | .428 | .773 | .235 | 24.1 |

| CS4wx by its ticks: the food (the exam) | held in most dreams for, ticks | held at dreamed tick 8 | share of the true way gone | off its heading by, px a tick | heading off by, degrees |
|---|---|---|---|---|---|
| 10,000 | 1 | .059 | .741 | .864 | 42.2 |
| 20,000 | 2 | .033 | .341 | .660 | 69.2 |
| 30,000 | 2 | .057 | .532 | .808 | 61.9 |
| 40,000 | 3 | .176 | .623 | .503 | 35.0 |
| 50,000 | 3 | .131 | .682 | .550 | 36.6 |
| 60,000 | 5 | .262 | .834 | .424 | 21.5 |
| 70,000 | 4 | .152 | .754 | .566 | 29.4 |
| 80,000 | 6 | .361 | .858 | .336 | 16.8 |
| 90,000 | 6 | .387 | .932 | .319 | 14.8 |
| 100,000 | 5 | .279 | .848 | .410 | 20.2 |
| 110,000 | 5 | .227 | .810 | .476 | 26.2 |
| 120,000 | 4 | .176 | .798 | .545 | 27.0 |
| 130,000 | 5 | .270 | .866 | .448 | 25.4 |
| 140,000 | 6 | .350 | .836 | .320 | 21.0 |
| 150,000 | 6 | .395 | .836 | .298 | 17.1 |
| 160,000 | 4 | .193 | .760 | .442 | 26.6 |
| 170,000 | 6 | .354 | .850 | .322 | 18.3 |
| 180,000 | 6 | .336 | .772 | .298 | 19.9 |
| 190,000 | 4 | .234 | .795 | .434 | 29.0 |
| 200,000 | 5 | .350 | .754 | .344 | 27.0 |
| 210,000 | 6 | .363 | .831 | .295 | 15.6 |
| 220,000 | 5 | .275 | .760 | .300 | 18.0 |
| 230,000 | 4 | .135 | .735 | .529 | 37.4 |
| 240,000 | 6 | .379 | .798 | .303 | 19.8 |

| CS4wx by its ticks: the poison (the exam) | held in most dreams for, ticks | held at dreamed tick 8 | share of the true way gone | off its heading by, px a tick | heading off by, degrees |
|---|---|---|---|---|---|
| 10,000 | 2 | .084 | .274 | .405 | 92.7 |
| 20,000 | 3 | .016 | .182 | .214 | 77.3 |
| 30,000 | 4 | .119 | .376 | .231 | 57.1 |
| 40,000 | 4 | .062 | .269 | .160 | 50.6 |
| 50,000 | 4 | .131 | .450 | .194 | 38.7 |
| 60,000 | 6 | .363 | .716 | .264 | 34.7 |
| 70,000 | 4 | .076 | .398 | .161 | 43.1 |
| 80,000 | 5 | .287 | .633 | .205 | 33.1 |
| 90,000 | 6 | .363 | .682 | .202 | 27.7 |
| 100,000 | 6 | .320 | .698 | .205 | 24.4 |
| 110,000 | 4 | .193 | .497 | .221 | 43.3 |
| 120,000 | 7 | .410 | .671 | .224 | 36.4 |
| 130,000 | 5 | .318 | .688 | .257 | 37.7 |
| 140,000 | 8 | .529 | .829 | .220 | 22.9 |
| 150,000 | 6 | .354 | .702 | .242 | 28.7 |
| 160,000 | 6 | .354 | .729 | .224 | 31.1 |
| 170,000 | 6 | .340 | .670 | .269 | 43.5 |
| 180,000 | 8 | .508 | .778 | .198 | 26.0 |
| 190,000 | 7 | .396 | .721 | .232 | 32.8 |
| 200,000 | 6 | .338 | .642 | .203 | 35.4 |
| 210,000 | 6 | .334 | .733 | .275 | 32.1 |
| 220,000 | 5 | .299 | .685 | .267 | 38.2 |
| 230,000 | 5 | .207 | .525 | .283 | 53.6 |
| 240,000 | 8 | .527 | .812 | .214 | 23.8 |

| CS4Mhx by its ticks: the food (the exam) | held in most dreams for, ticks | held at dreamed tick 8 | share of the true way gone | off its heading by, px a tick | heading off by, degrees |
|---|---|---|---|---|---|
| 10,000 | 1 | .084 | .726 | .870 | 44.7 |
| 20,000 | 2 | .051 | .365 | .467 | 52.0 |
| 30,000 | 2 | .051 | .507 | .701 | 51.9 |
| 40,000 | 3 | .113 | .586 | .553 | 41.0 |
| 50,000 | 5 | .236 | .854 | .400 | 18.5 |
| 60,000 | 5 | .295 | .839 | .424 | 23.5 |
| 70,000 | 5 | .273 | .864 | .429 | 20.6 |
| 80,000 | 6 | .326 | .871 | .300 | 13.8 |
| 90,000 | 7 | .447 | .921 | .289 | 14.0 |
| 100,000 | 7 | .451 | .873 | .250 | 13.8 |
| 110,000 | 5 | .293 | .792 | .338 | 20.6 |
| 120,000 | 6 | .299 | .876 | .358 | 17.4 |
| 130,000 | 5 | .262 | .820 | .359 | 23.3 |
| 140,000 | 6 | .389 | .920 | .303 | 14.1 |
| 150,000 | 8 | .551 | .899 | .249 | 13.0 |
| 160,000 | 8 | .506 | .900 | .237 | 12.2 |
| 170,000 | 8 | .512 | .908 | .257 | 14.0 |
| 180,000 | 6 | .381 | .814 | .285 | 21.2 |
| 190,000 | 7 | .471 | .927 | .266 | 12.3 |
| 200,000 | 6 | .420 | .908 | .302 | 16.7 |
| 210,000 | 8 | .566 | .901 | .244 | 14.8 |
| 220,000 | 6 | .357 | .774 | .286 | 20.0 |
| 230,000 | 4 | .156 | .778 | .464 | 26.9 |
| 240,000 | 7 | .453 | .857 | .350 | 25.7 |

| CS4Mhx by its ticks: the poison (the exam) | held in most dreams for, ticks | held at dreamed tick 8 | share of the true way gone | off its heading by, px a tick | heading off by, degrees |
|---|---|---|---|---|---|
| 10,000 | 2 | .066 | .383 | .400 | 84.2 |
| 20,000 | 3 | .047 | .246 | .211 | 81.2 |
| 30,000 | 4 | .154 | .399 | .238 | 58.9 |
| 40,000 | 4 | .109 | .430 | .208 | 40.5 |
| 50,000 | 4 | .145 | .388 | .159 | 39.7 |
| 60,000 | 5 | .330 | .736 | .294 | 35.3 |
| 70,000 | 5 | .215 | .550 | .199 | 37.4 |
| 80,000 | 6 | .289 | .676 | .204 | 31.1 |
| 90,000 | 6 | .367 | .699 | .199 | 24.4 |
| 100,000 | 5 | .275 | .629 | .201 | 28.4 |
| 110,000 | 5 | .170 | .512 | .199 | 42.5 |
| 120,000 | 6 | .299 | .618 | .228 | 38.1 |
| 130,000 | 6 | .324 | .702 | .223 | 33.1 |
| 140,000 | 6 | .365 | .701 | .224 | 31.8 |
| 150,000 | 7 | .461 | .763 | .197 | 24.2 |
| 160,000 | 7 | .438 | .734 | .192 | 27.7 |
| 170,000 | 7 | .453 | .725 | .196 | 26.2 |
| 180,000 | 7 | .498 | .789 | .196 | 21.6 |
| 190,000 | 7 | .438 | .682 | .187 | 33.0 |
| 200,000 | 6 | .367 | .653 | .197 | 35.8 |
| 210,000 | 6 | .346 | .768 | .285 | 29.3 |
| 220,000 | 6 | .320 | .723 | .258 | 32.5 |
| 230,000 | 5 | .260 | .635 | .277 | 40.7 |
| 240,000 | 8 | .506 | .792 | .228 | 28.2 |

## Against the readings set before any life

| By the readings set before any life (the means of the 12 checkpoints from 130,000 to 240,000 ticks; the exam) | the food held for, ticks (as good: 7.5 or more; no better than 8 ticks: 6.1 or fewer) | the food off its heading by, px a tick (as good: .256 or less; no better: .326 or more) | the food's reading | the poison held for, ticks (as good: 6.5 or more; no better: 4.5 or fewer) | the poison's reading | still rising (the last six checkpoints better than the six before by more than two standard errors, the food) | the food's ticks: the last six less the six before ± the standard error | the food's heading: the last six less the six before ± the standard error |
|---|---|---|---|---|---|---|---|---|
| CS4x: 8 frames over 8 ticks | 5.25 | .370 | no better than the window of 8 | 3.67 | no better than the window of 8 | no | −0.50 ± 0.62 | .029 ± .042 |
| CS4hx: 8 frames over 15 ticks | 5.50 | .311 | between | 5.50 | between | no | −1.00 ± 0.37 | .039 ± .019 |
| CS4Mx: 16 frames over 16 ticks | 8.25 | .204 | as good as the window of 32 | 6.08 | between | no | −0.50 ± 0.72 | .006 ± .028 |
| CS4wx: 8 frames over 29 ticks | 5.25 | .361 | no better than the window of 8 | 6.33 | between | no | −0.50 ± 0.50 | .013 ± .048 |
| CS4Mhx: 16 frames over 31 ticks | 6.58 | .300 | between | 6.50 | as good as the window of 32 | no | −0.50 ± 0.78 | .037 ± .037 |
| CS4Lx: 32 frames over 32 ticks | 8.33 | .212 | as good as the window of 32 | 7.33 | as good as the window of 32 | no | −0.33 ± 0.59 | .016 ± .018 |

- **16 frames over 16 ticks (the owner's word): as good as the window of 32 for the food** (8.25 ticks, .204 px a tick; the lines were 7.5 or more and .256 or less). The poison: between (6.08 ticks; as good from 6.5).
- **8 frames over 29 ticks (the owner's word): no better than the window of 8 for the food** (5.25 ticks, .361 px a tick; the lines were 6.1 or fewer and .326 or more). The poison: between, a little under the line (6.33 ticks).
- **8 frames over 15 ticks (mine): between for the food,** by its heading alone (.311 px a tick; its 5.50 ticks are no better than the window of 8). The poison: between (5.50).
- **16 frames over 31 ticks (mine): between for the food** (6.58 ticks, .300 px a tick). The poison: as good as the window of 32, on the line (6.50).
- **Still rising:** no life.
- **"The span counts"** (both windows of about 30 ticks with fewer frames as good as the window of 32 for the food, and the two of about 16 ticks alike): **no.** Neither window of about 30 ticks is as good, and the two of about 16 ticks are 2.75 ticks apart.
- **"The frames count"** (at about 30 ticks 8 frames behind 16 behind 32, by more than two standard errors each step in the food's ticks or heading): **yes by the letter** (1.33 ± 0.38 and 1.75 ± 0.35 ticks; ± 0.45 and ± 0.47 taking the lives as independent), **and it is not the whole of it:** the same 16 frames with a frame every tick are as good as 32, so the number of frames does not say it either. The plan had no reading for that; it is told as it is (section 3).
- The poison was to be read by itself, and the plan set no reading of span against frames for it: the window of 8 ticks is far behind every longer one, and among the longer ones the two are not told apart (section 3).
- These readings are on the whole exam, as set. By the size of the disc (section 6, added after the independent reading) the food reads otherwise on each part: on the discs of 9 px or more the 8 frames 2 ticks apart are well ahead of the 8 frames every tick.

## My expectations (written in the task plan before any life)

- **"The span counts for more than the frames ... I expect the lives to order by their span":** wrong for the food, which orders 5.25, 5.50, 8.25, 5.25, 6.58, 8.33 by the span. The poison's means do order by the span (3.67, 5.50, 6.08, 6.33, 6.50, 7.33), but the four in the middle are 0.2 to 0.6 ticks apart, which decides nothing.
- **8 frames over 29 ticks, "the food held for 7.5 ticks (6.5 to 8.5), off its heading by .23 to .29 px a tick":** wrong (5.25 ticks, .361). **"The poison for 6.5 to 7.5 ticks":** 6.33, a little under. **"As good as the window of 32: one chance in two":** it is no better than the window of 8. **"At 60,000 ticks it holds the food for 4 ticks (3 to 5)":** 5.
- **16 frames over 31 ticks, "as good as the window of 32, two chances in three":** wrong for the food (between).
- **16 frames over 16 ticks, "between: the food held for 6.5 to 7.5 ticks, off its heading by .26 to .31 px a tick; the poison for 5 to 6 ticks; as good as the window of 32: one chance in four":** wrong for the food, which is as good as the window of 32 (8.25 ticks, .204). The poison: 6.08.
- **8 frames over 15 ticks, "as the 16 frames over 16 ticks or a little behind (the food 6 to 7 ticks)":** wrong (5.50 ticks, 2.75 behind).
- My reason was that a disc's velocity is read over the window's span, so that 8 places over 29 ticks fix it nearly as well as 32 places over 32. For the food the lives say otherwise on the exam as a whole. On the discs of about the lives' own sizes it is partly so (8 frames over 15 ticks are 1.7 ticks ahead of 8 over 8); on smaller discs it fails (section 6). I was wrong about this CNN in vm-00142 too.

## What it says

- **Slowed 4 times, a window of 16 consecutive ticks dreams the exam's food as the window of 32 does,** to about a tick: no difference is seen in the ticks held, the share held or the heading (0.08 ticks ± 0.26 by the checkpoints, ± 0.45 taking the lives as independent), and the finer numbers lean a little to the window of 32 (the pace −.015 ± .006, the next frame −.024 ± .006, the first dreamed tick .030 px further behind). The poison is held about a tick shorter (1.25 ± 0.25, or ± 0.46).
- **Showing the same world time in fewer frames does not do it on this exam.** 8 frames hold the food for 5.2 to 5.5 ticks whether they span 8, 15 or 29 ticks, and 16 frames over 31 ticks hold it for 6.6 where 16 frames over 16 hold it for 8.25.
- **What the windows with fewer than 16 consecutive frames lose, they lose on food discs smaller than the life's own two.** On those they hold the food for 3.7 to 5.6 ticks and are still getting worse at the end of the life; the two lives with 16 or more consecutive frames hold a disc as long whatever its size. On discs of about the lives' own sizes a longer span does help a window of 8 frames (1.7 ticks with 2 ticks apart, 0.75 with 4), without reaching the window of 16, and 16 frames 2 ticks apart are within about a tick of 16 every tick. Two exams of chosen sizes on another seed say the same (section 6).
- **Why consecutive frames matter for a disc of another size is not known.** A count goes with it and explains nothing: within the first dreamed tick the lives with fewer consecutive frames paint more onto a small disc than the others do (section 6). The life not slowed, with 8 frames, holds small discs as long as large ones; it differs from these lives in more than one thing (what it is asked for, a quarter of the updates, another exam), so that comparison names no cause either.
- **"Smaller" may be "of a size the life has not seen".** This seed's own food discs are both large (9.5 and 10.9 px of 8 to 11), and no exam disc is larger than they are. A life whose own discs are small, or a world whose discs change, would tell the two apart. Until then the finding is about this life's discs as much as about the windows.
- **For the poison a longer window helps however it is made.** Every window longer than 8 ticks holds it for 1.8 to 3.7 ticks longer than the window of 8, the 8 frames over 29 ticks among them (6.33 against 3.67); what more frames add over what more span adds is not told apart.
- **What a window costs was the question.** In the CNN it costs nothing. In the transformer a window of 16 ticks is twice the tokens of a window of 8 and a window of 32 four times: a life not slowed ran 2.6 times slower with 16 than with 8 (vm-00139), a life slowed 4 times 9.4 times slower with 32 (vm-00141). The first sign of how the need grows with the slowing: slowed 4 times, the window that does as well as 32 ticks is at most twice the window of the world not slowed. That is one slowing, one seed, one net and one exam.
- **The ticks held part late.** From 70,000 to 120,000 ticks the six lives hold the food for 5.0 to 6.3 ticks; the heading of the two best is the better from the first quarter on (.499 and .475 px a tick against .556 to .635, then .341 and .331 against .342 to .442).

## Next, for the owner's word

Nothing is started.

1. **What the universal model takes from it** (my recommendation): the transformer on patches in the world slowed 4 times with a window of 16 ticks, a frame every tick. No new code (`model.ctx = 16`). vm-00141's life with a window of 32 held the food for 4 ticks against 2 at 60,000 ticks and was still young. A life as long as these (240,000 ticks) would take a little over 3 hours alone on the RTX 4090 at the speed of vm-00139's lives with that window (21 ticks a second), more beside other lives; scored every 20,000 ticks. It says whether the transformer's dream mends as the CNN's did, at half the cost of the window of 32.
2. **Small or unseen?** (cheap, in the CNN: 77 minutes for four lives, no new code) The same windows on a seed whose own food discs are small, or in a world with more food discs of many sizes (`env.foods`). It says whether the cheap windows fail on small discs or on sizes the life has not seen; if the second, a spread window may do in a world with variety, which is what the owner's time model would want.
3. **Where between 8 and 16 frames the food comes level** (windows of 10, 12 and 14 frames every tick; 77 minutes), if the cost between twice and once the window matters for the transformer.
4. Still open: memory in the CNN's update (does the shared drift go; vm-00142), and the dial's next step (slowed 16 times; by these lives the window to try first has a frame every tick).

## Limits

- **One seed, one world, one run of each long life.** The six lives share their world and its moments, so they are not six independent samples; the standard error by the checkpoints leans on that and the other takes them as independent. What a second run of the same seed differs by is small where it was run: over their first 60,000 ticks the two runs of the spread window differ by a tick of the food's reach at four of six checkpoints, and their means over the six by 0.00 ticks, .013 of the food held at dreamed tick 8 and .040 px a tick of heading (the reader counted at most 0.33 ticks, .040 and .040 over vm-00142's runs as well). The second halves have one run. What is not known is another seed, whose own discs would have other sizes.
- **The CNN that sees only, slowed 4 times only.** Nothing here speaks for the transformer, for the world slowed 16 times or for another world.
- **Six windows.** Between 8 and 16 frames every tick nothing was tried; 16 may be more than the food needs. That a gap between frames costs by itself rests on one pair of lives (16 frames every tick and 2 ticks apart), and on the smaller discs; a window of 16 frames 4 ticks apart or of 32 frames 2 ticks apart was not tried.
- **"As well as the window of 32" is to about a tick,** and the pace, the next frame and the first dreamed tick lean a little to the window of 32.
- **The split by size was made after the fact,** by the independent reader, on the exam the first tables were made from; the two exams of chosen sizes were then scored on a spare seed with the reader's prediction written beforehand, and held. Both are the same six lives of one seed.
- **The second half of the life is 12 checkpoints** 10,000 ticks apart, taken as independent. One checkpoint of this CNN swings by up to 4 ticks of the food's reach.
- **The readings were set on the food's ticks and heading** over the whole exam; by them the 8 frames over 15 ticks are "between" on a heading .015 px a tick under the line, with no more ticks held.
- **The poison's comparison with the window of 32 leans on that life's third quarter,** which is not explained; in the last quarter the three windows of about 30 ticks hold the poison for 6.2, 6.3 and 6.5 ticks, a stretch read after the fact.
- **The lives' own world is one world with two food discs** (45 on their course at dreamed tick 8, against 270 of the exam's 512), a ruler holds its food for 6 ticks where it holds the exam's for 10, and the six checkpoints of a life are dreamed from the same 64 starts: its ticks do not stand beside the exam's, and its standard errors say how much the weights swing, not how the discs were drawn.
- **In the CNN every window costs the same time;** what a window of 16 would cost in the transformer slowed 4 times is taken from lives not slowed.
- **"Held" is the reader's:** a disc within 2 px whatever its size. Every life paints the exam's discs too large (798 to 809 bright pixels at dreamed tick 8 where the world has 695).
- **The plan was written before the lives started and not committed before them** (commits wait for the owner's word): a copy with its time on disk is beside the lives' logs (`exp_00143/plan_before_lives.md`, 13:27:13; the lives started 13:27:18). The own-world scores at 190,000 to 230,000 ticks were added after the first tables were seen, and section 6 after the independent reading.

## Reproduction

```bash
cd visual-motor-agent/00143-slow-which-window
make lives                 # the four lives together on the RTX 4090 (77 minutes)
make score                 # the exam at every checkpoint of every life (a score at hand is kept)
make home                  # each life's own world at its last tick
make homes                 # the same world dreamed by the five checkpoints before, of these four lives and vm-00142's two
make first                 # vm-00141's CS4w at 10k, 30k and 50k ticks
make test                  # 45 tests
```

The README's tables and pictures were made by scratch scripts in `exp_00143/scratch/` (not in the repository): `gen143.py` (the tables from the scored files), `more143.py` (the counts added after the first tables), `sizetab143.py` (the food by the size of the disc) and `sizes143.py` (the two exams of chosen sizes, which no target of the Makefile makes: `wm_measures.score` with a ready exam, `Exam(dict(env, food_radius=[8.0, 8.8]), seed=3001, fine=4)` and `[9.3, 11.0]`, and `dream_cnn.Watcher` for a model; the command line does not offer an exam of another seed or world), `fig143.py` (the pictures), `build143.py` (this file from its prose and the tables) and `check143.py` (the numbers the sentences quote, counted again from the files: 124 checks, none failed). While the lives ran, `follow143.sh` scored each checkpoint as it appeared.

An independent reader (one reviewer, read-only) went through the code, the counts and the first form of this report, with the windows that have ticks between their frames as its first task. By code of its own it found the measurement sound. A life's world stepped again from its seed and given to a checkpoint in the arrangement the report describes reproduces the life's recorded pictures in .997 of the pixels, as for a window without a gap, and no other arrangement does. A dream loop of its own that takes only the net's weights from the project equals the project's dream frame for frame in 64 of 64 stretches (four checkpoints of three lives) and gives the stored ticks held. The window is full when the exam's dream starts (256 real world ticks are shown; the longest history is 32). Every number it counted again from the raw files matched, with both standard errors, and the plan equals its dated copy.

It found my first section 6 wrong, and that is the larger part of what this report now says. I had set the lives' own world beside the exam and read the difference as "the meeting with new discs" (and had sent that to the owner as a lead). The reader showed that the two sets' ticks do not compare (a ruler holds the own world's food for 6 ticks and the exam's for 10), split the exam's food discs by their size, found the loss on the discs smaller than the lives' own, and tested it on two exams of chosen sizes with its prediction written beforehand. I counted the split again (`sizetab143.py`) and scored the two exams through the project's own scoring (`sizes143.py`): section 6.

It also found these, all rewritten: "the poison goes by the span" (among the five longer windows span and frames are not told apart, and the plan set no such reading for the poison); "the windows part late" (true of the ticks held; the heading parts in the first quarter); the first dreamed tick quoted without the 8 frames every tick; "16 ticks do as well" without its precision (the pace, the next frame and the first dreamed tick lean a little to the window of 32); three sentences that gave a cause where there was a count (the title of section 6, "what differs is what is asked of it", "how far a disc goes between two frames does not say it"); a limit that said less than the files do about two runs of one life; and a stretch read after the fact (the poison's last quarter) not marked as such. It did not recount section 7. The rewritten report was not read again.

The whole dev suite: 2,309 passed, 34 skipped (the experiment's own tests among them: 45 passed).

## Files

- `README.md`: this report.
- `Makefile`: the lives and the scoring.
- `images/windows.png`: the six windows by the ticks they span.
- `images/by_ticks.png`: the six lives by their ticks.
- `images/by_size.png`: the exam's food by the size of the disc.
- Code (in `dev/`, unchanged since `exp/vm-00141`): `dream_cnn.py`, `wm_measures.py`, `world/watch_world.py`.
- Outputs (not in the repository): `~/data/research/visual-motor-agent/exp_00143/` (the four lives, their scores in `<LIFE>_s1/wm/`, vm-00142's two lives' own-world scores in `CS4x_s1/wm` and `CS4Lx_s1/wm`, vm-00141's CS4w at three more ticks in `CS4w_s1/wm`, the scores on the exams of chosen sizes as `step_<N>_pair_small.json` and `_large.json`, the scratch scripts and their tables in `scratch/`, the independent reader's scripts and counts in `review/`).
