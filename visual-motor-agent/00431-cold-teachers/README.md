# vm-00431 · Can a teacher and student learn together from random weights?

**Complete · 2026-12-24.** Source `exp/vm-00431` · [Plan](../tasks/00446-cold-teachers.md) · [Reproduce](Makefile) · [Previous experiment](../00430-mean-penalty/README.md)

**The students with moving teachers solved fewer two-target games after demonstrations but kept more of those wins through play. Ramp finished with 86 of 180 two-target games and 71 of 360 obstacle games, versus 5 and 44 without a teacher.** Of 83 games both had solved before play, Ramp kept 46 and Control kept 3. No student reached the 144-game target.

[Compare all four runs](/home/user/data/research/visual-motor-agent/exp_00431/comparison.html) · [Watch the video](/home/user/data/research/visual-motor-agent/exp_00431/videos/forecast.mp4) · [Full scores](/home/user/data/research/visual-motor-agent/exp_00431/summary.json)

![Learning from demonstrations and performance in autonomous play](images/accuracy.png)

## Where the skill comes from

In [vm-00430](../00430-mean-penalty/README.md) a moving teacher helped preserve an already competent cursor policy. Can it also help a student learn the game from the beginning? An early teacher might hold the student close to random predictions. If so, allowing the student to get ahead before strengthening that constraint might help.

We initialized four copies of the **same random Transformer** (seed 23301, 2,699,200 parameters) with zero Adam moments. The [vision model](../00222-duration/README.md) stayed pretrained and frozen. The [trainer](../dev/cursorcold_train.py) used only the demonstration data from [vm-00423](../00423-visible-practice/README.md). Previous cursor work started with a Transformer that had already seen moving objects.

Every student saw 100,000 identical demonstrated decisions. The demonstrator moved horizontally first, then vertically, then clicked. A visible obstacle stayed off that path. None of the demonstrations taught a detour. The student saw 24 frames and predicted eight, the first four showing the executed command and the next four showing the resulting board. One dense Adam update per decision minimized squared error in both the latent representation and decoded pixels.

Each moving teacher started as an exact copy of its own student. It predicted from the same history. The student paid an extra penalty for disagreement in both representations. After the student update, the teacher moved 0.01% of the way toward the student, a half-life of about 6,931 decisions. Only the student chose actions in play.

| Student | Weight on disagreement |
| --- | --- |
| Control | No teacher |
| Mean | 0.571546 throughout, the previous pilot’s mean |
| Ramp | Zero on decision 1, rising linearly to 0.571546 on demonstration 20,000, then constant |
| Reward | 1 except 0.1 on a confirmed click and the next three updates. Another hit renews the window |

The learning rate dropped from 0.00003 to 0.000003 when autonomous play began. Student, teacher, Adam moments and update count carried across the switch. Each student then made 100,000 decisions with the Explorer rule. It picked the brightest predicted square averaged over the first four frames, subtracting 0.18 times a fading visit count for known destinations. Counts halved every four decisions. The world showed the executed command with noisy lighting and supplied the real board. Hits replaced the target and obstacle. Twelve unsuccessful decisions reset the game. No replay or temperature sampling was used.

## Learning from demonstrations

For each unassisted check we turned off learning, teacher and visit counts. Empty games require two targets, each within 12 decisions. Obstacle games require one target within 12. All cells with four results in the two checkpoint tables follow **Control / Mean / Ramp / Reward**. Opening agreement counts the demonstrator’s preferred first move on 180 empty boards.

| Demos | Opening /180 | First target /180 | Both /180 | Obstacles /360 |
| --- | --- | --- | --- | --- |
| 0 | 73 / 73 / 73 / 73 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |
| 500 | 1 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |
| 3k | 15 / 16 / 15 / 16 | 0 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |
| 6k | 75 / 75 / 75 / 75 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |
| 12k | 75 / 75 / 75 / 75 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |
| 25k | 75 / 75 / 75 / 75 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |
| 50k | 117 / 75 / 106 / 103 | 25 / 12 / 10 / 2 | 3 / 3 / 2 / 0 | 5 / 0 / 0 / 0 |
| 75k | 132 / 120 / 139 / 127 | 65 / 37 / 60 / 43 | 20 / 6 / 16 / 9 | 2 / 0 / 6 / 1 |
| 100k | 167 / 148 / 155 / 144 | 156 / 137 / 134 / 89 | 137 / 106 / 94 / 35 | 56 / 44 / 14 / 28 |

No student reached 144 two-target games during practice. Progress came late. At 75k, even when the target was directly above or below the cursor, every student opened by moving sideways. At 100k the correct vertical opening appeared on **19 / 4 / 12 / 3** of those 30 boards. On the other 150, the corresponding counts for the correct horizontal opening were **148 / 144 / 143 / 141**. Control led on the two-target test. Giving Ramp its first updates with a weaker penalty did not produce a lead over Mean at the switch.

| Student | First ≥144 first targets | First ≥144 two-target games | Click now /36 | Detours /144 | Pairs /36 |
| --- | --- | --- | --- | --- | --- |
| Control | 100k | Never | 0 | 9 | 0 |
| Mean | Never | Never | 0 | 4 | 0 |
| Ramp | Never | Never | 3 | 0 | 0 |
| Reward | Never | Never | 5 | 3 | 0 |

The last three columns use the end of practice. Click now starts the cursor on top of the target. Forced detours block a straight line, with 36 tests per direction. Each pair requires solving both versions of a diagonal layout in exactly three decisions each, taking different first moves.

The click test exposed a gap. By the end of practice Control clicked all 156 first targets it reached on empty boards. Presented with the cursor already on the target, it clicked immediately on zero of 36 boards. The other students also struggled with that start.

| Student | Error first 10k | Error last 10k | Left at 25k | Left at 50k | Left at 75k | Left at 100k |
| --- | --- | --- | --- | --- | --- | --- |
| Control | 0.018345 | 0.009589 | 179 | 106 | 89 | 85 |
| Mean | 0.018986 | 0.010017 | 179 | 93 | 79 | 90 |
| Ramp | 0.018426 | 0.010054 | 180 | 93 | 89 | 87 |
| Reward | 0.018466 | 0.011654 | 180 | 124 | 89 | 102 |

Error sums the two mean squared errors against actual observations before each update, excluding the teacher penalty. Left counts first commands on the 180 empty games. Of those targets, 75 lie to the left and 75 to the right. [Demonstration scores and opening choices](/home/user/data/research/visual-motor-agent/exp_00431/demos.json).

## Autonomous play with exploration

| Student | Hits / resolved attempts | First 50k | Last 50k | Final 10k |
| --- | --- | --- | --- | --- |
| Control | 1,964/9,095 (21.6%) | 1,356/4,681 (29.0%) | 608/4,414 (13.8%) | 123/882 (13.9%) |
| Mean | 5,188/10,509 (49.4%) | 2,769/5,316 (52.1%) | 2,419/5,193 (46.6%) | 441/1,026 (43.0%) |
| Ramp | 5,557/10,417 (53.3%) | 2,875/5,268 (54.6%) | 2,682/5,149 (52.1%) | 544/1,033 (52.7%) |
| Reward | 3,357/9,517 (35.3%) | 1,769/4,784 (37.0%) | 1,588/4,733 (33.6%) | 313/948 (33.0%) |

Control led during the first 10k decisions at 60.7%, then fell to 27.6% in the second 10k. Ramp started at 55.4% and stayed above 50% in every 10k interval. Across all of play its live advantage over Mean was smaller than the planned five percentage points.

| Student | Timeouts | Wrong clicks | Block collisions | Recovered / attempts with collision | Hits / attempts with block on route | Commands changed by Explorer |
| --- | --- | --- | --- | --- | --- | --- |
| Control | 7,131 | 20,132 | 3,413 | 601/3,043 | 646/4,602 | 4,737 |
| Mean | 5,321 | 3,439 | 4,919 | 1,134/4,904 | 1,281/5,237 | 6,707 |
| Ramp | 4,860 | 9,949 | 4,752 | 1,404/4,655 | 1,680/5,182 | 4,629 |
| Reward | 6,160 | 8,632 | 3,894 | 798/3,831 | 1,001/4,761 | 4,566 |

An attempt ends at a hit or timeout. Counts use the interval where it ended. Recovery means a successful click in the same attempt after touching the obstacle. Each policy creates its own history, even with identical environment seeds.

## Unassisted tests after the switch

| Play decisions | Both /180 | Obstacles /360 | Detours /144 | Pairs /36 |
| --- | --- | --- | --- | --- |
| 0 | 137 / 106 / 94 / 35 | 56 / 44 / 14 / 28 | 9 / 4 / 0 / 3 | 0 / 0 / 0 / 0 |
| 500 | 117 / 112 / 99 / 37 | 47 / 47 / 16 / 24 | 4 / 1 / 1 / 4 | 0 / 0 / 0 / 0 |
| 3k | 111 / 115 / 80 / 31 | 57 / 40 / 31 / 18 | 4 / 4 / 9 / 5 | 0 / 0 / 0 / 0 |
| 6k | 106 / 61 / 91 / 34 | 72 / 35 / 57 / 27 | 7 / 0 / 23 / 7 | 0 / 0 / 0 / 0 |
| 12k | 44 / 106 / 99 / 27 | 68 / 56 / 70 / 17 | 22 / 10 / 24 / 6 | 0 / 0 / 0 / 0 |
| 25k | 21 / 86 / 113 / 33 | 67 / 45 / 87 / 26 | 8 / 10 / 33 / 12 | 0 / 0 / 0 / 0 |
| 50k | 6 / 91 / 113 / 32 | 23 / 59 / 70 / 26 | 2 / 18 / 26 / 12 | 0 / 0 / 0 / 0 |
| 75k | 5 / 90 / 109 / 26 | 22 / 55 / 63 / 23 | 4 / 16 / 23 / 10 | 0 / 0 / 0 / 0 |
| 100k | 5 / 73 / 86 / 25 | 44 / 53 / 71 / 30 | 2 / 12 / 22 / 13 | 0 / 0 / 0 / 0 |

Ramp finished with the highest counts on all three individual game tests. It had 86 two-target wins after starting play at 94, but only 54 were the same games. Its obstacle total rose from 14 to 71, with 65 newly solved layouts. Control lost 132 of 137 original two-target wins. **Every student scored zero paired wins at every check**, including when individual detours improved.

| Student | Empty kept | New | Obstacles kept | New | Detours kept | New | Detours at all three late tests |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Control | 5 of 137 | 0 | 17 of 56 | 27 | 1 of 9 | 1 | 0 |
| Mean | 57 of 106 | 16 | 21 of 44 | 32 | 0 of 4 | 12 | 9 |
| Ramp | 54 of 94 | 32 | 6 of 14 | 65 | 0 of 0 | 22 | 11 |
| Reward | 13 of 35 | 12 | 13 of 28 | 17 | 2 of 3 | 11 | 9 |

An unchanged total can hide forgetting. At 12k of play, Mean still solved 106 empty games, but lost 24 earlier wins and added 24 different ones. At that same check Control kept only 36 of 137, adding eight.

In the table, kept counts end-of-practice wins also solved at 100k of play. New counts wins at 100k previously missed at the switch. The last column requires the same layouts at 50k, 75k and 100k. [Layout-by-layout changes](/home/user/data/research/visual-motor-agent/exp_00431/retention.json).

A supplementary comparison restricts each pair of students to two-target games **both solved at the switch**. Each cell gives the teacher-trained student first and Control second. For each model we count the shared starts and subtract lost games, excluding IDs that only that model solved at the switch. The comparison uses the matched results at zero in the full scores and the lost IDs in the retention file.

| Student vs Control | Shared wins | Kept at 12k | Kept at 50k | Kept at 75k | Kept at 100k |
| --- | --- | --- | --- | --- | --- |
| Mean | 89 | 74 / 22 | 70 / 3 | 68 / 3 | 54 / 3 |
| Ramp | 83 | 66 / 22 | 63 / 3 | 60 / 3 | 46 / 3 |
| Reward | 31 | 16 / 16 | 15 / 1 | 12 / 1 | 12 / 1 |

| Student | Detours U / D / L / R | Shortest | Collision-free | Immediate clicks / opportunities | Delayed hits | Wrong clicks / decisions away |
| --- | --- | --- | --- | --- | --- | --- |
| Control | 2 / 0 / 0 / 0 | 0 | 0 | 44/44 | 0 | 831/4,008 |
| Mean | 4 / 2 / 6 / 0 | 1 | 4 | 53/53 | 0 | 95/3,974 |
| Ramp | 10 / 4 / 7 / 1 | 0 | 10 | 70/71 | 1 | 608/3,944 |
| Reward | 7 / 2 / 4 / 0 | 0 | 9 | 30/30 | 0 | 594/4,161 |

Direction and route counts cover forced detours at 100k. Click counts cover all 360 obstacle games. [Arrival details](/home/user/data/research/visual-motor-agent/exp_00431/arrivals.json).

## What did the teachers learn?

These are independent, unassisted tests of the moving averages. Each cell gives **empty / obstacles / detours / pairs**.

| Teacher | At switch | 50k play | 75k play | 100k play |
| --- | --- | --- | --- | --- |
| Mean | 68 / 10 / 0 / 0 | 89 / 63 / 19 / 0 | 88 / 56 / 19 / 0 | 86 / 54 / 14 / 0 |
| Ramp | 89 / 19 / 1 / 0 | 120 / 75 / 36 / 0 | 114 / 75 / 28 / 0 | 104 / 74 / 20 / 0 |
| Reward | 28 / 11 / 1 / 0 | 33 / 24 / 11 / 0 | 29 / 21 / 12 / 0 | 28 / 29 / 12 / 0 |

Ramp’s teacher already solved 89 two-target games at the end of practice. At 100k of play it solved 104, ahead of its student’s 86. It also solved three more obstacle games but two fewer forced detours. The moving average acquired usable behavior without acting or receiving separate optimizer updates. It never demonstrated reliable anticipation on the paired test.

| Student | Phase | Mean weight | Observed error | Disagreement | Weighted disagreement |
| --- | --- | --- | --- | --- | --- |
| Mean | Demos | 0.571546 | 0.014429 | 0.000669 | 0.000382 |
| Ramp | Demos | 0.514391 | 0.014415 | 0.000798 | 0.000321 |
| Reward | Demos | 0.285301 | 0.015350 | 0.000792 | 0.000195 |
| Mean | Play | 0.571546 | 0.009222 | 0.000229 | 0.000131 |
| Ramp | Play | 0.571546 | 0.008834 | 0.000229 | 0.000131 |
| Reward | Play | 0.880552 | 0.008834 | 0.000183 | 0.000161 |

Reward used the demonstrator’s 22,798 successful clicks, lowering the penalty for 79,411 updates. In play it used its own 3,357 hits, covering 13,272 updates. The mean weights therefore differ across schedules. Weighted disagreement averages the actual weighted loss per decision.

## Decision rules

The [plan](../tasks/00446-cold-teachers.md) called for at least 144 empty games for retention and 18 pairs for anticipation at **both** 75k and 100k. An unassisted advantage requires at least 18 extra obstacle games, no fewer detours and at most nine fewer empty games at both checks. Live success has a separate five percentage point threshold. Differences below subtract the second student from the first. Counts show 75k / 100k.

| Comparison | Live points | Obstacles | Detours | Empty | Live advantage | Unassisted advantage |
| --- | --- | --- | --- | --- | --- | --- |
| Mean minus Control | +27.77 | +33 / +9 | +12 / +10 | +85 / +68 | Pass | Fail |
| Ramp minus Control | +31.75 | +41 / +27 | +19 / +20 | +104 / +81 | Pass | Pass |
| Reward minus Control | +13.68 | +1 / -14 | +6 / +11 | +21 / +20 | Pass | Fail |
| Ramp minus Mean | +3.98 | +8 / +18 | +7 / +10 | +19 / +13 | Fail | Fail |
| Mean minus Reward | +14.09 | +32 / +23 | +6 / -1 | +64 / +48 | Pass | Fail |
| Ramp minus Reward | +18.07 | +40 / +41 | +13 / +9 | +83 / +61 | Pass | Pass |

Ramp cleared both relative tests against Control and Reward. Its obstacle advantage over Mean was eight games at 75k and 18 at 100k, so it failed the two-check rule. Mean beat Reward by 23 obstacle games at the end but had one fewer detour. Mean cleared the live threshold against Control and Reward. Reward cleared it against Control. No reversed comparison passed either advantage test. Nobody reached the absolute retention or anticipation targets.

## Interpretation and limits

This was one random draw. The results support using a teacher to slow forgetting once the student can play. The strongest student after demonstrations had no teacher, and even that student missed the 144-game target. The schedules affected both acquisition and retention, so this run cannot tell us when to introduce the teacher. Differences between Reward and the other schedules also combine the timing and the total strength of the penalty.

For context, [vm-00430](../00430-mean-penalty/README.md) began autonomous play at 180 empty games, 46 obstacle games and zero detours. Mean finished there at 180, 188 and 36, and Reward at 180, 195 and 46. That study used a predictor with prior [A and Discs training](../00401-thirdworld/README.md), demonstrations on a 4090 and a teacher introduced only after practice. The comparison cannot isolate the contribution of pretraining. Here only the Transformer and Adam state started fresh. The results say nothing about learning the encoder and decoder from scratch.

## Verification and reproduction

Run from this directory using the CPU and CUDA environments in [the project instructions](../CLAUDE.md). Use the archived vm-00222 vision and vm-00423 demonstration inputs. The Makefile defaults to the project data folder and card 0. Use an empty output folder.

```sh
export OUT="$(mktemp -d)"
make test run
```

The original four jobs shared one RTX 3090. We checked the demonstration pixels, action histories, starting weights, teacher schedules and optimizer state, including the switch. [CPU checks](/home/user/data/research/visual-motor-agent/exp_00431/verify.log) · [Sampled GPU checks](/home/user/data/research/visual-motor-agent/exp_00431/audit.log) · [Recount from forecast squares](../dev/cursorcold_scores.py).

A [clean copy of the tag](/home/user/data/research/visual-motor-agent/exp_00431/tag-verification.log) passed 426 tests, the action audits and sampled optimizer checks. Starting with saved trajectories and checkpoints, it reproduced all forecasts, scores, graphics, HTML and video byte for byte. This verification did not repeat the full training.

## Next

Start two students at the identical end-of-practice Control checkpoint. Reuse this run’s continuation without a teacher. For the other continuation, copy Control into a fresh teacher at the switch and use the constant 0.571546 penalty only during play. That would directly test whether the teacher can protect the stronger starting policy without constraining early learning. Separately, more demonstrations would test whether the late rise in vertical moves continues.
