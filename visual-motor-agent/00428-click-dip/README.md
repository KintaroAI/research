# vm-00428 · Does lowering the learning rate on success help?

**Complete · 2026-12-24.** Source `exp/vm-00428` · [Plan](../tasks/00443-click-dip.md) · [Reproduce](Makefile) · [Earlier rate increase](../00424-click-boost/README.md)

**Halving the rate on a successful click and the next three updates made play worse.** Dip clicked 27.8% of resolved targets compared with 65.6% for the constant rate and 35.0% for the earlier increase. At 100k without assistance, Dip solved 48 of 360 obstacle games and retained 7 of 180 empty games. Constant solved 114 and retained 45. Both directions of rate change produced a strong tendency to move left, even when the target was to the right.

[Compare all three runs](/home/user/data/research/visual-motor-agent/exp_00428/comparison.html) · [Watch the video](/home/user/data/research/visual-motor-agent/exp_00428/videos/forecast.mp4) · [Scores and matched layouts](/home/user/data/research/visual-motor-agent/exp_00428/summary.json)

![Live success and unassisted games over 100,000 decisions](images/accuracy.png)

## The experiment

A successful click might indicate behavior we should keep. To test whether a smaller update helps, we reversed the 50% increase from vm-00424. We trained one new Explorer, **Dip**, and reused the archived Constant and Boost runs. All started from the [same 100,000 demonstrated decisions](../00423-visible-practice/README.md), with the same Transformer weights, Adam moments and step count. A visible obstacle stayed off the demonstrated path. The agent had to discover detours during play.

| Run | Ordinary rate | Successful click and next three updates |
| --- | --- | --- |
| Constant | 0.000003 | 0.000003 |
| Boost | 0.000003 | 0.0000045 |
| Dip | 0.000003 | 0.0000015 |

The game confirms the hit before the learning rate changes. Another hit renews the four updates without stacking. Wrong clicks do not trigger it. The cursor stays in place on a hit and the world replaces the target and obstacle. After 12 unsuccessful decisions the game resets. The first hit in all three runs was on decision 15. Dip trained at half rate on decisions 15–18 and returned to normal on 19.

To isolate the change, this uses the original Explorer from the rate experiment. It sees 24 frames and predicts eight. It averages each command square’s predicted brightness over the first four frames, subtracts 0.18 times a fading visit count for known destinations and takes the highest score. Visits have a four-decision half-life. The world confirms the executed command and supplies the real board. Vision stays frozen. Each decision produces one dense Adam update, with no temperature sampling, extra credit for earlier movements, teacher corrections or replay.

### Which updates slowed down?

| Run | Changed rate | On hits | On later non-hits | Renewals | Wrong clicks during window | Mean rate × 10⁶ |
| --- | --- | --- | --- | --- | --- | --- |
| Constant | 0 | 0 | 0 | 0 | 0 | 3.000000 |
| Boost | 13,520 | 3,462 | 10,058 | 218 | 52 | 3.202800 |
| Dip | 10,313 | 2,627 | 7,686 | 132 | 53 | 2.845305 |

Of the 10,313 reduced updates, 7,818 were still within three decisions of an earlier hit, so they trained on a subsequent target. This count includes renewals, where the new target was also clicked. The mean nominal step size was 5.16% below Constant. Adam’s moments continued to update on every decision.

## Autonomous play

Success counts clicks on target per attempt resolved by a hit or a timeout. The last two columns show success among attempts with a collision and attempts starting with the obstacle on the usual horizontal-first route. The last 10k are included in the second half.

| Schedule | Hits / resolved | Timeouts | Wrong clicks | Collisions | After a collision | Path blocked |
| --- | --- | --- | --- | --- | --- | --- |
| Constant | 7,602/11,588 (65.6%) | 3986 | 2992 | 4961 | 1,896/3,947 | 3,105/5,786 |
| Boost | 3,462/9,893 (35.0%) | 6431 | 1027 | 3192 | 1,004/2,767 | 1,310/4,920 |
| Dip | 2,627/9,443 (27.8%) | 6816 | 1081 | 2701 | 779/2,427 | 1,004/4,774 |

| Run | First 50k | Second 50k | Final 10k |
| --- | --- | --- | --- |
| Constant | 4,719/6,214 (75.9%) | 2,883/5,374 (53.6%) | 446/1,031 (43.3%) |
| Boost | 2,520/5,296 (47.6%) | 942/4,597 (20.5%) | 198/920 (21.5%) |
| Dip | 1,725/4,896 (35.2%) | 902/4,547 (19.8%) | 187/914 (20.5%) |

Dip clicked 1,725 targets in the first half and 902 in the second. Only 779 of 2,427 attempts involving a collision ended in success. Its lower counts of wrong clicks and collisions compared with Constant came with 6,816 timeouts. Counting those errors in isolation would give a misleading picture.

<details>
<summary>Success in each 10,000-decision interval</summary>

| Through | Constant | Boost | Dip |
| --- | --- | --- | --- |
| 10k | 927/1,245 (74.5%) | 905/1,236 (73.2%) | 871/1,209 (72.0%) |
| 20k | 973/1,268 (76.7%) | 554/1,081 (51.2%) | 316/969 (32.6%) |
| 30k | 996/1,265 (78.7%) | 462/1,035 (44.6%) | 193/915 (21.1%) |
| 40k | 979/1,258 (77.8%) | 343/995 (34.5%) | 176/904 (19.5%) |
| 50k | 844/1,178 (71.6%) | 256/949 (27.0%) | 169/899 (18.8%) |
| 60k | 686/1,129 (60.8%) | 177/917 (19.3%) | 188/911 (20.6%) |
| 70k | 634/1,091 (58.1%) | 165/909 (18.2%) | 160/897 (17.8%) |
| 80k | 646/1,087 (59.4%) | 202/928 (21.8%) | 184/913 (20.2%) |
| 90k | 471/1,036 (45.5%) | 200/923 (21.7%) | 183/912 (20.1%) |
| 100k | 446/1,031 (43.3%) | 198/920 (21.5%) | 187/914 (20.5%) |

</details>

## Frozen tests

**Each cell reads Constant / Boost / Dip.** With learning and the familiarity penalty off, the model chooses the brightest command. All models face the same held-out layouts and light patterns. The 360 obstacle games require a click in at most 12 decisions. The 144 forced detours require leaving a straight path. Another 72 games form 36 pairs. A pair counts only when the model solves both layouts in three decisions, changing the first move with the block. Each of the 180 empty games requires two successive clicks.

| Decisions | Obstacles (360) | Detours (144) | Three-turn pairs (36) | Empty pairs (180) |
| --- | --- | --- | --- | --- |
| 0 | 46 / 46 / 46 | 0 / 0 / 0 | 0 / 0 / 0 | 180 / 180 / 180 |
| 500 | 54 / 54 / 54 | 0 / 0 / 0 | 0 / 0 / 0 | 178 / 178 / 176 |
| 3k | 80 / 89 / 65 | 7 / 7 / 3 | 0 / 0 / 0 | 161 / 170 / 157 |
| 6k | 76 / 80 / 82 | 4 / 6 / 14 | 0 / 3 / 1 | 159 / 158 / 152 |
| 12k | 80 / 40 / 30 | 9 / 0 / 0 | 5 / 0 / 0 | 159 / 56 / 32 |
| 25k | 80 / 28 / 14 | 8 / 2 / 1 | 5 / 0 / 0 | 159 / 45 / 9 |
| 50k | 131 / 8 / 12 | 51 / 0 / 0 | 1 / 0 / 0 | 124 / 12 / 7 |
| 75k | 125 / 38 / 30 | 44 / 10 / 6 | 0 / 0 / 0 | 92 / 7 / 6 |
| 100k | 114 / 60 / 48 | 31 / 11 / 8 | 0 / 0 / 0 | 45 / 7 / 7 |

### Criteria set before training

The primary comparison is Dip against Constant. We sought five percentage points more success over the full live run. At **both 75k and 100k** we required 18 more obstacle wins, no loss in the number of forced detours solved and at most nine fewer empty games. Differences below appear in that order of ages. The same thresholds against Boost provide context. We also checked the earlier absolute targets of 18 three-turn pairs and 144 empty games at both ages.

| Difference | Live (pp) | Obstacles | Detours | Empty pairs | Live target | Frozen target |
| --- | --- | --- | --- | --- | --- | --- |
| Dip minus Constant | -37.78 | -95 / -66 | -38 / -23 | -86 / -38 | Fail | Fail |
| Dip minus Boost | -7.17 | -8 / -12 | -4 / -3 | -1 / +0 | Fail | Fail |

Dip finished 37.78 percentage points below Constant in live play. At 6k it had solved 82 obstacle games and 14 forced detours, ahead of Constant’s 76 and four. By 12k Dip had lost most of the empty game and solved no forced detours. It trailed Constant by 95 and 66 obstacle wins at the two late checks. None of the three runs met either earlier absolute target at both ages.

### What happened to the first move?

After noticing a leftward bias we checked [each first command](/home/user/data/research/visual-motor-agent/exp_00428/openings.json). Each empty test includes the same 75 layouts where the first goal is to the right, 75 where it is to the left and 30 with the goal in the same column. The first three columns show how often the model opened Left / Right **when the goal was to the right**. Other commands account for any remainder. The last two columns count all Left openings in Constant / Boost / Dip order.

| Age | Constant L / R | Boost L / R | Dip L / R | All empty L (180) | All obstacles L (360) |
| --- | --- | --- | --- | --- | --- |
| 0 | 0 / 75 | 0 / 75 | 0 / 75 | 75 / 75 / 75 | 145 / 145 / 145 |
| 500 | 0 / 75 | 0 / 75 | 0 / 75 | 75 / 75 / 75 | 146 / 146 / 146 |
| 3k | 0 / 75 | 0 / 75 | 0 / 75 | 91 / 87 / 94 | 169 / 163 / 175 |
| 6k | 0 / 75 | 0 / 74 | 0 / 75 | 88 / 94 / 96 | 177 / 180 / 195 |
| 12k | 0 / 75 | 35 / 35 | 32 / 38 | 86 / 133 / 130 | 169 / 267 / 258 |
| 25k | 0 / 75 | 36 / 25 | 54 / 15 | 86 / 131 / 154 | 174 / 267 / 310 |
| 50k | 0 / 74 | 53 / 14 | 60 / 15 | 93 / 150 / 161 | 184 / 304 / 326 |
| 75k | 0 / 75 | 53 / 22 | 60 / 15 | 95 / 149 / 161 | 195 / 303 / 322 |
| 100k | 0 / 75 | 53 / 22 | 60 / 15 | 93 / 149 / 161 | 175 / 304 / 323 |

Dip opened to the right on all 75 rightward goals at 6k. At 25k it moved left on 54 of them. At 100k it moved left on 60, versus 53 for Boost and zero for Constant. All 75 leftward goals still received a Left opening from Dip. These first moves reveal a directional error before the agent gets any feedback on that board. They do not tell us why it developed.

### Did the same games stay solved?

Each cell counts games solved only by Dip / only by the comparison run on the same questions.

| Check | Compared with | Obstacles | Forced detours | Empty pairs |
| --- | --- | --- | --- | --- |
| 75k | Constant | +11 / −106 | +2 / −40 | +0 / −86 |
| 75k | Boost | +4 / −12 | +0 / −4 | +0 / −1 |
| 100k | Constant | +6 / −72 | +4 / −27 | +0 / −38 |
| 100k | Boost | +11 / −23 | +2 / −5 | +2 / −2 |

We also tracked [individual detours](/home/user/data/research/visual-motor-agent/exp_00428/stability.json). Kept counts those solved at a given checkpoint and the preceding one. The last three columns refer to 100k. Direction describes the target relative to the starting cursor. A shortest solution uses the initial Manhattan distance plus two steps around the block and one click. No bump counts successes without colliding with the block, including longer paths.

| Schedule | Hits at 50k / 75k / 100k | Kept at 75k / 100k | All three | At least once | Final U / D / L / R | Shortest | No bump |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Constant | 51 / 44 / 31 | 37 / 23 | 20 | 66 | 11 / 0 / 20 / 0 | 15 | 15 |
| Boost | 0 / 10 / 11 | 0 / 6 | 0 | 15 | 5 / 0 / 6 / 0 | 0 | 6 |
| Dip | 0 / 6 / 8 | 0 / 6 | 0 | 8 | 2 / 0 / 6 / 0 | 3 | 6 |

Dip kept all six detours it solved at 75k and added two by 100k. Six final successes involved a target to the left and two a target above. The modest recovery in obstacle games coincided with almost no recovery on the empty board.

### Reaching the target and clicking

Opportunity counts obstacle games with a decision left on the target. Immediate and Later separate first-opportunity clicks from later successful clicks. Wrong clicks are counted across turns that began away from the target.

| Decisions | Model | Opportunity | Immediate | Later | Wrong clicks / turns away |
| --- | --- | --- | --- | --- | --- |
| 50k | Constant | 131 | 131 | 0 | 615/3414 |
| 50k | Boost | 10 | 8 | 0 | 283/4238 |
| 50k | Dip | 12 | 12 | 0 | 60/4227 |
| 75k | Constant | 125 | 125 | 0 | 703/3408 |
| 75k | Boost | 41 | 38 | 0 | 200/4042 |
| 75k | Dip | 31 | 30 | 0 | 252/4103 |
| 100k | Constant | 114 | 114 | 0 | 1062/3419 |
| 100k | Boost | 62 | 60 | 0 | 254/3847 |
| 100k | Dip | 50 | 48 | 0 | 233/3964 |

At 100k Dip reached the target with time to click in just 50 of 360 games, then clicked immediately in 48. Even perfect clicking on those opportunities would have recovered only two more wins. Getting to the target was the main difficulty.

## Reproduction and limits

Use the project CPU and GPU environments and the vm-00222, vm-00411, vm-00423 and vm-00424 archives. Run from this folder with a fresh output directory. Training used the 4090 and frozen tests ran on the 3090 in PCI bus order.

~~~bash
export OUT="$(mktemp -d)"
make test run
~~~

- [Rate schedules](../dev/cursorboost_train.py), [game and update loop](../dev/cursorblock_train.py), [live audit](../dev/cursorboost_verify.py), [frozen tests](../dev/cursorboost_eval.py), [scoring](../dev/cursordip_scores.py), [first moves](../dev/cursordip_openings.py) and [viewer](../dev/cursordip_media.py).
- One seed per schedule. The same layout and light seeds (43701 and 43702) can yield different live games after moves diverge. The same open tests were reused across checkpoints. The closed exam stayed sealed.
- The number of changed updates depends on how often the agent succeeds. Both the timing and the average rate change. This experiment cannot establish how much either effect contributes on its own.

A clean export of `exp/vm-00428` matched the source manifest and passed 295 tests. It checked the starting state and reconstructed 100,000 decisions, including successful clicks, rate changes and renewals. It recomputed Dip’s first 20 and last Adam updates and checked sampled forecasts. It regenerated unassisted empty and blocked gameplay, scores, chart, viewer and video byte for byte from the saved trajectories and checkpoints. This check did not repeat full training.

## Next

Try a constant rate of 0.000002845305, the time average of Dip’s nominal rates, from the same practice checkpoint. This would help separate the effect of lowering the average rate from the effect of timing the change around a hit. Check the rightward openings and empty games by 12k. A later comparison could limit the slowdown to the successful update itself so the following target starts at the usual rate.
