# vm-00430 · Does the timing of a weaker teacher penalty matter?

**Complete · 2026-12-24.** Source `exp/vm-00430` · [Plan](../tasks/00445-mean-penalty.md) · [Reproduce](Makefile) · [Previous experiment](../00429-teachers/README.md)

**The constant penalty preserved the original game and recovered most of Reward’s final performance.** Mean and Reward both kept all 180 empty games and all 46 original obstacle wins. At 100k Reward solved 195 obstacle games against Mean’s 188. Its clearest advantage came earlier, at 50k, when it solved 36 more games. Neither schedule met the planned test for a lasting advantage over the other.

[Compare all four runs](/home/user/data/research/visual-motor-agent/exp_00430/comparison.html) · [Watch the video](/home/user/data/research/visual-motor-agent/exp_00430/videos/forecast.mp4) · [Scores and matched layouts](/home/user/data/research/visual-motor-agent/exp_00430/summary.json)

![Live success and unassisted games over 100,000 decisions](images/accuracy.png)

## What changed

In vm-00429, Reward reduced the cost of predicting something different from its teacher after a successful click. Its student solved 36 more obstacle games than Slow at 100k. A simpler explanation is that Reward had more freedom to change throughout training.

We trained **one new student, Mean**, with the same average penalty at every step. The [trainer](../dev/cursormean_train.py) checked the archived coefficients before starting. Reward used 0.1 for 47,606 updates and 1 for 52,394, giving (47,606 × 0.1 + 52,394) / 100,000 = **0.571546**.

| Student | Penalty on disagreement | Source |
| --- | --- | --- |
| Control | No teacher | vm-00429 |
| Slow | 1 throughout | vm-00429 |
| Reward | 0.1 at a confirmed hit and for three more updates, otherwise 1 | vm-00429 |
| Mean | 0.571546 throughout, independent of hits | vm-00430 |

All four runs start from the same [100,000 demonstrations](../00423-visible-practice/README.md), with the same Transformer weights, Adam moments and step count. Each gets 100,000 further decisions on the RTX 3090. The encoder and decoder stay frozen. There is one dense Adam update per decision at 0.000003. There is no training replay or teacher control of the cursor.

The student sees 24 frames and predicts eight. During play it chooses the brightest command square averaged over the first four predicted frames, after subtracting 0.18 times a fading visit count for known destinations. The count halves every four decisions. The world supplies the executed command with a noisy lit square, then the real board. A successful click refreshes the target and obstacle. Twelve unsuccessful decisions cause a reset.

The student minimizes mean squared error against the observed event in both latent space and pixels. A teacher adds the same two errors against its forecast of that event from the same history. After each update the teacher moves 0.01% toward the updated student, with a half-life near 6,931 decisions. In Reward another hit renews the window. In Mean a hit never changes the coefficient.

## Playing while learning

Success is the number of successful clicks divided by attempts resolved by a hit or timeout. The last 10k are part of the second half.

| Student | Hits / resolved | First 50k | Second 50k | Last 10k |
| --- | --- | --- | --- | --- |
| Control | 7,282/11,542 (63.1%) | 4,760/6,259 (76.1%) | 2,522/5,283 (47.7%) | 247/941 (26.2%) |
| Slow | 12,437/14,243 (87.3%) | 5,985/6,997 (85.5%) | 6,452/7,246 (89.0%) | 1,277/1,443 (88.5%) |
| Reward | 12,464/14,280 (87.3%) | 6,046/7,037 (85.9%) | 6,418/7,243 (88.6%) | 1,265/1,441 (87.8%) |
| Mean | 12,323/14,237 (86.6%) | 5,986/7,010 (85.4%) | 6,337/7,227 (87.7%) | 1,262/1,441 (87.6%) |

Reward’s lead over Mean was 0.73 percentage points overall. In the final 10k the difference was three clicks in 1,441 attempts. Mean and Reward executed the same first 322 commands. Mean and Slow shared 175. The live percentages describe separate histories after those points.

<details>
<summary>All intervals and interventions during play</summary>

| Through | Control | Slow | Reward | Mean |
| --- | --- | --- | --- | --- |
| 10k | 923/1,243 (74.3%) | 1,141/1,372 (83.2%) | 1,130/1,364 (82.8%) | 1,130/1,362 (83.0%) |
| 20k | 974/1,269 (76.8%) | 1,213/1,405 (86.3%) | 1,222/1,415 (86.4%) | 1,220/1,415 (86.2%) |
| 30k | 1,014/1,277 (79.4%) | 1,221/1,415 (86.3%) | 1,222/1,414 (86.4%) | 1,202/1,405 (85.6%) |
| 40k | 943/1,236 (76.3%) | 1,183/1,395 (84.8%) | 1,220/1,418 (86.0%) | 1,200/1,409 (85.2%) |
| 50k | 906/1,234 (73.4%) | 1,227/1,410 (87.0%) | 1,252/1,426 (87.8%) | 1,234/1,419 (87.0%) |
| 60k | 888/1,227 (72.4%) | 1,272/1,437 (88.5%) | 1,288/1,450 (88.8%) | 1,258/1,444 (87.1%) |
| 70k | 703/1,136 (61.9%) | 1,288/1,448 (89.0%) | 1,270/1,443 (88.0%) | 1,257/1,440 (87.3%) |
| 80k | 375/1,002 (37.4%) | 1,330/1,467 (90.7%) | 1,330/1,472 (90.4%) | 1,314/1,472 (89.3%) |
| 90k | 309/977 (31.6%) | 1,285/1,451 (88.6%) | 1,265/1,437 (88.0%) | 1,246/1,430 (87.1%) |
| 100k | 247/941 (26.2%) | 1,277/1,443 (88.5%) | 1,265/1,441 (87.8%) | 1,262/1,441 (87.6%) |

Recovery counts wins among attempts with a collision. Path blocked counts wins among attempts with a block on the usual horizontal-first route. Overrides count individual commands changed by the visit rule.

| Student | Timeouts | Wrong clicks | Collisions | Recovered | Path blocked | Overrides |
| --- | --- | --- | --- | --- | --- | --- |
| Control | 4,260 | 2,096 | 4,628 | 1,912/3,708 | 3,027/5,827 | 8,422 |
| Slow | 1,806 | 1,653 | 6,802 | 4,055/5,744 | 5,335/7,139 | 9,949 |
| Reward | 1,816 | 1,486 | 6,340 | 3,668/5,351 | 5,349/7,164 | 8,834 |
| Mean | 1,914 | 1,329 | 6,314 | 3,579/5,294 | 5,215/7,114 | 8,881 |

</details>

## Students acting alone

No learning, teacher or visit penalty is active. Each empty game requires two consecutive targets. Each obstacle game requires one click within 12 decisions. The 144 forced detours are a subset of 360 obstacle games. In 36 pairs of other layouts, moving the block changes the correct first step. Both layouts must be solved in three decisions to earn a pair.

**Each cell reads Control / Slow / Reward / Mean.**

| Decisions | Empty (180) | Obstacles (360) | Detours (144) | Three-turn pairs (36) |
| --- | --- | --- | --- | --- |
| 0 | 180 / 180 / 180 / 180 | 46 / 46 / 46 / 46 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |
| 500 | 178 / 180 / 180 / 180 | 54 / 50 / 50 / 50 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |
| 3k | 161 / 180 / 180 / 180 | 80 / 50 / 52 / 51 | 7 / 0 / 0 / 1 | 0 / 0 / 0 / 0 |
| 6k | 159 / 180 / 180 / 180 | 74 / 51 / 63 / 72 | 3 / 0 / 1 / 1 | 0 / 0 / 0 / 0 |
| 12k | 159 / 180 / 180 / 180 | 79 / 54 / 67 / 76 | 8 / 0 / 1 / 0 | 4 / 0 / 0 / 0 |
| 25k | 159 / 180 / 180 / 180 | 87 / 94 / 104 / 113 | 10 / 1 / 2 / 2 | 4 / 0 / 0 / 3 |
| 50k | 137 / 180 / 180 / 180 | 91 / 108 / 155 / 119 | 22 / 1 / 24 / 5 | 0 / 8 / 7 / 6 |
| 75k | 45 / 180 / 180 / 180 | 80 / 131 / 173 / 176 | 20 / 23 / 37 / 37 | 0 / 6 / 6 / 5 |
| 100k | 14 / 180 / 180 / 180 | 53 / 159 / 195 / 188 | 5 / 44 / 46 / 36 | 0 / 4 / 7 / 5 |

**Reward learned some routes earlier. Mean caught up by 75k.** At 50k Reward solved 155 obstacle layouts versus 119 for Mean, including 24 forced detours versus five. On forced detour 47, for example, the block is directly below the start. Reward went around it with Left, Down, Down, Right, Click. Mean kept pressing Down against the block for 12 turns.

At 75k, Mean solved 176 obstacle layouts versus Reward’s 173. They solved **exactly the same 37 forced detours**. Across all 360 obstacle boards the overlap was less complete. They shared 154 wins, with 22 more solved only by Mean and 19 only by Reward.

### Criteria fixed before training

We sought five percentage points more live success. For an unassisted advantage at **both 75k and 100k**, we required 18 additional obstacle wins with no fewer detours and at most nine fewer empty games. Differences below are shown at 75k / 100k. We also checked the absolute targets of 144 empty games and 18 three-turn pairs at both ages.

| Difference | Live (pp) | Obstacles | Detours | Empty | Live target | Unassisted target |
| --- | --- | --- | --- | --- | --- | --- |
| Reward minus Mean | +0.73 | -3 / +7 | +0 / +10 | +0 / +0 | Fail | Fail |
| Mean minus Reward | -0.73 | +3 / -7 | +0 / -10 | +0 / +0 | Fail | Fail |
| Mean minus Slow | -0.76 | +45 / +29 | +14 / -8 | +0 / +0 | Fail | Fail |
| Mean minus Control | +23.46 | +96 / +135 | +17 / +31 | +135 / +166 | Pass | Pass |

The timing question remains open. Neither schedule cleared either threshold against the other. Mean did better than the no-teacher Control on both measures. Against Slow, Mean gained 45 and 29 obstacle wins at the two late checks but lost eight forced detours at the last one. All three students with teachers passed the empty-game target. None reached the paired-route target.

### Keeping and acquiring skills

All students initially solved the same 46 obstacle games. Each cell shows **original wins retained + initially missed layouts solved**. The last columns track the [same layouts](/home/user/data/research/visual-motor-agent/exp_00430/retention.json) across the three late checkpoints.

| Student | 50k | 75k | 100k | All three | At least once |
| --- | --- | --- | --- | --- | --- |
| Control | 46 + 45 | 21 + 59 | 17 + 36 | 17 + 5 | 46 + 88 |
| Slow | 46 + 62 | 46 + 85 | 46 + 113 | 46 + 41 | 46 + 131 |
| Reward | 46 + 109 | 46 + 127 | 46 + 149 | 46 + 93 | 46 + 161 |
| Mean | 46 + 73 | 46 + 130 | 46 + 142 | 46 + 62 | 46 + 157 |

Reward solved 93 new layouts at all three late checks, compared with 62 for Mean. That measure rewards earlier acquisition. Restricting the comparison to the final two checks gives a clearer view of recent retention. Of the 37 forced detours both students solved at 75k, Reward still solved all 37 at 100k and Mean solved 35.

### Which detours worked?

Each direction has 36 targets. The directions are measured relative to the initial cursor. The last two columns track [the same detours](/home/user/data/research/visual-motor-agent/exp_00430/stability.json) between 50k and 75k, then 75k and 100k, and at all three ages out of those won at least once.

| Student at 100k | Up / Down / Left / Right | Shortest | Collision-free | Retained | All / any |
| --- | --- | --- | --- | --- | --- |
| Control | 1 / 0 / 4 / 0 | 3 | 3 | 12 / 4 | 0/31 |
| Slow | 2 / 4 / 24 / 14 | 21 | 23 | 1 / 21 | 0/46 |
| Reward | 0 / 3 / 30 / 13 | 29 | 29 | 23 / 37 | 23/47 |
| Mean | 0 / 2 / 22 / 12 | 20 | 20 | 5 / 35 | 5/38 |

At 100k Reward solved every detour Mean solved, plus ten others. Both still failed all upward detours. Mean clicked immediately in all 188 games where it reached the target with a turn left and made 48 wrong clicks, compared with 150 for Reward. Finding a route remained the main obstacle.

The [viewer](/home/user/data/research/visual-motor-agent/exp_00430/comparison.html) can replay this example. We chose the first numbered forced detour Reward solved and Mean missed at 100k. The letters U, D, L, R and C mean up, down, left, right and click.

- On detour **1**, the goal is right of the cursor. Reward succeeds with `RURURUDRRUC`. Mean times out with `RURURURURURU`.

<details>
<summary>Matched gains and losses, clicks and first moves</summary>

Each cell shows wins unique to the first student / unique to the second on identical questions.

| Check | Comparison | Obstacles | Detours | Empty |
| --- | --- | --- | --- | --- |
| 75k | Reward vs Mean | +19 / −22 | +0 / −0 | +0 / −0 |
| 75k | Mean vs Slow | +60 / −15 | +18 / −4 | +0 / −0 |
| 75k | Mean vs Control | +105 / −9 | +19 / −2 | +135 / −0 |
| 100k | Reward vs Mean | +26 / −19 | +10 / −0 | +0 / −0 |
| 100k | Mean vs Slow | +45 / −16 | +2 / −10 | +0 / −0 |
| 100k | Mean vs Control | +143 / −8 | +36 / −5 | +166 / −0 |

An [opportunity](/home/user/data/research/visual-motor-agent/exp_00430/arrivals.json) means reaching a target with a turn left to click. Wrong clicks are divided by turns away from the goal. [Opening commands](/home/user/data/research/visual-motor-agent/exp_00430/openings.json) show left and right starts on the 75 empty layouts with a first goal to the right, followed by left starts across all obstacle games.

| At 100k | Immediate / opportunities | Delayed | Wrong / away | Left / right on rightward goals | Obstacle left starts |
| --- | --- | --- | --- | --- | --- |
| Control | 53/55 | 0 | 152/3,871 | 41 / 34 | 265 |
| Slow | 159/161 | 0 | 182/3,068 | 0 / 75 | 146 |
| Reward | 195/197 | 0 | 150/2,835 | 0 / 75 | 152 |
| Mean | 188/188 | 0 | 48/2,876 | 0 / 75 | 148 |

</details>

## How much did disagreement cost?

We split each student’s own history into successful clicks, subsequent non-hits within three decisions of a click, and everything else. Renewals count once as hits. Each of the three middle columns shows **decision count / mean disagreement**. The last columns show the mean weighted loss actually added and what multiplying those same disagreements by 0.571546 would cost. All losses are multiplied by one million for readability.

| Student | Hit | Following | Outside | Actual | Uniform |
| --- | --- | --- | --- | --- | --- |
| Slow | 12,437 / 8.2 | 35,027 / 104.2 | 52,536 / 165.3 | 124.4 | 71.1 |
| Reward | 12,464 / 13.0 | 35,142 / 152.2 | 52,394 / 201.7 | 111.2 | 91.9 |
| Mean | 12,323 / 10.8 | 34,750 / 148.1 | 52,927 / 230.8 | 100.0 | 100.0 |

**Equal average coefficients did not make the two objectives equivalent.** In Reward, the discounted windows covered 47.6% of decisions but only 34.3% of the raw disagreement. The hit updates themselves accounted for just 1.0% of disagreement. Most of the discount therefore affected the three later updates, often with a new target on the board.

Applying a constant 0.571546 to Reward’s own logged forecasts would give an average added loss of 91.9 per million. The actual value was 111.2 per million, 21.0% higher. Reward kept the stronger penalty on decisions where its forecasts tended to differ more from the teacher’s.

This [calculation](../dev/cursormean_timing.py) holds logged forecasts fixed. It cannot predict how different updates would have changed later moves or gradients. [Timing data](/home/user/data/research/visual-motor-agent/exp_00430/timing.json).

### What the teacher learned

Each cell reads **student / teacher** in separate tests on the same layouts. [Teacher scores](/home/user/data/research/visual-motor-agent/exp_00430/all_teachers.json).

| Decisions | Run | Empty | Obstacles | Detours | Three-turn pairs |
| --- | --- | --- | --- | --- | --- |
| 50k | Slow | 180 / 180 | 108 / 112 | 1 / 2 | 8 / 1 |
| 50k | Reward | 180 / 180 | 155 / 123 | 24 / 8 | 7 / 3 |
| 50k | Mean | 180 / 180 | 119 / 102 | 5 / 0 | 6 / 6 |
| 75k | Slow | 180 / 180 | 131 / 125 | 23 / 10 | 6 / 7 |
| 75k | Reward | 180 / 180 | 173 / 165 | 37 / 32 | 6 / 6 |
| 75k | Mean | 180 / 180 | 176 / 144 | 37 / 20 | 5 / 6 |
| 100k | Slow | 180 / 180 | 159 / 139 | 44 / 28 | 4 / 4 |
| 100k | Reward | 180 / 180 | 195 / 188 | 46 / 44 | 7 / 6 |
| 100k | Mean | 180 / 180 | 188 / 178 | 36 / 34 | 5 / 6 |

Mean’s teacher kept the original game and progressed from zero forced detours at 50k to 34 at 100k. It finished two detours behind its student. Reward’s teacher also finished two behind its student, at 44.

## Scope and reproduction

We used one seed combination, layout seed 43701 and light seed 43702. The open tests use the same boards and command lighting. Once actions diverge, students can encounter different training boards. Reward changes the timing and variability of the penalty together. A single run per student cannot isolate seed effects or establish equivalence. The closed exam stayed sealed.

Run the [Makefile](Makefile) from this folder with the project CPU and GPU Python environments, one RTX 3090 at PCI index 0 and the vm-00222, vm-00423 and vm-00429 data folders. The output must be fresh. Only Mean is trained.

```bash
export OUT="$(mktemp -d)"
make test run
```

The [data folder](/home/user/data/research/visual-motor-agent/exp_00430/) contains the new checkpoints, optimizer samples, live history, forecasts, tests, replay and source hashes. The [audit](../dev/cursormean_verify.py) checks the schedule, actions and selected student and teacher updates. [Scoring](../dev/cursormean_scores.py) matches layouts and reads the archived controls.

A [clean copy of the tag](/home/user/data/research/visual-motor-agent/exp_00430/tag-verification.log) passed 401 tests, the action audits and sampled optimizer checks. Starting with saved trajectories and checkpoints, it reproduced all forecasts, scores, graphics, HTML and video byte for byte. This verification did not repeat the full training.

## Next

Repeat the paired Mean and Reward comparison on a second layout and lighting seed. Keep Mean at 0.571546 to test whether the setting transfers and report the new Reward schedule’s actual average. Check whether the 50k lead repeats separately from the two late checks. If a lead recurs, compare Reward with a schedule whose discount windows are unrelated to its own clicks, preserving the coefficient range and frequency. That would separate the timing of success from variation in the penalty.
