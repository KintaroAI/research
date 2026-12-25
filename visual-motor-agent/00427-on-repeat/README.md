# vm-00427 · Does sampling only after a repeated board help?

**Complete · 2026-12-24.** Source `exp/vm-00427` · [Plan](../tasks/00442-on-repeat.md) · [Reproduce](Makefile) · [Previous experiment](../00426-temperature/README.md)

**Sampling only on familiar boards kept the original game longer than Adaptive, but the advantage mostly disappeared by 100k.** Repeat solved 153 empty games at 75k and 67 at 100k. Adaptive went from 102 to 63. Both achieved 74.2% success over the full training run. When tested without assistance at 100k, Repeat solved 106 obstacle games against 119 for Adaptive and 123 for deterministic Trace. Repeat missed both planned goals.

[Try the interactive replay](/home/user/data/research/visual-motor-agent/exp_00427/comparison.html) · [Watch the video](/home/user/data/research/visual-motor-agent/exp_00427/videos/forecast.mp4) · [Scores and matched layouts](/home/user/data/research/visual-motor-agent/exp_00427/summary.json)

![Success during play and in unassisted tests](images/accuracy.png)

## One change to the action rule

Could the agent keep its practiced moves by sampling only when it appeared stuck? We trained **Repeat** for 100,000 decisions and compared it with two archived runs. All three started from the same predictor and Adam state after [100,000 demonstrated decisions](../00423-visible-practice/README.md). The demonstrations showed an obstacle away from the path. The agent had to discover detours on its own.

| Run | Action selection during learning |
| --- | --- |
| [Trace](../00425-eligibility/README.md) | Take the highest adjusted score. |
| [Adaptive](../00426-temperature/README.md) | Always sample. Start at 0.01, raise temperature by 0.02 after a repeated board and lower it by 0.01 after an unfamiliar board. Stay within 0.01–0.05. |
| Repeat | Start greedy. If the previous action returned to any board already visited on this attempt, sample at 0.05. Return to greedy immediately after a new board, success or timeout. |

A board repeats if the same cursor, target and block appear again. This includes hitting a wall, bumping into the obstacle, clicking in the wrong place and retracing a path. The controller uses the observed image history. It has no distance or route labels.

The Transformer sees 24 frames and predicts eight. For each command, the controller averages its predicted square brightness over the first four frames. It subtracts 0.18 times the fading visit count of that command’s known destination, with a four-decision half-life. Greedy play uses this adjusted winner. Sampling uses softmax of the five adjusted scores divided by temperature.

The world shows the chosen command on a noisy square and supplies the actual board. The agent learns once per decision at 0.000003, with frozen vision and no replay. A successful click adds half the weighted mean of prior movement gradients to the current gradient. The trace multiplies prior contributions by 0.75 each decision. Only moves that displaced the cursor contribute. Each attempt ends on success or after 12 unsuccessful decisions, clearing the movement trace and the controller’s visit history.

## Playing while learning

The denominator counts attempts resolved in that interval. The final 10k are part of the second half. The first table’s last column counts successful clicks and resolved attempts when the obstacle started on the usual horizontal-first path.

| Schedule | Hits / resolved | Timeouts | Wrong clicks | Collisions | Changed vs brightest | Path blocked |
| --- | --- | --- | --- | --- | --- | --- |
| Trace | 8,960/12,371 (72.4%) | 3411 | 4982 | 5686 | 7962 | 3,543/6,212 |
| Adaptive | 9,465/12,760 (74.2%) | 3295 | 2163 | 4240 | 9563 | 3,983/6,449 |
| Repeat | 9,298/12,531 (74.2%) | 3233 | 4184 | 5090 | 11216 | 3,744/6,314 |

| Run | First 50k | Second 50k | Final 10k |
| --- | --- | --- | --- |
| Trace | 4,773/6,312 (75.6%) | 4,187/6,059 (69.1%) | 726/1,159 (62.6%) |
| Adaptive | 5,620/6,783 (82.9%) | 3,845/5,977 (64.3%) | 543/1,075 (50.5%) |
| Repeat | 5,050/6,425 (78.6%) | 4,248/6,106 (69.6%) | 683/1,165 (58.6%) |

Repeat finished 338 more targets than Trace in the same number of decisions. Adaptive finished 167 more than Repeat despite almost identical overall success per attempt. The ordering changed as training progressed. Repeat did better than Adaptive in the second half and final 10k, but ended below Trace in the final 10k. Each control had one unresolved attempt at the end. All of Repeat’s attempts finished.

<details>
<summary>Success in each 10,000-decision interval</summary>

| Through | Trace | Adaptive | Repeat |
| --- | --- | --- | --- |
| 10k | 987/1,285 (76.8%) | 1,065/1,332 (80.0%) | 991/1,287 (77.0%) |
| 20k | 965/1,275 (75.7%) | 1,143/1,361 (84.0%) | 982/1,282 (76.6%) |
| 30k | 977/1,264 (77.3%) | 1,132/1,351 (83.8%) | 1,039/1,292 (80.4%) |
| 40k | 915/1,236 (74.0%) | 1,165/1,382 (84.3%) | 1,023/1,291 (79.2%) |
| 50k | 929/1,252 (74.2%) | 1,115/1,357 (82.2%) | 1,015/1,273 (79.7%) |
| 60k | 903/1,228 (73.5%) | 955/1,290 (74.0%) | 944/1,246 (75.8%) |
| 70k | 935/1,261 (74.1%) | 894/1,263 (70.8%) | 1,010/1,295 (78.0%) |
| 80k | 843/1,226 (68.8%) | 819/1,211 (67.6%) | 890/1,230 (72.4%) |
| 90k | 780/1,185 (65.8%) | 634/1,138 (55.7%) | 721/1,170 (61.6%) |
| 100k | 726/1,159 (62.6%) | 543/1,075 (50.5%) | 683/1,165 (58.6%) |

</details>

## Did the agent get unstuck?

For this [supplementary count](/home/user/data/research/visual-motor-agent/exp_00427/escapes.json), take the first repeated board with a turn left in each completed attempt. Each percentage uses that run’s number of such attempts. An escape means reaching any previously unseen board on the attempt or clicking the target. A longer loop can escape later, and an escape can still end in timeout.

| Run | Attempts with a response | Sample changed it | Escaped immediately | Escaped by end | Clicked target |
| --- | --- | --- | --- | --- | --- |
| Trace | 7,593 | 0 (0.0%) | 4,789 (63.1%) | 7,367 (97.0%) | 4,188 (55.2%) |
| Adaptive | 6,865 | 823 (12.0%) | 4,627 (67.4%) | 6,668 (97.1%) | 3,571 (52.0%) |
| Repeat | 7,038 | 1,618 (23.0%) | 3,939 (56.0%) | 6,791 (96.5%) | 3,815 (54.2%) |

Repeat changed the first response almost twice as often as Adaptive, yet escaped immediately in a smaller fraction of attempts. All three rules eventually escaped on more than 96% of attempts with a response available. Only about half of these attempts ended in a successful click. Finding a new position alone is a poor measure of progress toward the target.

### How often did sampling actually change the move?

Sampling can return the same action that greedy play would have chosen. The following counts cover all 100,000 decisions, including later returns within each attempt. A collision retry means immediately repeating the command that hit the obstacle, within the same attempt.

| Run | Sampling enabled | Different from greedy | Changes / turns after repeats | Changes on other turns | Retried collision | Turns after collisions |
| --- | --- | --- | --- | --- | --- | --- |
| Trace | 0 | 0 | 0 / 24,175 | 0 | 0 | 5543 |
| Adaptive | 100000 | 5218 | 4,975 / 21,943 | 243 | 20 | 4117 |
| Repeat | 22964 | 6240 | 6,240 / 22,964 | 0 | 91 | 4975 |

### Which part of the rule changed the choice?

Repeat switches sampling off on new boards. It also goes straight to 0.05 on the first repeat, when Adaptive is at 0.03. For a [one-step comparison](/home/user/data/research/visual-motor-agent/exp_00427/choices.json), we held each run’s observed boards, predicted scores and uniform draws fixed and applied both rules to those same 100,000 decisions. These counts describe the immediate choice. We cannot infer which alternative would have led to more successes from this comparison alone.

| History | Different commands | After repeats | Other turns |
| --- | --- | --- | --- |
| Adaptive | 977 | 734 | 243 |
| Repeat | 1289 | 975 | 314 |

About three quarters of the disagreements on either history happened after a repeat, when both rules sample. Raising the temperature straight to 0.05 changed more individual choices than switching off sampling on new boards.

### Credit on successful attempts

A sampled movement here means the executed command differed from the adjusted winner and displaced the cursor. The trace adds extra credit only for movements in an attempt that ends in a hit. The last two columns compare the sampled and greedy Click choices on each actual board. They describe what changed immediately, without estimating the future path after a different choice.

| Run | Rewarded / sampled movements | All rewarded movements | Hits with a sampled movement | Hits added / skipped | Wrong clicks added / skipped |
| --- | --- | --- | --- | --- | --- |
| Adaptive | 674 / 3,294 | 48,064 | 619 / 9,465 | 0 / 0 | 1363 / 607 |
| Repeat | 1,034 / 3,763 | 47,854 | 941 / 9,298 | 0 / 0 | 1596 / 605 |

Despite sampling on fewer than a quarter of turns, Repeat overrode the greedy choice more often than Adaptive. It repeated 91 collisions immediately. Greedy play would have retried just one on the very same boards. Of Repeat’s 6,240 changes, 3,763 moved the cursor and 1,034 of those movements received extra credit. Counts give each movement equal weight even though the trace favors more recent ones.

## Frozen tests with all assistance off

**Each cell reads Trace / Adaptive / Repeat.** On identical held-out questions the model chooses the brightest command with learning, familiarity and sampling off. Each obstacle game requires a click in at most 12 decisions. Of the 360 layouts, 144 force a detour. Another 72 form 36 pairs, where both layouts must be solved in three decisions by changing the first move to match the obstacle. An empty game requires two successive clicks.

| Decisions | Obstacles (360) | Detours (144) | Three-turn pairs (36) | Empty pairs (180) |
| --- | --- | --- | --- | --- |
| 0 | 46 / 46 / 46 | 0 / 0 / 0 | 0 / 0 / 0 | 180 / 180 / 180 |
| 500 | 54 / 54 / 54 | 0 / 0 / 0 | 0 / 0 / 0 | 178 / 171 / 180 |
| 3k | 92 / 44 / 54 | 11 / 0 / 0 | 0 / 0 / 0 | 170 / 180 / 180 |
| 6k | 78 / 53 / 48 | 11 / 0 / 0 | 7 / 0 / 0 | 166 / 180 / 180 |
| 12k | 88 / 72 / 55 | 12 / 5 / 0 | 7 / 0 / 0 | 164 / 170 / 170 |
| 25k | 67 / 87 / 52 | 8 / 0 / 0 | 6 / 0 / 0 | 144 / 170 / 165 |
| 50k | 67 / 135 / 88 | 8 / 33 / 10 | 3 / 4 / 6 | 158 / 153 / 160 |
| 75k | 131 / 102 / 116 | 36 / 22 / 28 | 1 / 1 / 6 | 133 / 102 / 153 |
| 100k | 123 / 119 / 106 | 38 / 38 / 35 | 1 / 1 / 2 | 97 / 63 / 67 |

### Criteria set before training

The primary comparison is Repeat against Trace. We sought five percentage points more live successes per resolved attempt. At **both 75k and 100k**, we required at least 18 additional obstacle wins, no drop in forced detour count and at most nine fewer empty games. The paired differences below appear in that order of ages. The Adaptive comparison applies the same thresholds for context. Earlier absolute targets were 18 three-turn pairs and 144 empty games at both checks.

| Difference | Live (pp) | Obstacles | Detours | Empty pairs | Live target | Frozen target |
| --- | --- | --- | --- | --- | --- | --- |
| Repeat minus Trace | +1.77 | -15 / -17 | -8 / -3 | +20 / -30 | Fail | Fail |
| Repeat minus Adaptive | +0.02 | +14 / -13 | +6 / -3 | +51 / +4 | Fail | Fail |

Repeat gained 1.77 percentage points over Trace during play. It trailed Trace by 15 and 17 obstacle wins at the two late checks. Relative to Adaptive it went from 14 more obstacle wins to 13 fewer. The early retention advantage also faded. No schedule met either earlier absolute goal at both ages.

### Which layouts changed?

Each cell counts layouts solved only by Repeat / only by the named comparison run.

| Check | Compared with | Obstacles | Forced detours | Empty pairs |
| --- | --- | --- | --- | --- |
| 75k | Trace | +33 / −48 | +3 / −11 | +33 / −13 |
| 75k | Adaptive | +40 / −26 | +9 / −3 | +51 / −0 |
| 100k | Trace | +27 / −44 | +5 / −8 | +22 / −52 |
| 100k | Adaptive | +30 / −43 | +10 / −13 | +32 / −28 |

We tracked [each detour](/home/user/data/research/visual-motor-agent/exp_00427/stability.json) across the final three checkpoints. Kept counts layouts solved at that age and the preceding check. The last three columns refer to 100k. Direction describes the target relative to the starting cursor. A shortest solution takes the Manhattan distance plus two steps around the block and one click. No bump counts successes without colliding with the obstacle.

| Schedule | Hits at 50k / 75k / 100k | Kept at 75k / 100k | All three | At least once | Final U / D / L / R | Shortest | No bump |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Trace | 8 / 36 / 38 | 0 / 34 | 0 | 44 | 0 / 0 / 30 / 8 | 18 | 26 |
| Adaptive | 33 / 22 / 38 | 20 / 21 | 19 | 48 | 5 / 6 / 27 / 0 | 26 | 30 |
| Repeat | 10 / 28 / 35 | 10 / 25 | 10 | 38 | 0 / 2 / 30 / 3 | 25 | 28 |

Repeat kept all ten detours it solved at 50k. Of its 28 wins at 75k, 25 survived to 100k. Thirty of the final 35 successes were for targets to the left. From 75k to 100k the detour count rose by seven while the empty-game count fell by 86. Success on one class of routes can coexist with deterioration on the original task.

### Did the model reach the target in time?

Opportunity counts obstacle games with a decision left on the target. Immediate and Later separate first-opportunity clicks from later successful clicks. The last column counts wrong clicks across decisions made away from the target.

| Decisions | Model | Opportunity | Immediate | Later | Wrong clicks / turns away |
| --- | --- | --- | --- | --- | --- |
| 50k | Trace | 67 | 67 | 0 | 619/3749 |
| 50k | Adaptive | 135 | 135 | 0 | 473/3261 |
| 50k | Repeat | 88 | 88 | 0 | 861/3590 |
| 75k | Trace | 131 | 131 | 0 | 782/3303 |
| 75k | Adaptive | 102 | 102 | 0 | 532/3508 |
| 75k | Repeat | 116 | 116 | 0 | 839/3427 |
| 100k | Trace | 123 | 123 | 0 | 875/3373 |
| 100k | Adaptive | 119 | 118 | 1 | 174/3410 |
| 100k | Repeat | 108 | 106 | 0 | 619/3476 |

Repeat reached the target with time to click on 108 of 360 final boards and converted 106. Even perfect clicking at those opportunities would have left it behind both controls. Navigation accounts for most of the remaining failures.

## Reproduction and limits

Use the project CPU and GPU environments with the vm-00222, vm-00411, vm-00423, vm-00425 and vm-00426 archives. Run from this folder with a fresh output directory. Training used the 4090 and frozen tests used the 3090 in PCI bus order.

~~~bash
export OUT="$(mktemp -d)"
make test run
~~~

- [Sampler](../dev/cursortemp_train.py), [game and feedback](../dev/cursorblock_train.py) and [movement credit](../dev/cursortrace_train.py). Seeds 43701 and 43702 govern layout draws and light noise. Repeat and Adaptive share uniform draws in command order Up, Down, Left, Right, Click from seed 44101. The draw index advances on every decision, including greedy turns.
- [Audit](../dev/cursortemp_verify.py), [frozen evaluation](../dev/cursortemp_eval.py), [scoring](../dev/cursorrepeat_scores.py), [escape counts](../dev/cursorrepeat_escape.py), [one-step comparison](../dev/cursorrepeat_choices.py) and [viewer](../dev/cursorrepeat_media.py).
- One training seed per rule. Different actions change later games and learning. The groups of attempts with a repeated board can differ in difficulty. The same open tests were reused across checkpoints. The closed exam stayed sealed.

A clean export of `exp/vm-00427` matched the source manifest and passed 270 tests. It checked the starting state and reconstructed 100,000 decisions, including temperatures, draws and movement credit. It recomputed Repeat’s first 20 and last Adam updates and checked sampled forecasts. It regenerated unassisted empty and blocked gameplay, scores, chart, viewer and video byte for byte from the saved trajectories and checkpoints. This check did not repeat full training.

## Next

Test whether learning to imitate exploratory commands contributes to the late decline. Keep the Repeat policy. When a sampled command differs from the adjusted winner, still execute it and learn from the real board, but exclude the command squares from that update’s prediction loss. Keep all other updates and the reward trace. Compare retention at 75k and 100k alongside escape and detour scores. A second seed would be needed to establish how reliably this run’s decline repeats.
