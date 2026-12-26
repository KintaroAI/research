# 00475 · Can four imagined actions improve navigation?

**Complete · 2026-12-26.** Source `exp/vm-00475` · [Plan](../tasks/00490-dream-planner.md) · [Reproduce](Makefile)

**Four-move search helped at a distance but solved only 83 of 288 mazes.** It gained 17 solves and 16 shortest finishes over one-step planning. The failure mode was persistent. Every timeout involved a repeated state, at which point a deterministic planner relying on the current board alone kept making the same choice.

[Compare actual routes](/home/user/data/research/visual-motor-agent/exp_00475/comparison.html) · [Video](/home/user/data/research/visual-motor-agent/exp_00475/videos/forecast.mp4) · [Scores](/home/user/data/research/visual-motor-agent/exp_00475/summary.json)

![One move compared with a search over 256 paths](images/accuracy.png)

| Horizon | Solved | Shortest | Timeouts | Blocked moves | Decisions |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 66 | 65 | 222 | 6,080 | 7,983 |
| 4 | 83 | 81 | 205 | 4,308 | 7,758 |

On the same 288 starts, four moves [gained 46 solves](/home/user/data/research/visual-motor-agent/exp_00475/comparison.html#1/1) and [lost 29](/home/user/data/research/visual-motor-agent/exp_00475/comparison.html#2/1). Of its 205 timeouts, 153 involved pushing into a wall or edge and 52 revisited a state without a stationary step. The one-step counts were 203 and 19. We checked successive state IDs and repeated positions in the stored trajectories. The [earlier imitation student](../00471-dream-lessons/README.md) solved all 288 with 248 shortest. It had different training, history and command generation. This planner falls far short of that reference.

## Are individual choices better?

Optimal first moves below reduce shortest distance by one. Both planners could issue any of the four directions. The choice subsets are the same as [vm472](../00472-code-distance/README.md), including cases with at least one good and one bad legal neighbor. Sets overlap.

| States | Count | One move | Four moves |
| --- | ---: | ---: | ---: |
| All off goal | 7,674 | 6,463 | 6,286 |
| All more than four away | 5,306 | 4,220 | 4,481 |
| Choices | 6,540 | 5,488 | 5,320 |
| Choices more than four away | 4,465 | 3,524 | 3,726 |
| Required detours | 925 | 628 | 681 |

Four-move search gained 507 optimal choices beyond four moves and lost 305, improving from 78.9% to 83.4%. It passed the relative screen on distant choices, shortest routes and solves. It also lost ground overall. Near the goal, on the 2,075 choice positions within four moves, optimal choices fell from 1,964 to 1,594.

One-step planning claimed 307 arrivals across all off-goal states, of which 249 were real. Four-step planning claimed 1,355, of which 1,115 were real. We replayed the chosen plan in the simulator through the claimed step. Actual gameplay replanned after every movement. [A false arrival](/home/user/data/research/visual-motor-agent/exp_00475/comparison.html#4/1) means the value head assigned a high probability of zero distance when replay did not reach the goal. Every forecast of the first executed movement decoded to the correct board, 7,917 of 7,917 for one step and 7,675 of 7,675 for four. This check excludes clicks and later unexecuted movement forecasts.

## What the planner had access to

The [planner](../dev/navplan.py) received frozen codes from [vm473](../00473-latent-dreams/README.md). Its dynamics model took a direction and predicted a new code. The [vm474 head](../00474-route-value/README.md) scored these predicted codes. We tried four moves individually or all 256 length-four sequences. An estimated probability above 50% of zero remaining distance gave priority to the earliest such arrival. Otherwise the lowest expected final distance won. Ties used Up, Down, Left, Right order. No wall masks, real successor boards or distances went into the search.

We batched all reachable observations into a stationary policy table. We executed the selected first direction, got the real resulting observation, then used the same policy again. Visible overlap triggered a supplied Click command within the 32-decision budget. This tests movement planning only. There was no training, extra history or closed exam. The cost head was originally trained with solver labels. The gallery shows selected successes and failures.

A preliminary GPU run using TF32 exceeded the CPU cost tolerance at one sampled action. We kept the check unchanged and reran inference with IEEE float32 convolutions and matrix products. The maximum sampled cost discrepancy dropped from about 0.20 to below 0.0002 moves. The four-step solve count changed from 81 to 83. The table reports the verified IEEE run.

[Verification](../dev/navplan_verify.py) independently enumerates 16 sample searches per horizon, checks 96 forecast images per horizon and replays actions, claims and counts. Run `make test run OUT=/tmp/vm475-copy` with vm451, vm473 and vm474 available. [Configuration](/home/user/data/research/visual-motor-agent/exp_00475/config.json) · [Archive hashes](/home/user/data/research/visual-motor-agent/exp_00475/SHA256RESULT)

A [clean copy of the tag](/home/user/data/research/visual-motor-agent/exp_00475/tag-verification.log) passed 94 tests, the media tests and independent CPU checks. It reproduced the experiment, scores, viewer, chart and video byte for byte.

## Next

Keep the planner fixed and change how its visual representation learns. Recheck the forecast ceiling, route cost and deadlocks. A separate future test could remember recently visited positions to break loops.
