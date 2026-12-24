# vm-00424 · Does briefly raising the learning rate on a successful click help?

**Complete · 2026-12-24.** Source `exp/vm-00424` · [Plan](../tasks/00439-click-boost.md) · [Starting model and control](../00423-visible-practice/README.md) · [Makefile](Makefile)

**The four-update boost made both live play and later unassisted performance worse in this run.** Explorer clicked 35.0% of resolved live targets with the boost versus 65.6% at the constant rate. At 100k, with exploration and learning disabled, it solved 60 of 360 obstacle games versus 114 and retained 7 of 180 empty-board pairs versus 45.

[Explore the decisions](/home/user/data/research/visual-motor-agent/exp_00424/comparison.html) · [Watch both models](/home/user/data/research/visual-motor-agent/exp_00424/videos/forecast.mp4) · [Counts and paired tests](/home/user/data/research/visual-motor-agent/exp_00424/summary.json)

![Live success and held-out games across the two learning schedules](images/accuracy.png)

## One change to Explorer

Both runs began at the end of 100,000 demonstrations in vm-00423. The gray block was visible but always off the taught path. No detour was demonstrated. Both used the same Transformer, Adam moments and clock, frozen vision, 24-frame history and eight-frame forecast. Constant is the archived Explorer run. Boost started from the identical state before autonomous play.

Explorer uses the five command squares in its first four predicted frames. It subtracts 0.18 times the fading visit count for previously observed outcomes before choosing a move. Counts have a four-decision half-life and clear when the target changes. The world confirms the executed move and shows the actual board. Each decision produces one dense Adam update on the observed sequence, without replay or teacher corrections.

Constant used 0.000003 throughout. After the world confirmed a click on the target, Boost used **0.0000045 for that update and the next three**. Another success renewed the four updates. The rate never stacked. Success did not influence the selection of the move that earned it. The new target and obstacle appeared immediately on a correct click. A timeout reset the board after 12 unsuccessful decisions. The same random seeds controlled layouts (43701) and lights (43702). Once choices diverged the two runs could see different games.

## During autonomous play

| Measure | Constant | Boost |
| --- | --- | --- |
| Successful clicks per resolved target | 7,602/11,588 (65.6%) | 3,462/9,893 (35.0%) |
| Timeouts | 3986 | 6431 |
| Clicks away from target | 2992 | 1027 |
| Block collisions | 4961 | 3192 |
| Wall strikes | 5252 | 3675 |
| Explorer overrides | 8039 | 5531 |
| Hits when the usual route was blocked | 3,105/5,786 | 1,310/4,920 |
| Hits on attempts with a collision | 1,896/3,947 | 1,004/2,767 |

Of 100,000 Boost updates, 13,520 used the higher rate. Of these, 3,462 trained on a successful click itself and 10,058 on subsequent decisions without a hit, including 52 incorrect clicks. There were 218 renewals during a previous boost. The mean rate was 0.000003203, 6.76% above Constant. A hit never raised the rate retroactively on the moves leading to that hit. Adam still carried its history of gradients.

The live difference was -30.61 percentage points against a planned gain of five. Each interval below covers the preceding 10,000 decisions and counts a target when clicked or timed out. A click in the wrong place uses one turn.

| Through | Constant hits | Boost hits | Constant wrong clicks | Boost wrong clicks |
| --- | --- | --- | --- | --- |
| 10k | 927/1,245 (74.5%) | 905/1,236 (73.2%) | 182 | 185 |
| 20k | 973/1,268 (76.7%) | 554/1,081 (51.2%) | 109 | 111 |
| 30k | 996/1,265 (78.7%) | 462/1,035 (44.6%) | 113 | 83 |
| 40k | 979/1,258 (77.8%) | 343/995 (34.5%) | 105 | 52 |
| 50k | 844/1,178 (71.6%) | 256/949 (27.0%) | 56 | 116 |
| 60k | 686/1,129 (60.8%) | 177/917 (19.3%) | 217 | 70 |
| 70k | 634/1,091 (58.1%) | 165/909 (18.2%) | 439 | 62 |
| 80k | 646/1,087 (59.4%) | 202/928 (21.8%) | 329 | 50 |
| 90k | 471/1,036 (45.5%) | 200/923 (21.7%) | 574 | 136 |
| 100k | 446/1,031 (43.3%) | 198/920 (21.5%) | 868 | 162 |

## Unassisted tests

**Each cell shows Constant / Boost.** Both predictors were frozen and Explorer's action penalty was off. Identical starts and lights were used at every checkpoint. Each of 360 reserved obstacle games allows 12 turns. Of these, 144 force a detour. A clean detour avoids hitting the block. The 36 diagonal pairs require a click in three turns on both placements. The 180 empty-board games require both successive targets.

| Decisions | Obstacles (360) | Detours (144) | Clean detours | Three-turn pairs (36) | Empty pairs (180) |
| --- | --- | --- | --- | --- | --- |
| 0 | 46 / 46 | 0 / 0 | 0 / 0 | 0 / 0 | 180 / 180 |
| 500 | 54 / 54 | 0 / 0 | 0 / 0 | 0 / 0 | 178 / 178 |
| 3k | 80 / 89 | 7 / 7 | 1 / 6 | 0 / 0 | 161 / 170 |
| 6k | 76 / 80 | 4 / 6 | 1 / 3 | 0 / 3 | 159 / 158 |
| 12k | 80 / 40 | 9 / 0 | 8 / 0 | 5 / 0 | 159 / 56 |
| 25k | 80 / 28 | 8 / 2 | 6 / 2 | 5 / 0 | 159 / 45 |
| 50k | 131 / 8 | 51 / 0 | 32 / 0 | 1 / 0 | 124 / 12 |
| 75k | 125 / 38 | 44 / 10 | 28 / 6 | 0 / 0 | 92 / 7 |
| 100k | 114 / 60 | 31 / 11 | 15 / 6 | 0 / 0 | 45 / 7 |

At both 75k and 100k we looked for 18 additional obstacle wins, at least as many successful detours and at most nine fewer empty pairs. The earlier absolute targets were 18 successful three-turn pairs and 144 complete empty games at both checks.

| Decisions | Test | Both | Only Constant | Only Boost | Neither |
| --- | --- | --- | --- | --- | --- |
| 75k | Obstacles | 20 | 105 | 18 | 217 |
| 75k | Detours | 4 | 40 | 6 | 94 |
| 75k | Empty pairs | 7 | 85 | 0 | 88 |
| 100k | Obstacles | 43 | 71 | 17 | 229 |
| 100k | Detours | 6 | 25 | 5 | 108 |
| 100k | Empty pairs | 6 | 39 | 1 | 134 |

Boost solved nine more obstacle games at 3k. By 12k it solved 40 fewer. Boost missed the inference target and both safeguards at each late reading. Neither model met either absolute goal. At 100k, Boost solved 17 obstacle games that Constant missed, while Constant solved 71 that Boost missed. Of the 144 forced detours, Constant solved 11 with the target above and 20 with it to the left. Boost solved five up and six left. Neither solved one to the right or down. Constant used a shortest path on 15 detours and Boost on none.

## Navigation versus clicking

This extra check uses the existing 360 obstacle games. Opportunity counts games where at least one turn began on the target. Reaching it at the end of turn 12 leaves no time to click. Immediate and Later count clicks on the first available turn or a later one. The last column counts wrong clicks across all decisions that started away from the target. The two agents can reach different positions, so these conditional counts alone cannot establish why behavior changed.

| Decisions | Model | Opportunity | Immediate | Later | Wrong clicks / turns away |
| --- | --- | --- | --- | --- | --- |
| 0 | Constant | 46 | 46 | 0 | 130/3906 |
| 0 | Boost | 46 | 46 | 0 | 130/3906 |
| 3k | Constant | 80 | 80 | 0 | 251/3680 |
| 3k | Boost | 89 | 89 | 0 | 210/3560 |
| 12k | Constant | 80 | 80 | 0 | 209/3632 |
| 12k | Boost | 41 | 40 | 0 | 213/3971 |
| 50k | Constant | 131 | 131 | 0 | 615/3414 |
| 50k | Boost | 10 | 8 | 0 | 283/4238 |
| 75k | Constant | 125 | 125 | 0 | 703/3408 |
| 75k | Boost | 41 | 38 | 0 | 200/4042 |
| 100k | Constant | 114 | 114 | 0 | 1062/3419 |
| 100k | Boost | 62 | 60 | 0 | 254/3847 |

At 50k the control arrived with time to click in 131 games and immediately clicked on all 131. Boost arrived with time in only ten and immediately clicked in eight. Even perfect clicking on those ten arrivals would have left a gap of 121 games. At this checkpoint most of the deficit was in navigation.

At 100k Boost clicked immediately in 60 of 62 opportunities, compared with 114 of 114 for Constant. Boost made fewer wrong clicks while away from the goal, but that was outweighed by fewer chances to click successfully.

## Checks and limits

The [training loop](../dev/cursorblock_train.py) updates a device scalar for the [schedule](../dev/cursorboost_train.py) so the captured CUDA graph sees each rate. The [independent audit](../dev/cursorboost_verify.py) reconstructs decisions and checks rate timing from actual hits. The [frozen evaluation](../dev/cursorboost_eval.py) compares all starting predictions against the archived run. The [scorer](../dev/cursorboost_scores.py) checks gameplay and records successes lost or gained on each layout. The [arrival check](../dev/cursorboost_arrival.py) separates approaching the target from clicking. The [viewer](../dev/cursorboost_media.py) shows the applied rate on live turns.

One starting checkpoint, one seed and one continuation per schedule. The same open games were read repeatedly. The closed exam stayed sealed. This comparison changes the average rate as well as its timing. It cannot isolate those effects or rule out other schedules.

Use the saved vm-00222, vm-00411 and vm-00423 archives and the project CPU and GPU environments. From this folder use a fresh output directory. Training and the optimizer audit use the 4090. Frozen evaluations use the 3090 in PCI bus order.

~~~bash
export OUT="$(mktemp -d)"
make test run
~~~

A clean export of `exp/vm-00424` matched the source manifest and passed 166 tests. It verified the starting state, all 100,000 decisions and their learning rates. It recomputed the first 20 updates across the first boost, checked sampled forecasts and verified the last update. It regenerated unassisted empty and blocked gameplay, scores, chart, viewer and video byte for byte from the saved trajectories and checkpoints. This check did not repeat full training.

## Next

Test whether the **timing** of the extra learning matters. One control would use the observed mean rate constantly. A more direct test of reinforcing the route would keep a short, fading trace of recent movement gradients within each target attempt. Only a correct click would strengthen the contribution of those preceding moves, then clear the trace before the next target. Compare navigation, wrong clicks and empty-board retention at the same checkpoints. The present experiment cannot determine whether either change will help.
