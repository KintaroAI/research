# vm-00425 · Does reinforcing the route to a click help Explorer?

**Complete · 2026-12-24.** Source `exp/vm-00425` · [Plan](../tasks/00440-eligibility.md) · [Reproduce](Makefile) · [Previous comparison](../00424-click-boost/README.md)

**Trace improved live play and preserved more of the original skill. The improvement on unassisted obstacle tests fell short of our goal.** Explorer clicked 72.4% of resolved live targets with the trace versus 65.6% with ordinary updates. With exploration and learning off at 100k, it solved 123 of 360 obstacle games versus 114 and 97 of 180 empty pairs versus 45. Both schedules still lost much of the original game.

[Explore all four runs](/home/user/data/research/visual-motor-agent/exp_00425/comparison.html) · [Watch the comparison](/home/user/data/research/visual-motor-agent/exp_00425/videos/forecast.mp4) · [Counts and matched layouts](/home/user/data/research/visual-motor-agent/exp_00425/summary.json)

![Live success and tests with help disabled](images/accuracy.png)

## What a successful click changes

All four schedules began at the end of the same [100,000 demonstrations](../00423-visible-practice/README.md). A gray obstacle stayed off the demonstrated route. No teacher showed a detour. The runs shared starting weights, Adam state, frozen vision, game and seeds. During autonomous learning Explorer saw 24 frames, predicted eight and read the command squares in the first four. Its fading memory penalized known destinations by 0.18 times the recent visit count, with a four-turn half-life. The environment executed the chosen command and showed a noisy confirmation and the actual board. A click on target replaced the target and block. After 12 unsuccessful decisions the game reset.

| Schedule | How the predictor learned | Source |
| --- | --- | --- |
| Constant | 0.000003 on every decision | vm-00423 Explorer |
| Trace | Same rate as Constant. On success add half the weighted mean gradient of earlier movements to the current gradient | New |
| Boost | 0.0000045 on a hit and the next three decisions, 0.000003 otherwise | vm-00424 |
| Mean | 0.0000032028 on every decision, 6.76% above Constant | New |

**Trace example.** The first attempt timed out. On the next one the cursor moved Right on decision 13, Down on 14 and clicked on 15. On that hit Adam received the click gradient plus 3/14 of the Right gradient and 2/7 of the Down gradient. The click then cleared the trace. None of those moves were replayed.

For each attempt the learner keeps a vector sum of prediction gradients and a scalar sum of weights. Each decays by a factor of 0.75 per decision. A move that displaces the cursor adds its gradient with weight one. Wall strikes, collisions and incorrect clicks age the trace without contributing. The hit uses the preceding sum divided by its weight. A timeout discards the trace, even if the final action moved the cursor. The loss still predicts both the command and its visual outcome. The trace stores no boards and requires one extra float per trainable parameter. One backpropagation and one Adam update occur per decision. Ordinary Adam moments persist across attempts.

Trace credited 45,232 displacements on 8,960 successes. They included 2,144 movements chosen by the exploration rule against the original proposal and 2,066 immediate reversals. The weighted average age was 2.38 decisions per successful click. No distance signal indicated which steps actually helped.

## Autonomous play with exploration

The denominator counts attempts resolved by a hit or a timeout. Wrong clicks use a turn. Overrides count commands changed by the familiarity penalty. Path blocked counts hits and attempts when the obstacle started on the usual horizontal-first route. Each interval below spans the preceding 10,000 decisions. Identical random seeds can yield different later games once moves diverge.

| Schedule | Hits / resolved | Timeouts | Wrong clicks | Collisions | Overrides | Path blocked |
| --- | --- | --- | --- | --- | --- | --- |
| Constant | 7,602/11,588 (65.6%) | 3986 | 2992 | 4961 | 8039 | 3,105/5,786 |
| Trace | 8,960/12,371 (72.4%) | 3411 | 4982 | 5686 | 7962 | 3,543/6,212 |
| Boost | 3,462/9,893 (35.0%) | 6431 | 1027 | 3192 | 5531 | 1,310/4,920 |
| Mean | 3,070/9,680 (31.7%) | 6610 | 2236 | 3334 | 8513 | 1,150/4,844 |

| Through | Constant | Trace | Boost | Mean |
| --- | --- | --- | --- | --- |
| 10k | 927/1,245 (74.5%) | 987/1,285 (76.8%) | 905/1,236 (73.2%) | 946/1,257 (75.3%) |
| 20k | 973/1,268 (76.7%) | 965/1,275 (75.7%) | 554/1,081 (51.2%) | 624/1,100 (56.7%) |
| 30k | 996/1,265 (78.7%) | 977/1,264 (77.3%) | 462/1,035 (44.6%) | 261/948 (27.5%) |
| 40k | 979/1,258 (77.8%) | 915/1,236 (74.0%) | 343/995 (34.5%) | 191/915 (20.9%) |
| 50k | 844/1,178 (71.6%) | 929/1,252 (74.2%) | 256/949 (27.0%) | 173/909 (19.0%) |
| 60k | 686/1,129 (60.8%) | 903/1,228 (73.5%) | 177/917 (19.3%) | 189/915 (20.7%) |
| 70k | 634/1,091 (58.1%) | 935/1,261 (74.1%) | 165/909 (18.2%) | 168/903 (18.6%) |
| 80k | 646/1,087 (59.4%) | 843/1,226 (68.8%) | 202/928 (21.8%) | 179/915 (19.6%) |
| 90k | 471/1,036 (45.5%) | 780/1,185 (65.8%) | 200/923 (21.7%) | 170/911 (18.7%) |
| 100k | 446/1,031 (43.3%) | 726/1,159 (62.6%) | 198/920 (21.5%) | 169/907 (18.6%) |

The 1,358 additional live hits split across attempts with and without intervention. On attempts where the exploration rule changed at least one command, Trace hit 2,011 of 4,279 versus Constant’s 1,395 of 4,041. Where it never changed a command, Trace hit 6,949 of 8,092 versus 6,207 of 7,547. These groups depend on the agent’s actions. They cannot establish what the same agent would have done without the rule.

Mean hit 31.7% at the constant rate selected to match Boost, which hit 35.0%. Both were far below Constant. Increasing the average learning rate alone was enough to produce a poor result on this seed. These two runs give no basis to blame only the timing of Boost.

There was a cost during live play. Wrong clicks increased from 2,992 to 4,982. Trace still finished more attempts because it reached and clicked more targets before the timeout. The final frozen games gave a different picture of wrong clicks, with 875 for Trace and 1,062 for Constant.

## Frozen tests without exploration

**Each cell reads Constant / Trace / Boost / Mean.** All four models played the same held-out boards with the same light patterns. An obstacle test requires a click within 12 decisions. Among 360 layouts, 144 force a detour. In 36 diagonal pairs the side of the block changes which first move leads to a three-turn solution. Both layouts must be solved in three turns. The 180 empty-board games require two successive clicks.

| Decisions | Obstacles (360) | Detours (144) | Three-turn pairs (36) | Empty pairs (180) |
| --- | --- | --- | --- | --- |
| 0 | 46 / 46 / 46 / 46 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 180 / 180 / 180 / 180 |
| 500 | 54 / 54 / 54 / 54 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 178 / 178 / 178 / 178 |
| 3k | 80 / 92 / 89 / 88 | 7 / 11 / 7 / 8 | 0 / 0 / 0 / 1 | 161 / 170 / 170 / 170 |
| 6k | 76 / 78 / 80 / 84 | 4 / 11 / 6 / 10 | 0 / 7 / 3 / 6 | 159 / 166 / 158 / 164 |
| 12k | 80 / 88 / 40 / 80 | 9 / 12 / 0 / 13 | 5 / 7 / 0 / 2 | 159 / 164 / 56 / 146 |
| 25k | 80 / 67 / 28 / 21 | 8 / 8 / 2 / 6 | 5 / 6 / 0 / 0 | 159 / 144 / 45 / 20 |
| 50k | 131 / 67 / 8 / 13 | 51 / 8 / 0 / 0 | 1 / 3 / 0 / 0 | 124 / 158 / 12 / 9 |
| 75k | 125 / 131 / 38 / 13 | 44 / 36 / 10 / 0 | 0 / 1 / 0 / 0 | 92 / 133 / 7 / 9 |
| 100k | 114 / 123 / 60 / 35 | 31 / 38 / 11 / 6 | 0 / 1 / 0 / 0 | 45 / 97 / 7 / 5 |

### Planned comparisons

The live target is a five percentage point gain across the full 100k. Counts below are differences at 75k / 100k. Passing the frozen comparison requires 18 extra obstacle games, no loss of forced detours and at most nine fewer empty pairs at **both** checks. The earlier absolute goals are 18 three-turn pairs and 144 complete empty games at both checks.

| Difference | Live (pp) | Obstacles | Detours | Empty pairs | Live target | Frozen target |
| --- | --- | --- | --- | --- | --- | --- |
| Trace minus Constant | +6.83 | +6 / +9 | -8 / +7 | +41 / +52 | Pass | Fail |
| Mean minus Boost | -3.28 | -25 / -25 | -10 / -5 | +2 / -2 | Fail | Fail |
| Trace minus Mean | +40.71 | +118 / +88 | +36 / +32 | +124 / +92 | Pass | Pass |

Trace cleared the live target against Constant. On the unassisted tests it gained six and nine obstacle games, below the required 18. It also lost eight forced detours at 75k before gaining seven at 100k. The improvement in empty-board play over Constant held at both readings, but no schedule met the earlier absolute goals.

### Which games changed?

| Check | Test | Both | Constant only | Trace only | Neither |
| --- | --- | --- | --- | --- | --- |
| 75k | Obstacles | 79 | 46 | 52 | 183 |
| 75k | Detours | 27 | 17 | 9 | 91 |
| 75k | Empty pairs | 87 | 5 | 46 | 42 |
| 100k | Obstacles | 72 | 42 | 51 | 195 |
| 100k | Detours | 20 | 11 | 18 | 95 |
| 100k | Empty pairs | 41 | 4 | 56 | 79 |

The following supplementary check tracks [the same 144 detours](/home/user/data/research/visual-motor-agent/exp_00425/stability.json) at 50k, 75k and 100k. The last three columns are for 100k only. Direction describes the goal relative to the starting cursor. A shortest path uses the initial Manhattan distance plus two steps around the obstacle and one click. No bump allows longer paths that avoided the obstacle.

| Schedule | Hits at 50k / 75k / 100k | All three | At least once | Final U / D / L / R | Shortest | No bump |
| --- | --- | --- | --- | --- | --- | --- |
| Constant | 51 / 44 / 31 | 20 | 66 | 11 / 0 / 20 / 0 | 15 | 15 |
| Trace | 8 / 36 / 38 | 0 | 44 | 0 / 0 / 30 / 8 | 18 | 26 |
| Boost | 0 / 10 / 11 | 0 | 15 | 5 / 0 / 6 / 0 | 0 | 6 |
| Mean | 0 / 0 / 6 | 0 | 6 | 6 / 0 / 0 / 0 | 0 | 5 |

Trace solved eight detours at 25k and eight at 50k, with just two in common. None of those 50k wins survived at 75k. From 75k to 100k it kept 34 of 36, lost two and gained four. Those four had all been solved at 50k. Thus the strong overlap in the final two checks coexists with zero layouts solved at all three. All 38 final successes were for goals left or right of the starting cursor.

For an example in the viewer, select forced detour 42. At 50k Trace pushed Left 12 times. At 100k it bumped Left, moved Up, Left, Left and Down, then clicked. In detour 53 the opposite comparison held at 100k. Constant solved it while Trace kept pushing Up. These examples were selected after scoring.

### Reaching versus clicking

Opportunity counts games with a turn left to click while on the target. Immediate and Later count successful clicks on the first opportunity or afterward. The final column counts incorrect clicks across turns that began away from the target. The sets of positions encountered differ between schedules.

| Decisions | Model | Opportunity | Immediate | Later | Wrong clicks / turns away |
| --- | --- | --- | --- | --- | --- |
| 50k | Constant | 131 | 131 | 0 | 615/3414 |
| 50k | Trace | 67 | 67 | 0 | 619/3749 |
| 50k | Boost | 10 | 8 | 0 | 283/4238 |
| 50k | Mean | 13 | 13 | 0 | 52/4214 |
| 75k | Constant | 125 | 125 | 0 | 703/3408 |
| 75k | Trace | 131 | 131 | 0 | 782/3303 |
| 75k | Boost | 41 | 38 | 0 | 200/4042 |
| 75k | Mean | 13 | 13 | 0 | 44/4208 |
| 100k | Constant | 114 | 114 | 0 | 1062/3419 |
| 100k | Trace | 123 | 123 | 0 | 875/3373 |
| 100k | Boost | 62 | 60 | 0 | 254/3847 |
| 100k | Mean | 35 | 35 | 0 | 44/4110 |

At the final check, Constant and Trace clicked immediately on every obstacle board that offered the chance. Trace’s nine additional successes came from reaching the target with a turn left. They did not come from making better use of opportunities once there.

## Reproduction and scope

Use the project CPU and GPU environments and the vm-00222, vm-00411, vm-00423 and vm-00424 archives. From this folder use a fresh output directory. Both continuations use the 4090 and the unassisted evaluations use the 3090 in PCI bus order.

~~~bash
export OUT="$(mktemp -d)"
make test run
~~~

- [Gradient trace](../dev/cursortrace_train.py), [shared game loop](../dev/cursorblock_train.py) and [Adam input](../dev/cursorloop_train.py). The schedule uses device tensors for varying coefficients during CUDA graph replay. Seeds 43701 and 43702 govern the layout draws and light noise.
- [Live audit](../dev/cursortrace_verify.py), [frozen games](../dev/cursortrace_eval.py), [independent scoring](../dev/cursortrace_scores.py), [detour overlap](../dev/cursortrace_stability.py) and [viewer](../dev/cursortrace_media.py).
- One seed per schedule and the same open questions across checkpoints. The closed exam stayed sealed. Mean matches the time average of Boost's nominal learning rate. The comparison cannot equalize actual parameter changes, optimizer histories or later boards. Trace reuses past prediction gradients evaluated at earlier weights. It does not estimate how much each action caused the reward.

A clean export of `exp/vm-00425` matched the source manifest and passed 197 tests. It checked both starting states and reconstructed 200,000 decisions, including rates and movement credit. It recomputed each run’s first 20 and last Adam updates, including the first success and trace reset. It also checked sampled forecasts. It regenerated unassisted empty and blocked gameplay, scores, chart, viewer and video byte for byte from the saved trajectories and checkpoints. This check did not repeat full training.

## Next

First test whether reinforcement helped because it was tied to a successful outcome. Compare Trace against a control that applies the same extra gradient to a randomly selected set of attempts at their end, without conditioning on success. Match the expected number of extra gradient contributions and report the actual number. Keep the live and frozen scores separate and check the same detours over time. Repeat the original comparison on another seed before treating the live gain as reliable.
