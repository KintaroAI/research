# vm-00429 · Can a second predictor protect Explorer without replay?

**Complete · 2026-12-24.** Source `exp/vm-00429` · [Plan](../tasks/00444-teachers.md) · [Reproduce](Makefile) · [Practice checkpoint](../00423-visible-practice/README.md)

**All three students kept the original game. The moving teachers also helped the students learn detours.** After 100,000 decisions, Reward still solved 180 of 180 empty games and all 46 obstacle games it knew at the start. It added 149 new obstacle wins for a total of 195 out of 360. The matched no-teacher control kept only 14 empty games and solved 53 obstacle games. Slow and Reward each succeeded on 87.3% of live attempts, compared with 63.1% for Control.

[Compare runs](/home/user/data/research/visual-motor-agent/exp_00429/comparison.html) · [Watch the video](/home/user/data/research/visual-motor-agent/exp_00429/videos/forecast.mp4) · [Scores and matched layouts](/home/user/data/research/visual-motor-agent/exp_00429/summary.json)

![Live success and unassisted games over 100,000 decisions](images/accuracy.png)

## What changed

Can the model learn to get around a block while keeping the cursor skills it already has? All four learners on the RTX 3090 start at the same 100,000 demonstrated decisions, including Adam’s moments and step count. In practice the obstacle was visible but always off the demonstrated route. During play a new target and obstacle appear on each successful click. The world resets after 12 unsuccessful turns.

| Run | Second predictor | Weight on disagreement |
| --- | --- | --- |
| Control | None | 0 |
| Frozen | Original practice model | 1 |
| Slow | Moves 0.01% toward the updated student each decision | 1 |
| Reward | Same moving average as Slow | 0.1 on a confirmed hit and the next three updates, 1 otherwise |

The moving teacher has a half-life of about 6,931 decisions. A second hit restarts the four updates. **The learning rate stays at 0.000003 throughout.** Each student gets one dense Adam update per decision. The teacher gets no gradients. We use no training replay, temperature sampling or extra credit for earlier moves.

The student sees 24 frames and predicts eight. The first four predicted frames give the mean brightness of each of five command squares. Explorer subtracts 0.18 times the fading visit count of a known destination and chooses the highest adjusted score. Visits have a four-decision half-life. The world executes the move, then supplies four frames showing the noisy chosen square and four showing the actual result.

The [original objective](../dev/cursorloop_train.py) adds mean squared errors in the frozen vision model’s latent space and in decoded pixels. The [new objective](../dev/cursorteach_train.py) adds the same two errors against the teacher’s forecast from just the preceding 24 frames. Only the student acts. The hit determines how much that forecast matters for the update, after the world responds.

## Playing while learning

Success is the fraction of resolved attempts ending in a successful click. Timeouts count as failures. The final 10k are part of the second half. **Archive** is the original no-teacher Explorer trained on the 4090. We report it separately from Control, the matched 3090 repeat requested after the students passed 25k.

| Run | Hits / resolved | First 50k | Second 50k | Last 10k |
| --- | --- | --- | --- | --- |
| Control | 7,282/11,542 (63.1%) | 4,760/6,259 (76.1%) | 2,522/5,283 (47.7%) | 247/941 (26.2%) |
| Frozen | 11,568/13,783 (83.9%) | 5,815/6,895 (84.3%) | 5,753/6,888 (83.5%) | 1,116/1,357 (82.2%) |
| Slow | 12,437/14,243 (87.3%) | 5,985/6,997 (85.5%) | 6,452/7,246 (89.0%) | 1,277/1,443 (88.5%) |
| Reward | 12,464/14,280 (87.3%) | 6,046/7,037 (85.9%) | 6,418/7,243 (88.6%) | 1,265/1,441 (87.8%) |
| Archive | 7,602/11,588 (65.6%) | 4,719/6,214 (75.9%) | 2,883/5,374 (53.6%) | 446/1,031 (43.3%) |

Control’s success fell from 76.1% in the first half to 26.2% in the last 10k. All three teacher runs stayed above 82% in the last 10k. Slow and Reward finished within 0.04 percentage points of each other overall. Reward clicked 27 more targets and resolved 37 more attempts. The success rate alone provides little reason to prefer one moving teacher over the other.

<details>
<summary>All intervals, collisions, timeouts and help from recent visits</summary>

| Through | Control | Frozen | Slow | Reward | Archive |
| --- | --- | --- | --- | --- | --- |
| 10k | 923/1,243 (74.3%) | 1,134/1,363 (83.2%) | 1,141/1,372 (83.2%) | 1,130/1,364 (82.8%) | 927/1,245 (74.5%) |
| 20k | 974/1,269 (76.8%) | 1,207/1,404 (86.0%) | 1,213/1,405 (86.3%) | 1,222/1,415 (86.4%) | 973/1,268 (76.7%) |
| 30k | 1,014/1,277 (79.4%) | 1,208/1,401 (86.2%) | 1,221/1,415 (86.3%) | 1,222/1,414 (86.4%) | 996/1,265 (78.7%) |
| 40k | 943/1,236 (76.3%) | 1,147/1,371 (83.7%) | 1,183/1,395 (84.8%) | 1,220/1,418 (86.0%) | 979/1,258 (77.8%) |
| 50k | 906/1,234 (73.4%) | 1,119/1,356 (82.5%) | 1,227/1,410 (87.0%) | 1,252/1,426 (87.8%) | 844/1,178 (71.6%) |
| 60k | 888/1,227 (72.4%) | 1,130/1,365 (82.8%) | 1,272/1,437 (88.5%) | 1,288/1,450 (88.8%) | 686/1,129 (60.8%) |
| 70k | 703/1,136 (61.9%) | 1,162/1,394 (83.4%) | 1,288/1,448 (89.0%) | 1,270/1,443 (88.0%) | 634/1,091 (58.1%) |
| 80k | 375/1,002 (37.4%) | 1,179/1,389 (84.9%) | 1,330/1,467 (90.7%) | 1,330/1,472 (90.4%) | 646/1,087 (59.4%) |
| 90k | 309/977 (31.6%) | 1,166/1,383 (84.3%) | 1,285/1,451 (88.6%) | 1,265/1,437 (88.0%) | 471/1,036 (45.5%) |
| 100k | 247/941 (26.2%) | 1,116/1,357 (82.2%) | 1,277/1,443 (88.5%) | 1,265/1,441 (87.8%) | 446/1,031 (43.3%) |

The recovery column counts successful attempts among those with a collision. The next column limits attempts to boards with a block on the usual horizontal-first route. Overrides count individual decisions changed by the visit penalty.

| Run | Timeouts | Wrong clicks | Collisions | Recovered | Path blocked | Overrides |
| --- | --- | --- | --- | --- | --- | --- |
| Control | 4,260 | 2,096 | 4,628 | 1,912/3,708 | 3,027/5,827 | 8,422 |
| Frozen | 2,215 | 4,092 | 7,816 | 4,583/6,795 | 4,719/6,934 | 16,767 |
| Slow | 1,806 | 1,653 | 6,802 | 4,055/5,744 | 5,335/7,139 | 9,949 |
| Reward | 1,816 | 1,486 | 6,340 | 3,668/5,351 | 5,349/7,164 | 8,834 |
| Archive | 3,986 | 2,992 | 4,961 | 1,896/3,947 | 3,105/5,786 | 8,039 |

</details>

## What the student can do on its own

With learning and the visit penalty off, the student acts alone on the same open layouts. Each empty game requires two consecutive targets. Each obstacle game requires a hit within 12 decisions. The 144 forced detours are a subset of the 360 obstacle games. In 36 other pairs, moving the obstacle changes which first move will work. Both games must be solved in three decisions to win the pair.

**Each cell reads Control / Frozen / Slow / Reward.**

| Decisions | Empty (180) | Obstacles (360) | Detours (144) | Three-turn pairs (36) |
| --- | --- | --- | --- | --- |
| 0 | 180 / 180 / 180 / 180 | 46 / 46 / 46 / 46 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |
| 500 | 178 / 180 / 180 / 180 | 54 / 50 / 50 / 50 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |
| 3k | 161 / 180 / 180 / 180 | 80 / 50 / 50 / 52 | 7 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |
| 6k | 159 / 180 / 180 / 180 | 74 / 50 / 51 / 63 | 3 / 0 / 0 / 1 | 0 / 0 / 0 / 0 |
| 12k | 159 / 180 / 180 / 180 | 79 / 51 / 54 / 67 | 8 / 2 / 0 / 1 | 4 / 0 / 0 / 0 |
| 25k | 159 / 180 / 180 / 180 | 87 / 51 / 94 / 104 | 10 / 1 / 1 / 2 | 4 / 0 / 0 / 0 |
| 50k | 137 / 180 / 180 / 180 | 91 / 77 / 108 / 155 | 22 / 0 / 1 / 24 | 0 / 0 / 8 / 7 |
| 75k | 45 / 180 / 180 / 180 | 80 / 95 / 131 / 173 | 20 / 0 / 23 / 37 | 0 / 0 / 6 / 6 |
| 100k | 14 / 180 / 180 / 180 | 53 / 93 / 159 / 195 | 5 / 0 / 44 / 46 | 0 / 1 / 4 / 7 |

At 100k, relaxing the teacher penalty after a hit added 36 obstacle wins over Slow. Of that net gain, 27 came from bent routes, seven from diagonal layouts and two from forced detours. The students with moving teachers finished close on forced detours, 46 and 44. The frozen teacher preserved basic play, but its student solved zero forced detours at both late checks.

### Two detours with opposite outcomes

At 50k, Reward solved 24 detours and Control solved 22. Only 15 were the same layouts. Of Reward’s 24 wins, 22 had a target to the left and two had a target below the cursor. Each direction has 36 trials.

- **Forced detour 66.** The target is four cells to the left and the obstacle is immediately to its right. Reward took two steps left, went up, crossed above the block, came down and clicked (`LLULLDC`). Control pushed left eight times and reached the target on its last move, with no time left to click. Frozen and Slow kept pushing left.
- **Forced detour 15.** The target is below the cursor. Control went around the block on the left and clicked (`LLLDRDRDRC`). All three teacher-trained students repeated Down for the full 12 decisions.

The examples are the first forced layouts at 50k where Reward wins and Control loses, and vice versa. Use the [interactive comparison](/home/user/data/research/visual-motor-agent/exp_00429/comparison.html) to step through the actions.

### Did the same skills survive?

At the start, all runs solve the same 46 obstacle layouts and miss the same 314. Each cell shows **original wins retained + initially missed layouts solved**. The last two columns use layout identities across all three late checks. This [supplemental analysis](/home/user/data/research/visual-motor-agent/exp_00429/retention.json) separates retaining a skill from replacing it with a different one.

| Run | 50k | 75k | 100k | All three | At least once |
| --- | --- | --- | --- | --- | --- |
| Control | 46 + 45 | 21 + 59 | 17 + 36 | 17 + 5 | 46 + 88 |
| Frozen | 46 + 31 | 46 + 49 | 46 + 47 | 46 + 23 | 46 + 61 |
| Slow | 46 + 62 | 46 + 85 | 46 + 113 | 46 + 41 | 46 + 131 |
| Reward | 46 + 109 | 46 + 127 | 46 + 149 | 46 + 93 | 46 + 161 |
| Archive | 42 + 89 | 36 + 89 | 27 + 87 | 25 + 47 | 44 + 133 |
| Slow teacher | 46 + 66 | 46 + 79 | 46 + 93 | 46 + 44 | 46 + 114 |
| Reward teacher | 46 + 77 | 46 + 119 | 46 + 142 | 46 + 68 | 46 + 150 |

The new layouts were more than occasional wins. Reward solved 93 of the originally missed layouts at **all three** late checks. Slow did so on 41, Frozen on 23. Every student retained all 46 original wins at every late check. Control finished with only 17 of them, even though its total obstacle score rose from 46 to 53.

### Did the teacher keep a better policy?

Each cell gives **student / teacher** on identical layouts. The [moving teachers](/home/user/data/research/visual-motor-agent/exp_00429/teachers.json) were also tested by themselves. The frozen teacher is the starting predictor, with 180 empty games, 46 obstacle games, zero detours and zero three-turn pairs.

| Decisions | Run | Empty | Obstacles | Detours | Three-turn pairs |
| --- | --- | --- | --- | --- | --- |
| 50k | Slow | 180 / 180 | 108 / 112 | 1 / 2 | 8 / 1 |
| 50k | Reward | 180 / 180 | 155 / 123 | 24 / 8 | 7 / 3 |
| 75k | Slow | 180 / 180 | 131 / 125 | 23 / 10 | 6 / 7 |
| 75k | Reward | 180 / 180 | 173 / 165 | 37 / 32 | 6 / 6 |
| 100k | Slow | 180 / 180 | 159 / 139 | 44 / 28 | 4 / 4 |
| 100k | Reward | 180 / 180 | 195 / 188 | 46 / 44 | 7 / 6 |

The moving averages also learned. The Reward teacher improved from zero detours at the start to 44 at 100k, two behind its student. The Slow teacher was 16 behind at the end. Neither moving teacher improved on its student’s final obstacle score.

## Criteria fixed before the three training runs

We sought a gain of five percentage points in live success. At **both 75k and 100k** the unassisted goal required 18 more obstacle wins, at least as many detours and at most nine fewer empty games than the comparison run. Changes in counts below read 75k / 100k. The same rules apply to the later matched control. Separately we aimed for 144 empty games and 18 three-turn pairs at both ages.

| Difference | Live (pp) | Obstacles | Detours | Empty | Live target | Unassisted target |
| --- | --- | --- | --- | --- | --- | --- |
| Frozen minus Control | +20.84 | +15 / +40 | -20 / -5 | +135 / +166 | Pass | Fail |
| Slow minus Control | +24.23 | +51 / +106 | +3 / +39 | +135 / +166 | Pass | Pass |
| Reward minus Control | +24.19 | +93 / +142 | +17 / +41 | +135 / +166 | Pass | Pass |
| Slow minus Frozen | +3.39 | +36 / +66 | +23 / +44 | +0 / +0 | Fail | Pass |
| Reward minus Slow | -0.04 | +42 / +36 | +14 / +2 | +0 / +0 | Fail | Pass |

Both moving-teacher students cleared the live and unassisted criteria against Control. Frozen cleared the live target and preserved all the empty games, but it fell short on obstacle learning. Reward also cleared the unassisted test against Slow. Its live rate was essentially the same as Slow’s. All three students met the absolute empty-game target. None came close to the 18-pair goal.

<details>
<summary>Matched gains and losses, direction and clicking</summary>

Each cell gives the layouts won only by the first model / only by the comparison model. Comparing identical questions makes it possible to detect turnover even when the totals are close.

| Check | Comparison | Obstacles | Detours | Empty |
| --- | --- | --- | --- | --- |
| 75k | Frozen vs Control | +63 / −48 | +0 / −20 | +135 / −0 |
| 75k | Slow vs Control | +84 / −33 | +15 / −12 | +135 / −0 |
| 75k | Reward vs Control | +106 / −13 | +19 / −2 | +135 / −0 |
| 75k | Slow vs Frozen | +52 / −16 | +23 / −0 | +0 / −0 |
| 75k | Reward vs Slow | +49 / −7 | +18 / −4 | +0 / −0 |
| 100k | Frozen vs Control | +69 / −29 | +0 / −5 | +166 / −0 |
| 100k | Slow vs Control | +124 / −18 | +44 / −5 | +166 / −0 |
| 100k | Reward vs Control | +148 / −6 | +42 / −1 | +166 / −0 |
| 100k | Slow vs Frozen | +82 / −16 | +44 / −0 | +0 / −0 |
| 100k | Reward vs Slow | +49 / −13 | +10 / −8 | +0 / −0 |

Detours at 100k are grouped by initial goal direction, 36 games each. The fourth and fifth columns of results describe [detour retention](/home/user/data/research/visual-motor-agent/exp_00429/stability.json) from 50k to 75k and 75k to 100k, then wins at all three checks out of those won at least once.

| Run | Up / Down / Left / Right | Shortest | Collision-free | Retained | All / any |
| --- | --- | --- | --- | --- | --- |
| Control | 1 / 0 / 4 / 0 | 3 | 3 | 12 / 4 | 0/31 |
| Frozen | 0 / 0 / 0 / 0 | 0 | 0 | 0 / 0 | 0/0 |
| Slow | 2 / 4 / 24 / 14 | 21 | 23 | 1 / 21 | 0/46 |
| Reward | 0 / 3 / 30 / 13 | 29 | 29 | 23 / 37 | 23/47 |
| Archive | 11 / 0 / 20 / 0 | 15 | 15 | 37 / 23 | 20/66 |

An [opportunity](/home/user/data/research/visual-motor-agent/exp_00429/arrivals.json) requires reaching the target with time left to click. Wrong clicks are divided by turns away from the goal. [Opening commands](/home/user/data/research/visual-motor-agent/exp_00429/openings.json) are measured before feedback. We count left and right starts on the 75 empty games with the first target to the right, followed by all left starts among the 360 obstacle layouts.

| At 100k | Immediate / opportunities | Delayed | Wrong / away | Left / right on rightward goals | Obstacle left starts |
| --- | --- | --- | --- | --- | --- |
| Control | 53/55 | 0 | 152/3,871 | 41 / 34 | 265 |
| Frozen | 93/93 | 0 | 205/3,574 | 0 / 75 | 145 |
| Slow | 159/161 | 0 | 182/3,068 | 0 / 75 | 146 |
| Reward | 195/197 | 0 | 150/2,835 | 0 / 75 | 152 |
| Archive | 114/114 | 0 | 1,062/3,419 | 0 / 75 | 175 |

Reward clicked immediately on 195 of its 197 opportunities. The larger problem was getting to the target. It still missed every upward detour and solved just three of the 36 downward ones. Control also developed a bias in the empty games. It moved left on 41 of 75 rightward targets. Every teacher-trained student moved right on all 75.

</details>

## What changed in the weights?

Of 47,606 reduced-penalty updates in Reward, 12,464 were hits and 35,142 were subsequent non-hits, including 120 wrong clicks. Another hit renewed the window 1,643 times. The mean coefficient was 0.5715. The window often covers learning on the next target, so this tests more than rewarding a single click.

The first three quantities are mean loss against the actual event, mean disagreement with the teacher and the mean added loss after weighting. All include both latent and pixel error. The last three are distances at 100k, normalized by the original Transformer’s Euclidean norm. We measure the movement of each model from the start and the gap between the two. Each model sees its own live boards.

| Run | Observed | Disagreement | Weighted | Student drift | Teacher drift | Gap |
| --- | --- | --- | --- | --- | --- | --- |
| Frozen | 0.010184 | 0.000673 | 0.000673 | 2.53% | 0.00% | 2.53% |
| Slow | 0.009021 | 0.000124 | 0.000124 | 2.62% | 2.46% | 0.27% |
| Reward | 0.008863 | 0.000161 | 0.000111 | 2.66% | 2.50% | 0.27% |

## Controls and limits

All four 3090 runs used layout seed 43701 and light seed 43702. Once a command changes, the live histories can diverge. We have one seed, shared open questions and no closed exam results. The exact same weights can give slightly different floating-point results when parameter trainability differs.

The initial open forecasts were identical across all five runs. After one update, the three students matched one another exactly. They differed from Control on 21,499 of 2,699,200 weights, by at most 1.49 × 10⁻⁸. The initial predictors gave identical forecasts whenever their parameters had the same trainability flags. A small difference appeared when only the student’s parameters were trainable, even with gradient recording switched off. This produced a first disagreement of 4.51 × 10⁻¹⁶ in latent space and 3.32 × 10⁻¹¹ in pixels. A separate calculation using the first observed transition exactly recovered each set of weights and Adam moments when the disagreement coefficient was set to 1 or 0 respectively.

The comparison with the archived 4090 run answers how these results look against the original reference. It also shows how far two executions of the no-teacher setup drift apart. The archive is called Constant in the data files.

| Difference | Live (pp) | Obstacles | Detours | Empty | Live target | Unassisted target |
| --- | --- | --- | --- | --- | --- | --- |
| Control minus Archive | -2.51 | -45 / -61 | -24 / -26 | -47 / -31 | Fail | Fail |
| Frozen minus Archive | +18.33 | -30 / -21 | -44 / -31 | +88 / +135 | Pass | Fail |
| Slow minus Archive | +21.72 | +6 / +45 | -21 / +13 | +88 / +135 | Pass | Fail |
| Reward minus Archive | +21.68 | +48 / +81 | -7 / +15 | +88 / +135 | Pass | Fail |

Control and Archive chose the same first 4,697 commands. Their first updates already differed on 560,833 weights by up to 1.19 × 10⁻⁷. Their final unassisted obstacle counts differed by 61 games. Reward beat both controls on live success, final retention and final obstacle wins. Against Archive, however, Reward trailed by seven detours at 75k. That fails the two-check rule. These runs show sensitivity to numerical differences in self-play and cannot tell us how large the typical effect is across seeds.

## Reproduction

Use the [Makefile](Makefile) from this folder with the project CPU and GPU Python environments, an RTX 3090 at PCI index 0 and the vm-00222, vm-00411 and vm-00423 data folders. The output must be fresh. This command trains all four learners.

```bash
export OUT="$(mktemp -d)"
make test run
```

The [data folder](/home/user/data/research/visual-motor-agent/exp_00429/) stores checkpoints, optimizer samples, command forecasts, the live streams, open tests, per-layout comparisons, source hashes and the interactive replay. The [student audit](../dev/cursorteach_verify.py) and [control audit](../dev/cursorteach_control_verify.py) reconstruct the game and check selected model updates. [Scoring](../dev/cursorteach_scores.py) reads the actual commands and boards back from each run.

A [clean copy of the tag](/home/user/data/research/visual-motor-agent/exp_00429/tag-verification.log) passed 368 tests, the action audits and sampled optimizer checks. Starting with saved trajectories and checkpoints, it reproduced all forecasts, scores, graphics, HTML and video byte for byte. This verification did not repeat the full training.

## Next

Keep the moving teacher and try a **constant disagreement weight of 0.571546**, the average weight used by Reward. Compare it with Slow and Reward on the same card. This would help separate the effect of a weaker penalty from the timing of successful clicks. Repeat the strongest comparison on a fresh seed before relying on its magnitude. Track the four directions separately, especially upward detours.
