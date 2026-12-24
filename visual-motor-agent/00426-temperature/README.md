# vm-00426 · Does sampling help Explorer learn routes?

**Complete · 2026-12-24.** Source `exp/vm-00426` · [Plan](../tasks/00441-temperature.md) · [Reproduce](Makefile) · [Previous experiment](../00425-eligibility/README.md)

**Adaptive sampling helped early, then fell behind.** It earned 505 more successful clicks over 100k decisions than the original Trace, a gain of 1.75 percentage points per resolved attempt. In the last 10k it succeeded on 50.5% of attempts versus 62.6% for Trace. With help removed at 100k, Adaptive solved 119 obstacle games versus 123 and retained 63 empty games versus 97. Both fixed temperatures performed substantially worse. None met the planned criteria.

[Compare all four runs](/home/user/data/research/visual-motor-agent/exp_00426/comparison.html) · [Watch the video](/home/user/data/research/visual-motor-agent/exp_00426/videos/forecast.mp4) · [Full scores](/home/user/data/research/visual-motor-agent/exp_00426/summary.json)

![Live success and held-out games with exploration turned off](images/accuracy.png)

## What changed

We tested whether occasionally sampling a different command could help Explorer discover routes it would keep using after sampling stopped. We repeated vm-00425 Trace with three ways to sample the next action. Each run began with the same weights and Adam state after [100,000 demonstrated decisions](../00423-visible-practice/README.md) on a 6×6 board. Demonstrations showed a visible obstacle away from the route. The agent had to discover detours during autonomous play. We reused the original deterministic Trace run as the control.

The Transformer sees 24 frames and predicts eight. Each of five command squares gets a score equal to its mean predicted brightness over the first four frames, minus 0.18 times the fading visit count of its known destination. Visits have a four-decision half-life.

| Run | How it chooses a command after this penalty |
| --- | --- |
| Trace | Take the highest score. |
| Low | Sample at temperature 0.03. |
| Medium | Sample at temperature 0.05. |
| Adaptive | Start at 0.01. After a repeated board raise temperature by 0.02, after a new board lower it by 0.01. Stay within 0.01–0.05. Reset for each new attempt. |

Sampling uses softmax of the adjusted scores divided by temperature. The input scores measure brightness adjusted for recent visits. Each new run uses the same sequence of uniform draws over Up, Down, Left, Right and Click. With a 0.03 score gap, the higher-scoring action has about 20 times the odds of the other at 0.01, 2.7 times at 0.03 and 1.8 times at 0.05.

The world shows the executed command as a noisy lit square and supplies the real board. A successful click replaces the target and obstacle. The game resets after 12 unsuccessful decisions. All runs use frozen vision, one Adam update per decision at 0.000003 and no training replay. Each hit adds half the weighted mean of the earlier movement gradients to the current gradient. Each earlier gradient’s contribution to the running sum decays by a factor of 0.75 per decision. Only moves that displace the cursor enter this trace. Success and timeout both clear it.

## Autonomous play

Each run gets 100,000 decisions. A resolved attempt ends in a click on target or a timeout. Wrong clicks use a decision. The last column shows hits per attempt when the block started on the usual horizontal-first route. The same seeds can produce different later games once a move changes.

| Schedule | Hits / resolved | Timeouts | Wrong clicks | Collisions | Changed vs brightest | Path blocked |
| --- | --- | --- | --- | --- | --- | --- |
| Trace | 8,960/12,371 (72.4%) | 3411 | 4982 | 5686 | 7962 | 3,543/6,212 |
| Low | 4,551/10,380 (43.8%) | 5829 | 2538 | 3281 | 10163 | 1,800/5,169 |
| Medium | 5,141/10,716 (48.0%) | 5575 | 3052 | 3311 | 13324 | 1,972/5,385 |
| Adaptive | 9,465/12,760 (74.2%) | 3295 | 2163 | 4240 | 9563 | 3,983/6,449 |

Adaptive clicked 5,620 targets in the first 50k decisions versus 4,773 for Trace. In the second half Trace led 4,187 to 3,845. All four learners started an attempt that remained unfinished at the end. Both fixed temperatures more than doubled their timeouts per 10,000 decisions from the first interval to the last. Fewer collisions alone can be misleading when an agent reaches fewer targets.

<details>
<summary>Success in each 10,000-decision interval</summary>

| Through | Trace | Low | Medium | Adaptive |
| --- | --- | --- | --- | --- |
| 10k | 987/1,285 (76.8%) | 978/1,262 (77.5%) | 975/1,271 (76.7%) | 1,065/1,332 (80.0%) |
| 20k | 965/1,275 (75.7%) | 852/1,215 (70.1%) | 840/1,208 (69.5%) | 1,143/1,361 (84.0%) |
| 30k | 977/1,264 (77.3%) | 664/1,135 (58.5%) | 750/1,171 (64.0%) | 1,132/1,351 (83.8%) |
| 40k | 915/1,236 (74.0%) | 495/1,055 (46.9%) | 705/1,146 (61.5%) | 1,165/1,382 (84.3%) |
| 50k | 929/1,252 (74.2%) | 306/976 (31.4%) | 516/1,062 (48.6%) | 1,115/1,357 (82.2%) |
| 60k | 903/1,228 (73.5%) | 252/944 (26.7%) | 356/1,005 (35.4%) | 955/1,290 (74.0%) |
| 70k | 935/1,261 (74.1%) | 268/952 (28.2%) | 268/967 (27.7%) | 894/1,263 (70.8%) |
| 80k | 843/1,226 (68.8%) | 253/946 (26.7%) | 239/954 (25.1%) | 819/1,211 (67.6%) |
| 90k | 780/1,185 (65.8%) | 259/951 (27.2%) | 236/957 (24.7%) | 634/1,138 (55.7%) |
| 100k | 726/1,159 (62.6%) | 224/944 (23.7%) | 256/975 (26.3%) | 543/1,075 (50.5%) |

</details>

### How often did temperature change the action?

The penalty can change the brightest command. Sampling can then change that adjusted winner again, sometimes restoring the original command or selecting a third one. After a collision, we count only the next turn if it belongs to the same attempt. The last column compares how often the greedy choice would repeat the collision with how often the executed action did.

| Run | Mean T | Penalty changes | Sample changes | Restored | Third choice | Sample changes after bump | Repeats before → after sampling |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Trace | 0.0000 | 7962 | 0 | 0 | 0 | 0 / 5543 | 0 → 0 |
| Low | 0.0300 | 8485 | 4608 | 415 | 2100 | 673 / 3199 | 0 → 9 |
| Medium | 0.0500 | 8821 | 8817 | 448 | 3418 | 1315 / 3204 | 0 → 77 |
| Adaptive | 0.0188 | 8698 | 5218 | 425 | 3503 | 1153 / 4117 | 0 → 20 |

Adaptive spent 65,099 decisions at 0.01 and 11,414 at 0.05.

### Which exploratory moves got reinforced?

This [additional diagnostic](/home/user/data/research/visual-motor-agent/exp_00426/sampled_credit.json) calls a movement sampled if it differed from the adjusted winner and displaced the cursor. It gets extra credit if that attempt ends in a successful click. The last two columns compare Click decisions with the greedy choice on the very same board. They count immediate changes only. The future path after a different choice is unknown.

| Run | Rewarded / sampled movements | All rewarded movements | Hits with a sampled movement | Hits added / skipped | Wrong clicks added / skipped |
| --- | --- | --- | --- | --- | --- |
| Low | 462 / 2,745 | 23,371 | 431 / 4,551 | 1 / 0 | 1098 / 748 |
| Medium | 1,545 / 5,495 | 25,321 | 1,288 / 5,141 | 0 / 89 | 1978 / 973 |
| Adaptive | 674 / 3,294 | 48,064 | 619 / 9,465 | 0 / 0 | 1363 / 607 |

Sampling changed the adjusted winner more often for Adaptive than Low (5,218 versus 4,608). Adaptive also won more games. Where the changes occurred may matter. At 0.01 only 116 of 65,099 decisions departed from the greedy choice. At 0.05 the count was 4,028 of 11,414. The latter accounts for 77% of all Adaptive departures. These are different situations by design. To recount, group the rows of `arms/Adaptive/stream.npz` where `actions != greedy` by `temperature`.

Only 674 of Adaptive’s 48,064 rewarded movements (1.4%) came from a change due to sampling. Each movement counts once here even though the trace assigns different weights. Medium skipped 89 immediately available correct clicks. Adaptive skipped none. Its extra wrong clicks on the same boards also show why the lower overall count versus Trace cannot be attributed simply to sampling fewer clicks.

## Frozen tests without exploration

**Each cell reads Trace / Low / Medium / Adaptive.** At each checkpoint we disabled learning, sampling and the familiarity penalty. Each model picked the brightest command on the same held-out layouts with the same light patterns. The 360 obstacle games allow 12 decisions each. In 144 the block forces a detour. A separate subset consists of 36 pairs of diagonal layouts. A pair counts only if the model solves both in three decisions, changing its first move with the block. Each of the 180 empty-board games requires two successive clicks.

| Decisions | Obstacles (360) | Detours (144) | Three-turn pairs (36) | Empty pairs (180) |
| --- | --- | --- | --- | --- |
| 0 | 46 / 46 / 46 / 46 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 180 / 180 / 180 / 180 |
| 500 | 54 / 56 / 54 / 54 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 178 / 180 / 180 / 171 |
| 3k | 92 / 68 / 54 / 44 | 11 / 5 / 0 / 0 | 0 / 0 / 0 / 0 | 170 / 175 / 180 / 180 |
| 6k | 78 / 63 / 59 / 53 | 11 / 3 / 1 / 0 | 7 / 0 / 0 / 0 | 166 / 161 / 176 / 180 |
| 12k | 88 / 55 / 57 / 72 | 12 / 6 / 6 / 5 | 7 / 0 / 2 / 0 | 164 / 151 / 131 / 170 |
| 25k | 67 / 45 / 52 / 87 | 8 / 4 / 6 / 0 | 6 / 0 / 1 / 0 | 144 / 107 / 117 / 170 |
| 50k | 67 / 40 / 39 / 135 | 8 / 14 / 4 / 33 | 3 / 2 / 0 / 4 | 158 / 16 / 30 / 153 |
| 75k | 131 / 64 / 37 / 102 | 36 / 15 / 14 / 22 | 1 / 0 / 0 / 1 | 133 / 17 / 14 / 102 |
| 100k | 123 / 95 / 61 / 119 | 38 / 33 / 14 / 38 | 1 / 0 / 0 / 1 | 97 / 10 / 13 / 63 |

### Criteria set before training

The live goal is a gain of five percentage points over Trace. The frozen goal requires 18 additional obstacle wins, no loss in detour count and at most nine fewer empty games at **both 75k and 100k**. Differences below appear in that order. We also checked the earlier targets of 18 three-turn pairs and 144 empty games at both ages.

| Difference | Live (pp) | Obstacles | Detours | Empty pairs | Live target | Frozen target |
| --- | --- | --- | --- | --- | --- | --- |
| Low minus Trace | -28.58 | -67 / -28 | -21 / -5 | -116 / -87 | Fail | Fail |
| Medium minus Trace | -24.45 | -94 / -62 | -22 / -24 | -119 / -84 | Fail | Fail |
| Adaptive minus Trace | +1.75 | -29 / -4 | -14 / +0 | -31 / -34 | Fail | Fail |

Adaptive had a promising 50k checkpoint with 135 obstacle wins versus 67. At 75k it trailed by 29 and had lost 31 more empty games than Trace. At 100k the obstacle gap narrowed to four, but the empty-game gap grew to 34. All three sampling runs missed both planned improvements and all four runs fell short of both earlier absolute targets.

### Did the same routes survive?

Each cell below counts newly solved / lost games compared with Trace on the same questions.

| Check | Compared with Trace | Obstacles | Forced detours | Empty pairs |
| --- | --- | --- | --- | --- |
| 75k | Low | +23 / −90 | +2 / −23 | +0 / −116 |
| 75k | Medium | +8 / −102 | +0 / −22 | +0 / −119 |
| 75k | Adaptive | +27 / −56 | +2 / −16 | +15 / −46 |
| 100k | Low | +34 / −62 | +9 / −14 | +0 / −87 |
| 100k | Medium | +16 / −78 | +0 / −24 | +1 / −85 |
| 100k | Adaptive | +52 / −56 | +15 / −15 | +3 / −37 |

We also tracked [individual forced detours](/home/user/data/research/visual-motor-agent/exp_00426/stability.json) across the last three checkpoints. Kept counts layouts solved both then and at the previous check. The last three columns refer to 100k. Direction describes the target relative to the starting cursor. A shortest solution takes the initial Manhattan distance plus two steps around the block and one click. No bump counts successes without a collision, including longer routes.

| Schedule | Hits at 50k / 75k / 100k | Kept at 75k / 100k | All three | At least once | Final U / D / L / R | Shortest | No bump |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Trace | 8 / 36 / 38 | 0 / 34 | 0 | 44 | 0 / 0 / 30 / 8 | 18 | 26 |
| Low | 14 / 15 / 33 | 10 / 13 | 8 | 35 | 5 / 0 / 28 / 0 | 24 | 25 |
| Medium | 4 / 14 / 14 | 4 / 6 | 0 | 22 | 0 / 0 / 14 / 0 | 6 | 6 |
| Adaptive | 33 / 22 / 38 | 20 / 21 | 19 | 48 | 5 / 6 / 27 / 0 | 26 | 30 |

At 100k Adaptive and Trace each solved 38 forced detours, with only 23 in common. Adaptive solved 26 by a shortest path versus 18 for Trace. It kept 19 layouts across all three checkpoints while Trace kept none. Trace started that comparison with only eight wins at 50k, then kept 34 of 36 from 75k to 100k. Adaptive kept 21 of 22 over the latter interval. Both ended with most wins toward the left. Adaptive solved none of the 36 rightward detours at the final check.

### Reaching the target and pressing Click

Opportunity counts obstacle games with a turn left to click on the target. Immediate and Later count successful clicks on the first opportunity or afterward. The last column counts wrong clicks across turns that began away from the target.

| Decisions | Model | Opportunity | Immediate | Later | Wrong clicks / turns away |
| --- | --- | --- | --- | --- | --- |
| 50k | Trace | 67 | 67 | 0 | 619/3749 |
| 50k | Low | 40 | 39 | 1 | 365/4017 |
| 50k | Medium | 39 | 39 | 0 | 524/4007 |
| 50k | Adaptive | 135 | 135 | 0 | 473/3261 |
| 75k | Trace | 131 | 131 | 0 | 782/3303 |
| 75k | Low | 64 | 61 | 3 | 110/3814 |
| 75k | Medium | 38 | 37 | 0 | 156/4023 |
| 75k | Adaptive | 102 | 102 | 0 | 532/3508 |
| 100k | Trace | 123 | 123 | 0 | 875/3373 |
| 100k | Low | 95 | 92 | 3 | 335/3620 |
| 100k | Medium | 61 | 58 | 3 | 408/3832 |
| 100k | Adaptive | 119 | 118 | 1 | 174/3410 |

At 100k Adaptive made 174 wrong clicks versus 875 for Trace across similar numbers of turns away from the target. Yet it reached the target in time on four fewer boards. Both eventually clicked successfully every time they had the opportunity. The limiting step here is getting there.

## Reproduction and scope

Use the project CPU and GPU environments and the vm-00222, vm-00411, vm-00423 and vm-00425 archives. From this folder, choose a fresh output directory. All three learners used the 4090. Frozen tests ran on the 3090 in PCI bus order.

~~~bash
export OUT="$(mktemp -d)"
make test run
~~~

- [Sampler](../dev/cursortemp_train.py), [shared game loop](../dev/cursorblock_train.py) and [gradient trace](../dev/cursortrace_train.py). Seeds 43701 and 43702 govern the layout draws and light noise. Seed 44101 supplies one uniform draw per decision.
- [Live audit](../dev/cursortemp_verify.py), [frozen evaluation](../dev/cursortemp_eval.py), [scoring](../dev/cursortemp_scores.py), [movement credit](../dev/cursortemp_credit.py) and [viewer](../dev/cursortemp_media.py).
- Each schedule has one training run. We used the same open questions across checkpoints. The closed exam stayed sealed. Differences can reflect how a few early moves changed subsequent boards and training. Comparing frozen models measures what persisted after assistance was removed.

A clean export of `exp/vm-00426` matched the source manifest and passed 238 tests. It checked all three starting states and reconstructed 300,000 decisions, including temperatures, draws and movement credit. It recomputed each new run’s first 20 and last Adam updates and checked sampled forecasts. It regenerated unassisted empty and blocked gameplay, scores, chart, viewer and video byte for byte from the saved trajectories and checkpoints. This check did not repeat full training.

## Next

Keep deterministic Trace as the reference. To isolate whether timing helped, test one rule that samples at 0.05 only after a repeated board and immediately returns to greedy play on an unfamiliar board. This preserves ordinary decisions while giving the model another way out of a loop. Compare both halves of training and check that the original game survives. A separate seed would be needed to establish whether the early gain repeats.
