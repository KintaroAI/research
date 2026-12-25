# vm-00432 · Does the cursor game hold up over half a million autonomous decisions?

**Complete · 2026-12-25.** Source `exp/vm-00432` · [Plan](../tasks/00447-long-teachers.md) · [Reproduce](Makefile) · [Shorter study](../00431-cold-teachers/README.md)

**All four students solved 180 of 180 two-target games after 500k demonstrations. After 500k more decisions with continued learning, Ramp retained 176, Reward 170, Mean 168 and the student without a teacher only 3.** Ramp succeeded on 92.0% of live attempts overall, rising from 90.4% in the first 100k to 92.4% in the last 100k. Mean led unassisted obstacle tests at 166 of 360. Ramp solved all 72 horizontal forced detours and none of the 72 vertical ones in the final unassisted test.

[Interactive comparison](/home/user/data/research/visual-motor-agent/exp_00432/comparison.html) · [Watch the games](/home/user/data/research/visual-motor-agent/exp_00432/videos/forecast.mp4) · [All scores](/home/user/data/research/visual-motor-agent/exp_00432/summary.json) · [Changes by layout](/home/user/data/research/visual-motor-agent/exp_00432/retention.json)

![Unassisted tests and live results over the longer cursor run](images/accuracy.png)

## What changed

In vm-00431 the students were still improving after 100,000 demonstrations. The best of them solved 137 of the 180 two-target games. We tested whether extending practice to **500,000 demonstrations** improves that starting point and whether it lasts through **500,000 autonomous decisions with continued learning**.

We resumed each student's original 100k demonstration checkpoint, including its Adam moments, clock and moving teacher where present. The [demonstration generator](../dev/cursorstretch_examples.py) reproduced the first 100k examples and generated their continuation. The [trainer](../dev/cursorstretch_train.py) applied only the next 400k updates. The same horizontal-first demonstrator avoided the visible obstacle throughout. Each successful click replaced the target and obstacle. No detour was demonstrated.

The four students share one initial random draw and one demonstration history. Vision stayed frozen. Each 2,699,200-parameter Transformer saw 24 frames and predicted eight. The first four show a noisy command square and the last four show the result. One dense Adam update per decision minimized the squared prediction errors in latent space and pixels. The learning rate dropped from 0.00003 to 0.000003 at the switch to autonomous play. Student, teacher and optimizer state carried over. The final optimizer clock was one million for every student.

| Student | Added weight on the cost of disagreeing with its teacher |
| --- | --- |
| Control | No teacher |
| Mean | Constant 0.571546 |
| Ramp | Zero on the first demonstration, then a linear rise to 0.571546 at 20k, constant thereafter |
| Reward | 1 except for 0.1 on a successful click and the following three updates. A new hit renews the discount |

Each teacher started as a copy of its student and followed 0.01% of the way toward it after each student update. Mean and Ramp have used the exact same schedule since the original 20k mark. Their early history and the parameters that resulted from it distinguish the two. Reward uses the actual demonstrated hits during practice and its own student's hits in play.

## Unassisted tests

We froze learning and disabled assistance at every test. There are 180 empty boards with two targets in succession, 12 decisions per target, and 360 obstacle games with a single target and 12 decisions. Of these 360, the obstacle blocks a straight line in 144. The paired test requires both versions of a diagonal layout to be solved in exactly three decisions each, with different first moves.

Both checkpoint tables give results in the order **Control / Mean / Ramp / Reward**.

### Demonstrations

| Demonstrations | Two targets /180 | Obstacles /360 | Forced /144 | Pairs /36 |
| --- | --- | --- | --- | --- |
| 100k | 137 / 106 / 94 / 35 | 56 / 44 / 14 / 28 | 9 / 4 / 0 / 3 | 0 / 0 / 0 / 0 |
| 125k | 157 / 153 / 127 / 129 | 29 / 42 / 54 / 30 | 0 / 0 / 4 / 1 | 0 / 0 / 0 / 0 |
| 150k | 170 / 173 / 142 / 143 | 41 / 70 / 56 / 41 | 3 / 0 / 6 / 0 | 0 / 0 / 0 / 0 |
| 175k | 178 / 179 / 164 / 162 | 37 / 36 / 38 / 46 | 2 / 0 / 0 / 1 | 0 / 0 / 0 / 0 |
| 200k | 172 / 172 / 165 / 165 | 37 / 32 / 37 / 48 | 3 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |
| 250k | 180 / 169 / 179 / 175 | 49 / 33 / 45 / 58 | 1 / 0 / 5 / 0 | 0 / 0 / 0 / 0 |
| 300k | 180 / 180 / 175 / 177 | 43 / 64 / 46 / 41 | 0 / 0 / 14 / 0 | 0 / 0 / 0 / 0 |
| 350k | 180 / 180 / 172 / 180 | 48 / 36 / 39 / 38 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |
| 400k | 180 / 180 / 180 / 180 | 59 / 45 / 57 / 40 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |
| 450k | 180 / 180 / 180 / 180 | 54 / 68 / 55 / 40 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |
| 500k | 180 / 180 / 180 / 180 | 44 / 57 / 48 / 36 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |

| Student | First ≥144 | Best two-target result | Both at 500k | First target /180 | Click now /36 | Opening agreement /180 |
| --- | --- | --- | --- | --- | --- | --- |
| Control | 125k | 180 at 250k | 180 | 180 | 2 | 180 |
| Mean | 125k | 180 at 300k | 180 | 180 | 20 | 180 |
| Ramp | 175k | 180 at 400k | 180 | 180 | 27 | 180 |
| Reward | 175k | 180 at 350k | 180 | 180 | 34 | 180 |

Click now starts on the target and requires an immediate click. Opening agreement counts first moves matching the demonstrator. The final three columns use the end of practice. The previous study covered earlier checks from initialization through 100k. [Demonstration results](/home/user/data/research/visual-motor-agent/exp_00432/demos.json).

**Every student solved all 180 two-target games at 400k, 450k and 500k.** Control and Mean first cleared 144 at 125k. Ramp and Reward followed at 175k. Longer practice erased the initial gap on this test. It also left all four students with zero forced detours and zero paired wins at each of the last three checks. Ramp’s 14 detours at 300k all had targets to the left and none survived to the next check.

### Autonomous decisions

| Play | Two targets /180 | Obstacles /360 | Forced /144 | Pairs /36 |
| --- | --- | --- | --- | --- |
| 0 | 180 / 180 / 180 / 180 | 44 / 57 / 48 / 36 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |
| 500 | 180 / 180 / 180 / 180 | 60 / 60 / 48 / 40 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |
| 3k | 172 / 180 / 180 / 180 | 59 / 67 / 57 / 36 | 0 / 0 / 0 / 0 | 0 / 1 / 0 / 0 |
| 6k | 123 / 180 / 180 / 180 | 42 / 76 / 49 / 36 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |
| 12k | 10 / 180 / 180 / 180 | 20 / 85 / 53 / 36 | 1 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |
| 25k | 8 / 180 / 180 / 180 | 24 / 101 / 54 / 39 | 3 / 22 / 0 / 0 | 0 / 0 / 0 / 0 |
| 50k | 8 / 178 / 180 / 180 | 37 / 138 / 74 / 41 | 5 / 43 / 24 / 4 | 1 / 2 / 0 / 0 |
| 75k | 4 / 180 / 180 / 180 | 37 / 141 / 95 / 71 | 9 / 58 / 46 / 28 | 3 / 3 / 0 / 0 |
| 100k | 4 / 178 / 180 / 180 | 41 / 166 / 120 / 99 | 4 / 68 / 59 / 50 | 0 / 3 / 0 / 0 |
| 150k | 4 / 180 / 176 / 175 | 61 / 163 / 131 / 140 | 10 / 64 / 63 / 66 | 2 / 0 / 1 / 2 |
| 200k | 6 / 180 / 176 / 171 | 68 / 164 / 126 / 130 | 10 / 72 / 69 / 64 | 2 / 1 / 0 / 1 |
| 250k | 6 / 168 / 176 / 168 | 68 / 172 / 130 / 146 | 10 / 74 / 69 / 68 | 2 / 0 / 1 / 1 |
| 300k | 4 / 168 / 176 / 162 | 62 / 171 / 103 / 129 | 9 / 78 / 50 / 62 | 2 / 0 / 0 / 1 |
| 350k | 6 / 168 / 176 / 169 | 69 / 156 / 119 / 143 | 9 / 74 / 60 / 68 | 2 / 1 / 0 / 1 |
| 400k | 7 / 168 / 176 / 165 | 75 / 164 / 134 / 139 | 11 / 73 / 68 / 68 | 1 / 0 / 1 / 1 |
| 450k | 7 / 168 / 176 / 159 | 73 / 171 / 113 / 153 | 9 / 71 / 57 / 72 | 2 / 0 / 0 / 1 |
| 500k | 3 / 168 / 176 / 170 | 65 / 166 / 132 / 139 | 8 / 74 / 72 / 64 | 2 / 0 / 0 / 1 |

**Control lost the original game quickly.** Within 6k decisions it had fallen from 180 to 123 wins. At 12k it solved 10. The three students with a teacher still solved 180 at that point. They all cleared 144 at every sampled play age, including the two final checks. Some erosion was visible. Ramp reached 176 at 150k and stayed there, Mean fell to 168 at 250k and stayed there, and Reward moved between 159 and 180 over the course of play.

## Same boards, different levels of retention

A total can hide several kinds of change. The table partitions the two-target games solved at the switch into those won at every sampled check, those missed at least once then recovered by the end, and those lost at the end. New wins were missed at the switch and solved at the end. Checkpoints cannot reveal changes between checks.

| Student | At switch | Every check | Recovered | Lost at end | New | Final total |
| --- | --- | --- | --- | --- | --- | --- |
| Control | 180 | 3 | 0 | 177 | 0 | 3 |
| Mean | 180 | 166 | 2 | 12 | 0 | 168 |
| Ramp | 180 | 176 | 0 | 4 | 0 | 176 |
| Reward | 180 | 146 | 24 | 10 | 0 | 170 |

These two-target results use only games that the named student and Control both solved at the switch. Cells give **student / Control**.

| Student | Common wins | 100k | 250k | 450k | 500k |
| --- | --- | --- | --- | --- | --- |
| Mean | 180 | 178 / 4 | 168 / 6 | 168 / 7 | 168 / 3 |
| Ramp | 180 | 180 / 4 | 176 / 6 | 176 / 7 | 176 / 3 |
| Reward | 180 | 180 / 4 | 168 / 6 | 159 / 7 | 170 / 3 |

The obstacle test can reveal a different pattern. Here, retained means solved at both endpoints, including recoveries.

| Student | Obstacles at switch | Retained | Lost | New | Final total |
| --- | --- | --- | --- | --- | --- |
| Control | 44 | 13 | 31 | 52 | 65 |
| Mean | 57 | 52 | 5 | 114 | 166 |
| Ramp | 48 | 36 | 12 | 96 | 132 |
| Reward | 36 | 34 | 2 | 105 | 139 |

Ramp won the same 176 two-target games at every check. Reward ended only six games behind Ramp, but its total includes 24 recoveries. Mean retained 52 of its 57 original obstacle games and added 114. This was the highest final obstacle score of the four students.

## Did the extra practice help? Did the extra play hurt?

The first two columns compare the old and new study at **the same play age**. The third follows the new students to 500k. Each cell gives two-target games, obstacles and forced detours. Live percentages cover the indicated 100k decisions.

| Student | 100k practice + 100k play | 500k practice + 100k play | 500k practice + 500k play | Short study live | New first 100k | New last 100k |
| --- | --- | --- | --- | --- | --- | --- |
| Control | 5 / 44 / 2 | 4 / 41 / 4 | 3 / 65 / 8 | 21.6% | 23.8% | 17.7% |
| Mean | 73 / 53 / 12 | 178 / 166 / 68 | 168 / 166 / 74 | 49.4% | 82.4% | 78.7% |
| Ramp | 86 / 71 / 22 | 180 / 120 / 59 | 176 / 132 / 72 | 53.3% | 90.4% | 92.4% |
| Reward | 25 / 30 / 13 | 180 / 99 / 50 | 170 / 139 / 64 | 35.3% | 75.7% | 79.8% |

These are changes **within the new study** between the 100k and 500k play checks, in games gained / lost. A game solved at both endpoints counts in neither column.

| Student | Two targets | Obstacles | Forced detours |
| --- | --- | --- | --- |
| Control | +0 / −1 | +28 / −4 | +4 / −0 |
| Mean | +2 / −12 | +30 / −30 | +12 / −6 |
| Ramp | +0 / −4 | +20 / −8 | +13 / −0 |
| Reward | +0 / −10 | +59 / −19 | +22 / −8 |

At the same 100k play age, the longer practice raised two-target scores by 105 for Mean, 94 for Ramp and 155 for Reward versus vm-00431. Control solved four games compared with five before. Between 100k and 500k of play, Ramp lost four two-target games. At 500k it solved all 59 forced detours from 100k plus 13 more. Some disappeared and later returned. Mean's unchanged obstacle total of 166 hides 30 losses and 30 gains.

## What happened while the students controlled the cursor?

Each student chose the brightest predicted command averaged over the first four frames, less 0.18 times the fading visit count for a known destination. Counts halve every four decisions. The world rendered the chosen command with noisy lighting and supplied the real board. The model learned from these observations after every decision. No replay or temperature sampling was used. A hit refreshed the target and obstacle. Twelve unsuccessful decisions ended the attempt and reset the game.

Live success divides hits by completed attempts. We assign each attempt to the interval in which it ended. A final unfinished attempt is excluded. Last minus first uses percentage points. Students used the same world and lighting seeds but could create different histories.

| Student | 0–100k | 100–200k | 200–300k | 300–400k | 400–500k | Last minus first | All hits / resolved |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Control | 23.8% | 17.6% | 17.1% | 17.1% | 17.7% | -6.04 | 8,505/45,498 (18.7%) |
| Mean | 82.4% | 80.7% | 79.8% | 78.3% | 78.7% | -3.67 | 53,862/67,358 (80.0%) |
| Ramp | 90.4% | 92.4% | 92.3% | 92.6% | 92.4% | +2.00 | 65,599/71,276 (92.0%) |
| Reward | 75.7% | 80.0% | 79.5% | 79.2% | 79.8% | +4.14 | 50,603/64,178 (78.8%) |

| Student | Timeouts | Wrong clicks | Block collisions | Recovered / attempts with collisions | Explorer overrides |
| --- | --- | --- | --- | --- | --- |
| Control | 36,993 | 21,861 | 12,067 | 2,660/11,344 | 12,196 |
| Mean | 13,496 | 4,271 | 34,296 | 20,801/29,565 | 17,624 |
| Ramp | 5,677 | 2,069 | 34,734 | 26,084/30,714 | 11,312 |
| Reward | 13,575 | 18,140 | 31,457 | 17,100/28,729 | 22,284 |

Recovery means a hit in the same attempt after touching the obstacle. An override counts a command changed by the visit rule.

**Ramp performed best in live play.** It succeeded on 65,599 of 71,276 resolved attempts, including 26,084 of the 30,714 attempts with a collision. It averaged 92.4% over its last 100k. Mean dropped 3.67 percentage points from the first block to the last, while Reward gained 4.14 points. The lower live scores of Mean and Reward hide different behavior. Mean made 4,271 wrong clicks and Reward made 18,140.

At the last unassisted test each direction has 36 forced detours. Shortest and collision-free counts are for the 144 forced games. Wrong clicks count individual actions over all 360 obstacle games.

| Student | Up / Down / Left / Right | Shortest | Collision-free | Wrong clicks |
| --- | --- | --- | --- | --- |
| Control | 8 / 0 / 0 / 0 | 2 | 8 | 193 |
| Mean | 8 / 0 / 30 / 36 | 12 | 16 | 18 |
| Ramp | 0 / 0 / 36 / 36 | 3 | 5 | 1652 |
| Reward | 0 / 2 / 33 / 29 | 2 | 21 | 637 |

### Why live success can coexist with a failure on vertical detours

Ramp solved **72 of 72 horizontal** forced detours and **0 of 72 vertical** ones in the final unassisted test. To interpret that difference we made a [supplementary count](../dev/cursorstretch_routes.py) of the [recorded live attempts](/home/user/data/research/visual-motor-agent/exp_00432/live-routes.json) that started with the obstacle strictly between the cursor and target on the same row or column.

| Student | Horizontal hits / attempts | Vertical hits / attempts | Vertical hits with an override |
| --- | --- | --- | --- |
| Control | 54/1,217 (4.4%) | 89/1,240 (7.2%) | 15 |
| Mean | 1,722/1,780 (96.7%) | 719/1,747 (41.2%) | 142 |
| Ramp | 1,859/1,881 (98.8%) | 1,321/1,747 (75.6%) | 280 |
| Reward | 1,262/1,743 (72.4%) | 590/1,668 (35.4%) | 130 |

Of Ramp’s 1,321 live successes on vertical detours, 1,041 involved no command change by the visit rule during that attempt. Live play used different starting positions, histories and lighting, excluded the reserved test combinations, and spanned all 500k updates. These counts alone cannot determine why the final policy failed the vertical test. The comparison also shows how little vertical detours contribute to the overall live rate, just 1,747 of Ramp’s 71,276 attempts.

## How well did the moving averages play?

The teachers never acted in training. We evaluated each separately without further learning. Each cell gives two-target games, obstacle games, forced detours and paired wins.

| Play decisions | Mean teacher | Ramp teacher | Reward teacher |
| --- | --- | --- | --- |
| 0 | 180 / 60 / 0 / 0 | 180 / 52 / 0 / 0 | 180 / 40 / 0 / 0 |
| 100k | 180 / 158 / 64 / 3 | 180 / 120 / 60 / 0 | 180 / 93 / 49 / 0 |
| 200k | 180 / 172 / 75 / 1 | 176 / 133 / 70 / 1 | 166 / 144 / 72 / 1 |
| 300k | 168 / 163 / 74 / 0 | 176 / 120 / 62 / 1 | 167 / 140 / 70 / 2 |
| 400k | 168 / 160 / 72 / 0 | 176 / 130 / 66 / 1 | 168 / 145 / 72 / 1 |
| 450k | 168 / 166 / 72 / 0 | 176 / 131 / 68 / 0 | 167 / 150 / 72 / 1 |
| 500k | 168 / 169 / 71 / 0 | 176 / 129 / 72 / 0 | 166 / 147 / 68 / 1 |

The final teachers were close to their students on the two-target game. Mean's teacher solved three more obstacle games than its student, Ramp's solved three fewer, and Reward's solved eight more. No teacher solved more than three pairs at any check.

Disagreement is the sum of mean squared prediction differences in latent space and pixels. The weighted column averages the actual contribution to the objective across decisions. Reward discounted 395,955 practice updates and 194,011 play updates.

| Student | Practice weight | Disagreement | Weighted | Play weight | Disagreement | Weighted |
| --- | --- | --- | --- | --- | --- | --- |
| Mean | 0.571546 | 0.000236 | 0.000135 | 0.571546 | 0.000094 | 0.000054 |
| Ramp | 0.560115 | 0.000286 | 0.000137 | 0.571546 | 0.000079 | 0.000045 |
| Reward | 0.287281 | 0.000308 | 0.000070 | 0.650780 | 0.000116 | 0.000089 |

## Planned comparisons

At both 450k and 500k of play we sought at least 144 two-target games for retention and 18 pairs for anticipation. The comparative test requires 18 or more extra obstacle wins, no fewer forced detours and at most nine fewer two-target games at both ages. The live test requires a gain of five percentage points across the complete 500k play phase. Each difference subtracts the second student from the first. The last two columns name the student that passed in either direction.

| Students | Live points | Obstacle difference 450k / 500k | Forced | Two targets | Live winner | Unassisted winner |
| --- | --- | --- | --- | --- | --- | --- |
| Mean minus Control | +61.27 | +98 / +101 | +62 / +66 | +161 / +165 | Mean | Mean |
| Ramp minus Control | +73.34 | +40 / +67 | +48 / +64 | +169 / +173 | Ramp | Ramp |
| Reward minus Control | +60.15 | +80 / +74 | +63 / +56 | +152 / +167 | Reward | Reward |
| Ramp minus Mean | +12.07 | -58 / -34 | -14 / -2 | +8 / +8 | Ramp | Mean |
| Mean minus Reward | +1.12 | +18 / +27 | -1 / +10 | +9 / -2 | Neither | Neither |
| Ramp minus Reward | +13.19 | -40 / -7 | -15 / +8 | +17 / +6 | Ramp | Neither |

All three students with teachers beat Control on both comparative criteria. Ramp led Mean on live success by 12.07 percentage points, while Mean passed the unassisted comparison against Ramp. Mean had 58 and 34 more obstacle wins and exactly eight fewer two-target games at both checks. Its comparison with Reward missed the detour guard by one game at 450k. No student met the 18-pair anticipation threshold. Final paired wins were 2 for Control, 0 for Mean, 0 for Ramp and 1 for Reward.

## Limitations

One shared seed and the same open boards limit generalization. Student behavior changes the stream of future training examples, so we cannot attribute the differences in play to teacher strength alone. The original two-target test saturated during practice. Retention on those boards says little about routing around a new obstacle, and the very low paired scores leave anticipation unresolved.

## Verification and reproduction

Use the project's [CPU and CUDA environments](../CLAUDE.md) from this directory. The [Makefile](Makefile) expects the vm-00222 frozen vision, vm-00423 practice data and vm-00431 archive in the project data folder. Use an empty output directory and an RTX 3090. The four students shared card 0.

```sh
export OUT="$(mktemp -d)"
make test run
(cd ../dev && ./venv/bin/python cursorstretch_routes.py --out "$OUT") > "$OUT/live-routes.json"
```

[Action verification](/home/user/data/research/visual-motor-agent/exp_00432/verify.log) · [Sampled predictions and updates](/home/user/data/research/visual-motor-agent/exp_00432/audit.log) · [Scoring code](../dev/cursorstretch_scores.py) · [File hashes](/home/user/data/research/visual-motor-agent/exp_00432/SHA256RESULT)

A [clean copy of the tag](/home/user/data/research/visual-motor-agent/exp_00432/tag-verification.log) passed 454 tests, the action audits and sampled optimizer checks. Starting with saved trajectories and checkpoints, it reproduced all forecasts, scores, graphics, HTML and video byte for byte. This verification did not repeat the full training.

## Next

Use the saved Ramp and Mean checkpoints to test the same horizontal and vertical layouts with the visit rule on and off, with learning frozen in both cases. Match the recent frame history as well as the board, then compare familiar and reserved obstacle positions. This would help separate reliance on exploration from a failure to generalize. It requires no new training.
