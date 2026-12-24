# vm-00422 · Can a cursor learn to avoid visible obstacles through play?

**Complete · 2026-12-24.** Source `exp/vm-00422` · [Plan](../tasks/00437-cursor-obstacles.md) · [Familiarity without obstacles](../00421-cursor-familiarity/README.md) · [Makefile](Makefile)

**Familiarity broke the repetition loop during play. Neither learner developed reliable obstacle avoidance or kept its old skill.** Explorer completed 3,345 of 9,784 resolved targets (34.2%) with the rule available. Ordinary completed 19 of 8,345 (0.23%) and learned to click in place. At 100k without help, Explorer solved just one of 360 obstacle layouts and retained 6 of 180 two-target games on the original board. Ordinary scored zero on both.

[Explore live and frozen games](/home/user/data/research/visual-motor-agent/exp_00422/comparison.html) · [Watch the comparison](/home/user/data/research/visual-motor-agent/exp_00422/videos/forecast.mp4)

![Obstacle performance and retention in the two runs](images/accuracy.png)

## What changed when the block appeared?

Both learners began with [vm-00411 Ordinary](../00411-cursor-squares/README.md) after 100,000 demonstrations on an empty board, including its Adam state. We first evaluated that checkpoint with no further learning. It completed both targets on all 180 reserved empty games, yet clicked the target in just 6 of the 360 single-target obstacle games. It issued Click as its very first command on 155 of them, always too early.

The games differ in difficulty. For a closer comparison we matched the initial cursor and target positions across existing test files. **On 80 of 114 matching layouts, adding the block changed the first move.** It changed the number of immediate clicks from zero to 43. This exploratory comparison uses 101 distinct cursor–target pairs, with some appearing under two block placements. Since nothing has moved yet, the visual change alone is enough to disrupt selection. That does not identify whether the cause lies in the frozen vision system, the Transformer or their interaction.

## What the agent sees and learns

- Each 64 × 64 observation contains the usual 6 × 6 board and five command lights. A 7 × 7 solid gray tile (intensity 122) blocks one cell. Trying to enter it consumes a turn without moving. A successful click keeps the cursor and recent visual history, and immediately replaces both target and obstacle. After 12 unsuccessful decisions the game records a timeout and restarts with a fresh cursor and history. All legal one-block boards admit a route and click inside that limit.
- At each new target, a fair coin selects configurations on or off the old horizontal-first route. The route helps choose the challenge. No route or position labels enter the model. The same random seeds control layouts (43701) and lights (43702), but the games diverge as the actions do. Only a successful click ends an attempt early. Play continues after the second click as after the first.
- Each learner uses the previous 24 frames to forecast eight. The brightest mean command patch across the first four predicted frames determines the proposal. Ordinary executes it directly. Explorer subtracts 0.18 times the familiarity of a previously observed destination before choosing. Visits count with a four-decision half-life. Untried actions have no penalty. Memory uses unlit board pixels and clears for each new target. It has no knowledge of blocked cells.
- The world renders the chosen square with 48 random bright pixels in each of four frames, then shows four real outcome frames. Both learners take one dense Adam step per decision at 0.000003, with the original vision frozen. They predict their own actions as well as their consequences. There is no reward, correct-move label, teaching replay or gradient through action selection. A click at the wrong place is still an observed command to learn from.

## What transferred to play without help?

At each checkpoint we disabled learning and familiarity, used the original byte-rounded reader and gave both models identical starts. No training target ever appeared together with either of its two reserved obstacle cells. All 360 obstacle tests use those reserved combinations. The 36 pairs share initial cursor and diagonal target positions. In each pair the obstacle swaps sides, so the first move of a shortest route has to change. Noise is matched within each pair.

**First** counts pairs where both first moves take the free direct route. **Three** counts pairs where both games finish in two moves and a click. **Pair** allows 12 actions per game. **Clicked** and **Clean** count completed obstacle games out of 360, with Clean requiring no collision with the block. The last two columns count the original empty-board games out of 180, one target or both. The initial weights were identical.

| Model | Decisions | First | Three | Pair | Clicked | Clean | Empty first | Empty both |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Initial | 0 | 8 | 0 | 0 | 6 | 6 | 180 | 180 |
| Ordinary | 500 | 3 | 0 | 0 | 0 | 0 | 162 | 147 |
| Ordinary | 3k | 0 | 0 | 0 | 0 | 0 | 160 | 150 |
| Ordinary | 6k | 0 | 0 | 0 | 0 | 0 | 167 | 159 |
| Ordinary | 12k | 0 | 0 | 0 | 0 | 0 | 153 | 132 |
| Ordinary | 25k | 0 | 0 | 0 | 0 | 0 | 89 | 39 |
| Ordinary | 50k | 0 | 0 | 0 | 0 | 0 | 27 | 6 |
| Ordinary | 75k | 0 | 0 | 0 | 0 | 0 | 13 | 0 |
| Ordinary | 100k | 0 | 0 | 0 | 0 | 0 | 8 | 0 |
| Explorer | 500 | 7 | 0 | 0 | 3 | 3 | 169 | 164 |
| Explorer | 3k | 7 | 0 | 0 | 9 | 9 | 173 | 167 |
| Explorer | 6k | 7 | 0 | 0 | 10 | 10 | 175 | 172 |
| Explorer | 12k | 9 | 3 | 4 | 21 | 21 | 165 | 152 |
| Explorer | 25k | 9 | 0 | 0 | 13 | 13 | 150 | 119 |
| Explorer | 50k | 9 | 3 | 3 | 20 | 20 | 114 | 67 |
| Explorer | 75k | 9 | 1 | 2 | 22 | 22 | 117 | 76 |
| Explorer | 100k | 6 | 0 | 0 | 1 | 1 | 39 | 6 |

**Both missed the planned criteria.** We required 18 of 36 pairs in three moves per game and a gain of nine pairs from baseline, at both 75k and 100k. Explorer scored one and zero, versus zero and zero for Ordinary. Its lead fell short of the four-pair comparison threshold. The retention requirement was 144 of 180 empty pairs at both checks. Explorer managed 76 then 6, and Ordinary zero then zero.

The clearest short-lived example is **Explorer at 12k, pair 1**. Select “Explorer · Pair 1 at 12k” in the viewer or jump to 00:58 in the video. With the left cell blocked it issued Up, Left, Click. With the upper cell blocked it issued Left, Up, Click. Pairs 3 and 17 showed the same two sequences. All three successes had the goal above and to the left. By 25k none passed the three-turn test. At 50k the model solved pairs 1, 3 and 5 with those same two sequences. Even before obstacle learning, all eight pairs with two correct first choices had goals above and to the left. At 100k neither model could solve both halves of a pair even with the full 12 decisions per game.

### Where were the clicks?

Diagonal counts the 72 games making up the pairs. The aligned 144 start with an obstacle directly between cursor and goal, so reaching it requires two extra moves. The other 144 have the block on the usual route but admit an equally short alternative. Familiar pairs and aligned clicks use the empty-board controls, including 36 starts with cursor already on target.

| Model | Decisions | Diagonal / 72 | Detour / 144 | Alternate / 144 | Familiar pairs / 180 | Aligned clicks / 36 |
| --- | --- | --- | --- | --- | --- | --- |
| Initial | 0 | 6 | 0 | 0 | 180 | 36 |
| Ordinary | 12k | 0 | 0 | 0 | 156 | 36 |
| Ordinary | 50k | 0 | 0 | 0 | 0 | 36 |
| Ordinary | 75k | 0 | 0 | 0 | 1 | 36 |
| Ordinary | 100k | 0 | 0 | 0 | 0 | 36 |
| Explorer | 12k | 15 | 0 | 6 | 157 | 36 |
| Explorer | 50k | 13 | 1 | 6 | 55 | 22 |
| Explorer | 75k | 14 | 4 | 4 | 56 | 9 |
| Explorer | 100k | 1 | 0 | 0 | 2 | 2 |

### Repetition can hide behind low collision counts

First commands below are Up, Down, Left, Right and Click across 360 starts. Click actions include all clicks during the test. Reached counts games that put the cursor on target. Bumped counts games with any block collision. Recovered counts successful clicks in those games.

| Model | Decisions | First U / D / L / R / C | Click actions / all | Reached | Bumped | Recovered |
| --- | --- | --- | --- | --- | --- | --- |
| Initial | 0 | 106 / 37 / 57 / 5 / 155 | 2,591/4,266 | 6 | 79 | 0 |
| Ordinary | 500 | 3 / 7 / 19 / 0 / 331 | 4,268/4,320 | 0 | 2 | 0 |
| Ordinary | 12k | 0 / 0 / 5 / 0 / 355 | 4,304/4,320 | 0 | 1 | 0 |
| Ordinary | 25k | 0 / 0 / 0 / 0 / 360 | 4,320/4,320 | 0 | 0 | 0 |
| Ordinary | 50k | 0 / 0 / 0 / 0 / 360 | 4,320/4,320 | 0 | 0 | 0 |
| Ordinary | 75k | 0 / 0 / 0 / 0 / 360 | 4,320/4,320 | 0 | 0 | 0 |
| Ordinary | 100k | 0 / 0 / 0 / 0 / 360 | 4,320/4,320 | 0 | 0 | 0 |
| Explorer | 500 | 115 / 90 / 121 / 34 / 0 | 14/4,293 | 27 | 203 | 0 |
| Explorer | 12k | 206 / 26 / 111 / 14 / 3 | 412/4,161 | 21 | 131 | 0 |
| Explorer | 25k | 198 / 11 / 146 / 5 / 0 | 59/4,223 | 16 | 123 | 0 |
| Explorer | 50k | 186 / 9 / 164 / 1 / 0 | 122/4,179 | 35 | 98 | 0 |
| Explorer | 75k | 171 / 8 / 179 / 2 / 0 | 42/4,208 | 43 | 97 | 0 |
| Explorer | 100k | 102 / 1 / 113 / 144 / 0 | 21/4,311 | 35 | 78 | 0 |

Explorer’s 20 successful clicks in the unassisted 50k test all had goals to the left of the start. Across 4,179 commands it chose Right only once. At 100k it reached the target cell in 35 games but completed a click in only one. That one game left the old horizontal-first route unobstructed.

At 25k, Ordinary issued Click on all 4,320 decisions. It had zero collisions, no movement and zero solved layouts. Collision rate alone would reward this behavior.

## Live play during learning

The following tables use unrounded predictions throughout. Explorer may change the action before execution. Each action then becomes part of the next training example. A resolved attempt ends with a hit or a timeout. A target still active at the end is excluded. Wall counts attempts to leave the board. Block counts attempts to enter the obstacle.

| Model | Hits / resolved | Timeouts | Overrides | Cursor moves | Missed clicks | Wall | Block |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Ordinary | 19/8,345 (0.2%) | 8326 | 0 | 326 | 98697 | 0 | 958 |
| Explorer | 3,345/9,784 (34.2%) | 6439 | 6486 | 85719 | 1500 | 7165 | 2271 |

The first two columns below split attempts by whether the obstacle lay on the old route at the start. Recovered counts clicks among resolved attempts with a block collision. Changed and Moved measure the decision immediately after each block collision with a turn left on the same target. A changed command can still leave the cursor stationary.

| Model | On route | Off route | Recovered | Changed next | Moved next |
| --- | --- | --- | --- | --- | --- |
| Ordinary | 0/4,190 (0.0%) | 19/4,155 (0.5%) | 0/84 (0.0%) | 0/874 (0.0%) | 0/874 (0.0%) |
| Explorer | 1,034/4,854 (21.3%) | 2,311/4,930 (46.9%) | 625/2,176 (28.7%) | 2,229/2,229 (100.0%) | 1,438/2,229 (64.5%) |

Explorer changed the next command on **all 2,229** opportunities after a collision. The cursor actually moved on 1,438 of those turns. It went on to click the target in 625 of 2,176 attempts with a collision. Ordinary kept repeating the same move on all 874 opportunities. Its last successful click was at decision 30,369.

An additional check compared the raw proposal after each of those 2,229 collisions with the previously executed command. **The model proposed repeating the blocked move 1,643 times.** Familiarity overrode 1,987 proposals on these turns, including all 1,643 repeats. The high change rate describes the combined controller. It cannot be attributed to the Transformer alone.

Of Explorer’s 3,345 successes, 762 involved an override during that target attempt. Earlier interventions also changed the history, the training data and which games it saw. The other 2,583 successes cannot be treated as a separate trial without help. During the final 10k turns Explorer completed just 142 of 887 resolved targets (16.0%). The aggregate rate hides this decline.

The [full counts](/home/user/data/research/visual-motor-agent/exp_00422/summary.json) include responses after collisions by interval. Each interval covers 10,000 decisions. Hits and timeouts count where the attempt ended. A miss is an unsuccessful click. Overrides count changes from the unadjusted command.

| Through | Ordinary hits | Miss | Block | Overrides | Explorer hits | Miss | Block | Overrides |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 10k | 11/840 | 9331 | 493 | 0 | 601/1,102 | 325 | 433 | 2149 |
| 20k | 4/836 | 9679 | 222 | 0 | 499/1,065 | 166 | 361 | 1002 |
| 30k | 3/835 | 9709 | 231 | 0 | 402/1,011 | 146 | 256 | 622 |
| 40k | 1/834 | 9978 | 12 | 0 | 328/978 | 123 | 199 | 455 |
| 50k | 0/833 | 10000 | 0 | 0 | 317/965 | 144 | 181 | 416 |
| 60k | 0/834 | 10000 | 0 | 0 | 318/975 | 162 | 196 | 450 |
| 70k | 0/833 | 10000 | 0 | 0 | 305/958 | 154 | 150 | 344 |
| 80k | 0/833 | 10000 | 0 | 0 | 263/943 | 125 | 175 | 350 |
| 90k | 0/834 | 10000 | 0 | 0 | 170/900 | 71 | 155 | 337 |
| 100k | 0/833 | 10000 | 0 | 0 | 142/887 | 84 | 165 | 361 |

## Did the model predict that the cursor would stay put?

On each frozen obstacle test, average the forecast brightness of the nine cursor-cross pixels at the **old** position across outcome frames five to eight. Count a predicted stay above 102.5, halfway between the bare tile (37) and cursor (168). The first column tests actual obstacle collisions. The second checks how often the same detector reports a stay on moves that really did change position. A dash means no qualifying actions.

| Model | Decisions | Stay on collision | False stay on movement |
| --- | --- | --- | --- |
| Initial | 0 | 0/847 (0.0%) | 0/380 (0.0%) |
| Ordinary | 12k | 0/12 (0.0%) | 0/4 (0.0%) |
| Ordinary | 50k | — | — |
| Ordinary | 75k | — | — |
| Ordinary | 100k | — | — |
| Explorer | 12k | 0/1,328 (0.0%) | 0/1,307 (0.0%) |
| Explorer | 50k | 0/820 (0.0%) | 12/2,879 (0.4%) |
| Explorer | 75k | 1/779 (0.1%) | 16/2,810 (0.6%) |
| Explorer | 100k | 7/593 (1.2%) | 34/3,400 (1.0%) |

The cross rarely meets this threshold. A continuous comparison gives a little more context. At 25k the median of the same per-decision means for Explorer was 67.86 on collisions and 42.19 on actual moves. At 50k it was 65.94 and 34.72 respectively. Both medians are below the threshold. The darker predictions on movement are consistent with some sensitivity to the outcome, but do not demonstrate reliable prediction of a collision.

This pixel test can miss a weak or blurred cross. It measures the joint forecast for the selected action. It does not ask the model to imagine each alternative action, and the mix of positions and actions differs between checkpoints.

## Verification and limitations

- [World](../dev/cursorblock_world.py) and [trainer](../dev/cursorblock_train.py). The same initial predictor, moments and clocks were used for both 100k streams. [Independent replay](../dev/cursorblock_verify.py) reconstructs the random draws, proposals, familiarity, chosen commands and resulting boards. [GPU checks](../dev/cursorblock_audit.py) rebuild sampled input clips and forecasts and recalculate the first and last updates.
- [Frozen games](../dev/cursorblock_eval.py) use the same Standard empty-board tests and obstacle noise seed 43703. [Independent counting](../dev/cursorblock_check.py) rebuilds board paths and input hashes from predicted command patches. The [scores](../dev/cursorblock_scores.py) and [viewer](../dev/cursorblock_media.py) distinguish live assistance from frozen evaluation. The closed exam stayed sealed.
- One initialization and one seed. The 360 tests cover 72 held-out target–block combinations, all adjacent to the target. Their layouts share positions. The old route is obstructed in 324 of the 360 games, versus about half of live starts. Training can revisit the cursor–target positions from empty tests with a block present. The original empty boards themselves never occur in these training streams.
- The matched initial comparison, directional checks and command breakdown were added after seeing the premature clicks. They use existing predictions and do not change the planned measures. The two live trajectories supply different subsequent training examples, so live results alone cannot isolate learning from the effect of the controller.

From this folder use the project CPU and GPU environments, vm-00222 and vm-00411 archives and an empty output directory. Set DATA to the parent of the archives if needed. Both trainers run concurrently on the RTX 4090. Frozen evaluation uses the RTX 3090 in PCI bus order.

~~~bash
export OUT="$(mktemp -d)"
make test run CARD=1 EVAL_CARD=0
~~~

A clean export of `exp/vm-00422` matched the source manifest and passed 131 tests. It reconstructed the 200,000 actions from live predictions and checked sampled forecasts and Adam updates. It regenerated unassisted empty and blocked gameplay, scores, chart, viewer and video byte for byte from the saved trajectories and checkpoints. This check did not repeat full training.

## Next

First test the effect of obstacle appearance without any learning. Keep the same cursor, target, occupied cell and collision rule. Compare the solid tile with a hollow frame and a dimmer tile on a separate development set, including layouts where the tile leaves the usual path clear. Check premature clicks, movement toward the target and visibility of the occupied cell through the frozen vision model. Then try teaching the original game with the winning marker placed off the route, before ever letting it obstruct a move. That would separate familiarity with the marker from learning to navigate around it.
