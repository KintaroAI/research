# vm-00448 · Predicting eight moves around walls

**Complete · 2026-12-25.** Source `exp/vm-00448` · [Plan](../tasks/00463-maze-moves.md) · [Reproduce](Makefile)

**After 500k more training ticks on mazes, one Transformer predicted eight consecutive shortest-path moves on 43/288 unseen mazes, compared with 0 before. With real feedback and learning off it clicked 228/288 targets, compared with 1 before maze training.** With no feedback, 119/288 four-move plans were optimal and 0/288 eight-move forecasts also drew every board correctly. It solved 178/180 old clear routes with a moving history, versus 177 before. One seed.

[Inspect the same mazes at both checkpoints](/home/user/data/research/visual-motor-agent/exp_00448/comparison.html) · [Watch navigation](/home/user/data/research/visual-motor-agent/exp_00448/videos/forecast.mp4) · [1M weights](/home/user/data/research/visual-motor-agent/exp_00448/demo/weights/1000000.npy) · [All scores](/home/user/data/research/visual-motor-agent/exp_00448/eval/summary.json)

## What did the Transformer learn to predict?

We asked whether teaching longer routes improves eight-move forecasts and whether the same model can navigate by choosing one move at a time. One script finds a shortest route by breadth-first search. The Transformer learns from pixels showing each executed command and its resulting board. During the tests only the Transformer decides what to do. The script scores its decisions afterward.

Each checkpoint sees the same 288 held-out mazes. The last 24 frames show earlier demonstrations ending with the click that reveals the starting maze. The shortest routes take 8–20 moves before clicking, so all eight predictions are testable. A move counts as optimal if it reduces the remaining shortest distance by one. Where two moves are equally good, either earns credit. The first three score columns require consecutive optimal moves in one forecast. The last two use real feedback, with up to 32 decisions including the click.

| Training ticks | First move | First four | All eight | Clicked target | Clicked in minimum steps |
| --- | ---: | ---: | ---: | ---: | ---: |
| 500k | 93 | 9 | 0 | 1 | 0 |
| 600k | 168 | 45 | 8 | 51 | 9 |
| 700k | 179 | 56 | 14 | 157 | 78 |
| 800k | 205 | 72 | 18 | 208 | 135 |
| 900k | 219 | 109 | 34 | 228 | 155 |
| 1M | 238 | 119 | 43 | 228 | 180 |

![Maze forecasts and navigation](images/accuracy.png)

### Single forecast, no feedback

The simulator applies the eight proposed commands from the same starting board. Every column below counts complete sequences through that step out of 288. On 254 mazes the teacher encountered more than one optimal choice during these eight moves. Teacher match requires choosing the same route as the scripted teacher. Board match uses the actual consequences of the proposed moves, including mistakes. Joint requires both an optimal sequence and a correct picture of every resulting board. Board scoring checks all 36 cells, including the cursor, target and walls.

| Through step | Optimal at 500k | Optimal at 1M | Teacher match at 1M | Board match at 1M | Joint at 1M |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 93 | 238 | 222 | 172 | 166 |
| 2 | 36 | 193 | 162 | 73 | 72 |
| 3 | 15 | 156 | 124 | 33 | 32 |
| 4 | 9 | 119 | 86 | 9 | 8 |
| 5 | 5 | 91 | 60 | 4 | 4 |
| 6 | 1 | 73 | 45 | 1 | 1 |
| 7 | 0 | 58 | 35 | 1 | 1 |
| 8 | 0 | 43 | 23 | 0 | 0 |

Comparing the first prediction to the teacher’s path one frame at a time, the 1M model placed the cursor correctly in 607/2,304 frames, the goal in 2,303 and the entire wall layout in 2,301. An alternative optimal route can change the expected cursor position. The board-match column above allows for this by scoring the result of the model's own commands.

The frozen encoder and decoder, given the actual future frames, preserved 2,304/2,304 commands and 2,304/2,304 boards. This checks whether the visual representation can carry an accurate answer. The Transformer gets only the preceding frames.

### Outcomes by route length

Each group has 96 mazes. Clicks can include extra steps. A shortest completion must reach the target in the minimum number of moves and then click immediately.

| Moves to target | Eight optimal, 500k | Eight optimal, 1M | Clicks, 500k | Clicks, 1M | Shortest, 1M |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8–11 | 0 | 14 | 1 | 78 | 57 |
| 12–15 | 0 | 17 | 0 | 77 | 64 |
| 16–20 | 0 | 12 | 0 | 73 | 59 |

## What happens at a wall?

In a separate test using the same mazes, each checkpoint sees the same 24-frame histories ending in an attempted move into an obstacle. We ask whether the next predicted move immediately reduces the remaining distance. The final two columns below are from free play. A blocked move pushes against a wall or the edge. A missed click also leaves the cursor in place.

| Checkpoint | Optimal after contact /288 | Repeated failed command /288 | Blocked moves / decisions | Missed clicks |
| --- | ---: | ---: | ---: | ---: |
| 500k | 95 | 103 | 8,799/9,198 (95.7%) | 1 |
| 600k | 161 | 68 | 6,707/8,340 (80.4%) | 0 |
| 700k | 186 | 51 | 3,793/6,687 (56.7%) | 0 |
| 800k | 198 | 37 | 2,261/5,757 (39.3%) | 0 |
| 900k | 223 | 24 | 1,723/5,433 (31.7%) | 0 |
| 1M | 214 | 33 | 1,689/5,365 (31.5%) | 0 |

At 1M the cursor reached 229 targets and clicked 228. Across all mazes the mean remaining distance went from 13.66 at the start to 2.63 at the click or timeout. The 228 completed games used 139 extra moves in total.

### Does replanning change the route?

In this additional reading of the saved games we compare the eight commands issued together with the first eight actually executed using new observations. ‘Optimal both ways’ counts starts where both sequences were optimal, even if they took different routes. The last column counts identical eight-command sequences, including mistakes.

| Training ticks | Optimal in one forecast | Optimal with replanning | Optimal both ways | Identical commands |
| --- | ---: | ---: | ---: | ---: |
| 500k | 0 | 0 | 0 | 1 |
| 600k | 8 | 17 | 1 | 11 |
| 700k | 14 | 102 | 10 | 5 |
| 800k | 18 | 150 | 15 | 2 |
| 900k | 34 | 172 | 32 | 11 |
| 1M | 43 | 192 | 40 | 21 |

Fresh observations helped the model make eight optimal moves on 192 starts, including 152 where the original forecast went wrong. The number of clicks stayed at 228 over the last 100k training ticks, while shortest completions rose from 155 to 180.

During actual play, 97 of the 288 final games included a blocked direction with time left to respond. After that first contact, the model immediately repeated its failed command in 43 games, eventually moved in 63 and eventually clicked in 37. These are overlapping counts. They measure reactions in the model’s own histories. The fixed recovery test above provides the same history to each checkpoint. [Replanning and contacts](/home/user/data/research/visual-motor-agent/exp_00448/eval/choices.json).

### Paired changes on the same starts

Gains happened on mazes where only the 1M model succeeded. Losses happened where only the 500k model succeeded.

| Outcome | Both | Gained | Lost | Neither |
| --- | ---: | ---: | ---: | ---: |
| First move | 81 | 157 | 12 | 38 |
| Four moves | 5 | 114 | 4 | 165 |
| Eight moves | 0 | 43 | 0 | 245 |
| Eight moves and boards | 0 | 0 | 0 | 288 |
| Click | 0 | 228 | 1 | 59 |
| Shortest completion | 0 | 180 | 0 | 108 |
| Recovery | 87 | 127 | 8 | 66 |

## What happened to the earlier skill?

We used the original [vm445](../00445-eight-moves/README.md) games with one obstacle and a 12-decision limit. The 180 clear routes appear twice, first after 24 copies of a still board and then with the original moving history. The 144 forced detours are separate. The final two columns use a moving history and require matching the original horizontal-first teacher. The last also requires both boards to be exact.

| Checkpoint | Still /180 | Moving /180 | Detours /144 | Teacher’s first move /180 | First two moves and boards /161 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 500k | 153 | 177 | 16 | 179 | 117 |
| 600k | 176 | 142 | 33 | 64 | 5 |
| 700k | 178 | 168 | 62 | 56 | 6 |
| 800k | 179 | 176 | 94 | 88 | 5 |
| 900k | 180 | 176 | 94 | 87 | 11 |
| 1M | 179 | 178 | 106 | 97 | 13 |

The agent kept its ability to reach and click the old clear targets, while its forecast accuracy fell. Some other routes are valid. Even when the simulator follows the model’s own proposed first command, correct next boards fell from 141/180 to 85/180. That comparison removes the teacher’s route preference.

## How the training stream changed

The additional 500k training windows included seven predictions still waiting for complete outcomes at the 500k boundary. The cursor finished its old goal in two ticks, then saw 33,077 maze starts with 31,397 distinct wall patterns. It completed 33,076 of these layouts, with five actions on the final unfinished layout. Completed shortest paths averaged 14.02 moves excluding clicks and the 3,307 injected failures. Every path needed extra movement around obstacles. The failures occur once per full group of ten routes, each a blocked command with its real unchanged board followed by shortest-path recovery. We reserved the 288 evaluation wall patterns and 611 distinct lead-in wall patterns. Of the latter, 601 remained visible after trimming each history to 24 frames.

The original demonstrations contained 5,295/499,993 (1.06%) eight-frame windows without a click. The added stream offers 235,385/500,000 (47.08%). Allowing a click as the eighth command makes 268,461/500,000 (53.69%) command windows end on or before that click. All eight command and board targets precede any random replacement on every one of the 288 test starts.

We sampled 6 to 10 walls on the existing 6 × 6 board. The generator opens cells around a winding path only while preserving its shortest length, then checks the distance by breadth-first search. The mean shortest route required 9.60 moves beyond the unobstructed distance. On tied routes the teacher prefers the old horizontal-first command when optimal, then tries Up, Down, Left and Right. The only extra attempts in demonstrations are the requested blocked moves. The demonstrations reach the Transformer only through the observed frames. [Training counts](/home/user/data/research/visual-motor-agent/exp_00448/curriculum.json).

We restored the [vm447](../00447-frozen-eight/README.md) demonstration checkpoint with its Adam moments, 499,993 completed updates and learning rate of 0.00003. Training ends at 999,993 updates. One six-block, width-192 Transformer sees six latent groups from the last 24 images and predicts two groups for the next eight. The [vm444 Moving](../00444-moving-board/README.md) encoder and decoder stay frozen. The brightest command square in the first prediction chooses the action during play. The simulator returns the real board and executed command with a fresh speckle pattern, then the model replans. Tests use no learning, sampling, search or extra guidance.

## Limits

One initialization, a single demonstration stream and one set of held mazes give an initial comparison. Longer training, new wall geometry, a new teacher and recovery examples all change together. We cannot tell how much each contributed. The held mazes use new wall patterns from the same generator. Other map distributions and forecasts beyond eight moves remain untested. The earlier tests track retention on fixed inputs. Some cursor and target pairs may recur in new multi-wall contexts. The closed exam stayed sealed.

## Reproduction

Use the [Makefile](Makefile) with the vm444, vm445 and vm447 archives and a fresh output directory. Set `PYTHON` and `TORCH` to absolute interpreter paths if the environments differ. Training used an RTX 3090. The first command runs the tests, training and evaluation. The second regenerates the stream and checks samples of the training updates.

```sh
make test run OUT=/tmp/vm448-copy
make replay OUT=/tmp/vm448-copy
```

[Generator](../dev/mazecursor.py) · [Training](../dev/mazecursor_train.py) · [Model](../dev/eight.py) · [Curriculum](../dev/mazecursor_data.py) · [Evaluation](../dev/mazecursor_eval.py) · [Replanning](../dev/mazecursor_choices.py) · [Independent checks](../dev/mazecursor_verify.py) · [Replay](../dev/mazecursor_replay.py) · [Viewer](../dev/mazecursor_media.py) · [Archive](/home/user/data/research/visual-motor-agent/exp_00448/SHA256RESULT)

A [clean copy of the tag](/home/user/data/research/visual-motor-agent/exp_00448/tag-verification.log) passed 161 tests, the visual audits and CPU checks. It regenerated the full maze stream, test inputs, frozen games, scores, viewer and video byte for byte. GPU replay matched the first and last 500 new updates, including the losses, both endpoint weight vectors, Adam moments and clocks. The intermediate training updates were checked from saved observations, states and sample losses.

## Next

Keep the 1M weights as a reference. To test whether the predictor loses track of the moving cursor, compare two matched continuations. Keep ordinary training in one and in the other give more weight to pixels that change between consecutive frames of the same scene. Exclude the light strip and random target replacements from the extra weight. Use the same tests for the first eight commands, complete boards, recovery and retention. Confirm any gain on another seed.
