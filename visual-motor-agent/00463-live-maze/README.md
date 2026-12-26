# 00463 · What happens when the maze predictor learns from its own play?

**Complete · 2026-12-26.** Source `exp/vm-00463` · [Plan](../tasks/00478-live-maze.md) · [Reproduce](Makefile)

**The frozen predictor clicked 718 targets in 12,000 decisions. The learning predictor clicked 172 and then chose Up for its final 9,067 decisions.** On the same 288 test mazes it went from 285 successes to zero. In its final frozen test it could still predict its own next board correctly 98.6% of the time because most moves went nowhere.

[Inspect all 12,000 learner decisions](/home/user/data/research/visual-motor-agent/exp_00463/comparison.html) · [Watch three matched games](/home/user/data/research/visual-motor-agent/exp_00463/videos/forecast.mp4) · [All scores](/home/user/data/research/visual-motor-agent/exp_00463/summary.json) · [Run lengths and ties](/home/user/data/research/visual-motor-agent/exp_00463/diagnostics.json)

![Clicks in each thousand decisions and frozen tests of the learning predictor](images/accuracy.png)

## When did play change?

Both predictors started from [vm453](../00453-wall-moves/README.md) after one million movements, with frozen [vm451 vision](../00451-paired-vision-tuning/README.md). The first 110 commands matched. In the first 2,000 decisions the learner clicked 122 targets and the control clicked 117. The learner made its last successful click at decision 2,859. From decision 2,934 through 12,000 it chose Up every time, across changes of maze. Up won strictly. No two command squares tied for the maximum anywhere in the learning run.

| Live play, 12,000 decisions each | Frozen | Learning |
| --- | ---: | ---: |
| Successful clicks | 718 | 172 |
| Timeouts | 20 | 291 |
| Shortest finishes | 589 | 152 |
| Steps in the unfinished final game | 4 | 21 |
| Blocked by an internal wall | 266 | 4,900 |
| Blocked by a board edge | 2 | 4,100 |
| Same stalled command as on the preceding step of this game | 102 | 8,677 |

The arms played mazes in the same order and progressed at different speeds. Both finished the first 463 games, including timeouts. On that common prefix the frozen predictor clicked 450 targets in 7,496 decisions and the learner clicked 172 in 11,979 decisions. Both solved 167 mazes, only the frozen model solved 283, only the learner solved five, and both failed eight. The control finished 376 by a shortest route and the learner finished 152.

The [interactive replay](/home/user/data/research/visual-motor-agent/exp_00463/comparison.html) shows the brightness of the five predicted command squares. These are pixel intensities. The model does not provide calibrated probabilities. The replay pairs decisions on the same maze and step where possible.

The video shows maze 1, maze 181 where the run of Up commands began, and maze 404. In the last example the learner tried the same internal wall 32 times. It predicted 30 of the 31 scored results correctly. The control clicked the target in 13 decisions. Each side holds its terminal move for comparison. The simulator panel shows the attempted outcome before any random replacement.

## Did the learner lose skills on fixed tests?

We froze each checkpoint and repeated the original 288 starts and their histories with up to 32 decisions per game. For a separate prediction test, we inserted each of the five actions into the same initial history and checked the forecast of the resulting board. A correct board requires all 36 tile labels. Wall attempts stop the cursor and legal moves change its cell. All five means all five resulting boards on that start were correct.

| Decisions | Solved / 288 | Shortest / 288 | Wall / 387 | Legal / 562 | All five / 288 | Exact boards / 1,440 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 285 | 236 | 363 | 507 | 207 | 1,342 |
| 500 | 272 | 223 | 327 | 506 | 161 | 1,270 |
| 3,000 | 70 | 39 | 360 | 450 | 164 | 1,269 |
| 6,000 | 0 | 0 | 334 | 146 | 28 | 943 |
| 12,000 | 0 | 0 | 323 | 146 | 21 | 896 |

Retention required each of the solved, shortest and wall rates to fall by at most two percentage points at 12,000. All three missed the threshold. Compared with the starting model, the final model gained 16 correct wall predictions and lost 56. On legal moves it gained five and lost 366. It lost 188 previously perfect sets of five and gained two.

**The choice of action degraded while many individual predictions still worked.** At 3,000 decisions the wall score was back to 360/387 while navigation had dropped to 70/288. On the [final frozen games](/home/user/data/research/visual-motor-agent/exp_00463/eval/1012000/summary.json), 8,901 of 9,216 actions were blocked. The predictor got 8,886 of those stationary boards right, plus 201 of 315 changed boards. That adds up to 9,087/9,216 correct outcomes with no targets reached. Counting only the consequences of the model's own choices hides how much skill it has lost on other actions.

## How this fits with the planning tests

Experiments 459–462 changed the way the agent picked a move with the 1M predictor frozen. They all used the same 288 open mazes as the starting test here. Each movement was followed by real feedback. The online test above used the greedy rule alone to isolate what changed with learning.

| Rule | Solved | Shortest | Internal collisions | Missed clicks | Decisions | Forecasts | Watch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| [Greedy](../00459-maze-veto/README.md) | 285 | 236 | 100 | 0 | 4,521 | 9,042 | [Video](/home/user/data/research/visual-motor-agent/exp_00459/videos/forecast.mp4) |
| [One veto](../00459-maze-veto/README.md) | 286 | 233 | 61 | 2 | 4,522 | 9,120 | [Video](/home/user/data/research/visual-motor-agent/exp_00459/videos/forecast.mp4) |
| [Five outcomes](../00460-maze-five/README.md) | 285 | 227 | 0 | 0 | 4,552 | 27,312 | [Video](/home/user/data/research/visual-motor-agent/exp_00460/videos/forecast.mp4) |
| [Four imagined steps](../00461-maze-paths/README.md) | 282 | 220 | 0 | 3 | 4,625 | 166,500 | [Video](/home/user/data/research/visual-motor-agent/exp_00461/videos/forecast.mp4) |
| [Eight imagined steps](../00461-maze-paths/README.md) | 280 | 213 | 6 | 3 | 4,642 | 352,792 | [Video](/home/user/data/research/visual-motor-agent/exp_00461/videos/forecast.mp4) |
| [Four steps with learned score](../00462-maze-value/README.md) | 286 | 225 | 3 | 92 | 4,429 | 159,444 | [Video](/home/user/data/research/visual-motor-agent/exp_00462/videos/forecast.mp4) |

Forecasts count individual Transformer inputs, including predictions for scoring and any imagined branches. The learned score used separate simulated games to train a 28-weight path evaluator. Its 286 solves and the one-veto rule’s 286 are only one more than greedy. Greedy still finished the most mazes by a shortest route. These tests do not establish that planning during online learning would prevent the collapse.

## What changed during learning?

Each decision used 24 observed frames. The brightest square of the first predicted frame selected Up, Down, Left, Right or Click, in that order for ties. The selected command was drawn on the real board as one light with a random texture. A new forecast after that command predicted the outcome. The next observation came from the simulator with the same light. The first history held 24 unlit copies of the first board.

A click on target or 32 decisions opened the next maze. Its cursor started at the previous goal, so a timeout could reposition it. Each new maze required 8–20 moves plus a click by the shortest route. We excluded 46,841 distinct wall patterns from the two predictor training streams and the 899 reserved test and history patterns combined. The schedule used fresh patterns without repeats and matched lamp textures by maze and move. Prior trajectories could still give the arms different histories entering the same maze.

Only the learning arm updated. It carried over both Adam moments and 999,984 update steps at a learning rate of 0.00003. After decision 17 and every subsequent decision it made one update, 11,984 in all. Two 24-to-8 windows shared a span of 33 observed frames ending on the latest command. The targets included the learner's own executed commands and their actual outcomes. Supervision stopped before a replacement image. Immediate frame losses had weight four, and only complete valid four-frame groups contributed code loss. There was no teacher, replay training, exploration, planning or reward signal.

## Checks and limits

The starting test images and scores matched vm453 byte for byte. In live play all states and choices matched through the first update. The first 17 policy forecasts differed by one gray level at eight of 69,632 pixels and the outcome forecasts at 14 of 69,632. This is a numerical difference before the first update could affect play.

The [replay tool](../dev/livemaze_gallery.py) reads the saved trajectories after training. The [CPU verifier](../dev/livemaze_verify.py) checked both trajectories, every input history hash, target masks, sampled forecasts and all five evaluations. Replaying decisions 17–516 and 11,501–12,000 reproduced both issued images, the losses, weights, Adam moments and clocks exactly. The closed exam stayed sealed. This single stream does not establish which part of the learning rule caused the collapse. Self-imitation can reinforce repeated commands, and changing actions also changes which boards get training.

Use `make test run OUT=/tmp/vm463-copy` and `make replay OUT=/tmp/vm463-copy` with the vm451, vm452 and vm453 archives. [Run settings](/home/user/data/research/visual-motor-agent/exp_00463/config.json) · [Play and updates](../dev/livemaze.py) · [Scoring](../dev/livemaze_scores.py) · [Video](../dev/livemaze_media.py) · [Archive hashes](/home/user/data/research/visual-motor-agent/exp_00463/SHA256RESULT)

A [clean copy of the tag](/home/user/data/research/visual-motor-agent/exp_00463/tag-verification.log) passed 114 tests, the visual audits and CPU checks. It regenerated both 12,000-decision runs, replayed the first and last 500 updates, and repeated the five frozen evaluations. Trajectories, weights, scores, replay page, figure and video matched byte for byte.

## Next

Keep the same mazes and rate but train only the first observed result after a supplied command. Check whether removing the incentive to imitate the policy's own choices preserves navigation, and whether legal moves still deteriorate through the shared predictor.
