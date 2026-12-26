# 00459 · Can imagining a standstill stop a wall loop?

**Complete · 2026-12-26.** Source `exp/vm-00459` · [Plan](../tasks/00474-maze-veto.md) · [Reproduce](Makefile)

**The one-veto rule rescued one maze, raising successful clicks from 285 to 286 of 288. Shortest solutions fell from 236 to 233.** Internal collisions fell from 100 to 61, but the substitute still often failed to move.

[Compare decisions](/home/user/data/research/visual-motor-agent/exp_00459/comparison.html) · [Watch the video](/home/user/data/research/visual-motor-agent/exp_00459/videos/forecast.mp4) · [Counts](/home/user/data/research/visual-motor-agent/exp_00459/summary.json)

![Paired navigation results and command forecasts](images/accuracy.png)

## How the agent chooses

Greedy takes the brightest of the five command squares. The veto rule tests that command once. If it is a direction and the forecast shows the cursor staying put, it takes the second brightest command instead. Clicks and unreadable cursor forecasts pass through. The replacement is executed even if its own forecast predicts a stall. Ties use Up, Down, Left, Right, Click order.

All rules start with the same frozen [1M Transformer](../00453-wall-moves/README.md) and [paired vision](../00451-paired-vision-tuning/README.md). A prediction reads 24 images and returns eight. We use the first image. A second call with a command light on the old board predicts its consequence. Only after deciding do we execute the command and show the real result. Planning reads the visible cursor and target through the existing tile templates. It never queries the simulator or a shortest-path solver to choose an action.

## What happened in the mazes?

| Rule | Solved | Shortest | Decisions | Wall | Edge | Miss | Repeats | Forecasts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | 285 | 236 | 4,521 | 100 | 0 | 0 | 18 | 9,042 |
| One veto | 286 | 233 | 4,522 | 61 | 7 | 2 | 45 | 9,120 |

The 288 open mazes each allow 32 decisions including the click. Shortest requires a successful click with no excess decisions. Wall and edge count blocked directions, miss counts clicks off target, and repeats counts an identical direction immediately after an internal wall collision. Forecasts count individual inputs to the Transformer, including proposals and scoring the chosen results. Calls can be batched.

| Compared with Greedy | Solves gained | Solves lost | Shortest gained | Shortest lost |
| --- | ---: | ---: | ---: | ---: |
| One veto | 1 | 0 | 1 | 4 |

Greedy reproduced vm453 on the same commands, boards from the simulator and click times. The veto changed 76 decisions. Of those, 68 replaced a stalled command and just seven of these replacements made progress. It also rejected eight legal moves, six of which then became stalls. The two remaining timeouts ended with a stationary cursor throughout the last twelve commands.

[Maze 16](/home/user/data/research/visual-motor-agent/exp_00459/comparison.html#play/greedy/veto/16/6) was the sole rescue. The initial replacement also hit a wall. A later decision let the model escape. Mazes 169 and 212 still timed out.

## What did changing the proposal cost?

| Rule | Changes | Legal moves rejected | Good clicks rejected | Stall to progress | Progress to stall | Exact boards |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | 0 | 0 | 0 | 0 | 0 | 4,203/4,236 |
| One veto | 76 | 8 | 0 | 7 | 6 | 4,206/4,236 |

These comparisons are against the brightest command on each rule’s own history. A change can replace a legal move with another legal move. Progress here means any movement or a successful click, even if a movement lengthens the route. Exact board counts require every tile correct for the executed command. They exclude the unpredictable board after a successful click. The rules visit different states.

## What we checked

The [decision code](../dev/mazeplan.py) rebuilds all 288 vm453 histories, fixes the command textures and checks both frozen models. The [independent verifier](../dev/mazeplan_verify.py) replays every simulator step, checks rankings from the saved branches and samples CPU forward passes. [Verification log](/home/user/data/research/visual-motor-agent/exp_00459/logs/verify.log) · [Case counts](/home/user/data/research/visual-motor-agent/exp_00459/logs/cases.log) · [Archive hashes](/home/user/data/research/visual-motor-agent/exp_00459/SHA256RESULT)

This is one checkpoint on an open test already used in development. Greedy solved 285 of 288, leaving little room to improve. A result on one or two mazes is a lead for investigation. The closed exam stayed sealed.

Run `make test run OUT=/tmp/vm459-copy` with the named parent data and vision archives. Use `../dev/venv/bin/python ../dev/mazeplan_cases.py /tmp/vm459-copy` to identify the remaining timeouts. The [viewer and video](../dev/mazeplan_media.py) show the forecast for the executed command and the real result.

A [clean copy of the tag](/home/user/data/research/visual-motor-agent/exp_00459/tag-verification.log) passed 139 tests, the visual audits and CPU checks. It regenerated the decisions and predictions for all arms on GPU. The trajectories, scores, viewer, figure and video matched byte for byte.

## Next

Check all five outcomes before choosing a replacement. Count how many legal moves this sacrifices and whether avoiding walls also helps finish the maze.
