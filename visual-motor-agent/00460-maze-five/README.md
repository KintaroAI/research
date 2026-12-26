# 00460 · What if we check every command?

**Complete · 2026-12-26.** Source `exp/vm-00460` · [Plan](../tasks/00475-maze-five.md) · [Reproduce](Makefile)

**Checking five outcomes eliminated blocked moves and missed clicks. The agent solved 285 of 288 mazes, one fewer than with a single veto.** It finished 227 by a shortest route, down from 233. Three trials kept moving until time ran out.

[Compare decisions](/home/user/data/research/visual-motor-agent/exp_00460/comparison.html) · [Watch the video](/home/user/data/research/visual-motor-agent/exp_00460/videos/forecast.mp4) · [Counts](/home/user/data/research/visual-motor-agent/exp_00460/summary.json)

![Paired navigation results and command forecasts](images/accuracy.png)

## How the agent chooses

The [single veto](../00459-maze-veto/README.md) replaces a predicted standstill with the second brightest command. The five-way rule predicts an outcome for every first command. It favors a click when the visible cursor overlaps the goal. Then it prefers a direction with predicted movement, an unreadable direction, and finally a predicted stall or a click away from the goal, in that order. Brightness and then command order break ties.

All rules start with the same frozen [1M Transformer](../00453-wall-moves/README.md) and [paired vision](../00451-paired-vision-tuning/README.md). A prediction reads 24 images and returns eight. We use the first image. A second call with a command light on the old board predicts its consequence. Only after deciding do we execute the command and show the real result. Planning reads the visible cursor and target through the existing tile templates. It never queries the simulator or a shortest-path solver to choose an action.

## What happened in the mazes?

| Rule | Solved | Shortest | Decisions | Wall | Edge | Miss | Repeats | Forecasts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| One veto | 286 | 233 | 4,522 | 61 | 7 | 2 | 45 | 9,120 |
| All five | 285 | 227 | 4,552 | 0 | 0 | 0 | 0 | 27,312 |

The 288 open mazes each allow 32 decisions including the click. Shortest requires a successful click with no excess decisions. Wall and edge count blocked directions, miss counts clicks off target, and repeats counts an identical direction immediately after an internal wall collision. Forecasts count individual inputs to the Transformer, including proposals and scoring the chosen results. Calls can be batched.

| Compared with One veto | Solves gained | Solves lost | Shortest gained | Shortest lost |
| --- | ---: | ---: | ---: | ---: |
| All five | 1 | 2 | 1 | 7 |

The five forecasts got 1,343 of 1,440 cursor positions right on the opening boards. During play this rule overrode the brightest command 55 times. All 22 stalled proposals it changed became movements. The remaining 33 changes replaced legal moves. Even without a single stall, it took 30 more decisions overall than the veto rule. On each timeout the cursor visited twelve distinct cells in the last twelve decisions.

The rule recovered maze 169 and lost mazes 48 and 87. Maze 212 timed out both ways. Compare [the two routes on maze 212](/home/user/data/research/visual-motor-agent/exp_00460/comparison.html#play/veto/five/212/32).

## What did changing the proposal cost?

| Rule | Changes | Legal moves rejected | Good clicks rejected | Stall to progress | Progress to stall | Exact boards |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| One veto | 76 | 8 | 0 | 7 | 6 | 4,206/4,236 |
| All five | 55 | 33 | 0 | 22 | 0 | 4,259/4,267 |

These comparisons are against the brightest command on each rule’s own history. A change can replace a legal move with another legal move. Progress here means any movement or a successful click, even if a movement lengthens the route. Exact board counts require every tile correct for the executed command. They exclude the unpredictable board after a successful click. The rules visit different states.

## What we checked

The [decision code](../dev/mazeplan.py) rebuilds all 288 vm453 histories, fixes the command textures and checks both frozen models. The [independent verifier](../dev/mazeplan_verify.py) replays every simulator step, checks rankings from the saved branches and samples CPU forward passes. [Verification log](/home/user/data/research/visual-motor-agent/exp_00460/logs/verify.log) · [Case counts](/home/user/data/research/visual-motor-agent/exp_00460/logs/cases.log) · [Archive hashes](/home/user/data/research/visual-motor-agent/exp_00460/SHA256RESULT)

This is one checkpoint on an open test already used in development. Greedy solved 285 of 288, leaving little room to improve. A result on one or two mazes is a lead for investigation. The closed exam stayed sealed.

Run `make test run OUT=/tmp/vm460-copy` with the named parent data and vision archives. Use `../dev/venv/bin/python ../dev/mazeplan_cases.py /tmp/vm460-copy` to identify the remaining timeouts. The [viewer and video](../dev/mazeplan_media.py) show the forecast for the executed command and the real result.

A [clean copy of the tag](/home/user/data/research/visual-motor-agent/exp_00460/tag-verification.log) passed 139 tests, the visual audits and CPU checks. It regenerated the decisions and predictions for all arms on GPU. The trajectories, scores, viewer, figure and video matched byte for byte.

## Next

Try four and eight imagined steps. Check whether seeing farther leads to earlier clicks or leads the policy away from good routes.
