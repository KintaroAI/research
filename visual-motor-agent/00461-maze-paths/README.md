# 00461 · Does looking farther ahead improve the route?

**Complete · 2026-12-26.** Source `exp/vm-00461` · [Plan](../tasks/00476-maze-paths.md) · [Reproduce](Makefile)

**Looking four and eight moves ahead reduced solves from 285 to 282 and 280 of 288. Shortest finishes fell from 227 to 220 and 213.** The eight-step rule recovered all three one-step failures but lost eight other mazes.

[Compare decisions](/home/user/data/research/visual-motor-agent/exp_00461/comparison.html) · [Watch the video](/home/user/data/research/visual-motor-agent/exp_00461/videos/forecast.mp4) · [Counts](/home/user/data/research/visual-motor-agent/exp_00461/summary.json)

![Paired navigation results and command forecasts](images/accuracy.png)

## How the agent chooses

For each possible first command, we simulate its result. In longer branches the brightest proposal from the imagined history determines each later action. The model gets its own raw output pixels back, with the current lamp texture reused for each new command. No future board or future lamp is available.

We prefer the earliest predicted successful click, recognized when the cursor and target coincide before a click. For ties, prefer fewer predicted stalls and then fewer unreadable directions. We ignore consequences beyond an imagined success when scoring. Remaining ties use the original proposal brightness and fixed command order. At one step this reproduces [vm460](../00460-maze-five/README.md). We execute just the first command before replanning. Computing every step of every path costs 6, 36 and 76 individual forecasts per real decision at depths 1, 4 and 8.

All rules start with the same frozen [1M Transformer](../00453-wall-moves/README.md) and [paired vision](../00451-paired-vision-tuning/README.md). A prediction reads 24 images and returns eight. We use the first image. A second call with a command light on the old board predicts its consequence. Only after deciding do we execute the command and show the real result. Planning reads the visible cursor and target through the existing tile templates. It never queries the simulator or a shortest-path solver to choose an action.

## What happened in the mazes?

| Rule | Solved | Shortest | Decisions | Wall | Edge | Miss | Repeats | Forecasts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All five | 285 | 227 | 4,552 | 0 | 0 | 0 | 0 | 27,312 |
| Four steps | 282 | 220 | 4,625 | 0 | 1 | 3 | 0 | 166,500 |
| Eight steps | 280 | 213 | 4,642 | 6 | 4 | 3 | 0 | 352,792 |

The 288 open mazes each allow 32 decisions including the click. Shortest requires a successful click with no excess decisions. Wall and edge count blocked directions, miss counts clicks off target, and repeats counts an identical direction immediately after an internal wall collision. Forecasts count individual inputs to the Transformer, including proposals and scoring the chosen results. Calls can be batched.

| Compared with All five | Solves gained | Solves lost | Shortest gained | Shortest lost |
| --- | ---: | ---: | ---: | ---: |
| Four steps | 2 | 5 | 6 | 13 |
| Eight steps | 3 | 8 | 12 | 26 |

The eight-step ranking replaced 202 legal commands and one stalled command. Thirteen productive proposals became stalls. Changing a good first move can be expensive even when most imagined goals are followed by a real click. The eight-step rule cost 352,792 individual forecasts versus 27,312 at one step. These results test this particular rule and the greedy continuations it scores.

Compare a [rescue on maze 48](/home/user/data/research/visual-motor-agent/exp_00461/comparison.html#play/five/eight/48/2) with a [loss on maze 26](/home/user/data/research/visual-motor-agent/exp_00461/comparison.html#play/five/eight/26/1). On maze 18, the four-step policy alternated Up and Down for the final twelve decisions.

## What did changing the proposal cost?

| Rule | Changes | Legal moves rejected | Good clicks rejected | Stall to progress | Progress to stall | Exact boards |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All five | 55 | 33 | 0 | 22 | 0 | 4,259/4,267 |
| Four steps | 145 | 144 | 0 | 1 | 4 | 4,334/4,343 |
| Eight steps | 203 | 202 | 0 | 1 | 13 | 4,350/4,362 |

These comparisons are against the brightest command on each rule’s own history. A change can replace a legal move with another legal move. Progress here means any movement or a successful click, even if a movement lengthens the route. Exact board counts require every tile correct for the executed command. They exclude the unpredictable board after a successful click. The rules visit different states.

## Does an imagined click come true?

| Rule | Predicted clicks | Actual clicks within horizon |
| --- | ---: | ---: |
| All five | 285 | 285 |
| Four steps | 1,132 | 1,127 |
| Eight steps | 2,263 | 2,222 |

These are decisions where the selected path predicts a click on the target, including immediate clicks. Each row counts overlapping windows. The second column of numbers requires a real click within the planning horizon after replanning each step. A later click can happen by a different route. We simulate the full horizon even near the 32-decision limit, so a prediction may extend past the trial.

## What we checked

The [decision code](../dev/mazeplan.py) rebuilds all 288 vm453 histories, fixes the command textures and checks both frozen models. The [independent verifier](../dev/mazeplan_verify.py) replays every simulator step, checks rankings from the saved branches and samples CPU forward passes. [Verification log](/home/user/data/research/visual-motor-agent/exp_00461/logs/verify.log) · [Case counts](/home/user/data/research/visual-motor-agent/exp_00461/logs/cases.log) · [Archive hashes](/home/user/data/research/visual-motor-agent/exp_00461/SHA256RESULT)

This is one checkpoint on an open test already used in development. Greedy solved 285 of 288, leaving little room to improve. A result on one or two mazes is a lead for investigation. The closed exam stayed sealed.

Run `make test run OUT=/tmp/vm461-copy` with the named parent data and vision archives. Use `../dev/venv/bin/python ../dev/mazeplan_cases.py /tmp/vm461-copy` to identify the remaining timeouts. The [viewer and video](../dev/mazeplan_media.py) show the forecast for the executed command and the real result.

A [clean copy of the tag](/home/user/data/research/visual-motor-agent/exp_00461/tag-verification.log) passed 139 tests, the visual audits and CPU checks. It regenerated the decisions and predictions for all arms on GPU. The trajectories, scores, viewer, figure and video matched byte for byte.

## Next

Keep four-step dreams and replace the hand ranking with a small value model trained on discounted click returns. Check whether a good first decision in isolation also works when repeated after every command.
