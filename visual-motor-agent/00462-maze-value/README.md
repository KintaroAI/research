# 00462 · Can click rewards teach the model to rank imagined paths?

**Complete · 2026-12-26.** Source `exp/vm-00462` · [Plan](../tasks/00477-maze-value.md) · [Reproduce](Makefile)

**A learned four-step score solved 286 of 288 mazes, up from 282 with the hand rule. It also made 92 unsuccessful clicks, up from three.** It kept every previous solve and recovered four. Greedy alone solved 285 and had more shortest finishes, 236 versus 225.

[Compare decisions](/home/user/data/research/visual-motor-agent/exp_00462/comparison.html) · [Watch the video](/home/user/data/research/visual-motor-agent/exp_00462/videos/forecast.mp4) · [Counts](/home/user/data/research/visual-motor-agent/exp_00462/summary.json)

![Paired navigation results and command forecasts](images/accuracy.png)

## How the agent chooses

Both rules use the [same four-step dreams](../00461-maze-paths/README.md). The original rule prefers earlier imagined successes and fewer stalls and unreadable moves. The new rule selects the branch with the highest estimated return relative to the five alternatives on that board. Both break ties by initial policy brightness, then by command order. We keep the Transformer and its encoder and decoder frozen.

### Where the values come from

We generated 1,024 distinct mazes outside the prior demonstration and open test walls. We used 24 unlit copies of each starting board, then ran the policy for a randomly chosen zero to nineteen decisions, stopping early before a successful click. On each resulting board we imagined four movements starting with each possible command and continuing greedily with predicted feedback. We reused only the current light in imagination.

To label each branch we executed its first command and then let greedy play with true feedback for up to 32 decisions in total. A successful click at step t earned 0.95 raised to t−1. Timeouts earned zero. The label therefore measures a real continuation after a single choice. During the open evaluation the agent ranks alternatives again after every move, which can lead to a different path.

At each of four steps we marked predicted successful and unsuccessful clicks, unreadable movement, standing still, revisiting a cell, moving to a new cell and moving onto the goal. We stopped counting after imagined success. We subtracted the per-board means of the returns and features and fit 28 coefficients by ridge regression with penalty one on the first 768 layouts. Negative values in the viewer mean below the estimated average of five choices. The features were designed by hand. The weights came from rewards without shortest-path labels.

On the remaining 256 layouts, the mean discounted return from **one choice followed by greedy play** was 0.7215 for greedy, 0.7300 for the hand rule and 0.7345 for the learned rule. Selecting the best of the five recorded returns afterward would give 0.7445. The learned advantage over the hand rule was small. No parameters were chosen on these results. [Value training](../dev/mazevalue.py) · [Weights and development scores](/home/user/data/research/visual-motor-agent/exp_00462/critic.json)

All rules start with the same frozen [1M Transformer](../00453-wall-moves/README.md) and [paired vision](../00451-paired-vision-tuning/README.md). A prediction reads 24 images and returns eight. We use the first image. A second call with a command light on the old board predicts its consequence. Only after deciding do we execute the command and show the real result. Planning reads the visible cursor and target through the existing tile templates. It never queries the simulator or a shortest-path solver to choose an action.

## What happened in the mazes?

| Rule | Solved | Shortest | Decisions | Wall | Edge | Miss | Repeats | Forecasts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Four steps | 282 | 220 | 4,625 | 0 | 1 | 3 | 0 | 166,500 |
| Learned score | 286 | 225 | 4,429 | 3 | 0 | 92 | 0 | 159,444 |

The 288 open mazes each allow 32 decisions including the click. Shortest requires a successful click with no excess decisions. Wall and edge count blocked directions, miss counts clicks off target, and repeats counts an identical direction immediately after an internal wall collision. Forecasts count individual inputs to the Transformer, including proposals and scoring the chosen results. Calls can be batched.

| Compared with Four steps | Solves gained | Solves lost | Shortest gained | Shortest lost |
| --- | ---: | ---: | ---: | ---: |
| Learned score | 4 | 0 | 14 | 9 |

On the 282 common solves the learned policy finished sooner in 37, later in 15 and at the same time in 230. It saved 132 decisions on those games. Against the original greedy policy it recovered mazes 16, 169 and 212 and lost 18 and 177. On 283 common solves it was faster in 28 and slower in 31, saving 81 decisions in total. Fewer decisions came with a much larger cost per decision. Both four-step policies required 36 forecasts per choice, compared with two for greedy including the outcome measurement.

The 92 misses were spread over 32 games. The only timeouts, mazes 18 and 177, accounted for 23 and 21 misses. The model could keep choosing an ineffective click even though all five outcomes were available. Repeated planning does not enforce the greedy continuation used for reward labels.

See a [successful change on maze 26](/home/user/data/research/visual-motor-agent/exp_00462/comparison.html#play/four/value/26/8), an [extra click on maze 34](/home/user/data/research/visual-motor-agent/exp_00462/comparison.html#play/four/value/34/5) and a [stalled finish on maze 18](/home/user/data/research/visual-motor-agent/exp_00462/comparison.html#play/four/value/18/32).

## What did changing the proposal cost?

| Rule | Changes | Legal moves rejected | Good clicks rejected | Stall to progress | Progress to stall | Exact boards |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Four steps | 145 | 144 | 0 | 1 | 4 | 4,334/4,343 |
| Learned score | 160 | 159 | 0 | 1 | 95 | 4,141/4,143 |

These comparisons are against the brightest command on each rule’s own history. A change can replace a legal move with another legal move. Progress here means any movement or a successful click, even if a movement lengthens the route. Exact board counts require every tile correct for the executed command. They exclude the unpredictable board after a successful click. The rules visit different states.

## Does an imagined click come true?

| Rule | Predicted clicks | Actual clicks within horizon |
| --- | ---: | ---: |
| Four steps | 1,132 | 1,127 |
| Learned score | 1,144 | 1,140 |

These are decisions where the selected path predicts a click on the target, including immediate clicks. Each row counts overlapping windows. The second column of numbers requires a real click within the planning horizon after replanning each step. A later click can happen by a different route. We simulate the full horizon even near the 32-decision limit, so a prediction may extend past the trial.

## What we checked

The [decision code](../dev/mazeplan.py) rebuilds all 288 vm453 histories, fixes the command textures and checks both frozen models. The [independent verifier](../dev/mazeplan_verify.py) replays every simulator step, checks rankings from the saved branches and samples CPU forward passes. [Verification log](/home/user/data/research/visual-motor-agent/exp_00462/logs/verify.log) · [Case counts](/home/user/data/research/visual-motor-agent/exp_00462/logs/cases.log) · [Archive hashes](/home/user/data/research/visual-motor-agent/exp_00462/SHA256RESULT)

This is one checkpoint on an open test already used in development. Greedy solved 285 of 288, leaving little room to improve. A result on one or two mazes is a lead for investigation. The closed exam stayed sealed.

Run `make test run OUT=/tmp/vm462-copy` with the named parent data and vision archives. Use `../dev/venv/bin/python ../dev/mazeplan_cases.py /tmp/vm462-copy` to identify the remaining timeouts. The [viewer and video](../dev/mazeplan_media.py) show the forecast for the executed command and the real result.

The [independent reward check](../dev/mazevalue_verify.py) recomputes all 5,120 simulator returns, the fitted coefficients and all 22,145 deployed values. To repeat the additional [paired comparison with greedy](/home/user/data/research/visual-motor-agent/exp_00462/extra.txt), run `../dev/venv/bin/python ../dev/mazevalue_cases.py --out /tmp/vm462-copy --parent ~/data/research/visual-motor-agent/exp_00453`. The training stage also needs the vm452 archive to exclude prior layouts.

A [clean copy of the tag](/home/user/data/research/visual-motor-agent/exp_00462/tag-verification.log) passed 147 tests, the visual audits and CPU checks. It regenerated the decisions and predictions for all arms on GPU. The trajectories, scores, viewer, figure and video matched byte for byte.

## Next

Test asking the scorer for help only when the greedy command predicts a standstill. Compare wall recovery, wasted clicks and forecasts per decision. Check whether any apparent gain survives a fresh set of layouts.
