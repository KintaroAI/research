# 00466 · Can occasional random moves preserve collision predictions?

**Complete · 2026-12-26.** Source `exp/vm-00466` · [Plan](../tasks/00481-random-directions.md) · [Reproduce](Makefile)

**Random directions on 5% of decisions reduced forgetting of wall collisions.** At 60k the student correctly predicted 311 of 387 wall outcomes, up from 200 without exploration. The teacher improved from 244 to 329. Both stayed below the original retention threshold of 356. During training the student clicked 200 fewer targets over 48,000 decisions.

[Inspect paired predictions and live examples](/home/user/data/research/visual-motor-agent/exp_00466/comparison.html) · [Watch the video](/home/user/data/research/visual-motor-agent/exp_00466/videos/forecast.mp4) · [Read the scores](/home/user/data/research/visual-motor-agent/exp_00466/summary.json)

![Wall forecasts by model and checkpoint, frozen navigation and clicks during training](images/accuracy.png)

## Did the models retain the skill?

At each checkpoint we turned off learning and random moves. Both models played the same 288 open mazes, with 32 decisions allowed for each. Separately we supplied all five commands on each starting history and checked all 36 tiles of the predicted result. A wall attempt means moving into an internal obstacle. Legal moves change the cursor cell. All five counts starts where every resulting board was correct.

Each pair below shows **no exploration / 5% random directions**. The two runs share everything through 12k. The original model before autonomous play solved 285 mazes, finished 236 on a shortest path, and correctly forecast 363 wall attempts, 507 legal moves and 207 full sets of five.

| Predictor | Decisions | Solved / 288 | Shortest / 288 | Wall / 387 | Legal / 562 | All five / 288 | Exact / 1,440 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Student | 12,000 | 288 / 288 | 242 / 242 | 342 / 342 | 541 / 541 | 210 / 210 | 1,347 / 1,347 |
| Student | 24,000 | 288 / 287 | 242 / 244 | 274 / 331 | 539 / 524 | 142 / 195 | 1,243 / 1,318 |
| Student | 36,000 | 287 / 288 | 238 / 242 | 281 / 312 | 539 / 535 | 144 / 189 | 1,252 / 1,313 |
| Student | 48,000 | 286 / 282 | 236 / 236 | 244 / 314 | 528 / 520 | 127 / 185 | 1,200 / 1,304 |
| Student | 60,000 | 287 / 283 | 245 / 244 | 200 / 311 | 534 / 541 | 95 / 205 | 1,129 / 1,326 |
| Teacher | 12,000 | 287 / 287 | 251 / 251 | 368 / 368 | 544 / 544 | 242 / 242 | 1,392 / 1,392 |
| Teacher | 24,000 | 288 / 288 | 249 / 251 | 345 / 358 | 551 / 550 | 221 / 243 | 1,365 / 1,387 |
| Teacher | 36,000 | 288 / 288 | 251 / 254 | 309 / 343 | 551 / 549 | 180 / 226 | 1,308 / 1,366 |
| Teacher | 48,000 | 288 / 288 | 250 / 257 | 271 / 333 | 546 / 551 | 148 / 218 | 1,259 / 1,355 |
| Teacher | 60,000 | 288 / 287 | 254 / 252 | 244 / 329 | 543 / 547 | 125 / 213 | 1,209 / 1,348 |

**At 24k the teacher trained with exploration still passed all three retention checks.** It solved 288, finished 251 on shortest routes and predicted 358 wall outcomes. The student improved by 57 wall predictions against its control but made 15 fewer correct legal move predictions. By 36k the teacher had also fallen below 356 wall predictions. Both models stayed above the navigation thresholds of 280 solves and 231 shortest finishes at every check.

**At 60k most of the difference came from commands that should leave the board unchanged.** With exploration, the student got 128 wall cases right that the control missed, and missed 17 that the control got right. The teacher gained 92 and lost seven. On 203 attempts to cross the outer boundary, student accuracy rose from 142 to 194 correct and teacher accuracy from 152 to 192. On 288 off-target clicks the corresponding counts rose from 253 to 280 and 270 to 280. Legal move predictions also improved slightly by the final test.

Compare [a wall the student predicted correctly only with exploration](/home/user/data/research/visual-motor-agent/exp_00466/comparison.html#wall/60000/1/Student) with [a case it got right only without exploration](/home/user/data/research/visual-motor-agent/exp_00466/comparison.html#wall/60000/20/Student).

The gains came with some loss of navigation performance even after turning exploration off. The student solved four fewer mazes than its control at 60k, gaining one and losing five. The teacher solved one fewer. Those gaps were small on this single stream.

## What the extra practice cost

Only the student controlled live play. We exclude the first 12k decisions shared by both runs. Clicks and timeouts count on the decision that ended each maze. Wall attempts count on every decision, including imposed moves.

| Decisions | Clicks without | Clicks with 5% | Timeouts without | Timeouts with 5% | Wall attempts without | Wall attempts with 5% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 12,001–24,000 | 758 | 706 | 8 | 10 | 20 | 245 |
| 24,001–36,000 | 761 | 707 | 6 | 13 | 87 | 193 |
| 36,001–48,000 | 775 | 728 | 5 | 7 | 24 | 255 |
| 48,001–60,000 | 753 | 706 | 8 | 19 | 56 | 184 |
| **New decisions** | **3,047** | **2,847** | **27** | **49** | **187** | **877** |

The random directions cost 200 live clicks over equal decision budgets. On the 2,896 mazes completed by both continuations, numbers 756 through 3,651, the student solved 2,847 with exploration and 2,871 without. It gained 15 solves and lost 39, and needed 47,999 decisions versus 45,141 after the handover. Maze 756 was already 12 steps in. This comparison counts only the remaining decisions on that maze.

**Of 2,400 random directions, 1,897 changed the student's proposal.** They overrode 157 proposed clicks. See [one such override](/home/user/data/research/visual-motor-agent/exp_00466/comparison.html#live/58164) and [a random direction into a wall](/home/user/data/research/visual-motor-agent/exp_00466/comparison.html#live/59941). There were 548 internal wall attempts among the supplied directions, including 541 where the proposal changed. Another 362 supplied moves hit an outer edge. In the remaining 45,600 decisions the student chose 329 internal wall attempts on its own.

The outcome following a supplied command reached the supervised loss 2,394 times, including all 548 internal wall attempts. Six supplied moves landed on timeouts, leaving no valid result to predict. On those six corresponding updates, the teacher agreement term was the only loss. The random commands themselves contributed zero supervised targets.

## How we trained

We took the two [vm464](../00464-maze-teacher/README.md) Transformers after 12,000 decisions, including the teacher weights, Adam state, unfinished maze and pending learning windows. The reference was the archived [vm465](../00465-long-mentor/README.md) continuation without random moves. Both ran to decision 60,000 on the same maze order and per-maze command lights.

The new run added a random direction at 600 positions sampled without replacement in each of four 12,000-decision blocks. We fixed the schedule with seed 48101 before play. Each draw was uniform over Up, Down, Left and Right. This could override a proposed click or agree with the student's proposal. On every decision we saved the original proposal, rendered the executed command on the old board, asked the student to forecast its consequence, and supplied the simulator's actual result.

To avoid teaching random behavior, we stopped each supervised forecast just before an injected command or replacement board. The student could learn the result once it saw the injected command in the input. This applied even when the direction matched the proposal. The result became an immediate target four decisions later. No latent target could cross the end of a valid prefix. The agreement penalty still covered both full forecasts because the teacher only saw the histories available to the student.

As in vm465, only the student acted during training. It used 24 frames to forecast eight, with two overlapping windows per update. We kept frozen vm451 vision, Adam at 0.00003, the 0.571546 penalty on differences from teacher codes and pixels, and the 0.0001 teacher update after each of 48,000 new student updates. We used no replay training or reward adjustment.

## Checks and limits

The [CPU checks](../dev/randommoves_verify.py) reconstructed the simulator histories and verified every proposal, executed action, target mask and frozen score. They traced supervised targets back to the original events, including all overlapping windows. [GPU replay](../dev/longmentor_replay.py) covered decisions 12,001–12,500 and 59,501–60,000. The forecasts, actions, losses, Adam state and both sets of weights matched exactly. The closed exam stayed sealed.

This was one deterministic continuation per condition on the same open tests. The intervention changes which states the agent visits, which commands provide training targets and how often it experiences blocked moves. These runs cannot isolate the contribution of each change.

Run `make test run OUT=/tmp/vm466-copy` here with the vm451, vm452, vm453, vm463, vm464 and vm465 archives available. [Schedule](../dev/randommoves.py) · [Live actions](../dev/livemaze.py) · [Training](../dev/longmentor.py) · [Scoring](../dev/randommoves_scores.py) · [Viewer and video](../dev/randommoves_media.py) · [Settings](/home/user/data/research/visual-motor-agent/exp_00466/config.json) · [Archive hashes](/home/user/data/research/visual-motor-agent/exp_00466/SHA256RESULT)

A [clean copy of the tag](/home/user/data/research/visual-motor-agent/exp_00466/tag-verification.log) passed 154 tests, the media tests and independent CPU checks. It regenerated the 48,000-decision exploration run, replayed the first and last 500 new updates, and repeated all eight new frozen evaluations. Trajectories, weights, scores, replay page, figure and video matched byte for byte.

## Next

Test a 5% simulator query without changing the live action. Let the student play greedily. On selected decisions, ask a separate copy of the current board what a random direction would do. Use that result for an outcome prediction update and keep the student's own policy targets. Compare first at 24k with both runs here, keeping the number of optimizer steps fixed. This would test whether extra practice with blocked moves can preserve predictions without spending live moves on exploration.
