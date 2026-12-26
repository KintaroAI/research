# 00467 · Can simulator queries preserve prediction skills without interrupting play?

**Complete · 2026-12-26.** Source `exp/vm-00467` · [Plan](../tasks/00482-board-queries.md) · [Reproduce](Makefile)

**Simulator queries kept the student's live click count close to greedy training and reduced forgetting of wall collisions.** At 60k, adding queries raised correct wall forecasts from 200 to 267 for the student and from 244 to 289 for the teacher. Actually taking random moves during training preserved more wall predictions, with 311 and 329 correct. Neither model trained with queries reached the original threshold of 356 out of 387.

[Compare the live and simulated moves](/home/user/data/research/visual-motor-agent/exp_00467/comparison.html) · [Watch the video](/home/user/data/research/visual-motor-agent/exp_00467/videos/forecast.mp4) · [Read the scores](/home/user/data/research/visual-motor-agent/exp_00467/summary.json)

![Comparison of greedy training, live exploration and simulator queries](images/accuracy.png)

## What did the frozen models retain?

We froze each model and disabled exploration and extra simulator queries. Each played the same 288 open mazes with a 32-decision limit. Separately we supplied all five commands on each starting history and compared every tile of each predicted board to the simulator. A wall attempt should leave the cursor still. A legal movement changes its cell. All five counts starts where every board forecast was correct.

The three numbers in each cell follow the same order. **Greedy / Live 5% / Copy 5%** means ordinary greedy training, substituting random directions during play, and trying those directions on a separate copy while playing greedily. All three shared the first 12k decisions.

| Predictor | Decisions | Solved / 288 | Shortest / 288 | Wall / 387 | Legal / 562 | All five / 288 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Shared start | 0 | 285 | 236 | 363 | 507 | 207 |
| Student | 12,000 | 288 | 242 | 342 | 541 | 210 |
| Student | 24,000 | 288 / 287 / 285 | 242 / 244 / 252 | 274 / 331 / 309 | 539 / 524 / 530 | 142 / 195 / 179 |
| Student | 36,000 | 287 / 288 / 286 | 238 / 242 / 244 | 281 / 312 / 304 | 539 / 535 / 532 | 144 / 189 / 172 |
| Student | 48,000 | 286 / 282 / 287 | 236 / 236 / 249 | 244 / 314 / 247 | 528 / 520 / 532 | 127 / 185 / 136 |
| Student | 60,000 | 287 / 283 / 286 | 245 / 244 / 252 | 200 / 311 / 267 | 534 / 541 / 540 | 95 / 205 / 145 |
| Teacher | 12,000 | 287 | 251 | 368 | 544 | 242 |
| Teacher | 24,000 | 288 / 288 / 288 | 249 / 251 / 256 | 345 / 358 / 348 | 551 / 550 / 551 | 221 / 243 / 227 |
| Teacher | 36,000 | 288 / 288 / 288 | 251 / 254 / 251 | 309 / 343 / 318 | 551 / 549 / 551 | 180 / 226 / 200 |
| Teacher | 48,000 | 288 / 288 / 288 | 250 / 257 / 255 | 271 / 333 / 308 | 546 / 551 / 548 | 148 / 218 / 187 |
| Teacher | 60,000 | 288 / 287 / 288 | 254 / 252 / 256 | 244 / 329 / 289 | 543 / 547 / 547 | 125 / 213 / 171 |

**At 24k** the student's wall score was 35 higher with queries than with greedy training and 22 lower than with live exploration. The teacher's advantage over greedy training was only three. At every new checkpoint both models trained with queries cleared the navigation thresholds of 280 solves and 231 shortest finishes. Both missed the wall threshold, so neither passed the full retention test.

**At 60k** the student with queries correctly predicted 86 wall cases the greedy student missed and lost 19 it got right. The teacher gained 52 and lost seven. Against live exploration, the student gained 29 and lost 73, and the teacher gained nine and lost 49. Wall accuracy reached 69.0% for the student and 74.7% for the teacher with queries, compared with 80.4% and 85.0% with live exploration.

The same ordering held for outer edges at 60k. On 203 attempts to cross the boundary the students scored 142 / 194 / 166 and the teachers scored 152 / 192 / 174. On 288 off-target clicks the students scored 253 / 280 / 275 and the teachers scored 270 / 280 / 281. Across all 1,440 commands, the students got 1,129 / 1,326 / 1,248 boards right and the teachers got 1,209 / 1,348 / 1,291.

## How much did it cost in real moves?

The student alone made the live decisions. These totals exclude the shared first 12k. A click or timeout counts on the decision that ended the maze. Each row covers 48,000 decisions.

| Method | Target clicks | Timeouts | Shortest finishes | Real wall attempts | Repeated stalls |
| --- | ---: | ---: | ---: | ---: | ---: |
| Greedy | 3,047 | 27 | 2,611 | 187 | 106 |
| Live 5% | 2,847 | 49 | 1,430 | 877 | 232 |
| Copy 5% | 3,059 | 26 | 2,649 | 126 | 16 |

The student with queries clicked 762, 765, 767 and 765 targets in successive 12k blocks. It made 212 more successful clicks than with random moves in live play and 12 more than with greedy training. A repeated stall means the same ineffective move twice in succession within a maze.

Faster players encountered more mazes. We also compared the same completed games, counting only the remaining decisions on the unfinished maze 756.

- Against Greedy, Copy solved 3,048 of the first 3,074 common games versus 3,047. It gained 20 and lost 19. It used 47,827 decisions versus 47,983. The solve difference is too small to claim a consistent advantage.
- Against Live 5%, Copy solved 2,871 of 2,896 common games versus 2,847. It gained 43 and lost 19. It used 45,022 decisions versus 47,999.

## What the extra queries covered

Of 2,400 simulator queries, 1,827 tried a different action from the student's choice and 573 repeated it. They included 511 internal wall attempts, 357 attempts to cross the outer edge and 1,532 legal movements. Only two of the 511 wall queries duplicated the live choice. On 156 query decisions the student clicked a target in the real maze while the copy tried a direction on that same board.

At [decision 59,834](/home/user/data/research/visual-motor-agent/exp_00467/comparison.html#query/59834), the student chose Left in the real maze. On the copy it correctly predicted that Right would hit a wall. Compare [a wall prediction error](/home/user/data/research/visual-motor-agent/exp_00467/comparison.html#query/59593) or [a live click paired with a simulated movement](/home/user/data/research/visual-motor-agent/exp_00467/comparison.html#query/59703).

Before learning from each answer, the student predicted 2,248 of the 2,400 boards correctly, including 448 of 511 wall results. These were predictions on boards the student encountered during play. The fixed tests use different starting histories and are the basis for comparing retention.

## What the simulator did

We started from the [vm464 pair](../00464-maze-teacher/README.md) at decision 12,000, restoring both Transformers, the student's optimizer and the unfinished maze. We compared three continuations on the same ordered layouts and lamp textures.

- [Greedy](../00465-long-mentor/README.md) executed the student's brightest command and learned from real play.
- [Live 5%](../00466-random-directions/README.md) replaced the command with a random direction on 600 decisions in each 12k block. Training excluded those imposed choices as policy targets.
- **Copy 5%** executed the student's choice every time and kept all the ordinary training targets. On the same selected decisions it asked the simulator to try the same random direction as Live 5% on a copy of its own current board. The two runs could be on different boards at that time.

For a query the student saw the last 23 real frames and a new image showing the alternative direction on the pre-action board. We compared the board in its first forecast with the simulator's answer before any board replacement. The extra loss was mean squared error over rows 16 through 63, excluding the command strip. We gave it weight 4/22, the share of one immediate frame in two fully valid windows. We supplied no targets for later simulated frames or latent codes. The answer never entered the live history. The extra gradient could affect later decisions.

Each continuation used 48,000 new Adam updates at 0.00003. The copy condition needed 2,400 additional differentiable forecasts. On selected steps we combined both losses before taking one optimizer step. The teacher followed 0.01% of the way toward the student after each update. The 0.571546 agreement penalty still applied to the two ordinary forecasts. Vision stayed frozen. Only the student played during training.

## Verification and limits

The [CPU verifier](../dev/boardqueries_verify.py) reconstructed the greedy trajectory independently of the query log and checked every alternative history, command, simulator result and training mask. It checked the extra losses against the range allowed by rounding the forecast images to eight bits. The [GPU replay](../dev/longmentor_replay.py) covered decisions 12,001–12,500 and 59,501–60,000, including query inputs, forecasts and losses. Both segments matched exactly, including the optimizer and teacher weights.

These are three individual continuations of one pair on open tests. The closed exam stayed sealed. Small differences in solve counts need confirmation. The simulator supplies exact one-step answers, so this experiment cannot establish whether training on the model's own imagined outcomes would help.

Run `make test run OUT=/tmp/vm467-copy` in this directory with the vm451, vm452, vm453, vm463, vm464, vm465 and vm466 archives available. [Simulator queries](../dev/boardqueries.py) · [Training loop](../dev/longmentor.py) · [Student update](../dev/mazementor.py) · [Scoring](../dev/boardqueries_scores.py) · [Viewer and video](../dev/boardqueries_media.py) · [Settings](/home/user/data/research/visual-motor-agent/exp_00467/config.json) · [Archive hashes](/home/user/data/research/visual-motor-agent/exp_00467/SHA256RESULT)

A [clean copy of the tag](/home/user/data/research/visual-motor-agent/exp_00467/tag-verification.log) passed 167 tests, the media tests and independent CPU checks. It regenerated the 48,000-decision continuation with 2,400 additional simulator queries, replayed the first and last 500 new updates, and repeated all eight new frozen evaluations. Trajectories, weights, scores, replay page, figure and video matched byte for byte.

## Next

Double only the frequency of simulator queries to 10% from the same 12k checkpoint and check at 24k first. The 5% run saw 126 real internal wall attempts and 511 simulated ones. Live exploration saw 877 real attempts. More queries could narrow that difference in practice while keeping real decisions greedy. Live exploration also changes later boards and which actions receive supervision, so the current comparison leaves those explanations open.
