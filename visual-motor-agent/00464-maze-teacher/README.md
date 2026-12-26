# 00464 · Can a moving teacher prevent the maze player from forgetting?

**Complete · 2026-12-26.** Source `exp/vm-00464` · [Plan](../tasks/00479-maze-teacher.md) · [Reproduce](Makefile)

**The student clicked 746 targets in 12,000 decisions, compared with 172 when it learned alone and 718 with learning off.** The student kept playing through the final block of 1,000 decisions and clicked 63 targets there. Its teacher never chose a move during training.

[Inspect the decisions and test routes](/home/user/data/research/visual-motor-agent/exp_00464/comparison.html) · [Watch the three players](/home/user/data/research/visual-motor-agent/exp_00464/videos/forecast.mp4) · [Read the scores](/home/user/data/research/visual-motor-agent/exp_00464/summary.json)

![Live clicks and frozen tests for the maze predictors](images/accuracy.png)

## Live play

In [vm463](../00463-live-maze/README.md), a single Transformer learned from its own commands and their real consequences. It chose Up for the last 9,067 decisions. Here we added one source of supervision. A second Transformer slowly followed the student, and the student paid a penalty when their predictions disagreed. We expected the penalty to preserve behaviors that the student rarely practiced.

| Player | Clicks | Timeouts | Shortest finishes | Blocked moves | Clicks in last 1,000 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen | 718 | 20 | 589 | 268 | 57 |
| Learning alone | 172 | 291 | 152 | 9,000 | 0 |
| Student | 746 | 9 | 646 | 189 | 63 |

All three players saw the same sequence of mazes and command textures. Each had 12,000 decisions. A click on the target or a timeout after 32 decisions advanced the sequence. The players ended partway through another maze, so comparing their totals mixes speed and success. None clicked away from the target.

**On the first 738 mazes completed by both the frozen model and the student, the student solved 729 and the frozen model solved 718.** The student recovered 16 timeouts and lost five solves. It finished 632 on shortest paths versus 589 and used 11,717 decisions versus 11,996. The remaining 17 student clicks came on later mazes.

All three completed the same first 463 mazes. The student solved 457 in 7,337 decisions, the frozen model 450 in 7,496, and the unassisted learner 172 in 11,979. Compared with learning alone the student recovered 287 and lost two. The two learners first chose different moves at decision 107. After that, their histories and training examples could differ.

## What each Transformer retained

For each saved model we turned learning off and ran the same 288 open mazes, allowing 32 decisions per maze. We also supplied all five commands separately on each starting history and checked every tile of the resulting board. The wall column counts correct predictions for moves into internal obstacles. Legal moves change the cursor cell. All five counts starts with five exact predictions. The 1,440 total also includes 203 moves into the board boundary and 288 off-target clicks.

| Predictor | Decisions | Solved / 288 | Shortest / 288 | Wall / 387 | Legal / 562 | All five / 288 | Exact / 1,440 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Shared start | 0 | 285 | 236 | 363 | 507 | 207 | 1,342 |
| Alone | 500 | 272 | 223 | 327 | 506 | 161 | 1,270 |
| Alone | 3,000 | 70 | 39 | 360 | 450 | 164 | 1,269 |
| Alone | 6,000 | 0 | 0 | 334 | 146 | 28 | 943 |
| Alone | 12,000 | 0 | 0 | 323 | 146 | 21 | 896 |
| Student | 500 | 286 | 249 | 359 | 522 | 215 | 1,347 |
| Student | 3,000 | 286 | 238 | 354 | 529 | 209 | 1,351 |
| Student | 6,000 | 285 | 237 | 330 | 540 | 200 | 1,335 |
| Student | 12,000 | 288 | 242 | 342 | 541 | 210 | 1,347 |
| Teacher | 500 | 285 | 235 | 363 | 509 | 209 | 1,346 |
| Teacher | 3,000 | 286 | 240 | 369 | 518 | 222 | 1,365 |
| Teacher | 6,000 | 286 | 246 | 368 | 532 | 236 | 1,383 |
| Teacher | 12,000 | 287 | 251 | 368 | 544 | 242 | 1,392 |

**The student solved all 288 mazes but failed the full retention test.** The plan allowed at most a two percentage point decline on each of three measures, requiring at least 280 solves, 231 shortest finishes and 356 exact wall predictions. Wall accuracy fell from 93.8% to 88.4%. The student lost 33 previously correct wall predictions and gained 12. Meanwhile it gained 41 legal move predictions and lost seven. Total board accuracy hides that tradeoff. Only 188 of the 12,000 student commands hit an internal obstacle. Sparse experience with collisions is one possible reason for the decline.

**The teacher met all three thresholds.** It preserved every initial solve, shortest finish and correct legal move prediction, gaining two solves, 15 shortest finishes and 37 legal move predictions. It lost eight previously correct wall predictions and gained 13. On complete sets of five commands it improved from 207 to 242, compared with 210 for the student. These frozen tests are the only times we let the teacher act.

Both models changed. On the 288 starting histories the student chose a different first action from the original model 42 times, the teacher 14 times. They disagreed with each other on 33. The root mean square change per weight was 0.00245 for the student, 0.00115 for the teacher and 0.00297 for learning alone. The teacher averages recent students with some memory of the starting point. After 11,984 updates the original weights still have a direct coefficient of about 30.2% in that average.

## How the two Transformers learn

Both began with the [vm453](../00453-wall-moves/README.md) million-decision weights. The student resumed the saved Adam moments and 999,984 update clock. Its 2,699,200 weights learned at 0.00003. The teacher had its own copy of the same weights with gradients disabled. They shared frozen vm451 vision.

The student saw 24 actual frames, forecast eight, and chose the brightest command square in its first forecast. We inserted the chosen command on the old board, queried the predictor for the result, and gave the real board back to the student. The first 16 decisions filled the training window. Each subsequent decision supplied one update from two overlapping windows, one predicting a command first and one predicting a result first. Grounded losses used the executed commands and observed boards. The first frame of each forecast had four times the weight in the pixel loss. Targets stopped before random replacements, with only complete four-frame groups used for the latent loss.

The teacher saw the same histories. We added 0.571546 times the sum of the mean squared differences in forecast codes and decoded pixels. This covers both complete forecasts, including positions beyond the supervised prefix where there is no known board to copy. After each student update the teacher moved 0.01% toward the new student weights. No replay training, search, sampling, reward adjustment or other actor was used.

This takes the constant penalty and averaging rate from the autonomous phase of [vm432](../00432-long-teachers/README.md). That task used different vision and repeated frames. Its teacher also tracked demonstrations, and the student's live learning rate was ten times lower. Here we cloned the teacher at handover and applied the full penalty immediately. We kept vm463's learning rate, input format, greedy play and maze sequence to isolate the effect of adding this teacher.

## Verification and limits

The two control runs and their evaluations came from the verified vm463 archive. We reused the exact maze order and checked against the demonstration and test layouts. The student matched the unassisted learner on every command and forecast pixel through decision 17. The starting weights, test predictions and scores matched vm453. A separate CPU implementation checked the live histories, moves, target masks, scores and sampled forecasts, including the loss terms for six updates. Replaying decisions 17–516 and 11,501–12,000 on the GPU reproduced the commands, images, losses, student weights, Adam state and teacher exactly.

These are open probes on one deterministic stream. The closed exam stayed sealed. We have evidence that the teacher prevented the repeated-action failure over these 12,000 decisions. We do not know how long the protection lasts as the teacher continues to change. The test also leaves open whether a fixed copy would work just as well.

Run `make test run OUT=/tmp/vm464-copy` in this directory with the vm451, vm452, vm453 and vm463 archives available. The run includes the two GPU replay checks. [Training and evaluation](../dev/mazementor.py) · [Scoring](../dev/mazementor_scores.py) · [CPU checks](../dev/mazementor_verify.py) · [GPU replay](../dev/mazementor_replay.py) · [Viewer and video](../dev/mazementor_media.py) · [Settings](/home/user/data/research/visual-motor-agent/exp_00464/config.json) · [Archive hashes](/home/user/data/research/visual-motor-agent/exp_00464/SHA256RESULT)

A [clean copy of the tag](/home/user/data/research/visual-motor-agent/exp_00464/tag-verification.log) passed 126 tests, the media tests and independent CPU checks. It regenerated the 12,000-decision student run, replayed the first and last 500 updates, and repeated all ten frozen evaluations. Trajectories, weights, scores, replay page, figure and video matched byte for byte.

## Next

Continue the same pair to 60,000 decisions and repeat the frozen tests for each model. This would show whether the teacher keeps its better predictions when almost all the initial weight contribution has faded. Track wall predictions separately even if the student keeps solving every maze.
