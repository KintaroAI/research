# 00465 · Does a moving teacher protect maze skills for 60,000 decisions?

**Complete · 2026-12-26.** Source `exp/vm-00465` · [Plan](../tasks/00480-long-mentor.md) · [Reproduce](Makefile)

**Both Transformers kept navigating. Both lost much of their ability to predict wall collisions.** With learning off at 60k, the student solved 287 of 288 open mazes and the teacher solved all 288. When we supplied a direction into an internal wall, the student predicted the whole resulting board correctly on 200 of 387 attempts and the teacher on 244. Both started at 363.

[Inspect wall predictions, test routes and live examples](/home/user/data/research/visual-motor-agent/exp_00465/comparison.html) · [Watch the video](/home/user/data/research/visual-motor-agent/exp_00465/videos/forecast.mp4) · [Read the scores](/home/user/data/research/visual-motor-agent/exp_00465/summary.json)

![Target clicks per 1,000 decisions and the three retention tests for both models](images/accuracy.png)

## What survived on the same mazes?

We wanted to see whether navigation would deteriorate as the teacher followed the student further from its initial weights. At each checkpoint, both models played the same 288 open test mazes separately, with learning off and a limit of 32 decisions each. For a separate prediction test, we inserted each possible command into the same starting history and checked all 36 tiles of the resulting board. Legal moves change the cursor cell. All five counts starts where the model predicted every command's result correctly.

| Predictor | Decisions | Solved / 288 | Shortest / 288 | Wall / 387 | Legal / 562 | All five / 288 | Exact / 1,440 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Shared start | 0 | 285 | 236 | 363 | 507 | 207 | 1,342 |
| Student | 12,000 | 288 | 242 | 342 | 541 | 210 | 1,347 |
| Student | 24,000 | 288 | 242 | 274 | 539 | 142 | 1,243 |
| Student | 36,000 | 287 | 238 | 281 | 539 | 144 | 1,252 |
| Student | 48,000 | 286 | 236 | 244 | 528 | 127 | 1,200 |
| Student | 60,000 | 287 | 245 | 200 | 534 | 95 | 1,129 |
| Teacher | 12,000 | 287 | 251 | 368 | 544 | 242 | 1,392 |
| Teacher | 24,000 | 288 | 249 | 345 | 551 | 221 | 1,365 |
| Teacher | 36,000 | 288 | 251 | 309 | 551 | 180 | 1,308 |
| Teacher | 48,000 | 288 | 250 | 271 | 546 | 148 | 1,259 |
| Teacher | 60,000 | 288 | 254 | 244 | 543 | 125 | 1,209 |

**Neither model passed the full retention test at 60k.** We allowed a decline of at most two percentage points on each of three original measures. Both cleared the minimum of 280 solves and 231 shortest finishes throughout. The student was already below 356 wall predictions at 12k. The teacher first fell below that threshold at the 24k check. Its wall accuracy fell from 95.1% at 12k to 63.0% at 60k. The student went from 88.4% to 51.7%.

The changes on individual cases show where the losses came from. Relative to the original model, the student lost 167 correct wall predictions and gained four. The teacher lost 126 and gained seven. On legal moves, the student instead gained 42 and lost 15. The teacher gained 45 and lost nine. Accuracy also declined on the other commands that leave the board unchanged. Of 203 edge attempts the models went from 192 correct to 142 for the student and 152 for the teacher. Of 288 off-target clicks they went from 280 to 253 and 270, respectively.

In [one wall test](/home/user/data/research/visual-motor-agent/exp_00465/comparison.html#wall/60000/1), a Right command from A2 hits the wall at B2. Both models correctly kept the cursor at A2 at the start and at 12k. At 60k, both still showed the goal and walls but lost the cursor.

The models continued changing even as solve counts stayed high. At 60k the student chose a different first action from the original model on 29 starts and the teacher on 24. They disagreed with each other on 15. The root mean square change per weight since the start reached 0.00552 for the student and 0.00476 for the teacher.

## The student kept playing

The first row is the original run. Each following row covers 12,000 new decisions. Clicks, timeouts and shortest finishes count on the decision that ended a maze. A repeated stall means issuing the same ineffective command twice in succession in one maze.

| Decisions | Target clicks | Timeouts | Shortest finishes | Wall attempts | Stalls | Repeated stalls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1–12,000 | 746 | 9 | 646 | 188 | 189 | 79 |
| 12,001–24,000 | 758 | 8 | 662 | 20 | 24 | 2 |
| 24,001–36,000 | 761 | 6 | 642 | 87 | 88 | 63 |
| 36,001–48,000 | 775 | 5 | 661 | 24 | 26 | 3 |
| 48,001–60,000 | 753 | 8 | 646 | 56 | 57 | 38 |
| **Total** | **3,793** | **36** | **3,257** | **375** | **384** | **185** |

The student clicked 3,793 targets in 3,829 completed mazes. The final maze was still open after 17 decisions. Every block of 1,000 decisions had 56 to 68 successful clicks. The student last clicked at decision 59,983 and ended with four Right commands. In [vm463](../00463-live-maze/README.md), learning alone led to 9,067 consecutive Up commands.

The student saw only 187 internal wall attempts in the 48,000 new decisions. Its own forecasts were correct on 56,039 of 56,171 scored boards across the full stream. We excluded replacement images after clicks and timeouts. That high accuracy reflects which moves the student actually chose. The tests with supplied commands also cover moves the student rarely took.

## What continued

[vm464](../00464-maze-teacher/README.md) started two Transformers from the same [vm453](../00453-wall-moves/README.md) million-decision weights. Each has 2,699,200 parameters. The student sees 24 frames and predicts eight with frozen vm451 vision. It acts on the brightest command square, then sees that command on the current board and predicts the result. The simulator supplies the real board. Only the student plays during learning.

The student learned on two overlapping windows per update, with command and result predictions first in alternate windows. Its targets included its own executed commands and the observed boards. The first frame had four times the weight in the pixel loss. Supervision stopped before a replacement maze and only complete four-frame groups contributed to the latent loss. The student also paid 0.571546 times the sum of mean squared differences from the teacher's forecast codes and pixels over the two full forecasts. Adam used a learning rate of 0.00003. After every update the teacher moved 0.01% toward the new student weights. Neither model received a reward signal.

At decision 12,000 the cursor was on the goal, 12 decisions into maze 756. We restored both models and the student's Adam moments and step count of 1,011,968. Saved commands and forecasts reconstructed the simulator state and pending windows without training on the prefix again. We checked the histories against the saved run. Learning resumed on decision 12,001 without a second warm-up. The 48,000 new updates brought the Adam clock to 1,059,968. There was no replay training, search, sampling or additional seed.

After 59,984 student updates during autonomous play, the initial weights have a direct coefficient of 0.9999 raised to 59,984 in the teacher average. This falls from 30.17% at 12k to 0.248% at 60k. The coefficient describes the averaging rule. It cannot tell us how much the two models still remember, because every student update also depends on earlier weights and the teacher's predictions.

## Checks and reproduction

The frozen and unassisted controls from vm463 ended at 12,000 decisions. All later live results come from the same student on successive mazes of varying difficulty. We compared both models using the same open tests throughout. The closed exam stayed sealed.

The [independent CPU check](../dev/longmentor_verify.py) verified the ordered layout and lamp schedule, excluded demonstration and held layouts, the original 12,000 decisions, all live histories and target masks, sampled losses, and the frozen scores. The [GPU check](../dev/longmentor_replay.py) restored the models before decisions 12,001 and 59,501. Each replay covered 500 updates and checked the teacher update separately from the captured training graph. Commands, forecast pixels, losses, Adam state and both sets of weights matched exactly.

Run `make test run OUT=/tmp/vm465-copy` in this directory with the vm451, vm452, vm453, vm463 and vm464 archives available. [Settings](/home/user/data/research/visual-motor-agent/exp_00465/config.json) · [Continuation](../dev/longmentor.py) · [Learning rule](../dev/mazementor.py) · [Scoring](../dev/longmentor_scores.py) · [Viewer and video](../dev/longmentor_media.py) · [Archive hashes](/home/user/data/research/visual-motor-agent/exp_00465/SHA256RESULT)

A [clean copy of the tag](/home/user/data/research/visual-motor-agent/exp_00465/tag-verification.log) passed 141 tests, the media tests and independent CPU checks. It regenerated the 48,000-decision continuation, replayed the first and last 500 new updates, and repeated all eight new frozen evaluations. Trajectories, weights, scores, replay page, figure and video matched byte for byte.

## Next

Test whether occasional real collisions preserve this skill. Start from the same 12k pair and replace a small fraction of proposed moves with a random direction. Use the real outcome for training and mask the injected command as a policy target. Compare against this run at 24k on navigation, internal walls, outer edges and legal moves. The current results are consistent with too little practice on blocked moves, but they do not establish the cause.
