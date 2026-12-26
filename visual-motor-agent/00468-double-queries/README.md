# 00468 · Does doubling simulated exploration protect wall predictions?

**Complete · 2026-12-26.** Source `exp/vm-00468` · [Plan](../tasks/00483-double-queries.md) · [Reproduce](Makefile)

**Doubling the query rate helped the student late in training.** At 60k, the student predicted 306 of 387 internal wall outcomes correctly with 10% queries, up from 267 with 5%. The student’s gap to live exploration narrowed from 44 correct predictions to five. The teacher improved by nine cases to 298. Neither reached the retention threshold of 356. Live target clicks were nearly unchanged at 3,051 versus 3,059 with 5% queries.

[Compare the four runs](/home/user/data/research/visual-motor-agent/exp_00468/comparison.html) · [Watch the video](/home/user/data/research/visual-motor-agent/exp_00468/videos/forecast.mp4) · [Read all scores](/home/user/data/research/visual-motor-agent/exp_00468/summary.json)

![Correct wall predictions over time, frozen navigation and live clicks](images/accuracy.png)

## When did the extra queries help?

Each frozen model got the same 288 mazes with 32 decisions to reach and click the target. We also supplied each of five commands on every starting history and compared all 36 tiles of the first predicted board with the simulator. Internal wall attempts should leave the cursor in place. Legal movements change its cell. The last column counts starts where the model got all five boards right.

The order within each cell is **Greedy / Live 5% / Copy 5% / Copy 10%**. Live exploration replaces real commands. The copy runs try random moves only in the simulator. All four runs share the first 12k decisions.

| Predictor | Decisions | Solved / 288 | Shortest / 288 | Wall / 387 | Legal / 562 | All five / 288 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 0 | 285 | 236 | 363 | 507 | 207 |
| Student | 12,000 | 288 | 242 | 342 | 541 | 210 |
| Student | 24,000 | 288 / 287 / 285 / 288 | 242 / 244 / 252 / 246 | 274 / 331 / 309 / 298 | 539 / 524 / 530 / 547 | 142 / 195 / 179 / 181 |
| Student | 36,000 | 287 / 288 / 286 / 286 | 238 / 242 / 244 / 244 | 281 / 312 / 304 / 297 | 539 / 535 / 532 / 540 | 144 / 189 / 172 / 166 |
| Student | 48,000 | 286 / 282 / 287 / 287 | 236 / 236 / 249 / 252 | 244 / 314 / 247 / 283 | 528 / 520 / 532 / 547 | 127 / 185 / 136 / 170 |
| Student | 60,000 | 287 / 283 / 286 / 285 | 245 / 244 / 252 / 256 | 200 / 311 / 267 / 306 | 534 / 541 / 540 / 549 | 95 / 205 / 145 / 185 |
| Teacher | 12,000 | 287 | 251 | 368 | 544 | 242 |
| Teacher | 24,000 | 288 / 288 / 288 / 288 | 249 / 251 / 256 / 252 | 345 / 358 / 348 / 350 | 551 / 550 / 551 / 550 | 221 / 243 / 227 / 231 |
| Teacher | 36,000 | 288 / 288 / 288 / 288 | 251 / 254 / 251 / 256 | 309 / 343 / 318 / 323 | 551 / 549 / 551 / 555 | 180 / 226 / 200 / 204 |
| Teacher | 48,000 | 288 / 288 / 288 / 288 | 250 / 257 / 255 / 256 | 271 / 333 / 308 / 301 | 546 / 551 / 548 / 552 | 148 / 218 / 187 / 187 |
| Teacher | 60,000 | 288 / 287 / 288 / 288 | 254 / 252 / 256 / 262 | 244 / 329 / 289 / 298 | 543 / 547 / 547 / 552 | 125 / 213 / 171 / 184 |

At 24k the student with 10% queries got 11 fewer wall cases right than with 5%. At 36k it was seven behind. It pulled ahead by 36 at 48k and by 39 at 60k. The teacher's differences were +2, +5, −7 and +9. The student's late gain is more convincing than the teacher's small, uneven change. Both 10% models met the navigation thresholds of 280 solves and 231 shortest finishes at every new checkpoint. Both missed the wall threshold every time.

**At 60k** the student gained 63 wall cases and lost 24 against Copy 5%. The teacher gained 24 and lost 15. Against Live 5% the student gained 34 and lost 39. The teacher gained 13 and lost 44. The student's wall score reached 79.1%, close to 80.4% with live exploration. The teacher scored 77.0% compared with 85.0%. Both models still forgot cases the original predictor had learned. Of its 363 correct wall forecasts, the student lost 69 and the teacher lost 73.

On the 203 outer edge attempts, the student scored 175 with 10% queries compared with 166 at 5%. The teacher scored 179 versus 174. For 288 off-target clicks the scores were 275 versus 275 and 282 versus 281. Across all 1,440 supplied commands, the student improved from 1,248 to 1,305 exact boards and the teacher from 1,291 to 1,311.

## What did a wrong forecast look like?

For the student, the [tile reader](../dev/mazecursor_eval.py) found no cursor in 70 of the 81 failed wall predictions at 60k. It found multiple cursors in five and one in the wrong place in six. At 5% it had found no cursor in 111 cases. The teacher's missing count fell from 93 to 83. [Compare a single wall attempt](/home/user/data/research/visual-motor-agent/exp_00468/comparison.html#wall/60000/235/Student/Copy5) where the student at 5% missed just the cursor and the student at 10% predicted the whole board correctly.

As a follow-up diagnostic we used the existing [contrast check](../dev/paired_contrast.py). It compares the nine pixels of the cross with the local background in each cell and looks for a unique positive maximum. Of the 70 missing student cursors, 57 still had the strongest cross signal at the correct location. For the teacher it was 70 of 83. On trials requiring actual movement the peak was at the correct destination in 555 of 562 student forecasts and 560 teacher forecasts. A faint trace can survive a failed reconstruction. On wall cases the correct location is also the old location, so this alone cannot show the model understood the collision. All headline scores keep the original exact-board rule.

<details>
<summary>Recount cursor errors from the stored forecasts</summary>

Run this with the CPU Python from the dev directory.

```python
from pathlib import Path
import numpy as np
from mazecursor_verify import step
from paired_eval import boards
from paired_contrast import peak
from wallpair_eval import indicators

for n in (467, 468):
    for arm in ('Student', 'Teacher'):
        root = Path.home()/f'data/research/visual-motor-agent/exp_00{n}'/arm/'eval'
        with np.load(root/'probes.npz') as probes:
            start = probes['starts']
        with np.load(root/'1060000/predictions.npz') as data:
            images = data['inserted']
            _, counts = indicators(start, images, data['hit'])
        actual, _, wall = step(np.repeat(start, 5, axis=0), np.tile(np.arange(5), len(start)))
        first = images[:, :, 0].reshape(-1, 64, 64)
        missing = wall & (boards(first)[:, 0] == -1)
        strongest = peak(first) == actual[:, 0]
        moved = actual[:, 0] != np.repeat(start[:, 0], 5)
        print(n, arm, counts, strongest[missing].sum(), strongest[moved].sum())
```

</details>

## Did extra practice cost real clicks?

Only the student played during training. These counts cover the 48,000 decisions after the shared start. A repeated stall means the same ineffective command twice in succession in one maze.

| Training | Target clicks | Timeouts | Shortest finishes | Real wall attempts | Repeated stalls |
| --- | ---: | ---: | ---: | ---: | ---: |
| Greedy | 3,047 | 27 | 2,611 | 187 | 106 |
| Live 5% | 2,847 | 49 | 1,430 | 877 | 232 |
| Copy 5% | 3,059 | 26 | 2,649 | 126 | 16 |
| Copy 10% | 3,051 | 27 | 2,655 | 121 | 25 |

The student with 10% queries clicked 760, 761, 771 and 759 targets in successive 12k blocks. It clicked 204 more than with live exploration, four more than with greedy play and eight fewer than with 5% queries.

Faster players saw more mazes. We also matched completed games by maze ID and counted only the remaining steps on the unfinished maze at the 12k handover. Gains and losses are from the perspective of Copy 10%.

| Comparison | Mazes | Other solved | 10% solved | Gained | Lost | Other decisions | 10% decisions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | 3,074 | 3,047 | 3,047 | 18 | 18 | 47,983 | 47,927 |
| Live 5% | 2,896 | 2,847 | 2,870 | 41 | 18 | 47,999 | 45,128 |
| Copy 5% | 3,078 | 3,052 | 3,051 | 16 | 17 | 47,891 | 47,991 |

On shared games, Copy 10% tied greedy play and solved one fewer maze than Copy 5%. This run gives little reason to prefer either query rate for navigation alone.

## What did the student practice?

The simulator tried one direction on a copy of the current board. We scored the student's forecast before giving it the answer. The original draws at 10% are the times and directions from the 5% run, applied to the 10% student's own trajectory.

| Queries | Count | Same move | Walls | Correct walls | Edges | Legal moves | Correct boards |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Copy 5% | 2,400 | 573 | 511 | 448 | 357 | 1,532 | 2,248 |
| Original draws at 10% | 2,400 | 605 | 511 | 461 | 322 | 1,567 | 2,282 |
| Added draws at 10% | 2,400 | 593 | 503 | 455 | 373 | 1,524 | 2,301 |
| Copy 10% total | 4,800 | 1,198 | 1,014 | 916 | 695 | 3,091 | 4,583 |

Of the 4,800 queries, 3,602 tried a different command from the student's real choice. Only one simulated wall attempt repeated a real wall attempt on the same decision. The 10% run saw more simulated internal walls alone than the 877 real wall attempts with live exploration. That still left a gap, especially for the teacher. The student got 916 of 1,014 simulated wall forecasts right during play. The lower score on fixed starts measures performance on different histories and boards.

At [decision 59,884](/home/user/data/research/visual-motor-agent/exp_00468/comparison.html#query/59884) the student chose Left in the real maze and correctly predicted that Up would hit a wall on the copy. Compare [an incorrect wall prediction](/home/user/data/research/visual-motor-agent/exp_00468/comparison.html#query/59579) or [a real click paired with a simulated Down move](/home/user/data/research/visual-motor-agent/exp_00468/comparison.html#query/59363).

## What changed

All four continuations began partway through maze 756 at decision 12,000 of [vm464](../00464-maze-teacher/README.md). They restored the same student, teacher, optimizer and unfinished game and used the same sequence of mazes and lamp textures. Only the student chose live commands. It learned after every decision. The teacher moved 0.01% toward the updated student each time. The learning rate was 0.00003, the teacher agreement penalty was 0.571546 and vision stayed frozen.

- [Greedy](../00465-long-mentor/README.md) always executed the brightest command. It learned only from real play and teacher agreement.
- [Live 5%](../00466-random-directions/README.md) replaced 600 commands per 12k decisions with uniformly random directions. The student learned from their outcomes while the imposed commands were excluded as policy targets.
- [Copy 5%](../00467-board-queries/README.md) kept real play greedy and tried the same directions on copies of its current board at the same decision numbers.
- **Copy 10%** kept every Copy 5% draw. Each 12k block added 600 random directions at 600 uniformly selected unused positions without replacement. We drew them before play with NumPy seed 48301. Only this continuation is new. Matching query times and directions does not guarantee the same board, since the student can change its route after an update.

For each query the student saw its previous 23 real frames and the requested direction on the current board. The simulator supplied the exact one-step result. We added 4/22 times the mean squared pixel error over the first forecast's board, excluding the command strip, to the ordinary objective. The simulated branch supplied no command, latent or later-frame targets. Simulated frames never entered real history. Each copy run took 48,000 new Adam steps. The 10% run needed 4,800 extra differentiable forecasts compared with 2,400 for the 5% run.

## Verification and limits

We froze both Transformers at 24k before continuing. A separate process read only the saved weights and evaluation inputs. Its scores never went back into the learner. We also evaluated the 36k, 48k and 60k checkpoints. All tests used the open mazes with learning, queries and exploration disabled. The closed exam stayed sealed.

The first launch stopped after saving both 24k models because the test command omitted a required path. We fixed the argument, added a test for the command and restarted at the original 12k handover. The 24k weights, predictions and scores from the uninterrupted run matched the saved checkpoints byte for byte. We report only the uninterrupted run.

The [CPU verifier](../dev/boardqueries_verify.py) independently recovered the schedule, reconstructed the live trajectory and checked the simulator inputs, outcomes, masks, query counts and frozen scores. The [GPU replay](../dev/longmentor_replay.py) repeated decisions 12,001–12,500 and 59,501–60,000. Both segments matched the commands, forecasts, losses, Adam state and teacher weights.

Each condition is one continuation from one pair. The tests compare retained skills after different trajectories. A wall in a real trajectory can influence future observations and several training targets. A query teaches one immediate board. Counting attempts alone cannot equate the training signals. These are simulator answers on real histories, so the results leave open whether the model could learn from its own imagined outcomes.

Run `make test run OUT=/tmp/vm468-copy` in this directory with the vm451, vm452, vm453 and vm463 through vm467 archives available. [Query scheduler](../dev/boardqueries.py) · [Training loop](../dev/longmentor.py) · [Student update](../dev/mazementor.py) · [Scoring](../dev/boardqueries_scores.py) · [Viewer and video](../dev/boardqueries_media.py) · [Settings](/home/user/data/research/visual-motor-agent/exp_00468/config.json) · [Archive hashes](/home/user/data/research/visual-motor-agent/exp_00468/SHA256RESULT)

A [clean copy of the tag](/home/user/data/research/visual-motor-agent/exp_00468/tag-verification.log) passed 181 tests, the media tests and independent CPU checks. It regenerated the 48,000-decision continuation with 4,800 one-step simulator queries, replayed the first and last 500 new updates, and repeated all eight new frozen evaluations. Trajectories, weights, scores, replay page, figure and video matched byte for byte.

## Next

Keep the 10% schedule and test a change to the query loss. Give the small cursor region more weight on **all** queried boards, including legal moves. Most failed wall forecasts lost the visible cross. Check whether the cursor becomes easier to read without hurting legal movement or navigation. Use the same strict test at 24k and include the later checkpoints, since the 5% and 10% students changed order after 36k.
