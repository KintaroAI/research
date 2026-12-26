# vm-00447 · Frozen play after 500k demonstrations

**Complete · 2026-12-25.** Source `exp/vm-00447` · [Plan](../tasks/00462-frozen-eight.md) · [Reproduce](Makefile)

**The frozen agent clicked 949 targets in 12,000 decisions after 500k demonstrations.** The same test after 100k demonstrations yielded 679 clicks frozen and 80 when learning from its own play. With a moving history on matched boards, the longer training raised exact first-board forecasts from 29 to 141 of 180. It predicted the first two moves and their resulting boards together on 117/161 starts, up from 4/161.

[Compare commands and boards](/home/user/data/research/visual-motor-agent/exp_00447/comparison.html) · [Same inputs at both checkpoints](/home/user/data/research/visual-motor-agent/exp_00447/comparison.html#matched) · [Watch frozen play](/home/user/data/research/visual-motor-agent/exp_00447/videos/forecast.mp4) · [500k weights](/home/user/data/research/visual-motor-agent/exp_00447/demo/weights/500000.npy)

## Can the agent keep playing?

We tested two questions separately. Does switching off learning prevent the repeated Right action seen in [vm445](../00445-eight-moves/README.md)? Does more demonstration training improve frozen play and the ability to predict several moves at once? The 100k runs start with identical weights. The frozen pair differ in how long they trained before play. We did not run a 500k agent with updates enabled.

Each run gets 12,000 decisions. A successful click or 12 attempts without success replaces the target and obstacle while keeping the cursor in place. The longest run counts consecutive identical commands, including across replacements. The last two columns refer to successful clicks.

| Teaching and play | Hits | Timeouts | Missed clicks | Unchanged board | Longest run | Last hit at tick | Hits in final 1k |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100k, updates on | 80 | 956 | 84 | 10,080 | 10,139 × R | 1,602 | 0 |
| 100k, frozen | 679 | 628 | 1,049 | 3,879 | 24 × R | 11,996 | 52 |
| 500k, frozen | 949 | 527 | 35 | 4,778 | 26 × U | 11,984 | 72 |

For the same 100k checkpoint, all eight forecasts at each of the first eight decisions matched byte for byte. The first update in vm445 came after decision eight. The first different prediction came at tick 9, and the first different move and board came at tick 50. The learning agent held Right from 1,862 through 12,000. Both frozen agents scored in the final thousand ticks and neither repeated a command for 1,000 ticks. This isolates the effect of enabling that update rule on this seed. Different moves lead to different future layouts even when the random seeds match.

### Where clicks succeeded

This additional breakdown uses only the saved games. The demonstrator moves horizontally first. A block on that path can leave an equally short route or force extra steps when the target is in the same row or column. Each cell gives hits over completed targets. The final unfinished target, if any, adds no win or loss.

| Teaching and play | Clear path | Blocked, equally short alternative | Forced detour | Unfinished ticks |
| --- | ---: | ---: | ---: | ---: |
| 100k, updates on | 64/541 | 13/447 | 3/48 | 6 |
| 100k, frozen | 523/677 | 147/567 | 9/63 | 4 |
| 500k, frozen | 739/765 | 210/642 | 0/69 | 4 |

The 500k agent clicked 739/765 targets on clear paths but went 0/69 when the shortest route required extra steps. The separate fixed detour test below uses different boards and a still history. It gives a direct comparison on identical inputs. The live games show what happened on the layouts each agent encountered.

See [layout counts](/home/user/data/research/visual-motor-agent/exp_00447/eval/routes.json), [play after 100k demonstrations](/home/user/data/research/visual-motor-agent/exp_00447/control/play/issued.json), [play after 500k demonstrations](/home/user/data/research/visual-motor-agent/exp_00447/play/issued.json) and [first difference](/home/user/data/research/visual-motor-agent/exp_00447/control/divergence.json). The decision files include use of each command and results per 1,000 ticks.

## Matched games with feedback

Each row uses a frozen checkpoint. The agent can replan after every move and has 12 moves to click. Reset shows the same board 24 times with the command strip dark. Warm uses 24 preceding demonstrations ending with a click revealing that same board. Both use the same 180 clear layouts. The third test uses 144 separate forced detours from a still start. All 180 clear cursor–goal pairs and all 144 full detour layouts stayed out of the 500k training stream. Some cursor–goal pairs on the detours had appeared with different obstacles.

The last five columns score the **first forecast** from moving history, before feedback. Move compares the brightest square to the demonstrator. A correct board places the cursor, goal and obstacle in the correct cells, as read by template matching. Joint means every move and board matches from the beginning through that step.

| Ticks | Reset hits /180 | Warm hits /180 | Detour hits /144 | Move 1 /180 | Board 1 /180 | Boards 1–2 /161 | Joint 1–2 /161 | Joint 1–3 /126 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100k | 74 | 145 | 7 | 157 | 29 | 4 | 4 | 0 |
| 150k | 92 | 149 | 10 | 170 | 69 | 19 | 19 | 2 |
| 200k | 121 | 156 | 17 | 176 | 104 | 56 | 55 | 8 |
| 250k | 152 | 176 | 27 | 175 | 106 | 55 | 55 | 28 |
| 300k | 143 | 176 | 27 | 176 | 129 | 99 | 96 | 57 |
| 350k | 155 | 175 | 28 | 176 | 130 | 91 | 91 | 51 |
| 400k | 155 | 180 | 11 | 179 | 123 | 99 | 99 | 55 |
| 450k | 147 | 179 | 30 | 177 | 139 | 116 | 116 | 82 |
| 500k | 153 | 177 | 16 | 179 | 141 | 118 | 117 | 68 |

Warm play reached 180/180 at 400k, even though only 123 first boards were exact. That checkpoint clicked just 11/144 forced detours, down from 28/144 at 350k. Stronger play on clear routes did not consistently carry over to blocked ones. The fixed 500k endpoint was chosen before training.

![Learning curve and four frames from an eight-step prediction](images/accuracy.png)

The 500k checkpoint met all the thresholds. We required at least 145 warm clicks, more than 29 exact first boards and more than four correct two-step sequences for both board-only and joint scoring. The paired comparison below counts the same starting boards in each column.

| 100k to 500k | Both correct | New successes | Lost successes | Neither correct |
| --- | ---: | ---: | ---: | ---: |
| Reset hit | 66 | 87 | 8 | 19 |
| Warm hit | 143 | 34 | 2 | 1 |
| Detour hit | 2 | 14 | 5 | 123 |
| Warm first board | 27 | 114 | 2 | 37 |
| Warm first two boards | 4 | 114 | 0 | 43 |
| Warm first two moves and boards | 4 | 113 | 0 | 44 |

## How far ahead can it predict?

With a moving history the Transformer proposes all eight commands and eight boards at once. The first four score columns below compare each step to the demonstrated path. The joint columns require every prior step too. The final column instead simulates the model’s eight proposed actions without replanning and compares the drawings to the resulting cells. Its denominators can differ because the proposed click can come earlier or later. We score a successful click as a command and stop scoring boards before the random replacement.

| Step | 100k move | 500k move | 100k board | 500k board | 100k joint so far | 500k joint so far | 500k board for own moves |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 157/180 | 179/180 | 29/180 | 141/180 | 24/180 | 141/180 | 141/180 |
| 2 | 162/180 | 177/180 | 21/161 | 132/161 | 4/161 | 117/161 | 130/163 |
| 3 | 125/161 | 160/161 | 7/126 | 86/126 | 0/126 | 68/126 | 87/130 |
| 4 | 92/126 | 120/126 | 14/98 | 66/98 | 0/98 | 45/98 | 65/104 |
| 5 | 55/98 | 85/98 | 4/69 | 43/69 | 0/69 | 25/69 | 41/80 |
| 6 | 44/69 | 62/69 | 10/34 | 23/34 | 0/34 | 8/34 | 22/49 |
| 7 | 19/34 | 29/34 | 3/15 | 8/15 | 0/15 | 3/15 | 5/30 |
| 8 | 10/15 | 10/15 | 0/5 | 2/5 | 0/5 | 0/5 | 2/26 |

At step one, the 500k model placed the cursor correctly on 155/180, the target on 180/180 and the obstacle on 163/180. Copying the observed board scored 0/180. Encoding and decoding the true future with the frozen vision model recovered all 180 first boards. Only five cases reach the eighth board before a new target, so the far end is uncertain. [All scores, paired changes and controls](/home/user/data/research/visual-motor-agent/exp_00447/eval/summary.json).

## Forecasts during autonomous play

The model issues eight predictions but only uses the first move, so action agreement at step one is automatic. Later agreement measures how often the original plan matches subsequent decisions after real feedback. We exclude boards from a hit, timeout or any later scene. Changed means the board differs from the one at prediction time. It tests whether the agent can predict motion. Copy counts cases where repeating the observation is correct.

| Teaching and play | Correct next board | Copy next board | Correct when changed | Same move at +2 | Joint through +2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 100k, updates on | 9,249/10,964 | 10,080/10,964 | 51/884 | 10,549/10,963 | 5/9,927 |
| 100k, frozen | 732/10,693 | 3,879/10,693 | 715/6,814 | 6,126/10,692 | 79/9,385 |
| 500k, frozen | 3,045/10,524 | 4,778/10,524 | 3,045/5,746 | 7,314/10,523 | 1,557/9,047 |

The 500k agent correctly drew 3,045/5,746 changed boards (53.0%) but **zero of 4,778 unchanged boards**. That explains why copying the current board beats the predictor overall. Teaching shows successful moves along clear paths, so the agent has little evidence of what a blocked move looks like. This is a hypothesis for the failure. The table follows each 500k forecast across the next eight decisions. No complete eight-step sequence of moves and boards matched among 2,454 eligible forecasts.

| Step | Moves in agreement | Exact board | Copy | Exact when changed | Joint so far |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 12,000/12,000 | 3,045/10,524 | 4,778/10,524 | 3,045/5,746 | 3,045/10,524 |
| 2 | 7,314/10,523 | 1,874/9,047 | 4,032/9,047 | 1,874/5,015 | 1,557/9,047 |
| 3 | 4,210/9,046 | 1,002/7,644 | 3,403/7,644 | 1,000/4,241 | 785/7,644 |
| 4 | 2,434/7,643 | 524/6,348 | 2,925/6,348 | 522/3,423 | 360/6,348 |
| 5 | 1,394/6,347 | 233/5,175 | 2,471/5,175 | 229/2,704 | 114/5,175 |
| 6 | 736/5,175 | 101/4,140 | 1,996/4,140 | 101/2,144 | 30/4,140 |
| 7 | 390/4,140 | 31/3,244 | 1,503/3,244 | 31/1,741 | 9/3,244 |
| 8 | 230/3,244 | 8/2,454 | 1,068/2,454 | 8/1,386 | 0/2,454 |

## Training and checks

We resumed the [vm445](../00445-eight-moves/README.md) six-block, width-192 Transformer before any autonomous learning. We kept the frozen [vm444 Moving](../00444-moving-board/README.md) encoder and decoder, Adam moments, update counts and learning rate of 0.00003. We verified the first 100,000 demonstrations, then learned on the next 400,000 decisions without replay. Training recomputed one window per tick once its eighth outcome arrived. The seven windows still awaiting outcomes at 100k completed in order, bringing the total to 499,993 updates.

Each 64 × 64 frame combines the executed command and its resulting board. The model encodes 24 observations in six groups of four, predicts two latent groups in a single pass and decodes eight frames. During play the brightest command square in the first frame determines the move. The simulator returns the actual result with freshly speckled command lights. The agent receives no teacher, search or exploration bonus. The archived vm445 comparison updated at 0.000003 from its own commands and real outcomes.

Both frozen games ran under PyTorch’s `no_grad` with no optimizer. We checked for gradients, compared the frozen vision model to its original state and checked the predictor weights every 1,000 ticks. A preliminary run using a different parameter flag changed 12 of the first 262,144 intensity values by one gray level. Matching vm445’s flag inside `no_grad` restored exact equality for the initial forecasts. The preliminary and corrected 100k runs had identical actions, light patterns and outcomes for all 12,000 ticks. [Comparison log](/home/user/data/research/visual-motor-agent/exp_00447/logs/preflight/check.txt).

## Reproduction

Use the [Makefile](Makefile) with the vm444 and vm445 archives, a fresh output folder and the Python environments configured there. Set `PYTHON` and `TORCH` to absolute interpreter paths if the environment locations differ. The recorded GPU was an RTX 3090.

```sh
make test run OUT=/tmp/vm447-copy
make replay OUT=/tmp/vm447-copy
```

[Model and simulator](../dev/eight.py) · [Resume](../dev/eightlong_train.py) · [Play](../dev/eightlong_play.py) · [Control](../dev/eightlong_control.py) · [Scoring](../dev/eightlong_eval.py) · [Routes](../dev/eightlong_routes.py) · [Checks](../dev/eightlong_verify.py) · [Replay](../dev/eightlong_replay.py) · [Viewer](../dev/eightlong_media.py) · [Archive manifest](/home/user/data/research/visual-motor-agent/exp_00447/SHA256RESULT)

A [clean copy of the tag](/home/user/data/research/visual-motor-agent/exp_00447/tag-verification.log) passed 135 tests, the visual audits and CPU checks. It regenerated all frozen games, scores, comparisons, viewer and video byte for byte. GPU replay matched the first and last 500 new updates, including each loss, both endpoint weight vectors, Adam moments and clocks. Both frozen games were replayed in full. All 24,000 decisions and 192,000 forecast frames matched byte for byte. Intermediate training was checked using the saved states and observations.

## Next

Use the frozen 500k model as a reference. Teach a matched continuation on examples that show a blocked move, the unchanged board and a successful detour and compare it with the same amount of ordinary teaching. Measure forced detours, retention on clear routes and exact multi-step forecasts separately. Repeat with another seed before treating the magnitude of either effect as reliable.
