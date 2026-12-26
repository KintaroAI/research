# 00453 · What happens if Up runs into a wall?

**Complete · 2026-12-25.** Source `exp/vm-00453` · [Plan](../tasks/00468-wall-moves.md) · [Reproduce](Makefile)

**At 1M the model predicted 363/387 internal collisions and 507/562 legal moves correctly, up from 49 and 479 at 500k. It solved 285/288 mazes with real feedback. In all three failures it continued pushing against walls while correctly predicting that each attempt would leave the cursor in place.**

[See the double collision](/home/user/data/research/visual-motor-agent/exp_00453/comparison.html#train/2/2) · [Watch the video](/home/user/data/research/visual-motor-agent/exp_00453/videos/forecast.mp4) · [Compare checkpoints](/home/user/data/research/visual-motor-agent/exp_00453/contacts.json)

![Training movements, predicted consequences and the six checkpoints](images/accuracy.png)

## Two attempts, then a way around

Look at movements **500,061–500,065** in the training stream. Left moves the cursor from E6 to D6. Up lights twice against the obstacle at D5. Each time the result still shows D6. Left takes it to C6 and Up now works, taking it to C5. The viewer shows the old board, the issued command, and the simulator result. Within each blocked pair the two frames match pixel for pixel, including the command light.

The model gets a target for the consequence of the attempted move. We exclude the exploratory choice itself from imitation. These two examples therefore teach what happens if it pushes again. They give no instruction to push twice. A shortest-path demonstration can resume as soon as the next decision.

## All five commands on the same board

Each of the 288 open mazes starts just after a scene change. For each starting history we independently supply Up, Down, Left, Right and Click. We ask for the board before letting the model see the result. A success requires the cursor, goal and obstacles on all 36 tiles to agree with the simulator. A dim or duplicate cursor can fail this test. The light is read separately. Edges of the board and obstacles inside it are separate cases.

| Moves | Wall /387 | Open /562 | Edge /203 | Miss /288 | Total /1,440 | All five /288 | Given 4 | Own 4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 500k | 49 | 479 | 132 | 268 | 928 | 27 | 246 | 219 |
| 600k | 302 | 395 | 178 | 280 | 1,155 | 101 | 204 | 203 |
| 700k | 309 | 429 | 173 | 274 | 1,185 | 121 | 230 | 225 |
| 800k | 346 | 478 | 176 | 276 | 1,276 | 162 | 254 | 257 |
| 900k | 333 | 465 | 168 | 273 | 1,239 | 150 | 248 | 243 |
| 1M | 363 | 507 | 192 | 280 | 1,342 | 207 | 271 | 266 |

The last three columns count mazes out of 288. “All five” requires five correct alternative results on one start. “Given 4” follows a shortest route. “Own 4” lets the model choose. Both require four consecutive correct boards using only predicted feedback. A copied board would get all 878 stationary interventions right and zero of the 562 movements. At 1M the command light was also correct on all 1,440 interventions. One legal move had the correct cursor but an incorrect wall.

Open-move accuracy initially dropped to 395/562. At 800k, 900k and 1M it cleared 80% while holding over half the wall attempts correct. The 1M model answered all five commands correctly on 207/288 starts, up from 27. One tradeoff remains visible in the [matched results](/home/user/data/research/visual-motor-agent/exp_00453/contacts.json). The later checkpoint fixed 59 open moves and broke 31 it had previously handled.

| Moves | Stayed | Missing | Multiple or tie | Displaced | Copied on open /562 | Both /568 | All /224 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 500k | 49 | 316 | 5 | 17 | 5 | 52 | 7 |
| 600k | 302 | 79 | 5 | 1 | 48 | 319 | 91 |
| 700k | 309 | 63 | 11 | 4 | 33 | 344 | 108 |
| 800k | 346 | 35 | 4 | 2 | 28 | 434 | 145 |
| 900k | 333 | 50 | 3 | 1 | 12 | 407 | 136 |
| 1M | 363 | 22 | 2 | 0 | 12 | 482 | 174 |

On a [matched pair of directions](/home/user/data/research/visual-motor-agent/exp_00453/distinguish.json), the number of pairs with both outcomes correct rose from 52 to 482 of 568. The first four columns describe the cursor on the 387 internal collisions. The fifth counts exact copies of the old board when the cursor should have moved. For an extra check on the saved images, we took the 224 starts offering both types of direction. Each blocked direction paired with each open direction on that board gives 568 pairs in total. “Both” requires the correct result for both commands. “All” requires all open and internally blocked directions on that board. We exclude clicks and edges from this extra check. Multiple pairs can come from one maze.

### What changed on the same examples?

| Test | Both right | Gained | Lost | Both wrong |
| --- | ---: | ---: | ---: | ---: |
| Internal wall | 46 | 317 | 3 | 21 |
| Open direction | 448 | 59 | 31 | 24 |
| Outer edge | 126 | 66 | 6 | 5 |
| Missed click | 261 | 19 | 7 | 1 |
| All five correct | 21 | 186 | 6 | 75 |
| Game solved | 241 | 44 | 2 | 1 |

“Gained” means wrong at 500k and correct at 1M. A loss is the reverse. The game row pairs starting mazes. The policies can take different routes.

## Real feedback after each decision

| Moves | Solved | Shortest | Decisions | Wall exact | Move exact | Hit wall | Repeated | Last 16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 500k | 243 | 181 | 5,187 | 270/1,091 | 3,795/3,844 | 76 | 428/1,053 | 32 |
| 600k | 269 | 183 | 4,933 | 297/403 | 4,163/4,261 | 60 | 142/392 | 11 |
| 700k | 272 | 197 | 4,743 | 237/270 | 4,117/4,199 | 40 | 105/261 | 5 |
| 800k | 285 | 227 | 4,521 | 32/48 | 4,148/4,186 | 12 | 21/47 | 1 |
| 900k | 284 | 228 | 4,533 | 86/108 | 4,083/4,139 | 25 | 64/106 | 1 |
| 1M | 285 | 236 | 4,521 | 100/100 | 4,103/4,136 | 11 | 18/97 | 3 |

The policy reads the brightest of the five squares, with no search or sampling. It forecasts each consequence before we supply the true new board. It has 32 decisions including the click. A successful click ends a game and the random replacement board is excluded from scoring. Wall and move accuracy use the actual commands chosen, so their denominators vary. “Hit wall” counts mazes with any internal collision. “Repeated” counts identical attempts immediately after an internal collision with a decision left. “Last 16” counts mazes with internal collisions on every one of decisions 17–32, even if direction changes.

The policy still tried internal walls 100 times in 11 games. It drew all 100 stationary outcomes correctly, including every one of the 18 immediate repeats. The three unsolved games were [maze 16](/home/user/data/research/visual-motor-agent/exp_00453/comparison.html#play/16/32), maze 169 and maze 212. They ended with 27, 25 and 29 consecutive attempts into walls, respectively. The decision rule chooses the brightest command before asking for its outcome. Even a correct prediction that the cursor will stay put cannot veto that choice.

## What the model learned from

We continued the [500k predictor](../00452-paired-moves/README.md), its 499,984 Adam updates, both moments and the 16 most recent movement pairs. We kept the [paired vision model](../00451-paired-vision-tuning/README.md) frozen. The single 2,699,200-parameter Transformer still takes six codes representing 24 images and predicts two codes representing eight images. The policy window ends with a result. The outcome window shifts one image to include a supplied command. Both losses train the same weights. We keep the four-movement delay, the fourfold first-frame pixel weight and the learning rate of 0.00003.

With seed 46801 we continued from the last real board. On 332,552 off-target decisions next to an internal wall, a 25% draw supplied a uniformly chosen direction into an adjacent wall. Otherwise we kept the old 20% uniform exploration and shortest-route teacher. The random choice and any subsequent targets beyond that choice stay masked until the command is visible. The model sees no command label, action head or simulator coordinates. Training excludes 899 held wall patterns. No replay learning or closed exam was used.

| Inside each half | 1–500,000 | 500,001–1,000,000 |
| --- | ---: | ---: |
| Internal wall attempts | 15,942 | 96,156 |
| Deliberately inserted | 0 | 82,947 |
| Ordinary random collisions | 15,942 | 13,209 |
| Same direction immediately into the wall again | 671 | 22,616 |
| Successful clicks | 26,852 | 22,390 |

There were 500,000 further updates, with 338,248 first commands and 477,610 first results supervised. The last four movements still await their first-result updates. None was an internal collision. All 96,156 new internal collisions supplied a supervised stationary result.

## Scope and reproduction

This is one continuation. The amount of training, maze stream and frequency of collisions changed together. There is no matched 1M control with the original mixture. Scores on this open set cannot establish a causal effect of oversampling or performance on new generators. The side-by-side direction check was added after seeing the early checkpoints.

Run `make test run OUT=/tmp/vm453-copy` here with the vm451 and vm452 data folders, then `make replay OUT=/tmp/vm453-copy`. The [trainer](../dev/wallpair_train.py) reuses the [paired loss](../dev/paired_train.py). The [audit](../dev/wallpair_audit.py) redraws the stream and verifies the handoff, masks, frames, optimizer state and a sample of losses. [Replaying the first and final 500 updates](../dev/wallpair_replay.py) matched the losses, weights, both moments and clocks exactly. The [evaluation](../dev/wallpair_eval.py) checks the archived 500k predictions and scores byte for byte before comparing checkpoints. The [direction check](../dev/wallpair_distinguish.py) and [viewer](../dev/wallpair_media.py) use saved predictions. [Settings](/home/user/data/research/visual-motor-agent/exp_00453/demo/config.json) · [Hashes](/home/user/data/research/visual-motor-agent/exp_00453/SHA256RESULT)

A [clean copy of the tag](/home/user/data/research/visual-motor-agent/exp_00453/tag-verification.log) passed 163 tests, the visual audits and CPU checks. It reproduced the full training stream, replayed the first and last 500 updates including Adam state, and regenerated every evaluation from the saved weights. The predictions, scores, images, viewer and video matched byte for byte.

## Next

Measure longer sequences of predicted boards on fully legal walks and on routes with deliberate wall attempts. Track the first incorrect board and how often the model can move away correctly after a collision.
