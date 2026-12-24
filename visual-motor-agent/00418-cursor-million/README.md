# vm-00418 · How much can a million more demonstrations teach a smaller cursor model?

**Complete · 2026-12-24.** Source `exp/vm-00418` · [Plan](../tasks/00433-cursor-million.md) · [Original width comparison](../00417-cursor-width/README.md) · [Makefile](Makefile)

**W24 was the smallest tested model to sustain at least 80% first-target success.** Its 47,152 trainable parameters are about 1/57 of W192's. It went from zero first clicks at 100k demonstrations to 179/180 at 1M and 177/180 at 1.1M. At the final check W48 and W96 completed both targets on every reserved start. W12 reached 140/180 first clicks, four short of the threshold and still improving at the last check. We found no clear size below which learning was impossible.

[Play the same boards at any checkpoint](/home/user/data/research/visual-motor-agent/exp_00418/comparison.html) · [Watch the video](/home/user/data/research/visual-motor-agent/exp_00418/videos/forecast.mp4)

![Cursor game performance during the six continuations](images/accuracy.png)

## How much practice did each size need?

Each model started this experiment at 100k demonstrations. Each received **one million additional updates**. All counts below use total demonstrations, including the exact 1M checkpoint and the final 1.1M checkpoint. The board, frozen vision and teacher stayed the same. The question was whether the smaller models that struggled at 100k would learn with more practice.

The main score counts first targets clicked in at most 12 actions on 180 reserved starts with training off. A second target appears after the first click with a new 12-action budget. **Both** counts starts with two successful clicks.

| Width | Parameters | 100k | 1M | 1.1M | Final % | Both | Entered 80% | Fell below | Sustained | Persistent failure |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| W192 | 2,699,200 | 138 | 176 | 171 | 95.0% | 166 | 125k | — | Yes | No |
| W96 | 686,080 | 33 | 180 | 180 | 100.0% | 180 | 150k | — | Yes | No |
| W48 | 177,184 | 0 | 179 | 180 | 100.0% | 180 | 500k | — | Yes | No |
| W24 | 47,152 | 0 | 179 | 177 | 98.3% | 177 | 600k | — | Yes | No |
| W12 | 13,240 | 1 | 123 | 140 | 77.8% | 108 | — | — | No | No |
| W4 | 2,152 | 2 | 21 | 19 | 10.6% | 4 | — | — | No | No |

Strong play requires at least 144/180 first clicks at the final check. Sustained play requires this at both 1M and 1.1M. Persistent failure requires fewer than 18 first clicks at each of 900k, 1M and 1.1M. A dash means no sampled crossing of 80%. A model can fall between these definitions.

## First and both targets out of 180

| Total | W192 | W96 | W48 | W24 | W12 | W4 |
| --- | --- | --- | --- | --- | --- | --- |
| 100k | 138 / 96 | 33 / 8 | 0 / 0 | 0 / 0 | 1 / 0 | 2 / 0 |
| 125k | 171 / 156 | 134 / 98 | 2 / 0 | 0 / 0 | 0 / 0 | 6 / 0 |
| 150k | 175 / 171 | 173 / 172 | 10 / 1 | 0 / 0 | 0 / 0 | 1 / 0 |
| 200k | 180 / 180 | 172 / 165 | 39 / 11 | 15 / 5 | 2 / 0 | 13 / 0 |
| 250k | 180 / 180 | 178 / 177 | 88 / 45 | 32 / 7 | 1 / 0 | 6 / 0 |
| 300k | 180 / 180 | 179 / 178 | 107 / 67 | 70 / 28 | 4 / 0 | 10 / 1 |
| 400k | 180 / 180 | 180 / 180 | 123 / 82 | 115 / 64 | 11 / 0 | 8 / 0 |
| 500k | 180 / 180 | 180 / 180 | 152 / 121 | 136 / 92 | 19 / 2 | 18 / 1 |
| 600k | 180 / 180 | 180 / 180 | 158 / 135 | 161 / 139 | 34 / 7 | 14 / 0 |
| 750k | 179 / 177 | 180 / 180 | 174 / 168 | 174 / 170 | 63 / 19 | 23 / 3 |
| 900k | 176 / 171 | 179 / 179 | 180 / 177 | 178 / 177 | 98 / 57 | 22 / 1 |
| 1M | 176 / 174 | 180 / 180 | 179 / 178 | 179 / 178 | 123 / 79 | 21 / 0 |
| 1.1M | 171 / 166 | 180 / 180 | 180 / 180 | 177 / 177 | 140 / 108 | 19 / 4 |

At 100k even W192 fell short of 80%. W192 first cleared the threshold at 125k and W96 at 150k. W48 and W24 needed 500k and 600k respectively. None of the four dropped back below it at a later sample. W24 and W48 each clicked 174 first targets at 750k and 179 at 1M, despite both starting this continuation with zero successes.

W192 reached 180/180 first targets at 200k and stayed there through 600k, then slipped to 171 by the end. Its 166 pairs at 1.1M trailed W24's 177. This is evidence that more training on the same task can come with regressions on individual boards. One run per width cannot establish that narrowing the model improves generalization.

## What changed on individual boards?

These are paired first-target outcomes on the same 180 starts at 100k and 1.1M. A gain means success only at 1.1M. A loss means success only at 100k.

| Width | Gained | Lost | Both checks | Neither |
| --- | --- | --- | --- | --- |
| W192 | 39 | 6 | 132 | 3 |
| W96 | 147 | 0 | 33 | 0 |
| W48 | 180 | 0 | 0 | 0 |
| W24 | 177 | 0 | 0 | 3 |
| W12 | 139 | 0 | 1 | 40 |
| W4 | 17 | 0 | 2 | 161 |

At 1.1M, **teacher** counts first actions that agree with the horizontal-first demonstration policy. **Closer** counts first moves that shortened the distance. **Reached** includes moving onto the first target without clicking it. **Shortest** requires a successful first click in the fewest possible moves. Familiar counts use 180 separate training-eligible starts. The 36 aligned controls start with the cursor on the target and allow one action.

| Width | Teacher | Closer | Reached | Clicked | Shortest | Familiar first | Familiar both | Aligned click |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| W192 | 179 | 179 | 171 | 171 | 170 | 180 | 180 | 36 |
| W96 | 180 | 180 | 180 | 180 | 179 | 180 | 180 | 36 |
| W48 | 180 | 180 | 180 | 180 | 179 | 180 | 180 | 35 |
| W24 | 178 | 178 | 177 | 177 | 174 | 180 | 180 | 36 |
| W12 | 153 | 159 | 148 | 140 | 102 | 171 | 159 | 2 |
| W4 | 72 | 90 | 23 | 19 | 10 | 37 | 7 | 12 |

First actions on the 180 reserved starts at 1.1M, where a click at the start is always premature.

| Width | Up | Down | Left | Right | Click | Tie |
| --- | --- | --- | --- | --- | --- | --- |
| W192 | 15 | 14 | 75 | 76 | 0 | 0 |
| W96 | 15 | 15 | 75 | 75 | 0 | 0 |
| W48 | 15 | 15 | 75 | 75 | 0 | 0 |
| W24 | 14 | 15 | 75 | 75 | 1 | 0 |
| W12 | 18 | 4 | 77 | 81 | 0 | 0 |
| W4 | 16 | 15 | 92 | 57 | 0 | 0 |

W12 is the clearest example of why the end result needs several measures. It clicked 171/180 first targets on familiar starts and 140/180 on reserved ones. It reached the first target on 148 reserved starts, but on the separate single-turn trials that began already aligned it clicked immediately on just 2/36. Clicking after navigating and recognizing a fresh aligned start are different tests. The two-target score was 108/180.

W4 peaked at 23/180 first clicks and ended with 19 first clicks and four pairs. It stayed just above the 10% boundary at all three late checks. It showed little reliable play, but even this width did not meet the planned persistent-failure criterion. The results separate models by how long they took to learn this game. They do not prove an absolute capacity limit.

## What stayed fixed

- Each [predictor](../dev/cursorwidth_train.py) had six Transformer blocks, four attention heads and a feed-forward dimension four times its hidden width. W4 is the minimum with four equal heads. The counts exclude the frozen [vm-00222 encoder and decoder](../00222-duration/README.md).
- The [game](../dev/square_world.py) used a six-by-six board in a 64 × 64 image. Five 8 × 8 squares signalled the commands with 48 randomly bright pixels in the chosen square. Each model used 24 frames of history and predicted eight. Training used teacher demonstrations throughout. During tests only the predicted squares selected the moves.
- [Training](../dev/cursormillion_train.py) resumed the original vm-00417 weights, Adam moments and 100k step counts at 0.00003. We checked the prefix of the regenerated demonstration and light streams (seeds 42202 and 42601) against the original run and retained the command history across every 25k chunk. W192, W48 and W12 trained on the RTX 4090. W96, W24 and W4 trained on the RTX 3090. All tests ran on the 3090.
- One initialization per size (seed 43201), one demonstration sequence, one learning rate and one fixed board size. Tests reuse the same open boards at every check. Threshold crossings describe these snapshots and do not establish a minimum possible width, stability between checks or generalization to new game rules. The closed exam stayed sealed.

## Checks and reproduction

The [independent training check](../dev/cursormillion_verify.py) rebuilt the teaching stream and checked optimizer updates 100,001, 125,001 and 1,100,000 for each model. [Evaluation](../dev/cursormillion_eval.py) required the restored models to reproduce their exact vm-00417 forecasts. The [scorer](../dev/cursormillion_scores.py) recounted the games from saved predictions and paired each start with its 100k baseline. The [viewer](../dev/cursormillion_media.py) uses these tests. The data archive includes final weights and moments in each width's `audit/1100000.npz`.

Use the project CPU and GPU environments and vm-00222, vm-00411 and vm-00417 archives. Set DATA to the parent directory of the archives if needed. Run from this directory with the original PCI bus GPU order.

~~~bash
export OUT="$(mktemp -d)"
make test run CARD=1 EVAL_CARD=0
~~~

A clean export of `exp/vm-00418` matched the source manifest and passed 105 tests. We checked the reproduction commands. The export checked all six training traces and the first resumed, first post-chunk and last optimizer updates per size. From saved checkpoints it reproduced the new cursor forecasts, scores, chart, viewer and video byte for byte. It did not repeat full training.

## Next

Continue W12 with the same teacher stream and measure whether it can sustain 80%. Score clicks separately on the first frame of a newly aligned game and after moving onto the target. Use W24 as the smallest tested reference already above the threshold.
