# vm-00407 · Can a Transformer play a cursor puzzle by drawing its next command?

**Complete · 2026-12-23.** Source `exp/vm-00407` · [Plan](../tasks/00422-cursor.md) · [Simulator](../dev/cursor_world.py) · [Vision](../dev/cursor_vision.py) · [Training](../dev/cursor_train.py) · [Autonomous play](../dev/cursor_eval.py) · [Scores](../dev/cursor_scores.py) · [Checks](../dev/cursor_check.py) · [Optimizer audit](../dev/cursor_verify.py) · [Media](../dev/cursor_media.py) · [Reproduce](Makefile)

**After 24,000 demonstrations the model clicked two successive targets on all 180 held-out starts, taking a shortest path on both legs every time.** It repeated that performance at 48k, 75k and 100k. Just 32 updates into Discs the score was zero. After a total of 200,000 motion updates, 500 new demonstrations still yielded no readable first action.

[Replay any trial step by step](/home/user/data/research/visual-motor-agent/exp_00407/comparison.html) · [Watch the video](/home/user/data/research/visual-motor-agent/exp_00407/videos/forecast.mp4) · [Results](/home/user/data/research/visual-motor-agent/exp_00407/summary.json)

![Successful clicks and command predictions during training, absence and return](images/accuracy.png)

## How did it control the cursor?

A 64 × 64 grayscale image shows a cross and a white ring on a six-by-six grid. The top-left 16 × 16 pixels are blank when a decision is due. A teacher demonstrates a horizontal-first shortest path, then clicks. After a first click the ring moves to another cell. During evaluation the model acts alone.

1. The Transformer sees 24 frames and forecasts eight together. The first four training targets show U, D, L, R or C over the old board. The last four show the outcome with the command cleared.
2. A fixed reader inspects only the top-left tile of the first four forecasts. It matches each to the full project alphabet plus blank, rejects ties and accepts a command only within an RMS error of 20% of ink contrast. At least three tiles must agree.
3. The simulator executes one step. A blocked move, unreadable command or missed click spends a decision. Only C on the target counts. The simulator returns four frames showing the accepted command on the previous board and four showing the actual result. Invalid commands leave a blank tile. The model gets that feedback in the next history. The rest of its predicted image cannot move the cursor.

Each trial starts with 24 copies of an unmarked board. The first click has a budget of 12 decisions. A hit grants 12 more for the second click, carrying the actual history forward. A shortest path in either axis order earns full credit. The model receives pixels alone and learns from video error. There is no action head, click reward, target coordinate or teacher correction during play.

## What did it learn?

The primary measure is the first successful click on **180 held-out starts**. First, Both and Both optimal below refer to that set. The optimal count requires both clicks without an extra move. The familiar columns use 180 different starts that occurred in practice. Click ready uses all 36 positions with the cross already on the ring, a fresh history and one decision. All numbers are counts.

| Update | First | Both | Both optimal | Familiar first | Familiar both | Click ready |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 32 | 0 | 0 | 0 | 0 | 0 | 0 |
| 100 | 0 | 0 | 0 | 0 | 0 | 0 |
| 500 | 0 | 0 | 0 | 0 | 0 | 0 |
| 2,000 | 0 | 0 | 0 | 0 | 0 | 31 |
| 6,000 | 17 | 0 | 0 | 27 | 3 | 36 |
| 12,000 | 171 | 165 | 163 | 180 | 180 | 36 |
| 24,000 | 180 | 180 | 180 | 180 | 180 | 36 |
| 48,000 | 180 | 180 | 180 | 180 | 180 | 36 |
| 75,000 | 180 | 180 | 180 | 180 | 180 | 36 |
| 100,000 | 180 | 180 | 180 | 180 | 180 | 36 |
| 100,032 | 0 | 0 | 0 | 0 | 0 | 0 |
| 100,500 | 0 | 0 | 0 | 0 | 0 | 0 |
| 110,000 | 0 | 0 | 0 | 0 | 0 | 0 |
| 200,000 | 0 | 0 | 0 | 0 | 0 | 0 |
| 300,000 | 0 | 0 | 0 | 0 | 0 | 0 |
| 300,032 | 0 | 0 | 0 | 0 | 0 | 0 |
| 300,100 | 0 | 0 | 0 | 0 | 0 | 0 |
| 300,500 | 0 | 0 | 0 | 0 | 0 | 0 |

A check at 2,000 demonstrations already produced C on 31 of 36 click-ready boards, yet no held-out navigation trial succeeded. At 6,000, 91 of 180 first actions moved closer and 17 trials succeeded. At 12,000, 171 first clicks succeeded and 165 trials finished both targets. All 180 familiar starts finished both. The first perfect held-out check came at 24,000. At the planned 100k check, the model exceeded the 80% acquisition threshold and improved by 100 percentage points over its initial score. The first-click gap between the two sets was zero.

## What happened during the break?

At 100k the 180 held-out trials used 1,783 decisions without a single unreadable command. By 100,032, **every one of the 720 first-decision tiles was closest to blank**. With a blank vote, the cursor stays put. On a fresh start the next input then repeats the same 24 frames. All 180 held-out starts exhausted their first budget without moving. The separate click-ready checks also failed. A zero click rate in those conditions tells us very little about whether the model still represents the right direction.

The first 31 updates at the switch included old and new frames together. There was only one update on a pure Discs window by that first check. There were no checks between the switch and update 32. We cannot tell which updates caused the loss or exactly when it began.

The table below shows the first action's readability, exact teacher agreement and movement toward the target. Reached includes getting onto the ring without clicking. Shortest counts optimal first clicks. Extra is the mean number of wasted steps among first-click successes. Invalid counts unreadable decisions across both legs. Blank tiles is an additional diagnostic after observing the failure, counting unique nearest matches to blank among all 720 first-action tiles. It never changes the action.

| Update | Readable | Teacher | Closer | Reached | Shortest | Extra | Invalid / all | Blank tiles |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 0 | 0 | 0 | 0 | — | 2,160 / 2,160 | 720 |
| 32 | 0 | 0 | 0 | 0 | 0 | — | 2,160 / 2,160 | 720 |
| 100 | 0 | 0 | 0 | 0 | 0 | — | 2,160 / 2,160 | 360 |
| 500 | 0 | 0 | 0 | 0 | 0 | — | 2,160 / 2,160 | 0 |
| 2,000 | 0 | 0 | 0 | 0 | 0 | — | 2,160 / 2,160 | 0 |
| 6,000 | 145 | 91 | 91 | 17 | 16 | 0.41 | 675 / 2,243 | 0 |
| 12,000 | 178 | 177 | 177 | 171 | 169 | 0.02 | 80 / 1,824 | 0 |
| 24,000 | 180 | 180 | 180 | 180 | 180 | 0.00 | 0 / 1,783 | 0 |
| 48,000 | 180 | 180 | 180 | 180 | 180 | 0.00 | 0 / 1,783 | 0 |
| 75,000 | 180 | 180 | 180 | 180 | 180 | 0.00 | 0 / 1,783 | 0 |
| 100,000 | 180 | 180 | 180 | 180 | 180 | 0.00 | 0 / 1,783 | 0 |
| 100,032 | 0 | 0 | 0 | 0 | 0 | — | 2,160 / 2,160 | 720 |
| 100,500 | 0 | 0 | 0 | 0 | 0 | — | 2,160 / 2,160 | 720 |
| 110,000 | 0 | 0 | 0 | 0 | 0 | — | 2,160 / 2,160 | 720 |
| 200,000 | 0 | 0 | 0 | 0 | 0 | — | 2,160 / 2,160 | 720 |
| 300,000 | 0 | 0 | 0 | 0 | 0 | — | 2,160 / 2,160 | 720 |
| 300,032 | 0 | 0 | 0 | 0 | 0 | — | 2,160 / 2,160 | 720 |
| 300,100 | 0 | 0 | 0 | 0 | 0 | — | 2,160 / 2,160 | 364 |
| 300,500 | 0 | 0 | 0 | 0 | 0 | — | 2,160 / 2,160 | 0 |

### Recovery at the same practice budgets

A retained skill needed at least 80% success before the return and a drop of at most ten points. The recovery threshold was within five percentage points of the score at 100k, or at least 171 of 180 first clicks. Each evaluation ran on frozen weights, including the one immediately before renewed teaching. Fresh demonstrations were separate from all held-out trials.

| Demos | First practice | Return | Both on return | Click ready on return |
| --- | ---: | ---: | ---: | ---: |
| 0 | 0.00% | 0.00% | 0 | 0 |
| 32 | 0.00% | 0.00% | 0 | 0 |
| 100 | 0.00% | 0.00% | 0 | 0 |
| 500 | 0.00% | 0.00% | 0 | 0 |

**No recovery at the checks through 500 demonstrations.** Before the return every first-action tile on a held-out start was still closest to blank. After 100 new demonstrations 364 of the 720 were uniquely closest to blank. At 500, none were. Yet no first action passed the voting rule. The model was drawing something again, and the simulator still had no instruction it could execute. First practice also scored zero through 500 demonstrations. We cannot tell from this budget whether longer retraining would be faster the second time.

The two practice periods used different demonstrations. P1 before the first practice already knew letters and Discs. The zero scores at these short intervals cannot establish which internal representations persisted.

### Did it need a short path?

The groups use the starting Manhattan distance, excluding the separate click. The values count successful first clicks in each group.

| Update | 1–2 moves | 3–5 moves | 6–10 moves |
| --- | ---: | ---: | ---: |
| 6,000 | 6/54 | 8/92 | 3/34 |
| 12,000 | 52/54 | 88/92 | 31/34 |
| 24,000 | 54/54 | 92/92 | 34/34 |
| 100,000 | 54/54 | 92/92 | 34/34 |
| 300,000 | 0/54 | 0/92 | 0/34 |
| 300,032 | 0/54 | 0/92 | 0/34 |
| 300,100 | 0/54 | 0/92 | 0/34 |
| 300,500 | 0/54 | 0/92 | 0/34 |

## What was held out?

We reserved 180 ordered cursor and target pairs from the 1,260 distinct non-overlapping possibilities, with 30 on a common row, 30 on a common column and 120 differing on both axes. We excluded every scripted path crossing one of those pairs, including spawns after clicks. The control sample matched each held-out start on distance and signs of the horizontal and vertical offsets. The layout seed was 42201.

The first teaching block contained 11,400 starts and 22,798 successful teacher clicks, covering 708 distinct board pairs including overlaps. Every familiar control pair appeared between 11 and 962 times. The return demonstrations included 47 familiar control pairs. Neither block showed a single reserved pair. For the second leg the prescribed targets came from the same group and reused 104 distinct held-out and 98 distinct familiar pairs. Later steps on either leg can reach boards seen in practice.

This tests transfer to unseen combinations of positions on the same grid. It leaves new grid sizes, obstacles, command alphabets and rules untested. Repeated evaluations use the same starts, and repeated second targets do not give 180 independent new layouts.

## Vision and training

Before training, we passed each command through the [frozen 80k encoder and decoder](../00222-duration/README.md) at every ordered pair, including overlaps. For **each** of the five commands, 1,296 of 1,296 four-frame votes were correct. Blank tiles produced no actions in 1,296 checks. The criteria were 95% per command and at most 1% false actions. A separate nearest-board check using the mean of four blank-command reconstructions located the ring on 1,296 and the cursor on 1,247 boards (96.22%). That check was only for diagnosis. The model and action reader never receive its estimates.

The [P1 Transformer](../00241-discs/README.md) used in [vm-00406](../00406-longabsence/README.md) started with its 972k weights. It has six layers, four heads, width 192 and 2,699,200 trainable parameters. Each four-frame clip maps to 16 spatial tokens. We used [ordinary Adam updates](../dev/salience.py) on all weights at 0.00003, with fresh optimizer state at the beginning, no weight decay and no reset at world switches. The objective was the sum of mean squared errors in latent space and in pixels over the entire forecast. There was no extra weighting of the letter tile, no training replay and no world label.

- **1–100,000** · One decision per update, each with eight new teacher frames. Start a fresh sequence after two clicks. Demonstration seed 42202.
- **100,001–200,000** · Discs. One new motion frame per update with a sliding 24+8 window. Carry the last 31 frames across the boundary.
- **200,001–300,000** · Breakout, same sliding window. Both motion blocks used the first 50 corresponding 2,000-frame clips from [vm-00402](../00402-longthird/README.md), in order.
- **300,001–300,500** · A new demonstration stream with fresh visual history and seed 42203. The same weights and Adam moments continued.

The horizontal axis counts updates. The cursor and motion worlds provide different numbers of new frames per update. There was one life and one ordering. We did not measure motion performance here. The closed exam stayed sealed.

## Checks and reproduction

We independently regenerated the layout split and checked the teaching sequences against their seeds. A second simulator reconstructed the test trajectories and histories from the initial layouts, prescribed second targets and saved command pixels. We checked all 396 trials at each of 19 frozen checkpoints, including rejections and timeouts. We kept the four command tiles for every decision and all eight predicted frames for four fixed examples at each checkpoint. We authenticated P1, vision and the motion stream, rebuilt the demonstration windows, checked all 300,500 training rows, 19 predictor snapshots and 13 optimizer snapshots, and independently recomputed gradients and double-precision Adam references at seven updates.

From this directory with the project CPU and GPU environments plus the vm-00222, vm-00241 and vm-00402 archives, use an empty output folder.

```sh
export OUT="$(mktemp -d)"
make test run CARD=1 EVAL_CARD=0
```

Training and vision checks used a 4090. Frozen play used a 3090 as snapshots became available. The Makefile evaluates those same snapshots after training.

A clean export of `exp/vm-00407` matched the source manifest and passed 88 tests. We checked the reproduction commands. From saved weights, the export reproduced all 19 rollout archives, scores, chart, viewer and video byte for byte. This check did not repeat training.

## Next

Isolate the effect of training across the switch. Start two short continuations at the saved 100k predictor and Adam state. In one, keep the current overlapping windows. In the other, start with a fresh Discs history and update only when a complete Discs window is available. Compare at 1, 2, 4, 8, 16, 32 and 500 updates, recording both elapsed frames and updates. Check the raw command tiles alongside click success. This would tell us whether mixed windows are necessary for the abrupt loss. A longer recovery test should reach at least the original 6k and 12k checkpoints.
