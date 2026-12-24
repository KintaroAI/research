# vm-00419 · Can the cursor model keep playing while learning from its own moves?

**Complete · 2026-12-24.** Source `exp/vm-00419` · [Plan](../tasks/00434-self-play.md) · [Starting game](../00411-cursor-squares/README.md) · [Makefile](Makefile)

**Redrawing the chosen square delayed the collapse. Neither version retained the full skill over 100k updates.** When the model learned directly from its own unrounded command squares (Raw), first-target success on 180 reserved starts fell from 180 at the start to zero by update 32. When the game redrew the winning square with random bright pixels (Lit), the model completed both targets on all 180 starts at 50k. At 75k and 100k it managed 15 first targets and zero pairs. Both test interfaces showed the same late scores.

[Compare the same boards](/home/user/data/research/visual-motor-agent/exp_00419/comparison.html) · [Watch the video](/home/user/data/research/visual-motor-agent/exp_00419/videos/forecast.mp4)

![First targets, decisions and both targets across feedback conditions](images/accuracy.png)

## What the model learned from

Both runs resumed the same 100k-demonstration Ordinary checkpoint from vm-00411, including Adam moments and step counts. The question was whether a correct starting policy would remain correct if the world supplied only the board and the model supplied its own command.

Every turn, one Transformer took 24 observed frames and predicted eight. It chose the brightest of the five 8 × 8 command squares averaged over the first four frames. Decisions used unrounded pixel values in both runs. The game executed that command, including wrong moves. An exact tie cost one turn.

- **Raw** kept all five predicted squares in all four command frames, including the dimmer alternatives, at float32 precision.
- **Lit** redrew the chosen command with 48 random bright pixels per frame in that square. All other squares stayed dim. A tie left all five off. This confirmed what the model did, even when the move was wrong.

The game supplied every board pixel. The first four frames showed the old board with those command squares. The next four showed the real result with lights off. These eight frames served both as the detached training target and as new observations. Each run made one dense Adam update per turn at 0.00003 for 100,000 turns, with [vision](../00222-duration/README.md) frozen. No demonstrations, rewards, replay or teacher corrections entered learning.

We paired starting boards and target sequences by episode number (seed 43401, lights 43402). The two policies could finish or time out at different speeds, so later turns could see different boards. A click on the target advanced to the next target. Each target allowed 12 actions including the click. A timeout or second success ended the episode.

## Frozen tests on the same boards

Each checkpoint played without updates. The primary test used raw feedback for both models. **First** and **both** are counts out of 180 reserved starts. **Moves** compares every action on both legs with the horizontal-first teacher, including repeated mistakes. Other routes can succeed. An unsuccessful policy can spend more turns on one target, so the denominator changes.

| Updates | Raw first | Raw both | Raw moves | Lit first | Lit both | Lit moves |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 180 | 180 | 1,783/1,783 (100.00%) | 180 | 180 | 1,783/1,783 (100.00%) |
| 1 | 180 | 180 | 1,783/1,783 (100.00%) | 180 | 180 | 1,783/1,783 (100.00%) |
| 2 | 180 | 180 | 1,783/1,783 (100.00%) | 180 | 180 | 1,783/1,783 (100.00%) |
| 4 | 178 | 176 | 1,774/1,795 (98.83%) | 180 | 180 | 1,783/1,783 (100.00%) |
| 8 | 163 | 148 | 1,739/1,959 (88.77%) | 180 | 180 | 1,783/1,783 (100.00%) |
| 16 | 93 | 42 | 1,079/2,287 (47.18%) | 178 | 177 | 1,774/1,790 (99.11%) |
| 32 | 0 | 0 | 45/2,160 (2.08%) | 178 | 177 | 1,774/1,790 (99.11%) |
| 64 | 0 | 0 | 236/2,160 (10.93%) | 176 | 174 | 1,765/1,796 (98.27%) |
| 128 | 0 | 0 | 34/2,160 (1.57%) | 176 | 174 | 1,765/1,796 (98.27%) |
| 500 | 0 | 0 | 29/2,160 (1.34%) | 180 | 180 | 1,783/1,783 (100.00%) |
| 2k | 0 | 0 | 29/2,160 (1.34%) | 176 | 174 | 1,765/1,796 (98.27%) |
| 6k | 0 | 0 | 182/2,160 (8.43%) | 178 | 177 | 1,774/1,790 (99.11%) |
| 10k | 0 | 0 | 184/2,160 (8.52%) | 176 | 174 | 1,765/1,796 (98.27%) |
| 25k | 0 | 0 | 163/2,160 (7.55%) | 176 | 174 | 1,765/1,796 (98.27%) |
| 50k | 0 | 0 | 163/2,160 (7.55%) | 180 | 180 | 1,783/1,783 (100.00%) |
| 75k | 0 | 0 | 163/2,160 (7.55%) | 15 | 0 | 197/2,217 (8.89%) |
| 100k | 0 | 0 | 163/2,160 (7.55%) | 15 | 0 | 197/2,217 (8.89%) |

The original **Standard** test used the single noisy square and the original byte-rounded command reader. Both models reproduced the archived Standard forecasts at zero. Both tests began at 180 first clicks, 180 pairs and 1,783/1,783 correct commands on reserved starts. The following table gives the 100k results. First move, first and both are out of 180, as are the two familiar counts. Aligned clicks are out of 36.

| Trained | Test | First move | First | Both | All moves | Familiar first | Familiar both | Aligned click |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Raw | Raw | 69 | 0 | 0 | 163/2,160 (7.55%) | 0 | 0 | 2 |
| Raw | Standard | 69 | 0 | 0 | 163/2,160 (7.55%) | 0 | 0 | 2 |
| Lit | Raw | 75 | 15 | 0 | 197/2,217 (8.89%) | 15 | 0 | 36 |
| Lit | Standard | 75 | 15 | 0 | 197/2,217 (8.89%) | 15 | 0 | 36 |

Each cell below lists checks strictly below the threshold **on entry** followed by a slash and the checks that returned to or above it. A dash means no such crossing. Sustained loss means at least five percentage points below the starting result at **both** 75k and 100k. The planned decision uses the Raw test. We also show the same calculation for Standard.

| Trained | Test | Metric | 100% | 95% | 80% | Sustained loss |
| --- | --- | --- | --- | --- | --- | --- |
| Raw | Raw | first | 4 / — | 8 / — | 16 / — | yes |
| Raw | Raw | moves | 4 / — | 8 / — | 16 / — | yes |
| Raw | Standard | first | 4 / — | 8 / — | 16 / — | yes |
| Raw | Standard | moves | 4 / — | 8 / — | 16 / — | yes |
| Lit | Raw | first | 16, 2k, 75k / 500, 50k | 75k / — | 75k / — | yes |
| Lit | Raw | moves | 16, 2k, 75k / 500, 50k | 75k / — | 75k / — | yes |
| Lit | Standard | first | 32, 2k, 75k / 500, 50k | 75k / — | 75k / — | yes |
| Lit | Standard | moves | 16, 2k, 75k / 500, 50k | 75k / — | 75k / — | yes |

## What happened during live play

| Trained | First error | First timeout | Moves | Targets | Both per episode | Repeated errors | Unchanged boards |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Raw | 12 | 21 | 6,432/100,000 (6.43%) | 4/8,335 (0.05%) | 1/8,332 (0.01%) | 70709 | 79156 |
| Lit | 54274 | 54284 | 58,297/100,000 (58.30%) | 12,732/16,439 (77.45%) | 6,183/9,890 (62.52%) | 32167 | 35875 |

Turn numbers start at one. Timeout marks the last allowed move. Targets and episodes count completed attempts only. Repeated errors count the same wrong move twice in succession after the first left the board unchanged, excluding resets. The teacher scored the decisions after play.

![Live teacher agreement in blocks of a thousand moves and the 12 moves in the first failed Lit episode](images/timing.png)

### Lit used only Right and Click after turn 54,275

A [follow-up analysis of live play](../dev/selfplay_timing.py) located a sudden change within the interval from the perfect 50k test to the failed 75k test. Lit matched the teacher on its first **54,273 decisions**. The target in the next decision was three spaces to the left. Right won by 91.55 to 61.59 in mean square brightness. The same first two board positions had occurred in 16 earlier episodes, each with the correct Left on that turn. The individual light patterns could differ.

After that initial error, the model went Left once, then used **only Right and Click** for the remaining 45,725 decisions (45,309 Right and 416 Click). At 75k and 100k every reserved start opened Right. The 15 solved starts were exactly those with the target in the same row to the right. The first live error is precisely timed. We have no intermediate frozen tests between 50k and 75k to say when that wider loss of skill occurred, or whether one bad action caused it.

The largest Lit latent error occurred at turn 54,274 and the largest pixel error at 54,277. Yet the average combined training loss **fell** from 0.006379 on turns 1–54,273 to 0.006034 over the rest of the run. The board stayed unchanged on 35,875 of those last 45,727 turns. A policy that runs into a wall creates many easy-to-predict frames. These averages describe different experiences. Lower prediction loss on the model's own path was a poor guide to game performance here.

In the last 25k turns Lit matched 2,238 moves and clicked 235 of 2,260 completed target attempts. Raw matched 1,811 and clicked none of 2,083. These totals include mistakes. A full-run average hides how badly Lit ended.

### Limits of the reserved starts

The generator excluded the 180 reserved first boards from episode starts. Both policies could still move onto those boards without seeing any teacher labels. Raw first encountered one as an outcome at turn 96 and visited 142 distinct reserved boards during training. Lit first encountered one at turn 54,298 and visited 45. Even an outcome at the end of an episode counted. Both first encounters followed the initial live mistakes. The late tests are fixed comparisons, and the reserved boards are no longer all unseen.

## Why did Raw stop completing targets?

A follow-up check of the opening predictions helps explain the timing. On the 0–255 display scale, the average winning square started at **108.42** and beat its runner-up by **64.21**. At 16 Raw updates the gap was **11.33**. By 32 the winning intensity was **43.13**, with a gap of **1.85**. On every reserved start even the winner was dimmer than the game's unlit value of 48. All 180 games repeated their opening command for 12 turns. With Lit training the mean winner was **108.54** and the gap **64.53** at that checkpoint.

The [loss](../dev/salience.py) adds mean squared errors in latent space and in pixels. Copying a prediction into its own detached target leaves essentially zero direct pixel error on those command patches. The encoder can still map the combined target to different latent values. The board errors and existing Adam moments can also change the shared weights. Lit supplies a fixed contrast between the chosen square (mean 180.75) and the others (48). These observations suggest a mechanism for fading. They do not isolate it. The training target, input history and eventual trajectories changed together. The Standard test also changed the reader precision.

<details>
<summary>Recount the opening intensities, gaps and 12-turn repetitions from saved predictions</summary>

~~~python
from pathlib import Path
import numpy as np

for mode in ("Raw", "Lit"):
    root = Path.home() / "data/research/visual-motor-agent/exp_00419" / mode
    for t in (0, 4, 8, 16, 32):
        with np.load(root / "Raw" / "forecasts" / f"{t}.npz") as run:
            pixels = run["squares"][:180, 0]
            actions = run["actions"][:180]
        levels = np.sort(255 * pixels.mean((1, 3, 4), dtype=np.float64))
        winner = levels[:, -1]
        gap = winner - levels[:, -2]
        stuck = (actions[:, :12] == actions[:, :1]).all(1)
        print(mode, t, winner.mean(), gap.mean(), (winner < 48).sum(), stuck.sum())
~~~

</details>

## Checks and reproduction

The [trainer](../dev/selfplay_train.py) saved every live command patch, action and real transition. An [independent check](../dev/selfplay_verify.py) reconstructed the games and sampled predictions and recalculated the loss and optimizer update at turns 1, 2,001 and 100,000 per run. The [frozen tests](../dev/selfplay_eval.py) and [scorer](../dev/selfplay_scores.py) checked 26,928 trial trajectories from saved pixels. The [viewer](../dev/selfplay_media.py) uses those tests. The closed exam stayed sealed. There was one continuation per mode and one starting checkpoint.

Run from this directory with the project CPU and GPU environments, the vm-00222 and vm-00411 archives and PCI bus GPU ordering (RTX 4090 for training and RTX 3090 for tests). Set DATA to the parent directory of the archives if needed.

~~~bash
export OUT="$(mktemp -d)"
make test run CARD=1 EVAL_CARD=0
../dev/venv/bin/python -B ../dev/selfplay_timing.py --out "$OUT"
~~~

A clean export of `exp/vm-00419` matched the source manifest and passed 106 tests. We checked the reproduction commands. The export checked both live streams and three optimizer updates per mode. From saved checkpoints it reproduced the new cursor forecasts, scores, charts, viewer and video byte for byte. It did not repeat full training.

## Next

Cross the feedback in the learning target with the feedback in the next observation. In particular, keep the raw history but draw only the executed square in the target, then reverse the assignment. Check command contrast and gameplay through the first 128 updates, where the two existing runs already separate.
